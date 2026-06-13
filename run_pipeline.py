import os
import joblib
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb
import lightgbm as lgb

# Import custom modules
from src import config
from src.data_loader import load_and_clean_data, split_data
from src.features import engineer_features
from src.preprocess import build_preprocessor, preprocess_train, preprocess_test
from src.train import (
    train_random_forest, 
    train_xgboost, 
    train_lightgbm,
    build_voting_ensemble,
    train_calibrated_model
)
from src.evaluate import (
    calculate_metrics, 
    print_and_compare_metrics, 
    save_plots, 
    generate_shap_analysis,
    optimize_threshold
)

def run_ml_pipeline():
    print("==================================================")
    print("STARTING CUSTOMER CHURN ML PIPELINE RUN (OPTIMIZED)")
    print("==================================================\n")
    
    # --- Step 1: Load and Clean Data ---
    print("Step 1: Ingesting and cleaning data...")
    df_raw = load_and_clean_data(config.CSV_PATH)
    print(f"Loaded dataset: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    print(f"Class distribution: {df_raw[config.TARGET_COL].value_counts(normalize=True).to_dict()}")
    
    # --- Step 2: Feature Engineering ---
    print("\nStep 2: Performing feature engineering...")
    df_features = engineer_features(df_raw)
    print(f"Feature engineering complete. Total columns: {df_features.shape[1]}")
    
    # --- Step 3: Stratified Train-Val-Test Split ---
    print("\nStep 3: Performing stratified splits (70/15/15)...")
    X_train, X_val, X_test, y_train, y_val, y_test = split_data(df_features)
    print(f"Train set:      X={X_train.shape}, y={y_train.shape}")
    print(f"Validation set: X={X_val.shape}, y={y_val.shape}")
    print(f"Test set:       X={X_test.shape}, y={y_test.shape}")
    
    # --- Step 4: Preprocessing Features (Initial 70% Split) ---
    print("\nStep 4: Building and fitting preprocessor on Train set...")
    preprocessor = build_preprocessor()
    
    cols_to_drop = [config.ID_COL]
    X_train_clean = X_train.drop(columns=cols_to_drop, errors="ignore")
    X_val_clean = X_val.drop(columns=cols_to_drop, errors="ignore")
    
    X_train_proc = preprocess_train(preprocessor, X_train_clean)
    X_val_proc = preprocess_test(preprocessor, X_val_clean)
    print(f"Preprocessing complete. Processed Train columns: {X_train_proc.shape[1]}")
    
    # --- Step 5: Hyperparameter Tuning of Base Models ---
    print("\nStep 5: Training and tuning base estimators...")
    # Tune XGBoost (without class weight initially, tuning on Train/Val split)
    xgb_best = train_xgboost(X_train_proc, y_train, X_val_proc, y_val)
    
    # Tune LightGBM (without class weight initially, tuning on Train/Val split)
    lgb_best = train_lightgbm(X_train_proc, y_train, X_val_proc, y_val)
    
    # Train Random Forest (baseline)
    rf_best = train_random_forest(X_train_proc, y_train)
    
    # --- Step 6: Threshold Optimization on Validation Set ---
    print("\nStep 6: Running threshold search on validation set...")
    # Build a temporary soft voting ensemble to get validation probabilities
    temp_voting = build_voting_ensemble(xgb_best, lgb_best, rf_best)
    temp_calibrated = train_calibrated_model(temp_voting, X_train_proc, y_train)
    val_probs = temp_calibrated.predict_proba(X_val_proc)[:, 1]
    
    # Optimize threshold on validation set (maximizing F1 subject to Recall >= 75%)
    best_threshold, df_thresholds = optimize_threshold(val_probs, y_val)
    print(f"Optimal classification threshold determined: {best_threshold:.2f}")
    
    # --- Step 7: Re-train Calibrated Ensemble on 85% of Data ---
    print("\nStep 7: Re-training calibrated soft voting ensemble on 85% data (Train + Val)...")
    X_train_val = pd.concat([X_train, X_val], axis=0)
    y_train_val = pd.concat([y_train, y_val], axis=0)
    
    X_train_val_clean = X_train_val.drop(columns=cols_to_drop, errors="ignore")
    X_test_clean = X_test.drop(columns=cols_to_drop, errors="ignore")
    
    # Refit preprocessor on the combined 85% Train + Val set
    X_train_val_proc = preprocess_train(preprocessor, X_train_val_clean)
    X_test_proc = preprocess_test(preprocessor, X_test_clean)
    
    # Save processed combined sets
    X_train_val_proc.to_csv(os.path.join(config.OUTPUT_DIR, "X_train_val_processed.csv"), index=False)
    X_test_proc.to_csv(os.path.join(config.OUTPUT_DIR, "X_test_processed.csv"), index=False)
    
    # Re-instantiate base estimators with optimized parameters (from step 5)
    # This prevents training XGB/LGBM twice on the same data during tuning
    xgb_opt = xgb.XGBClassifier(**xgb_best.get_params())
    lgb_opt = lgb.LGBMClassifier(**lgb_best.get_params())
    rf_opt = RandomForestClassifier(**rf_best.get_params())
    
    # Assemble the final voting ensemble
    voting_ensemble = build_voting_ensemble(xgb_opt, lgb_opt, rf_opt)
    
    # Train the calibrated ensemble (uses 5-fold cross-validation calibration)
    calibrated_ensemble = train_calibrated_model(voting_ensemble, X_train_val_proc, y_train_val)
    
    # --- Step 8: Final Evaluation on holdout Test Set ---
    print(f"\nStep 8: Evaluating calibrated voting ensemble on holdout Test Set at threshold {best_threshold:.2f}...")
    test_metrics = calculate_metrics(calibrated_ensemble, X_test_proc, y_test, threshold=best_threshold)
    
    # Print metrics comparison with PRD Targets
    print_and_compare_metrics(test_metrics, dataset_name="Test")
    
    # Save test report text
    with open(os.path.join(config.OUTPUT_DIR, "test_evaluation_report.txt"), "w") as f:
        f.write(f"Best Model: Calibrated Voting Ensemble (XGB, LGBM, RF)\n")
        f.write(f"Optimized Threshold: {best_threshold:.2f}\n")
        f.write("Test Set Metrics:\n")
        for m_name, m_val in test_metrics.items():
            f.write(f"{m_name}: {m_val:.6f}\n")
            
    # --- Step 9: Save Evaluation Plots & SHAP ---
    print("\nStep 9: Generating evaluation plots...")
    save_plots(calibrated_ensemble, X_test_proc, y_test, prefix="Best_Model", threshold=best_threshold)
    
    # Since SHAP can sometimes fail on CalibratedClassifierCV due to wrapping,
    # we pass the underlying fitted base estimator for SHAP analysis.
    # In CalibratedClassifierCV, fitted_calibrators_ contains the splits. We take the first one's estimator.
    try:
        first_split_estimator = calibrated_ensemble.calibrated_classifiers_[0].estimator
        # Find the XGBoost component inside the voting classifier
        xgb_fitted = first_split_estimator.named_estimators_["xgb"]
        generate_shap_analysis(xgb_fitted, X_test_proc, prefix="Best_Model")
    except Exception as e:
        print(f"WARNING: SHAP analysis failed on calibrated ensemble: {e}")
        
    # --- Step 10: Serialize Model and Preprocessor ---
    print("\nStep 10: Serializing best model and preprocessor...")
    os.makedirs(config.MODELS_DIR, exist_ok=True)
    
    model_save_path = os.path.join(config.MODELS_DIR, "best_model.joblib")
    preprocessor_save_path = os.path.join(config.MODELS_DIR, "preprocessor.joblib")
    
    joblib.dump(calibrated_ensemble, model_save_path)
    joblib.dump(preprocessor, preprocessor_save_path)
    
    print(f"Serialized best model to: {model_save_path}")
    print(f"Serialized preprocessor to: {preprocessor_save_path}")
    
    print("\n==================================================")
    print("PIPELINE RUN COMPLETED SUCCESSFULLY!")
    print("==================================================")

if __name__ == "__main__":
    run_ml_pipeline()
