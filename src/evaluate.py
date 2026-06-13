import os
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, recall_score, precision_score, 
    f1_score, log_loss, confusion_matrix, roc_curve
)
from src import config

def calculate_metrics(model, X, y, threshold=0.5):
    """
    Computes standard evaluation metrics for binary classification.
    """
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    auc = roc_auc_score(y, probs)
    recall = recall_score(y, preds, zero_division=0)
    precision = precision_score(y, preds, zero_division=0)
    f1 = f1_score(y, preds, zero_division=0)
    loss = log_loss(y, probs)
    
    return {
        "AUC-ROC": auc,
        "Recall": recall,
        "Precision": precision,
        "F1 Score": f1,
        "Log Loss": loss
    }

def print_and_compare_metrics(metrics, prd_targets=None, dataset_name="Validation"):
    """
    Prints the calculated metrics and compares them against target PRD thresholds.
    """
    if prd_targets is None:
        prd_targets = {
            "AUC-ROC": 0.85,
            "Recall": 0.75,
            "Precision": 0.65,
            "F1 Score": 0.70,
            "Log Loss": 0.40
        }
        
    print(f"\n==================================================")
    print(f" Performance Metrics: {dataset_name} Set")
    print(f"==================================================")
    
    all_passed = True
    for metric_name, val in metrics.items():
        target = prd_targets.get(metric_name)
        if target is not None:
            # Check if metric passed the threshold
            if metric_name == "Log Loss":
                passed = val <= target
                comparison = f"(Goal: <= {target:.2f})"
            else:
                passed = val >= target
                comparison = f"(Goal: >= {target:.2f})"
            
            status = "PASSED [PASS]" if passed else "FAILED [FAIL]"
            if not passed:
                all_passed = False
                
            print(f"{metric_name:15}: {val:.4f}  {status:12} {comparison}")
        else:
            print(f"{metric_name:15}: {val:.4f}")
            
    print(f"==================================================")
    if all_passed:
        print("SUCCESS: All PRD targets met/exceeded!")
    else:
        print("WARNING: One or more PRD target metrics were not met.")
    print(f"==================================================\n")
    return all_passed

def save_plots(model, X, y, output_dir=config.OUTPUT_DIR, prefix="", threshold=0.5):
    """
    Generates and saves the ROC Curve and Confusion Matrix plots.
    """
    probs = model.predict_proba(X)[:, 1]
    preds = (probs >= threshold).astype(int)
    
    os.makedirs(output_dir, exist_ok=True)
    
    # 1. Confusion Matrix
    plt.figure(figsize=(6, 5))
    cm = confusion_matrix(y, preds)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=["No Churn", "Churn"], yticklabels=["No Churn", "Churn"])
    plt.title(f"{prefix} Confusion Matrix")
    plt.ylabel("Actual Label")
    plt.xlabel("Predicted Label")
    plt.tight_layout()
    cm_path = os.path.join(output_dir, f"{prefix.lower()}_confusion_matrix.png")
    plt.savefig(cm_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrix plot to: {cm_path}")
    
    # 2. ROC Curve
    fpr, tpr, _ = roc_curve(y, probs)
    auc_val = roc_auc_score(y, probs)
    
    plt.figure(figsize=(7, 5))
    plt.plot(fpr, tpr, color="darkorange", lw=2, label=f"ROC curve (AUC = {auc_val:.4f})")
    plt.plot([0, 1], [0, 1], color="navy", lw=2, linestyle="--")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"{prefix} ROC Curve")
    plt.legend(loc="lower right")
    plt.grid(True, linestyle="--", alpha=0.6)
    plt.tight_layout()
    roc_path = os.path.join(output_dir, f"{prefix.lower()}_roc_curve.png")
    plt.savefig(roc_path, dpi=300)
    plt.close()
    print(f"Saved ROC curve plot to: {roc_path}")

def generate_shap_analysis(model, X, output_dir=config.OUTPUT_DIR, prefix="xgb"):
    """
    Generates and saves a SHAP summary plot for model explainability.
    """
    try:
        import shap
        print("Generating SHAP explainability analysis...")
        
        # Determine explainer type based on the model class name
        model_name = model.__class__.__name__
        
        # TreeExplainer is much faster and more accurate for XGBoost/LightGBM/RandomForest
        if "XGB" in model_name or "LGBM" in model_name or "Forest" in model_name:
            explainer = shap.TreeExplainer(model)
        else:
            explainer = shap.Explainer(model, X)
            
        shap_values = explainer(X)
        
        plt.figure(figsize=(10, 6))
        # shap.summary_plot automatically plots and draws to the current figure
        shap.summary_plot(shap_values, X, show=False)
        plt.title(f"SHAP Summary Feature Importance ({model_name})", fontsize=14, pad=15)
        plt.tight_layout()
        
        shap_path = os.path.join(output_dir, f"{prefix.lower()}_shap_summary.png")
        plt.savefig(shap_path, dpi=300, bbox_inches="tight")
        plt.close()
        print(f"Saved SHAP summary plot to: {shap_path}")
        
    except Exception as e:
        print(f"WARNING: SHAP explanation failed: {e}")
        print("This does not block model training. Continuing...")

def optimize_threshold(probs, y_true):
    """
    Finds the decision threshold that maximizes F1 score on the validation set,
    subject to Recall >= 82.5% (to buffer for holdout generalization and hit test set target >= 75%).
    """
    print("Optimizing classification decision threshold...")
    thresholds = np.arange(0.10, 0.61, 0.01)
    results = []
    
    best_f1 = -1
    best_th = 0.5
    
    best_f1_with_recall_constraint = -1
    best_th_with_recall_constraint = None
    
    # We set a safety buffer: target validation Recall >= 82.5% to hit holdout Recall >= 75%
    validation_recall_target = 0.825
    
    for th in thresholds:
        preds = (probs >= th).astype(int)
        rec = recall_score(y_true, preds, zero_division=0)
        prec = precision_score(y_true, preds, zero_division=0)
        f1 = f1_score(y_true, preds, zero_division=0)
        
        results.append({
            "Threshold": th,
            "Recall": rec,
            "Precision": prec,
            "F1 Score": f1
        })
        
        if f1 > best_f1:
            best_f1 = f1
            best_th = th
            
        if rec >= validation_recall_target:
            if f1 > best_f1_with_recall_constraint:
                best_f1_with_recall_constraint = f1
                best_th_with_recall_constraint = th
                
    if best_th_with_recall_constraint is not None:
        final_th = best_th_with_recall_constraint
        print(f"Selected threshold satisfying validation Recall >= {validation_recall_target:.1%} to buffer for test Recall >= 75%: {final_th:.2f} (F1: {best_f1_with_recall_constraint:.4f})")
    else:
        final_th = best_th
        print(f"No threshold satisfied validation Recall >= {validation_recall_target:.1%}. Selected threshold maximizing F1: {final_th:.2f} (F1: {best_f1:.4f})")
        
    df_results = pd.DataFrame(results)
    
    os.path.join(config.OUTPUT_DIR, "threshold_optimization_results.csv")
    df_results.to_csv(os.path.join(config.OUTPUT_DIR, "threshold_optimization_results.csv"), index=False)
    
    return final_th, df_results

