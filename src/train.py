import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, VotingClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, RandomizedSearchCV
import xgboost as xgb
import lightgbm as lgb
from imblearn.over_sampling import SMOTE
from src import config

try:
    import optuna
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    OPTUNA_AVAILABLE = True
except ImportError:
    OPTUNA_AVAILABLE = False

def apply_smote(X_train, y_train):
    """
    Applies SMOTE to oversample the minority class on the training set only.
    """
    smote = SMOTE(random_state=config.RANDOM_STATE)
    X_train_res, y_train_res = smote.fit_resample(X_train, y_train)
    return X_train_res, y_train_res

def train_logistic_regression(X_train, y_train):
    """
    Trains a Logistic Regression classifier as a baseline.
    Uses StratifiedKFold to find the best C parameter.
    """
    print("Training Logistic Regression baseline...")
    # Search space for regularization parameter C
    param_grid = {"C": [0.01, 0.1, 1.0, 10.0]}
    lr = LogisticRegression(
        max_iter=1000, 
        random_state=config.RANDOM_STATE, 
        class_weight="balanced"
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        lr, 
        param_distributions=param_grid, 
        n_iter=4, 
        scoring="roc_auc", 
        cv=cv, 
        random_state=config.RANDOM_STATE,
        n_jobs=-1
    )
    search.fit(X_train, y_train)
    return search.best_estimator_

def train_random_forest(X_train, y_train):
    """
    Trains a Random Forest classifier.
    """
    print("Training Random Forest...")
    param_grid = {
        "n_estimators": [100, 200],
        "max_depth": [5, 10, 15, None],
        "min_samples_split": [2, 5, 10]
    }
    rf = RandomForestClassifier(
        random_state=config.RANDOM_STATE, 
        class_weight="balanced"
    )
    
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
    search = RandomizedSearchCV(
        rf, 
        param_distributions=param_grid, 
        n_iter=8, 
        scoring="roc_auc", 
        cv=cv, 
        random_state=config.RANDOM_STATE,
        n_jobs=-1
    )
    search.fit(X_train, y_train)
    return search.best_estimator_

def train_xgboost(X_train, y_train, X_val=None, y_val=None):
    """
    Trains an XGBoost classifier.
    Tunes hyperparameters via Optuna (if available) or RandomizedSearchCV.
    """
    print("Training XGBoost...")
    scale_pos_weight = (len(y_train) - sum(y_train)) / sum(y_train)
    
    if OPTUNA_AVAILABLE and X_val is not None and y_val is not None:
        print("Optuna is available. Running hyperparameter search...")
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
                "scale_pos_weight": scale_pos_weight,
                "random_state": config.RANDOM_STATE,
                "eval_metric": "logloss"
            }
            
            model = xgb.XGBClassifier(**params)
            # Train and evaluate on validation set
            model.fit(X_train, y_train)
            preds = model.predict_proba(X_val)[:, 1]
            
            # Use ROC AUC as the metric to maximize
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(y_val, preds)
            
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=config.TUNE_TRIALS)
        print(f"Best XGBoost AUC-ROC: {study.best_value:.4f}")
        best_model = xgb.XGBClassifier(**study.best_params, scale_pos_weight=scale_pos_weight, random_state=config.RANDOM_STATE)
        best_model.fit(X_train, y_train)
        return best_model
    else:
        print("Optuna is not available or validation set is missing. Using RandomizedSearchCV...")
        param_grid = {
            "n_estimators": [100, 250, 400],
            "max_depth": [3, 5, 7],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.9],
            "colsample_bytree": [0.7, 0.9]
        }
        xgb_model = xgb.XGBClassifier(
            scale_pos_weight=scale_pos_weight, 
            random_state=config.RANDOM_STATE,
            eval_metric="logloss"
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        search = RandomizedSearchCV(
            xgb_model, 
            param_distributions=param_grid, 
            n_iter=10, 
            scoring="roc_auc", 
            cv=cv, 
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        return search.best_estimator_

def train_lightgbm(X_train, y_train, X_val=None, y_val=None):
    """
    Trains a LightGBM classifier.
    Tunes hyperparameters via Optuna (if available) or RandomizedSearchCV.
    """
    print("Training LightGBM...")
    
    if OPTUNA_AVAILABLE and X_val is not None and y_val is not None:
        print("Optuna is available. Running hyperparameter search...")
        def objective(trial):
            params = {
                "n_estimators": trial.suggest_int("n_estimators", 100, 500),
                "max_depth": trial.suggest_int("max_depth", 3, 9),
                "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.2, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 127),
                "subsample": trial.suggest_float("subsample", 0.6, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
                "class_weight": "balanced",
                "random_state": config.RANDOM_STATE,
                "verbosity": -1
            }
            
            model = lgb.LGBMClassifier(**params)
            model.fit(X_train, y_train)
            preds = model.predict_proba(X_val)[:, 1]
            
            from sklearn.metrics import roc_auc_score
            return roc_auc_score(y_val, preds)
            
        study = optuna.create_study(direction="maximize")
        study.optimize(objective, n_trials=config.TUNE_TRIALS)
        print(f"Best LightGBM AUC-ROC: {study.best_value:.4f}")
        best_model = lgb.LGBMClassifier(**study.best_params, class_weight="balanced", random_state=config.RANDOM_STATE, verbosity=-1)
        best_model.fit(X_train, y_train)
        return best_model
    else:
        print("Optuna is not available or validation set is missing. Using RandomizedSearchCV...")
        param_grid = {
            "n_estimators": [100, 250, 400],
            "max_depth": [3, 5, 7],
            "num_leaves": [15, 31, 63],
            "learning_rate": [0.01, 0.05, 0.1],
            "subsample": [0.7, 0.9],
            "colsample_bytree": [0.7, 0.9]
        }
        lgb_model = lgb.LGBMClassifier(
            class_weight="balanced", 
            random_state=config.RANDOM_STATE,
            verbosity=-1
        )
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=config.RANDOM_STATE)
        search = RandomizedSearchCV(
            lgb_model, 
            param_distributions=param_grid, 
            n_iter=10, 
            scoring="roc_auc", 
            cv=cv, 
            random_state=config.RANDOM_STATE,
            n_jobs=-1
        )
        search.fit(X_train, y_train)
        return search.best_estimator_

def build_voting_ensemble(xgb_model, lgb_model, rf_model):
    """
    Combines three models into a Soft Voting Classifier.
    """
    print("Assembling Soft Voting Classifier ensemble...")
    voting_clf = VotingClassifier(
        estimators=[
            ("xgb", xgb_model),
            ("lgb", lgb_model),
            ("rf", rf_model)
        ],
        voting="soft"
    )
    return voting_clf

def train_calibrated_model(estimator, X_train, y_train):
    """
    Calibrates a model's predicted probabilities using 5-fold cross-validation.
    This corrects probability calibration and significantly reduces Log Loss.
    """
    print("Training Calibrated Classifier (using 5-fold CV calibration)...")
    calibrated_clf = CalibratedClassifierCV(
        estimator=estimator,
        method="sigmoid",
        cv=5
    )
    calibrated_clf.fit(X_train, y_train)
    return calibrated_clf

