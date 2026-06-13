import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from src import config

def build_preprocessor():
    """
    Constructs a ColumnTransformer to apply scaling to numerical features 
    and one-hot encoding to categorical features.
    """
    # Combine original and engineered features
    numeric_features = config.NUMERIC_COLS + config.ENGINEERED_NUMERIC_COLS
    
    # Categorical columns: demographics, account info, services, and engineered buckets
    categorical_features = (
        config.DEMOGRAPHIC_COLS + 
        [col for col in config.ACCOUNT_COLS if col != "tenure"] + 
        config.SERVICE_COLS + 
        config.ENGINEERED_CATEGORICAL_COLS
    )
    
    # Define transformers
    # OHE drops the first level to avoid dummy variable trap for regression,
    # and handles unseen values during test/val gracefully by ignoring them.
    preprocessor = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric_features),
            ("cat", OneHotEncoder(drop=None, handle_unknown="ignore", sparse_output=False), categorical_features)
        ],
        remainder="drop"  # Drop ID column and others not listed
    )
    
    return preprocessor

def preprocess_train(preprocessor, X_train):
    """
    Fits and transforms the training features, returning a DataFrame with correct feature names.
    """
    X_train_processed = preprocessor.fit_transform(X_train)
    feature_names = preprocessor.get_feature_names_out()
    
    return pd.DataFrame(X_train_processed, columns=feature_names, index=X_train.index)

def preprocess_test(preprocessor, X):
    """
    Transforms validation or test features, returning a DataFrame with correct feature names.
    """
    X_processed = preprocessor.transform(X)
    feature_names = preprocessor.get_feature_names_out()
    
    return pd.DataFrame(X_processed, columns=feature_names, index=X.index)
