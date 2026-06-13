import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from src import config

def load_and_clean_data(csv_path=config.CSV_PATH):
    """
    Loads dataset, cleans data types, handles null values, and maps the target variable.
    """
    if not pd.io.common.file_exists(csv_path):
        raise FileNotFoundError(f"Dataset not found at {csv_path}")
        
    df = pd.read_csv(csv_path)
    
    # 1. Clean TotalCharges (convert empty spaces to NaN and cast to float)
    df["TotalCharges"] = df["TotalCharges"].astype(str).str.strip()
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    
    # Fill missing TotalCharges with MonthlyCharges (which matches since tenure is 0)
    missing_tc_mask = df["TotalCharges"].isnull()
    df.loc[missing_tc_mask, "TotalCharges"] = df.loc[missing_tc_mask, "MonthlyCharges"]
    
    # 2. Map Target column Churn (Yes -> 1, No -> 0)
    if config.TARGET_COL in df.columns:
        df[config.TARGET_COL] = df[config.TARGET_COL].map({"Yes": 1, "No": 0})
    else:
        raise ValueError(f"Target column '{config.TARGET_COL}' not found in dataset.")
        
    return df

def split_data(df, target_col=config.TARGET_COL):
    """
    Performs stratified split into Train (70%), Validation (15%), and Test (15%) sets.
    """
    X = df.drop(columns=[target_col])
    y = df[target_col]
    
    # First split: Train (70%) and Temp (30%)
    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, 
        test_size=(config.VAL_SIZE + config.TEST_SIZE), 
        random_state=config.RANDOM_STATE, 
        stratify=y
    )
    
    # Second split: Val (15% of total) and Test (15% of total)
    # Since X_temp is 30% of total, val_size needs to be 0.5 of X_temp to get 15%
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, 
        test_size=0.5, 
        random_state=config.RANDOM_STATE, 
        stratify=y_temp
    )
    
    return X_train, X_val, X_test, y_train, y_val, y_test
