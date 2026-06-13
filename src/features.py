import pandas as pd
import numpy as np
from src import config

def engineer_features(df):
    """
    Applies feature engineering to the input DataFrame.
    Operates row-by-row to prevent data leakage during train/test splits.
    """
    # Make a copy to avoid SettingWithCopyWarning
    df_feat = df.copy()
    
    # 1. AvgMonthlySpend (TotalCharges / tenure, handle tenure=0 by replacing with MonthlyCharges)
    # If tenure is 0, TotalCharges is filled with MonthlyCharges, so replacing tenure 0 with 1 works.
    df_feat["AvgMonthlySpend"] = df_feat["TotalCharges"] / df_feat["tenure"].replace(0, 1)
    
    # 2. ChargeTrend (ratio of MonthlyCharges to AvgMonthlySpend)
    # If AvgMonthlySpend is 0 (extremely rare/impossible since MonthlyCharges is positive), replace with 1
    df_feat["ChargeTrend"] = df_feat["MonthlyCharges"] / df_feat["AvgMonthlySpend"].replace(0, 1)
    
    # 3. ServiceCount
    # List of service columns and what counts as an active service
    service_cols = config.SERVICE_COLS
    active_services = pd.Series(0, index=df_feat.index)
    
    for col in service_cols:
        if col == "InternetService":
            active_services += df_feat[col].apply(lambda x: 1 if x in ["DSL", "Fiber optic"] else 0)
        else:
            active_services += df_feat[col].apply(lambda x: 1 if x == "Yes" else 0)
            
    df_feat["ServiceCount"] = active_services
    
    # 4. TenureBucket
    # Bin tenure into standard categories
    bins = [-1, 12, 24, 48, 60, np.inf]
    labels = ["0-12", "12-24", "24-48", "48-60", "60+"]
    df_feat["TenureBucket"] = pd.cut(df_feat["tenure"], bins=bins, labels=labels).astype(str)
    
    return df_feat
