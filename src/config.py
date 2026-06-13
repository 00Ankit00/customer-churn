import os

# Root directories and paths
WORKSPACE_DIR = r"c:\Users\rayro\OneDrive\Desktop\customer churn"
DATA_DIR = os.path.join(WORKSPACE_DIR, "archive (4)")
CSV_PATH = os.path.join(DATA_DIR, "WA_Fn-UseC_-Telco-Customer-Churn.csv")
OUTPUT_DIR = os.path.join(WORKSPACE_DIR, "outputs")
MODELS_DIR = os.path.join(WORKSPACE_DIR, "models")

# Ensure directories exist
os.makedirs(OUTPUT_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Data split configuration (Train/Val/Test = 70/15/15)
RANDOM_STATE = 42
TRAIN_SIZE = 0.70
VAL_SIZE = 0.15
TEST_SIZE = 0.15

# Columns
TARGET_COL = "Churn"
ID_COL = "customerID"

# Feature categories in the original dataset
DEMOGRAPHIC_COLS = ["gender", "SeniorCitizen", "Partner", "Dependents"]
ACCOUNT_COLS = ["tenure", "Contract", "PaperlessBilling", "PaymentMethod"]
SERVICE_COLS = [
    "PhoneService", "MultipleLines", "InternetService", 
    "OnlineSecurity", "OnlineBackup", "DeviceProtection", 
    "TechSupport", "StreamingTV", "StreamingMovies"
]
NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]

# Engineered features definitions
ENGINEERED_NUMERIC_COLS = ["AvgMonthlySpend", "ChargeTrend", "ServiceCount"]
ENGINEERED_CATEGORICAL_COLS = ["TenureBucket"]

# Model Hyperparameters or options
TUNE_TRIALS = 30  # Number of Optuna trials for tuning XGBoost/LightGBM
