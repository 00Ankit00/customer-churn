import os
import sys
import joblib
import pandas as pd
import numpy as np
from flask import Flask, request, jsonify, send_from_directory

# Add workspace directory to python path for modular imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src import config
from src.features import engineer_features
from src.preprocess import preprocess_test

app = Flask(__name__)

# Load serialized model and preprocessor on startup
MODEL_PATH = os.path.join(config.MODELS_DIR, "best_model.joblib")
PREPROCESSOR_PATH = os.path.join(config.MODELS_DIR, "preprocessor.joblib")

if not os.path.exists(MODEL_PATH) or not os.path.exists(PREPROCESSOR_PATH):
    print(f"Error: Trained model or preprocessor files not found at {config.MODELS_DIR}. Run training first.")
    # Fallback to train if model files are missing
    import subprocess
    print("Triggering run_pipeline.py to generate model files...")
    subprocess.run(["python", "run_pipeline.py"], check=True)

print("Loading serialized best model and preprocessor...")
best_model = joblib.load(MODEL_PATH)
preprocessor = joblib.load(PREPROCESSOR_PATH)
print("Load complete. Best model and preprocessor ready for inference.")

# Route to serve dashboard.html
@app.route("/")
def index():
    dashboard_path = os.path.join("src", "dashboard.html")
    if os.path.exists(dashboard_path):
        with open(dashboard_path, "r", encoding="utf-8") as f:
            return f.read()
    else:
        return "Dashboard HTML file not found in src/ folder.", 404

# Route to serve static model visualization plots
@app.route("/outputs/<path:filename>")
def serve_outputs(filename):
    return send_from_directory("outputs", filename)

# Inference endpoint
@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        if not data:
            return jsonify({"error": "No input data provided"}), 400
        
        # Extract inputs (ensure matching names from form)
        tenure = int(data.get("tenure", 12))
        monthly_charges = float(data.get("MonthlyCharges", 70.0))
        contract = data.get("Contract", "Month-to-month")
        internet_service = data.get("InternetService", "Fiber optic")
        payment_method = data.get("PaymentMethod", "Electronic check")
        
        # Calculate dependent features
        # If tenure is 0, TotalCharges is set to MonthlyCharges, matching data cleaning logic
        total_charges = monthly_charges if tenure == 0 else float(tenure * monthly_charges)
        
        # Define default values for demographic and services features
        # (Since they are not provided by the user, we impute the most common categories)
        gender = "Male"
        senior_citizen = 0
        partner = "No"
        dependents = "No"
        phone_service = "Yes"
        multiple_lines = "No"
        paperless_billing = "Yes"
        
        # Service dependencies
        if internet_service == "No":
            online_security = "No internet service"
            online_backup = "No internet service"
            device_protection = "No internet service"
            tech_support = "No internet service"
            streaming_tv = "No internet service"
            streaming_movies = "No internet service"
        else:
            online_security = "No"
            online_backup = "No"
            device_protection = "No"
            tech_support = "No"
            streaming_tv = "No"
            streaming_movies = "No"
            
        # Build raw single-row DataFrame
        raw_row = {
            "customerID": ["0000-TEMP"],
            "gender": [gender],
            "SeniorCitizen": [senior_citizen],
            "Partner": [partner],
            "Dependents": [dependents],
            "tenure": [tenure],
            "PhoneService": [phone_service],
            "MultipleLines": [multiple_lines],
            "InternetService": [internet_service],
            "OnlineSecurity": [online_security],
            "OnlineBackup": [online_backup],
            "DeviceProtection": [device_protection],
            "TechSupport": [tech_support],
            "StreamingTV": [streaming_tv],
            "StreamingMovies": [streaming_movies],
            "Contract": [contract],
            "PaperlessBilling": [paperless_billing],
            "PaymentMethod": [payment_method],
            "MonthlyCharges": [monthly_charges],
            "TotalCharges": [total_charges]
        }
        
        df_row = pd.DataFrame(raw_row)
        
        # 1. Apply Feature Engineering
        df_row_features = engineer_features(df_row)
        
        # 2. Drop ID column customerID as done during preprocessor matching
        df_row_clean = df_row_features.drop(columns=["customerID"], errors="ignore")
        
        # 3. Transform features using the saved fitted preprocessor
        feature_names = preprocessor.get_feature_names_out()
        X_proc_matrix = preprocessor.transform(df_row_clean)
        X_proc_df = pd.DataFrame(X_proc_matrix, columns=feature_names)
        
        # 4. Predict probability using the calibrated voting ensemble
        prob = float(best_model.predict_proba(X_proc_df)[0, 1])
        
        # Apply optimized threshold of 0.28 to determine final binary prediction
        prediction = 1 if prob >= 0.28 else 0
        
        return jsonify({
            "probability": prob,
            "prediction": prediction
        })
        
    except Exception as e:
        print(f"Error during prediction execution: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=True)
