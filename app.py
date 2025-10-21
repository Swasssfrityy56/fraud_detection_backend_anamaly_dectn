from flask import Flask, request, jsonify
from flask_cors import CORS
import os
import pandas as pd
from sklearn.ensemble import IsolationForest

app = Flask(__name__)
CORS(app)  # allow requests from Wix site

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/detect", methods=["POST"])
def detect():
    # Check file field
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded. Use form field name 'file'."}), 400

    file = request.files["file"]

    # Basic validation
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    try:
        # Read CSV with common options for robustness
        df = pd.read_csv(
            file,
            encoding="utf-8",
            engine="python",
            on_bad_lines="skip"  # skip malformed rows instead of failing
        )
    except Exception as e:
        return jsonify({"error": f"Failed to read CSV: {str(e)}"}), 400

    if df.empty:
        return jsonify({"error": "CSV is empty"}), 400

    # Ensure required column
    if "amount" not in df.columns:
        return jsonify({"error": "CSV must include an 'amount' column"}), 400

    # Coerce amount to numeric
    df["amount"] = pd.to_numeric(df["amount"], errors="coerce")
    if df["amount"].isna().all():
        return jsonify({"error": "All 'amount' values are non-numeric"}), 400

    # Drop rows with missing amounts
    clean_df = df.dropna(subset=["amount"])
    if clean_df.empty:
        return jsonify({"error": "No valid numeric 'amount' values after cleaning"}), 400

    # Fit IsolationForest
    try:
        model = IsolationForest(contamination=0.05, random_state=42)
        clean_df["anomaly_flag"] = model.fit_predict(clean_df[["amount"]])
    except Exception as e:
        return jsonify({"error": f"Model failed: {str(e)}"}), 500

    anomalies = clean_df[clean_df["anomaly_flag"] == -1]

    # Return anomalies as records (include original indices to map back if needed)
    return jsonify(anomalies.to_dict(orient="records"))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8000))
    app.run(host="0.0.0.0", port=port)