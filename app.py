from flask import Flask, request, jsonify
from flask_cors import CORS
import pandas as pd
from sklearn.ensemble import IsolationForest

app = Flask(__name__)
CORS(app)  # allow requests from Wix site

@app.route('/health', methods=['GET'])
def health():
    return jsonify({"status": "ok"})

@app.route('/detect', methods=['POST'])
def detect():
    if 'file' not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files['file']
    df = pd.read_csv(file)

    if 'amount' not in df.columns:
        return jsonify({"error": "CSV must include an 'amount' column"}), 400

    model = IsolationForest(contamination=0.05, random_state=42)
    df['anomaly_flag'] = model.fit_predict(df[['amount']])
    anomalies = df[df['anomaly_flag'] == -1]

    return jsonify(anomalies.to_dict(orient='records'))

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=8000)