
import os
import json
import sqlite3
import joblib
import pandas as pd

from datetime import datetime
from flask import (
    Flask, render_template, request,
    redirect, url_for, flash, send_file
)
from werkzeug.utils import secure_filename
from io import BytesIO

app = Flask(__name__)
app.secret_key = os.environ.get(
    "SECRET_KEY", "development-secret-change-before-deployment"
)

MODEL_PATH = "models/fraud_model.pkl"
INFO_PATH = "models/model_info.json"
DB_PATH = "database/fraud.db"

os.makedirs("database", exist_ok=True)
os.makedirs("uploads", exist_ok=True)

# Load trained model
if not os.path.exists(MODEL_PATH):
    raise RuntimeError(
        "Model not found. Run python train.py first."
    )

model = joblib.load(MODEL_PATH)

with open(INFO_PATH) as f:
    model_info = json.load(f)

FEATURES = model_info["features"]
THRESHOLD = model_info["threshold"]


# Database setup
def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def initialize_db():
    with get_db() as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS transactions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                amount REAL,
                probability REAL,
                prediction TEXT,
                risk_score REAL,
                created_at TEXT
            )
        """)


initialize_db()


# Prediction function
def predict_transaction(transaction):
    input_df = pd.DataFrame(
        [transaction],
        columns=FEATURES
    )

    probability = float(
        model.predict_proba(input_df)[0][1]
    )

    prediction = (
        "Fraudulent"
        if probability >= THRESHOLD
        else "Legitimate"
    )

    risk_score = round(probability * 100, 2)

    return {
        "probability": round(probability * 100, 2),
        "prediction": prediction,
        "risk_score": risk_score
    }


# Save transaction
def save_transaction(amount, result):
    with get_db() as conn:
        conn.execute("""
            INSERT INTO transactions
            (amount, probability, prediction,
             risk_score, created_at)
            VALUES (?, ?, ?, ?, ?)
        """, (
            amount,
            result["probability"],
            result["prediction"],
            result["risk_score"],
            datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        ))


# Home page
@app.route("/")
def home():
    return render_template("index.html")


# Dashboard
@app.route("/dashboard")
def dashboard():
    with get_db() as conn:
        total = conn.execute(
            "SELECT COUNT(*) FROM transactions"
        ).fetchone()[0]

        fraud = conn.execute("""
            SELECT COUNT(*) FROM transactions
            WHERE prediction = 'Fraudulent'
        """).fetchone()[0]

        legitimate = total - fraud

        recent = conn.execute("""
            SELECT * FROM transactions
            ORDER BY id DESC LIMIT 10
        """).fetchall()

    metrics = {
        "total": total,
        "fraud": fraud,
        "legitimate": legitimate,
        "fraud_rate": round(
            fraud / total * 100, 2
        ) if total else 0
    }

    return render_template(
        "dashboard.html",
        metrics=metrics,
        recent=recent
    )


# Single transaction prediction
@app.route("/predict", methods=["POST"])
def predict():
    try:
        transaction = {}

        for feature in FEATURES:
            value = request.form.get(feature)

            if value is None or value.strip() == "":
                raise ValueError(
                    f"Missing feature: {feature}"
                )

            number = float(value)

            if not pd.notna(number):
                raise ValueError("Invalid numeric value.")

            transaction[feature] = number

        amount = transaction["Amount"]

        if amount < 0:
            raise ValueError("Amount cannot be negative.")

        result = predict_transaction(transaction)

        save_transaction(amount, result)

        return render_template(
            "index.html",
            result=result,
            transaction=transaction
        )

    except (ValueError, TypeError) as error:
        flash(str(error), "error")
        return redirect(url_for("home"))


# CSV batch prediction
@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("file")

    if not file or not file.filename.endswith(".csv"):
        flash("Please upload a valid CSV file.", "error")
        return redirect(url_for("home"))

    try:
        df = pd.read_csv(file)

        missing = [
            feature for feature in FEATURES
            if feature not in df.columns
        ]

        if missing:
            raise ValueError(
                "Missing columns: " + ", ".join(missing)
            )

        if df.empty or len(df) > 10000:
            raise ValueError(
                "CSV must contain between 1 and 10,000 rows."
            )

        X = df[FEATURES].apply(
            pd.to_numeric, errors="raise"
        )

        if X.isna().any().any():
            raise ValueError(
                "CSV contains missing values."
            )

        if not (X["Amount"] >= 0).all():
            raise ValueError(
                "Transaction amounts cannot be negative."
            )

        probabilities = model.predict_proba(X)[:, 1]

        df["Fraud_Probability"] = probabilities * 100

        df["Prediction"] = [
            "Fraudulent" if p >= THRESHOLD
            else "Legitimate"
            for p in probabilities
        ]

        output = BytesIO()
        df.to_csv(output, index=False)
        output.seek(0)

        return send_file(
            output,
            mimetype="text/csv",
            as_attachment=True,
            download_name="fraud_predictions.csv"
        )

    except Exception as error:
        flash(f"CSV analysis failed: {error}", "error")
        return redirect(url_for("home"))


# Transaction history
@app.route("/history")
def history():
    with get_db() as conn:
        records = conn.execute("""
            SELECT * FROM transactions
            ORDER BY id DESC
        """).fetchall()

    return render_template(
        "history.html",
        records=records
    )


# Model information
@app.route("/model-info")
def model_information():
    return {
        "model": "Logistic Regression",
        "threshold": THRESHOLD,
        "metrics": {
            key: model_info[key]
            for key in [
                "precision", "recall",
                "f1_score", "pr_auc"
            ]
        }
    }


@app.route("/health")
def health():
    return {"status": "healthy"}


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5000,
        debug=True
    )
