
import os
import json
import joblib
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
    classification_report
)

DATA_PATH = "data/creditcard.csv"
MODEL_DIR = "models"

os.makedirs(MODEL_DIR, exist_ok=True)

# 1. Load dataset
print("Loading dataset...")

df = pd.read_csv(DATA_PATH)

print("Dataset shape:", df.shape)
print("\nClass distribution:")
print(df["Class"].value_counts())

# 2. Separate features and target
FEATURES = [
    "Time",
    *[f"V{i}" for i in range(1, 29)],
    "Amount"
]

X = df[FEATURES].astype("float64")
y = df["Class"].astype(int)

# 3. Train / validation / test split
X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("Training rows:", len(X_train))
print("Validation rows:", len(X_val))
print("Testing rows:", len(X_test))

# 4. Build ML pipeline
model = Pipeline([
    ("scaler", StandardScaler()),
    ("classifier", LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        solver="lbfgs",
        random_state=42
    ))
])

# 5. Train
print("\nTraining model...")
model.fit(X_train, y_train)

# 6. Tune threshold using validation data
val_probabilities = model.predict_proba(X_val)[:, 1]

best_threshold = 0.5
best_f1 = -1

for threshold in [i / 100 for i in range(5, 96)]:
    predictions = (
        val_probabilities >= threshold
    ).astype(int)

    score = f1_score(
        y_val,
        predictions,
        zero_division=0
    )

    if score > best_f1:
        best_f1 = score
        best_threshold = threshold

print("Selected threshold:", best_threshold)

# 7. Final evaluation on test data
test_probabilities = model.predict_proba(X_test)[:, 1]

test_predictions = (
    test_probabilities >= best_threshold
).astype(int)

precision = precision_score(
    y_test, test_predictions, zero_division=0
)

recall = recall_score(
    y_test, test_predictions, zero_division=0
)

f1 = f1_score(
    y_test, test_predictions, zero_division=0
)

pr_auc = average_precision_score(
    y_test, test_probabilities
)

matrix = confusion_matrix(
    y_test, test_predictions
)

print("\nMODEL PERFORMANCE")
print("-------------------------")
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1 Score:", round(f1, 4))
print("PR-AUC:", round(pr_auc, 4))

print("\nConfusion Matrix:")
print(matrix)

print("\nClassification Report:")
print(classification_report(
    y_test,
    test_predictions,
    zero_division=0
))

# 8. Save model
joblib.dump(
    model,
    os.path.join(MODEL_DIR, "fraud_model.pkl")
)

# 9. Save metadata
model_info = {
    "threshold": float(best_threshold),
    "precision": float(precision),
    "recall": float(recall),
    "f1_score": float(f1),
    "pr_auc": float(pr_auc),
    "features": FEATURES,
    "training_rows": int(len(X_train)),
    "test_rows": int(len(X_test))
}

with open(
    os.path.join(MODEL_DIR, "model_info.json"),
    "w"
) as file:
    json.dump(model_info, file, indent=4)

print("\nModel saved successfully!")
