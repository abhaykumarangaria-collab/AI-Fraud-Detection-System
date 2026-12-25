# 🛡️ FraudGuard AI – Financial Fraud Detection System

An AI-powered financial fraud detection application built using **Python, Flask, and Machine Learning**. The system analyzes financial transactions, predicts potentially fraudulent activities, calculates fraud probability, and provides an interactive dashboard for transaction monitoring.

🌐 **Live Demo:** [https://ai-fraud-detection-system-x2fj.onrender.com/]

💻 **GitHub Repository:** [https://github.com/abhaykumarangaria-collab/AI-Fraud-Detection-System]

---

## 📌 Project Overview

FraudGuard AI is a machine learning-based application designed to identify suspicious credit card transactions.

The application uses a trained classification model to analyze transaction features and predict whether a transaction is legitimate or potentially fraudulent.

It provides real-time predictions, fraud probability scores, CSV-based batch analysis, and transaction history through a web-based interface.

## ✨ Key Features

- **Fraud Detection:** Predicts whether a financial transaction is legitimate or fraudulent.
- **Fraud Probability:** Displays the estimated probability of fraudulent activity.
- **Risk Scoring:** Generates a transaction risk score from 0 to 100.
- **CSV Batch Analysis:** Upload transaction datasets and analyze multiple records.
- **Interactive Dashboard:** Displays transaction statistics and fraud analytics.
- **Transaction History:** Stores and displays previous predictions.
- **Machine Learning:** Uses Logistic Regression with class weighting.
- **Model Evaluation:** Evaluates performance using precision, recall, F1-score, PR-AUC, and confusion matrix.
- **Web Application:** Built with Flask, HTML, CSS, Bootstrap, and JavaScript.
- **Cloud Deployment:** Hosted on Render.

## 🧠 Machine Learning Approach

The project uses supervised machine learning for binary classification.

**Algorithm:**
- Logistic Regression
- Class Weight Balancing
- StandardScaler
- Scikit-learn Pipeline

**Prediction Classes:**

| Class | Meaning |
|---|---|
| 0 | Legitimate Transaction |
| 1 | Fraudulent Transaction |

The model uses a validation dataset to select a classification threshold before final evaluation on the test dataset.

## 📊 Dataset

**Credit Card Fraud Detection Dataset**

Source: [Kaggle – Credit Card Fraud Detection](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud)

Dataset information:
- Total transactions: 284,807
- Legitimate transactions: 284,315
- Fraudulent transactions: 492
- Features: Time, V1–V28, Amount
- Target variable: Class

The dataset contains anonymized features generated through Principal Component Analysis (PCA).

**Note:** The dataset is highly imbalanced, so precision, recall, F1-score, and PR-AUC are more informative than accuracy alone.

## 🛠️ Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Backend | Flask |
| Frontend | HTML, CSS, Bootstrap |
| Machine Learning | Scikit-learn |
| Data Processing | Pandas, NumPy |
| Model Serialization | Joblib |
| Database | SQLite |
| Visualization | Matplotlib, Seaborn |
| Deployment | Render |
| Version Control | Git, GitHub |

## 📂 Project Structure

```text
AI-Fraud-Detection/
│
├── app.py
├── train.py
├── requirements.txt
├── Procfile
├── .python-version
├── .gitignore
│
├── data/
│   └── creditcard.csv
│
├── models/
│   ├── fraud_model.pkl
│   └── model_info.json
│
├── database/
│   └── fraud.db
│
├── templates/
│   ├── base.html
│   ├── index.html
│   ├── dashboard.html
│   └── history.html
│
└── static/
    ├── css/
    │   └── style.css
    └── js/
        └── script.js
```

## ⚙️ Installation and Setup

### 1. Clone the Repository

```bash
git clone YOUR_GITHUB_REPOSITORY_URL
```

### 2. Navigate to the Project Directory

```bash
cd AI-Fraud-Detection
```

### 3. Create a Virtual Environment

```bash
py -3.12 -m venv venv
```

### 4. Activate Virtual Environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Download the Dataset

Download the dataset from:

https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud

Extract `creditcard.csv` into:

```text
data/creditcard.csv
```

### 7. Train the Machine Learning Model

```bash
python train.py
```

The trained model and evaluation metadata will be saved in the `models/` directory.

### 8. Run the Flask Application

```bash
python app.py
```

Open your browser:

```text
http://127.0.0.1:5000
```

## 📈 Model Evaluation

The model is evaluated using:

- Precision
- Recall
- F1-Score
- Precision-Recall AUC (PR-AUC)
- Confusion Matrix

Actual evaluation metrics should be obtained by running `train.py` and reviewing the generated results.

## 🚀 Deployment

The application is deployed using Render.

Deployment configuration:

| Setting | Value |
|---|---|
| Platform | Render |
| Runtime | Python |
| Build Command | `pip install -r requirements.txt` |
| Start Command | `gunicorn app:app` |
| Instance | Free tier, where available |

**Live Application:** [https://ai-fraud-detection-system-x2fj.onrender.com/]

Note: Free hosting may have cold starts and ephemeral local storage.

## 🔮 Future Improvements

- Implement Random Forest and XGBoost model comparison.
- Integrate SHAP for explainable AI.
- Add advanced fraud risk analytics.
- Implement secure user authentication.
- Add interactive charts and visualizations.
- Generate downloadable PDF reports.
- Introduce persistent cloud database storage.
- Improve model optimization and threshold tuning.

## 🎯 Project Objectives

- Apply machine learning to a real-world financial security problem.
- Understand classification and imbalanced datasets.
- Develop an end-to-end machine learning application.
- Integrate machine learning models with Flask.
- Deploy an AI-powered web application on the cloud.

## 👨‍💻 Author

**Abhay Kumar Angaria**

B.Tech Computer Science and Engineering Student

**Technical Interests:** Python, Artificial Intelligence, Machine Learning, and Software Development.

- GitHub: [abhaykumarangaria-collab](https://github.com/abhaykumarangaria-collab)
- LinkedIn: [Abhay Kumar Angaria](https://linkedin.com/in/abhay-kumar-angaria-64a639370)

---

## 📄 License

This project is intended for educational, learning, and portfolio purposes.

---

⭐ If you find this project useful, consider giving it a star on GitHub!

**FraudGuard AI – Intelligent Financial Fraud Detection Using Machine Learning.**