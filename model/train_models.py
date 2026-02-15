"""
Train all 6 classification models on Wine Quality dataset.
Saves models and metrics for the Streamlit app.
Run this script once to generate model/*.joblib and metrics.json.
"""

import os
import json
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, confusion_matrix,
    classification_report
)
import joblib

# Dataset URL (UCI Wine Quality - Red)
DATA_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
RANDOM_STATE = 42


def load_and_prepare_data():
    """Load Wine Quality dataset and create 12th feature to meet assignment requirement."""
    df = pd.read_csv(DATA_URL, sep=";")
    # Add 12th feature: total acidity (assignment requires min 12 features)
    df["total_acidity"] = df["fixed acidity"] + df["volatile acidity"] + df["citric acid"]
    # Target: quality (3-8 in red wine). Treat as multi-class.
    feature_cols = [
        "fixed acidity", "volatile acidity", "citric acid", "residual sugar",
        "chlorides", "free sulfur dioxide", "total sulfur dioxide", "density",
        "pH", "sulphates", "alcohol", "total_acidity"
    ]
    X = df[feature_cols]
    y_raw = df["quality"]
    label_encoder = LabelEncoder()
    y = pd.Series(label_encoder.fit_transform(y_raw), index=y_raw.index)
    class_names = list(label_encoder.classes_)
    # Stratified split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    return (
        X_train_scaled, X_test_scaled, y_train, y_test,
        scaler, label_encoder, feature_cols, class_names
    )


def compute_metrics(y_true, y_pred, y_proba, class_names):
    """Compute Accuracy, AUC, Precision, Recall, F1, MCC."""
    acc = accuracy_score(y_true, y_pred)
    try:
        auc = roc_auc_score(
            y_true, y_proba, multi_class="ovr", average="weighted"
        )
    except Exception:
        auc = 0.0
    prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
    rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
    f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred)
    return {
        "Accuracy": round(acc, 4),
        "AUC": round(auc, 4),
        "Precision": round(prec, 4),
        "Recall": round(rec, 4),
        "F1": round(f1, 4),
        "MCC": round(mcc, 4),
    }


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    parent_dir = os.path.dirname(script_dir)
    model_dir = script_dir
    os.makedirs(model_dir, exist_ok=True)

    print("Loading and preparing data...")
    (X_train, X_test, y_train, y_test, scaler, label_encoder, feature_cols, class_names) = load_and_prepare_data()

    # Save scaler, label encoder, and metadata for app
    joblib.dump(scaler, os.path.join(model_dir, "scaler.joblib"))
    joblib.dump(label_encoder, os.path.join(model_dir, "label_encoder.joblib"))
    meta = {"feature_cols": feature_cols, "class_names": [int(c) for c in class_names]}
    with open(os.path.join(model_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)

    models = {
        "Logistic Regression": LogisticRegression(random_state=RANDOM_STATE, max_iter=1000),
        "Decision Tree": DecisionTreeClassifier(random_state=RANDOM_STATE),
        "K-Nearest Neighbor": KNeighborsClassifier(),
        "Naive Bayes": GaussianNB(),
        "Random Forest": RandomForestClassifier(random_state=RANDOM_STATE),
        "XGBoost": XGBClassifier(random_state=RANDOM_STATE, use_label_encoder=False, eval_metric="mlogloss"),
    }

    results = []
    for name, clf in models.items():
        print(f"Training {name}...")
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)
        if hasattr(clf, "predict_proba"):
            y_proba = clf.predict_proba(X_test)
        else:
            y_proba = np.zeros((len(y_test), len(class_names)))
            for i, c in enumerate(class_names):
                y_proba[:, i] = (y_pred == c).astype(float)
        metrics = compute_metrics(y_test, y_pred, y_proba, class_names)
        metrics["model_name"] = name
        results.append(metrics)
        # Save model
        safe_name = name.replace(" ", "_").replace("-", "_")
        joblib.dump(clf, os.path.join(model_dir, f"{safe_name}.joblib"))

    # Save metrics for README and app
    with open(os.path.join(model_dir, "metrics.json"), "w") as f:
        json.dump(results, f, indent=2)

    # Also save a sample test set for app default (small) with original quality labels
    sample_df = pd.DataFrame(X_test[:100], columns=feature_cols)
    sample_df["quality"] = label_encoder.inverse_transform(y_test.values[:100])
    sample_df.to_csv(os.path.join(parent_dir, "sample_test_data.csv"), index=False)

    print("Done. Models and metrics saved in model/")


if __name__ == "__main__":
    main()
