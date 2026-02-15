"""
Streamlit app for ML Assignment 2 - Wine Quality Classification.
Upload test CSV, select model, view metrics and confusion matrix.
"""

import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    matthews_corrcoef, roc_auc_score, confusion_matrix,
    classification_report
)

MODEL_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "model")
MODEL_NAMES = [
    "Logistic Regression", "Decision Tree", "K-Nearest Neighbor",
    "Naive Bayes", "Random Forest", "XGBoost"
]


@st.cache_resource
def load_artifacts():
    """Load scaler, label encoder, and metadata once."""
    scaler = joblib.load(os.path.join(MODEL_DIR, "scaler.joblib"))
    label_encoder = joblib.load(os.path.join(MODEL_DIR, "label_encoder.joblib"))
    with open(os.path.join(MODEL_DIR, "metadata.json")) as f:
        meta = json.load(f)
    return scaler, label_encoder, meta["feature_cols"], meta["class_names"]


def load_model(name):
    """Load a single model by name."""
    safe = name.replace(" ", "_").replace("-", "_")
    return joblib.load(os.path.join(MODEL_DIR, f"{safe}.joblib"))


def load_saved_metrics():
    """Load pre-computed metrics for comparison table."""
    with open(os.path.join(MODEL_DIR, "metrics.json")) as f:
        return json.load(f)


def main():
    st.set_page_config(page_title="Wine Quality Classifier", layout="wide")
    st.title("Wine Quality Classification - ML Assignment 2")
    st.markdown("Upload a test CSV (12 features + `quality`), select a model, and view evaluation metrics.")

    try:
        scaler, label_encoder, feature_cols, class_names = load_artifacts()
    except FileNotFoundError as e:
        st.error("Model artifacts not found. Run `python3 model/train_models.py` first.")
        st.stop()

    # --- Dataset upload (required feature) ---
    st.subheader("1. Dataset upload (CSV)")
    sample_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample_test_data.csv")
    default_csv = sample_path if os.path.exists(sample_path) else None

    uploaded = st.file_uploader("Upload test data (CSV with 12 features + quality column)", type=["csv"])
    if uploaded is not None:
        df = pd.read_csv(uploaded)
    elif default_csv:
        df = pd.read_csv(default_csv)
        st.info("Using built-in sample test data. Upload your own CSV to use custom test data.")
    else:
        st.warning("Upload a CSV or run `model/train_models.py` to generate sample_test_data.csv.")
        st.stop()

    # Validate columns
    required = set(feature_cols) | {"quality"}
    if not required.issubset(df.columns):
        st.error(f"CSV must contain columns: {sorted(required)}. Found: {list(df.columns)}")
        st.stop()

    X = df[feature_cols].astype(float)
    y_true_raw = df["quality"]

    # Encode labels if they are original quality values (3-8)
    if y_true_raw.dtype in (np.int64, np.float64) and set(y_true_raw.unique()).issubset({3, 4, 5, 6, 7, 8}):
        y_true = label_encoder.transform(y_true_raw.astype(int))
    else:
        try:
            y_true = label_encoder.transform(y_true_raw)
        except Exception:
            st.error("Quality column must contain values from the training set (e.g. 3,4,5,6,7,8 for Wine Quality).")
            st.stop()

    X_scaled = scaler.transform(X)

    # --- Model selection dropdown (required feature) ---
    st.subheader("2. Model selection")
    selected = st.selectbox("Choose a model", MODEL_NAMES, key="model_select")

    if st.button("Run evaluation"):
        clf = load_model(selected)
        y_pred = clf.predict(X_scaled)
        y_pred_original = label_encoder.inverse_transform(y_pred)

        # --- Display evaluation metrics (required feature) ---
        st.subheader("3. Evaluation metrics")
        acc = accuracy_score(y_true, y_pred)
        try:
            y_proba = clf.predict_proba(X_scaled)
            auc = roc_auc_score(y_true, y_proba, multi_class="ovr", average="weighted")
        except Exception:
            auc = 0.0
        prec = precision_score(y_true, y_pred, average="weighted", zero_division=0)
        rec = recall_score(y_true, y_pred, average="weighted", zero_division=0)
        f1 = f1_score(y_true, y_pred, average="weighted", zero_division=0)
        mcc = matthews_corrcoef(y_true, y_pred)

        cols = st.columns(2)
        with cols[0]:
            st.metric("Accuracy", f"{acc:.4f}")
            st.metric("AUC", f"{auc:.4f}")
            st.metric("Precision", f"{prec:.4f}")
        with cols[1]:
            st.metric("Recall", f"{rec:.4f}")
            st.metric("F1 Score", f"{f1:.4f}")
            st.metric("MCC", f"{mcc:.4f}")

        # --- Confusion matrix / classification report (required feature) ---
        st.subheader("4. Confusion matrix & classification report")
        cm = confusion_matrix(y_true, y_pred)
        labels_display = [str(c) for c in class_names]

        fig, ax = plt.subplots(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels_display, yticklabels=labels_display, ax=ax)
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
        ax.set_title("Confusion Matrix")
        st.pyplot(fig)
        plt.close()

        st.text("Classification Report (weighted):")
        report = classification_report(y_true, y_pred, target_names=labels_display, zero_division=0)
        st.code(report)

    # --- Comparison table (from saved metrics) ---
    st.subheader("Comparison of all 6 models (on training test split)")
    saved = load_saved_metrics()
    metric_cols = ["Accuracy", "AUC", "Precision", "Recall", "F1", "MCC"]
    comparison = pd.DataFrame([{k: m[k] for k in metric_cols} for m in saved], index=[m["model_name"] for m in saved])
    st.dataframe(comparison, use_container_width=True)


if __name__ == "__main__":
    main()
