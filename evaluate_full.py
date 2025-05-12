import streamlit as st
import numpy as np
import pandas as pd
import os
import datetime
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    f1_score,
    precision_recall_curve
)
from B2b_Qa_Generator import generate_professional_b2b_qa  # ✅ Make sure this is the right import

def evaluate_model_on_full_dataset():
    st.title("📊 Evaluate Best Model on Full Balanced Dataset")

    required_keys = [
        "best_model", "best_model_name", "best_thresh",
        "X_balanced", "y_balanced", "balanced_indices", "original_df"
    ]
    if not all(k in st.session_state for k in required_keys):
        st.warning("⚠️ Please run the 'Model Training & Selection' page first.")
        return

    model = st.session_state["best_model"]
    model_name = st.session_state["best_model_name"]
    threshold = st.session_state["best_thresh"]
    X = st.session_state["X_balanced"]
    y = st.session_state["y_balanced"]
    indices = st.session_state["balanced_indices"]
    original_df = st.session_state["original_df"]

    # Predict
    y_proba = model.predict_proba(X)[:, 1]
    y_pred = (y_proba > threshold).astype(int)

    # Metrics
    auc = roc_auc_score(y, y_proba)
    cm = confusion_matrix(y, y_pred)
    tn, fp, fn, tp = cm.ravel()
    success_rate = (tp + tn) / len(y)
    report_text = classification_report(y, y_pred)

    # 📌 Display Chosen Model
    st.success(f"✅ **Chosen Algorithm:** {model_name}")
    st.info(f"📈 **Success Score**: `{success_rate:.3f}` | **AUC-ROC**: `{auc:.3f}` | **Threshold**: `{threshold:.2f}`")

    st.subheader("📊 Confusion Matrix")
    st.text(f"""
         Predicted
       |   0   |   1
-------------------------
 0     |  TN: {tn:<3} |  FP: {fp:<3}
 1     |  FN: {fn:<3} |  TP: {tp:<3}
""")

    st.subheader("📄 Classification Report")
    st.code(report_text, language="text")

    # Correct predictions
    correct_mask = ((y == 0) & (y_pred == 0)) | ((y == 1) & (y_pred == 1))
    correct_indices = np.array(indices)[correct_mask.values]
    correct_df = original_df.loc[correct_indices].copy()

    # Add prediction info
    correct_df["True Label"] = y[correct_mask].values
    correct_df["Predicted Label"] = y_pred[correct_mask]
    correct_df["Conversion Probability"] = y_proba[correct_mask].round(4)

    # 🧹 Keep only the requested columns
    selected_columns = [
        "Name", "Job title", "Emails", "Links", "Company",
        "Number of employees", "Company Size", "Industry",
        "Company Country", "Country", "Region", "Conversion Probability"
    ]
    correct_df = correct_df[selected_columns]

    st.subheader("✅ Correct Predictions (Filtered Columns)")
    st.dataframe(correct_df.head(10))

    # 📥 Save filtered CSV and JSON to output folder with timestamp
    output_folder = "output"
    os.makedirs(output_folder, exist_ok=True)

    timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M")

    filtered_csv_filename = f"filtered_correct_predictions_{timestamp}.csv"
    qa_json_filename = f"b2b_dynamic_qa_{timestamp}.json"

    filtered_csv_path = os.path.join(output_folder, filtered_csv_filename)
    output_json_path = os.path.join(output_folder, qa_json_filename)

    # Save CSV
    correct_df.to_csv(filtered_csv_path, index=False)
    st.success(f"✅ Filtered data saved at: {filtered_csv_path}")

    # Generate Q&A JSON
    generate_professional_b2b_qa(filtered_csv_path, output_json_path)
    st.success(f"✅ Q&A file generated and saved at: {output_json_path}")

    # 📥 Download buttons
    with open(filtered_csv_path, "rb") as f:
        st.download_button(
            "📥 Download Filtered CSV",
            f,
            file_name=filtered_csv_filename,
            mime="text/csv"
        )

    with open(output_json_path, "rb") as f:
        st.download_button(
            "📥 Download Q&A JSON",
            f,
            file_name=qa_json_filename,
            mime="application/json"
        )
