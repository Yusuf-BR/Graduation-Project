import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, roc_auc_score, 
    confusion_matrix, f1_score, precision_recall_curve
)
from imblearn.combine import SMOTEENN
import xgboost as xgb
from Feature_Engineering.utils import preprocess_features

def run_xgboost_lead_scoring():
  
    # Sidebar Navigation
    with st.sidebar:
       
        st.markdown("**Go to**")
        st.radio("", [
            "Upload Dataset",
            "ML workflow"
        ], index=1, label_visibility="collapsed")

   

    uploaded_file = st.file_uploader("Upload CSV dataset with 'Status' as target", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)
        df = preprocess_features(df)

        features = [
            'Number of employees_log', 'Industry Conversion Rate',
            'Location Conversion Rate', 'Industry_Location_Interaction',
            'Company_Size_Mean Feature', 'Country_encoded', 'Location_encoded',
            'Company Size_encoded', 'Industry_encoded', 'Seniority Feature_encoded',
            'Company State_encoded', 'Company Country_encoded', 'Company Industries_encoded'
        ]

        X = df[features].copy()
        y = df['Status']

        with st.expander("📊 Class Distribution Before Resampling", expanded=False):
            st.write(y.value_counts())

        # Apply SMOTEENN for balanced data
        balancer = SMOTEENN(random_state=42)
        X_balanced, y_balanced = balancer.fit_resample(X, y)

        with st.expander("✅ Class Distribution After SMOTEENN", expanded=False):
            st.write(pd.Series(y_balanced).value_counts())

        # Split balanced data
        X_train, X_test, y_train, y_test = train_test_split(
            X_balanced, y_balanced, test_size=0.3, random_state=42
        )

        # Train calibrated XGBoost with best fixed params
        xgb_model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            eval_metric='logloss',
            use_label_encoder=False,
            random_state=42
        )
        xgb_model.fit(X_train, y_train)

        calibrated_model = CalibratedClassifierCV(xgb_model, method='sigmoid', cv=5)
        calibrated_model.fit(X_train, y_train)

        # Predict proba and find best threshold
        proba_test = calibrated_model.predict_proba(X_test)[:, 1]
        best_f1, best_thresh = 0, 0.5
        for t in np.arange(0.3, 0.7, 0.01):
            y_temp = (proba_test > t).astype(int)
            f1 = f1_score(y_test, y_temp, average='macro')
            if f1 > best_f1:
                best_f1 = f1
                best_thresh = t

        st.success(f"✅ Best Threshold (Macro F1): {best_thresh:.2f} (F1 = {best_f1:.2f})")

        final_pred = (proba_test > best_thresh).astype(int)

        st.subheader("📊 Test Set Evaluation")
        st.text(classification_report(y_test, final_pred))
        st.metric("AUC-ROC", f"{roc_auc_score(y_test, proba_test):.3f}")

        st.subheader("📌 Confusion Matrix")
        cm = confusion_matrix(y_test, final_pred)
        fig, ax = plt.subplots()
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        st.pyplot(fig)

        st.subheader("📈 Precision-Recall Curve")
        precision, recall, thresholds = precision_recall_curve(y_test, proba_test)
        fig2, ax2 = plt.subplots(figsize=(8, 5))
        ax2.plot(thresholds, precision[:-1], label='Precision', color='blue')
        ax2.plot(thresholds, recall[:-1], label='Recall', color='orange')
        ax2.axvline(best_thresh, color='green', linestyle='--', label='Selected Threshold')
        ax2.set_title('Precision-Recall vs Threshold')
        ax2.set_xlabel('Threshold')
        ax2.set_ylabel('Score')
        ax2.legend()
        ax2.grid(True)
        st.pyplot(fig2)

        # Full dataset scoring
        y_full_proba = calibrated_model.predict_proba(X_balanced)[:, 1]
        y_full_pred = (y_full_proba > best_thresh).astype(int)

        st.subheader("📈 Full Dataset Evaluation")
        st.text(classification_report(y_balanced, y_full_pred))
        st.metric("Full AUC-ROC", f"{roc_auc_score(y_balanced, y_full_proba):.3f}")

        tp_probs_full = y_full_proba[(y_balanced == 1) & (y_full_pred == 1)]
        tp_stats_full = pd.Series(tp_probs_full).describe().round(3)

        st.subheader("📌 True Positive Probability Stats")
        st.dataframe(tp_stats_full)

        # Optional: Export predictions
        df_export = pd.DataFrame(X_balanced.copy())
        df_export['True_Status'] = y_balanced
        df_export['Predicted_Probability'] = y_full_proba
        df_export['Predicted_Status'] = y_full_pred

        st.download_button("⬇️ Download Scored Data", df_export.to_csv(index=False), "scored_leads.csv")

    else:
        st.warning("📂 Please upload a CSV file to begin.")
