# RawPredictions.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report

from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
import xgboost as xgb

from Feature_Engineering.utils import preprocess_features


def show_raw_predictions():
    st.title("🔍 Raw Model Predictions")

    # 📤 File Upload Section
    uploaded_file = st.file_uploader("📂 Upload your CSV dataset", type=["csv"])

    if uploaded_file:
        df = pd.read_csv(uploaded_file)

        # 🧠 Apply Feature Engineering
        with st.spinner("🔧 Applying feature engineering..."):
            df = preprocess_features(df)

        st.success("✅ Feature Engineering Completed")

        # 📌 Define Selected Features
        selected_features = [
            'Number of employees_log',
            'Industry Conversion Rate',
            'Location Conversion Rate',
            'Industry_Location_Interaction',
            'Company_Size_Mean Feature',
            'Country_encoded',
            'Location_encoded',
            'Company Size_encoded',
            'Industry_encoded',
            'Seniority Feature_encoded'
        ]

        X = df[selected_features]
        y = df['Status']

        # 🧪 Train-test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.2, random_state=42)

        # 🧰 Available Models
        models = {
            "XGBoost": xgb.XGBClassifier(
                n_estimators=500, max_depth=6, learning_rate=0.05, subsample=0.85,
                colsample_bytree=0.85, gamma=3, reg_alpha=1, reg_lambda=8,
                scale_pos_weight=1.2, objective='binary:logistic', eval_metric='auc',
                random_state=42
            ),
            "Random Forest": RandomForestClassifier(n_estimators=300, max_depth=10, random_state=42),
            "Decision Tree": DecisionTreeClassifier(max_depth=10, random_state=42),
            "Logistic Regression": LogisticRegression(max_iter=1000, random_state=42),
            "KNN": KNeighborsClassifier(n_neighbors=5)
        }

        # 🔁 Train and evaluate each model
        report_table = {}
        predictions_dict = {}

        for name, model in models.items():
            model.fit(X_train, y_train)
            y_pred_proba = model.predict_proba(X_test)[:, 1]
            y_pred = (y_pred_proba > 0.5).astype(int)

            report_dict = classification_report(y_test, y_pred, output_dict=True)
            report_table[name] = {
                "Precision": report_dict["1"]["precision"],
                "Recall": report_dict["1"]["recall"],
                "F1-score": report_dict["1"]["f1-score"],
                "Accuracy": report_dict["accuracy"]
            }

            predictions_dict[name] = pd.DataFrame({
                "True Label": y_test.values,
                "Predicted Label": y_pred,
                "Probability": y_pred_proba.round(4)
            })

        # 📊 Display Model Comparison Table
        report_df = pd.DataFrame(report_table).T.round(3)
        st.subheader("📈 Performance Comparison of Models (for class '1')")
        st.dataframe(report_df)

        # 👁️ View predictions of individual models
        st.subheader("🔍 View Detailed Predictions")

        selected_model_for_preds = st.selectbox("Select model to view predictions", list(models.keys()))
        st.dataframe(predictions_dict[selected_model_for_preds].head(50))

    else:
        st.info("⬆️ Please upload a CSV file to begin.")
