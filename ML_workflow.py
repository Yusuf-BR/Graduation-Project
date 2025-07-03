import streamlit as st
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.calibration import CalibratedClassifierCV
from sklearn.metrics import (
    classification_report, roc_auc_score, confusion_matrix,
    f1_score, precision_recall_curve
)
import xgboost as xgb
from Feature_Engineering.utils import preprocess_features, map_seniority

def find_best_threshold(model, X_val, y_val):
    y_probs = model.predict_proba(X_val)[:, 1]
    precisions, recalls, thresholds = precision_recall_curve(y_val, y_probs)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-10)
    best_idx = np.argmax(f1_scores)
    return thresholds[best_idx], f1_scores[best_idx]

def run_xgboost_lead_scoring():
    st.title("⚙️ Apply Lead Scoring")

    labeled_file = st.file_uploader("📂 Upload Labeled Dataset (with 'Status')", type=["csv"])
    unseen_file = st.file_uploader("📂 Upload Unseen Dataset (no 'Status')", type=["csv"])

    if labeled_file and unseen_file:
        df1 = pd.read_csv(labeled_file)
        df1 = preprocess_features(df1)

        df2 = pd.read_csv(unseen_file)
        df2['Number of employees'] = df2['Number of employees'].fillna(0)
        df2['Number of employees_log'] = np.log1p(df2['Number of employees'])
        df2['Seniority Feature'] = df2['Job title'].apply(map_seniority)

        mean_status = df1['Status'].mean()
        mean_emp_log = df1['Number of employees_log'].mean()

        maps = {
            'industry_conv': df1.groupby('Company Industries')['Status'].mean().to_dict(),
            'location_conv': df1.groupby('Location')['Status'].mean().to_dict(),
            'seniority_enc': df1.groupby('Seniority Feature')['Status'].mean().to_dict(),
            'location_enc': df1.groupby('Location')['Status'].mean().to_dict(),
            'size_enc': df1.groupby('Company Size')['Status'].mean().to_dict(),
            'industry_enc': df1.groupby('Industry')['Status'].mean().to_dict(),
            'industries_enc': df1.groupby('Company Industries')['Status'].mean().to_dict(),
            'country_freq': (df1['Country'].value_counts() / len(df1)).to_dict(),
            'state_freq': (df1['Company State'].value_counts() / len(df1)).to_dict(),
            'company_country_freq': (df1['Company Country'].value_counts() / len(df1)).to_dict(),
        }

        df2['Industry Conversion Rate'] = df2['Company Industries'].map(maps['industry_conv']).fillna(mean_status)
        df2['Location Conversion Rate'] = df2['Location'].map(maps['location_conv']).fillna(mean_status)
        df2['Industry_Location_Interaction'] = df2['Industry Conversion Rate'] * df2['Location Conversion Rate']
        df2['Company_Size_Mean Feature'] = df2['Company Industries'].map(
            df1.groupby('Company Industries')['Number of employees_log'].mean()
        ).fillna(mean_emp_log)

        df2['Country_encoded'] = df2['Country'].map(maps['country_freq']).fillna(0)
        df2['Company State_encoded'] = df2['Company State'].map(maps['state_freq']).fillna(0)
        df2['Company Country_encoded'] = df2['Company Country'].map(maps['company_country_freq']).fillna(0)
        df2['Seniority Feature_encoded'] = df2['Seniority Feature'].map(maps['seniority_enc']).fillna(mean_status)
        df2['Location_encoded'] = df2['Location'].map(maps['location_enc']).fillna(mean_status)
        df2['Company Size_encoded'] = df2['Company Size'].map(maps['size_enc']).fillna(mean_status)
        df2['Industry_encoded'] = df2['Industry'].map(maps['industry_enc']).fillna(mean_status)
        df2['Company Industries_encoded'] = df2['Company Industries'].map(maps['industries_enc']).fillna(mean_status)

        features = [
            'Number of employees_log', 'Industry Conversion Rate',
            'Location Conversion Rate', 'Industry_Location_Interaction',
            'Company_Size_Mean Feature', 'Country_encoded', 'Location_encoded',
            'Company Size_encoded', 'Industry_encoded', 'Seniority Feature_encoded',
            'Company State_encoded', 'Company Country_encoded', 'Company Industries_encoded'
        ]

        X = df1[features].fillna(0)
        y = df1['Status']
        X_unseen = df2[features].fillna(0)

        X_train, X_test, y_train, y_test = train_test_split(X, y, stratify=y, test_size=0.3, random_state=42)
        scale_pos_weight = (y_train == 0).sum() / (y_train == 1).sum()

        st.info("🔄 Training Model...")
        grid = GridSearchCV(
            xgb.XGBClassifier(random_state=42, eval_metric='auc', scale_pos_weight=scale_pos_weight),
            {
                'n_estimators': [300], 'max_depth': [4],
                'learning_rate': [0.03], 'subsample': [0.8],
                'colsample_bytree': [0.8]
            },
            cv=3, scoring='f1_macro', n_jobs=-1
        )
        grid.fit(X_train, y_train)

        calibrated_model = CalibratedClassifierCV(grid.best_estimator_, method='sigmoid', cv=3)
        calibrated_model.fit(X_train, y_train)

        best_thresh, _ = find_best_threshold(calibrated_model, X_test, y_test)

        y_proba_unseen = calibrated_model.predict_proba(X_unseen)[:, 1]
        df2['Conversion Probability'] = y_proba_unseen
        df2['Lead_Category'] = pd.cut(
            df2['Conversion Probability'],
            bins=[0, 0.4, 0.7, 1.0],
            labels=['Cold', 'Warm', 'Hot']
        )

        export_cols = [
            'Name', 'Job title', 'Emails', 'Links', 'Company',
            'Number of employees', 'Company Size', 'Industry',
            'Company Country', 'Country', 'Region',
            'Conversion Probability', 'Lead_Category'
        ]

        display_df = df2[[col for col in export_cols if col in df2.columns]].copy()
        st.success("Scores assigned successfully")
        st.dataframe(display_df.sort_values(by='Conversion Probability', ascending=False).reset_index(drop=True))
        st.download_button("⬇️ Download Scored Leads", display_df.to_csv(index=False), "scored_unseen_leads.csv")
