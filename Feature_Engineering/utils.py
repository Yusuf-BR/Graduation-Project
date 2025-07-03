import numpy as np
import pandas as pd

# ======================
# FEATURE ENGINEERING
# ======================

def add_log_employee_feature(df):
    df['Number of employees_log'] = np.log1p(df['Number of employees'])
    return df

def map_seniority(title):
    title = str(title).lower()
    if any(t in title for t in ['ceo', 'founder', 'executive chairman']):
        return 'C-Level'
    elif any(t in title for t in ['cto', 'cfo', 'coo', 'cio', 'cmo', 'cpo', 'ciso', 'cro', 'chief']):
        return 'Executive'
    elif any(t in title for t in ['general manager', 'business unit manager']):
        return 'Senior Manager'
    elif 'manager' in title:
        return 'Manager'
    else:
        return 'Other'

def add_seniority_feature(df):
    df['Seniority Feature'] = df['Job title'].apply(map_seniority)
    return df

def add_conversion_features(df):
    df['Industry Conversion Rate'] = df['Company Industries'].map(df.groupby('Company Industries')['Status'].mean())
    df['Location Conversion Rate'] = df['Location'].map(df.groupby('Location')['Status'].mean())
    df['Industry_Location_Interaction'] = df['Industry Conversion Rate'] * df['Location Conversion Rate']
    df['Company_Size_Mean Feature'] = df.groupby('Company Industries')['Number of employees'].transform('mean')
    return df


# ======================
# ENCODING METHODS
# ======================

def frequency_encode(df, feature):
    freq_map = df[feature].value_counts() / len(df)
    df[feature + '_encoded'] = df[feature].map(freq_map)
    return df

def target_encode(df, feature, target='Status'):
    encoding_map = df.groupby(feature)[target].mean()
    df[feature + '_encoded'] = df[feature].map(encoding_map)
    return df

def apply_all_encoding(df):
    # Frequency encoding
    for col in ['Country', 'Company State', 'Company Country']:
        df = frequency_encode(df, col)

    # Target encoding
    for col in ['Seniority Feature', 'Location', 'Company Size', 'Company Industries', 'Industry']:
        df = target_encode(df, col, target='Status')

    return df


# ======================
# MAIN PREPROCESSOR
# ======================

def preprocess_features(df):
    # Encode the target variable first
    df['Status'] = df['Status'].apply(lambda x: 1 if x == 'Qualified, meeting scheduled' else 0)
    df = add_log_employee_feature(df)
    df = add_seniority_feature(df)
    df = add_conversion_features(df)
    df = apply_all_encoding(df)
    return df
