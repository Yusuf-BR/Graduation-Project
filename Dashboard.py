# ✅ Strategic Insight Dashboard — Refined UI and Intelligence Boost

import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path

OUTPUT_FOLDER = Path("outputs")
UPLOADED_CSV_PATH = OUTPUT_FOLDER / "uploaded_dataset.csv"

# === Load Data ===
def load_data():
    if not UPLOADED_CSV_PATH.exists():
        return None
    return pd.read_csv(UPLOADED_CSV_PATH)

# === Insight Functions ===
def identify_insights(df):
    summary = {}
    grouped = df.groupby('Industry')['Conversion Probability'].agg(['count', 'mean']).reset_index()
    top_industry = grouped.sort_values('mean', ascending=False).iloc[0]
    weak_industries = grouped[grouped['mean'] < 0.2].sort_values('count', ascending=False).head(5)

    summary['best_industry'] = top_industry['Industry']
    summary['weak_industries'] = weak_industries[['Industry', 'mean']].to_dict(orient='records')
    return summary

# === Main Display ===
def show_dashboard():
    st.markdown("""
        <h1 style='text-align: center; color: #0F4C75;'>
            💼 Strategic Lead Intelligence
        </h1>
    """, unsafe_allow_html=True)

    df = load_data()
    if df is None:
        st.warning("⚠️ Please upload a dataset first.")
        return

    region_filter = 'All Regions'
    if 'Region' in df.columns:
        region_options = ['All Regions'] + sorted(df['Region'].dropna().unique().tolist())
        region_filter = st.selectbox("🌍 Filter by Region:", region_options)
        if region_filter != 'All Regions':
            df = df[df['Region'] == region_filter]

    st.markdown("""
    <div style='margin-top:30px; margin-bottom:10px;'>
        <h3 style='color:#BBE1FA;'>🌟 Conversion Summary</h3>
    </div>
    """, unsafe_allow_html=True)

    col1, col2 = st.columns(2)
    with col1:
        st.metric("Total Leads", len(df))
        st.metric("High Potential Leads", (df['Conversion Probability'] > 0.75).sum())
    with col2:
        st.metric("Average Conversion Probability", f"{df['Conversion Probability'].mean():.2%}")
        st.metric("Max Probability", f"{df['Conversion Probability'].max():.2%}")

    st.divider()

    st.markdown("""
    <div style='margin-top:30px;'>
        <h3 style='color:#BBE1FA;'>📈 Conversion Trends by Industry & Region</h3>
    </div>
    """, unsafe_allow_html=True)

    col3, col4 = st.columns(2)
    if 'Industry' in df.columns:
        trend_data = df.groupby(['Industry']).agg(
            avg_prob=('Conversion Probability', 'mean'),
            count=('Conversion Probability', 'count')
        ).reset_index().sort_values('avg_prob', ascending=False)

        fig1 = go.Figure()
        fig1.add_trace(go.Scatter(
            x=trend_data['Industry'],
            y=trend_data['avg_prob'],
            mode='lines+markers',
            name='Avg Conversion %'
        ))
        fig1.update_layout(title="Trend of Avg Conversion by Industry",
                          xaxis_title="Industry",
                          yaxis_title="Avg Conversion Probability",
                          xaxis_tickangle=-45)
        col3.plotly_chart(fig1, use_container_width=True)

    if 'Region' in df.columns:
        region_trend = df.groupby(['Region']).agg(
            avg_prob=('Conversion Probability', 'mean'),
            count=('Conversion Probability', 'count')
        ).reset_index().sort_values('avg_prob', ascending=False)

        fig2 = go.Figure()
        fig2.add_trace(go.Scatter(
            x=region_trend['Region'],
            y=region_trend['avg_prob'],
            mode='lines+markers',
            name='Avg Conversion %'
        ))
        fig2.update_layout(title="Trend of Avg Conversion by Region",
                          xaxis_title="Region",
                          yaxis_title="Avg Conversion Probability")
        col4.plotly_chart(fig2, use_container_width=True)

    st.divider()

    st.markdown("""
    <div style='margin-top:30px;'>
        <h3 style='color:#BBE1FA;'>⚠️ Strategic Industry Signals</h3>
    </div>
    """, unsafe_allow_html=True)

    insights = identify_insights(df)
    st.success(f"🏆 Highest Converting Industry: {insights['best_industry']}")
    st.markdown("#### 🔍 Industries Needing Review:")

    for weak in insights['weak_industries']:
        st.markdown(
            f"""
            <div style='background:#3b3b3b;padding:10px;border-radius:8px;margin-bottom:8px;'>
                <b>{weak['Industry']}</b> &mdash; Avg. Conversion: <b>{weak['mean']*100:.1f}%</b>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()

    st.markdown("### 📊 Lead Potential Categories")
    df['Lead Category'] = df['Conversion Probability'].apply(
        lambda p: 'Hot' if p > 0.75 else ('Warm' if p > 0.5 else 'Cold')
    )
    cat_counts = df['Lead Category'].value_counts().reset_index()
    cat_counts.columns = ['Lead Category', 'count']
    fig = px.bar(cat_counts, x='Lead Category', y='count', color='Lead Category',
                 title="Lead Volume by Category", text='count')
    fig.update_traces(textposition='outside')
    st.plotly_chart(fig, use_container_width=True)

    st.success("✅ Strategic dashboard fully loaded.")
