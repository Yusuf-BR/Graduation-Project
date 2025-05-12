import streamlit as st
import pandas as pd
import plotly.graph_objects as go
from pathlib import Path
from streamlit_shadcn_ui import Button, Container, Text

OUTPUT_FOLDER = Path("outputs")
DATASET_PATH = OUTPUT_FOLDER / "uploaded_dataset.csv"

def show_insights():
    # Load the dataset
    if not DATASET_PATH.exists():
        st.warning("⚠️ Please upload your dataset first.")
        return
    
    df = pd.read_csv(DATASET_PATH)
    avg_conversion = df['Conversion Probability'].mean()
    industry_performance = df.groupby('Industry')['Conversion Probability'].mean().reset_index()
    region_performance = df.groupby('Region')['Conversion Probability'].mean().reset_index()

    # Custom CSS for advanced design (this part ensures the CSS gets applied correctly)
    st.markdown("""
        <style>
            .header {
                text-align: center;
                color: #4A90E2;
                margin-bottom: 40px;
                font-size: 36px;
                font-weight: bold;
            }
            .kpi-card {
                background-color: #f0f2f6;
                padding: 30px;
                border-radius: 15px;
                text-align: center;
                box-shadow: 0 4px 8px rgba(0, 0, 0, 0.1);
                height: 150px;
                display: flex;
                flex-direction: column;
                justify-content: center;
                transition: transform 0.3s ease;
                cursor: pointer;
            }
            .kpi-card:hover {
                transform: scale(1.05);
            }
            .kpi-label {
                font-size: 18px;
                margin-bottom: 8px;
                color: #222;
            }
            .kpi-value {
                font-size: 28px;
                font-weight: bold;
                color: #4A90E2;
            }
            .chart-container {
                margin-top: 20px;
                border-radius: 15px;
                box-shadow: 0 4px 10px rgba(0, 0, 0, 0.1);
                background-color: white;
                padding: 20px;
            }
            .chart-title {
                font-size: 22px;
                color: #4A90E2;
                margin-bottom: 10px;
            }
        </style>
    """, unsafe_allow_html=True)

    # Header
    st.markdown('<div class="header">Business Insights & Performance</div>', unsafe_allow_html=True)

    # KPIs
    kpis = [
        ("📈 Total Leads", df.shape[0]),
        ("🎯 Avg. Conversion %", f"{avg_conversion * 100:.2f}%"),
        ("🔥 Hot Leads", df[df['Conversion Probability'] > df['Conversion Probability'].mean() * 1.2].shape[0]),
        ("✅ Success Rate", f"{df[df['Conversion Probability'] > avg_conversion].shape[0] / df.shape[0] * 100:.2f}%")
    ]

    col1, col2, col3, col4 = st.columns([1, 1, 1, 1])
    for col, (label, value) in zip([col1, col2, col3, col4], kpis):
        col.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">{label}</div>
                <div class="kpi-value">{value}</div>
            </div>
        """, unsafe_allow_html=True)

    # Top-performing region and industry
    top_region = region_performance.loc[region_performance['Conversion Probability'].idxmax()]
    top_industry = industry_performance.loc[industry_performance['Conversion Probability'].idxmax()]

    st.markdown(f"**Top Performing Region:** {top_region['Region']} - {top_region['Conversion Probability']*100:.2f}% Conversion")
    st.markdown(f"**Top Performing Industry:** {top_industry['Industry']} - {top_industry['Conversion Probability']*100:.2f}% Conversion")

    # Underperforming Segments
    low_performance_region = region_performance.loc[region_performance['Conversion Probability'].idxmin()]
    low_performance_industry = industry_performance.loc[industry_performance['Conversion Probability'].idxmin()]
    
    st.markdown(f"**Underperforming Region:** {low_performance_region['Region']} - {low_performance_region['Conversion Probability']*100:.2f}% Conversion")
    st.markdown(f"**Underperforming Industry:** {low_performance_industry['Industry']} - {low_performance_industry['Conversion Probability']*100:.2f}% Conversion")

    # Actionable Recommendations
    st.markdown("### Actionable Recommendations")
    st.markdown("- Focus on regions with higher conversion rates.")
    st.markdown("- Prioritize nurturing **warm leads** from high-conversion industries.")
    st.markdown("- Refine strategies for **underperforming sectors** like Healthcare.")

    # Visualizations (Interactive and Fancy)
    st.markdown("<div class='chart-title'>Performance by Region</div>", unsafe_allow_html=True)
    region_fig = go.Figure()
    region_fig.add_trace(go.Bar(
        x=region_performance['Region'],
        y=region_performance['Conversion Probability'],
        marker=dict(color="#4CAF50"),
        text=region_performance['Conversion Probability'].apply(lambda x: f"{x*100:.2f}%"),
        textposition='outside'
    ))
    region_fig.update_layout(
        title="Conversion by Region",
        xaxis_title="Region",
        yaxis_title="Conversion Probability",
        template="plotly_dark",
        barmode='group',
        margin=dict(l=30, r=30, t=50, b=40)
    )
    st.plotly_chart(region_fig)

    st.markdown("<div class='chart-title'>Performance by Industry</div>", unsafe_allow_html=True)
    industry_fig = go.Figure()
    industry_fig.add_trace(go.Bar(
        x=industry_performance['Industry'],
        y=industry_performance['Conversion Probability'],
        marker=dict(color="#E91E63"),
        text=industry_performance['Conversion Probability'].apply(lambda x: f"{x*100:.2f}%"),
        textposition='outside'
    ))
    industry_fig.update_layout(
        title="Conversion by Industry",
        xaxis_title="Industry",
        yaxis_title="Conversion Probability",
        template="plotly_dark",
        barmode='group',
        margin=dict(l=30, r=30, t=50, b=40)
    )
    st.plotly_chart(industry_fig)

# Show the Insights Page
show_insights()
