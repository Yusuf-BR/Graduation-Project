import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from pathlib import Path
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
import io
from datetime import datetime
import tempfile

# Set page config for wide layout
st.set_page_config(
    layout="wide",
    initial_sidebar_state="expanded"
)

OUTPUT_FOLDER = Path("outputs")
UPLOADED_CSV_PATH = OUTPUT_FOLDER / "uploaded_dataset.csv"

# Custom CSS for enhanced styling
st.markdown("""
<style>
    /* Main background */
    .stApp {
        background-color: #f8f9fa;
    }
    
    /* Cards */
    .custom-card {
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        padding: 15px;
        background-color: white;
        margin-bottom: 20px;
    }
    
    /* Metrics */
    .stMetric {
        background-color: white;
        border-radius: 10px;
        padding: 15px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    
    /* Titles */
    .custom-title {
        color: #4fc3f7;
        font-weight: 600;
        border-bottom: 2px solid #3498db;
        padding-bottom: 5px;
        margin-bottom: 15px;
    }
    
    /* Success boxes */
    .stAlert .st-bb {
        background-color: #e8f5e9;
    }
    
    /* Warning boxes */
    .stAlert .st-ca {
        background-color: #fff8e1;
    }
    
    /* Plotly chart background */
    .js-plotly-plot .plotly, .js-plotly-plot .plotly div {
        background: transparent !important;
    }
    
    /* Industry warning cards */
    .industry-warning {
        background: #fff3e0;
        border-left: 4px solid #ffa000;
        padding: 12px;
        border-radius: 4px;
        margin-bottom: 8px;
    }

    /* Header Container */
    .header-container {
        background: linear-gradient(90deg, #1a2027 0%, #232a33 100%); /* Gradient background */
        padding: 30px 40px; /* Increased padding */
        border-radius: 10px; /* Rounded corners */
        margin-bottom: 30px; /* Space below the header */
        display: flex; /* Use flexbox */
        align-items: center; /* Vertically center content */
        gap: 30px; /* Increased space between image and title */
        box-shadow: 0 8px 20px rgba(0, 0, 0, 0.3); /* More prominent shadow */
    }
</style>
""", unsafe_allow_html=True)

# === Load Data ===
def load_data():
    if not UPLOADED_CSV_PATH.exists():
        return None
    return pd.read_csv(UPLOADED_CSV_PATH)

# === Insight Functions ===
def identify_insights(df):
    summary = {}
    grouped = df.groupby('Industry')['Conversion Probability'].agg(['count', 'mean']).reset_index()
    
    # Ensure we have at least one industry
    if len(grouped) == 0:
        return None
        
    top_industry = grouped.sort_values('mean', ascending=False).iloc[0]
    weak_industries = grouped[grouped['mean'] < 0.2].sort_values('count', ascending=False).head(5)

    summary['best_industry'] = {
        'name': top_industry['Industry'],
        'value': top_industry['mean']
    }
    
    # Format weak industries properly
    summary['weak_industries'] = []
    for _, row in weak_industries.iterrows():
        summary['weak_industries'].append({
            'name': row['Industry'],
            'value': row['mean'],
            'count': row['count']
        })
    
    return summary

# === Main Display ===
def show_dashboard():
    # Header with logo and title
    st.markdown("""
    <div class="header-container">
        <img src="https://cdn-icons-png.flaticon.com/512/3710/3710304.png" width="70">
        <h1 style='color: #4fc3f7; margin: 0; font-size: 2.2em; font-weight: bold;'>
            Strategic Lead Intelligence Dashboard
        </h1>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("---")

    df = load_data()
    if df is None:
        st.warning("⚠️ Please upload a dataset first.")
        return

    # === Filters Row ===
    with st.container():
        st.markdown("### Filters")
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            region_options = ['All Regions'] + sorted(df['Region'].dropna().unique().tolist())
            region_filter = st.selectbox("Region", region_options, label_visibility="collapsed")
            if region_filter != 'All Regions':
                df = df[df['Region'] == region_filter]

        with col2:
            industry_options = ['All Industries'] + sorted(df['Industry'].dropna().unique().tolist())
            industry_filter = st.selectbox("Industry", industry_options, label_visibility="collapsed")
            if industry_filter != 'All Industries':
                df = df[df['Industry'] == industry_filter]

        with col3:
            country_options = ['All Countries'] + sorted(df['Country'].dropna().unique().tolist())
            country_filter = st.selectbox("Country", country_options, label_visibility="collapsed")
            if country_filter != 'All Countries':
                df = df[df['Country'] == country_filter]

    with st.container():
        if st.button("📊 Generate PDF Report", type="primary"):
            with st.spinner("Generating PDF report..."):
                try:
                    pdf_buffer = generate_pdf_report(df, region_filter, industry_filter, country_filter)
                    st.download_button(
                        label="⬇️ Download PDF Report",
                        data=pdf_buffer,
                        file_name=f"lead_intelligence_report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
                        mime="application/pdf"
                    )
                except Exception as e:
                    st.error(f"An error occurred during PDF generation: {e}")

    st.markdown("---")

    # === Summary Metrics ===
    with st.container():
        st.markdown('<h3 class="custom-title" style="margin-bottom: 0;">🌟 Performance Overview</h3>', unsafe_allow_html=True)
        # Enhanced CSS for summary metrics (true horizontal row, fill width)
        st.markdown("""
        <style>
        .metrics-row-dark {
            display: flex;
            flex-direction: row;
            flex-wrap: nowrap;
            gap: 24px;
            align-items: stretch;
            margin-top: 8px;
            margin-bottom: 0;
            width: 100%;
        }
        .metric-card-dark {
            background: linear-gradient(120deg, #23272f 0%, #181b20 100%);
            border-radius: 14px;
            box-shadow: 0 2px 12px rgba(44, 62, 80, 0.18);
            padding: 18px 20px 14px 20px;
            flex: 1 1 0;
            min-width: 0;
            margin: 0;
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            justify-content: center;
            color: #eaf6fb;
        }
        .metric-title-dark {
            font-size: 1.08em;
            font-weight: 700;
            color: #4fc3f7;
            margin-bottom: 6px;
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .metric-value-dark {
            font-size: 2em;
            font-weight: 900;
            color: #00e676;
            margin-bottom: 0;
        }
        .metric-help-dark {
            font-size: 0.95em;
            color: #b0bec5;
            margin-top: 2px;
        }
        @media (max-width: 900px) {
            .metrics-row-dark {
                flex-direction: column;
                flex-wrap: wrap;
                gap: 16px;
            }
            .metric-card-dark {
                max-width: 100%;
                min-width: 0;
                flex: 1 1 100%;
            }
        }
        </style>
        """, unsafe_allow_html=True)

        total_leads = f"{len(df):,}"
        high_potential = f"{(df['Conversion Probability'] > 0.75).sum():,}"
        avg_conversion = f"{df['Conversion Probability'].mean():.2%}"
        max_prob = f"{df['Conversion Probability'].max():.2%}"

        st.markdown('<div class="metrics-row-dark">', unsafe_allow_html=True)
        st.markdown(f'''
            <div class="metric-card-dark">
                <div class="metric-title-dark">👥 Total contacts</div>
                <div class="metric-value-dark">{total_leads}</div>
                <div class="metric-help-dark">Total number of contacts in the current filters combination</div>
            </div>
        ''', unsafe_allow_html=True)
        st.markdown(f'''
            <div class="metric-card-dark">
                <div class="metric-title-dark">🔥 High potential leads</div>
                <div class="metric-value-dark">{high_potential}</div>
                <div class="metric-help-dark">Estimated leads classified as "Must prioritize ! "</div>
            </div>
        ''', unsafe_allow_html=True)
        st.markdown(f'''
            <div class="metric-card-dark">
                <div class="metric-title-dark">📈 Potential success rate</div>
                <div class="metric-value-dark">{avg_conversion}</div>
                <div class="metric-help-dark">Estimated conversion rate across all records</div>
            </div>
        ''', unsafe_allow_html=True)
        st.markdown(f'''
            <div class="metric-card-dark">
                <div class="metric-title-dark">🏅 Highest potential client conversion</div>
                <div class="metric-value-dark">{max_prob}</div>
                <div class="metric-help-dark">Highest conversion probability in the dataset</div>
            </div>
        ''', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    st.markdown("---")

    # === Main Charts Row ===
    with st.container():
        st.markdown('<h3 class="custom-title">📊 Conversion Analysis</h3>', unsafe_allow_html=True)
        b2b_palette = ['#00B8D9', '#0052CC', '#36B37E', '#FFC400', '#FF5630', '#6554C0', '#A5ADBA', '#253858']
        b2b_continuous = [[0, '#253858'], [0.5, '#00B8D9'], [1, '#FFC400']]
        transparent_bg = 'rgba(0,0,0,0)'
        axis_color = '#A5ADBA'
        label_color = '#E5E8EC'
        col1, col2 = st.columns(2)
        with col1:
            if 'Industry' in df.columns:
                industry_data = df.groupby('Industry')['Conversion Probability'].mean().reset_index()
                industry_data = industry_data.sort_values('Conversion Probability', ascending=False)
                
                fig1 = px.bar(
                    industry_data,
                    x='Industry',
                    y='Conversion Probability',
                    title="<b>Average Conversion by Industry</b>",
                    color='Conversion Probability',
                    color_continuous_scale=b2b_continuous,
                    template='plotly_dark',
                    text='Conversion Probability'
                )
                fig1.update_layout(
                    xaxis_tickangle=-45,
                    plot_bgcolor=transparent_bg,
                    paper_bgcolor=transparent_bg,
                    font=dict(color=label_color, size=15, family='Segoe UI'),
                    title_font=dict(color=axis_color, size=20, family='Segoe UI'),
                    xaxis=dict(
                        title_font=dict(color=axis_color, size=16),
                        gridcolor='rgba(165, 173, 186, 0.1)',
                        zerolinecolor='rgba(165, 173, 186, 0.1)'
                    ),
                    yaxis=dict(
                        title_font=dict(color=axis_color, size=16),
                        gridcolor='rgba(165, 173, 186, 0.1)',
                        zerolinecolor='rgba(165, 173, 186, 0.1)'
                    ),
                    margin=dict(l=30, r=20, t=60, b=80),
                    height=400,
                    coloraxis_showscale=False
                )
                fig1.update_traces(
                    marker_line_width=1.2,
                    marker_line_color='rgba(0,0,0,0.2)',
                    textposition='outside',
                    texttemplate='%{text:.1%}'
                )
                st.plotly_chart(fig1, use_container_width=True)
        with col2:
            if 'Region' in df.columns:
                region_data = df.groupby('Region')['Conversion Probability'].mean().reset_index()
                fig2 = px.bar(
                    region_data,
                    y='Region',
                    x='Conversion Probability',
                    title="<b>Average Conversion by Region</b>",
                    orientation='h',
                    color='Region',
                    color_discrete_sequence=b2b_palette,
                    template='plotly_dark',
                    text='Conversion Probability'
                )
                fig2.update_layout(
                    plot_bgcolor=transparent_bg,
                    paper_bgcolor=transparent_bg,
                    font=dict(color=label_color, size=15, family='Segoe UI'),
                    title_font=dict(color=axis_color, size=20, family='Segoe UI'),
                    xaxis=dict(
                        title_font=dict(color=axis_color, size=16),
                        gridcolor='rgba(165, 173, 186, 0.1)',
                        zerolinecolor='rgba(165, 173, 186, 0.1)'
                    ),
                    yaxis=dict(
                        title_font=dict(color=axis_color, size=16),
                        gridcolor='rgba(165, 173, 186, 0.1)',
                        zerolinecolor='rgba(165, 173, 186, 0.1)'
                    ),
                    margin=dict(l=30, r=20, t=60, b=80),
                    height=400,
                    barmode='stack',
                    showlegend=False
                )
                fig2.update_traces(
                    marker_line_width=1.2,
                    marker_line_color='rgba(0,0,0,0.2)',
                    textposition='outside',
                    texttemplate='%{text:.1%}'
                )
                st.plotly_chart(fig2, use_container_width=True)

    # === Second Charts Row ===
    with st.container():
        col1, col2 = st.columns(2)
        with col1:
            df['Lead Category'] = df['Conversion Probability'].apply(
                lambda p: 'Hot' if p > 0.75 else ('Warm' if p > 0.5 else 'Cold')
            )
            cat_counts = df['Lead Category'].value_counts().reset_index()
            cat_counts.columns = ['Lead Category', 'count']
            fig3 = px.pie(
                cat_counts,
                names='Lead Category',
                values='count',
                title="<b>Lead Distribution by Category</b>",
                color='Lead Category',
                color_discrete_map={
                    'Hot': '#FFC400',
                    'Warm': '#36B37E',
                    'Cold': '#00B8D9'
                },
                hole=0.6
            )
            fig3.update_layout(
                plot_bgcolor='rgba(0,0,0,0)',
                paper_bgcolor='rgba(0,0,0,0)',
                font=dict(color=label_color, size=15, family='Segoe UI'),
                title_font=dict(color=axis_color, size=20, family='Segoe UI'),
                margin=dict(l=30, r=20, t=60, b=40),
                height=400,
                showlegend=True,
                legend=dict(
                    orientation="h",
                    yanchor="bottom",
                    y=1.02,
                    xanchor="center",
                    x=0.5,
                    font=dict(size=14)
                )
            )
            fig3.update_traces(
                textposition='inside',
                textinfo='percent+label',
                textfont_size=14,
                marker=dict(line=dict(width=2, color='rgba(0,0,0,0.2)'))
            )
            st.plotly_chart(fig3, use_container_width=True)
        with col2:
            # Calculate histogram data
            hist_values, bin_edges = np.histogram(df['Conversion Probability'], bins=20)
            bin_centers = 0.5 * (bin_edges[1:] + bin_edges[:-1])

            # Create line plot
            fig4 = go.Figure(data=go.Scatter(
                x=bin_centers,
                y=hist_values,
                mode='lines',
                line=dict(color='#00B8D9', width=2),
            ))

            fig4.update_layout(
                title="<b>Conversion Probabilities Distribution</b>",
                plot_bgcolor=transparent_bg,
                font=dict(color=label_color, size=15, family='Segoe UI'),
                title_font=dict(color=axis_color, size=20, family='Segoe UI'),
                margin=dict(l=30, r=20, t=60, b=40),
                height=400,
                xaxis_title="Conversion Probability",
                yaxis_title="Number of Leads",
                bargap=0.1,
                xaxis=dict(
                    gridcolor='rgba(165, 173, 186, 0.1)',
                    zerolinecolor='rgba(165, 173, 186, 0.1)'
                ),
                yaxis=dict(
                    gridcolor='rgba(165, 173, 186, 0.1)',
                    zerolinecolor='rgba(165, 173, 186, 0.1)'
                )
            )
            fig4.update_traces(
                marker_line_width=1.2,
                marker_line_color='rgba(0,0,0,0.2)',
                opacity=0.8
            )
            st.plotly_chart(fig4, use_container_width=True)

    st.markdown("---")

    # === Strategic Insights ===
    with st.container():
        st.markdown('<h3 class="custom-title" style="margin-bottom: 0;">⚠️ Strategic Insights</h3>', unsafe_allow_html=True)
        insights = identify_insights(df)
        if insights is None:
            st.warning("No industry data available for insights")
            return

        # Dark theme, wide, and fit CSS (no big bar/card for right side)
        st.markdown("""
        <style>
        .insight-row-dark {
            display: flex;
            gap: 32px;
            align-items: stretch;
            margin-top: 8px;
            margin-bottom: 0;
            width: 100%;
        }
        .insight-card-main-dark {
            background: linear-gradient(120deg, #23272f 0%, #23272f 100%);
            border-radius: 14px;
            box-shadow: 0 2px 12px rgba(44, 62, 80, 0.18);
            padding: 28px 36px 22px 36px;
            min-width: 340px;
            max-width: 600px;
            width: 100%;
            display: flex;
            flex-direction: column;
            align-items: flex-start;
            justify-content: center;
            height: 210px;
            color: #eaf6fb;
        }
        .insight-title-main-dark {
            font-size: 1.18em;
            font-weight: 700;
            color: #4fc3f7;
            margin-bottom: 8px;
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .insight-value-main-dark {
            font-size: 2.5em;
            font-weight: 900;
            color: #00e676;
            margin-bottom: 2px;
        }
        .progress-bar-main-dark {
            background: #2c313a;
            border-radius: 8px;
            height: 13px;
            width: 100%;
            margin-top: 10px;
            margin-bottom: 2px;
            overflow: hidden;
        }
        .progress-main-dark {
            background: linear-gradient(90deg, #00e676 0%, #00bfae 100%);
            height: 100%;
            border-radius: 8px;
        }
        .main-label-dark {
            font-size: 1em;
            color: #4fc3f7;
            margin-top: 4px;
        }
        .underperform-list-dark {
            max-width: 900px;
            width: 100%;
            margin-top: 0;
        }
        .underperform-titlebar-dark {
            font-size: 1.08em;
            font-weight: 700;
            color: #4fc3f7;
            margin-bottom: 10px;
            display: flex;
            align-items: center;
            gap: 7px;
        }
        .underperform-card-dark {
            background: #23272f;
            border-left: 4px solid #ff9800;
            border-radius: 8px;
            padding: 10px 14px 7px 14px;
            margin-bottom: 8px;
            width: 100%;
        }
        .underperform-title-dark {
            font-weight: 700;
            color: #ffb74d;
            font-size: 1.01em;
            margin-bottom: 1px;
        }
        .underperform-bar-dark {
            background: #2c313a;
            border-radius: 6px;
            height: 9px;
            width: 100%;
            margin-top: 4px;
            margin-bottom: 1px;
            overflow: hidden;
        }
        .under-bar-dark {
            background: linear-gradient(90deg, #ff9800 0%, #ffb74d 100%);
            height: 100%;
            border-radius: 6px;
        }
        .underperform-value-dark {
            font-size: 1.08em;
            color: #ffb74d;
            font-weight: 800;
            margin-bottom: 0;
        }
        .underperform-leads-dark {
            font-size: 0.97em;
            color: #eaf6fb;
        }
        </style>
        """, unsafe_allow_html=True)

        best = insights['best_industry']
        st.markdown('<div class="insight-row-dark">', unsafe_allow_html=True)
        # Left: Top Performing Industry
        st.markdown(f'''
            <div class="insight-card-main-dark">
                <div class="insight-title-main-dark">🏆 Top Performing Industry</div>
                <div style="font-size:1.13em; color:#fff; margin-bottom:2px;"><b>{best['name']}</b></div>
                <div class="insight-value-main-dark">{best['value']:.1%}</div>
                <div class="progress-bar-main-dark">
                    <div class="progress-main-dark" style="width: {best['value']*100:.1f}%;"></div>
                </div>
                <div class="main-label-dark">Highest avg. conversion</div>
            </div>
        ''', unsafe_allow_html=True)
        # Right: Only the title and the list, no big card
        st.markdown('<div style="flex:1;display:flex;flex-direction:column;max-width:900px;width:100%;">', unsafe_allow_html=True)
        st.markdown('<div class="underperform-titlebar-dark"> Industries Needing Review <span style="font-size:0.85em; color:#ffb74d;">(Conversion &lt; 20%)</span></div>', unsafe_allow_html=True)
        st.markdown('<div class="underperform-list-dark">', unsafe_allow_html=True)
        if not insights['weak_industries']:
            st.info("No industries with conversion rate below 20%")
        else:
            for industry in insights['weak_industries']:
                st.markdown(f'''
                    <div class="underperform-card-dark">
                        <div class="underperform-title-dark">{industry['name']}</div>
                        <div class="underperform-value-dark">{industry['value']:.1%}</div>
                        <div class="underperform-bar-dark">
                            <div class="under-bar-dark" style="width: {industry['value']*100:.1f}%;"></div>
                        </div>
                        <span class="underperform-leads-dark">Leads: <b>{industry['count']:,}</b></span>
                    </div>
                ''', unsafe_allow_html=True)
        st.markdown('</div></div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

    # Footer
    st.markdown("---")
    st.markdown(
        """
        <div style='text-align: center; color: #7f8c8d; font-size: 0.9em;'>
            Strategic Lead Intelligence Dashboard • Updated: {date}
        </div>
        """.format(date=pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")),
            unsafe_allow_html=True
        )

def generate_pdf_report(df, region_filter, industry_filter, country_filter):
    buffer = io.BytesIO()
    # Adjust margins to be smaller
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=20, bottomMargin=20, leftMargin=30, rightMargin=30)
    styles = getSampleStyleSheet()
    
    # Add custom styles with reduced spacing
    styles.add(ParagraphStyle(
        name='ExecutiveSummary',
        parent=styles['Normal'],
        fontSize=11,
        leading=14,
        spaceAfter=4
    ))
    styles.add(ParagraphStyle(
        name='Recommendation',
        parent=styles['Normal'],
        fontSize=10,
        leading=12,
        leftIndent=20,
        spaceAfter=2
    ))
    styles.add(ParagraphStyle(
        name='KeyMetric',
        parent=styles['Normal'],
        fontSize=12,
        leading=14,
        textColor=colors.HexColor('#0052CC'),
        spaceAfter=2
    ))
    
    story = []
    now = datetime.now().strftime('%Y-%m-%d %H:%M')
    
    # Cover Page with reduced spacing
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=28,
        spaceAfter=12,
        alignment=1
    )
    story.append(Paragraph("Strategic Lead Intelligence Report", title_style))
    story.append(Spacer(1, 8))
    story.append(Paragraph(f"<b>Date:</b> {now}", styles["Normal"]))
    filters_text = f"<b>Filters applied:</b> Region: {region_filter}, Industry: {industry_filter}, Country: {country_filter}"
    story.append(Paragraph(filters_text, styles["Normal"]))
    story.append(Spacer(1, 8))
    
    # Executive Summary
    story.append(Paragraph("Executive Summary", styles["Heading1"]))
    story.append(Spacer(1, 4))
    
    # Calculate key metrics for summary using numpy
    total_leads = len(df)
    conversion_probs = df['Conversion Probability'].values
    high_potential = np.sum(conversion_probs > 0.7)
    avg_conversion = np.mean(conversion_probs)
    max_prob = np.max(conversion_probs)
    
    summary_text = f"""
    This report provides a comprehensive analysis of {total_leads:,} leads across your selected filters. 
    The analysis reveals {high_potential:,} high-potential leads (conversion probability > 70%) with an 
    average conversion rate of {avg_conversion:.1%}. The highest conversion probability observed is {max_prob:.1%}.
    """
    story.append(Paragraph(summary_text, styles["ExecutiveSummary"]))
    story.append(Spacer(1, 8))
    
    # Key Findings
    story.append(Paragraph("Key Findings", styles["Heading2"]))
    story.append(Spacer(1, 4))
    
    # Industry Analysis using numpy
    industry_data = df.groupby('Industry')['Conversion Probability'].mean().reset_index()
    industry_data = industry_data.sort_values('Conversion Probability', ascending=False)
    
    top_industry = industry_data.iloc[0]
    bottom_industry = industry_data.iloc[-1]
    
    findings = [
        f"• <b>Focus on {top_industry['Industry']}</b>: Allocate additional resources to this high-performing sector. "
        f"Consider developing specialized solutions or services for this industry." if top_industry['Industry'] != 'N/A' else "• No industry data available for top performing industry.",
        f"• Lowest performing industry: <b>{bottom_industry['Industry']}</b> with {bottom_industry['Conversion Probability']:.1%} conversion rate" if bottom_industry['Industry'] != 'N/A' else "• No industry data available for lowest performing industry.",
        f"• {high_potential:,} leads identified as high-potential opportunities",
        f"• Average conversion rate across all leads: {avg_conversion:.1%}"
    ]
    
    for finding in findings:
        story.append(Paragraph(finding, styles["KeyMetric"]))
    
    story.append(Spacer(1, 8))
    
    # Summary Metrics Table
    story.append(Paragraph("Performance Metrics", styles["Heading2"]))
    story.append(Spacer(1, 4))
    metrics_data = [
        ["Metric", "Value"],
        ["Total Leads", f"{total_leads:,}"],
        ["High Potential Leads", f"{high_potential:,}"],
        ["Average Conversion Rate", f"{avg_conversion:.2%}"],
        ["Highest Conversion Probability", f"{max_prob:.2%}"]
    ]
    metrics_table = Table(metrics_data, colWidths=[3*inch, 2*inch])
    metrics_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#23272f')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 14),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#eaf6fb')),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(metrics_table)
    story.append(Spacer(1, 8))
    
    # Industry Analysis
    story.append(Paragraph("Industry Performance Analysis", styles["Heading2"]))
    story.append(Spacer(1, 4))
    
    # Top 5 Industries
    story.append(Paragraph("Top 5 Industries by Conversion Rate", styles["Heading3"]))
    story.append(Spacer(1, 2))
    top_industry_data_for_table = industry_data.head(5).copy()
    top_industry_data_for_table['Conversion Probability'] = top_industry_data_for_table['Conversion Probability'].apply(lambda x: f"{x:.1%}")
    top_table = Table([industry_data.columns.tolist()] + top_industry_data_for_table.values.tolist())
    top_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#36B37E')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#e8f5e9')),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(top_table)
    story.append(Spacer(1, 6))
    
    # Bottom 5 Industries
    story.append(Paragraph("Bottom 5 Industries by Conversion Rate", styles["Heading3"]))
    story.append(Spacer(1, 2))
    bottom_industry_data_for_table = industry_data.tail(5).copy()
    bottom_industry_data_for_table['Conversion Probability'] = bottom_industry_data_for_table['Conversion Probability'].apply(lambda x: f"{x:.1%}")
    bottom_table = Table([industry_data.columns.tolist()] + bottom_industry_data_for_table.values.tolist())
    bottom_table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#FF5630')),
        ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
        ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
        ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, 0), 12),
        ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
        ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffebee')),
        ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
        ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
        ('FONTSIZE', (0, 1), (-1, -1), 10),
        ('GRID', (0, 0), (-1, -1), 1, colors.black)
    ]))
    story.append(bottom_table)
    story.append(Spacer(1, 8))
    
    
    
    # Lead Analysis Tables
    story.append(Paragraph("Lead Analysis", styles["Heading2"]))
    story.append(Spacer(1, 4))

    # Highest Potential Leads Table
    high_potential_leads = df[df['Conversion Probability'] > 0.75][['Name', 'Job title', 'Industry', 'Country', 'Conversion Probability']].sort_values('Conversion Probability', ascending=False).head(10)
    high_potential_leads['Conversion Probability'] = high_potential_leads['Conversion Probability'].apply(lambda x: f"{x:.1%}")
    story.append(Paragraph("Top 10 Highest Potential Leads (> 75% Conversion Probability)", styles["Heading3"]))
    story.append(Spacer(1, 2))
    if not high_potential_leads.empty:
        high_potential_data = [high_potential_leads.columns.tolist()] + high_potential_leads.values.tolist()
        high_potential_table = Table(high_potential_data, colWidths=[1.2*inch, 1.8*inch, 1.5*inch, 1.3*inch, 1.6*inch])
        high_potential_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#FFC400')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.black),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#fff8e1')),
            ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0,0), (-1,-1), 6),
            ('RIGHTPADDING', (0,0), (-1,-1), 6),
            ('ALIGN', (0, 0), (1, -1), 'LEFT'),  # Left align name and job title
        ]))
        story.append(high_potential_table)
    else:
        story.append(Paragraph("No high potential leads found based on the current filters.", styles["Normal"]))
    story.append(Spacer(1, 8))

    # Cold Leads for Review Table
    cold_leads = df[df['Conversion Probability'] < 0.2][['Name', 'Job title', 'Industry', 'Country', 'Conversion Probability']].sort_values('Conversion Probability', ascending=True).head(10)
    cold_leads['Conversion Probability'] = cold_leads['Conversion Probability'].apply(lambda x: f"{x:.1%}")
    story.append(Paragraph("Top 10 Cold Leads for Review (< 20% Conversion Probability)", styles["Heading3"]))
    story.append(Spacer(1, 2))
    if not cold_leads.empty:
        cold_data = [cold_leads.columns.tolist()] + cold_leads.values.tolist()
        cold_table = Table(cold_data, colWidths=[1.2*inch, 1.8*inch, 1.5*inch, 1.3*inch, 1.6*inch])
        cold_table.setStyle(TableStyle([
            ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#FF5630')),
            ('TEXTCOLOR', (0, 0), (-1, 0), colors.whitesmoke),
            ('ALIGN', (0, 0), (-1, -1), 'CENTER'),
            ('FONTNAME', (0, 0), (-1, 0), 'Helvetica-Bold'),
            ('FONTSIZE', (0, 0), (-1, 0), 12),
            ('BOTTOMPADDING', (0, 0), (-1, 0), 6),
            ('BACKGROUND', (0, 1), (-1, -1), colors.HexColor('#ffebee')),
            ('TEXTCOLOR', (0, 1), (-1, -1), colors.black),
            ('FONTNAME', (0, 1), (-1, -1), 'Helvetica'),
            ('FONTSIZE', (0, 1), (-1, -1), 10),
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
            ('LEFTPADDING', (0,0), (-1,-1), 6),
            ('RIGHTPADDING', (0,0), (-1,-1), 6),
            ('ALIGN', (0, 0), (1, -1), 'LEFT'),  # Left align name and job title
        ]))
        story.append(cold_table)
    else:
        story.append(Paragraph("No cold leads found based on the current filters.", styles["Normal"]))
    story.append(Spacer(1, 8))

    # Strategic Recommendations
    story.append(Paragraph("Strategic Recommendations", styles["Heading2"]))
    story.append(Spacer(1, 4))

    # Generate recommendations based on data
    recommendations = []
    
    # Top industry recommendation
    recommendations.append(
        f"• <b>Focus on {top_industry['Industry']}</b>: Allocate additional resources to this high-performing sector. "
        f"Consider developing specialized solutions or services for this industry." if top_industry['Industry'] != 'N/A' else "• No industry data available for top performing industry."
    )
    
    # High potential leads recommendation
    if high_potential > 0:
        recommendations.append(
            f"• <b>Prioritize High-Potential Leads</b>: Implement an immediate outreach program for the {high_potential:,} "
            f"high-potential leads identified in the analysis."
        )
    
    # Bottom industry recommendations
    weak_industries = industry_data[industry_data['Conversion Probability'] < 0.2]
    if not weak_industries.empty:
        recommendations.append(
            f"• <b>Review Underperforming Industries</b>: Develop targeted strategies for industries with conversion rates "
            f"below 20%. Consider market research to understand barriers to conversion."
        )
    
    # Overall conversion rate recommendation
    if avg_conversion < 0.5:
        recommendations.append(
            "• <b>Enhance Lead Qualification Process</b>: Review and optimize the lead scoring model to improve "
            "the overall quality of leads in the pipeline."
        )
    
    for rec in recommendations:
        story.append(Paragraph(rec, styles["Recommendation"]))
        story.append(Spacer(1, 2))
    
    story.append(Spacer(1, 8))
    
    # Next Steps
    story.append(Paragraph("Next Steps", styles["Heading2"]))
    story.append(Spacer(1, 4))
    
    next_steps = [
        "1. Review and prioritize the high-potential leads identified in this report",
        "2. Schedule strategy sessions for underperforming industries",
        "3. Develop targeted campaigns for top-performing industries",
        "4. Monitor conversion rates and adjust strategies accordingly"
    ]
    
    for step in next_steps:
        story.append(Paragraph(step, styles["Normal"]))
        story.append(Spacer(1, 2))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

