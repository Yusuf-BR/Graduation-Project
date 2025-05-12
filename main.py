import streamlit as st
import pandas as pd
from pathlib import Path
from streamlit_option_menu import option_menu

from B2b_Qa_Generator import generate_professional_b2b_qa
import Dashboard
import Assistant
import ML_workflow
from Raw_ML import show_raw_predictions
import evaluate_full

# === Streamlit page config ===
st.set_page_config(page_title="B2B Lead Assistant", layout="wide")

# === Define paths ===
OUTPUT_FOLDER = Path("outputs")
OUTPUT_FOLDER.mkdir(exist_ok=True)
QNA_OUTPUT_JSON = OUTPUT_FOLDER / "generated_qa.json"
UPLOADED_CSV_PATH = OUTPUT_FOLDER / "uploaded_dataset.csv"

# === Sidebar navigation with option_menu ===
with st.sidebar:
    selected = option_menu(
        "📊 B2B Lead Assistant",
        ["Upload Dataset", "Dashboard", "Assistant", "ML workflow",  "Data predictions"],
        icons=["upload", "bar-chart", "robot", "cpu",  "graph-up"],
        default_index=0
    )

# === Page Routing ===
if selected == "Upload Dataset":
    st.header("📂 Upload your ML Output Dataset")

    uploaded_file = st.file_uploader("Upload your processed ML output CSV", type=["csv"])

    if uploaded_file is not None:
        with st.spinner("Saving file and generating Q&A pairs..."):
            df = pd.read_csv(uploaded_file)
            df.to_csv(UPLOADED_CSV_PATH, index=False)

            generate_professional_b2b_qa(input_csv_path=UPLOADED_CSV_PATH, output_json_path=QNA_OUTPUT_JSON)

        st.success("✅ Dataset uploaded and Q&A generated successfully!")
        st.download_button(
            label="📥 Download Generated Q&A JSON",
            data=open(QNA_OUTPUT_JSON, 'rb').read(),
            file_name='generated_qa.json',
            mime='application/json'
        )

        st.markdown("---")
        st.info("Proceed to the Dashboard or Assistant Chat using the sidebar.")
    else:
        st.warning("⚠️ Please upload a CSV file to continue.")

elif selected == "Dashboard":
    Dashboard.show_dashboard()

elif selected == "Assistant":
    Assistant.show_assistant()

elif selected == "ML workflow":
    ML_workflow.run_xgboost_lead_scoring()

elif selected == "Raw_ML":
    show_raw_predictions()

elif selected == "Data predictions":
    evaluate_full.evaluate_model_on_full_dataset()
