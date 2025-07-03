import streamlit as st
import pandas as pd
from pathlib import Path
import rag_engine
from faiss_engine import load_faiss_index
from rag_engine import QNA_PATH
import time
from datetime import datetime

OUTPUT_FOLDER = Path("outputs")
DATASET_PATH = OUTPUT_FOLDER / "uploaded_dataset.csv"

USER_AVATAR_URL = "https://cdn-icons-png.flaticon.com/512/4140/4140048.png"
BOT_AVATAR_URL = "https://cdn-icons-png.flaticon.com/512/4712/4712105.png"

OPENAI_TOKEN_RATES = {
    "gpt-3.5-turbo": {"input": 0.50, "output": 1.50},  # per 1M tokens in USD
    "gpt-4": {"input": 30.00, "output": 60.00},  # per 1M tokens in USD
    "gpt-4o": {"input": 5.00, "output": 15.00},  # per 1M tokens in USD
}

def calculate_openai_cost(model_name, total_tokens):
    """
    Calculates the estimated cost for OpenAI API usage based on tokens and model rates.
    For simplicity, we'll use the input rate for total tokens.
    In a real application, you'd track input and output tokens separately.
    """
    rates = OPENAI_TOKEN_RATES.get(model_name, {"input": 0, "output": 0})
    cost = (total_tokens / 1_000_000) * rates["input"]
    return cost

def inject_css():
    with open("assistant.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

def show_assistant():
    inject_css()
    st.markdown("<h1 class='title'>🤖 AI Business Chat Assistant</h1>", unsafe_allow_html=True)

    if not DATASET_PATH.exists() or not QNA_PATH.exists():
        st.warning("⚠️ Please upload your dataset and generate Q&A pairs first.")
        return

    # === Enhanced Settings UI ===
    with st.expander("⚙️ AI Model Settings"): # Use st.expander to make settings collapsible
        st.markdown("### LLM Source Selection")
        llm_choice = st.selectbox(
            "Choose LLM Source:",
            options=["openai", "local"], 
            index=0, # Default to 'openai'
            help="Select between OpenAI (cloud-based) or a local Llama model (requires local server).",
            key="llm_source_select" # Added a key for uniqueness
        )

        openai_model = None
        if llm_choice == "openai":
            st.markdown("### OpenAI Model Selection")
            openai_model = st.selectbox(
                "Select OpenAI Model:",
                options=["gpt-4o", "gpt-3.5-turbo", "gpt-4"], # Prioritize newest/most common models
                index=0, # Default to 'gpt-4o'
                help="Choose the specific OpenAI model for your queries. Different models have different capabilities and costs.",
                key="openai_model_select" # Added a key for uniqueness
            )
        st.markdown("---") # Horizontal line for separation within the expander

    # === Load FAISS index
    try:
        faiss_index, qa_data = load_faiss_index()
    except:
        st.error("❌ FAISS index not found. Please regenerate Q&A first.")
        return

    # === Initialize messages
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # === Display history
    with st.container():
        for msg in st.session_state.messages:
            is_user = msg["role"] == "user"
            avatar = USER_AVATAR_URL if is_user else BOT_AVATAR_URL
            alignment = "right" if is_user else "left"
            bubble_class = "user-bubble" if is_user else "bot-bubble"
            
            # Construct meta info string
            meta_info = []
            if msg.get("meta"):
                if msg["meta"].get("duration"):
                    meta_info.append(f"⏱ {msg['meta']['duration']}s")
                if msg["meta"].get("cost") is not None: # Check for None explicitly
                    meta_info.append(f"💰 ${msg['meta']['cost']:.4f} ({msg['meta']['tokens']} tokens)")
            
            meta_display = ""
            if meta_info:
                meta_display = " — " + " — ".join(meta_info)

            st.markdown(f"""
                <div class='message-row {alignment}'>
                    <img src='{avatar}' class='avatar'/>
                    <div>
                        <div class='bubble {bubble_class}'>{msg['content']}</div>
                        <div class='meta'>🕒 {msg['timestamp']}{meta_display}</div>
                    </div>
                </div>""", unsafe_allow_html=True)

    # === Clear conversation
    with st.container():
        if st.button("Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # === Chat input
    user_question = st.chat_input("💬 Enter your question:")
    if user_question:
        timestamp_user = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.messages.append({
            "role": "user",
            "content": user_question,
            "timestamp": timestamp_user
        })

        with st.spinner("Thinking... 🤖"):
            start = time.time()
            matched_answer, similarity_score = rag_engine.retrieve_best_context(
                user_question, faiss_index, qa_data
            )

            final_answer = ""
            total_tokens_used = None
            cost = None

            if similarity_score < 0.4:
                final_answer = "🤖 I couldn't find a relevant answer in the knowledge base. Try rephrasing your question."
            else:
                # Capture total_tokens_used from rag_engine.call_llm
                final_answer, total_tokens_used, _ = rag_engine.call_llm( 
                    matched_answer,
                    user_question,
                    llm_source=llm_choice,
                    openai_model=openai_model
                )

            duration = time.time() - start

            # Calculate cost if OpenAI is selected and tokens are available
            if llm_choice == "openai" and total_tokens_used is not None:
                cost = calculate_openai_cost(openai_model, total_tokens_used)

        timestamp_assistant = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        
        # Prepare meta dictionary including duration, cost, and tokens if available
        message_meta = {
            "duration": f"{duration:.2f}"
        }
        if cost is not None:
            message_meta["cost"] = cost
            message_meta["tokens"] = total_tokens_used

        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer.strip(),
            "timestamp": timestamp_assistant,
            "meta": message_meta # Store meta info here
        })
        st.rerun()