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

def inject_css():
    with open("assistant.css") as f:
        st.markdown(f"<style>{f.read()}</style>", unsafe_allow_html=True)

def show_assistant():
    inject_css()
    st.markdown("<h1 class='title'>🤖 AI Business Chat Assistant</h1>", unsafe_allow_html=True)

    if not DATASET_PATH.exists() or not QNA_PATH.exists():
        st.warning("⚠️ Please upload your dataset and generate Q&A pairs first.")
        return

    # === Section: Settings ===
    with st.container():
        st.subheader("⚙️ Settings")
        col1, col2 = st.columns([1, 3])
        with col1:
            st.markdown("**LLM Source**")
        with col2:
            llm_choice = st.radio("", ["local", "openai"], horizontal=True, label_visibility="collapsed")

        openai_model = None
        if llm_choice == "openai":
            st.markdown("**OpenAI Model**")
            openai_model = st.radio("", ["gpt-4", "gpt-3.5-turbo"], horizontal=True, label_visibility="collapsed")

        st.divider()

    # === Load FAISS index
    try:
        faiss_index, qa_data = load_faiss_index()
    except:
        st.error("❌ FAISS index not found. Please regenerate Q&A first.")
        return

    # === Conversation Init
    if "messages" not in st.session_state:
        st.session_state.messages = []

    # === Conversation History Display
    with st.container():
        for msg in st.session_state.messages:
            is_user = msg["role"] == "user"
            avatar = USER_AVATAR_URL if is_user else BOT_AVATAR_URL
            alignment = "right" if is_user else "left"
            bubble_class = "user-bubble" if is_user else "bot-bubble"
            st.markdown(f"""
                <div class='message-row {alignment}'>
                    <img src='{avatar}' class='avatar'/>
                    <div>
                        <div class='bubble {bubble_class}'>{msg['content']}</div>
                        <div class='meta'>🕒 {msg['timestamp']}"""
                        + (f" — ⏱ {msg['meta']['duration']}s — 💰 {msg['meta']['cost']}" if msg.get("meta") else "") +
                "</div></div></div>", unsafe_allow_html=True)

    # === Clear Button
    with st.container():
        if st.button("🧹 Clear Conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # === Chat Input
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
            matched_question, matched_answer, full_context, similarity_score = rag_engine.retrieve_best_context(
                user_question, faiss_index, qa_data
            )

            if matched_question is None:
                final_answer = "🤖 I couldn't find a relevant answer in the knowledge base. Try rephrasing your question."
                token_usage = None
            else:
                final_answer, token_usage = rag_engine.call_llm(
                    full_context,
                    user_question,
                    llm_source=llm_choice,
                    openai_model=openai_model
                )

            duration = time.time() - start
            cost_display = "Local = $0"
            if token_usage and llm_choice == "openai":
                in_tok = token_usage.get("prompt_tokens", 0)
                out_tok = token_usage.get("completion_tokens", 0)
                if openai_model == "gpt-4":
                    cost = in_tok * 0.01 / 1000 + out_tok * 0.03 / 1000
                else:
                    cost = in_tok * 0.0005 + out_tok * 0.0015 / 1000
                cost_display = f"${cost:.5f}"

        timestamp_assistant = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        st.session_state.messages.append({
            "role": "assistant",
            "content": final_answer.strip(),
            "timestamp": timestamp_assistant,
            "meta": {
                "duration": f"{duration:.2f}",
                "cost": cost_display
            }
        })
        st.rerun()
