from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
import json
from pathlib import Path
import requests
import openai
import os
from dotenv import load_dotenv

# === Load environment variables ===
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# === Paths ===
OUTPUT_FOLDER = Path("outputs")
QNA_PATH = OUTPUT_FOLDER / "generated_qa.json"
FAISS_PATH = OUTPUT_FOLDER / "qa_index.faiss"
ID_MAP_PATH = OUTPUT_FOLDER / "id_map.json"

# === Load model once ===
model = SentenceTransformer('all-MiniLM-L6-v2')

# === Load Q&A metadata (answers) ===
def load_qa_data():
    with open(ID_MAP_PATH, 'r', encoding='utf-8') as file:
        return json.load(file)

# === Load FAISS index ===
def load_faiss_index():
    return faiss.read_index(str(FAISS_PATH)), load_qa_data()

# === FAISS-based best match ===
def retrieve_best_context(user_question, faiss_index, qa_data, threshold=0.4):
    user_embedding = model.encode([user_question])
    D, I = faiss_index.search(np.array(user_embedding), k=1)
    best_idx = int(I[0][0])
    best_score = 1 - (D[0][0] / 2)

    if best_score < threshold:
        return None, None, None, best_score

    best_qa = qa_data[best_idx]
    return best_qa['instruction'], best_qa['output'], best_qa, best_score

# === Unified LLM call (OpenAI or Local) ===
def call_llm(context, user_question, llm_source="local", openai_model="gpt-4"):
    simple_keywords = ["email", "linkedin", "profile", "company name", "job title", "link", "contact", "website", "name", "company"]
    strategic_keywords = ["company size","conversion", "lead", "targeting", "prospect", "priority", "success rate", "trend", "performance", "forecast", "potential", "recommend", "client", "improve"]

    question_lower = user_question.lower()
    is_simple = any(k in question_lower for k in simple_keywords)
    is_strategic = any(k in question_lower for k in strategic_keywords)

    if is_simple and not is_strategic:
        user_instruction = (
            f"You are acting as a business analyst assistant.\n"
            f"Using the context below, provide a short, clear, and direct response to the question.\n"
            f"Do not suggest any recommendations or add commentary.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{user_question}"
        )
    else:
        user_instruction = (
            f"You are a B2B strategy consultant.\n"
            f"Analyze the context below and answer the question in a natural and professional tone.\n"
            f"Rephrase the information clearly without copying it directly.\n"
            f"If applicable, add a short, structured section titled 'Strategic Recommendations' with clear, high-level suggestions.\n"
            f"Keep the recommendations realistic and business-focused.\n\n"
            f"Context:\n{context}\n\n"
            f"Question:\n{user_question}"
        )

    messages = [
        {
            "role": "system",
            "content": (
                "You are a professional B2B business consultant.\n"
                "Always provide clear, realistic, and professional responses.\n"
                "Avoid repeating the context verbatim. Never use emojis. Keep responses factual and advisory."
            )
        },
        {
            "role": "user",
            "content": user_instruction
        }
    ]

    if llm_source == "openai":
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=openai_model or "gpt-4",
            messages=messages,
            temperature=0.0,
            max_tokens=900
        )
        usage = response.usage.to_dict() if response.usage else None
        return response.choices[0].message.content.strip(), usage

    else:  # Local model
        url = "http://localhost:1234/v1/chat/completions"
        headers = {"Content-Type": "application/json"}
        payload = {
            "model": "meta-llama-3.1-8b-instruct",
            "stop": ["|", "END"],
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 900
        }
        response = requests.post(url, headers=headers, json=payload)
        response.raise_for_status()
        result = response.json()
        return result['choices'][0]['message']['content'].strip(), None
