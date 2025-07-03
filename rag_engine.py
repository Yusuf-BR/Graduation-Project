import re
import openai
import requests
import os
import faiss
import numpy as np
import json
from dotenv import load_dotenv
from pathlib import Path
from sentence_transformers import SentenceTransformer

# === Load environment ===
load_dotenv()
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")

# === Paths ===
OUTPUT_FOLDER = Path("outputs")
FAISS_PATH = OUTPUT_FOLDER / "qa_index.faiss"
ID_MAP_PATH = OUTPUT_FOLDER / "id_map.json"
QNA_PATH = OUTPUT_FOLDER / "generated_qa.json"

# === Load model
model = SentenceTransformer('all-MiniLM-L6-v2')

# === Load Q&A metadata
def load_qa_data():
    with open(ID_MAP_PATH, 'r', encoding='utf-8') as f:
        return json.load(f)

def load_faiss_index():
    return faiss.read_index(str(FAISS_PATH)), load_qa_data()

# === Retrieve best clean answer
def retrieve_best_context(user_question, faiss_index, qa_data, threshold=0.4):
    embedding = model.encode([user_question])
    D, I = faiss_index.search(np.array(embedding), k=1)
    best_idx = int(I[0][0])
    score = 1 - (D[0][0] / 2)

    if score < threshold:
        return "The requested information was not found in the available data.", score

    raw_output = qa_data[best_idx]['output']
    first_answer = re.split(r"(?:^|\n)###", raw_output)[0].strip()
    return first_answer, score

# === Call LLM
def call_llm(context, question, llm_source="local", openai_model="gpt-4"):
    """
    Calls the specified LLM (OpenAI or local Llama) with the given context and question.
    Returns the generated answer and, for OpenAI, the total tokens used.
    """
    if not context or context == "The requested information was not found in the available data.":
        return "The requested information is not available in the current dataset.", None, None # Return answer, tokens, cost (cost will be calculated in Assistant.py)

    simple_keywords = ["email", "linkedin", "profile", "company name", "job title", "link", "contact", "website", "name", "company"]
    strategic_keywords = ["conversion", "recommend", "priority", "forecast", "target", "potential"]

    q_lower = question.lower()
    is_simple = any(k in q_lower for k in simple_keywords)
    is_strategic = any(k in q_lower for k in strategic_keywords)

    if is_simple and not is_strategic:
        url_match = re.search(r"(https?://[^\s]+)", context)
        if url_match:
            return f"Here's the link you requested: {url_match.group(1)}", None, None # Return answer, tokens, cost
        return context.strip(), None, None # Return answer, tokens, cost

    # === Structured Prompt with safe end marker
    prompt = (
    f"You are a B2B strategy assistant. Based on the context below, answer the question in a natural, professional tone — as if you're speaking to a business client.\n\n"
    f"Use this format:\n\n"
    f"Answer:\n<One insightful sentence with a human tone, highlighting key value or risk.>\n\n"
    f"Strategic Recommendations:\n"
    f"1. <Begin with a business verb and provide a clear, actionable, and realistic recommendation.>\n"
    f"2. <Same style.>\n"
    f"3. <Optional third.>\n"
    f"4. <Optional fourth.>\n\n"
    f"End your response with <|stop|> and do not continue after that. Do NOT use code, markdown, filler, or robotic phrasing.\n\n"
    f"Context:\n{context}\n\n"
    f"Question:\n{question}"
)


    messages = [
        {
            "role": "system",
            "content": (
                "You are a concise business assistant. Return a clear answer and up to 4 numbered strategic recommendations. "
                "Never include code, markdown, repetition, or unnecessary commentary."
            )
        },
        {"role": "user", "content": prompt}
    ]

    text = ""
    total_tokens = None # Initialize total_tokens to None

    # === LLM call
    if llm_source == "openai":
        client = openai.OpenAI(api_key=OPENAI_API_KEY)
        response = client.chat.completions.create(
            model=openai_model,
            messages=messages,
            temperature=0.4,
            max_tokens=500,
            stop=["<|stop|>"]
        )
        text = response.choices[0].message.content.strip()
        if response.usage:
            total_tokens = response.usage.total_tokens # Capture total tokens used
    else:
        url = "http://localhost:1234/v1/chat/completions"
        payload = {
            "model": "meta-llama-3.1-8b-instruct",
            "messages": messages,
            "temperature": 0.0,
            "max_tokens": 500,
            "stop": ["<|stop|>"]
        }
        r = requests.post(url, headers={"Content-Type": "application/json"}, json=payload)
        r.raise_for_status()
        text = r.json()['choices'][0]['message']['content'].strip()

    # === Stop at safe token
    text = text.split("<|stop|>")[0].strip()

    # === Extract answer and recs
    match = re.search(r"(?i)Answer:\s*(.*?)\s*(Strategic Recommendations:|$)", text, re.DOTALL)
    recommendations = re.search(r"(?i)Strategic Recommendations:\s*(.+)", text, re.DOTALL)

    answer = match.group(1).strip().capitalize() if match else ""
    if answer and not answer.endswith("."):
        answer += "."

    recs = recommendations.group(1).strip() if recommendations else ""
    recs = re.sub(r"(5\..+)", "", recs, flags=re.DOTALL)  # truncate overflow
    recs = re.sub(r"^\s*[-•]\s*", "1. ", recs, flags=re.MULTILINE)
    recs = re.sub(r"\n{2,}", "\n", recs).strip()

    final = f"Answer:\n{answer}"
    if recs:
        final += f"\n\nStrategic Recommendations:\n{recs}"

    return final.strip(), total_tokens, None # Return answer, total_tokens, and None for cost (calculated in Assistant.py)
