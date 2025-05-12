# faiss_engine.py
import faiss
import numpy as np
import json
from sentence_transformers import SentenceTransformer
from pathlib import Path

MODEL = SentenceTransformer("all-MiniLM-L6-v2")
OUTPUT_FOLDER = Path("outputs")
QNA_PATH = OUTPUT_FOLDER / "generated_qa.json"
FAISS_PATH = OUTPUT_FOLDER / "qa_index.faiss"
MAP_PATH = OUTPUT_FOLDER / "id_map.json"

def build_faiss_index():
    with open(QNA_PATH, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)

    questions = [item['instruction'] for item in qa_data]
    embeddings = MODEL.encode(questions, convert_to_numpy=True)

    index = faiss.IndexFlatL2(embeddings.shape[1])
    index.add(np.array(embeddings))
    faiss.write_index(index, str(FAISS_PATH))

    with open(MAP_PATH, 'w', encoding='utf-8') as f:
        json.dump(qa_data, f, ensure_ascii=False)

    print("✅ FAISS index rebuilt and saved.")

def load_faiss_index():
    index = faiss.read_index(str(FAISS_PATH))
    with open(MAP_PATH, 'r', encoding='utf-8') as f:
        qa_data = json.load(f)
    return index, qa_data
