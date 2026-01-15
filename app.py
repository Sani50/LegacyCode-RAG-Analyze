from sentence_transformers import SentenceTransformer
import faiss
import numpy as np
from flask import Flask, request, jsonify
import os

DATA_FILE = "Data/documents.txt"
INDEX_PATH = "faiss_index/index.faiss"

app = Flask(__name__)
model = SentenceTransformer("all-MiniLM-L6-v2")

def load_documents():
    with open(DATA_FILE, "r", encoding="utf-8") as f:
        return [line.strip() for line in f if line.strip()]

def build_index(docs):
    embeddings = model.encode(docs)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    faiss.write_index(index, INDEX_PATH)
    return index

def load_index():
    if os.path.exists(INDEX_PATH):
        return faiss.read_index(INDEX_PATH)
    return None

documents = load_documents()
index = load_index() or build_index(documents)

@app.route("/ask", methods=["POST"])
def ask():
    question = request.json.get("question")
    q_embedding = model.encode([question])
    D, I = index.search(np.array(q_embedding), k=3)

    results = [documents[i] for i in I[0]]
    return jsonify({
        "question": question,
        "answer_context": results
    })

if __name__ == "__main__":
    app.run(debug=True)
