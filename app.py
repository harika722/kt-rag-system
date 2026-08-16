import os
import re
from flask import Flask, request, jsonify, render_template
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

KT_FILE = os.path.join(os.path.dirname(__file__), "sample_kt.txt")


def load_and_chunk(filepath, chunk_size=4, overlap=1):
    """Split the KT document into overlapping paragraph-based chunks."""
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    # Split into paragraphs (non-empty lines grouped by blank lines / numbered sections)
    raw_blocks = re.split(r"\n\s*\n", text.strip())
    blocks = [b.strip() for b in raw_blocks if b.strip()]

    chunks = []
    step = max(chunk_size - overlap, 1)
    for i in range(0, len(blocks), step):
        chunk = "\n\n".join(blocks[i:i + chunk_size])
        if chunk:
            chunks.append(chunk)
    return chunks


# Build the retrieval index once at startup
CHUNKS = load_and_chunk(KT_FILE)
vectorizer = TfidfVectorizer(stop_words="english")
chunk_vectors = vectorizer.fit_transform(CHUNKS)


def retrieve(query, top_k=3):
    query_vec = vectorizer.transform([query])
    scores = cosine_similarity(query_vec, chunk_vectors).flatten()
    ranked_idx = scores.argsort()[::-1][:top_k]
    results = []
    for idx in ranked_idx:
        if scores[idx] > 0:
            results.append({"chunk": CHUNKS[idx], "score": float(scores[idx])})
    return results


def build_answer(query, retrieved):
    """Simple extractive answer: stitch together the top retrieved chunks."""
    if not retrieved:
        return "I couldn't find anything relevant to that question in the KT document."
    answer = "Based on the KT document, here's what I found:\n\n"
    for i, r in enumerate(retrieved, 1):
        answer += f"[Source {i}, relevance {r['score']:.2f}]\n{r['chunk']}\n\n"
    return answer.strip()


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/health")
def health():
    return jsonify({"status": "ok", "chunks_indexed": len(CHUNKS)})


@app.route("/ask", methods=["POST"])
def ask():
    data = request.get_json(silent=True) or {}
    query = data.get("question", "").strip()
    if not query:
        return jsonify({"error": "Please provide a 'question' field."}), 400

    retrieved = retrieve(query, top_k=3)
    answer = build_answer(query, retrieved)

    return jsonify({
        "question": query,
        "answer": answer,
        "sources": retrieved
    })


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
