"""Step 2: search with BGE-small, fall back to BM25. Run from the repo root."""
import json, os, sys
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
from common import iter_corpus
from retrievers import BM25
from query_transforms import strip_html, normalize_whitespace

PREFIX = "Represent this sentence for searching relevant passages: "

index = Path("index/economics")
emb = np.load(index / "embeddings.npy")
chunk_docs = np.load(index / "chunk_docs.npy")
doc_ids = json.loads((index / "doc_ids.json").read_text(encoding="utf-8"))
texts = {d: normalize_whitespace(strip_html(t)) for d, t in iter_corpus("economics")}

model = SentenceTransformer("BAAI/bge-small-en-v1.5")
bm25 = BM25(texts, k1=1.5, b=0.8)

def dense(query, k):
    if os.environ.get("MODEL_OFF"):
        raise RuntimeError("model switched off")
    q = model.encode(PREFIX + query, normalize_embeddings=True)
    scores = np.full(len(doc_ids), -np.inf, dtype=np.float32)
    np.maximum.at(scores, chunk_docs, emb @ q)  # best chunk per document
    return [(doc_ids[i], float(scores[i])) for i in np.argsort(-scores)[:k]]

def search(query, k=10):
    query = normalize_whitespace(strip_html(query))
    try:
        return "bge", dense(query, k)
    except Exception as error:
        print("Using backup:", error)
        return "bm25", bm25.search({"q": query}, k)["q"]

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): "):
        used, results = search(question)
        print("Answered by:", used)
        for doc_id, score in results:
            print(f"- {doc_id} ({score:.3f}): {texts[doc_id][:100]}")