"""Search with BGE-small, fall back to BM25. Run from the repo root."""
import json, os, sys, threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
from common import iter_corpus
from retrievers import BM25
from query_transforms import strip_html, normalize_whitespace

PREFIX = "Represent this sentence for searching relevant passages: "
TIMEOUT_S = float(os.environ.get("DENSE_TIMEOUT", "1.5"))
CACHE_SIZE = int(os.environ.get("CACHE_SIZE", "10000"))
MODEL_SLOTS = int(os.environ.get("MODEL_SLOTS", "4"))   # max model calls running at once
DEVICE = os.environ.get("DEVICE", "cpu")   # cpu = same as the cloud

index = Path("index/economics")
emb = np.load(index / "embeddings.npy")
chunk_docs = np.load(index / "chunk_docs.npy")
doc_ids = json.loads((index / "doc_ids.json").read_text(encoding="utf-8"))
texts = {d: normalize_whitespace(strip_html(t)) for d, t in iter_corpus("economics")}

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)
model.encode("warmup")
bm25 = BM25(texts, k1=1.5, b=0.8)

pool = ThreadPoolExecutor(max_workers=MODEL_SLOTS)
_slots = threading.BoundedSemaphore(MODEL_SLOTS)
_cache, _lock = OrderedDict(), threading.Lock()
stats = {"bge": 0, "bm25": 0, "cache_hits": 0}
model_enabled = not os.environ.get("MODEL_OFF")

def set_model(enabled: bool):
    global model_enabled
    model_enabled = enabled

def dense(query, k):
    if not model_enabled:
        raise RuntimeError("model switched off")
    q = model.encode(PREFIX + query, normalize_embeddings=True)
    scores = np.full(len(doc_ids), -np.inf, dtype=np.float32)
    np.maximum.at(scores, chunk_docs, emb @ q)  # best chunk per document
    return [(doc_ids[i], float(scores[i])) for i in np.argsort(-scores)[:k]]

def _dense_slot(query, k):
    try:
        return dense(query, k)
    finally:
        _slots.release()   # freed when the work really finishes, even if the caller gave up

def search(query, k=10):
    query = normalize_whitespace(strip_html(query))
    key = (query.lower(), k)
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            stats["cache_hits"] += 1
            return "bge", _cache[key]
    try:
        if not model_enabled:
            raise RuntimeError("model switched off")
        if not _slots.acquire(blocking=False):
            raise RuntimeError("model busy")          # reject fast, don't queue
        try:
            future = pool.submit(_dense_slot, query, k)
        except Exception:
            _slots.release()
            raise
        results = future.result(timeout=TIMEOUT_S)
        with _lock:
            if CACHE_SIZE > 0:
                _cache[key] = results
                if len(_cache) > CACHE_SIZE:
                    _cache.popitem(last=False)
            stats["bge"] += 1
        return "bge", results
    except (FTimeout, Exception) as error:
        print("Using backup:", repr(error))
        with _lock:
            stats["bm25"] += 1
        return "bm25", bm25.search({"q": query}, k)["q"]

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): "):
        used, results = search(question)
        print("Answered by:", used)
        for doc_id, score in results:
            print(f"- {doc_id} ({score:.3f}): {texts[doc_id][:100]}")