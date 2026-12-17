"""Search with BGE-small, fall back to BM25. Run from the repo root."""
import json, os, sys, threading
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FTimeout
from pathlib import Path
import numpy as np
import torch
from sentence_transformers import SentenceTransformer

sys.path.insert(0, "src")
from common import iter_corpus
from retrievers import BM25
from query_transforms import strip_html, normalize_whitespace

PREFIX = "Represent this sentence for searching relevant passages: "
TIMEOUT_S = float(os.environ.get("DENSE_TIMEOUT", "1.5"))
CACHE_SIZE = int(os.environ.get("CACHE_SIZE", "10000"))
MODEL_SLOTS = int(os.environ.get("MODEL_SLOTS", "2"))        # model calls running at once
SLOT_WAIT_S = float(os.environ.get("SLOT_WAIT", "0.5"))      # how long a request waits for a slot
TORCH_THREADS = int(os.environ.get("TORCH_THREADS", "2"))    # CPU threads per model call
BM25_MAX_WORDS = int(os.environ.get("BM25_MAX_WORDS", "40")) # keeps the fallback cheap
DEVICE = os.environ.get("DEVICE", "cpu")   # cpu = same as the cloud

torch.set_num_threads(TORCH_THREADS)

index = Path("index/economics")
emb = np.load(index / "embeddings.npy")
chunk_docs = np.load(index / "chunk_docs.npy")
doc_ids = json.loads((index / "doc_ids.json").read_text(encoding="utf-8"))
texts = {d: normalize_whitespace(strip_html(t)) for d, t in iter_corpus("economics")}

# Fast scoring path: if chunks are stored grouped by document (0,0,0,1,1,2,...),
# a segmented max replaces the slow np.maximum.at.
_chg = np.diff(chunk_docs)
_starts = np.flatnonzero(np.r_[True, _chg != 0])
FAST = bool(np.all(_chg >= 0)) and len(_starts) == len(doc_ids) \
       and np.array_equal(chunk_docs[_starts], np.arange(len(doc_ids)))
print("fast scoring path:", FAST)

model = SentenceTransformer("BAAI/bge-small-en-v1.5", device=DEVICE)
model.encode("warmup")
bm25 = BM25(texts, k1=1.5, b=0.8)

pool = ThreadPoolExecutor(max_workers=MODEL_SLOTS)
_slots = threading.BoundedSemaphore(MODEL_SLOTS)
_lock = threading.Lock()
_cache, _fb_cache = OrderedDict(), OrderedDict()
stats = {"bge": 0, "bm25": 0, "cache_hits": 0, "last_error": ""}
model_enabled = not os.environ.get("MODEL_OFF")

def set_model(enabled: bool):
    global model_enabled
    model_enabled = enabled

def _get(cache, key):
    with _lock:
        if key in cache:
            cache.move_to_end(key)
            return cache[key]
    return None

def _put(cache, key, value):
    if CACHE_SIZE <= 0:
        return
    with _lock:
        cache[key] = value
        if len(cache) > CACHE_SIZE:
            cache.popitem(last=False)

def dense(query, k):
    if not model_enabled:
        raise RuntimeError("model switched off")
    q = model.encode(PREFIX + query, normalize_embeddings=True)
    sim = emb @ q
    if FAST:
        scores = np.maximum.reduceat(sim, _starts).astype(np.float32)
    else:
        scores = np.full(len(doc_ids), -np.inf, dtype=np.float32)
        np.maximum.at(scores, chunk_docs, sim)  # best chunk per document
    if k < len(scores):
        top = np.argpartition(-scores, k)[:k]
        top = top[np.argsort(-scores[top])]
    else:
        top = np.argsort(-scores)[:k]
    return [(doc_ids[i], float(scores[i])) for i in top]

def _dense_slot(query, k):
    try:
        return dense(query, k)
    finally:
        _slots.release()   # freed when the work really finishes, even if the caller gave up

def search(query, k=10):
    query = normalize_whitespace(strip_html(query))
    key = (query.lower(), k)
    hit = _get(_cache, key)
    if hit is not None:
        with _lock:
            stats["cache_hits"] += 1
        return "bge", hit
    try:
        if not model_enabled:
            raise RuntimeError("model switched off")
        if not _slots.acquire(timeout=SLOT_WAIT_S):
            raise RuntimeError("model busy")
        try:
            future = pool.submit(_dense_slot, query, k)
        except Exception:
            _slots.release()
            raise
        results = future.result(timeout=TIMEOUT_S)
        _put(_cache, key, results)
        with _lock:
            stats["bge"] += 1
        return "bge", results
    except (FTimeout, Exception) as error:
        hit = _get(_fb_cache, key)
        if hit is None:
            short = " ".join(query.split()[:BM25_MAX_WORDS])
            hit = bm25.search({"q": short}, k)["q"]
            _put(_fb_cache, key, hit)
        with _lock:
            stats["bm25"] += 1
            stats["last_error"] = repr(error)
        return "bm25", hit

if __name__ == "__main__":
    while question := input("\nQuestion (Enter to quit): "):
        used, results = search(question)
        print("Answered by:", used)
        for doc_id, score in results:
            print(f"- {doc_id} ({score:.3f}): {texts[doc_id][:100]}")