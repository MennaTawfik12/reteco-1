"""Step 1: embed one domain once and save it. Run from the repo root."""
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, "src")
from common import iter_corpus
from dense_retriever import ChunkedDense
from query_transforms import strip_html, normalize_whitespace

out = Path("index/economics")
out.mkdir(parents=True, exist_ok=True)

def clean_corpus():
    for doc_id, text in iter_corpus("economics"):
        yield doc_id, normalize_whitespace(strip_html(text))

r = ChunkedDense(clean_corpus, model_name="BAAI/bge-small-en-v1.5", batch_size=32)
np.save(out / "embeddings.npy", r.chunk_embeddings)
np.save(out / "chunk_docs.npy", r.chunk_doc_indices)
(out / "doc_ids.json").write_text(json.dumps(r.doc_ids), encoding="utf-8")
print("Saved", len(r.doc_ids), "documents")
r.close()