import argparse, csv, json, os, subprocess, time
from common import *
from retrievers import BM25
from query_transforms import strip_html, normalize_whitespace, identity
from dense_retriever import DenseE5, ChunkedDense
p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
cfg = json.load(open(p.parse_args().config))
set_seed(cfg.get("seed", 42))

def transform(text):
    if cfg.get("strip_html", False):
        text = strip_html(text)
    if cfg.get("normalize_whitespace", False):
        text = normalize_whitespace(text)
    return text
corpus = load_corpus(cfg["domain"])

if cfg.get("strip_html_documents", False) or cfg.get(
    "normalize_whitespace_documents", False
):
    cleaned_corpus = {}
    for doc_id, text in corpus.items():
        if cfg.get("strip_html_documents", False):
            text = strip_html(text)
        if cfg.get("normalize_whitespace_documents", False):
            text = normalize_whitespace(text)
        cleaned_corpus[doc_id] = text
    corpus = cleaned_corpus

retriever_type = cfg.get("retriever", "bm25")

if retriever_type == "bm25":
    retriever = BM25(corpus, k1=cfg.get("k1", 0.9), b=cfg.get("b", 0.4))
elif retriever_type == "e5":
    retriever = DenseE5(
        corpus,
        model_name=cfg.get("model_name", "intfloat/e5-small-v2"),
        batch_size=cfg.get("batch_size", 32),
    )
elif retriever_type in {"e5_chunked", "dense_chunked"}:
    retriever = ChunkedDense(
        corpus,
        model_name=cfg.get("model_name", "intfloat/e5-small-v2"),
        batch_size=cfg.get("batch_size", 32),
        chunk_tokens=cfg.get("chunk_tokens", 450),
        overlap_tokens=cfg.get("overlap_tokens", 64),
        query_prefix=cfg.get("query_prefix", "query: "),
        passage_prefix=cfg.get("passage_prefix", "passage: "),
    )
else:
    raise ValueError(f"Unknown retriever: {retriever_type}")
qrels = load_qrels(cfg["domain"], cfg["split"], cfg["subtrack"])

if cfg["subtrack"] == "1a":
    topics = {t: transform(q) for t, q in load_topics_1a(cfg["domain"], cfg["split"])}
else:
    topics = {t: transform(q) + " " + s for t, q, s in load_topics_1b(cfg["domain"], cfg["split"])}

run = retriever.search(topics)
score = ndcg10(run, qrels)
write_run(run, f"runs/{cfg['name']}.trec", cfg["name"])

os.makedirs("results", exist_ok=True)
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                     capture_output=True, text=True).stdout.strip()
with open("results/results.csv", "a", newline="") as f:
    csv.writer(f).writerow([time.strftime("%F %T"), cfg["name"], cfg["subtrack"],
                            cfg["domain"], cfg["split"], f"{score:.4f}", git])
print(cfg["name"], cfg["subtrack"], cfg["split"], f"nDCG@10={score:.4f}")