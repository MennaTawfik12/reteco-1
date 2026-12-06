import json, os, random
import pytrec_eval  # provided by pytrec-eval-terrier on Windows

DATA = os.environ.get("RETECO_DATA", "reteco_data")

def set_seed(seed=42):
    random.seed(seed)

def _jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

def _dir(domain):
    return os.path.join(DATA, "track1_tempo", domain)

def load_corpus(domain):
    """{doc_id: text}"""
    out = {}
    for d in _jsonl(os.path.join(_dir(domain), "documents.jsonl")):
        out[d.get("id", d.get("doc_id"))] = d["content"]
    return out
def iter_corpus(domain):
    """Yield (document_id, text) one document at a time."""
    path = os.path.join(_dir(domain), "documents.jsonl")

    with open(path, encoding="utf-8") as file:
        for line in file:
            if line.strip():
                document = json.loads(line)
                doc_id = document.get("id", document.get("doc_id"))
                yield doc_id, document["content"]
def load_topics_1a(domain, split):
    """[(topic_id, query_text)] -- topic id is the query id."""
    rows = _jsonl(os.path.join(_dir(domain), f"examples_{split}.jsonl"))
    return [(r["id"], r["query"]) for r in rows]

def load_topics_1b(domain, split):
    """[(step_id, query_text, step_instruction)] -- one per step."""
    rows = _jsonl(os.path.join(_dir(domain), f"steps_{split}.jsonl"))
    return [(s["step_id"], r["query"], s["step_instruction"])
            for r in rows for s in r["steps"]]

def load_qrels(domain, split, subtrack):
    name = f"qrels_{split}.txt" if subtrack == "1a" else f"qrels_steps_{split}.txt"
    qrels = {}
    with open(os.path.join(_dir(domain), name), encoding="utf-8") as f:
        for ln in f:
            if ln.strip():
                q, _, d, r = ln.split()
                qrels.setdefault(q, {})[d] = int(r)
    return qrels

def write_run(run, path, tag):
    """run = {topic_id: [(doc_id, score), ...]}"""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for q, docs in run.items():
            seen, rank = set(), 0
            for d, s in sorted(docs, key=lambda x: -x[1]):
                if d in seen:
                    continue
                seen.add(d)
                rank += 1
                f.write(f"{q} Q0 {d} {rank} {s:.6f} {tag}\n")

def ndcg10(run, qrels):
    """Macro-average nDCG@10 over all qrels topics (missing topic = 0)."""
    r = {q: {d: float(s) for d, s in docs} for q, docs in run.items() if q in qrels}
    ev = pytrec_eval.RelevanceEvaluator(qrels, {"ndcg_cut.10"})
    res = ev.evaluate(r) if r else {}
    return sum(res.get(q, {}).get("ndcg_cut_10", 0.0) for q in qrels) / len(qrels)
