"""Step R3: rerank the saved BM25 candidates with a cross-encoder (runs on CPU).

Usage (from the project root):
  python src\\rerank_ce.py --split dev --limit 5        # quick speed test, 5 steps
  python src\\rerank_ce.py --domain iota --split dev   # another domain
  python src\\rerank_ce.py --split dev                  # full dev
  python src\\rerank_ce.py --split train                # full train
  python src\\rerank_ce.py --split dev --mode step      # use only the step text as the query

Prints nDCG@10 for: BM25 only, cross-encoder only, score fusion and RRF.
Cross-encoder scores are cached in candidates/ce_<split>_<mode>_<topn>.json
"""
import argparse, collections, csv, json, os, time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from common import load_corpus, load_qrels, ndcg10
from paths import candidates_file, ce_first_file

p = argparse.ArgumentParser()
p.add_argument("--domain", default="economics")
p.add_argument("--split", default="dev", choices=["train", "dev"])
p.add_argument("--topn", type=int, default=100, help="how many BM25 candidates to rerank")
p.add_argument("--mode", default="full", choices=["full", "step"],
               help="full = saved query (20-word title + step); step = step text only")
p.add_argument("--limit", type=int, default=0, help="only the first N steps (0 = all)")
p.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--maxlen", type=int, default=256)
args = p.parse_args()

DOMAIN = args.domain
cands = json.load(open(candidates_file(DOMAIN, args.split), encoding="utf-8"))
qrels = load_qrels(DOMAIN, args.split, "1b")
corpus = load_corpus(DOMAIN)

steps = list(cands.keys())
if args.limit:
    steps = steps[:args.limit]

cache_path = ce_first_file(DOMAIN, args.split, args.mode, args.topn)
cache = {}
if os.path.exists(cache_path) and not args.limit:
    cache = json.load(open(cache_path, encoding="utf-8"))

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model).eval().to(DEVICE)


def ce_scores(query, doc_ids):
    scores = []
    for i in range(0, len(doc_ids), args.batch):
        batch = doc_ids[i:i + args.batch]
        enc = tok([query] * len(batch), [corpus[d] for d in batch],
                  padding=True, truncation="only_second",
                  max_length=args.maxlen, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        scores += logits.view(-1).tolist()
    return scores


start = time.time()
for n, t in enumerate(steps, start=1):
    if t in cache:
        continue
    docs = [d for d, _s in cands[t]["docs"][:args.topn]]
    query = cands[t]["query"] if args.mode == "full" else cands[t]["step"]
    cache[t] = dict(zip(docs, ce_scores(query, docs)))
    if n % 5 == 0 or n == len(steps):
        print(f"  {n}/{len(steps)} steps, {time.time() - start:.0f}s elapsed", flush=True)

if not args.limit:
    with open(cache_path, "w", encoding="utf-8") as f:
        json.dump(cache, f)


def norm(vals):
    lo, hi = min(vals), max(vals)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in vals]


def score_of(run):
    q = {t: qrels[t] for t in run if t in qrels}
    return ndcg10(run, q)


bm25_run, ce_run = {}, {}
fusion_runs = {w: {} for w in (0.5, 0.7, 0.9)}
rrf_run = {}
for t in steps:
    items = cands[t]["docs"][:args.topn]
    docs = [d for d, _s in items]
    bm = [s for _d, s in items]
    ce = [cache[t][d] for d in docs]
    bm25_run[t] = list(zip(docs, bm))
    ce_run[t] = list(zip(docs, ce))
    nb, nc = norm(bm), norm(ce)
    for w, run in fusion_runs.items():
        run[t] = [(d, w * c + (1 - w) * b) for d, c, b in zip(docs, nc, nb)]
    bm_rank = {d: r for r, d in enumerate(docs, start=1)}
    ce_rank = {d: r for r, d in enumerate(sorted(docs, key=lambda x: -cache[t][x]), start=1)}
    rrf_run[t] = [(d, 1 / (60 + bm_rank[d]) + 1 / (60 + ce_rank[d])) for d in docs]

results = collections.OrderedDict()
results["bm25_only"] = score_of(bm25_run)
results["ce_only"] = score_of(ce_run)
for w, run in fusion_runs.items():
    results[f"fusion_ce{w}"] = score_of(run)
results["rrf_bm25_ce"] = score_of(rrf_run)

print(f"\n{DOMAIN} {args.split} | mode={args.mode} | topn={args.topn} | steps={len(steps)}"
      f"{' (LIMITED TEST)' if args.limit else ''}")
for name, value in results.items():
    print(f"  {name:14s} nDCG@10 = {value:.4f}")

if not args.limit:
    os.makedirs("results", exist_ok=True)
    try:
        with open("results/results.csv", "a", newline="") as f:
            w = csv.writer(f)
            for name, value in results.items():
                w.writerow([time.strftime("%F %T"),
                            f"r_ce_{args.mode}_top{args.topn}_{name}_{args.split}",
                            "1b", DOMAIN, args.split, f"{value:.4f}", ""])
    except PermissionError:
        print("  (could not write to results.csv, is it open in Excel?)")
