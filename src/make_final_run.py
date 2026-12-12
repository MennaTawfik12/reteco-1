"""Step R7: build the final 1b run files from the cached scores.

Final system (economics, 1b):
  1. BM25 with the query "first sentence of the post (20 words) + step"      -> save_candidates.py
  2. cross-encoder score of the first chunk of each of the top-100 documents -> rerank_ce.py
  3. cross-encoder score of the best-matching 150-word passage                -> rerank_passage.py
  4. final score = 0.7 * normalised max(first, best) + 0.3 * normalised BM25
  Documents ranked 101-200 by BM25 stay below the reranked top 100.

Writes runs/final_1b_train.trec and runs/final_1b_dev.trec and prints nDCG@10.
Usage (from the project root):  python src\\make_final_run.py
"""
import csv, json, os, time
from common import load_qrels, ndcg10, write_run

DOMAIN = "economics"
TOPN = 100
W = 0.7  # weight of the cross-encoder score


def norm(vals):
    lo, hi = min(vals), max(vals)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in vals]


os.makedirs("runs", exist_ok=True)
os.makedirs("results", exist_ok=True)
scores = {}

for split in ["train", "dev"]:
    cands = json.load(open(f"candidates/econ_1b_{split}.json", encoding="utf-8"))
    first = json.load(open(f"candidates/ce_{split}_full_{TOPN}.json", encoding="utf-8"))
    best = json.load(open(f"candidates/cebest_{split}_{TOPN}.json", encoding="utf-8"))
    qrels = load_qrels(DOMAIN, split, "1b")

    run = {}
    for t, c in cands.items():
        head, tail = c["docs"][:TOPN], c["docs"][TOPN:]
        docs = [d for d, _s in head]
        nb = norm([s for _d, s in head])
        nc = norm([max(first[t][d], best[t][d]) for d in docs])
        fused = [(d, W * x + (1 - W) * b) for d, x, b in zip(docs, nc, nb)]
        below = [(d, -float(r)) for r, (d, _s) in enumerate(tail, start=1)]
        run[t] = fused + below

    path = f"runs/final_1b_{split}.trec"
    write_run(run, path, "bm25_ce_passage")
    scores[split] = ndcg10(run, qrels)
    print(f"{split}: {len(run)} steps, nDCG@10 = {scores[split]:.4f}  -> {path}")

try:
    with open("results/results.csv", "a", newline="") as f:
        w = csv.writer(f)
        for split, value in scores.items():
            w.writerow([time.strftime("%F %T"), f"r_final_bm25_ce_passage_{split}",
                        "1b", DOMAIN, split, f"{value:.4f}", ""])
except PermissionError:
    print("(could not write to results.csv, is it open in Excel?)")