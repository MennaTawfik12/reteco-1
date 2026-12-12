"""Step R4: add a simple year-match bonus on top of the BM25 + cross-encoder fusion.

Uses the cached cross-encoder scores from rerank_ce.py (full mode, top 100), so it
runs in seconds and needs no model.

For every step we take the years written in the query text (20-word title + step).
A candidate document gets match = (number of those years that also appear in the
document) / (number of years in the query). Steps without a year are not changed.
final score = W * CE + (1 - W) * BM25 (both min-max normalised) + BETA * match

Usage (from the project root):  python src\\rerank_year.py
Choose BETA on TRAIN, then check that DEV agrees.
"""
import csv, json, os, re, time
from common import load_corpus, load_qrels, ndcg10

DOMAIN = "economics"
TOPN = 100
W = 0.7  # weight of the cross-encoder in the fusion
BETAS = [0.0, 0.05, 0.1, 0.2, 0.3, 0.5]
YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")

corpus = load_corpus(DOMAIN)


def norm(vals):
    lo, hi = min(vals), max(vals)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in vals]


def prepare(split):
    cands = json.load(open(f"candidates/econ_1b_{split}.json", encoding="utf-8"))
    ce = json.load(open(f"candidates/ce_{split}_full_{TOPN}.json", encoding="utf-8"))
    qrels = load_qrels(DOMAIN, split, "1b")
    data, with_year = {}, 0
    for t in cands:
        items = cands[t]["docs"][:TOPN]
        docs = [d for d, _s in items]
        nb = norm([s for _d, s in items])
        nc = norm([ce[t][d] for d in docs])
        years = set(YEAR.findall(cands[t]["query"]))
        if years:
            with_year += 1
        match = []
        for d in docs:
            doc_years = set(YEAR.findall(corpus[d]))
            match.append(len(years & doc_years) / len(years) if years else 0.0)
        data[t] = (docs, nb, nc, match)
    return data, qrels, with_year


def evaluate(data, qrels, beta):
    run = {}
    for t, (docs, nb, nc, match) in data.items():
        run[t] = [(d, W * c + (1 - W) * b + beta * m)
                  for d, c, b, m in zip(docs, nc, nb, match)]
    q = {t: qrels[t] for t in run if t in qrels}
    return ndcg10(run, q)


results = {}
for split in ["train", "dev"]:
    data, qrels, with_year = prepare(split)
    print(f"{split}: {len(data)} steps, {with_year} have a year in the query text")
    results[split] = {beta: evaluate(data, qrels, beta) for beta in BETAS}

print(f"\nfusion weight W = {W}")
print(f"{'BETA':>6} | {'train':>7} | {'dev':>7}")
for beta in BETAS:
    print(f"{beta:>6} | {results['train'][beta]:7.4f} | {results['dev'][beta]:7.4f}")

os.makedirs("results", exist_ok=True)
try:
    with open("results/results.csv", "a", newline="") as f:
        w = csv.writer(f)
        for split in ["train", "dev"]:
            for beta in BETAS:
                w.writerow([time.strftime("%F %T"),
                            f"r_ce_fusion{W}_year{beta}_{split}",
                            "1b", DOMAIN, split, f"{results[split][beta]:.4f}", ""])
except PermissionError:
    print("(could not write to results.csv, is it open in Excel?)")