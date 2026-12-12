"""Step R6: passage-aware cross-encoder reranking.

The cross-encoder only reads the first ~190 words of a document, but most candidate
documents are much longer. Here, for every candidate document we also score the
150-word window that shares the most query words with the query (a simple
"best passage"), and combine it with the cached first-chunk score.

Needs the cached first-chunk scores from rerank_ce.py (candidates/ce_<split>_full_100.json).

Usage (from the project root):
  python src\\rerank_passage.py --split dev --limit 3     # quick speed test
  python src\\rerank_passage.py --split dev
  python src\\rerank_passage.py --split train

Prints nDCG@10 for four ways of getting the cross-encoder score:
  first = first chunk only (same as before), best = best passage only,
  max / mean = combination of both,
each alone (ce_only) and fused with BM25 (CE weight 0.5 and 0.7).
"""
import argparse, csv, json, os, re, time
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from common import load_corpus, load_qrels, ndcg10
from paths import candidates_file, ce_first_file, ce_best_file

p = argparse.ArgumentParser()
p.add_argument("--domain", default="economics")
p.add_argument("--split", default="dev", choices=["train", "dev"])
p.add_argument("--topn", type=int, default=100)
p.add_argument("--limit", type=int, default=0, help="only the first N steps (0 = all)")
p.add_argument("--window", type=int, default=150, help="passage size in words")
p.add_argument("--stride", type=int, default=75)
p.add_argument("--maxwords", type=int, default=5000, help="only look at the first N words of a document")
p.add_argument("--model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
p.add_argument("--batch", type=int, default=16)
p.add_argument("--maxlen", type=int, default=256)
args = p.parse_args()

DOMAIN = args.domain
STOP = set("""a an the of and or to in on for with by from at as is are was were be been it its this that
these those how what why when which who does do did can could would should will than then there their
about between into over under per not no""".split())

cands = json.load(open(candidates_file(DOMAIN, args.split), encoding="utf-8"))
first = json.load(open(ce_first_file(DOMAIN, args.split, "full", args.topn), encoding="utf-8"))
qrels = load_qrels(DOMAIN, args.split, "1b")
corpus = load_corpus(DOMAIN)

steps = list(cands.keys())
if args.limit:
    steps = steps[:args.limit]

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
print("device:", DEVICE)
tok = AutoTokenizer.from_pretrained(args.model)
model = AutoModelForSequenceClassification.from_pretrained(args.model).eval().to(DEVICE)


def ce_scores(query, passages):
    scores = []
    for i in range(0, len(passages), args.batch):
        enc = tok([query] * len(passages[i:i + args.batch]), passages[i:i + args.batch],
                  padding=True, truncation="only_second",
                  max_length=args.maxlen, return_tensors="pt")
        enc = {k: v.to(DEVICE) for k, v in enc.items()}
        with torch.no_grad():
            logits = model(**enc).logits
        scores += logits.view(-1).tolist()
    return scores


def best_passage(text, qterms):
    """Return (start_word_index, passage) of the window with the most query words."""
    words = text.split()[:args.maxwords]
    if len(words) <= args.window:
        return 0, " ".join(words)
    norm = [re.sub(r"\W+", "", w.lower()) for w in words]
    best_i, best_score = 0, -1
    for i in range(0, len(words), args.stride):
        score = len(qterms & set(norm[i:i + args.window]))
        if score > best_score:  # ties keep the earliest window
            best_i, best_score = i, score
    return best_i, " ".join(words[best_i:best_i + args.window])


best = {}
start = time.time()
reused = total = 0
for n, t in enumerate(steps, start=1):
    query = cands[t]["query"]
    qterms = {w for w in re.findall(r"[a-z0-9]+", query.lower()) if w not in STOP and len(w) > 1}
    docs = [d for d, _s in cands[t]["docs"][:args.topn]]
    todo_docs, todo_passages = [], []
    best[t] = {}
    for d in docs:
        total += 1
        i, passage = best_passage(corpus[d], qterms)
        if i == 0:  # best passage is the start of the document: reuse the first-chunk score
            best[t][d] = first[t][d]
            reused += 1
        else:
            todo_docs.append(d)
            todo_passages.append(passage)
    for d, s in zip(todo_docs, ce_scores(query, todo_passages)):
        best[t][d] = s
    if n % 5 == 0 or n == len(steps):
        print(f"  {n}/{len(steps)} steps, {time.time() - start:.0f}s elapsed", flush=True)

print(f"best passage = start of the document for {reused}/{total} candidates")
if not args.limit:
    with open(ce_best_file(DOMAIN, args.split, args.topn), "w", encoding="utf-8") as f:
        json.dump(best, f)


def norm(vals):
    lo, hi = min(vals), max(vals)
    return [(v - lo) / (hi - lo) if hi > lo else 0.0 for v in vals]


def score_of(run):
    q = {t: qrels[t] for t in run if t in qrels}
    return ndcg10(run, q)


combiners = {
    "first": lambda f, b: f,
    "best": lambda f, b: b,
    "max": lambda f, b: max(f, b),
    "mean": lambda f, b: (f + b) / 2,
}
results = {}
for name, comb in combiners.items():
    ce_run = {}
    fus = {0.5: {}, 0.7: {}}
    for t in steps:
        items = cands[t]["docs"][:args.topn]
        docs = [d for d, _s in items]
        nb = norm([s for _d, s in items])
        ce = [comb(first[t][d], best[t][d]) for d in docs]
        nc = norm(ce)
        ce_run[t] = list(zip(docs, ce))
        for w, run in fus.items():
            run[t] = [(d, w * c + (1 - w) * b) for d, c, b in zip(docs, nc, nb)]
    results[name] = {"ce_only": score_of(ce_run),
                     "fus0.5": score_of(fus[0.5]), "fus0.7": score_of(fus[0.7])}

print(f"\n{DOMAIN} {args.split} | topn={args.topn} | steps={len(steps)}"
      f"{' (LIMITED TEST)' if args.limit else ''}")
print(f"{'CE score':>8} | {'ce_only':>8} | {'fus0.5':>8} | {'fus0.7':>8}")
for name, r in results.items():
    print(f"{name:>8} | {r['ce_only']:8.4f} | {r['fus0.5']:8.4f} | {r['fus0.7']:8.4f}")

if not args.limit:
    os.makedirs("results", exist_ok=True)
    try:
        with open("results/results.csv", "a", newline="") as f:
            w = csv.writer(f)
            for name, r in results.items():
                for kind, value in r.items():
                    w.writerow([time.strftime("%F %T"),
                                f"r_passage_{name}_{kind}_{args.split}",
                                "1b", DOMAIN, args.split, f"{value:.4f}", ""])
    except PermissionError:
        print("(could not write to results.csv, is it open in Excel?)")
