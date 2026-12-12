"""Quick diagnostics for the ranking side (runs in about a minute, no model needed).

1) How long are the candidate documents? (the cross-encoder only reads about 190 words)
2) Do the gold documents mention the years of the query more often than the other candidates?

Usage (from the project root):  python src\\diagnose.py
"""
import json, re, statistics
from common import load_corpus, load_qrels

DOMAIN = "economics"
YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")
corpus = load_corpus(DOMAIN)


def pct(a, b):
    return f"{100 * a / b:.0f}%" if b else "n/a"


for split in ["train", "dev"]:
    cands = json.load(open(f"candidates/econ_1b_{split}.json", encoding="utf-8"))
    qrels = load_qrels(DOMAIN, split, "1b")
    lens = []
    gold_total = gold_with_year = 0
    gold_n = gold_hit = other_n = other_hit = 0

    for t, c in cands.items():
        gold = {d for d, r in qrels.get(t, {}).items() if r > 0}
        years = set(YEAR.findall(c["query"]))
        for d in gold:
            if d in corpus:
                gold_total += 1
                gold_with_year += bool(YEAR.search(corpus[d]))
        for d, _score in c["docs"][:100]:
            text = corpus[d]
            lens.append(len(text.split()))
            if years:
                hit = bool(years & set(YEAR.findall(text)))
                if d in gold:
                    gold_n += 1
                    gold_hit += hit
                else:
                    other_n += 1
                    other_hit += hit

    lens.sort()
    print(f"\n=== {split} ===")
    print(f"candidate document length (words): median {statistics.median(lens):.0f}, "
          f"90th percentile {lens[int(0.9 * len(lens))]}, "
          f"longer than 190 words: {pct(sum(l > 190 for l in lens), len(lens))}")
    print(f"gold documents that mention any year: {pct(gold_with_year, gold_total)} "
          f"({gold_with_year}/{gold_total})")
    print(f"steps with a year in the query: gold docs in top 100 that contain a query year: "
          f"{pct(gold_hit, gold_n)} ({gold_hit}/{gold_n}); "
          f"other candidates that contain it: {pct(other_hit, other_n)} ({other_hit}/{other_n})")