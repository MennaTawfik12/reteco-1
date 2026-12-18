"""
Compare plain BGE DEV runs with the temporal-reranked DEV runs (no LLM needed).

Run from the repo root:
    python scripts/compare_dev.py            # penalty 0.50
    python scripts/compare_dev.py --penalty 0.3
"""

import argparse
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from common import load_qrels, load_topics_1a, ndcg10  # noqa: E402
from query_transforms import normalize_whitespace, strip_html  # noqa: E402
from temporal_rerank import has_temporal_cue  # noqa: E402

DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history",
    "hsm", "iota", "law", "monero", "politics", "quant",
    "travel", "workplace",
]


def read_trec(path):
    run = {}
    with open(path, encoding="utf-8") as stream:
        for line in stream:
            parts = line.split()
            if len(parts) < 6:
                continue
            qid, _, doc_id, _, score, _ = parts[:6]
            run.setdefault(qid, []).append((doc_id, float(score)))
    return run


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--penalty", type=float, default=0.5)
    args = parser.parse_args()
    tag = f"{args.penalty:.2f}".replace(".", "_")

    rows = []
    for domain in DOMAINS:
        base_path = ROOT / "runs" / f"bge_econ_1a_dev_chunked_clean_{domain}.trec"
        new_path = ROOT / "results" / "temporal_bge" / \
            f"bge_temporal_{domain}_dev_penalty_{tag}.trec"
        base, new = read_trec(base_path), read_trec(new_path)
        qrels = load_qrels(domain, "dev", "1a")
        questions = {
            q: normalize_whitespace(strip_html(t))
            for q, t in load_topics_1a(domain, "dev")
        }
        cue = {q for q, t in questions.items() if has_temporal_cue(t)}
        cue_qrels = {q: qrels[q] for q in cue if q in qrels and q in base}

        b_all, n_all = ndcg10(base, qrels), ndcg10(new, qrels)
        if cue_qrels:
            b_t = ndcg10({q: base[q] for q in cue_qrels}, cue_qrels)
            n_t = ndcg10({q: new[q] for q in cue_qrels}, cue_qrels)
        else:
            b_t = n_t = None
        rows.append((domain, b_all, n_all, b_t, n_t))

    print(f"\nDEV, penalty {args.penalty:.2f}")
    print(f"{'domain':<11}{'BGE all':>9}{'rerank':>9}{'diff':>9}"
          f"{'BGE temp':>10}{'rerank':>9}{'diff':>9}")
    for d, ba, na, bt, nt in rows:
        t_part = (f"{bt:>10.4f}{nt:>9.4f}{nt - bt:>+9.4f}"
                  if bt is not None else f"{'N/A':>10}{'N/A':>9}{'':>9}")
        print(f"{d:<11}{ba:>9.4f}{na:>9.4f}{na - ba:>+9.4f}{t_part}")

    ba = mean(r[1] for r in rows)
    na = mean(r[2] for r in rows)
    temp = [r for r in rows if r[3] is not None]
    bt = mean(r[3] for r in temp)
    nt = mean(r[4] for r in temp)
    wins = sum(1 for r in rows if r[2] > r[1])
    print("-" * 65)
    print(f"{'MACRO':<11}{ba:>9.4f}{na:>9.4f}{na - ba:>+9.4f}"
          f"{bt:>10.4f}{nt:>9.4f}{nt - bt:>+9.4f}")
    print(f"\nDomains improved (overall): {wins}/{len(rows)}")


if __name__ == "__main__":
    main()