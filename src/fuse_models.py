"""Step R3: blend several cached reranker scores with the RRF pool order (no GPU needed).

Usage (after rerank_v2.py has been run for every model with the SAME --pool):
  python src/fuse_models.py
  python src/fuse_models.py --models BAAI/bge-reranker-v2-m3::first_1024 Qwen/Qwen3-Reranker-0.6B::first_1024_plain

Each model is "<hf name>::<cache tag>" (the tag is what rerank_v2.py put in the scores/ file name).
final = sum_i w_i * minmax(model_i) + w_pool * minmax(RRF pool); weights are multiples of 0.1 that sum to 1.
The weights are chosen on TRAIN only; dev is reported as a check. An untuned equal-weights blend is
printed as well, because with a 51-step dev set a tuned optimum is only weakly informative.
"""
import argparse, csv, itertools, json, os, subprocess, time

from common import load_qrels, ndcg10, write_run
from paths import candidates_file, dense_file, rerank_cache_file, run_file
from rerank_v2 import rrf, minmax


def build_pool(domain, split, n):
    bm = json.load(open(candidates_file(domain, split), encoding="utf-8"))
    dn = json.load(open(dense_file(domain, split), encoding="utf-8")) if os.path.exists(dense_file(domain, split)) else {}
    return {s: rrf([bm[s]["docs"]] + ([dn[s]["docs"]] if dn else []))[:n] for s in bm}


def blend(pool, caches, w):
    """caches: [{step: {doc: score}}]; w: len(caches)+1 weights, last one is the pool order."""
    run = {}
    for s, lst in pool.items():
        comps = [minmax({d: c[s][d] for d, _ in lst}) for c in caches] + [minmax(dict(lst))]
        run[s] = [(d, sum(wi * cm[d] for wi, cm in zip(w, comps))) for d, _ in lst]
    return run


def simplex(parts, total=10):
    """All tuples of `parts` non-negative integers summing to `total`, as fractions."""
    for c in itertools.product(range(total + 1), repeat=parts - 1):
        if sum(c) <= total:
            yield tuple(x / total for x in (*c, total - sum(c)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--domain", default="economics")
    ap.add_argument("--splits", nargs="+", default=["train", "dev"])
    ap.add_argument("--pool", type=int, default=100)
    ap.add_argument("--models", nargs="+", default=["BAAI/bge-reranker-v2-m3::first_1024",
                                                    "Qwen/Qwen3-Reranker-0.6B::first_1024_plain"])
    a = ap.parse_args()
    specs = [m.split("::") for m in a.models]
    git = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()

    data = {}
    for split in a.splits:
        pool = build_pool(a.domain, split, a.pool)
        caches = []
        for name, tag in specs:
            p = rerank_cache_file(name, a.domain, split, tag)
            if not os.path.exists(p):
                raise SystemExit(f"missing {p}\n -> run rerank_v2.py for {name} (tag {tag}) with --pool {a.pool} first")
            c = json.load(open(p))
            miss = sum(1 for s, l in pool.items() for d, _ in l if d not in c.get(s, {}))
            if miss:
                raise SystemExit(f"{p} lacks {miss} pool pairs -> run rerank_v2.py for {name} with --pool {a.pool} first")
            caches.append(c)
        data[split] = (pool, caches, load_qrels(a.domain, split, "1b"))

    grid = list(simplex(len(specs) + 1))
    names = [n.split("/")[-1] for n, _ in specs] + ["pool"]
    score = {sp: {w: ndcg10(blend(d[0], d[1], w), d[2]) for w in grid} for sp, d in data.items()}

    sel = "train" if "train" in score else a.splits[0]
    ranked = sorted(grid, key=lambda w: -score[sel][w])
    fmt = lambda w: " ".join(f"{n}={x:.1f}" for n, x in zip(names, w))
    print(f"top 5 weight settings by {sel}:")
    for w in ranked[:5]:
        print("  " + fmt(w) + "  |  " + "  ".join(f"{sp} {score[sp][w]:.4f}" for sp in score))
    eq = tuple(1 / len(names) for _ in names)
    print("equal weights (untuned): " + "  ".join(
        f"{sp} {ndcg10(blend(d[0], d[1], eq), d[2]):.4f}" for sp, d in data.items()))
    for i, n in enumerate(names):
        one = tuple(1.0 if j == i else 0.0 for j in range(len(names)))
        print(f"{n} only: " + "  ".join(f"{sp} {score[sp][one]:.4f}" for sp in score))

    best = ranked[0]
    run_name = f"blend_v2_pool{a.pool}"
    os.makedirs("results", exist_ok=True)
    print(f"\nselected: {fmt(best)}")
    for sp, (pool, caches, qrels) in data.items():
        write_run(blend(pool, caches, best), run_file(a.domain, sp, run_name), run_name)
        print(f"  {sp}: nDCG@10 = {score[sp][best]:.4f}")
        with open("results/results.csv", "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%F %T"), f"{run_name}_{fmt(best).replace(' ', '_')}", "1b",
                                    a.domain, sp, f"{score[sp][best]:.4f}", git])


if __name__ == "__main__":
    main()
