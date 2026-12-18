"""Temporal re-scoring of the BGE reranker output (CPU only, no GPU needed).

Idea: the rerank score says "is this passage about the step". It knows nothing about WHEN.
We add cheap time features (years in the question vs years in the document, "recent"/"before" cues)
and learn how to combine them with the BGE and BM25 scores from the TRAIN split labels (all domains pooled).
Evaluation is on the DEV split. Comparing the model WITH and WITHOUT the time features shows whether time helps.

Needs, per domain and split: candidates/<d>_1b_<split>.json (save_candidates.py) and
scores/bge_<d>_1b_<split>_top100_c3_w180_s140.json (rerank.py --model bge). Domains missing either are skipped.

Usage (project root):
  python src/temporal_ltr.py --diagnose            # how informative are years? (economics + all domains found)
  python src/temporal_ltr.py                       # train on train splits, evaluate on dev
"""
import argparse, csv, json, math, os, pickle, re, time
import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from common import load_corpus, load_topics_1b, load_qrels, ndcg10, write_run
from paths import candidates_file, scores_file
from query_transforms import strip_html
from rerank import minmax, aggregate, years, make_run

ALL = ["economics", "iota", "genealogy", "politics", "workplace", "law", "cardano", "monero",
       "bitcoin", "quant", "travel", "history", "hsm"]
REL_RECENT = re.compile(r"\b(current|currently|now|latest|recent|recently|today|present|newest|nowadays)\b", re.I)
REL_PAST = re.compile(r"\b(before|previously|earlier|ago|past|formerly|used to|originally)\b", re.I)

BASE = ["rr_max", "rr_first", "rr_mean", "bm25", "bm25_inv_rank"]
TIME = ["q_has_year_step", "q_has_year_post", "rel_recent", "rel_past", "y_exact", "y_prox3", "y_prox1",
        "y_gap", "y_after", "y_before", "d_has_year", "d_log_n_years", "d_max_norm", "d_min_norm",
        "recent_x_dmax", "past_x_dmin"]
FEATS = BASE + TIME


def norm01(values, mask):
    """min-max over the entries where mask is True; others get 0.5."""
    out = np.full(len(values), 0.5)
    if mask.sum() > 1:
        v = values[mask]
        lo, hi = v.min(), v.max()
        out[mask] = (v - lo) / (hi - lo) if hi > lo else 0.5
    return out


def step_features(t, cand, cache, post, doc_years, top):
    docs = [d for d, _ in cand["docs"][:top]]
    bm_raw = np.array([s for _, s in cand["docs"][:top]], dtype=float)
    bm = minmax(dict(zip(docs, bm_raw)))
    rr = {k: minmax({d: aggregate(cache[t][d], k) for d in docs}) for k in ("max", "first", "mean")}
    qy_step, qy_post = years(cand["step"]), years(post)
    qy = sorted(qy_step or qy_post)
    text = cand["step"] + " " + post
    recent, past = float(bool(REL_RECENT.search(text))), float(bool(REL_PAST.search(text)))
    dys = [doc_years(d) for d in docs]
    has = np.array([bool(y) for y in dys])
    dmax = norm01(np.array([max(y) if y else 0 for y in dys], dtype=float), has)
    dmin = norm01(np.array([min(y) if y else 0 for y in dys], dtype=float), has)
    rows = []
    for i, d in enumerate(docs):
        dy = dys[i]
        if qy and dy:
            exact = sum(y in dy for y in qy) / len(qy)
            p3 = sum(max(math.exp(-abs(y - z) / 3.0) for z in dy) for y in qy) / len(qy)
            p1 = sum(max(math.exp(-abs(y - z) / 1.0) for z in dy) for y in qy) / len(qy)
            gap = min(1.0, min(abs(y - z) for y in qy for z in dy) / 20.0)
            after = sum(z > max(qy) for z in dy) / len(dy)
            before = sum(z < min(qy) for z in dy) / len(dy)
        else:
            exact = p3 = p1 = after = before = 0.0
            gap = 1.0
        rows.append([rr["max"][d], rr["first"][d], rr["mean"][d], bm[d], 1.0 / (i + 1),
                     float(bool(qy_step)), float(bool(qy_post)), recent, past, exact, p3, p1, gap, after, before,
                     float(bool(dy)), math.log1p(len(dy)), dmax[i], dmin[i], recent * dmax[i], past * (1 - dmin[i])])
    return docs, np.array(rows, dtype=float)


def load_domain(domain, split, top):
    cp, sp = candidates_file(domain, split), scores_file("bge", domain, split, f"top{top}_c3_w180_s140")
    if not (os.path.exists(cp) and os.path.exists(sp)):
        return None
    cands, cache = json.load(open(cp)), json.load(open(sp))
    if any(t not in cache for t in cands):
        print(f"  skip {domain} {split}: scores incomplete ({len(cache)}/{len(cands)} steps)")
        return None
    corpus = load_corpus(domain)
    posts = {t: strip_html(q) for t, q, _s in load_topics_1b(domain, split)}
    qrels = load_qrels(domain, split, "1b")
    memo = {}

    def doc_years(d):
        if d not in memo:
            memo[d] = years(corpus.get(d, ""))
        return memo[d]

    steps = []
    for t, c in cands.items():
        docs, X = step_features(t, c, cache, posts.get(t, ""), doc_years, top)
        y = np.array([1 if qrels.get(t, {}).get(d, 0) > 0 else 0 for d in docs])
        steps.append(dict(t=t, docs=docs, X=X, y=y))
    return dict(domain=domain, split=split, cands=cands, cache=cache, posts=posts, corpus=corpus,
                qrels=qrels, steps=steps, doc_years=doc_years)


def make_ltr_run(data, scorer, top):
    run = {}
    for st in data["steps"]:
        s = scorer(st["X"])
        ranked = list(zip(st["docs"], s))
        lo = float(min(s)) if len(s) else 0.0
        rest = data["cands"][st["t"]]["docs"][top:]
        ranked += [(d, lo - 1 - 1e-6 * i) for i, (d, _) in enumerate(rest)]
        run[st["t"]] = ranked
    return run


def diagnose(sets):
    print("\n=== Are years informative? (steps whose question contains a year) ===")
    print(f"{'domain':<11}{'split':<6}{'steps':>6}{'year in step':>14}{'year in post':>14}{'recent':>8}{'past':>6}"
          f"{'P(year in doc | gold)':>24}{'P(... | not gold)':>20}")
    for data in sets:
        st = data["steps"]
        n = len(st)
        f = np.array([s["X"][0, [FEATS.index("q_has_year_step"), FEATS.index("q_has_year_post"),
                                 FEATS.index("rel_recent"), FEATS.index("rel_past")]] for s in st])
        ex = FEATS.index("y_exact")
        gold, non = [], []
        for s in st:
            if s["X"][0, FEATS.index("q_has_year_step")] + s["X"][0, FEATS.index("q_has_year_post")] > 0:
                gold += list(s["X"][s["y"] == 1, ex] > 0)
                non += list(s["X"][s["y"] == 0, ex] > 0)
        pg = f"{np.mean(gold):.2f} (n={len(gold)})" if gold else "-"
        pn = f"{np.mean(non):.2f}" if non else "-"
        print(f"{data['domain']:<11}{data['split']:<6}{n:>6}{f[:, 0].mean():>14.2f}{f[:, 1].mean():>14.2f}"
              f"{f[:, 2].mean():>8.2f}{f[:, 3].mean():>6.2f}{pg:>24}{pn:>20}")
    print("If P(year in doc | gold) is clearly higher than for non-gold docs, years carry signal;"
          " if they are equal, year matching cannot help on that domain.")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--domains", nargs="+", default=ALL)
    p.add_argument("--top", type=int, default=100)
    p.add_argument("--diagnose", action="store_true")
    p.add_argument("--alpha", type=float, default=0.8, help="fusion weight of the baseline (BGE + BM25)")
    a = p.parse_args()

    train, dev = [], []
    for d in a.domains:
        for split, bucket in (("train", train), ("dev", dev)):
            data = load_domain(d, split, a.top)
            if data:
                bucket.append(data)
            else:
                print(f"  (not available: {d} {split})")
    used = sorted({x["domain"] for x in train} & {x["domain"] for x in dev})
    print("domains with train AND dev:", used)
    if a.diagnose:
        diagnose(train + dev)
        return
    train = [x for x in train if x["domain"] in used]
    X = np.vstack([s["X"] for x in train for s in x["steps"]])
    y = np.concatenate([s["y"] for x in train for s in x["steps"]])
    print(f"training rows: {len(y)}, positives: {y.sum()} ({100 * y.mean():.1f}%)")

    models = {}
    for name, cols in (("base", BASE), ("time", FEATS)):
        idx = [FEATS.index(c) for c in cols]
        sc = StandardScaler().fit(X[:, idx])
        lr = LogisticRegression(C=0.5, max_iter=3000).fit(sc.transform(X[:, idx]), y)
        hgb = HistGradientBoostingClassifier(max_depth=3, learning_rate=0.05, max_iter=200,
                                             l2_regularization=1.0, random_state=0).fit(X[:, idx], y)
        models[f"lr_{name}"] = (lambda Z, sc=sc, lr=lr, idx=idx: lr.decision_function(sc.transform(Z[:, idx])))
        models[f"hgb_{name}"] = (lambda Z, h=hgb, idx=idx: h.predict_proba(Z[:, idx])[:, 1])
        if name == "time":
            coefs = sorted(zip(cols, lr.coef_[0]), key=lambda z: -abs(z[1]))
            print("\nlogistic-regression weights (standardized features, with time):")
            for c, w in coefs:
                print(f"  {c:<16}{w:+.3f}")
            os.makedirs("models", exist_ok=True)
            pickle.dump(dict(scaler=sc, lr=lr, features=cols, hgb=hgb), open("models/ltr_time.pkl", "wb"))

    names = ["fusion_a%.1f" % a.alpha] + list(models)
    table = {n: {} for n in names}
    for data in dev:
        if data["domain"] not in used:
            continue
        base_run = make_run(data["cands"], [data["cache"]], data["posts"], data["corpus"], a.top, "max", a.alpha, 0.0, {})
        table[names[0]][data["domain"]] = ndcg10(base_run, data["qrels"])
        for n, fn in models.items():
            table[n][data["domain"]] = ndcg10(make_ltr_run(data, fn, a.top), data["qrels"])
    doms = [d for d in used]
    print("\n=== DEV nDCG@10 per domain ===")
    print(f"{'domain':<11}" + "".join(f"{n:>16}" for n in names))
    for d in doms:
        print(f"{d:<11}" + "".join(f"{table[n][d]:>16.4f}" for n in names))
    macro = {n: float(np.mean([table[n][d] for d in doms])) for n in names}
    print(f"{'MACRO':<11}" + "".join(f"{macro[n]:>16.4f}" for n in names))
    print("\ntime effect (with time minus without):  LR %+.4f   HGB %+.4f"
          % (macro["lr_time"] - macro["lr_base"], macro["hgb_time"] - macro["hgb_base"]))
    wins = sum(table["lr_time"][d] > table["lr_base"][d] for d in doms)
    print(f"LR: time features helped on {wins}/{len(doms)} domains")

    os.makedirs("results", exist_ok=True)
    with open("results/temporal_ltr_results.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["domain"] + names)
        for d in doms:
            w.writerow([d] + [f"{table[n][d]:.4f}" for n in names])
        w.writerow(["MACRO"] + [f"{macro[n]:.4f}" for n in names])
    print("saved results/temporal_ltr_results.csv")


if __name__ == "__main__":
    main()
