import collections, csv, os, re, subprocess, time
from common import load_corpus, load_topics_1b, load_qrels, ndcg10
from retrievers import BM25
from query_transforms import strip_html

DOMAIN = "economics"


def title(q, max_words=40, n_sent=1):
    """First n_sent sentences of the post (without HTML), at most max_words words."""
    text = strip_html(q)
    parts = re.split(r"(?<=[?.!])\s", text)
    first = " ".join(parts[:n_sent])
    return " ".join(first.split()[:max_words])


# Generic instruction words: the most frequent words in the TRAIN step texts
# (computed on train only, so dev stays a fair test).
def frequent_step_words(n=40):
    counts = collections.Counter()
    for _step_id, _q, s in load_topics_1b(DOMAIN, "train"):
        counts.update(set(re.findall(r"[a-z]+", s.lower())))
    return {w for w, _ in counts.most_common(n)}


GENERIC = frequent_step_words()
print("Generic step words removed in the *_nogeneric variant:", sorted(GENERIC))


def drop_generic(s):
    kept = [w for w in s.split() if re.sub(r"[^a-z]", "", w.lower()) not in GENERIC]
    return " ".join(kept) if kept else s


def rrf(runs, k=60):
    """Reciprocal rank fusion of several runs {topic: [(doc, score), ...]}."""
    fused = {}
    for t in runs[0]:
        scores = collections.defaultdict(float)
        for run in runs:
            for rank, (d, _s) in enumerate(run.get(t, []), start=1):
                scores[d] += 1.0 / (k + rank)
        fused[t] = sorted(scores.items(), key=lambda x: -x[1])[:1000]
    return fused


# query makers: name -> function(post, step) -> query text
MAKERS = {
    "q_t20_nolabel":           lambda q, s: title(q, 20) + " " + s,
    "q_t20_nolabel_nogeneric": lambda q, s: title(q, 20) + " " + drop_generic(s),
    "q_step_only":             lambda q, s: s,
    "q_t20_only":              lambda q, s: title(q, 20),
}

# single runs to score (the first one is a check: 0.1297 train, 0.1170 dev)
SINGLE = ["q_t20_nolabel", "q_t20_nolabel_nogeneric"]

# fusions: name -> list of makers whose rankings are fused with RRF
FUSIONS = {
    "q_rrf_t20nl_step":         ["q_t20_nolabel", "q_step_only"],
    "q_rrf_t20nl_step_t20only": ["q_t20_nolabel", "q_step_only", "q_t20_only"],
}


def git_hash():
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                              capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def log(name, split, score):
    print(f"{name} {split} nDCG@10={score:.4f}")
    try:
        with open("results/results.csv", "a", newline="") as f:
            csv.writer(f).writerow([time.strftime("%F %T"), f"{name}_{split}",
                                    "1b", DOMAIN, split, f"{score:.4f}", git])
    except PermissionError:
        print("  (could not write to results.csv, is it open in Excel?)")


corpus = load_corpus(DOMAIN)
retriever = BM25(corpus)  # the index is built once here
git = git_hash()
os.makedirs("results", exist_ok=True)

for split in ["train", "dev"]:
    rows = load_topics_1b(DOMAIN, split)
    qrels = load_qrels(DOMAIN, split, "1b")
    cache = {}

    def get_run(name):
        if name not in cache:
            topics = {t: MAKERS[name](q, s) for t, q, s in rows}
            cache[name] = retriever.search(topics)
        return cache[name]

    for name in SINGLE:
        log(name, split, ndcg10(get_run(name), qrels))
    for name, parts in FUSIONS.items():
        log(name, split, ndcg10(rrf([get_run(p) for p in parts]), qrels))