import argparse, csv, json, os, subprocess, time
from common import *
from retrievers import BM25
from query_transforms import strip_html, identity, title_words

p = argparse.ArgumentParser()
p.add_argument("--config", required=True)
cfg = json.load(open(p.parse_args().config))
set_seed(cfg.get("seed", 42))

transform = strip_html if cfg.get("strip_html") else identity
corpus = load_corpus(cfg["domain"])
retriever = BM25(corpus)
qrels = load_qrels(cfg["domain"], cfg["split"], cfg["subtrack"])

if cfg["subtrack"] == "1a":
    topics = {t: transform(q) for t, q in load_topics_1a(cfg["domain"], cfg["split"])}
else:
    rows = load_topics_1b(cfg["domain"], cfg["split"])
    if cfg.get("query_variant") == "t20_nolabel":
        topics = {t: title_words(q, 20) + " " + s for t, q, s in rows}
    else:
        topics = {t: transform(q) + "\n\nStep: " + s for t, q, s in rows}

run = retriever.search(topics)
score = ndcg10(run, qrels)
write_run(run, f"runs/{cfg['name']}.trec", cfg["name"])

os.makedirs("results", exist_ok=True)
git = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                     capture_output=True, text=True).stdout.strip()
with open("results/results.csv", "a", newline="") as f:
    csv.writer(f).writerow([time.strftime("%F %T"), cfg["name"], cfg["subtrack"],
                            cfg["domain"], cfg["split"], f"{score:.4f}", git])
print(cfg["name"], cfg["subtrack"], cfg["split"], f"nDCG@10={score:.4f}")