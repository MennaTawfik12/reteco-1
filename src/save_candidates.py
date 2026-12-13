"""Step R2: save the top-K BM25 candidates for every 1b step, using our final query.

Usage (from the project root, JAVA_HOME set):
  python src\\save_candidates.py                              # economics, train + dev
  python src\\save_candidates.py --domain iota                # another domain
  python src\\save_candidates.py --domain history --splits dev   # only dev (saves time)

Output: candidates/<domain>_1b_<split>.json  (economics: candidates/econ_1b_<split>.json)
Each file: {step_id: {"query": ..., "step": ..., "docs": [[doc_id, bm25_score], ...]}}
Also prints nDCG@10 for the OFFICIAL query and for OUR query (20-word title + step),
and the recall of the gold documents at several cutoffs.
"""
import argparse, json, os
from common import load_corpus, load_topics_1b, load_qrels, ndcg10
from retrievers import BM25
from query_transforms import title_words
from paths import candidates_file

p = argparse.ArgumentParser()
p.add_argument("--domain", default="economics")
p.add_argument("--splits", nargs="+", default=["train", "dev"])
p.add_argument("--k", type=int, default=200, help="how many candidates to keep per step")
args = p.parse_args()

DOMAIN, K = args.domain, args.k
os.makedirs("candidates", exist_ok=True)

corpus = load_corpus(DOMAIN)
retriever = BM25(corpus)  # the index is built once here (takes a few minutes or more)

for split in args.splits:
    rows = load_topics_1b(DOMAIN, split)
    qrels = load_qrels(DOMAIN, split, "1b")
    official = {t: q + "\n\nStep: " + s for t, q, s in rows}
    topics = {t: title_words(q, 20) + " " + s for t, q, s in rows}
    step_text = {t: s for t, _q, s in rows}

    off_score = ndcg10(retriever.search(official, k=10), qrels)
    run = retriever.search(topics, k=K)
    print(f"\n{DOMAIN} {split}: {len(topics)} steps")
    print(f"  official query nDCG@10 = {off_score:.4f}")
    print(f"  our query      nDCG@10 = {ndcg10(run, qrels):.4f}")

    # recall = share of the gold documents that are inside the top-N candidates
    for cut in (10, 50, 100, 200):
        recalls = []
        for t, rel in qrels.items():
            gold = {d for d, r in rel.items() if r > 0}
            if not gold:
                continue
            top = {d for d, _score in run.get(t, [])[:cut]}
            recalls.append(len(gold & top) / len(gold))
        print(f"  recall@{cut} = {sum(recalls) / len(recalls):.3f}")

    out = {t: {"query": topics[t], "step": step_text[t],
               "docs": [[d, float(sc)] for d, sc in run[t]]} for t in topics}
    path = candidates_file(DOMAIN, split)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"  saved {path}")
