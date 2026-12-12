"""Step R2: save the top-K BM25 candidates for every 1b step, using our final query.

Output: candidates/econ_1b_train.json and candidates/econ_1b_dev.json
Each file: {step_id: {"query": ..., "step": ..., "docs": [[doc_id, bm25_score], ...]}}
Also prints nDCG@10 (must match 0.1297 train / 0.1170 dev) and recall at several cutoffs.
"""
import json, os
from common import load_corpus, load_topics_1b, load_qrels, ndcg10
from retrievers import BM25
from query_transforms import title_words

DOMAIN = "economics"
K = 200  # how many candidates to keep per step

os.makedirs("candidates", exist_ok=True)

corpus = load_corpus(DOMAIN)
retriever = BM25(corpus)  # the index is built once here (takes a few minutes)

for split in ["train", "dev"]:
    rows = load_topics_1b(DOMAIN, split)
    qrels = load_qrels(DOMAIN, split, "1b")
    topics = {t: title_words(q, 20) + " " + s for t, q, s in rows}
    step_text = {t: s for t, _q, s in rows}

    run = retriever.search(topics, k=K)
    print(f"\n{split}: {len(topics)} steps, nDCG@10 = {ndcg10(run, qrels):.4f}")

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
    path = os.path.join("candidates", f"econ_1b_{split}.json")
    with open(path, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print(f"  saved {path}")