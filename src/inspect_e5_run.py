import json

from common import load_corpus, load_qrels, load_topics_1a


config = json.load(open("configs/e5_econ_1a_dev.json", encoding="utf-8"))
config = json.load(open("configs/e5_econ_1a_dev_clean_query.json", encoding="utf-8"))
target_qid = "60625_152"

corpus = {str(doc_id): text for doc_id, text in load_corpus(config["domain"]).items()}
topics = {
    str(qid): query
    for qid, query in load_topics_1a(config["domain"], config["split"])
}
qrels = load_qrels(config["domain"], config["split"], config["subtrack"])
qrels = {
    str(qid): {str(doc_id): relevance for doc_id, relevance in docs.items()}
    for qid, docs in qrels.items()
}

query_qrels = qrels.get(target_qid, {})
print(f"Judged documents for query: {len(query_qrels)}")
print(f"Relevant documents for query: {sum(rel > 0 for rel in query_qrels.values())}")

print(f"Query ID: {target_qid}")
print(f"Query: {topics.get(target_qid)}\n")

run_path = f"runs/{config['name']}.trec"
ranked = []

with open(run_path, encoding="utf-8") as run_file:
    for line in run_file:
        fields = line.split()
        if len(fields) >= 6 and fields[0] == target_qid:
            qid, _, doc_id, rank, score, _ = fields
            ranked.append((qid, doc_id, int(rank), float(score)))

ranked.sort(key=lambda item: item[2])
rank_by_doc = {doc_id: rank for _, doc_id, rank, _ in ranked}
query_qrels = qrels.get(target_qid, {})

print("Known relevant dev documents and their E5 ranks:")
for doc_id, relevance in query_qrels.items():
    if relevance > 0:
        rank = rank_by_doc.get(doc_id, "not in top 1000")
        print(f"relevance={relevance} | E5 rank={rank} | {doc_id}")
        print(corpus.get(doc_id, "[Document text not found]")[:700].replace("\n", " "))
        print()
selected = ranked[:5] + ranked[max(5, len(ranked) - 5):]

for qid, doc_id, rank, score in selected:
    text = corpus.get(doc_id, "[Document text not found in loaded corpus]")
    relevance = qrels.get(qid, {}).get(doc_id, 0)

    print(f"Rank {rank} | score={score:.6f} | dev relevance={relevance}")
    print(f"Document ID: {doc_id}")
    print(text[:700].replace("\n", " "))
    print()