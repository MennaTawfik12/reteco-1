import os
import sys
import json
import csv
import argparse
import traceback

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModel

REPO = r"C:\Users\Areeg\reteco-ranking\reteco-ranking"
OUTPUT = r"D:\reteco_model_benchmark"
MODEL_NAME = "BAAI/bge-small-en-v1.5"
MODEL_TAG = "bge_small"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history",
    "hsm", "iota", "law", "monero", "politics", "quant",
    "travel", "workplace"
]

sys.path.insert(0, os.path.join(REPO, "src"))

from common import load_corpus, load_topics_1b, load_qrels, ndcg10, write_run


def encode_texts(texts, tokenizer, model, max_length, batch_size, description):
    embeddings = np.empty(
        (len(texts), model.config.hidden_size),
        dtype=np.float32
    )

    for start in tqdm(range(0, len(texts), batch_size), desc=description):
        batch = texts[start:start + batch_size]

        inputs = tokenizer(
            batch,
            padding=True,
            truncation=True,
            max_length=max_length,
            return_tensors="pt"
        )

        with torch.inference_mode():
            outputs = model(**inputs)
            vectors = outputs.last_hidden_state[:, 0]
            vectors = F.normalize(vectors, p=2, dim=1)

        embeddings[start:start + len(batch)] = (
            vectors.cpu().numpy().astype(np.float32)
        )

    return embeddings


def get_document_embeddings(
    domain, doc_ids, documents, tokenizer, model,
    max_length, batch_size
):
    cache_dir = os.path.join(
        OUTPUT, "embeddings", MODEL_TAG, domain
    )
    os.makedirs(cache_dir, exist_ok=True)

    embedding_file = os.path.join(
        cache_dir, f"documents_len{max_length}.npy"
    )
    ids_file = os.path.join(
        cache_dir, f"document_ids_len{max_length}.json"
    )

    if os.path.exists(embedding_file) and os.path.exists(ids_file):
        with open(ids_file, encoding="utf-8") as f:
            cached_ids = json.load(f)

        if cached_ids == doc_ids:
            print("Reusing cached document embeddings:", domain)
            return np.load(embedding_file, mmap_mode="r")

    print("Encoding documents for:", domain)

    embeddings = encode_texts(
        documents, tokenizer, model, max_length,
        batch_size, f"Documents: {domain}"
    )

    temp_embedding_file = embedding_file + ".tmp.npy"
    np.save(temp_embedding_file, embeddings)
    os.replace(temp_embedding_file, embedding_file)

    temp_ids_file = ids_file + ".tmp"
    with open(temp_ids_file, "w", encoding="utf-8") as f:
        json.dump(doc_ids, f)
    os.replace(temp_ids_file, ids_file)

    print("Saved embeddings:", embedding_file)
    return np.load(embedding_file, mmap_mode="r")


def update_summary():
    results_dir = os.path.join(OUTPUT, "results", MODEL_TAG)
    os.makedirs(results_dir, exist_ok=True)

    records = []

    for filename in os.listdir(results_dir):
        if not filename.endswith("_metrics.json"):
            continue

        path = os.path.join(results_dir, filename)

        try:
            with open(path, encoding="utf-8") as f:
                records.append(json.load(f))
        except Exception:
            print("Could not read metrics:", path)

    records.sort(key=lambda x: (x["domain"], x["split"]))

    summary_path = os.path.join(
        results_dir, "all_domains_summary.csv"
    )

    fields = [
        "model", "domain", "subtrack", "split",
        "documents", "queries", "max_document_length",
        "batch_size", "ndcg@10"
    ]

    with open(summary_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()

        for record in records:
            writer.writerow({
                key: record.get(key, "") for key in fields
            })

    macro_path = os.path.join(
        results_dir, "macro_average_summary.csv"
    )

    with open(macro_path, "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.writer(f)
        writer.writerow(["split", "completed_domains", "expected_domains",
                         "macro_ndcg@10"])

        for split in ["train", "dev"]:
            split_records = [
                r for r in records if r["split"] == split
            ]

            # Keep the latest record for each domain.
            by_domain = {r["domain"]: r for r in split_records}

            values = [
                by_domain[d]["ndcg@10"]
                for d in DOMAINS if d in by_domain
            ]

            macro = (
                sum(values) / len(values) if values else ""
            )

            writer.writerow([
                split, len(values), len(DOMAINS), macro
            ])

    print("\nUpdated summary:", summary_path)
    print("Updated macro summary:", macro_path)


def run_one(domain, split, tokenizer, model, args):
    print("\n" + "=" * 65)
    print("DOMAIN:", domain, "| SPLIT:", split)
    print("=" * 65)

    corpus = load_corpus(domain)
    doc_ids = list(corpus.keys())
    documents = [corpus[doc_id] for doc_id in doc_ids]

    topics_rows = load_topics_1b(domain, split)
    topics = {
        str(step_id): query + "\n\nStep: " + instruction
        for step_id, query, instruction in topics_rows
    }
    qrels = load_qrels(domain, split, "1b")

    if set(topics.keys()) != set(qrels.keys()):
        raise ValueError(
            f"Topic/qrels mismatch for {domain}/{split}: "
            f"{len(topics)} topics, {len(qrels)} qrels topics"
        )

    print("Documents:", len(doc_ids))
    print("Task 1B steps:", len(topics))

    document_embeddings = get_document_embeddings(
        domain, doc_ids, documents, tokenizer, model,
        args.max_length, args.batch_size
    )

    query_ids = list(topics.keys())
    query_texts = [
        QUERY_PREFIX + topics[qid] for qid in query_ids
    ]

    query_embeddings = encode_texts(
        query_texts, tokenizer, model, 512,
        args.batch_size, f"Queries: {domain}/{split}"
    )

    run = {}
    k = min(args.top_k, len(doc_ids))

    print("Retrieving top", k, "documents per query")

    for i, qid in enumerate(query_ids):
        scores = np.asarray(
            document_embeddings @ query_embeddings[i],
            dtype=np.float32
        )

        if k == len(doc_ids):
            indices = np.argsort(-scores)
        else:
            indices = np.argpartition(scores, -k)[-k:]
            indices = indices[np.argsort(-scores[indices])]

        run[qid] = [
            (doc_ids[j], float(scores[j])) for j in indices
        ]

    score = ndcg10(run, qrels)

    results_dir = os.path.join(OUTPUT, "results", MODEL_TAG)
    os.makedirs(results_dir, exist_ok=True)

    run_path = os.path.join(
        results_dir, f"{domain}_1b_{split}.trec"
    )
    metrics_path = os.path.join(
        results_dir, f"{domain}_1b_{split}_metrics.json"
    )

    write_run(run, run_path, MODEL_TAG)

    metrics = {
        "model": MODEL_NAME,
        "domain": domain,
        "subtrack": "1b",
        "split": split,
        "documents": len(doc_ids),
        "queries": len(query_ids),
        "max_document_length": args.max_length,
        "batch_size": args.batch_size,
        "ndcg@10": score,
        "run_file": run_path
    }

    temp_metrics_path = metrics_path + ".tmp"
    with open(temp_metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=4)
    os.replace(temp_metrics_path, metrics_path)

    print("\nRESULT:", domain, split, "nDCG@10 =", round(score, 6))
    print("Saved:", metrics_path)

    update_summary()


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--domains", nargs="+", default=DOMAINS
    )
    parser.add_argument(
        "--splits", nargs="+", default=["train", "dev"]
    )
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--force", action="store_true")

    args = parser.parse_args()

    for domain in args.domains:
        if domain not in DOMAINS:
            parser.error("Unknown domain: " + domain)

    for split in args.splits:
        if split not in ["train", "dev"]:
            parser.error("Unknown split: " + split)

    torch.set_num_threads(min(8, os.cpu_count() or 4))
    device = torch.device("cpu")

    print("Model:", MODEL_NAME)
    print("Device:", device)
    print("Domains:", args.domains)
    print("Splits:", args.splits)
    print("Document max length:", args.max_length)
    print("Batch size:", args.batch_size)

    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_NAME, cache_dir=os.environ.get("HF_HUB_CACHE")
    )
    model = AutoModel.from_pretrained(
        MODEL_NAME, cache_dir=os.environ.get("HF_HUB_CACHE")
    )
    model.to(device)
    model.eval()

    for domain in args.domains:
        for split in args.splits:
            metrics_path = os.path.join(
                OUTPUT, "results", MODEL_TAG,
                f"{domain}_1b_{split}_metrics.json"
            )
            run_path = os.path.join(
                OUTPUT, "results", MODEL_TAG,
                f"{domain}_1b_{split}.trec"
            )

            if (
                not args.force
                and os.path.exists(metrics_path)
                and os.path.exists(run_path)
            ):
                print(
                    "\nAlready completed; skipping:",
                    domain, split
                )
                continue

            try:
                run_one(domain, split, tokenizer, model, args)
            except Exception as error:
                print("\nERROR in", domain, split, ":", repr(error))
                traceback.print_exc()
                print("Continuing with the next experiment.")

    update_summary()
    print("\nBGE-small benchmark loop finished.")


if __name__ == "__main__":
    main()
