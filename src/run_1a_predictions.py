"""Export six-column RETECO Track 1a rankings without reading qrels."""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

DOMAINS = (
    "bitcoin", "cardano", "economics", "genealogy", "history", "hsm",
    "iota", "law", "monero", "politics", "quant", "travel", "workplace",
)


def publish(path, writer):
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=path.parent) as temporary:
        staged = Path(temporary) / path.name
        writer(staged)
        staged.replace(path)


def validate_rankings(rankings, topics):
    if rankings.keys() != topics.keys():
        raise ValueError("Ranking query IDs differ from the input topics")

    for qid, docs in rankings.items():
        ids = [doc for doc, _ in docs]
        if not docs or len(ids) != len(set(ids)):
            raise ValueError(f"{qid}: empty ranking or duplicate documents")
        if any(
            not doc
            or len(doc.split()) != 1
            or doc.strip() != doc
            or not math.isfinite(score)
            for doc, score in docs
        ):
            raise ValueError(f"{qid}: invalid document ID or score")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=("test", "dev"), default="test")
    parser.add_argument(
        "--domain", choices=DOMAINS, help="Export a single domain for a smoke test."
    )
    parser.add_argument(
        "--data",
        type=Path,
        default=Path(os.environ.get("RETECO_DATA", "reteco_data")),
    )
    parser.add_argument(
        "--out", type=Path, help="Save or resume a prediction run in this folder."
    )
    parser.add_argument(
        "--llm", help="Judge model ID or local model path. Omit for plain BGE."
    )
    parser.add_argument(
        "--top-k", type=int, default=20, help="Number of candidates passed to the judge."
    )
    parser.add_argument("--penalty", type=float, default=0.50)
    args = parser.parse_args()

    if args.top_k < 1 or not math.isfinite(args.penalty) or args.penalty < 0:
        parser.error("--top-k must be positive and --penalty must be finite and nonnegative")

    data = args.data.resolve()
    domains = (args.domain,) if args.domain else DOMAINS
    required = [
        data / "track1_tempo" / domain / name
        for domain in domains
        for name in ("documents.jsonl", f"examples_{args.split}.jsonl")
    ]
    missing = [path for path in required if not path.is_file()]
    if missing:
        parser.error("Missing input files:\n  " + "\n  ".join(map(str, missing)))

    os.environ["RETECO_DATA"] = str(data)

    from common import iter_corpus, load_topics_1a, set_seed, write_run
    from dense_retriever import ChunkedDense
    from query_transforms import normalize_whitespace, strip_html
    from temporal_rerank import (
        TemporalLLMReranker,
        apply_penalty,
        collect_llm_scores,
        has_temporal_cue,
        read_trec,
    )

    config_path = ROOT / "configs" / "bge_econ_1a_dev_chunked_clean.json"
    config = json.loads(config_path.read_text(encoding="utf-8"))
    set_seed(config["seed"])

    variant = "bge_temporal" if args.llm else "bge"
    output = args.out or ROOT / "runs" / f"submission_1a_{args.split}_{variant}"
    manifest = {
        "split": args.split,
        "domains": list(domains),
        "bge_config": config,
        "judge": args.llm,
        "top_k": args.top_k,
        "penalty": args.penalty,
        "inputs": {
            str(path): [path.stat().st_size, path.stat().st_mtime_ns]
            for path in required
        },
    }
    manifest_path = output / "export_settings.json"
    if manifest_path.is_file():
        if json.loads(manifest_path.read_text(encoding="utf-8")) != manifest:
            parser.error("Saved experiment settings differ. Choose a new --out directory.")
    else:
        if output.exists() and any(output.iterdir()):
            parser.error(
                "Output directory has files but no export settings. "
                "Choose a new --out directory."
            )
        publish(
            manifest_path,
            lambda staged: staged.write_text(
                json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
            ),
        )

    def clean(text, strip_markup, normalize_spaces):
        if strip_markup:
            text = strip_html(text)
        return normalize_whitespace(text) if normalize_spaces else text

    def corpus(domain):
        for doc, text in iter_corpus(domain):
            yield doc, clean(
                text,
                config["strip_html_documents"],
                config["normalize_whitespace_documents"],
            )

    def result_path(domain):
        return output / "track1_tempo" / domain / f"run_1a_{args.split}.trec"

    domain_topics = {}
    for domain in domains:
        rows = load_topics_1a(domain, args.split)
        topics = {
            qid: clean(text, config["strip_html"], config["normalize_whitespace"])
            for qid, text in rows
        }
        if not topics or len(topics) != len(rows) or any(
            not qid or len(qid.split()) != 1 or qid.strip() != qid
            for qid in topics
        ):
            parser.error(f"{domain}: expected nonempty topics with unique, single-token IDs")
        domain_topics[domain] = topics

    pending = {}
    for domain, topics in domain_topics.items():
        destination = result_path(domain)
        if destination.is_file():
            validate_rankings(read_trec(destination), topics)
            print(f"{domain}: reusing {destination}", flush=True)
            continue

        first_stage = (
            output / "_bge_checkpoints" / f"{domain}.trec"
            if args.llm
            else destination
        )
        if not first_stage.is_file():
            print(f"{domain}: ranking {len(topics)} queries with BGE", flush=True)
            retriever = ChunkedDense(
                lambda: corpus(domain),
                **{
                    key: config[key]
                    for key in (
                        "model_name",
                        "batch_size",
                        "chunk_tokens",
                        "overlap_tokens",
                        "query_prefix",
                        "passage_prefix",
                    )
                },
            )
            try:
                rankings = retriever.search(topics)
            finally:
                retriever.close()
                del retriever

            validate_rankings(rankings, topics)
            publish(first_stage, lambda path: write_run(rankings, path, "reteco_bge_small"))

        if args.llm:
            pending[domain] = first_stage
        else:
            print(f"{domain}: wrote {destination}", flush=True)

    judge = None
    for domain, first_stage in pending.items():
        topics = domain_topics[domain]
        rankings = read_trec(first_stage)
        validate_rankings(rankings, topics)

        needed = {
            doc
            for qid, docs in rankings.items()
            if has_temporal_cue(topics[qid])
            for doc, _ in docs[:args.top_k]
        }
        if needed and args.penalty:
            passages = {doc: text for doc, text in corpus(domain) if doc in needed}
            if passages.keys() != needed:
                raise ValueError(f"{domain}: at least one ranked document is missing from the corpus")
            if judge is None:
                judge = TemporalLLMReranker(args.llm)

            # Scored for EVERY domain (not only the one that loaded the judge).
            probabilities = collect_llm_scores(
                rankings, topics, passages, judge.score, args.top_k
            )
            if any(
                not math.isfinite(p) or p < 0 or p > 1
                for row in probabilities.values()
                for p in row.values()
            ):
                raise ValueError(f"{domain}: judge returned an invalid probability")

            rankings = apply_penalty(rankings, probabilities, args.top_k, args.penalty)

        validate_rankings(rankings, topics)
        destination = result_path(domain)
        publish(destination, lambda path: write_run(rankings, path, "reteco_bge_temporal"))
        print(f"{domain}: wrote {destination}", flush=True)


if __name__ == "__main__":
    main()