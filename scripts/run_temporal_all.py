"""
Run BGE temporal reranking across all 13 RETECO Track 1a domains.

Phase 1: score BGE TRAIN runs for every domain using each candidate penalty.
Selection: select ONE global penalty from TRAIN macro temporal nDCG@10.
           Penalty 0.0 (no reranking) is kept unless another penalty beats it
           by at least --min-gain.
Phase 2: apply that penalty to each BGE DEV run and save separate TREC files.

Resume: completed domain-level training/dev jobs are skipped. If interrupted
during a domain, that domain is rerun. Delete runs/temporal_bge_progress.json
whenever src/temporal_rerank.py changes, or old numbers will be reused.
"""

import argparse
import json
import math
import os
import re
import subprocess
import sys
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[1]
RERANK_SCRIPT = ROOT / "src" / "temporal_rerank.py"
RUNS_DIR = ROOT / "runs"
OUTPUT_DIR = ROOT / "results" / "temporal_bge"
LOG_DIR = RUNS_DIR / "temporal_logs"
PROGRESS_FILE = RUNS_DIR / "temporal_bge_progress.json"

DOMAINS = [
    "bitcoin", "cardano", "economics", "genealogy", "history",
    "hsm", "iota", "law", "monero", "politics", "quant",
    "travel", "workplace",
]
DEFAULT_PENALTIES = [0.0, 0.1, 0.2, 0.3, 0.5]


def input_run(domain, split):
    return RUNS_DIR / f"bge_econ_1a_{split}_chunked_clean_{domain}.trec"


def output_run(domain, penalty):
    p = f"{penalty:.2f}".replace(".", "_")
    return OUTPUT_DIR / f"bge_temporal_{domain}_dev_penalty_{p}.trec"


def load_progress():
    if not PROGRESS_FILE.exists():
        return {"train": {}, "dev": {}, "selected_penalty": None}
    with open(PROGRESS_FILE, encoding="utf-8") as f:
        data = json.load(f)
    data.setdefault("train", {})
    data.setdefault("dev", {})
    data.setdefault("selected_penalty", None)
    return data


def save_progress(progress):
    PROGRESS_FILE.parent.mkdir(parents=True, exist_ok=True)
    temp = PROGRESS_FILE.with_suffix(".tmp")
    with open(temp, "w", encoding="utf-8") as f:
        json.dump(progress, f, indent=2, allow_nan=False)
    temp.replace(PROGRESS_FILE)


def log_and_run(command, log_path):
    print("\n$", " ".join(str(x) for x in command), flush=True)
    result = subprocess.run(
        command, cwd=ROOT, text=True,
        encoding="utf-8", errors="replace",
        env={**os.environ, "PYTHONIOENCODING": "utf-8"},
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
    )
    log_path.parent.mkdir(parents=True, exist_ok=True)
    log_path.write_text(result.stdout, encoding="utf-8")
    print(result.stdout, flush=True)
    if result.returncode:
        raise RuntimeError(
            f"Command failed ({result.returncode}); see {log_path}"
        )
    return result.stdout


# Accepts a number, "nan" or "N/A" in the temporal column.
RESULT_LINE = re.compile(
    r"^\s*([0-9]+(?:\.[0-9]+)?)\s+"
    r"([0-9]+(?:\.[0-9]+)?)\s+"
    r"(nan|n/a|[0-9]+(?:\.[0-9]+)?)\s*$",
    re.IGNORECASE,
)


def parse_metrics(text):
    parsed = {}
    for line in text.splitlines():
        match = RESULT_LINE.match(line)
        if not match:
            continue
        penalty = f"{float(match.group(1)):.2f}"
        overall = float(match.group(2))
        temporal = (
            None if match.group(3).lower() in ("nan", "n/a")
            else float(match.group(3))
        )
        parsed[penalty] = {"overall": overall, "temporal": temporal}
    return parsed


def build_command(args, domain, split, run_path, penalties):
    command = [
        sys.executable, str(RERANK_SCRIPT),
        "--domain", domain,
        "--split", split,
        "--run", str(run_path),
        "--llm", args.llm,
        "--top-k", str(args.top_k),
        "--batch-size", str(args.batch_size),
        "--penalties", *[str(p) for p in penalties],
    ]
    if args.data:
        command.extend(["--data", args.data])
    return command


def validate_inputs():
    missing = [
        str(input_run(domain, split))
        for domain in DOMAINS
        for split in ("train", "dev")
        if not input_run(domain, split).is_file()
    ]
    if missing:
        print("Missing expected BGE run files:")
        for path in missing:
            print("  ", path)
        print(
            "\nNo jobs were started. Expected names: "
            "bge_econ_1a_<train|dev>_chunked_clean_<domain>.trec"
        )
        raise SystemExit(2)


def run_training(args, progress):
    print("\n" + "=" * 72)
    print("PHASE 1 - BGE TRAIN: score candidate penalties")
    print("=" * 72)

    penalty_keys = {f"{p:.2f}" for p in args.penalties}

    for i, domain in enumerate(DOMAINS, 1):
        print(f"\n[{i}/{len(DOMAINS)}] TRAIN: {domain}", flush=True)
        previous = progress["train"].get(domain, {})
        if penalty_keys.issubset(previous.keys()):
            print("Already complete; skipping.")
            continue

        command = build_command(
            args, domain, "train", input_run(domain, "train"),
            args.penalties,
        )
        text = log_and_run(command, LOG_DIR / f"train_{domain}.log")
        metrics = parse_metrics(text)

        missing = penalty_keys - metrics.keys()
        if missing:
            raise RuntimeError(
                f"Could not parse penalty results {sorted(missing)} "
                f"for {domain}. Inspect train_{domain}.log"
            )

        progress["train"][domain] = metrics
        save_progress(progress)


def select_global_penalty(progress, penalties, min_gain):
    print("\n" + "=" * 72)
    print("GLOBAL PENALTY SELECTION - TRAIN ONLY")
    print("=" * 72)

    summary = {}
    for penalty in penalties:
        key = f"{penalty:.2f}"
        overall_values = []
        temporal_values = []

        for domain in DOMAINS:
            metrics = progress["train"][domain][key]
            overall_values.append(metrics["overall"])
            if metrics["temporal"] is not None:
                temporal_values.append(metrics["temporal"])

        summary[key] = {
            "macro_overall": mean(overall_values),
            "macro_temporal": (
                mean(temporal_values) if temporal_values else None
            ),
            "domains_with_temporal_queries": len(temporal_values),
        }

    print(f"{'Penalty':>10} {'Macro overall':>16} "
          f"{'Macro temporal':>18} {'Domains':>10}")
    for key, values in summary.items():
        temporal = values["macro_temporal"]
        temporal_display = f"{temporal:.4f}" if temporal is not None else "N/A"
        print(
            f"{key:>10} {values['macro_overall']:>16.4f} "
            f"{temporal_display:>18} "
            f"{values['domains_with_temporal_queries']:>10}"
        )

    valid = {
        key: values["macro_temporal"]
        for key, values in summary.items()
        if values["macro_temporal"] is not None
        and math.isfinite(values["macro_temporal"])
    }

    if valid:
        best = max(valid, key=valid.get)
        metric = "macro temporal-query nDCG@10"
        scores = valid
    else:
        scores = {k: v["macro_overall"] for k, v in summary.items()}
        best = max(scores, key=scores.get)
        metric = "macro overall nDCG@10 (no temporal subset available)"

    baseline = "0.00"
    selected = best
    if baseline in scores and best != baseline:
        gain = scores[best] - scores[baseline]
        if gain < min_gain:
            print(f"\nBest penalty {best} beats 0.00 by only {gain:.4f} "
                  f"(< min gain {min_gain}); keeping 0.00 (no reranking).")
            selected = baseline

    print(f"\nSelected penalty: {selected} using {metric}")
    return float(selected), summary


def run_development(args, progress, selected_penalty):
    print("\n" + "=" * 72)
    print("PHASE 2 - BGE DEV: evaluate the frozen TRAIN-selected penalty")
    print("=" * 72)

    for i, domain in enumerate(DOMAINS, 1):
        print(f"\n[{i}/{len(DOMAINS)}] DEV: {domain}", flush=True)
        destination = output_run(domain, selected_penalty)

        if (
            progress["dev"].get(domain) == f"success_{selected_penalty:.2f}"
            and destination.is_file()
        ):
            print("Already complete; skipping.")
            continue

        command = build_command(
            args, domain, "dev", input_run(domain, "dev"),
            [selected_penalty],
        )
        command.extend([
            "--write", str(selected_penalty),
            "--out", str(destination),
        ])

        log_and_run(command, LOG_DIR / f"dev_{domain}.log")

        if not destination.is_file():
            raise RuntimeError(f"Expected output was not created: {destination}")

        progress["dev"][domain] = f"success_{selected_penalty:.2f}"
        save_progress(progress)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--llm", required=True,
                        help="Hugging Face chat model ID or local model path")
    parser.add_argument("--top-k", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--penalties", type=float, nargs="+",
                        default=DEFAULT_PENALTIES)
    parser.add_argument("--min-gain", type=float, default=0.003,
                        help="Minimum macro train gain over penalty 0.0 "
                             "required to use reranking (default 0.003)")
    parser.add_argument("--data", default=None,
                        help="Optional RETECO data root")
    args = parser.parse_args()

    if args.top_k < 1 or args.batch_size < 1:
        parser.error("--top-k and --batch-size must be positive")
    if not args.penalties or any(p < 0 for p in args.penalties):
        parser.error("Provide non-negative penalty values")
    if len(set(args.penalties)) != len(args.penalties):
        parser.error("Penalty values must be unique")
    if 0.0 not in args.penalties:
        args.penalties = [0.0] + list(args.penalties)

    if not RERANK_SCRIPT.is_file():
        raise SystemExit(f"Missing reranker: {RERANK_SCRIPT}")

    validate_inputs()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    progress = load_progress()

    print("RETECO TRACK 1a - BGE TEMPORAL RERANKING")
    print(f"Domains: {len(DOMAINS)}")
    print(f"LLM: {args.llm}")
    print(f"Top-K: {args.top_k}")
    print(f"Penalties: {args.penalties}")

    run_training(args, progress)

    selected, summary = select_global_penalty(
        progress, args.penalties, args.min_gain
    )
    progress["selected_penalty"] = selected
    progress["training_macro_summary"] = summary
    save_progress(progress)

    run_development(args, progress, selected)

    print("\n" + "=" * 72)
    print("ALL 13 BGE DOMAIN JOBS COMPLETED")
    print("=" * 72)
    print(f"Selected TRAIN penalty: {selected:.2f}")
    print(f"DEV TREC outputs: {OUTPUT_DIR}")
    print(f"Logs: {LOG_DIR}")
    print(f"Progress: {PROGRESS_FILE}")


if __name__ == "__main__":
    main()