import argparse
import csv
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

parser = argparse.ArgumentParser()
parser.add_argument("--config", required=True)
args = parser.parse_args()

config_path = Path(args.config)
if not config_path.is_absolute():
    config_path = ROOT / config_path

base_config = json.loads(config_path.read_text(encoding="utf-8"))
domain_root = ROOT / "reteco_data" / "track1_tempo"
domains = sorted(path.name for path in domain_root.iterdir() if path.is_dir())

if not domains:
    raise RuntimeError(f"No domain folders found in {domain_root}")

results_path = ROOT / "results" / "results.csv"

def read_rows():
    if not results_path.exists():
        return []
    with results_path.open(newline="", encoding="utf-8") as file:
        return list(csv.reader(file))

def get_saved_scores():
    scores = {}
    for row in read_rows():
        if len(row) < 6:
            continue
        domain = row[3]
        expected_name = f"{base_config['name']}_{domain}"
        if (
            domain in domains
            and row[1] == expected_name
            and row[2] == base_config["subtrack"]
            and row[4] == base_config["split"]
        ):
            scores[domain] = float(row[5])
    return scores

scores_by_domain = get_saved_scores()
print(f"Already completed: {len(scores_by_domain)} of {len(domains)} domains")

print(f"Running {base_config['name']} on {len(domains)} domains")
print(f"Split: {base_config['split']}")

with tempfile.TemporaryDirectory() as temp_dir:
    for domain in domains:
        if domain in scores_by_domain:
            print(f"\nSkipping {domain}: result is already saved")
            continue
        run_config = dict(base_config)
        run_config["domain"] = domain
        run_config["name"] = f"{base_config['name']}_{domain}"

        temp_config_path = Path(temp_dir) / f"{domain}.json"
        temp_config_path.write_text(
            json.dumps(run_config, indent=2),
            encoding="utf-8",
        )

        print(f"\n=== {domain} ===")
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "src" / "run_experiment.py"),
                "--config",
                str(temp_config_path),
            ],
            cwd=ROOT,
            check=True,
        )

scores_by_domain = get_saved_scores()
missing = [domain for domain in domains if domain not in scores_by_domain]

if missing:
    print(f"Still missing results for: {', '.join(missing)}")
    raise SystemExit(1)

macro_score = sum(scores_by_domain.values()) / len(domains)
print(f"\nMacro-average nDCG@10 across {len(domains)} domains: {macro_score:.4f}")

summary_path = ROOT / "results" / "domain_macro_summary.csv"
write_header = not summary_path.exists() or summary_path.stat().st_size == 0

with summary_path.open("a", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    if write_header:
        writer.writerow(["timestamp", "experiment", "split", "domains", "macro_nDCG@10"])
    writer.writerow([
        time.strftime("%Y-%m-%d %H:%M:%S"),
        base_config["name"],
        base_config["split"],
        len(domains),
        f"{macro_score:.4f}",
    ])