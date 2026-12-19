"""Keep BOTH sides of a git merge conflict in results/results.csv (it is an append-only log).
Usage (project root):  python tools/resolve_results_csv.py
"""
path = "results/results.csv"
lines = open(path, encoding="utf-8").read().splitlines()
keep = [l for l in lines if not (l.startswith("<<<<<<<") or l.startswith("=======") or l.startswith(">>>>>>>"))]
open(path, "w", encoding="utf-8", newline="\n").write("\n".join(keep) + "\n")
print(f"{path}: removed {len(lines) - len(keep)} conflict marker lines, kept {len(keep)} rows")
