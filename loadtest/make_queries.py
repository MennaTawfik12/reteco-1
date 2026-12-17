"""Extract clean one-line dev queries for the load test. Run from the repo root."""
import json, sys
import html
sys.path.insert(0, "src")
from query_transforms import strip_html, normalize_whitespace

SRC = "reteco_data/track1_tempo/economics/examples_dev.jsonl"
OUT = "loadtest/queries.txt"
MAX_CHARS = 1500   # keeps GET URLs short; the model truncates long inputs anyway

n = 0
with open(SRC, encoding="utf-8") as f, open(OUT, "w", encoding="utf-8") as out:
    for line in f:
        q = normalize_whitespace(html.unescape(strip_html(json.loads(line)["query"])))
        q = q.replace("\n", " ").strip()[:MAX_CHARS]
        if q:
            out.write(q + "\n")
            n += 1
print("Wrote", n, "queries to", OUT)