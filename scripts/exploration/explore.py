import json, re, sys, collections

domain = sys.argv[1] if len(sys.argv) > 1 else "iota"
base = f"reteco_data/track1_tempo/{domain}"
rows = [json.loads(l) for l in open(f"{base}/steps_train.jsonl", encoding="utf-8")]
print("queries:", len(rows))

year = re.compile(r"\b(1[0-9]{3}|20[0-9]{2})\b")
rel = re.compile(r"\b(recent|recently|currently|now|latest|previously|before|after|since|last (year|month|week)|ago|early|later)\b", re.I)

stats = collections.Counter()
steps = collections.Counter()
for r in rows:
    q = re.sub(r"<[^>]+>", " ", r["query"])
    stats["explicit_year"] += bool(year.search(q))
    stats["relative_time_word"] += bool(rel.search(q))
    stats["no_time_signal"] += not (year.search(q) or rel.search(q))
    steps[len(r["steps"])] += 1

for k, v in stats.items():
    print(f"{k}: {v} ({100*v/len(rows):.0f}%)")
print("steps per query:", dict(sorted(steps.items())))
print("avg query words:", round(sum(len(r['query'].split()) for r in rows)/len(rows)))