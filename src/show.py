import json, re, sys

domain, i = sys.argv[1], int(sys.argv[2])
base = f"reteco_data/track1_tempo/{domain}"
rows = [json.loads(l) for l in open(f"{base}/steps_train.jsonl", encoding="utf-8")]
docs = {}
for l in open(f"{base}/documents.jsonl", encoding="utf-8"):
    d = json.loads(l)
    docs[d.get("id", d.get("doc_id"))] = d["content"]

r = rows[i]
print("ID:", r["id"])
print("QUERY:", re.sub(r"<[^>]+>", " ", r["query"])[:800])
for s in r["steps"]:
    print("\n--", s["step_id"], "|", s["step_instruction"])
    for g in s["gold_ids"]:
        print("   GOLD", g, "->", docs.get(g, "(missing)")[:400].replace("\n", " "))