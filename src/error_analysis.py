"""Build a reproducible dev-set error analysis for the three RETECO 1a systems."""

import html
import json
from pathlib import Path

import pytrec_eval

from common import DATA, load_qrels, load_topics_1a
from query_transforms import strip_html


ROOT = Path(__file__).resolve().parent.parent
DOMAINS = sorted(p.name for p in (ROOT / DATA / "track1_tempo").iterdir() if p.is_dir())
SYSTEMS = {
    "Official BM25": "bm25_official_1a_dev_{domain}",
    "Tuned BM25": "bm25_tuned_1a_dev_{domain}",
    "BGE": "bge_econ_1a_dev_chunked_clean_{domain}",
}
METRICS = {"ndcg_cut.10", "recip_rank", "recall.10"}
METRIC_KEYS = {
    "ndcg_cut.10": "ndcg_cut_10",
    "recip_rank": "recip_rank",
    "recall.10": "recall_10",
}


def read_run(path):
    run = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            qid, _, docid, _, score, _ = line.split()
            run.setdefault(qid, {})[docid] = float(score)
    return run


def read_documents(domain):
    path = ROOT / DATA / "track1_tempo" / domain / "documents.jsonl"
    docs = {}
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            docs[str(row.get("id", row.get("doc_id")))] = row.get("content", "")
    return docs


def mean(values):
    return sum(values) / len(values) if values else 0.0


def readable(text):
    return " ".join(html.unescape(strip_html(str(text))).split())


def main():
    per_domain = {name: {} for name in SYSTEMS}
    per_query = {}
    domain_topics = {}
    domain_qrels = {}
    runs_by_domain = {}

    for domain in DOMAINS:
        qrels = load_qrels(domain, "dev", "1a")
        domain_qrels[domain] = qrels
        domain_topics[domain] = dict(load_topics_1a(domain, "dev"))
        evaluator = pytrec_eval.RelevanceEvaluator(qrels, METRICS)
        runs = {}
        evaluated = {}
        for system, template in SYSTEMS.items():
            run = read_run(ROOT / "runs" / f"{template.format(domain=domain)}.trec")
            runs[system] = run
            evaluated[system] = evaluator.evaluate(run)
            per_domain[system][domain] = {
                metric: mean([row.get(METRIC_KEYS[metric], 0.0) for row in evaluated[system].values()])
                for metric in METRICS
            }
        runs_by_domain[domain] = runs
        for qid in qrels:
            per_query[(domain, qid)] = {
                system: evaluated[system].get(qid, {key: 0.0 for key in METRIC_KEYS.values()})
                for system in SYSTEMS
            }

    total_topics = sum(len(qrels) for qrels in domain_qrels.values())
    macro_scores = {
        system: {
            metric: mean([per_domain[system][d][metric] for d in DOMAINS])
            for metric in METRICS
        }
        for system in SYSTEMS
    }
    domain_delta = {
        d: per_domain["BGE"][d]["ndcg_cut.10"] - per_domain["Tuned BM25"][d]["ndcg_cut.10"]
        for d in DOMAINS
    }
    domain_wins = sum(v > 1e-9 for v in domain_delta.values())
    domain_ties = sum(abs(v) <= 1e-9 for v in domain_delta.values())
    domain_losses = len(DOMAINS) - domain_wins - domain_ties
    query_delta = {
        key: per_query[key]["BGE"].get("ndcg_cut_10", 0.0)
        - per_query[key]["Tuned BM25"].get("ndcg_cut_10", 0.0)
        for key in per_query
    }
    query_wins = sum(v > 1e-9 for v in query_delta.values())
    query_ties = sum(abs(v) <= 1e-9 for v in query_delta.values())
    query_losses = len(query_delta) - query_wins - query_ties

    lines = [
        "# RETECO Task 1a Error Analysis", "",
        "## Scope and method", "",
        f"This analysis compares the official BM25, tuned BM25, and chunked BGE runs on the **dev split across all {len(DOMAINS)} domains** ({total_topics} topics). It uses the supplied qrels and saved top-1000 TREC runs. nDCG@10, MRR, and Recall@10 are calculated per topic, averaged within each domain, then macro-averaged equally across domains. No qrels or rankings were changed.", "",
        "A qrel grade of 0 means judged nonrelevant. A document absent from the qrels is **unjudged**, not confirmed nonrelevant. The qualitative examples show each retrieved document's qrel grade; they do not treat unjudged documents as negatives.", "",
        "## Quantitative comparison", "",
        "| System | Macro nDCG@10 | Macro MRR | Macro Recall@10 |", "|---|---:|---:|---:|",
    ]
    for system in SYSTEMS:
        m = macro_scores[system]
        lines.append(f"| {system} | {m['ndcg_cut.10']:.4f} | {m['recip_rank']:.4f} | {m['recall.10']:.4f} |")
    lines.extend([
        "",
        f"BGE beats tuned BM25 in **{domain_wins}/{len(DOMAINS)} domains**, ties in {domain_ties}, and scores lower in {domain_losses}. On a per-topic comparison, BGE has higher nDCG@10 on {query_wins}/{total_topics} topics, ties on {query_ties}, and scores lower on {query_losses}. Per-topic win counts mean only that the metric differs; they do not indicate the size of the difference.", "",
        "### Per-domain nDCG@10", "",
        "| Domain | Topics | Official BM25 | Tuned BM25 | BGE | BGE − tuned |", "|---|---:|---:|---:|---:|---:|",
    ])
    for d in DOMAINS:
        values = [per_domain[s][d]["ndcg_cut.10"] for s in SYSTEMS]
        lines.append(f"| {d} | {len(domain_qrels[d])} | {values[0]:.4f} | {values[1]:.4f} | {values[2]:.4f} | {values[2]-values[1]:+.4f} |")
    worst_domains = sorted(domain_delta.items(), key=lambda item: item[1])[:3]
    best_domains = sorted(domain_delta.items(), key=lambda item: item[1], reverse=True)[:3]
    lines.extend([
        "", "The largest BGE gains over tuned BM25 are in "
        + ", ".join(f"{d} ({v:+.4f})" for d, v in best_domains)
        + ". The weakest comparisons are "
        + ", ".join(f"{d} ({v:+.4f})" for d, v in worst_domains)
        + ". These differences show where the systems vary; they do not identify a cause by themselves.", "",
        "## Qualitative query examples", "",
        "The examples are selected mechanically: the query with the largest positive BGE-versus-tuned nDCG@10 difference, and the query with the largest negative difference. Retrieved excerpts are included to make the ranking inspectable.", "",
    ])
    ordered = sorted(query_delta, key=lambda key: query_delta[key])
    selected = [("Largest BGE gain", ordered[-1]), ("Largest BGE loss", ordered[0])]
    for label, (domain, qid) in selected:
        query = readable(domain_topics[domain].get(qid, "[query text unavailable]"))
        if len(query) > 600:
            query = query[:600].rsplit(" ", 1)[0] + "… [query excerpt]"
        qrel = domain_qrels[domain].get(qid, {})
        relevant_count = sum(float(rel) > 0 for rel in qrel.values())
        delta = query_delta[(domain, qid)]
        lines.extend([
            f"### {label}: {domain}, topic `{qid}`", "", f"Query: {query}", "",
            f"Qrels contain {len(qrel)} judged documents; {relevant_count} have positive relevance. Per-topic nDCG@10: official BM25 {per_query[(domain, qid)]['Official BM25'].get('ndcg_cut_10', 0.0):.4f}; tuned BM25 {per_query[(domain, qid)]['Tuned BM25'].get('ndcg_cut_10', 0.0):.4f}; BGE {per_query[(domain, qid)]['BGE'].get('ndcg_cut_10', 0.0):.4f} (BGE − tuned {delta:+.4f}).", "",
        ])
        docs = read_documents(domain)
        for system in SYSTEMS:
            ranked = sorted(runs_by_domain[domain][system].get(qid, {}).items(), key=lambda pair: pair[1], reverse=True)
            rank_by_doc = {docid: rank for rank, (docid, _) in enumerate(ranked, 1)}
            relevant_ranks = [rank_by_doc[docid] for docid, rel in qrel.items() if float(rel) > 0 and docid in rank_by_doc]
            best_rank = min(relevant_ranks) if relevant_ranks else None
            lines.append(f"**{system}:** best judged-relevant rank = {best_rank if best_rank is not None else 'not in top 1000'}.")
            for rank, (docid, score) in enumerate(ranked[:3], 1):
                rel = qrel.get(docid)
                status = f"grade {rel}" if rel is not None else "unjudged"
                text = readable(docs.get(docid, "[document text unavailable]"))
                excerpt = text[:260] + ("…" if len(text) > 260 else "")
                lines.append(f"- Rank {rank}, score {score:.4f}, {status}, `{docid}`: {excerpt}")
            lines.append("")
        tuned_ranked = sorted(runs_by_domain[domain]["Tuned BM25"].get(qid, {}).items(), key=lambda pair: pair[1], reverse=True)
        bge_ranked = sorted(runs_by_domain[domain]["BGE"].get(qid, {}).items(), key=lambda pair: pair[1], reverse=True)
        tuned_positions = {docid: rank for rank, (docid, _) in enumerate(tuned_ranked, 1)}
        bge_positions = {docid: rank for rank, (docid, _) in enumerate(bge_ranked, 1)}
        tuned_rel = [tuned_positions[docid] for docid, rel in qrel.items() if float(rel) > 0 and docid in tuned_positions]
        bge_rel = [bge_positions[docid] for docid, rel in qrel.items() if float(rel) > 0 and docid in bge_positions]
        tuned_best = min(tuned_rel) if tuned_rel else None
        bge_best = min(bge_rel) if bge_rel else None
        if tuned_best is not None and bge_best is not None:
            if label == "Largest BGE gain":
                interpretation = f"Here BGE brings a judged-relevant document to rank {bge_best}, while tuned BM25's first judged-relevant result is rank {tuned_best}."
            else:
                interpretation = f"Here tuned BM25 ranks a judged-relevant document at {tuned_best}, while BGE's first judged-relevant result is rank {bge_best}; BGE's top results are therefore a query-level miss against the available judgments."
            lines.extend([f"**What this example shows:** {interpretation}", ""])
    lines.extend([
        "## Error patterns and limitations", "",
        "- **Uneven domain results:** BGE's gain is not uniform. The table shows domains where it gains and loses against tuned BM25.",
        "- **Relevant documents below the cutoff:** nDCG@10 rewards judged-relevant documents near the top. Relevant documents ranked below 10 do not contribute to nDCG@10.",
        "- **Lexical and semantic mismatches:** BM25 can miss relevant paraphrases that share few query words. Dense BGE can retrieve semantically related text that misses a specific entity, date, or relation. Inspect the excerpts and judgments above before assigning a cause.",
        "- **Incomplete judgments:** a returned document marked unjudged may still be useful. Scores measure agreement with the supplied qrels, which may not cover every relevant document.",
        "- **Small dev set:** topic counts vary across domains and are small in some domains. Treat these differences as descriptive; this report does not claim statistical significance.",
        "- **Exploration history:** BM25 parameters were explored on economics dev earlier in the project. Disclose this when reporting dev comparisons; dev was not untouched during development.", "",
        "## Reproduction", "",
        "From the repository root, run `python src/error_analysis.py`. The script reads the saved dev runs and official qrels and rewrites this report. It requires RETECO data under `reteco_data/track1_tempo` (or `RETECO_DATA`) and `pytrec_eval`.", "",
    ])
    output = ROOT / "results" / "error_analysis.md"
    output.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {output}")
    for system, metrics in macro_scores.items():
        print(f"{system}: nDCG@10={metrics['ndcg_cut.10']:.4f}, MRR={metrics['recip_rank']:.4f}, Recall@10={metrics['recall.10']:.4f}")
    print(f"BGE vs tuned: domains {domain_wins} wins/{domain_ties} ties/{domain_losses} losses; topics {query_wins} wins/{query_ties} ties/{query_losses} losses")


if __name__ == "__main__":
    main()
