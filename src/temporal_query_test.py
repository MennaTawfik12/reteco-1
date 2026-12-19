"""Temporal cue test for the BM25 query (needs Java + pyserini, like save_candidates.py).

Idea: our short query keeps only the first sentence of the post (20 words) plus the step. If the post
mentions a year later on ("... since the 2008 crisis ..."), that time cue is thrown away.
This script adds the years found in the WHOLE post to the query and measures nDCG@10.

Variants (all BM25, same index):
  base          20-word title + step                      (our final query)
  years         base + years found in the whole post and the step (only the ones not already in base)
  years_x2      same, each year repeated twice (more weight)
  years_only_if_missing  years added only when the base query has no year at all

Prints the share of steps that have a year in the whole post vs. in the base query.

Usage (from the project root, JAVA_HOME set):
  python src/temporal_query_test.py
  python src/temporal_query_test.py --domain law --splits dev
"""
import argparse, re
from common import load_corpus, load_topics_1b, load_qrels, ndcg10
from retrievers import BM25
from query_transforms import strip_html, title_words

YEAR = re.compile(r"\b(1[5-9]\d\d|20\d\d)\b")


def years_of(text):
    return list(dict.fromkeys(YEAR.findall(text)))  # unique, in order of appearance


def build_variants(post, step):
    base = title_words(post, 20) + " " + step
    in_base = set(years_of(base))
    extra = [y for y in years_of(strip_html(post) + " " + step) if y not in in_base]
    return {
        "base": base,
        "years": base + (" " + " ".join(extra) if extra else ""),
        "years_x2": base + (" " + " ".join(extra * 2) if extra else ""),
        "years_only_if_missing": base + (" " + " ".join(extra) if extra and not in_base else ""),
    }, bool(years_of(strip_html(post) + " " + step)), bool(in_base)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--domain", default="economics")
    p.add_argument("--splits", nargs="+", default=["train", "dev"])
    args = p.parse_args()

    corpus = load_corpus(args.domain)
    retriever = BM25(corpus)
    for split in args.splits:
        rows = load_topics_1b(args.domain, split)
        qrels = load_qrels(args.domain, split, "1b")
        topics = {name: {} for name in ["base", "years", "years_x2", "years_only_if_missing"]}
        whole_post, in_base_count = 0, 0
        for t, post, step in rows:
            variants, has_whole, has_base = build_variants(post, step)
            whole_post += has_whole
            in_base_count += has_base
            for name, text in variants.items():
                topics[name][t] = text
        print(f"\n=== {args.domain} {split}: {len(rows)} steps ===")
        print(f"steps with a year in the whole post/step: {whole_post} ({100 * whole_post / len(rows):.0f}%) | "
              f"in the base query: {in_base_count} ({100 * in_base_count / len(rows):.0f}%)")
        for name, tp in topics.items():
            print(f"  {name:24s} nDCG@10 = {ndcg10(retriever.search(tp, k=10), qrels):.4f}")
