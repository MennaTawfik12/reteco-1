"""Shared file names for the 1b pipeline, so every script works for any domain.

For the economics domain the names are the ones used so far, so existing files in
candidates/ and runs/ keep working. Other domains get their domain name in the file name.
"""
import os


def _name(domain):
    return "econ" if domain == "economics" else domain


def candidates_file(domain, split):
    """BM25 top-K candidates saved by save_candidates.py."""
    return f"candidates/{_name(domain)}_1b_{split}.json"


def dense_file(domain, split):
    """BGE-small chunked dense top-K candidates saved by dense_candidates.py."""
    return f"candidates/dense_{_name(domain)}_1b_{split}.json"


def rerank_cache_file(model, domain, split, tag):
    """Raw reranker scores {step_id: {doc_id: score}}, cached so tuning is free."""
    os.makedirs("scores", exist_ok=True)
    slug = model.replace("/", "_")
    return f"scores/{slug}_{_name(domain)}_1b_{split}_{tag}.json"


def run_file(domain, split, tag="rerank_v2"):
    return f"runs/{tag}_{_name(domain)}_1b_{split}.trec"
