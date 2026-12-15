"""Shared file names for the 1b pipeline, so every script works for any domain.

For the economics domain the names are exactly the ones used so far, so the existing
files in candidates/ and runs/ keep working. Other domains get their domain name in the file name.
"""


def _tag(domain):
    return "" if domain == "economics" else f"{domain}_"


def candidates_file(domain, split):
    name = "econ" if domain == "economics" else domain
    return f"candidates/{name}_1b_{split}.json"


def ce_first_file(domain, split, mode, topn):
    return f"candidates/ce_{_tag(domain)}{split}_{mode}_{topn}.json"


def ce_best_file(domain, split, topn):
    return f"candidates/cebest_{_tag(domain)}{split}_{topn}.json"


def run_file(domain, split):
    return f"runs/final_{_tag(domain)}1b_{split}.trec"

with open("/content/reteco-1/src/paths.py", "a") as f:
    f.write('''

def scores_file(model, domain, split, tag):
    import os
    os.makedirs("scores", exist_ok=True)
    name = "econ" if domain == "economics" else domain
    return f"scores/{model}_{name}_1b_{split}_{tag}.json"
''')
