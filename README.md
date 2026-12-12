# RETECO Task 1a: Document Retrieval

This repository contains our work on RETECO Track 1a. Given a query, the system ranks documents by relevance. Our team handled Task 1a; the other pair worked on Task 1b.

## Dataset and evaluation

We evaluated on all 13 RETECO Track 1a domains. We report nDCG@10, which rewards relevant documents appearing higher in the ranking. The macro-average is calculated by averaging the 13 domain scores.

## Retrieval systems

### Official BM25 baseline

BM25 is a lexical retrieval method. It ranks documents using query words that also appear in the document. It gives more weight to informative words and accounts for how often a word appears and how long the document is. We used RETECO's official BM25 implementation and default settings: `k1=0.9`, `b=0.4`.

### Tuned BM25

This is the same BM25 method with different parameter values: `k1=1.5`, `b=0.8`. Changing these values changes how strongly BM25 responds to repeated query terms and document length. It is a tuned version of the baseline, not a separate retrieval method.

### Chunked BGE

BGE is a dense, semantic retrieval model (`BAAI/bge-small-en-v1.5`). It turns the query and document text into vectors, then ranks documents by vector similarity. This can match related meanings even when the query and document use different words.

Long documents are split into chunks of 450 tokens with 64-token overlap. BGE scores each chunk, and the document receives the score of its best-matching chunk. We strip HTML and normalize whitespace before retrieval. BGE searches the full domain collection; it does not rerank BM25 results.

## Results

Macro-average nDCG@10 across all 13 domains:

| System | Train | Dev |
|---|---:|---:|
| Official BM25 (`k1=0.9`, `b=0.4`) | 0.1075 | 0.1147 |
| Tuned BM25 (`k1=1.5`, `b=0.8`) | 0.1632 | 0.1803 |
| Chunked BGE | 0.2255 | **0.2641** |

BGE had the highest score on both splits. Tuning BM25 improved its scores over the official settings.

## Error analysis

The quantitative and qualitative dev-set analysis is in [`results/error_analysis.md`](results/error_analysis.md). It compares per-domain nDCG@10, MRR, and Recall@10, counts BGE wins and losses against tuned BM25, and shows two query-level examples with retrieved text and qrel grades. Rebuild it from the saved runs with:

```bash
python src/error_analysis.py
```

The report treats documents missing from qrels as unjudged and notes that BM25 settings were explored on economics dev.

## Reproducing the runs

Use Python 3.12 and Java 21. From Git Bash in the project folder:

```bash
py -3.12 -m venv .venv312
source .venv312/Scripts/activate
pip install -r RETECO/starter_kit/requirements.txt
pip install pytrec-eval-terrier
```

Download the dataset if it is not already in `reteco_data/`:

```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data
```

Run the 1a experiments across all domains:

```bash
python src/run_all_domains.py --config configs/bm25_official_1a_train.json
python src/run_all_domains.py --config configs/bm25_official_1a_dev.json
python src/run_all_domains.py --config configs/bm25_tuned_1a_train.json
python src/run_all_domains.py --config configs/bm25_tuned_1a_dev.json
python src/run_all_domains.py --config configs/bge_econ_1a_train_chunked_clean.json
python src/run_all_domains.py --config configs/bge_econ_1a_dev_chunked_clean.json
```

Per-domain scores are recorded in `results/results.csv`; macro-average scores are recorded in `results/domain_macro_summary.csv`. The all-domain runner skips domains that already have saved results.

## Notes on the results

We explored BM25 settings on the economics dev split earlier in the project. Therefore, the dev results should be presented with that history disclosed; dev was not a completely untouched split during experimentation.

## AI assistance

An AI assistant helped giving ideas and debug code. The team reviewed the code and reported results.
