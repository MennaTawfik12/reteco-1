# RETECO Task 1a: Document Retrieval

This repository contains our work on RETECO Track 1a. Given a query, the system ranks documents by relevance. Our team handled Task 1a; the other pair worked on Task 1b.

## Dataset and evaluation

We evaluated on all 13 RETECO Track 1a domains. We report nDCG@10, which rewards relevant documents appearing higher in the ranking. The macro-average is calculated by averaging the 13 domain scores.

## Systems

- **Official BM25:** RETECO’s BM25 implementation and default settings (`k1=0.9`, `b=0.4`).
- **Tuned BM25:** The same implementation with `k1=1.5`, `b=0.8`.
- **Chunked BGE:** `BAAI/bge-small-en-v1.5`. Documents are split into chunks of 450 tokens with 64-token overlap. The document score is its highest-scoring chunk. We strip HTML and normalize whitespace before retrieval.

## Results

Macro-average nDCG@10 across all 13 domains:

| System | Train | Dev |
|---|---:|---:|
| Official BM25 | 0.1075 | 0.1147 |
| Tuned BM25 (`k1=1.5`, `b=0.8`) | 0.1632 | 0.1803 |
| Chunked BGE | 0.2255 | **0.2641** |

BGE had the highest score on both splits. Tuning BM25 improved its scores over the official settings.

## Reproducing the runs

Use Python 3.12 and Java 21. From Git Bash in the project folder:

```bash
py -3.12 -m venv .venv312
source .venv312/Scripts/activate
pip install -r RETECO/starter_kit/requirements.txt
pip install pytrec-eval-terrier
