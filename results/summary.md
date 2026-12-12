# RETECO 1a Results: Economics

This file reports economics-domain results. The train split has 58 topics; the dev split has 25. Higher nDCG@10 is better.

## Main comparison

| System | Train nDCG@10 | Dev nDCG@10 | Notes |
|---|---:|---:|---|
| Official BM25 (`k1=0.9`, `b=0.4`) | 0.0382 | 0.0467 | Reproduced official baseline |
| Selected BM25 (`k1=1.5`, `b=0.8`) | 0.0917 | 0.1053* | Same BM25 method with tuned parameters |
| E5, chunked and cleaned | 0.0715 | 0.0811 | Earlier candidate; not selected |
| **BGE-small-en-v1.5, chunked and cleaned** | **0.1479** | **0.1394** | Selected advanced system |

\* BM25 settings were explored on dev before the train comparison. Treat this dev value as exploratory. The selected BGE configuration was evaluated on train and then checked on dev.

For results across all 13 domains, including per-domain scores and query-level examples, see [`error_analysis.md`](error_analysis.md).

## Other recorded experiments

### BM25 dev parameter exploration

| `k1` | `b` | Processing | Dev nDCG@10 |
|---:|---:|---|---:|
| 0.9 | 0.4 | Raw (official baseline) | 0.0467 |
| 0.6 | 0.4 | Raw | 0.0351 |
| 1.2 | 0.4 | Raw | 0.0467 |
| 1.5 | 0.4 | Raw | 0.0604 |
| 1.5 | 0.2 | Raw | 0.0187 |
| 1.5 | 0.6 | Raw | 0.0940 |
| 1.5 | 0.8 | Raw | 0.1053 |
| 0.6 | 0.8 | Raw | 0.0699 |
| 0.9 | 0.8 | Raw | 0.0890 |
| 1.2 | 0.8 | Raw | 0.0993 |
| 1.5 | 0.8 | Strip HTML from query | 0.1017 |
| 1.5 | 0.8 | Strip HTML from documents | 0.1059 |

The HTML-document result is 0.0006 above the raw-text result. Some runs reused a config name; `results/results.csv` retains their timestamps.

### BM25 train checks

| `k1` | `b` | Train nDCG@10 |
|---:|---:|---:|
| 0.9 | 0.4 | 0.0382 |
| 1.5 | 0.6 | 0.0771 |
| 1.5 | 0.8 | **0.0917** |
| 1.5 | 1.0 | 0.0902 |

 ### Exploratory E5 model (not selected)

| E5 configuration | Train nDCG@10 | Dev nDCG@10 |
|---|---:|---:|
| Raw | 0.0678 | 0.0712 |
| Chunked | 0.0778 | — |
| Chunked and cleaned | 0.0715 | 0.0811 |

### BGE ablations (economics train only)

Each run changes one setting from the BGE reference. These results cover economics train only; they do not establish how the settings behave across all domains.

| Configuration | Train nDCG@10 | Difference from reference |
|---|---:|---:|
| Reference: 450-token chunks, HTML stripped, query prefix used | 0.1479 | — |
| No query prefix | 0.1471 | -0.0008 |
| No document HTML stripping | 0.1482 | +0.0003 |
| 256-token chunks | 0.1435 | -0.0044 |

The query-prefix and HTML-stripping results are nearly unchanged on this split. The smaller chunks scored slightly lower.

## Query-level inspection example

Query `60625_152` asks whether an economic expansion must end in a recession. The retrieval system received the full query text, including its contextual paragraphs; the sentence above is only a short description.

The qrels mark eight documents as relevant. The selected tuned BM25 run (`k1=1.5`, `b=0.8`) retrieved all eight within its top 1,000 results, with the first at rank 21. BGE retrieved five, with the first at rank 28. Neither system placed a judged-relevant document in the top 10. Both ranked an unjudged document first. “Unjudged” means the qrels do not provide a relevance label; it does not necessarily mean the document is irrelevant.

## Full run record

`results/results.csv` retains timestamps and scores for experiment runs, including exploratory experiments, E5, and the BGE ablations. The corresponding experiment configs are in `configs/`.
