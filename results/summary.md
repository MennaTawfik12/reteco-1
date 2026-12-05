# RETECO 1a Results: Economics

Metric: macro-averaged nDCG@10. Higher is better. Train has 58 topics; dev has 25.

## Main comparison

| System | Train | Dev | Notes |
|---|---:|---:|---|
| Official BM25 (`k1=0.9`, `b=0.4`) | 0.0382 | 0.0467 | Reproduced official baseline |
| Selected BM25 (`k1=1.5`, `b=0.8`) | 0.0917 | 0.1053* | BM25 parameter comparison |
| E5, chunked and cleaned | 0.0715 | 0.0811 | Earlier candidate; not selected |
| **BGE-small-en-v1.5, chunked and cleaned** | **0.1479** | **0.1394** | Selected advanced system |

\* BM25 settings were explored on dev before the train comparison. Treat this dev value as exploratory. The chosen BGE setup was evaluated on train first, then checked on dev.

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

The HTML-document result is only 0.0006 above raw text. The runs that reused a config name are preserved in the CSV; use the config and timestamp to distinguish them.

### BM25 train checks

| `k1` | `b` | Train nDCG@10 |
|---:|---:|---:|
| 0.9 | 0.4 | 0.0382 |
| 1.5 | 0.6 | 0.0771 |
| 1.5 | 0.8 | **0.0917** |
| 1.5 | 1.0 | 0.0902 |

### E5 candidate checks

| E5 configuration | Train | Dev |
|---|---:|---:|
| Raw | 0.0678 | 0.0712 |
| Chunked | 0.0778 | — |
| Chunked and cleaned | 0.0715 | 0.0811 |

## Query-level inspection example

Query `60625_152` asks whether an expansion must end in a recession. Eight documents are marked relevant in the qrels. BM25 retrieved all eight within 1,000 results (best judged relevant rank 21); BGE retrieved five (best judged relevant rank 28). Neither placed a judged relevant document in the top 10. Both ranked an apparently relevant but unjudged document first. This example illustrates that the qrels may not cover every document a human considers relevant; the official scores still use the supplied qrels unchanged.

## Full run record

`results/results.csv` retains timestamps and scores for all experiment runs, including exploratory runs and E5. This summary is a compact, readable view of the selected comparisons.
