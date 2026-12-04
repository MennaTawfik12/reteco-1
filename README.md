# RETECO Task 1a: BM25 Experiments

## Scope

This README records the work completed for RETECO Track 1a on the economics domain. All tuning scores below use the **development split** and the official nDCG@10 metric. The economics dev split contains 25 topics. These are model-selection results; no test-split result is reported here.

## Baseline

The organizers' official BM25 baseline for economics 1a scored:

| Split | Topics | nDCG@10 |
|---|---:|---:|
| Train | 58 | 0.0382 |
| Dev | 25 | 0.0467 |

The local experiment runner reproduced the dev score with the official BM25 settings, `k1=0.9` and `b=0.4`.

## Changes made

- Made `k1` and `b` configurable in `src/retrievers.py` and passed those values from the JSON configuration in `src/run_experiment.py`.
- Added one JSON configuration per named run under `configs/`.
- The runner appends a score record to `results/results.csv` and writes a TREC ranking file under `runs/`.

Run an experiment from the repository root with:

```bash
python src/run_experiment.py --config configs/CONFIG_NAME.json
```

## BM25 parameter experiments

The following table lists every parameter setting tested on economics dev. The official baseline is `k1=0.9, b=0.4`.

| `k1` | `b` | Text processing | nDCG@10 |
|---:|---:|---|---:|
| 0.9 | 0.4 | Raw | 0.0467 |
| 0.6 | 0.4 | Raw | 0.0351 |
| 1.2 | 0.4 | Raw | 0.0467 |
| 1.5 | 0.4 | Raw | 0.0604 |
| 1.5 | 0.2 | Raw | 0.0187 |
| 1.5 | 0.6 | Raw | 0.0940 |
| 1.5 | 0.8 | Raw | 0.1053 |
| 0.6 | 0.8 | Raw | 0.0699 |
| 0.9 | 0.8 | Raw | 0.0890 |
| 1.2 | 0.8 | Raw | 0.0993 |
| 1.5 | 0.8 | Strip HTML from queries | 0.1017 |
| 1.5 | 0.8 | Strip HTML from documents | **0.1059** |

The highest observed dev score was **0.1059** with HTML stripped from documents. The raw-text score at the same BM25 settings was **0.1053**, a difference of 0.0006. These results are nearly tied, so they do not show a clear improvement from document cleaning.

## Run log details

Each `results/results.csv` row has these fields, in order:

1. Run timestamp
2. Experiment name
3. Subtask
4. Domain
5. Split
6. nDCG@10 score
7. Short Git commit hash

For example, `bm25_econ_1a_dev_k1_0.6` is an economics 1a dev run using `k1=0.6`; its score was 0.0351.

The HTML preprocessing runs reused the same experiment name. The CSV contains two query-cleaning runs at 0.1017 and one document-cleaning run at 0.1059 under that name. Use distinct names for future query and document preprocessing configs so each run is easy to identify. The TREC file is named from the experiment name, so reusing a name overwrites that run file.

The Git hash recorded for these runs was `aee6b04`. It identifies the latest commit at run time; since the experiment code and configs had not yet been committed, the hash alone does not identify the uncommitted working-tree changes. Commit the final code/configs and rerun selected configurations to create a fully reproducible record tied to that revision.

## Current status

- The official 1a BM25 baseline is reproduced on economics.
- BM25 parameter tuning and initial HTML preprocessing comparisons are recorded above.
- The highest score so far is a dev result, not a final test result.
- An advanced retrieval approach and final test evaluation remain to be completed.
