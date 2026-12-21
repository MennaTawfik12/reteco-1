# RETECO Task 1a: Document Retrieval

SemEval-2027 Task 1 (RETECO, reasoning-oriented retrieval), sub-track **1a**.
Given a query, the system ranks the documents of a domain collection by relevance.

This branch contains the Track 1a system, development experiments, and a prediction exporter. **Plain chunked BGE-small is the selected Track 1a competition system.** Track 1b is maintained on [`1b-query-rank`](https://github.com/MennaTawfik12/reteco-1/tree/1b-query-rank).

| Item | Value |
|---|---|
| Team name | Semantic 02-24-03403 |
| Dataset version | RETECO-SemEval2027 v1.1 |
| Starter kit commit | `7ee8acf` |

```bash
git clone https://github.com/MennaTawfik12/reteco-1.git
cd reteco-1
git checkout task1a-bm25-experiments
```

## 1. Summary of results

Macro-average nDCG@10 over all 13 domains (official metric):

| System | Train | Dev |
|---|---:|---:|
| Official BM25 baseline (`k1=0.9`, `b=0.4`) | 0.1075 | 0.1147 |
| Tuned BM25 (`k1=1.5`, `b=0.8`) | 0.1632 | 0.1803 |
| Chunked BGE-small (`BAAI/bge-small-en-v1.5`) | **0.2255** | 0.2641 |
| BGE + temporal LLM reranking (`0.50` penalty) | Unreported | **0.2686** |

The official BM25 scores match the organizers' reference values. The selected submission system is plain chunked BGE-small, at 0.2641 on dev. The temporal reranker is a separate dev experiment. It improved nDCG@10 in eight domains and lowered it in five. The reranked score comes from rescoring the 13 committed dev rankings against the official judgments. The train values shown here are for the first-stage systems. See the [experiment summary](results/summary.md) for the comparison and the [error analysis](results/error_analysis.md) for the per-domain scores.

**Pilot domain.** We chose the BM25 parameters and the dense-model setup while experimenting on the `economics` domain (train and dev), so economics dev is not a clean held-out set. For a comparison that excludes it, here is the dev macro over the remaining 12 domains, computed from the per-domain dev scores in [`results/error_analysis.md`](results/error_analysis.md):

| System | Dev macro, 13 domains | Dev macro, 12 domains (without economics) |
|---|---:|---:|
| Official BM25 | 0.1147 | 0.1204 |
| Tuned BM25 | 0.1803 | 0.1866 |
| Chunked BGE-small | 0.2641 | 0.2745 |
| BGE + temporal LLM reranking | 0.2686 | 0.2783 |

The ranking of systems is the same either way.

The first-stage run logs are in `results/results.csv` and `results/domain_macro_summary.csv`. The reranked dev files are in [`results/temporal_bge/`](results/temporal_bge).

## 2. Systems

### Official BM25 baseline

BM25 is a lexical retrieval method: it scores a document by the query words it contains, giving more weight to rarer words and accounting for term frequency and document length. We use the organizers' official BM25 implementation and default settings (`k1=0.9`, `b=0.4`). The code in `src/retrievers.py` is adapted from the official starter kit and marked as such.

### Tuned BM25

The same BM25 method with different parameters, `k1=1.5` and `b=0.8`, which change how strongly scores respond to repeated query terms and to document length. The values were selected in a sweep on economics (see `results/summary.md`).

### Chunked BGE-small (selected competition system)

BGE (`BAAI/bge-small-en-v1.5`) is a dense retrieval model: it maps the query and the text into vectors and ranks by similarity, so related meanings can match even when the words differ.

- Documents are split into chunks of **450 tokens with 64-token overlap**; each chunk is embedded and the document gets the score of its best chunk.
- HTML is stripped and whitespace normalized in queries and documents.
- The query uses BGE's retrieval prefix (`Represent this sentence for searching relevant passages: `).
- BGE searches the full collection of each domain. It does not rerank BM25 results.

Implementation: `src/dense_retriever.py`.

### Temporal LLM reranking (dev experiment)

For questions with a temporal cue, the reranker scores the highest-ranked BGE candidates for temporal compatibility. It subtracts a penalty proportional to the judge's probability of a temporal conflict and reorders the candidate window. Lower-ranked documents stay below that window. The committed dev files use a penalty of `0.50`. The [reranking script](src/temporal_rerank.py) implements the scoring rule, and the [all-domain runner](scripts/run_temporal_all.py) supports choosing a shared penalty on train before applying it on dev.

## 3. Ablations (BGE, economics train only)

Each row changes exactly one setting of the reference configuration.

| Configuration | Train nDCG@10 | Difference from reference |
|---|---:|---:|
| Reference: 450-token chunks, HTML stripped, query prefix | 0.1479 | n/a |
| No query prefix | 0.1471 | -0.0008 |
| No HTML stripping of documents | 0.1482 | +0.0003 |
| 256-token chunks | 0.1435 | -0.0044 |

These runs cover one domain and one split (58 topics), each with a single run, so differences of this size should not be read as real effects. We did not run them on all domains, and we did not ablate chunking itself or the model size.

## 4. Error analysis

The [error analysis](results/error_analysis.md) covers 519 dev queries across 13 domains. It includes the temporal comparison, the first-stage metrics, and two query-level examples with retrieved text and relevance grades. Documents absent from the qrels are unjudged. To regenerate the first-stage analysis in a scratch checkout, create the three dev runs listed in Section 7 and run:

```bash
python src/error_analysis.py
```

## 5. Environment

Tested with Python 3.12 and Java 21 (pyserini needs Java).

- Hardware: NVIDIA RTX 4060 GPU, 16 GB RAM, Windows.

```bash
# 1. Python environment (Linux/macOS)
python3.12 -m venv .venv
source .venv/bin/activate
#    Windows Git Bash:   py -3.12 -m venv .venv  &&  source .venv/Scripts/activate
#    Windows PowerShell: py -3.12 -m venv .venv  &&  .venv\Scripts\Activate.ps1

# 2. Java 21
#    Ubuntu/Debian: sudo apt install openjdk-21-jdk
#    macOS:         brew install openjdk@21
#    Windows:       winget install EclipseAdoptium.Temurin.21.JDK
#    Make sure JAVA_HOME is set and `java -version` reports 21.

# 3. Starter kit (official BM25 code and requirements), pinned to the commit we used
git clone https://github.com/DataScienceUIBK/RETECO.git
git -C RETECO checkout 7ee8acf
pip install -r RETECO/starter_kit/requirements.txt
#    Windows only: if pytrec_eval fails to build, install the requirements without the
#    pytrec_eval line, then run: pip install pytrec-eval-terrier

# 4. Extra packages used by the dense retriever and the scripts
pip install sentence-transformers tqdm numpy "huggingface_hub[cli]"
```

`requirements-lock.txt` lists the exact package versions from our Windows machine, for reference. It contains Windows-only packages and a CUDA-specific torch build, so install with the steps above, not with `pip install -r requirements-lock.txt`.

A GPU is strongly recommended for the BGE runs. They also run on CPU, but much more slowly.

### Data

```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data
```

The data must be in `reteco_data/` at the repository root (`run_all_domains.py` expects `reteco_data/track1_tempo/<domain>/`). The macro scores need all 13 domains.

## 6. Quick check (economics only)

This only needs the economics data and Java. It reproduces the official baseline on one domain:

```bash
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data --include "track1_tempo/economics/*"
python src/run_experiment.py --config configs/base_econ_1a_train.json   # expected nDCG@10: 0.0382
python src/run_experiment.py --config configs/base_econ_1a_dev.json     # expected nDCG@10: 0.0467
```

If you ran the quick check, download the full dataset (Section 5) before the full runs.

## 7. Reproducing the full results

The repository includes the logs of our own runs (`results/results.csv`, `results/domain_macro_summary.csv`). `run_all_domains.py` skips every domain that already has a row in `results.csv`, so on a fresh clone it would skip everything. Move our logs aside first, so that all runs are recomputed:

```bash
mkdir -p results/committed
mv results/results.csv results/domain_macro_summary.csv results/committed/
```

Then run the six experiments (each runs all 13 domains and prints the macro score at the end; run files are written to `runs/`, which is not committed):

```bash
python src/run_all_domains.py --config configs/bm25_official_1a_train.json   # expect 0.1075
python src/run_all_domains.py --config configs/bm25_official_1a_dev.json     # expect 0.1147
python src/run_all_domains.py --config configs/bm25_tuned_1a_train.json      # expect 0.1632
python src/run_all_domains.py --config configs/bm25_tuned_1a_dev.json        # expect 0.1803
python src/run_all_domains.py --config configs/bge_econ_1a_train_chunked_clean.json   # expect 0.2255
python src/run_all_domains.py --config configs/bge_econ_1a_dev_chunked_clean.json     # expect 0.2641
```

(The `econ` in the BGE config names is historical: the runner applies the config to every domain.)

Ablations (economics train, Section 3):

```bash
python src/run_experiment.py --config configs/bge_econ_1a_train_chunked_clean.json                   # reference, expect 0.1479
python src/run_experiment.py --config configs/bge_ablation_no_query_prefix_econ_1a_train.json        # expect 0.1471
python src/run_experiment.py --config configs/bge_ablation_no_html_strip_econ_1a_train.json          # expect 0.1482
python src/run_experiment.py --config configs/bge_ablation_chunk256_econ_1a_train.json               # expect 0.1435
```

Compare the committed temporal rankings with the plain BGE dev files using the dev judgments. The scorer uses the saved rankings.

```bash
python scripts/compare_dev.py --penalty 0.50
```

### Track 1a prediction export

The submission uses plain chunked BGE-small. The exporter writes one six-column TREC file per domain and reads queries and documents without qrels. A Bitcoin dev smoke test exported 30 queries using this system.

```bash
# Bitcoin dev smoke test
python src/run_1a_predictions.py --split dev --domain bitcoin --out runs/track1a_smoke

# All domains once the official hidden-test inputs are available
python src/run_1a_predictions.py --split test --data reteco_data
```

The test command writes `runs/submission_1a_test_bge/track1_tempo/<domain>/run_1a_test.trec`. Repeating the command with the same inputs and output settings reuses completed domain files. Validate predicted query IDs and document IDs with the organizers’ checker, then follow their upload instructions. [RETECO participation guide](https://datascienceuibk.github.io/RETECO/participate.html)

**Seeds and determinism.** Retrieval has no random component; the configs record `seed: 42` for completeness. Scores may differ in the last decimal place on different hardware because of floating-point differences in the embedding step.

### Repository layout

| Path | Content |
|---|---|
| `src/run_experiment.py` | Runs one config on one domain, writes a TREC run file and a row in `results/results.csv` |
| `src/run_all_domains.py` | Runs one config on all 13 domains and writes the macro score |
| `src/retrievers.py` | Official BM25 (adapted from the starter kit) |
| `src/dense_retriever.py` | Chunked dense retrieval with BGE |
| `src/temporal_rerank.py`, `scripts/run_temporal_all.py` | Temporal judge, penalty selection, and dev reranking |
| `scripts/compare_dev.py` | Scores plain and reranked dev rankings with official qrels |
| `src/run_1a_predictions.py` | Qrels-free prediction export |
| `src/common.py`, `src/query_transforms.py` | Data loading, scoring, HTML stripping and whitespace normalization |
| `src/error_analysis.py` | Builds `results/error_analysis.md` from saved dev runs |
| `configs/` | One JSON per final experiment; `configs/bge_ablation_*` are the ablations |
| `configs/exploration/` | Early BM25 sweep and pilot configs |
| `scripts/exploration/` | Data-exploration helpers; not needed for any reported result |
| `results/` | Run logs, committed temporal dev rankings, experiment summary, and error analysis |

`results/results.csv` is an append-only log, so some config names appear more than once; use the timestamp and the macro summary to identify the final runs.

## 8. Limitations

- BM25 parameters and the BGE setup were chosen on the economics pilot domain; economics dev is therefore exploratory.
- The ablations cover one domain and one split, with a single run each.
- The all-domain dense runs use `bge-small-en-v1.5`.
- No significance test is reported for the BGE vs BM25 difference.
- The temporal gains vary by domain. The committed run does not establish a gain on the hidden test set.
- Official hidden-test and leaderboard results are pending.

## 9. Third-party resources

| Resource | Use | Source |
|---|---|---|
| RETECO dataset v1.1 and starter kit (commit `7ee8acf`) | Data, official BM25 baseline, scoring reference | https://github.com/DataScienceUIBK/RETECO and https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027 |
| RETECO task organizers | Task definition, rules and evaluation | https://datascienceuibk.github.io/RETECO/ |
| Pyserini / Lucene | BM25 index and search | Lin et al., SIGIR 2021 |
| BM25 | Lexical ranking function | Robertson and Zaragoza, 2009 |
| `BAAI/bge-small-en-v1.5` | Dense retrieval model | Xiao et al., 2023 (C-Pack / BGE) |
| sentence-transformers | Running the dense model | Reimers and Gurevych, EMNLP 2019 |
| pytrec_eval | nDCG@10, MRR and Recall@10 | Van Gysel and de Rijke, SIGIR 2018 |
| E5 (exploratory only, not selected) | Early comparison in `results/summary.md` | `intfloat/e5-small-v2`; Wang et al., 2022 |



## 10. AI assistance declaration

AI assistants helped with experiment design, model discovery, drafting and debugging scripts, repository review, score verification, and documentation. The team is responsible for the code and reported results.

## 11. Individual contributions

The [main README](https://github.com/MennaTawfik12/reteco-1/blob/main/README.md#team-and-contributions) records contributions across both sub-tracks.

| Member | Parts owned (code, experiments) |
|---|---|
| Rodina Essam Fawzy | Official BM25 baseline and tuned BM25 (`src/retrievers.py`, `configs/bm25_*`): reproduction of the official baseline, the `k1`/`b` parameter sweep and the HTML-stripping variants on economics, and the all-domain BM25 runs.E5 exploration (`intfloat/e5-small-v2`, not selected).|
| Menna Allah Tawfik | Dense retrieval (`src/dense_retriever.py`, `configs/bge_*`): chunked BGE-small,  GTE exploration (not selecyed) ,the choice of chunk size, document cleaning and query prefix, and the all-domain BGE runs. |


