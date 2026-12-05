# RETECO Task 1a — Project Notes

## Project

Our team is working on RETECO, SemEval-2027 Task 1. We chose Track 1, with two team members working on 1a and two on 1b. Registration is complete.

Task 1a asks the system to rank the official domain documents for each query. The output must use the original document IDs. The official metric is nDCG@10.

## Environment

Use Python 3.12.6 in the project environment `.venv312`. Java 21 is needed by Pyserini. On Windows, `pytrec-eval-terrier` supplies the `pytrec_eval` import. `sentence-transformers` 6.3.0 is installed for E5.

Set up the environment from the repository root in Git Bash:

```bash
py -3.12 -m venv .venv312
source .venv312/Scripts/activate
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data
git clone https://github.com/DataScienceUIBK/RETECO.git
git -C RETECO checkout 7ee8acfa711639290bed5ff5b5a5aad9480ba539
grep -vi pytrec_eval RETECO/starter_kit/requirements.txt > /tmp/reteco-requirements.txt
python -m pip install -r /tmp/reteco-requirements.txt
python -m pip install pytrec-eval-terrier sentence-transformers==6.3.0
```

The starter-kit commit used is `7ee8acfa711639290bed5ff5b5a5aad9480ba539`. Install Eclipse Temurin Java 21 and set `JAVA_HOME` and `PATH` for Pyserini. Add `.venv312/` to `.gitignore`.

Activate the project environment in Git Bash from the repository root:

```bash
source .venv312/Scripts/activate
```

Check which Python is active:

```bash
python -c "import sys; print(sys.executable); print(sys.version)"
```

It should use `reteco-1/.venv312/Scripts/python.exe` and Python 3.12. Add `.venv312/` to `.gitignore`.

### GPU status

The computer has an NVIDIA GeForce RTX 4060. The active environment last reported `torch 2.15.0+cpu`, with CUDA unavailable. The CUDA-enabled PyTorch installation is in progress and must be verified before describing E5 runs as GPU runs. CPU runs are still valid, but slower.

## Code and experiment files

- `src/common.py` loads the corpus, topics and relevance labels, writes TREC run files, and scores nDCG@10.
- `src/retrievers.py` contains the official BM25 implementation and our BM25 wrapper. The wrapper accepts `k1` and `b` values from configs.
- `src/dense_retriever.py` contains E5 dense retrieval and chunked E5 retrieval.
- `src/run_experiment.py` runs one JSON-configured experiment, scores it, appends a row to `results/results.csv`, and writes a TREC run under `runs/`.
- `src/inspect_e5_run.py` displays the top and bottom five results for a selected query, including the dev relevance label and document text.
- `configs/` contains one JSON configuration per experiment.

Run an experiment from the repository root:

```bash
python src/run_experiment.py --config configs/CONFIG_NAME.json
```

The run log columns are timestamp, experiment name, subtask, domain, split, nDCG@10, and the last committed Git hash. Give each new run a unique name; reusing a name overwrites its TREC run file. The `runs/` folder is ignored by Git, while `results/results.csv` stores the scores.

## Official baseline

Run the official baseline from `RETECO/starter_kit/`:

```bash
python official_baseline.py --data ../../reteco_data --out ../../baselines --track1 economics --track2 --splits train dev
```

The `--track2` flag without a value skips Track 2.

| Economics 1a split | Topics | Official BM25 nDCG@10 |
|---|---:|---:|
| Train | 58 | 0.0382 |
| Dev | 25 | 0.0467 |

Our configurable BM25 runner reproduced the official scores: 0.0382 on train and 0.0467 on dev.

## BM25 experiments

### Dev results — exploratory

We first tuned BM25 on dev. RETECO recommends choosing settings on train and using dev as a check, so treat these results as exploratory. Do not delete them; keep them in the run history.

| `k1` | `b` | Text processing | Dev nDCG@10 |
|---:|---:|---|---:|
| 0.9 | 0.4 | Raw, official settings | 0.0467 |
| 0.6 | 0.4 | Raw | 0.0351 |
| 1.2 | 0.4 | Raw | 0.0467 |
| 1.5 | 0.4 | Raw | 0.0604 |
| 1.5 | 0.2 | Raw | 0.0187 |
| 1.5 | 0.6 | Raw | 0.0940 |
| 1.5 | 0.8 | Raw | 0.1053 |
| 0.6 | 0.8 | Raw | 0.0699 |
| 0.9 | 0.8 | Raw | 0.0890 |
| 1.2 | 0.8 | Raw | 0.0993 |
| 1.5 | 0.8 | HTML stripped from queries | 0.1017 |
| 1.5 | 0.8 | HTML stripped from documents | 0.1059 |

The two HTML runs reused the same experiment name. The run log contains two 0.1017 rows and one 0.1059 row with that name, so use distinct names for future runs.

### Train results

| System or settings | Train nDCG@10 |
|---|---:|
| Official BM25 (`k1=0.9, b=0.4`) | 0.0382 |
| BM25 candidate (`k1=1.5, b=0.8`) | 0.0917 |

The BM25 candidate was first noticed during dev exploration. More BM25 candidates still need to be compared on train before selecting settings.

## E5 dense retrieval

E5 encodes queries and documents as vectors and ranks documents by similarity. For retrieval it uses `query:` and `passage:` prefixes. E5-small-v2 accepts up to 512 tokens per input, so long documents may be truncated unless chunked. The chunked E5 code divides documents into 450-token chunks with 64-token overlap, then maps the best chunk score back to the original document ID.

| E5 variant | Split | nDCG@10 |
|---|---|---:|
| Raw E5 | Train | 0.0678 |
| Raw chunked E5 | Train | 0.0778 |
| Raw E5 | Dev | 0.0712 |
| Query HTML cleaning | Dev | 0.0869 |
| Query and document HTML cleaning | Dev | 0.0869 |

The dev cleaning runs are exploratory. Query cleaning improved the reported dev score over raw E5, while adding document cleaning did not change the score at the displayed precision. For query `60625_152`, E5 found four of the eight qrels-positive documents in its top 1,000, at ranks 16, 259, 639, and 878. None appeared in the top 10, and four were not retrieved in the top 1,000. This is an error-analysis example; the official relevance labels are unchanged.

## Split use and next work

RETECO's guide recommends tuning on train and using dev as a held-out check. We used dev for early exploration, so future settings should be chosen on train and earlier dev results should be described as exploratory. Do not use hidden test labels.

Remaining 1a work:

1. Finish a small, clearly named BM25 comparison on train.
2. Run the E5 cleaning variant on train with chunking fixed, and compare it with raw chunked E5.
3. Choose and freeze the systems using train, then report their dev results transparently.
4. Inspect errors, update this README and the paper, and prepare the official run file.
5. Submit to the hidden test during RETECO's evaluation window. The task page currently lists 10–31 January 2027.

## Other team work and disclosures

AI assistants were used for coding help, experiment guidance, and documentation drafting. The team is responsible for reviewing and understanding all submitted work.

## Model citation

E5-small-v2: Wang et al. (2022), “Text Embeddings by Weakly-Supervised Contrastive Pre-training,” [arXiv:2212.03533](https://arxiv.org/abs/2212.03533). Model: [intfloat/e5-small-v2](https://huggingface.co/intfloat/e5-small-v2).
