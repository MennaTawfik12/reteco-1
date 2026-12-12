# RETECO Track 1 (1a/1b): [NLP]

## Environment

- Python 3.12.x, created with: `py -3.12 -m venv .venv`
- Activate:
  - Windows PowerShell: `.venv\Scripts\Activate.ps1`
  - Windows Git Bash: `source .venv/Scripts/activate`
  - Linux/Mac: `source .venv/bin/activate`
- Java 21 (Eclipse Temurin) is required by pyserini.
  Install: `winget install EclipseAdoptium.Temurin.21.JDK`
  Set JAVA_HOME and add its `bin` folder to PATH. In PowerShell, for the current window:
  `$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-21.0.13.10002-hotspot"`
  (adjust the folder name to your installed version).

## Setup

1. Download data (v1.1):
   `hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data`
   (economics only: add `--include "track1_tempo/economics/*"`)
2. Clone the starter kit at commit 7ee8acf:
   `git clone https://github.com/DataScienceUIBK/RETECO.git`
3. Install requirements: `pip install -r RETECO/starter_kit/requirements.txt`
   - On Windows, `pytrec_eval` fails to build. Install the pre-built fork
     instead: `pip install pytrec-eval-terrier`, and install the requirements
     without the `pytrec_eval` line.
4. Full package versions we used: see `requirements-lock.txt`.

## Baseline

`python official_baseline.py --data ../../reteco_data --out ../../baselines --track1 iota --track2 --splits train dev`

- `--track2` with no value skips Track 2.
- Result (iota): 1a train 0.1563, dev 0.3309; 1b train 0.1403, dev 0.4195.

## Baseline verification (economics)

1a and 1b both match the official baseline exactly.

| economics             | Official | Ours   |
| --------------------- | -------- | ------ |
| 1a train              | 0.0382   | 0.0382 |
| 1a dev                | 0.0467   | 0.0467 |
| 1b train (130 topics) | 0.0300   | 0.0300 |
| 1b dev (51 topics)    | 0.0463   | 0.0463 |

The 1b query is built in `src/run_experiment.py` as
`query + "\n\nStep: " + step_instruction`, with no HTML stripping.
This is copied from the official starter kit (`official_baseline.py`, line 138).

Earlier 1b rows in `results/results.csv` dated 2026-11-30 (0.0324 train,
0.0500 dev) used a wrong query format (`query + " " + step_instruction`)
and are superseded by the 2026-12-04 rows.

## 1b query-side experiments (economics)

All runs use the same BM25 index and scorer as the official baseline. Only the query text changes.
The final query is `title_words(post, 20) + " " + step_instruction`, run through
`configs/q_econ_1b_train.json` and `configs/q_econ_1b_dev.json` (`"query_variant": "t20_nolabel"`).
The default (no `query_variant`) is still the official query.

| Query text                                                | train nDCG@10 | dev nDCG@10 |
| --------------------------------------------------------- | ------------- | ----------- |
| official: full post + "Step: " + step                     | 0.0300        | 0.0463      |
| step only                                                 | 0.0829        | 0.0621      |
| HTML-stripped post + "Step: " + step                      | 0.0384        | 0.0525      |
| full post + step repeated 3 times                         | 0.0287        | 0.0471      |
| first sentence (40 words) + "Step: " + step               | 0.1116        | 0.0956      |
| first 2 sentences + "Step: " + step                       | 0.1000        | 0.0524      |
| first sentence, 20 words + "Step: " + step                | 0.1224        | 0.1063      |
| first sentence, 10 words, no label                        | 0.1130        | 0.0907      |
| first sentence, 15 words, no label                        | 0.1231        | 0.1156      |
| **first sentence, 20 words, no label (final)**            | **0.1297**    | **0.1170**  |
| first sentence, 25 words, no label                        | 0.1211        | 0.1166      |
| first 20 words of the post, no sentence cut               | 0.1030        | 0.1047      |
| first sentence, 20 words only (no step)                   | 0.1053        | 0.0685      |
| 20 words + step repeated twice                            | 0.1189        | 0.1173      |
| 20 words + step without 40 most frequent train step words | 0.1331        | 0.1179      |
| RRF fusion: 20 words + step, step only                    | 0.0927        | 0.0799      |
| RRF fusion: 20 words + step, step only, 20 words only     | 0.1212        | 0.0965      |

Findings:

- The long forum post dominates the official query and hurts BM25. A short opening sentence plus the step is about 4x better on train and 2.5x better on dev.
- The "Step:" label is noise for BM25; removing it helps.
- Repeating the step, adding more of the post, removing generic step words and rank fusion gave no clear gain.
- Query-text changes plateau at about 0.13 train and 0.12 dev; further gains need a better ranker.

`src/run_query_variants.py` contains the last batch of variants. Earlier batches were run with earlier versions of the same script; every score is logged in `results/results.csv`.

## 1b ranking side (economics): BM25 + cross-encoder reranking

Final system (CPU only, no GPU):

1. BM25 with the final query (20-word title + step), top 200 candidates per step saved to `candidates/`.
2. Cross-encoder `cross-encoder/ms-marco-MiniLM-L-6-v2` scores the top 100 candidates: once on the first chunk of the document (256 tokens) and once on the 150-word passage that shares the most words with the query.
3. Final score = 0.7 _ normalised max(first, best passage) + 0.3 _ normalised BM25. Documents ranked 101-200 stay below.

Reproduce (from the project root, environment active, `JAVA_HOME` set for step 1):

```
python src\save_candidates.py
python src\rerank_ce.py --split dev
python src\rerank_ce.py --split train
python src\rerank_passage.py --split dev
python src\rerank_passage.py --split train
python src\make_final_run.py
```

This writes `runs/final_1b_train.trec` and `runs/final_1b_dev.trec`.

Gold-document recall of the BM25 candidates (train / dev): @10 0.180 / 0.170, @50 0.340 / 0.310, @100 0.440 / 0.386, @200 0.531 / 0.467.
A reranker cannot recover gold documents outside the candidate list.

| System (nDCG@10)                                         | train      | dev        |
| -------------------------------------------------------- | ---------- | ---------- |
| official baseline                                        | 0.0300     | 0.0463     |
| BM25 + final query                                       | 0.1297     | 0.1170     |
| cross-encoder only, first chunk                          | 0.1675     | 0.1276     |
| BM25 + cross-encoder fusion (CE weight 0.5), first chunk | 0.1746     | 0.1751     |
| BM25 + cross-encoder fusion (CE weight 0.7), first chunk | 0.1847     | 0.1698     |
| BM25 + cross-encoder fusion (CE weight 0.9), first chunk | 0.1730     | 0.1470     |
| RRF of BM25 and cross-encoder, first chunk               | 0.1690     | 0.1830     |
| cross-encoder only, best passage                         | 0.1784     | 0.1464     |
| cross-encoder only, max(first, best)                     | 0.1918     | 0.1424     |
| fusion 0.7, best passage                                 | 0.1861     | 0.1717     |
| fusion 0.7, mean(first, best)                            | 0.1866     | 0.1798     |
| **fusion 0.7, max(first, best) (final)**                 | **0.1969** | **0.1752** |

Year-match bonus (extra score for candidates that mention a year from the query), on top of fusion 0.7 with the first chunk:

| bonus | train  | dev    |
| ----- | ------ | ------ |
| 0.0   | 0.1847 | 0.1698 |
| 0.05  | 0.1833 | 0.1709 |
| 0.1   | 0.1819 | 0.1768 |
| 0.2   | 0.1831 | 0.1754 |
| 0.3   | 0.1804 | 0.1782 |
| 0.5   | 0.1781 | 0.1743 |

Findings:

- Most candidate documents are long (median about 690 words, 84-86% longer than the 190 words the cross-encoder reads), so scoring only the start of a document loses information. Adding the best-matching passage raises the cross-encoder score on both sets; after fusion with BM25 the gain is smaller (about +0.012 train, +0.005 dev over the first-chunk fusion).
- Fusing the cross-encoder with BM25 helps more than either alone.
- The year-match bonus gave no consistent gain (train goes down, dev goes up a little). Only 30 of 130 train steps and 11 of 51 dev steps have a year in the query text.
- Differences between neighbouring settings (fusion weights, max vs mean) are small and dev has only 51 steps, so they are within noise. The fusion weight 0.7 and `max` were chosen on both sets together.

Scripts: `src/save_candidates.py`, `src/rerank_ce.py`, `src/rerank_passage.py`, `src/make_final_run.py`; experiments that did not help: `src/rerank_year.py`; diagnostics: `src/diagnose.py`.

## AI assistant use

[]

## Individual contributions

| Member | Parts owned (code, experiments) |
| ------ | ------------------------------- |
|        |                                 |
