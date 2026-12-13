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

## Query reformulation on all 13 domains (BM25, no reranker)

Our query is the first sentence of the post (max 20 words) plus the step instruction.
Both columns use BM25 with k1=0.9, b=0.4. Metric: nDCG@10.

| Domain | Official train | Our query train | Official dev | Our query dev |
|---|---:|---:|---:|---:|
| bitcoin | 0.0888 | 0.1170 | 0.0299 | 0.1076 |
| cardano | 0.1655 | 0.2472 | 0.0627 | 0.1098 |
| economics | 0.0300 | 0.1297 | 0.0463 | 0.1170 |
| genealogy | 0.1181 | 0.1849 | 0.2183 | 0.1994 |
| history | 0.0614 | 0.1224 | 0.1015 | 0.1679 |
| hsm | 0.1729 | 0.1874 | 0.2140 | 0.2417 |
| iota | 0.1403 | 0.1572 | 0.4195 | 0.3616 |
| law | 0.0854 | 0.1369 | 0.0549 | 0.1853 |
| monero | 0.0622 | 0.1194 | 0.0113 | 0.0285 |
| politics | 0.2403 | 0.2554 | 0.2371 | 0.2825 |
| quant | 0.0085 | 0.0472 | 0.0403 | 0.0779 |
| travel | 0.0423 | 0.0732 | 0.0645 | 0.1760 |
| workplace | 0.1162 | 0.2202 | 0.0297 | 0.3227 |
| **Mean (13)** | **0.1025** | **0.1537** | **0.1177** | **0.1829** |

- Better than the official query on 13/13 domains (train) and 11/13 (dev).
- Worse on dev for genealogy (0.1994 vs 0.2183) and iota (0.3616 vs 0.4195).
- The query form was selected on economics only; the other 12 domains were not used to choose it.
- The official values are from the starter kit's `BASELINE_RESULTS.md`, which reports a 13-domain train mean of 0.1024 (the difference from the table is rounding).

The same numbers are in `results/query_vs_official_1b.csv`.

## Limitations

- The query form was chosen by looking at both economics train and dev, so the economics numbers may be optimistic.
- Nothing here models time explicitly; the gain comes from a shorter query.

## AI assistant use

An AI assistant (Claude) helped with environment setup, finding the official 1b query format and writing the experiment scripts. We ran the experiments and checked the numbers.

## Individual contributions

| Member | Parts owned (code, experiments) |
| ------ | ------------------------------- |
|        |                                 |
