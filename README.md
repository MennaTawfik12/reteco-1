# RETECO Track 1 (1a/1b): [NLP]

## Environment
- Python 3.12.x, created with: `py -3.12 -m venv .venv`
- Activate: `source .venv/Scripts/activate` (Windows Git Bash)
  or `source .venv/bin/activate` (Linux/Mac)
- Java 21 (Eclipse Temurin) is required by pyserini.
  Install: `winget install EclipseAdoptium.Temurin.21.JDK`
  Set JAVA_HOME and add its `bin` folder to PATH.

## Setup
1. Download data (v1.1):
   `hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data`
2. Clone the starter kit at commit [paste hash here]:
   `git clone https://github.com/DataScienceUIBK/RETECO.git`
3. Install requirements: `pip install -r RETECO/starter_kit/requirements.txt`
   - On Windows, `pytrec_eval` fails to build. Install the pre-built fork
     instead: `pip install pytrec-eval-terrier`
4. Full package versions we used: see `requirements-lock.txt`.

## Baseline
`python official_baseline.py --data ../../reteco_data --out ../../baselines --track1 iota --track2 --splits train dev`
- `--track2` with no value skips Track 2.
- Result (iota): 1a train 0.1563, dev 0.3309; 1b train 0.1403, dev 0.4195.

## AI assistant use
[]

## Individual contributions
| Member | Parts owned (code, experiments) |
|---|---|
| | |## Known issue: 1b baseline does not match the official numbers (OWNER: 1b pair)

1a is verified. Our 1a baseline on `economics` matches the official script exactly.
1b is slightly off, so the way we build the 1b query text differs from the official one.

| economics, 1b | Official | Ours |
|---|---|---|
| train (130 topics) | 0.0300 | 0.0324 |
| dev (51 topics)    | 0.0463 | 0.0500 |

Our 1b query is built in `src/run_experiment.py` as the (optionally HTML-stripped)
query + " " + step_instruction. This was a guess from the data page.

### How to fix it
1. Find the official 1b query construction:
   `grep -n "step" RETECO/starter_kit/official_baseline.py`
   Check which fields are used (`step`, `step_instruction`, or both), the order
   and separator, any cleaning, and how topics are filtered.
2. Check topic counts (official: 130 train, 51 dev).
3. Change the 1b query construction in `src/run_experiment.py` (and
   `load_topics_1b` in `src/common.py` if the topics differ) to match it exactly.
4. Rerun `configs/base_econ_1b_train.json` and `base_econ_1b_dev.json`.

### Done when
Our 1b numbers equal the official ones: 0.0300 (train) and 0.0463 (dev).
Do not start 1b experiments before this is done.
