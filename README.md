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
| | |