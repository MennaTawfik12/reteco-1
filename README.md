# RETECO Track 1: SemEval-2027 Task 1 (reasoning-oriented retrieval)
 
Our team's work on **Track 1 of RETECO**, the SemEval-2027 shared task on reasoning-oriented retrieval. Given a query (or a query with one reasoning step), the system ranks the documents of a domain collection by relevance. We work on both sub-tracks:
 
- **Task 1a**: rank documents for a query.
- **Task 1b**: rank documents for a query together with one step instruction of a longer reasoning chain.
 
The official metric is nDCG@10, macro-averaged over the 13 domains.
 
**This `main` branch is a landing page and the shared starting code.** Each sub-track was developed independently on its own branch, so the results, the code and the full reproduction instructions are on those branches.
 
| Item | Value |
|---|---|
| Team name (as registered) | Semantic 02-24-03403 |
| Dataset version | RETECO-SemEval2027 v1.1 |
| Starter kit commit | `7ee8acf` |
| Registration | **TODO:** platform and date |
| Official leaderboard submission | **TODO:** add the result once the evaluation period has run |
 
## Where to find what
 
| Branch | Content | Start here |
|---|---|---|
| `main` | Shared base: data loading, the official BM25 baseline, the scorer, early configs. The 1b query construction on `main` is the early version; use `1b-rank` for 1b. | this file |
| `task1a-bm25-experiments` | **Task 1a**: official BM25, tuned BM25, chunked BGE-small, ablations, 13-domain error analysis | its `README.md` |
| `1b-rank` | **Task 1b**: query rewriting, BM25 + cross-encoder reranking, ablations | its `README.md` |
| `1b-query` | Earlier stage of Task 1b, superseded by `1b-rank` (kept for history) | n/a |
 
```bash
git clone https://github.com/MennaTawfik12/reteco-1.git
cd reteco-1
 
git checkout task1a-bm25-experiments   # Task 1a
# or
git checkout 1b-rank                   # Task 1b
```
 
Then follow the `README.md` of that branch. It contains the exact commands, the expected scores for a quick check and for the full runs, and the limitations of that sub-track.
 
## Results at a glance
 
**Task 1a** (all 13 domains, macro nDCG@10):
 
| System | Train | Dev |
|---|---:|---:|
| Official BM25 baseline | 0.1075 | 0.1147 |
| Tuned BM25 | 0.1632 | 0.1803 |
| **Chunked BGE-small** | **0.2255** | **0.2641** |
 
**Task 1b** (economics domain only so far, nDCG@10):
 
| System | Train | Dev |
|---|---:|---:|
| Official BM25 baseline | 0.0300 | 0.0463 |
| BM25 with rewritten query | 0.1297 | 0.1170 |
| **BM25 + cross-encoder reranking** | **0.1969** | **0.1752** |
 
The 1b numbers come from a single pilot domain, and the choices of query rewriting and fusion weight were made on that domain's train and dev data, so they are not a held-out estimate. The all-domain 1b results are listed in the `1b-rank` README once available. The 1a branch reports all 13 domains and also a dev macro that excludes the economics pilot domain.
 
In both sub-tracks our baseline implementation reproduces the official baseline scores exactly on economics (1a: train 0.0382, dev 0.0467; 1b: train 0.0300, dev 0.0463), which checks the data loading and scoring.
 
## Shared environment
 
Both branches use the same setup. The branch READMEs repeat it with details for Linux, macOS and Windows.
 
```bash
# Python 3.12 virtual environment
py -3.12 -m venv .venv                 # Windows; on Linux/macOS: python3.12 -m venv .venv
source .venv/Scripts/activate          # Windows Git Bash; Linux/macOS: source .venv/bin/activate
 
# Java 21 is required by pyserini (Windows: winget install EclipseAdoptium.Temurin.21.JDK)
# Make sure JAVA_HOME is set and `java -version` reports 21.
 
# Data (v1.1)
hf download DataScience-UIBK/RETECO-SemEval2027 --repo-type dataset --local-dir reteco_data
 
# Starter kit, pinned to the commit we used
git clone https://github.com/DataScienceUIBK/RETECO.git
git -C RETECO checkout 7ee8acf
pip install -r RETECO/starter_kit/requirements.txt
#   Windows only: if pytrec_eval fails to build, install the requirements without that
#   line, then run: pip install pytrec-eval-terrier
```
 
Each sub-track needs a few extra packages (for example `sentence-transformers` for 1a, a cross-encoder library for 1b); they are listed in the branch READMEs. `requirements-lock.txt` records the exact package versions from our Windows machine, for reference only. It includes Windows-only packages, so do not install from it directly.
 
### Official baseline (starter kit)
 
To run the organizers' own baseline on one domain (here `iota`), from `RETECO/starter_kit/`:
 
```bash
python official_baseline.py --data ../../reteco_data --out ../../baselines --track1 iota --track2 --splits train dev
```
 
`--track2` with no value skips Track 2. Result on iota: 1a train 0.1563, dev 0.3309; 1b train 0.1403, dev 0.4195.
 
## Rules and declarations
 
- **Data and labels.** We use the official RETECO data only, and never any test labels.
- **External resources.** Every external model, dataset and library we used is listed with its citation in the "Third-party resources" section of the branch READMEs. Code adapted from the official starter kit is marked in the source.
- **AI assistance.** Each branch README contains its own AI-use declaration; the declaration in the paper covers both.
- **Seeds.** Retrieval in both sub-tracks is deterministic; the configs record a seed for completeness.
 
## Team and contributions
 
| Member | Sub-track | Parts owned (code, experiments) |
|---|---|---|
| Rodina Essam | 1a | Official BM25 baseline and tuned BM25: reproduction of the official baseline, the `k1`/`b` parameter sweep and the HTML-stripping variants, and the all-domain BM25 runs. |
| Menna Allah Tawfik | 1a | Dense retrieval: E5 exploration (not selected), chunked BGE-small, the choice of chunk size, document cleaning and query prefix, and the all-domain BGE runs. |
| **TODO:** 1b member | 1b | **TODO:** e.g. the 1b query-rewriting experiments |
| **TODO:** 1b member | 1b | **TODO:** e.g. the cross-encoder reranking and fusion experiments |
 
## Status
 
- 1a: experiments, ablations and error analysis are done; documentation and clean-environment test are in progress.
- 1b: baseline fixed and verified, query and reranking experiments done on economics; all-domain runs and error analysis are pending.
- Test-set predictions for the official leaderboard will be added once the organizers publish the submission format and the evaluation period opens.
 
