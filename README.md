# RETECO Track 1 at SemEval 2027

**Team Semantic 02-24-03403**

We work on both Track 1 sub-tracks. Track 1a ranks documents for a complete query. Track 1b ranks documents for each supplied reasoning step in the context of its original query. The official metric is nDCG@10, averaged within each domain and then equally across all 13 domains. [RETECO task and evaluation](https://datascienceuibk.github.io/RETECO/evaluation.html)

## Repository branches

| Branch | What it contains |
| --- | --- |
| [`main`](https://github.com/MennaTawfik12/reteco-1/tree/main) | Project overview and shared starting code |
| [`task1a-bm25-experiments`](https://github.com/MennaTawfik12/reteco-1/tree/task1a-bm25-experiments) | Track 1a baselines, chunked BGE-small, temporal reranking experiment, error analysis, and prediction exporter |
| [`1b-query-rank`](https://github.com/MennaTawfik12/reteco-1/tree/1b-query-rank) | Track 1b query experiments, BM25 and dense candidates, Qwen reranking, and public-split evaluation |
| [`bonus-cloud`](https://github.com/MennaTawfik12/reteco-1/tree/bonus-cloud) | AskBase prototype, local Docker deployment and tests, and hosted Hugging Face evidence |

To reproduce an experiment, switch to the corresponding branch and follow its README.

```bash
git clone https://github.com/MennaTawfik12/reteco-1.git
cd reteco-1
git switch task1a-bm25-experiments
```

For Track 1b, use `git switch 1b-query-rank`. The shared starting code on `main` is for reference. The branch READMEs specify the Python dependencies, Java setup where needed, and experiment commands.

## Track 1a results

| System | Train macro nDCG@10 | Dev macro nDCG@10 |
| --- | ---: | ---: |
| Official BM25 | 0.1075 | 0.1147 |
| Tuned BM25 | 0.1632 | 0.1803 |
| **Plain chunked BGE-small (selected competition system)** | **0.2255** | **0.2641** |
| BGE-small with temporal LLM reranking (development experiment) | — | 0.2686 |

Plain BGE-small passed a Bitcoin dev export smoke test of 30 queries. The temporal score comes from rescoring all 13 committed dev rankings, covering 519 queries. [Track 1a results and error analysis](https://github.com/MennaTawfik12/reteco-1/tree/task1a-bm25-experiments/results)

## Track 1b results

| System and evaluation scope | Train nDCG@10 | Dev nDCG@10 |
| --- | ---: | ---: |
| Official BM25 reference, 13-domain macro | 0.1024 | 0.1177 |
| Tuned BM25, 13-domain macro | 0.1796 | 0.1898 |
| BM25 + BGE + Qwen reranker, Economics only | 0.2098 | 0.2196 |

The tuned BM25 macro averages come from 26 historical train and dev rows. The advanced system also has a seven-domain dev comparison with fixed settings. The Economics pilot and the 13-domain macro measure different query sets. [Tuned BM25 result rows](https://github.com/MennaTawfik12/reteco-1/blob/90b116b23e0277743da4d6041fb7adf32644dc1e/results/final_bm25_k1_18_b07_1b_only.csv) · [Current Track 1b experiments](https://github.com/MennaTawfik12/reteco-1/tree/1b-query-rank)

## Data, evaluation and submission

The experiments use RETECO-SemEval2027 v1.1 and the organizers’ starter kit at `7ee8acf`. Rankings use the official corpus, and scoring uses the released train and dev judgments. The public scores above are train and dev results. The registration receipt and official leaderboard results are pending documentation here. [Dataset](https://huggingface.co/datasets/DataScience-UIBK/RETECO-SemEval2027) · [Starter kit](https://github.com/DataScienceUIBK/RETECO/tree/7ee8acf) · [Participation guide](https://datascienceuibk.github.io/RETECO/participate.html)

## Team and contributions

| Member | Technical contributions |
| --- | --- |
| Rodina Essam Fawzy | Reproduced the Track 1a official BM25 baseline. Ran BM25 parameter and HTML-processing comparisons and the all-domain BM25 experiments. |
| Menna Allah Tawfik | Explored dense retrievers for Track 1a and implemented chunked BGE-small. Tested chunk size, cleaning, and the query prefix, and ran the all-domain BGE experiments. |
| Maisan Ahmed | Worked on the reasoning-step representation and corpus preparation for Track 1b step-wise retrieval. |
| Nada Alaa Eldin | Ran Track 1b BM25 parameter comparisons and ranking experiments, compared ranking alternatives, and generated the recorded tuned BM25 runs. |

The paper appendix records the team’s individual contributions. External models, libraries and adapted starter-kit code are identified in the branch documentation and source.

## AI assistance

AI assistants helped with experiment design, model discovery, drafting and debugging scripts, repository review, and editing the documentation and paper. The team is responsible for running the experiments, checking the results, and explaining the submitted work.
