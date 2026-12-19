# RETECO Task 1B: step-wise retrieval

Task 1B gives a time-related question that is split into steps; for every step we retrieve documents. Evaluation: nDCG@10.
This is the single branch for sub-task 1B: query construction, candidate generation, reranking, and the experiments on time.

## Final system

1. **Query**: first sentence of the forum post (max 20 words) + the step instruction, without the "Step:" label (`src/query_transforms.py`).
2. **Candidates**: official BM25 (gensim/pyserini, same code as the starter kit) **and** BAAI/bge-small-en-v1.5 over 450-token chunks (best chunk per document), fused with reciprocal rank fusion; the top 100 (30 in the multi-domain run) go to the reranker.
3. **Reranker**: Qwen/Qwen3-Reranker-0.6B (yes/no relevance score), min-max normalised and blended with the fused candidate order: `final = w * reranker + (1 - w) * pool order`, `w` chosen on economics *train*.
   `BAAI/bge-reranker-v2-m3` is supported as an alternative (`--backend cross`).

## Results, economics (nDCG@10)

| Stage | train | dev |
|---|---|---|
| Official BM25 baseline | 0.0300 | 0.0463 |
| + our query | 0.1297 | 0.1170 |
| + BGE-small chunk retrieval fused with BM25 (RRF, no reranker) | 0.1782 | 0.1616 |
| + bge-reranker-v2-m3, blended (w = 0.7) | 0.2049 | 0.1988 |
| + Qwen3-Reranker-0.6B, blended (w = 0.5) | **0.2098** | **0.2196** |

Notes: a reranker on its own is weaker than the blend (bge-reranker alone 0.1632 / 0.1636, Qwen alone 0.1729 / 0.2108 on the fused pool). Dev has only 51 steps, so differences of about 0.02 are inside the noise.

## Other domains (dev, pool 30, w = 0.5 fixed; nothing tuned on these domains)

| Domain | steps | BM25 (our query) | BM25 + BGE-small pool | Qwen reranker alone | **Qwen blend (ours)** |
|---|---|---|---|---|---|
| quant | 15 | 0.0779 | 0.0939 | 0.2416 | 0.1703 |
| iota | 8 | 0.3616 | 0.3914 | 0.4077 | 0.4061 |
| cardano | 33 | 0.1098 | 0.1332 | 0.1953 | 0.1916 |
| monero | 28 | 0.0285 | 0.1207 | 0.2089 | 0.1654 |
| workplace | 20 | 0.3227 | 0.4134 | 0.3157 | 0.4674 |
| law | 23 | 0.1853 | 0.3074 | 0.3854 | 0.3818 |
| travel | 52 | 0.1760 | 0.2464 | 0.3573 | 0.2903 |
| **mean of these 7** | | 0.1803 | 0.2438 | 0.3017 | 0.2961 |

TODO (fill from `results/our_system_13_domains_dev.csv` once the run is finished): bitcoin, genealogy, hsm, politics, economics (pool 30), history.
The fixed weight w = 0.5 comes from economics; on most other domains the reranker alone scored higher than the blend, so the best weight is domain dependent.
Baseline from a teammate: BAAI/bge-small-en-v1.5 over documents cut to 256 tokens, dev macro nDCG@10 = 0.2538 over the 13 domains (`results/bge_small_1b/`, `scripts/run_bge_small_all.py`).
**Compare on the same domains only**: a macro average over 13 domains and a score on a few domains are not comparable.

## Time

Time is the point of the task, and we did **not** solve it. What we tried:

| Idea | Result |
|---|---|
| Bonus for documents that contain the question's year | no consistent gain (economics) |
| Add years found in the whole post to the BM25 query (`src/temporal_query_test.py`) | train 0.1290 / 0.1277 / 0.1323 and dev 0.1054 / 0.0989 / 0.1225 for *years* / *years x2* / *only if missing*, against 0.1297 / 0.1170 for the base query: not adopted |
| "Consider the time period" instruction for the Qwen reranker (0.6B) | no difference (train 0.1936 vs 0.1910, dev 0.1768 vs 0.1764, BM25 pool) |
| LLM temporal-compatibility penalty on the top 20 of the teammate's BGE-small runs, method from the 1A branch (`src/temporal_judge.py --base-trec-dir ...`, judge Qwen2.5-1.5B-Instruct, penalty 0.5 chosen on train) | **train 0.1215 -> 0.1333, dev 0.1256 -> 0.1562**; dev improves at every penalty, train peaks at 0.5. 88% of steps match our time-cue words, so we cannot yet say the gain comes from time and not from extra relevance filtering (relevance-only control: TODO, `--prompt relevance`) |

44% of economics train steps (41% dev) contain a year somewhere in the post or step, but only 23% (22%) in our shortened query.

## Reproduce (Colab, GPU)

`notebooks/run_all_domains_1b_colab.ipynb` runs everything for all domains; `notebooks/..._kaggle.ipynb` is the same for Kaggle.
Single domain: `python src/save_candidates.py` -> `python src/dense_candidates.py` -> `python src/rerank_v2.py --backend qwen3 --instruction plain`.
Blend several rerankers (no GPU): `python src/fuse_models.py`. Packages: `requirements_1b.txt`.
Generated files (candidates, scores, embeddings, run files) are not in the repository.

## Files

- `src/common.py`, `retrievers.py`, `query_transforms.py`: data loading, official BM25, query construction
- `src/save_candidates.py`: BM25 candidates; `dense_candidates.py`: BGE-small chunked candidates
- `src/rerank_v2.py`: pool fusion + reranker scoring (cached) + weight sweep; `fuse_models.py`: multi-reranker blend
- `src/temporal_judge.py`, `src/temporal_query_test.py`: time experiments
- `configs/`, `results/final_bm25_k1_18_b07_1b_only.csv`: BM25 parameter tuning over 13 domains by Nada Alaa ElDin (k1 = 1.8, b = 0.7); our pipeline uses the official defaults (k1 = 0.9, b = 0.4)

## Limitations

- Our own full pipeline was tuned on economics only; the other domains are evaluated on dev with fixed settings and only some of them are finished.
- Small dev sets (8 to 52 steps in most domains): one step can move a domain's score a lot.
- Weights were chosen on train, but the final comparison across systems also looked at dev, so dev numbers may be slightly optimistic.
- Time is not handled (see above).
- The final run files were not checked with the official scorer / format checker; our baseline matches the official numbers, so they are probably fine, but this is unverified.

## Credits and AI assistant use

- Official starter-kit BM25 (DataScienceUIBK/RETECO), BAAI/bge-small-en-v1.5 and bge-reranker-v2-m3, Qwen/Qwen3-Reranker-0.6B.
- Branch `1b-ranking`: BM25 tuning by Nada Alaa ElDin. Branch `task1a-bm25-experiments`: temporal penalty idea and BGE-small baseline by the 1A team.
- AI assistant use (EDIT THIS TO MATCH WHAT YOU REALLY DID): an AI assistant (Claude, Anthropic) helped design the reranking pipeline, wrote the scripts in `src/` (dense candidates, reranking, fusion, temporal judge) and the notebooks, and helped read results. I ran every experiment and checked the numbers.
