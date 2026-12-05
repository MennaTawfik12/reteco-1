# RETECO Track 1a: BM25 and BGE

This repository contains our experiments for **RETECO Track 1a**, using the **economics** domain. The task is to rank documents for each query. We evaluate rankings with nDCG@10.

Our two systems for the final comparison are the official BM25 baseline and BGE. We also tried E5 during development; its results are kept in the experiment history, but E5 is not one of the selected systems.

## Main results

| System | Train topics | Train nDCG@10 | Dev topics | Dev nDCG@10 |
|---|---:|---:|---:|---:|
| Official BM25 baseline (`k1=0.9`, `b=0.4`) | 58 | 0.0382 | 25 | 0.0467 |
| Tuned BM25 (`k1=1.5`, `b=0.8`) | 58 | 0.0917 | 25 | 0.1053* |
| BGE-small-en-v1.5, chunked and cleaned | 58 | **0.1479** | 25 | **0.1394** |

\* BM25 settings were explored on dev before the train comparison, so the BM25 dev score is exploratory and not an untouched validation result. BGE settings were selected using train and then checked on dev. The dev set has only 25 topics, so these results should be interpreted with care.

## What the systems do

- **BM25** ranks documents by matching words in the query and document. The official baseline uses `k1=0.9` and `b=0.4`. Our selected BM25 setting is `k1=1.5` and `b=0.8`.
- **BGE** turns the query and text chunks into vectors, then ranks documents by vector similarity. This can match related wording even when the exact words differ. We use `BAAI/bge-small-en-v1.5`, 450-token document chunks, and 64-token overlap. A document receives the score of its best-matching chunk.
- BGE queries use the model's retrieval instruction; document chunks do not use an E5 prefix. HTML tags are removed and whitespace is normalized for both queries and documents.

Model information: [BAAI/bge-small-en-v1.5 model card](https://huggingface.co/BAAI/bge-small-en-v1.5).

## Experiments and model selection

The official BM25 baseline was reproduced first. BM25 parameters were then explored. The best raw-text dev result in that sweep was 0.1053 at `k1=1.5`, `b=0.8`. Stripping HTML from documents gave 0.1059 on dev, a difference of 0.0006; this small difference is not evidence of a reliable improvement.

E5 was an earlier dense-retrieval candidate. The cleaned, chunked E5 run scored 0.0715 on train and 0.0811 on dev. BGE scored higher on both splits, so BGE was selected for the final two-system comparison. E5's implementation and configs are not part of the final branch; its scores remain in `results/results.csv` as a record of the experiments.

## Qualitative inspection

For query `60625_152`, about whether an economic expansion must end in recession, the qrels list eight relevant documents:

- BM25 retrieved all eight within its top 1,000; its highest-ranked judged relevant document was at rank 21.
- BGE retrieved five of the eight within its top 1,000; its highest-ranked judged relevant document was at rank 28.
- Neither system placed a qrel-relevant document in its top 10 for this query.
- Both systems ranked a document that appears relevant to the question first, but that document is absent from the qrels. The official metric does not award it relevance credit.

This is one example, not a summary of all queries. A relevance value of `0` in the inspection script means the document is absent from the qrels; it does not prove that a human judged it irrelevant. We do not change the official qrels based on manual inspection.

## Reproducing the selected runs

Use Python 3.12, activate the project virtual environment, and run commands from the repository root. The existing project setup also uses Java 21 for the official Pyserini BM25 implementation.

```bash
python src/run_experiment.py --config configs/bm25_econ_1a_train_k1_1.5_b_0.8.json
python src/run_experiment.py --config configs/bm25_econ_1a_dev_k1_1.5_b_0.8.json
python src/run_experiment.py --config configs/bge_econ_1a_train_chunked_clean.json
python src/run_experiment.py --config configs/bge_econ_1a_dev_chunked_clean.json
```

Each config records the model, split, and processing settings. The runner appends scores to `results/results.csv` and writes TREC rankings under `runs/`. The CSV is the full experiment log; [results/summary.md](results/summary.md) is the readable score summary.

## Notes and limitations

- Results here are for the economics domain only.
- No final test-split result is reported here.
- nDCG@10 depends on the available relevance judgments. Missing judgments can make a seemingly relevant retrieved document count as zero.
- The BGE result is promising, but the small dev set does not establish that BGE will be better on every query or domain.
- Keep the official test data untouched until the project instructions allow final evaluation.

## Team contributions

| Member | Contribution |
|---|---|
| Add team member | Add their code and experiment work |

## AI assistance

AI assistance was used for coding guidance, debugging, and explanations of retrieval methods and evaluation. The team reviewed the code and results and is responsible for the final submission.
