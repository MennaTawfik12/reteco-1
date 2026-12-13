#Task 1B Ranking — RETECO

## 1. Project Overview
The objective of Task 1B is to retrieve and rank relevant documents for each query step. The system is evaluated using **nDCG@10**, which measures the quality of the top ten retrieved documents while accounting for their relevance grades and ranking positions.

This branch focuses on improving the BM25 retrieval baseline through query formatting and parameter tuning across the 13 Track 1 domains.

| Item | Value |
|---|---|
| Contributor | Nada Alaa ElDin |
| Repository | `reteco-1` |
| Branch | `nada-1b-ranking` |
| Task | Track 1 — Sub-task 1B |
| Retrieval method | BM25 |
| Evaluation metric | nDCG@10 |
| Final BM25 parameters | `k1 = 1.8`, `b = 0.7` |
| Domains | 13 |
| Final configurations | 26 |
| Final result records | 26 |

---

## 2. Task 1B Methodology

### 2.1 Step-wise query construction

Task 1B provides a query and its corresponding decomposed retrieval step.

Instead of retrieving documents using only the original query, the implementation combines the query with its step instruction:

```python
transform(q) + "\n\nStep: " + s
```

Where:
- `q` represents the original query.
- `s` represents the corresponding step instruction.
- `transform()` applies the configured query transformation.

The separator and `Step:` label follow the official starter implementation's query construction behavior.

This allows the retriever to consider both the overall query context and the specific information requested by the current step.

### 2.2 BM25 retrieval

BM25 is a lexical information retrieval algorithm that estimates document relevance using term frequency, inverse document frequency, and document-length normalization.

Two parameters were exposed through configuration files:

- **k1:** Controls term-frequency saturation. Higher values allow repeated occurrences of a query term to contribute more strongly before their effect saturates.
- **b:** Controls document-length normalization. Higher values increase the influence of document length on the score.

The final configuration uses:

```json
{
    "k1": 1.8,
    "b": 0.7
}
```

### 2.3 Evaluation

The system is evaluated separately on the training and development splits for each domain.

The evaluation metric is:

**nDCG@10**

A higher score indicates better ranking quality among the first ten retrieved documents.

---

## 3. Repository File Documentation

This section documents the Task 1B files contributed by this branch and the shared framework files they depend on.

### 3.1 Source code

| File | Purpose |
|---|---|
| `src/run_experiment.py` | Main experiment execution script. Reads a JSON configuration, loads the selected domain corpus and query split, initializes BM25, retrieves documents, calculates nDCG@10, writes a TREC run, and appends the result to the experiment results CSV. |
| `src/retrievers.py` | Contains the BM25 retriever implementation. The BM25 constructor supports configurable `k1` and `b` values rather than relying only on fixed defaults. |
| `src/common.py` | Shared project utilities used by the experiment pipeline, including corpus loading, query loading, qrels loading, evaluation, random seed setup, and TREC run writing. |
| `src/query_transforms.py` | Provides query transformation utilities such as identity transformation and HTML stripping, which are used by the experiment pipeline. |

**Important implementation detail:** The Task 1B branch modifies the experiment pipeline to construct queries using the query-plus-step format and allows BM25 parameters to be loaded from configuration files.

### 3.2 Economics parameter experiments

The economics domain was used for an initial focused parameter investigation.

The branch includes experiment configurations covering the following combinations:

| Experiment group | k1 | b | Splits |
|---|---:|---:|---|
| Initial low-k1 experiment | 0.6 | 0.4 | Train |
| Intermediate-k1 experiment | 1.2 | 0.4 | Train, dev |
| Low-length-normalization experiment | 1.2 | 0.02 | Train |
| Intermediate normalization | 1.2 | 0.07 | Train, dev |
| Higher-k1 experiment | 1.5 | 0.07 | Train, dev |
| Final economics candidate | 1.8 | 0.07 | Train, dev |

These experiments helped establish how BM25 parameter changes affected retrieval performance on economics.

### 3.3 Final Task 1B configurations

Directory:

```text
configs/final_bm25_k1_18_b07/
```

This directory contains 26 JSON configuration files.

Each domain has two configurations:

- One for the training split.
- One for the development split.

The naming convention is:

```text
final_<domain>_1b_<split>_k1_18_b07.json
```

For example:

```text
final_economics_1b_dev_k1_18_b07.json
final_economics_1b_train_k1_18_b07.json
```

Each configuration specifies:

- Experiment name.
- Sub-track (`1b`).
- Domain.
- Split.
- Random seed.
- BM25 `k1`.
- BM25 `b`.

The 13 domains are:

1. Bitcoin
2. Cardano
3. Economics
4. Genealogy
5. History
6. HSM
7. IOTA
8. Law
9. Monero
10. Politics
11. Quant
12. Travel
13. Workplace

### 3.4 Final results

File:

```text
results/final_bm25_k1_18_b07_1b_only.csv
```

This is the Task 1B-only results file.

It contains 26 experiment records, representing the training and development evaluation for all 13 domains.

It is separated from the combined results file so that Task 1B results can be reviewed independently.

The file contains a header and 26 result rows.

### 3.5 Shared project files

The branch also inherits the original RETECO repository framework. These shared files support the broader ranking project but are not all exclusive to Task 1B.

The Task 1B implementation relies on the shared data-loading, query-loading, retrieval, and evaluation utilities rather than duplicating them.

---

## 4. Final Experimental Results

The following table reports the final Task 1B nDCG@10 results using `k1 = 1.8` and `b = 0.7`.

| Domain | Train nDCG@10 | Dev nDCG@10 |
|---|---:|---:|
| Bitcoin | 0.1134 | 0.1576 |
| Cardano | 0.2257 | 0.0705 |
| Economics | 0.1079 | 0.1196 |
| Genealogy | 0.2086 | 0.3022 |
| History | 0.1365 | 0.1723 |
| HSM | 0.2015 | 0.2415 |
| IOTA | 0.2826 | 0.4375 |
| Law | 0.1873 | 0.1717 |
| Monero | 0.1105 | 0.0619 |
| Politics | 0.2796 | 0.2937 |
| Quant | 0.1280 | 0.0679 |
| Travel | 0.0935 | 0.1326 |
| Workplace | 0.2592 | 0.2388 |
| **Macro Average** | **0.1796** | **0.1898** |

The macro average is calculated by taking the arithmetic mean of the 13 domain scores for each split.

### 4.1 Comparison with the official BM25 baseline

The official RETECO BM25 baseline for Task 1B reports:

| Split | Official baseline | Final system | Absolute improvement |
|---|---:|---:|---:|
| Train | 0.1024 | 0.1796 | +0.0772 |
| Dev | 0.1177 | 0.1898 | +0.0721 |

The final system improves the macro-average nDCG@10 on both splits.

The development improvement is approximately 61.3% relative to the official baseline.

Reference: [Official RETECO baseline results](https://github.com/DataScienceUIBK/RETECO/blob/main/starter_kit/BASELINE_RESULTS.md).

---

## 5. Parameter Tuning and Experiment Findings

The experiments investigated how BM25's term-frequency saturation and document-length normalization affected ranking quality.

### 5.1 Economics experiments

The economics experiments showed that changing `k1` and `b` could substantially affect retrieval performance.

For example:

| k1 | b | Train nDCG@10 | Dev nDCG@10 |
|---:|---:|---:|---:|
| 0.6 | 0.4 | 0.0259 | — |
| 1.2 | 0.4 | 0.0420 | 0.0585 |
| 1.2 | 0.02 | 0.0189 | — |
| 1.2 | 0.07 | 0.0806 | 0.0978 |
| 1.5 | 0.07 | 0.0969 | 0.1101 |
| 1.8 | 0.07 | 0.1079 | 0.1196 |

The results indicate that the economics domain benefited from a higher `k1` and a relatively low `b` during the focused experiment.

### 5.2 Final parameter selection

A broader BM25 parameter sweep was also conducted across the available domains and both retrieval sub-tracks.

The best aggregate configuration identified in that sweep was:

```text
k1 = 1.8
b  = 0.7
```

This configuration was used for the final 52-run experiment set covering both sub-tracks and both splits. This branch documents the 26 Task 1B configurations.

**Parameter-selection caveat:** The broader sweep included both 1A and 1B. Therefore, the selected parameters should be described as the best configuration from the combined sweep, rather than as the result of an exclusively Task 1B parameter search.

---

## 6. Error Analysis

### 6.1 Performance variation across domains

The final development results show substantial differences between domains.

| Domain | Dev nDCG@10 | Observation |
|---|---:|---|
| IOTA | 0.4375 | Highest-performing domain |
| Genealogy | 0.3022 | Strong ranking performance |
| Politics | 0.2937 | Strong ranking performance |
| HSM | 0.2415 | Relatively strong performance |
| Workplace | 0.2388 | Relatively strong performance |
| Cardano | 0.0705 | Low-performing domain |
| Quant | 0.0679 | Low-performing domain |
| Monero | 0.0619 | Lowest-performing domain |

This variation suggests that the effectiveness of lexical retrieval depends heavily on the vocabulary, document characteristics, and query structure of each domain.

### 6.2 Train-development differences

Some domains show substantial differences between their training and development results.

Examples:

- **Cardano:** 0.2257 train versus 0.0705 dev.
- **Monero:** 0.1105 train versus 0.0619 dev.
- **Quant:** 0.1280 train versus 0.0679 dev.
- **Genealogy:** 0.2086 train versus 0.3022 dev.
- **Bitcoin:** 0.1134 train versus 0.1576 dev.

These differences indicate that performance is not uniform across the two splits.

Possible explanations include differences in query difficulty, terminology, relevance distributions, and the lexical overlap between queries and relevant documents.

The aggregate development score being higher than the aggregate training score does not mean that every domain generalizes equally well.

### 6.3 Limitations of lexical retrieval

BM25 relies primarily on lexical matching. This introduces several potential error sources:

1. **Vocabulary mismatch:** Relevant documents may express the requested concept using different words or synonyms.
2. **Temporal reasoning:** BM25 does not inherently understand whether a document refers to the correct historical period or temporal condition.
3. **Step interpretation:** The retriever does not semantically reason about the intent behind a decomposed step.
4. **Query-term dilution:** Combining the original query with a step instruction may introduce terms that are less useful for the specific retrieval step.
5. **Document-length effects:** Length normalization may affect domains differently depending on document structure.
6. **Domain vocabulary:** Technical or specialized terminology may make simple lexical matching less effective.

These are plausible explanations based on the retrieval method and observed domain-level results. They have not all been confirmed through individual query and relevance-judgment inspection.

### 6.4 Why some domains perform better

Domains such as IOTA, Genealogy, and Politics achieved relatively high development scores.

One possible explanation is that their queries and relevant documents contain more distinctive lexical terms, making matching easier.

In contrast, Cardano, Quant, and Monero may contain more difficult query-document vocabulary relationships or greater variation in relevant-document wording.

This explanation should be treated as a hypothesis until supported by query-level error inspection.

### 6.5 Further improvements

Potential next steps include:

- Inspecting queries with low nDCG@10 and identifying whether relevant documents were retrieved outside the top ten or not retrieved at all.
- Testing query expansion using domain-specific terminology and synonyms.
- Evaluating semantic retrieval to address vocabulary mismatch.
- Exploring hybrid BM25 and dense retrieval.
- Testing step-specific query weighting.
- Performing controlled parameter tuning separately for Task 1B.
- Investigating whether document-length normalization behaves differently across domains.

Any additional method should be evaluated on the same splits and compared against the final BM25 baseline.

---

## 7. Reproducibility and Execution

The experiment pipeline is configuration-driven.

A typical experiment can be executed using:

```powershell
python src/run_experiment.py --config configs/<configuration_file>.json
```

The configuration determines the domain, split, sub-track, and BM25 parameters.

The experiment pipeline:

1. Loads the configuration.
2. Sets the random seed.
3. Loads the selected corpus.
4. Initializes BM25.
5. Loads the appropriate queries and relevance judgments.
6. Constructs the Task 1B query-step input.
7. Retrieves and ranks documents.
8. Calculates nDCG@10.
9. Writes the TREC-format ranking output.
10. Appends the experiment score and metadata to the results CSV.

### Output files

The final experiment generated 26 Task 1B TREC run files locally.

These files are stored under:

```text
runs/final_bm25_k1_18_b07/
```

The 26 files were verified to exist and were checked for zero-byte files.

**Storage note:** The TREC run directory is ignored by Git and was not uploaded in this branch. Its total Task 1B size was approximately 363.54 MB. The committed 1B-only results CSV and configuration files provide the experiment metadata and reported scores, but they do not replace the full TREC rankings.

---

## 8. Scope of This Branch

This branch is specifically for Nada's Task 1B ranking contribution.

Included in the pushed branch:

- Task 1B query-format and configurable BM25 implementation changes.
- Economics parameter-experiment configurations.
- 26 final Task 1B JSON configurations.
- `results/final_bm25_k1_18_b07_1b_only.csv`.
- This branch-specific documentation.

Not included in the pushed branch:

- The 26 TREC run files, which remain local because `runs/` is ignored.
- Task 1A final configurations and results.
- Pairwise ranking models and their model files.
- Fusion experiment scripts and outputs.
- Other local baseline configurations and intermediate experiment artifacts.

These exclusions are intentional to keep the branch focused on the Task 1B contribution.

---

## 9. Conclusion

The final Task 1B system uses BM25 with `k1 = 1.8` and `b = 0.7`, together with the query-plus-step input format.

Across 13 domains, the final system achieved:

- **Train macro nDCG@10:** 0.1796
- **Development macro nDCG@10:** 0.1898
- **26 final configurations**
- **26 evaluated Task 1B runs**

Compared with the official BM25 baseline, the final system achieved improvements of 0.0772 on training and 0.0721 on development in absolute nDCG@10.

The results demonstrate that BM25 parameter tuning can substantially improve the baseline. However, the remaining domain-level performance differences highlight the limitations of lexical retrieval and provide clear directions for further work involving query analysis, semantic retrieval, and hybrid ranking.

---

## 10. References

1. [RETECO — Official project repository](https://github.com/DataScienceUIBK/RETECO)
2. [Official RETECO BM25 baseline results](https://github.com/DataScienceUIBK/RETECO/blob/main/starter_kit/BASELINE_RESULTS.md)
3. [Nada's Task 1B branch](https://github.com/MennaTawfik12/reteco-1/tree/nada-1b-ranking)
4. [Task 1B branch commit history](https://github.com/MennaTawfik12/reteco-1/commits/nada-1b-ranking)
