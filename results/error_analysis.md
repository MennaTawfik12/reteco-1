# RETECO Task 1a Error Analysis

## Scope and method

This analysis covers the 519 dev queries across all 13 Task 1a domains. The first-stage comparison uses the recorded official BM25, tuned BM25, and chunked BGE results. The temporal comparison scores the committed penalty-0.50 runs against the same official dev qrels. nDCG@10, MRR, and Recall@10 are calculated per topic, averaged within each domain, and macro-averaged equally across domains.

A qrel grade of 0 means judged nonrelevant. A document absent from the qrels is **unjudged**, not confirmed nonrelevant. The qualitative examples show each retrieved document's qrel grade; they do not treat unjudged documents as negatives.

## Quantitative comparison

| System | Macro nDCG@10 | Macro MRR | Macro Recall@10 |
|---|---:|---:|---:|
| Official BM25 | 0.1147 | 0.1550 | 0.1536 |
| Tuned BM25 | 0.1803 | 0.2257 | 0.2411 |
| BGE | 0.2641 | 0.3302 | 0.3455 |
| BGE + temporal reranking | 0.2686 | 0.3391 | 0.3427 |

BGE beats tuned BM25 in **10/13 domains**, ties in 0, and scores lower in 3. On a per-topic comparison, BGE has higher nDCG@10 on 226/519 topics, ties on 192, and scores lower on 101. Per-topic win counts mean only that the metric differs; they do not indicate the size of the difference.

### First-stage nDCG@10 by domain

| Domain | Topics | Official BM25 | Tuned BM25 | BGE | BGE − tuned |
|---|---:|---:|---:|---:|---:|
| bitcoin | 30 | 0.0370 | 0.1107 | 0.1658 | +0.0551 |
| cardano | 15 | 0.1027 | 0.1028 | 0.1831 | +0.0803 |
| economics | 25 | 0.0467 | 0.1053 | 0.1394 | +0.0340 |
| genealogy | 35 | 0.1949 | 0.3098 | 0.3096 | -0.0002 |
| history | 240 | 0.0873 | 0.1589 | 0.2440 | +0.0851 |
| hsm | 45 | 0.2489 | 0.2289 | 0.3349 | +0.1059 |
| iota | 3 | 0.3309 | 0.4217 | 0.6512 | +0.2296 |
| law | 11 | 0.0574 | 0.1557 | 0.3426 | +0.1869 |
| monero | 19 | 0.0320 | 0.0959 | 0.0832 | -0.0127 |
| politics | 45 | 0.2625 | 0.3070 | 0.3500 | +0.0430 |
| quant | 10 | 0.0237 | 0.0914 | 0.0634 | -0.0280 |
| travel | 30 | 0.0442 | 0.1216 | 0.2355 | +0.1139 |
| workplace | 11 | 0.0230 | 0.1346 | 0.3305 | +0.1960 |

The largest BGE gains over tuned BM25 are in iota (+0.2296), workplace (+0.1960), law (+0.1869). The weakest comparisons are quant (-0.0280), monero (-0.0127), genealogy (-0.0002). These differences show where the systems vary; they do not identify a cause by themselves.

### Temporal reranking by domain

| Domain | Queries | BGE nDCG@10 | Reranked nDCG@10 | Difference |
|---|---:|---:|---:|---:|
| Bitcoin | 30 | 0.1658 | 0.1825 | +0.0167 |
| Cardano | 15 | 0.1831 | 0.1721 | −0.0110 |
| Economics | 25 | 0.1394 | 0.1525 | +0.0131 |
| Genealogy | 35 | 0.3096 | 0.3171 | +0.0075 |
| History | 240 | 0.2440 | 0.2592 | +0.0152 |
| HSM | 45 | 0.3349 | 0.3327 | −0.0022 |
| IOTA | 3 | 0.6512 | 0.6404 | −0.0108 |
| Law | 11 | 0.3426 | 0.3279 | −0.0147 |
| Monero | 19 | 0.0832 | 0.1108 | +0.0276 |
| Politics | 45 | 0.3500 | 0.3601 | +0.0101 |
| Quant | 10 | 0.0634 | 0.0817 | +0.0183 |
| Travel | 30 | 0.2355 | 0.2463 | +0.0108 |
| Workplace | 11 | 0.3305 | 0.3091 | −0.0214 |
| **Macro average** | **519 total** | **0.2641** | **0.2686** | **+0.0045** |

Differences use the displayed four-decimal scores. The largest gain was on Monero (+0.0276), and the largest drop was on Workplace (−0.0214). MRR rose from 0.3302 to 0.3391, giving the reranked runs more credit for early first hits. Recall@10 fell from 0.3455 to 0.3427, so the top 10 covered a slightly smaller share of judged-relevant documents.

The reranker can only reorder its initial candidate window. If BGE retrieves relevant evidence below that window, the judge cannot promote it. The aggregate scores also leave open whether a change came from handling the requested time period correctly. That question requires inspecting individual reranked passages against the query and its judgments.

## Qualitative query examples

The examples are selected mechanically: the query with the largest positive BGE-versus-tuned nDCG@10 difference, and the query with the largest negative difference. Retrieved excerpts are included to make the ranking inspectable.

### Largest BGE gain: hsm, topic `18057_676`

Query: Does the earliest known use of an "average" occur after the invention of calculus? When making a broader point about how humans find it difficult to think in statistical and probabilistic terms, Neil deGrasse Tyson said : Do you realize the first time anyone took an average of numbers, and figured out that that was a good idea, was after calculus had been invented? A previous question ( History of the arithmetic mean ) links a source with this quote: By the mean of a thing I denote a point equally distant from either extreme, which is one and the same for everybody; by the mean relative to… [query excerpt]

Qrels contain 2 judged documents; 2 have positive relevance. Per-topic nDCG@10: official BM25 0.0000; tuned BM25 0.0000; BGE 1.0000 (BGE − tuned +1.0000).

**Official BM25:** best judged-relevant rank = 25.
- Rank 1, score 292.6481, unjudged, `hsm/18057_3178fd5221892448_0.txt`: > By the mean of a thing I denote a point equally distant from either extreme, which is one and the same for everybody; by the mean relative to us, that amount which is neither too much nor too little, and this is not one and the same for everybody. For exampl…
- Rank 2, score 167.1297, unjudged, `hsm/e5f07e01_3086.txt`: I know you're questioning the word "average" that he actually said, but I think Neil deGrasse Tyson is closer to being correct if you consider as well the context in which he said it. In 1654-1657, Pascal, de Fermat and Huygens all considered the gambling-rela…
- Rank 3, score 155.4420, unjudged, `hsm/0e4fc8ba_3079.txt`: on November 5, 2015 at 11:24 am | Reply Arkenaten Are you upset by Tyson’s take on this because you are Christian, or simply a deist on November 5, 2015 at 1:04 pm | Reply lukebarnes A Newtonian 🙂 on November 5, 2015 at 2:07 pm Arkenaten Aah … So, not a Christ…

**Tuned BM25:** best judged-relevant rank = 13.
- Rank 1, score 232.6626, unjudged, `hsm/18057_3178fd5221892448_0.txt`: > By the mean of a thing I denote a point equally distant from either extreme, which is one and the same for everybody; by the mean relative to us, that amount which is neither too much nor too little, and this is not one and the same for everybody. For exampl…
- Rank 2, score 82.9316, unjudged, `hsm/18057_1a7dac517fabfafb_15.txt`: > Why are you personally interested in Luke’s thoughts? It is an old rule of logic that the truth or lack thereof of an assertion is independent of the competence of the speaker (the world’s biggest fool can say that the sun is shining, but that doesn’t make i…
- Rank 3, score 79.5808, unjudged, `hsm/e5f07e01_3086.txt`: I know you're questioning the word "average" that he actually said, but I think Neil deGrasse Tyson is closer to being correct if you consider as well the context in which he said it. In 1654-1657, Pascal, de Fermat and Huygens all considered the gambling-rela…

**BGE:** best judged-relevant rank = 1.
- Rank 1, score 0.8431, grade 1, `hsm/9c2a4850_3029.txt`: was then that the English astronomer Henry Gellibrand took two measurements of declination, one in the morning (11 degrees) and one in the afternoon (11 degrees and 32 minutes), and, deciding on the most likely value, Gellibrand wrote: So that if we take the a…
- Rank 2, score 0.8279, grade 1, `hsm/d939a41b_3028.txt`: They see in a work dated 1635 of the English astronomer Henry Gellibrand the earliest unambiguous use of the Arithmetic Mean in a statistical sense. In his presidential address at the American Statistical Association in 1971, Churchill Eisenhart remarks ([8], …
- Rank 3, score 0.7944, unjudged, `hsm/3334_1bcb41b94222f570_1139.txt`: data points, such that the value exceeds the lower value by the same amount that the upper value exceeds the middle. While this basic could be either the mean or the median for the case of two points, some historians consider this to be evidence of Pythagorean…

**What this example shows:** Here BGE brings a judged-relevant document to rank 1, while tuned BM25's first judged-relevant result is rank 13.

### Largest BGE loss: genealogy, topic `11818_301`

Query: Finding who owned/managed Yorkshire Hall Plantation in Demerara (Guyana) in early 19th century? This question is related to an earlier one ( Where to find Will of Giles Chichester from 1820s, probably in Somerset or Guyana? ) and more generally to the time that three (possibly four) brothers of my direct ancestors Priscilla (3rd great grandmother) and Robert Chichester (4th great grandfather) spent in Demerara (now Guyana) during the early 19th century. My current interest is in seeing whether researching Yorkshire Hall plantation might shed some light: In 1825 William Chichester (Robert's… [query excerpt]

Qrels contain 2 judged documents; 2 have positive relevance. Per-topic nDCG@10: official BM25 0.0000; tuned BM25 1.0000; BGE 0.0000 (BGE − tuned -1.0000).

**Official BM25:** best judged-relevant rank = 16.
- Rank 1, score 245.5587, unjudged, `genealogy/1c53213b_4866.txt`: ("The First") AM07/01 Born: 25/2/1784MT&JPR, married: 29/7/1806, died: 7/8/1824 Born: 25/2/1784PR, St Elizabeth, Jamaica. Bapt 23 May 1784, “reputed son of Mr John Maitland by Rebecca Wright”. (Listed under Non White). Parents: John Maitland & Rebecca Wright. …
- Rank 2, score 233.4210, unjudged, `genealogy/dea7f160_4890.txt`: Films held by LDS at Exhibition Road, London (& Utah). Examination of the St Elizabeth Parish records show many Maitlands, the earliest of which is our Francis (1). Index film no 1224314 refers to all the missing second generation shown on the original Maitlan…
- Rank 3, score 212.7283, unjudged, `genealogy/18249_1ceaee490aef8ee7_0.txt`: | | | | | | | | --- | --- | --- | --- | --- | --- | | Identity and the Pitfalls of DNA Testing 24/4/2019 1 Comment My DNA and that of my relatives never ceases to amaze me. Although I have very few matches at 4th cousin or r, (not surprising given how few imme…

**Tuned BM25:** best judged-relevant rank = 1.
- Rank 1, score 114.2385, grade 1, `genealogy/36746c2f_6979.txt`: Population increase The population of Bradford increased hugely in the 19th century. This huge increase in numbers brought with it disease, hardship and a short life expectancy for most of the population. Young children in particular had a terrible time, few s…
- Rank 2, score 110.5735, grade 1, `genealogy/b9df7d88_6980.txt`: When James Chichester was born on 20 February 1820, in Old Cleeve, Somerset, England, United Kingdom, his father, Giles Chichester, was 51 and his mother, Ann Stenner, was 43. He had at least 6 sons and 2 daughters with Betsy Ann Joe. He died on 23 November 18…
- Rank 3, score 84.2785, unjudged, `genealogy/cedcac07_4869.txt`: MT: b. 7/8/1810, d. 21/2/1853 Ch: Giddy Hall, 12 April 1814. (Jam PR) MB: born at Giddy Hall 7th August 1810 at 12 at night. Departed this life on the 21st February 1853 aged 43 years. Interred at Norwood Cemetery, England. DC: died 21/2/1853 3, Hamilton Place…

**BGE:** best judged-relevant rank = 157.
- Rank 1, score 0.7299, unjudged, `genealogy/dea7f160_4890.txt`: Films held by LDS at Exhibition Road, London (& Utah). Examination of the St Elizabeth Parish records show many Maitlands, the earliest of which is our Francis (1). Index film no 1224314 refers to all the missing second generation shown on the original Maitlan…
- Rank 2, score 0.7280, unjudged, `genealogy/12774_61a3ea381bedfcf5_14.txt`: Although primarily a stock farm, other crops were also harvested, and appear in the crop accounts (theoretically annual, but do not always. See under Jamaica General for more details of the house and pens). Livestock included cattle, mules and horses; from tim…
- Rank 3, score 0.7260, unjudged, `genealogy/12774_61a3ea381bedfcf5_15.txt`: **The continuing property saga:** After Franciss death, Ann became the owner of Giddy Hall and half of Mitcham and Silver Grove. The day to day management was carried out by overseers, and the returns were often put in by an attorney on her behalf. As the chi…

**What this example shows:** Here tuned BM25 ranks a judged-relevant document at 1, while BGE's first judged-relevant result is rank 157; BGE's top results are therefore a query-level miss against the available judgments.

## Error patterns and limitations

- **Uneven domain results:** BGE's gain is not uniform. The table shows domains where it gains and loses against tuned BM25.
- **Relevant documents below the cutoff:** nDCG@10 rewards judged-relevant documents near the top. Relevant documents ranked below 10 do not contribute to nDCG@10.
- **Lexical and semantic mismatches:** BM25 can miss relevant paraphrases that share few query words. Dense BGE can retrieve semantically related text that misses a specific entity, date, or relation. Inspect the excerpts and judgments above before assigning a cause.
- **Incomplete judgments:** a returned document marked unjudged may still be useful. Scores measure agreement with the supplied qrels, which may not cover every relevant document.
- **Small dev set:** topic counts vary across domains and are small in some domains. Treat these differences as descriptive; this report does not claim statistical significance.
- **Exploration history:** BM25 parameters were explored on economics dev earlier in the project. Disclose this when reporting dev comparisons; dev was not untouched during development.

## Reproduction

With the plain BGE dev rankings in `runs/` and official dev data in `reteco_data/track1_tempo` (or `RETECO_DATA`), run `python scripts/compare_dev.py --penalty 0.50` for the nDCG@10 comparison. The reranked rankings are in [`temporal_bge/`](temporal_bge).

Run `python src/error_analysis.py` in a scratch checkout with all three first-stage dev runs and `pytrec_eval` to regenerate the first-stage metrics and examples. The generator writes to `results/error_analysis.md`.
