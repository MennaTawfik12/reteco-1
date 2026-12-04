from tqdm import tqdm

# ---------------------------------------------------------------------
# Copied verbatim from the RETECO starter kit (official_baseline.py,
# DataScienceUIBK/RETECO). External code: cite in README and paper.
# ---------------------------------------------------------------------
class OfficialBM25:
    def __init__(self, documents, doc_ids,k1=0.9, b=0.4):
        from pyserini import analysis
        from gensim.corpora import Dictionary
        from gensim.models import LuceneBM25Model
        from gensim.similarities import SparseMatrixSimilarity

        self.analyzer = analysis.Analyzer(analysis.get_lucene_analyzer())
        self.doc_ids = doc_ids
        corpus = [self.analyzer.analyze(x) for x in
                  tqdm(documents, desc="  analyze corpus", unit="doc", leave=False)]
        self.dictionary = Dictionary(corpus)
        self.model = LuceneBM25Model(dictionary=self.dictionary, k1=k1, b=b)
        bm25_corpus = self.model[list(map(self.dictionary.doc2bow, corpus))]
        self.index = SparseMatrixSimilarity(
            bm25_corpus, num_docs=len(corpus), num_terms=len(self.dictionary),
            normalize_queries=False, normalize_documents=False)

    def search(self, queries, query_ids, desc=""):
        all_scores = {}
        for qid, query in tqdm(list(zip(query_ids, queries)), desc=desc,
                               unit="q", leave=False):
            toks = self.analyzer.analyze(query)
            sims = self.index[self.model[self.dictionary.doc2bow(toks)]].tolist()
            pairs = sorted(zip(self.doc_ids, sims), key=lambda x: x[1],
                           reverse=True)[:1000]
            all_scores[str(qid)] = {d: s for d, s in pairs}
        return all_scores
# ---------------------------------------------------------------------


class BM25:
    """Our interface: topics {topic_id: query_text} -> {topic_id: [(doc_id, score)]}."""

    def __init__(self, corpus, k1=0.9, b=0.4):
        ids = list(corpus.keys())
        self.model = OfficialBM25(
            [corpus[i] for i in ids],
            ids,
            k1=k1,
            b=b,
        )

    def search(self, topics, k=1000):
        res = self.model.search(
            list(topics.values()),
            list(topics.keys()),
            desc="  search",
        )
        return {t: list(d.items())[:k] for t, d in res.items()}