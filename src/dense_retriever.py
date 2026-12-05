import numpy as np
from sentence_transformers import SentenceTransformer


class DenseE5:
    def __init__(self, corpus, model_name="intfloat/e5-small-v2", batch_size=32):
        self.doc_ids = list(corpus.keys())
        self.model = SentenceTransformer(model_name)

        documents = [
            f"passage: {corpus[doc_id]}"
            for doc_id in self.doc_ids
        ]

        self.doc_embeddings = self.model.encode(
            documents,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

    def search(self, topics, k=1000):
        topic_ids = list(topics.keys())
        queries = [f"query: {topics[topic_id]}" for topic_id in topic_ids]

        query_embeddings = self.model.encode(
            queries,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        scores = query_embeddings @ self.doc_embeddings.T
        results = {}
        limit = min(k, len(self.doc_ids))

        for row, topic_id in enumerate(topic_ids):
            topic_scores = scores[row]
            best = np.argpartition(-topic_scores, limit - 1)[:limit]
            best = best[np.argsort(topic_scores[best])[::-1]]

            results[topic_id] = [
                (self.doc_ids[i], float(topic_scores[i]))
                for i in best
            ]

        return results