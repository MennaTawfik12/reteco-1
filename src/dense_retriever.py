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

class ChunkedDense:
    def __init__(
        self,
        corpus,
        model_name="intfloat/e5-small-v2",
        batch_size=32,
        chunk_tokens=450,
        overlap_tokens=64,
        query_prefix="query: ",
        passage_prefix="passage: ",
    ):
        from transformers import AutoTokenizer

        if overlap_tokens >= chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")

        self.doc_ids = list(corpus.keys())
        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        self.chunk_doc_indices = []
        chunks = []
        step = chunk_tokens - overlap_tokens

        for doc_index, doc_id in enumerate(self.doc_ids):
            token_ids = tokenizer.encode(
                str(corpus[doc_id]),
                add_special_tokens=False,
            )

            if not token_ids:
                token_ids = tokenizer.encode(" ", add_special_tokens=False)

            for start in range(0, len(token_ids), step):
                window = token_ids[start:start + chunk_tokens]
                chunk_text = tokenizer.decode(
                    window,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )
                chunks.append(f"{passage_prefix}{chunk_text}")
                self.chunk_doc_indices.append(doc_index)

                if start + chunk_tokens >= len(token_ids):
                    break

        self.chunk_embeddings = self.model.encode(
            chunks,
            batch_size=batch_size,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        self.chunk_doc_indices = np.asarray(
            self.chunk_doc_indices,
            dtype=np.int32,
        )

    def search(self, topics, k=1000):
        topic_ids = list(topics.keys())
        queries = [f"{self.query_prefix}{topics[topic_id]}" for topic_id in topic_ids]

        query_embeddings = self.model.encode(
            queries,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        chunk_scores = query_embeddings @ self.chunk_embeddings.T
        results = {}
        limit = min(k, len(self.doc_ids))

        for row, topic_id in enumerate(topic_ids):
            document_scores = np.full(
                len(self.doc_ids),
                -np.inf,
                dtype=np.float32,
            )
            np.maximum.at(
                document_scores,
                self.chunk_doc_indices,
                chunk_scores[row],
            )

            best = np.argpartition(-document_scores, limit - 1)[:limit]
            best = best[np.argsort(document_scores[best])[::-1]]

            results[topic_id] = [
                (self.doc_ids[i], float(document_scores[i]))
                for i in best
            ]

        return results