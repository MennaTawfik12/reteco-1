import numpy as np
from sentence_transformers import SentenceTransformer
class ChunkedDense:
    def __init__(
        self,
        corpus_factory,
        model_name="BAAI/bge-small-en-v1.5",
        batch_size=32,
        chunk_tokens=450,
        overlap_tokens=64,
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
    ):
        import tempfile
        from pathlib import Path
        from tqdm.auto import tqdm
        from transformers import AutoTokenizer

        if overlap_tokens >= chunk_tokens:
            raise ValueError("overlap_tokens must be smaller than chunk_tokens")

        self.doc_ids = []
        self.model = SentenceTransformer(model_name)
        self.query_prefix = query_prefix
        tokenizer = AutoTokenizer.from_pretrained(model_name)

        step = chunk_tokens - overlap_tokens

        # Count chunks first so their embeddings can be written to disk
        # in batches instead of keeping every chunk in RAM.
        
        total_chunks = 0

        for doc_id, text in tqdm(corpus_factory(), desc="Counting document chunks"):
            self.doc_ids.append(doc_id)
            token_ids = tokenizer.encode(str(text), add_special_tokens=False)
            if not token_ids:
                token_ids = tokenizer.encode(" ", add_special_tokens=False)
            if not token_ids:
                token_ids = [tokenizer.unk_token_id or 0]

            if len(token_ids) <= chunk_tokens:
                count = 1
            else:
                count = (len(token_ids) - chunk_tokens + step - 1) // step + 1

            
            total_chunks += count

        embedding_dim = self.model.get_sentence_embedding_dimension()
        self._embedding_temp_dir = tempfile.TemporaryDirectory(
            prefix="reteco_bge_"
        )
        embedding_path = Path(self._embedding_temp_dir.name) / "chunks.dat"

        self.chunk_embeddings = np.memmap(
            embedding_path,
            dtype=np.float32,
            mode="w+",
            shape=(total_chunks, embedding_dim),
        )
        self.chunk_doc_indices = np.empty(total_chunks, dtype=np.int32)

        chunk_texts = []
        chunk_doc_ids = []
        write_position = 0
        encode_chunk_batch = 256

        def flush_chunk_batch():
            nonlocal write_position

            if not chunk_texts:
                return

            embeddings = self.model.encode(
                chunk_texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=True,
                show_progress_bar=False,
            )

            end_position = write_position + len(embeddings)
            self.chunk_embeddings[write_position:end_position] = embeddings
            self.chunk_doc_indices[write_position:end_position] = chunk_doc_ids
            write_position = end_position

            chunk_texts.clear()
            chunk_doc_ids.clear()

        for doc_index, (doc_id, text) in enumerate(
            tqdm(corpus_factory(), desc="Encoding document chunks")
        ):
            token_ids = tokenizer.encode(str(text), add_special_tokens=False)
            if not token_ids:
                token_ids = tokenizer.encode(" ", add_special_tokens=False)
            if not token_ids:
                token_ids = [tokenizer.unk_token_id or 0]

            for start in range(0, len(token_ids), step):
                window = token_ids[start:start + chunk_tokens]
                chunk_text = tokenizer.decode(
                    window,
                    skip_special_tokens=True,
                    clean_up_tokenization_spaces=True,
                )

                chunk_texts.append(f"{passage_prefix}{chunk_text}")
                chunk_doc_ids.append(doc_index)

                if len(chunk_texts) >= encode_chunk_batch:
                    flush_chunk_batch()

                if start + chunk_tokens >= len(token_ids):
                    break

        flush_chunk_batch()

        if write_position != total_chunks:
            raise RuntimeError(
                f"Expected {total_chunks} chunks, encoded {write_position}"
            )

        self.chunk_embeddings.flush()

    def search(self, topics, k=1000):
        topic_ids = list(topics.keys())
        queries = [
            f"{self.query_prefix}{topics[topic_id]}"
            for topic_id in topic_ids
        ]

        query_embeddings = self.model.encode(
            queries,
            batch_size=32,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=True,
        )

        results = {}
        limit = min(k, len(self.doc_ids))
        query_batch_size = 8

        # Score a few queries at a time to limit temporary RAM use.
        for query_start in range(0, len(topic_ids), query_batch_size):
            query_end = min(query_start + query_batch_size, len(topic_ids))
            score_block = (
                query_embeddings[query_start:query_end]
                @ self.chunk_embeddings.T
            )

            for offset, topic_id in enumerate(topic_ids[query_start:query_end]):
                document_scores = np.full(
                    len(self.doc_ids),
                    -np.inf,
                    dtype=np.float32,
                )
                np.maximum.at(
                    document_scores,
                    self.chunk_doc_indices,
                    score_block[offset],
                )

                best = np.argpartition(-document_scores, limit - 1)[:limit]
                best = best[np.argsort(document_scores[best])[::-1]]

                results[topic_id] = [
                    (self.doc_ids[i], float(document_scores[i]))
                    for i in best
                ]

        return results

    def close(self):
        embeddings = getattr(self, "chunk_embeddings", None)
        if embeddings is not None:
            embeddings.flush()
            embeddings._mmap.close()
            self.chunk_embeddings = None

        temp_dir = getattr(self, "_embedding_temp_dir", None)
        if temp_dir is not None:
            temp_dir.cleanup()
            self._embedding_temp_dir = None