import json
import os
import tempfile
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer


class ChunkedDense:
    """
    Memory-efficient chunked dense retrieval with persistent caching.

    Features:
    - Overlapping token chunking
    - Batched embedding generation
    - Disk-backed NumPy memmap storage
    - Persistent embedding cache
    - Automatic checkpointing
    - Resume interrupted encoding
    - Best-chunk similarity per document
    - Batched query processing
    """

    def __init__(
        self,
        corpus_factory,
        model_name="BAAI/bge-small-en-v1.5",
        batch_size=32,
        chunk_tokens=450,
        overlap_tokens=64,
        query_prefix="Represent this sentence for searching relevant passages: ",
        passage_prefix="",
        cache_dir="./embedding_cache",
        cache_key="corpus_v1",
    ):

        from tqdm.auto import tqdm
        from transformers import AutoTokenizer

        # --------------------------------------------------
        # Validate configuration
        # --------------------------------------------------

        if chunk_tokens <= 0:
            raise ValueError("chunk_tokens must be positive")

        if overlap_tokens < 0 or overlap_tokens >= chunk_tokens:
            raise ValueError(
                "overlap_tokens must be >= 0 and smaller than chunk_tokens"
            )

        if batch_size <= 0:
            raise ValueError("batch_size must be positive")

        if not cache_key:
            raise ValueError("cache_key must not be empty")

        # --------------------------------------------------
        # Initialize model
        # --------------------------------------------------

        self.doc_ids = []

        self.model = SentenceTransformer(model_name)

        self.query_prefix = query_prefix

        embedding_dim = self.model.get_sentence_embedding_dimension()

        self._embedding_temp_dir = None

        self.chunk_embeddings = None
        self.chunk_doc_indices = None

        cache = Path(cache_dir)

        cache.mkdir(parents=True, exist_ok=True)

        step = chunk_tokens - overlap_tokens

        # --------------------------------------------------
        # Check for completed cache
        # --------------------------------------------------

        meta = self._read_meta(cache)

        if (
            meta
            and meta.get("key") == cache_key
            and meta.get("complete")
            and meta.get("dim") == embedding_dim
            and (cache / "doc_ids.json").is_file()
            and self._cache_files_ok(
                cache,
                meta["total_chunks"],
                embedding_dim,
            )
        ):

            self.doc_ids = json.loads(
                (cache / "doc_ids.json").read_text(
                    encoding="utf-8"
                )
            )

            total = meta["total_chunks"]

            self.chunk_embeddings = np.memmap(
                cache / "chunks.dat",
                dtype=np.float32,
                mode="r",
                shape=(total, embedding_dim),
            )

            self.chunk_doc_indices = np.memmap(
                cache / "doc_indices.dat",
                dtype=np.int32,
                mode="r",
                shape=(total,),
            )

            print(
                f"Reusing cached embeddings: "
                f"{total} chunks from {cache}",
                flush=True,
            )

            return

        # --------------------------------------------------
        # Initialize tokenizer
        # --------------------------------------------------

        tokenizer = AutoTokenizer.from_pretrained(model_name)

        # --------------------------------------------------
        # First pass: count chunks
        # --------------------------------------------------

        total_chunks = 0

        for doc_id, text in tqdm(
            corpus_factory(),
            desc="Counting document chunks",
        ):

            self.doc_ids.append(doc_id)

            token_ids = tokenizer.encode(
                str(text),
                add_special_tokens=False,
            )

            if not token_ids:
                token_ids = tokenizer.encode(
                    " ",
                    add_special_tokens=False,
                )

            if not token_ids:
                token_ids = [tokenizer.unk_token_id or 0]

            if len(token_ids) <= chunk_tokens:
                count = 1

            else:
                count = (
                    (len(token_ids) - chunk_tokens + step - 1)
                    // step
                    + 1
                )

            total_chunks += count

        if total_chunks == 0:
            raise ValueError("The corpus contains no documents.")

        # --------------------------------------------------
        # Initialize embedding storage
        # --------------------------------------------------

        resume_from = 0

        meta = self._read_meta(cache)

        can_resume = (
            meta
            and meta.get("key") == cache_key
            and not meta.get("complete")
            and meta.get("total_chunks") == total_chunks
            and meta.get("dim") == embedding_dim
            and 0 < meta.get("done_chunks", 0) <= total_chunks
            and self._cache_files_ok(
                cache,
                total_chunks,
                embedding_dim,
            )
        )

        if can_resume:

            resume_from = int(meta["done_chunks"])

            mode = "r+"

            print(
                f"Resuming encoding at chunk "
                f"{resume_from}/{total_chunks}",
                flush=True,
            )

        else:

            mode = "w+"

            size_gb = (
                total_chunks * embedding_dim * 4 / 1e9
            )

            print(
                f"Creating embedding cache: "
                f"{total_chunks} chunks, "
                f"approximately {size_gb:.2f} GB",
                flush=True,
            )

            self._write_meta(
                cache,
                {
                    "key": cache_key,
                    "total_chunks": total_chunks,
                    "dim": embedding_dim,
                    "done_chunks": 0,
                    "complete": False,
                },
            )

        self.chunk_embeddings = np.memmap(
            cache / "chunks.dat",
            dtype=np.float32,
            mode=mode,
            shape=(total_chunks, embedding_dim),
        )

        self.chunk_doc_indices = np.memmap(
            cache / "doc_indices.dat",
            dtype=np.int32,
            mode=mode,
            shape=(total_chunks,),
        )

        # --------------------------------------------------
        # Encoding configuration
        # --------------------------------------------------

        chunk_texts = []
        chunk_doc_ids = []

        write_position = resume_from

        encode_chunk_batch = 256

        # --------------------------------------------------
        # Checkpoint function
        # --------------------------------------------------

        def checkpoint(done, complete=False):

            self.chunk_embeddings.flush()

            self.chunk_doc_indices.flush()

            self._write_meta(
                cache,
                {
                    "key": cache_key,
                    "total_chunks": total_chunks,
                    "dim": embedding_dim,
                    "done_chunks": int(done),
                    "complete": complete,
                },
            )

        # --------------------------------------------------
        # Flush embedding batch
        # --------------------------------------------------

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

            self.chunk_embeddings[
                write_position:end_position
            ] = embeddings

            self.chunk_doc_indices[
                write_position:end_position
            ] = chunk_doc_ids

            write_position = end_position

            chunk_texts.clear()

            chunk_doc_ids.clear()

            checkpoint(write_position)

        # --------------------------------------------------
        # Second pass: encode document chunks
        # --------------------------------------------------

        chunk_index = 0

        for doc_index, (doc_id, text) in enumerate(
            tqdm(
                corpus_factory(),
                desc="Encoding document chunks",
            )
        ):

            token_ids = tokenizer.encode(
                str(text),
                add_special_tokens=False,
            )

            if not token_ids:
                token_ids = tokenizer.encode(
                    " ",
                    add_special_tokens=False,
                )

            if not token_ids:
                token_ids = [tokenizer.unk_token_id or 0]

            for start in range(0, len(token_ids), step):

                if chunk_index >= resume_from:

                    window = token_ids[
                        start:start + chunk_tokens
                    ]

                    chunk_text = tokenizer.decode(
                        window,
                        skip_special_tokens=True,
                        clean_up_tokenization_spaces=True,
                    )

                    chunk_texts.append(
                        f"{passage_prefix}{chunk_text}"
                    )

                    chunk_doc_ids.append(doc_index)

                chunk_index += 1

                if len(chunk_texts) >= encode_chunk_batch:
                    flush_chunk_batch()

                if start + chunk_tokens >= len(token_ids):
                    break

        # Encode remaining chunks.

        flush_chunk_batch()

        # --------------------------------------------------
        # Validate encoding
        # --------------------------------------------------

        if write_position != total_chunks:

            raise RuntimeError(
                f"Expected {total_chunks} chunks, "
                f"encoded {write_position}"
            )

        self.chunk_embeddings.flush()

        self.chunk_doc_indices.flush()

        # --------------------------------------------------
        # Save document IDs
        # --------------------------------------------------

        tmp = cache / "doc_ids.json.tmp"

        tmp.write_text(
            json.dumps(self.doc_ids),
            encoding="utf-8",
        )

        os.replace(
            tmp,
            cache / "doc_ids.json",
        )

        # --------------------------------------------------
        # Mark cache as complete
        # --------------------------------------------------

        checkpoint(
            total_chunks,
            complete=True,
        )

        print(
            f"Embedding cache completed: "
            f"{total_chunks} chunks",
            flush=True,
        )

    # ======================================================
    # CACHE UTILITIES
    # ======================================================

    @staticmethod
    def _read_meta(cache):

        path = cache / "meta.json"

        if not path.is_file():
            return None

        try:

            return json.loads(
                path.read_text(encoding="utf-8")
            )

        except (OSError, ValueError):

            return None

    @staticmethod
    def _write_meta(cache, meta):

        tmp = cache / "meta.json.tmp"

        tmp.write_text(
            json.dumps(meta),
            encoding="utf-8",
        )

        os.replace(
            tmp,
            cache / "meta.json",
        )

    @staticmethod
    def _cache_files_ok(cache, total_chunks, dim):

        embeddings = cache / "chunks.dat"

        indices = cache / "doc_indices.dat"

        return (
            embeddings.is_file()
            and indices.is_file()
            and embeddings.stat().st_size
            == total_chunks * dim * 4
            and indices.stat().st_size
            == total_chunks * 4
        )

    # ======================================================
    # SEARCH
    # ======================================================

    def search(self, topics, k=1000):

        if k <= 0:
            raise ValueError("k must be positive")

        if not topics:
            return {}

        if not self.doc_ids:
            return {
                topic_id: []
                for topic_id in topics
            }

        topic_ids = list(topics.keys())

        queries = [
            f"{self.query_prefix}{topics[topic_id]}"
            for topic_id in topic_ids
        ]

        # --------------------------------------------------
        # Encode queries
        # --------------------------------------------------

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

        # --------------------------------------------------
        # Process queries in batches
        # --------------------------------------------------

        for query_start in range(
            0,
            len(topic_ids),
            query_batch_size,
        ):

            query_end = min(
                query_start + query_batch_size,
                len(topic_ids),
            )

            score_block = (
                query_embeddings[query_start:query_end]
                @ self.chunk_embeddings.T
            )

            # --------------------------------------------------
            # Aggregate chunk scores by document
            # --------------------------------------------------

            for offset, topic_id in enumerate(
                topic_ids[query_start:query_end]
            ):

                document_scores = np.full(
                    len(self.doc_ids),
                    -np.inf,
                    dtype=np.float32,
                )

                # Best chunk similarity per document.

                np.maximum.at(
                    document_scores,
                    self.chunk_doc_indices,
                    score_block[offset],
                )

                # --------------------------------------------------
                # Retrieve top-k documents
                # --------------------------------------------------

                best = np.argpartition(
                    -document_scores,
                    limit - 1,
                )[:limit]

                best = best[
                    np.argsort(
                        document_scores[best]
                    )[::-1]
                ]

                results[topic_id] = [
                    (
                        self.doc_ids[i],
                        float(document_scores[i]),
                    )
                    for i in best
                ]

        return results

    # ======================================================
    # CLEANUP
    # ======================================================

    def close(self):

        for name in (
            "chunk_embeddings",
            "chunk_doc_indices",
        ):

            array = getattr(self, name, None)

            if isinstance(array, np.memmap):

                if array.mode != "r":
                    array.flush()

                array._mmap.close()

                setattr(self, name, None)

        temp_dir = getattr(
            self,
            "_embedding_temp_dir",
            None,
        )

        if temp_dir is not None:

            temp_dir.cleanup()

            self._embedding_temp_dir = None