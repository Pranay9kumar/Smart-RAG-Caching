import threading
from typing import TypedDict
from uuid import uuid4

import faiss
import numpy as np

from app.services.embedding_service import EMBEDDING_DIMENSION
from app.services.text_chunking import TextChunk

MINIMUM_SIMILARITY_SCORE = 0.35


class SearchResult(TypedDict):
    chunk_id: str
    text: str
    source_filename: str
    page_numbers: list[int]
    similarity_score: float


class FaissVectorStore:
    def __init__(
        self,
        dimension: int = EMBEDDING_DIMENSION,
        minimum_similarity_score: float = MINIMUM_SIMILARITY_SCORE,
    ) -> None:
        self._index = faiss.IndexFlatIP(dimension)
        self._metadata: list[TextChunk] = []
        self._minimum_similarity_score = minimum_similarity_score
        self._collection_id = str(uuid4())
        self._lock = threading.RLock()

    @property
    def total_vectors(self) -> int:
        with self._lock:
            return self._index.ntotal

    @property
    def collection_id(self) -> str:
        with self._lock:
            return self._collection_id

    def add_chunks(self, chunks: list[TextChunk], vectors: np.ndarray) -> None:
        if not chunks:
            return

        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.shape != (len(chunks), self._index.d):
            raise ValueError("Each chunk must have one vector of the configured dimension.")

        vectors = vectors.copy()
        faiss.normalize_L2(vectors)
        metadata = [
            {**chunk, "page_numbers": list(chunk["page_numbers"])}
            for chunk in chunks
        ]

        with self._lock:
            self._index.add(vectors)
            self._metadata.extend(metadata)
            self._collection_id = str(uuid4())

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> list[SearchResult]:
        if top_k <= 0:
            raise ValueError("top_k must be greater than zero.")

        query_vector = np.asarray(query_vector, dtype=np.float32).reshape(1, -1).copy()
        if query_vector.shape[1] != self._index.d:
            raise ValueError("The query vector has an unexpected dimension.")
        faiss.normalize_L2(query_vector)

        with self._lock:
            if self._index.ntotal == 0:
                return []
            scores, positions = self._index.search(query_vector, min(top_k, self._index.ntotal))
            results: list[SearchResult] = []
            for score, position in zip(scores[0], positions[0]):
                if position < 0 or float(score) < self._minimum_similarity_score:
                    continue

                chunk = self._metadata[int(position)]
                results.append(
                    {
                        **chunk,
                        "page_numbers": list(chunk["page_numbers"]),
                        "similarity_score": float(score),
                    }
                )
            return results


vector_store = FaissVectorStore()