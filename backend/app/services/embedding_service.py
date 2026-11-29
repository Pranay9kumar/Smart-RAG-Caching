from __future__ import annotations

import os
import threading
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from sentence_transformers import SentenceTransformer

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"
EMBEDDING_DIMENSION = 384
EMBEDDING_BATCH_SIZE = 16

_model: SentenceTransformer | None = None
_model_lock = threading.Lock()


class EmbeddingServiceError(RuntimeError):
    """Raised when the embedding model cannot be loaded or used."""


def _get_model() -> SentenceTransformer:
    global _model

    if _model is None:
        with _model_lock:
            if _model is None:
                try:
                    import torch
                    from sentence_transformers import SentenceTransformer

                    torch.set_num_threads(min(2, os.cpu_count() or 1))
                    _model = SentenceTransformer(MODEL_NAME, device="cpu")
                except Exception as error:
                    raise EmbeddingServiceError(
                        "The embedding model could not be loaded. Check model download access."
                    ) from error

    return _model


def embed_texts(texts: list[str]) -> np.ndarray:
    if not texts:
        return np.empty((0, EMBEDDING_DIMENSION), dtype=np.float32)
    if any(not text.strip() for text in texts):
        raise ValueError("Text to embed cannot be empty.")

    try:
        vectors = _get_model().encode(
            texts,
            batch_size=EMBEDDING_BATCH_SIZE,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    except EmbeddingServiceError:
        raise
    except Exception as error:
        raise EmbeddingServiceError("The embedding model could not encode the text.") from error

    vectors = np.asarray(vectors, dtype=np.float32)
    if vectors.ndim == 1:
        vectors = vectors.reshape(1, -1)
    if vectors.shape != (len(texts), EMBEDDING_DIMENSION):
        raise EmbeddingServiceError("The embedding model returned an unexpected vector shape.")
    return vectors