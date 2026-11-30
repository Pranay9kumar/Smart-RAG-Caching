import json
import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
import redis

from app.services import semantic_cache
from app.services.gemini_service import NOT_AVAILABLE_ANSWER
from app.services.faiss_service import SearchResult


CURRENT_RESULT: SearchResult = {
    "chunk_id": "chunk-current",
    "text": "The document describes the current topic.",
    "source_filename": "current.pdf",
    "page_numbers": [3],
    "similarity_score": 0.91,
}


def make_cache_entry(
    *,
    collection_id: str = "collection-1",
    chunk_id: str = "chunk-current",
    embedding: list[float] | None = None,
) -> str:
    return json.dumps(
        {
            "question": "What is the current topic?",
            "question_embedding": embedding or [1.0, 0.0],
            "answer": "The document describes the current topic.",
            "sources": [{
                "filename": "current.pdf",
                "page_numbers": [3],
                "chunk_id": chunk_id,
                "similarity_score": 0.91,
            }],
            "collection_id": collection_id,
        }
    )


class SemanticCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = MagicMock()
        self.client.smembers.return_value = {"entry-1"}
        self.client.mget.return_value = [make_cache_entry()]

    def lookup(
        self,
        question_vector: list[float],
        *,
        collection_id: str = "collection-1",
        results: list[SearchResult] | None = None,
    ) -> tuple[dict[str, object] | None, float | None, bool]:
        with patch.dict(os.environ, {"CACHE_SIMILARITY_THRESHOLD": "0.90"}):
            return semantic_cache.find_cached_answer(
                np.asarray(question_vector, dtype=np.float32),
                collection_id,
                results or [CURRENT_RESULT],
                redis_client=self.client,
            )

    def test_similar_question_hits_when_collection_and_sources_match(self) -> None:
        cached_answer, score, available = self.lookup([0.995, 0.1])

        self.assertTrue(available)
        self.assertIsNotNone(cached_answer)
        self.assertGreaterEqual(score or 0, 0.90)

    def test_different_question_is_a_miss(self) -> None:
        cached_answer, score, available = self.lookup([0.0, 1.0])

        self.assertTrue(available)
        self.assertIsNone(cached_answer)
        self.assertIsNone(score)

    def test_different_collection_cannot_reuse_entry(self) -> None:
        cached_answer, score, available = self.lookup([1.0, 0.0], collection_id="collection-2")

        self.assertTrue(available)
        self.assertIsNone(cached_answer)
        self.assertIsNone(score)

    def test_different_source_chunks_cannot_reuse_entry(self) -> None:
        other_result = {**CURRENT_RESULT, "chunk_id": "different-chunk"}

        cached_answer, score, available = self.lookup([1.0, 0.0], results=[other_result])

        self.assertTrue(available)
        self.assertIsNone(cached_answer)
        self.assertIsNone(score)

    def test_expired_entry_is_removed_and_not_reused(self) -> None:
        self.client.mget.return_value = [None]

        cached_answer, score, available = self.lookup([1.0, 0.0])

        self.assertTrue(available)
        self.assertIsNone(cached_answer)
        self.assertIsNone(score)
        self.client.srem.assert_called_once_with("smart-rag:cache:collection-1:entries", "entry-1")

    def test_redis_connection_failure_reports_unavailable(self) -> None:
        self.client.smembers.side_effect = redis.ConnectionError("connection refused")

        cached_answer, score, available = self.lookup([1.0, 0.0])

        self.assertFalse(available)
        self.assertIsNone(cached_answer)
        self.assertIsNone(score)

    def test_store_sets_expiration_and_collection_metadata(self) -> None:
        with patch.dict(os.environ, {"CACHE_TTL_SECONDS": "3600"}):
            saved = semantic_cache.store_cached_answer(
                "What is the current topic?",
                np.array([1.0, 0.0], dtype=np.float32),
                "The answer.",
                [{"chunk_id": "chunk-current"}],
                "collection-1",
                redis_client=self.client,
            )

        self.assertTrue(saved)
        entry_key = self.client.set.call_args.args[0]
        entry = json.loads(self.client.set.call_args.args[1])
        self.assertEqual(self.client.set.call_args.kwargs["ex"], 3600)
        self.assertEqual(entry["collection_id"], "collection-1")
        self.assertEqual(entry["question_embedding"], [1.0, 0.0])
        self.client.sadd.assert_called_once()
        self.client.expire.assert_called_once_with(
            "smart-rag:cache:collection-1:entries", 3600
        )
        self.assertIn("smart-rag:cache:collection-1:entry:", entry_key)

    def test_unsupported_answer_is_not_stored(self) -> None:
        saved = semantic_cache.store_cached_answer(
            "Question?",
            np.array([1.0, 0.0], dtype=np.float32),
            NOT_AVAILABLE_ANSWER,
            [{"chunk_id": "chunk-current"}],
            "collection-1",
            redis_client=self.client,
        )

        self.assertFalse(saved)
        self.client.set.assert_not_called()

    def test_unavailable_answer_without_final_period_is_not_stored(self) -> None:
        saved = semantic_cache.store_cached_answer(
            "Question?",
            np.array([1.0, 0.0], dtype=np.float32),
            "The information is not available in the uploaded documents",
            [{"chunk_id": "chunk-current"}],
            "collection-1",
            redis_client=self.client,
        )

        self.assertFalse(saved)
        self.client.set.assert_not_called()

    def test_statistics_return_counts_hit_rate_and_redis_status(self) -> None:
        with (
            patch.object(semantic_cache, "_stats", {
                "cache_hits": 2,
                "cache_misses": 2,
                "gemini_calls_made": 2,
            }),
            patch.object(semantic_cache, "is_redis_available", return_value=True),
        ):
            stats = semantic_cache.get_cache_stats()

        self.assertEqual(stats["cache_hits"], 2)
        self.assertEqual(stats["cache_misses"], 2)
        self.assertEqual(stats["gemini_calls_made"], 2)
        self.assertEqual(stats["cache_hit_rate"], 0.5)
        self.assertTrue(stats["redis_connected"])


if __name__ == "__main__":
    unittest.main()