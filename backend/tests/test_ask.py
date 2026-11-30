import os
import unittest
from unittest.mock import MagicMock, patch

import numpy as np
from fastapi import HTTPException
from pydantic import ValidationError

from app.routes.ask import AskRequest, ask_question
from app.services.faiss_service import SearchResult
from app.services.gemini_service import (
    NOT_AVAILABLE_ANSWER,
    GeminiServiceError,
    generate_answer,
)


SAMPLE_RESULT: SearchResult = {
    "chunk_id": "chunk-123",
    "text": "Machine learning is a type of artificial intelligence.",
    "source_filename": "notes.pdf",
    "page_numbers": [2],
    "similarity_score": 0.82,
}


class FakeVectorStore:
    total_vectors = 1
    collection_id = "test-collection"

    def __init__(self, results: list[SearchResult]) -> None:
        self.results = results

    def search(self, query_vector: np.ndarray, top_k: int) -> list[SearchResult]:
        return self.results[:top_k]


class AskEndpointTests(unittest.IsolatedAsyncioTestCase):
    @patch("app.routes.ask.generate_answer", return_value="Machine learning is AI.")
    @patch("app.routes.ask.embed_texts", return_value=np.array([[1.0]], dtype=np.float32))
    async def test_answer_and_sources_use_retrieved_document(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        with (
            patch("app.routes.ask.vector_store", FakeVectorStore([SAMPLE_RESULT])),
            patch(
                "app.routes.ask.semantic_cache.find_cached_answer",
                return_value=(None, None, True),
            ),
            patch(
                "app.routes.ask.semantic_cache.store_cached_answer", return_value=True
            ) as store_mock,
        ):
            response = await ask_question(AskRequest(question="What is machine learning?"))

        self.assertEqual(response["answer"], "Machine learning is AI.")
        self.assertEqual(
            response["sources"],
            [{
                "filename": "notes.pdf",
                "page_numbers": [2],
                "chunk_id": "chunk-123",
                "similarity_score": 0.82,
            }],
        )
        self.assertFalse(response["cache_hit"])
        self.assertIsNone(response["similarity_score"])
        embed_mock.assert_called_once_with(["What is machine learning?"])
        generate_mock.assert_called_once_with("What is machine learning?", [SAMPLE_RESULT])
        store_mock.assert_called_once_with(
            "What is machine learning?",
            embed_mock.return_value[0],
            "Machine learning is AI.",
            response["sources"],
            "test-collection",
        )

    @patch("app.routes.ask.generate_answer")
    @patch("app.routes.ask.embed_texts", return_value=np.array([[1.0]], dtype=np.float32))
    async def test_cache_hit_returns_saved_answer_without_calling_gemini(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        cached_answer = {
            "answer": "Cached machine-learning answer.",
            "sources": [{
                "filename": "notes.pdf",
                "page_numbers": [2],
                "chunk_id": "chunk-123",
                "similarity_score": 0.82,
            }],
        }
        with (
            patch("app.routes.ask.vector_store", FakeVectorStore([SAMPLE_RESULT])),
            patch(
                "app.routes.ask.semantic_cache.find_cached_answer",
                return_value=(cached_answer, 0.97, True),
            ),
        ):
            response = await ask_question(AskRequest(question="What is machine learning?"))

        self.assertEqual(response["answer"], "Cached machine-learning answer.")
        self.assertEqual(response["sources"], cached_answer["sources"])
        self.assertTrue(response["cache_hit"])
        self.assertEqual(response["similarity_score"], 0.97)
        generate_mock.assert_not_called()
        embed_mock.assert_called_once()

    @patch("app.routes.ask.generate_answer", return_value="Fresh answer.")
    @patch("app.routes.ask.embed_texts", return_value=np.array([[1.0]], dtype=np.float32))
    async def test_redis_failure_falls_back_to_gemini(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        with (
            patch("app.routes.ask.vector_store", FakeVectorStore([SAMPLE_RESULT])),
            patch(
                "app.routes.ask.semantic_cache.find_cached_answer",
                return_value=(None, None, False),
            ),
            patch("app.routes.ask.semantic_cache.store_cached_answer", return_value=False),
        ):
            response = await ask_question(AskRequest(question="What is machine learning?"))

        self.assertEqual(response["answer"], "Fresh answer.")
        self.assertFalse(response["cache_hit"])
        self.assertIsNone(response["similarity_score"])
        generate_mock.assert_called_once()

    @patch("app.routes.ask.generate_answer", return_value="Machine learning is AI.")
    @patch("app.routes.ask.embed_texts", return_value=np.array([[1.0]], dtype=np.float32))
    async def test_reworded_question_uses_same_retrieval_workflow(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        question = "How can computers learn from examples?"
        with (
            patch("app.routes.ask.vector_store", FakeVectorStore([SAMPLE_RESULT])),
            patch(
                "app.routes.ask.semantic_cache.find_cached_answer",
                return_value=(None, None, True),
            ),
            patch("app.routes.ask.semantic_cache.store_cached_answer", return_value=True),
        ):
            response = await ask_question(AskRequest(question=question))

        self.assertEqual(response["question"], question)
        self.assertEqual(response["sources"][0]["chunk_id"], "chunk-123")
        embed_mock.assert_called_once_with([question])
        generate_mock.assert_called_once_with(question, [SAMPLE_RESULT])

    @patch("app.routes.ask.generate_answer")
    @patch("app.routes.ask.embed_texts")
    async def test_no_uploaded_documents_skips_embedding_and_gemini(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        empty_store = FakeVectorStore([])
        empty_store.total_vectors = 0
        with patch("app.routes.ask.vector_store", empty_store):
            response = await ask_question(AskRequest(question="What is this PDF about?"))

        self.assertEqual(response["sources"], [])
        self.assertIn("not available", response["answer"])
        embed_mock.assert_not_called()
        generate_mock.assert_not_called()

    @patch("app.routes.ask.generate_answer")
    @patch("app.routes.ask.embed_texts", return_value=np.array([[1.0]], dtype=np.float32))
    async def test_no_retrieved_matches_skips_gemini(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        with patch("app.routes.ask.vector_store", FakeVectorStore([])):
            response = await ask_question(AskRequest(question="A question with no matches"))

        self.assertEqual(response["sources"], [])
        self.assertIn("not available", response["answer"])
        generate_mock.assert_not_called()

    def test_empty_question_is_rejected(self) -> None:
        with self.assertRaises(ValidationError):
            AskRequest(question="  ")

    @patch("app.routes.ask.generate_answer", side_effect=GeminiServiceError("Gemini failed."))
    @patch("app.routes.ask.embed_texts", return_value=np.array([[1.0]], dtype=np.float32))
    async def test_gemini_failure_returns_service_unavailable(
        self, embed_mock: MagicMock, generate_mock: MagicMock
    ) -> None:
        with (
            patch("app.routes.ask.vector_store", FakeVectorStore([SAMPLE_RESULT])),
            patch(
                "app.routes.ask.semantic_cache.find_cached_answer",
                return_value=(None, None, True),
            ),
        ):
            with self.assertRaises(HTTPException) as raised_error:
                await ask_question(AskRequest(question="What is machine learning?"))

        self.assertEqual(raised_error.exception.status_code, 503)


class GeminiServiceTests(unittest.TestCase):
    @patch("app.services.gemini_service.load_dotenv")
    @patch("app.services.gemini_service.genai.Client")
    def test_prompt_contains_only_question_and_retrieved_chunks(
        self, client_class: MagicMock, load_dotenv_mock: MagicMock
    ) -> None:
        client = client_class.return_value
        client.models.generate_content.return_value.text = "Machine learning is AI."
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            answer = generate_answer("What is machine learning?", [SAMPLE_RESULT])

        self.assertEqual(answer, "Machine learning is AI.")
        client_class.assert_called_once()
        client_arguments = client_class.call_args.kwargs
        self.assertEqual(client_arguments["api_key"], "test-key")
        self.assertEqual(client_arguments["http_options"].timeout, 30000)
        call = client.models.generate_content.call_args.kwargs
        self.assertEqual(call["model"], "gemini-3.8-flash")
        self.assertIn("What is machine learning?", call["contents"])
        self.assertIn(SAMPLE_RESULT["text"], call["contents"])
        self.assertIn(NOT_AVAILABLE_ANSWER, call["contents"])
        self.assertNotIn("other document", call["contents"])
        self.assertTrue(str(load_dotenv_mock.call_args.kwargs["dotenv_path"]).endswith("backend\\.env"))

    @patch("app.services.gemini_service.load_dotenv")
    def test_missing_api_key_is_reported_without_calling_gemini(
        self, load_dotenv_mock: MagicMock
    ) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(GeminiServiceError):
                generate_answer("Question?", [SAMPLE_RESULT])

    @patch("app.services.gemini_service.load_dotenv")
    @patch("app.services.gemini_service.genai.Client")
    def test_gemini_api_errors_are_sanitized(
        self, client_class: MagicMock, load_dotenv_mock: MagicMock
    ) -> None:
        client_class.return_value.models.generate_content.side_effect = RuntimeError("network error")
        with patch.dict(os.environ, {"GEMINI_API_KEY": "test-key"}):
            with self.assertRaisesRegex(GeminiServiceError, "Gemini could not generate"):
                generate_answer("Question?", [SAMPLE_RESULT])


if __name__ == "__main__":
    unittest.main()