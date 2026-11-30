import logging

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.services.embedding_service import EmbeddingServiceError, embed_texts
from app.services.faiss_service import SearchResult, vector_store
from app.services.gemini_service import (
    NOT_AVAILABLE_ANSWER,
    GeminiServiceError,
    generate_answer,
    is_unavailable_answer,
)
from app.services import semantic_cache

router = APIRouter()
logger = logging.getLogger(__name__)


class AskRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, gt=0, le=50)

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        return question


def get_sources(results: list[SearchResult]) -> list[dict[str, object]]:
    return [
        {
            "filename": result["source_filename"],
            "page_numbers": result["page_numbers"],
            "chunk_id": result["chunk_id"],
            "similarity_score": result["similarity_score"],
        }
        for result in results
    ]


@router.post("/api/ask")
async def ask_question(request: AskRequest) -> dict[str, object]:
    if vector_store.total_vectors == 0:
        return {
            "question": request.question,
            "answer": NOT_AVAILABLE_ANSWER,
            "sources": [],
            "cache_hit": False,
            "similarity_score": None,
        }

    try:
        query_vectors = await run_in_threadpool(embed_texts, [request.question])
        results = await run_in_threadpool(vector_store.search, query_vectors[0], request.top_k)
    except EmbeddingServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    if not results:
        return {
            "question": request.question,
            "answer": NOT_AVAILABLE_ANSWER,
            "sources": [],
            "cache_hit": False,
            "similarity_score": None,
        }

    collection_id = vector_store.collection_id
    cached_answer, similarity_score, redis_available = await run_in_threadpool(
        semantic_cache.find_cached_answer,
        query_vectors[0],
        collection_id,
        results,
    )
    if cached_answer is not None:
        semantic_cache.record_cache_hit()
        return {
            "question": request.question,
            "answer": cached_answer["answer"],
            "sources": cached_answer["sources"],
            "cache_hit": True,
            "similarity_score": similarity_score,
        }

    semantic_cache.record_cache_miss()
    if not redis_available:
        logger.warning("Redis is unavailable; continuing without a semantic cache hit.")

    try:
        semantic_cache.record_gemini_call()
        answer = await run_in_threadpool(generate_answer, request.question, results)
    except GeminiServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    sources = get_sources(results)
    if not is_unavailable_answer(answer):
        stored = await run_in_threadpool(
            semantic_cache.store_cached_answer,
            request.question,
            query_vectors[0],
            answer,
            sources,
            collection_id,
        )
        if not stored:
            logger.warning("Redis could not store the generated answer in the semantic cache.")

    return {
        "question": request.question,
        "answer": answer,
        "sources": sources,
        "cache_hit": False,
        "similarity_score": None,
    }