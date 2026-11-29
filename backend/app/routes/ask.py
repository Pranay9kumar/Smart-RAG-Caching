from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.services.embedding_service import EmbeddingServiceError, embed_texts
from app.services.faiss_service import SearchResult, vector_store
from app.services.gemini_service import (
    NOT_AVAILABLE_ANSWER,
    GeminiServiceError,
    generate_answer,
)

router = APIRouter()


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
        }

    try:
        answer = await run_in_threadpool(generate_answer, request.question, results)
    except GeminiServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "question": request.question,
        "answer": answer,
        "sources": get_sources(results),
    }