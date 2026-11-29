from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, field_validator
from starlette.concurrency import run_in_threadpool

from app.services.embedding_service import EmbeddingServiceError, embed_texts
from app.services.faiss_service import vector_store

router = APIRouter()


class SearchRequest(BaseModel):
    question: str
    top_k: int = Field(default=3, gt=0, le=50)

    @field_validator("question")
    @classmethod
    def question_must_not_be_empty(cls, question: str) -> str:
        question = question.strip()
        if not question:
            raise ValueError("Question cannot be empty.")
        return question


@router.post("/api/search")
async def search_documents(request: SearchRequest) -> dict[str, object]:
    if vector_store.total_vectors == 0:
        return {"question": request.question, "total_results": 0, "results": []}

    try:
        query_vectors = await run_in_threadpool(embed_texts, [request.question])
        results = await run_in_threadpool(
            vector_store.search,
            query_vectors[0],
            request.top_k,
        )
    except EmbeddingServiceError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    return {
        "question": request.question,
        "total_results": len(results),
        "results": results,
    }