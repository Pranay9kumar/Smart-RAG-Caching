import os

from fastapi import APIRouter

router = APIRouter()


@router.get("/")
async def welcome() -> dict[str, str]:
    project_name = os.getenv("PROJECT_NAME", "Smart RAG with Semantic Caching")
    return {"message": f"Welcome to {project_name}!"}


@router.get("/health")
async def health() -> dict[str, str]:
    return {"status": "healthy"}


@router.get("/api/status")
async def status() -> dict[str, str]:
    return {
        "project": os.getenv("PROJECT_NAME", "Smart RAG with Semantic Caching"),
        "stage": os.getenv("APP_STAGE", "backend-foundation"),
    }