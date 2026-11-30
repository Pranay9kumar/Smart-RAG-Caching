from fastapi import APIRouter
from starlette.concurrency import run_in_threadpool

from app.services.semantic_cache import get_cache_stats

router = APIRouter()


@router.get("/api/cache/stats")
async def cache_stats() -> dict[str, int | float | bool]:
    return await run_in_threadpool(get_cache_stats)