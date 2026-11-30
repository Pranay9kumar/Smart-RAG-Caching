import json
import os
import threading
from pathlib import Path
from uuid import uuid4

import numpy as np
import redis
from dotenv import load_dotenv

from app.services.faiss_service import SearchResult
from app.services.gemini_service import is_unavailable_answer

BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"
DEFAULT_REDIS_URL = "redis://localhost:6379/0"
DEFAULT_SIMILARITY_THRESHOLD = 0.90
DEFAULT_CACHE_TTL_SECONDS = 24 * 60 * 60
CACHE_KEY_PREFIX = "smart-rag:cache"

_redis_client: redis.Redis | None = None
_client_lock = threading.Lock()
_stats_lock = threading.Lock()
_stats: dict[str, int] = {"cache_hits": 0, "cache_misses": 0, "gemini_calls_made": 0}


def get_redis_client() -> redis.Redis:
    global _redis_client

    if _redis_client is None:
        with _client_lock:
            if _redis_client is None:
                load_dotenv(dotenv_path=BACKEND_ENV_PATH)
                redis_url = os.getenv("REDIS_URL", DEFAULT_REDIS_URL)
                _redis_client = redis.Redis.from_url(
                    redis_url,
                    decode_responses=True,
                    socket_connect_timeout=1,
                    socket_timeout=1,
                )
    return _redis_client


def get_similarity_threshold() -> float:
    load_dotenv(dotenv_path=BACKEND_ENV_PATH)
    try:
        threshold = float(os.getenv("CACHE_SIMILARITY_THRESHOLD", DEFAULT_SIMILARITY_THRESHOLD))
    except ValueError:
        return DEFAULT_SIMILARITY_THRESHOLD
    return threshold if 0.0 <= threshold <= 1.0 else DEFAULT_SIMILARITY_THRESHOLD


def get_cache_ttl_seconds() -> int:
    load_dotenv(dotenv_path=BACKEND_ENV_PATH)
    try:
        ttl_seconds = int(os.getenv("CACHE_TTL_SECONDS", DEFAULT_CACHE_TTL_SECONDS))
    except ValueError:
        return DEFAULT_CACHE_TTL_SECONDS
    return ttl_seconds if ttl_seconds > 0 else DEFAULT_CACHE_TTL_SECONDS


def _collection_keys(collection_id: str) -> tuple[str, str]:
    collection_key = f"{CACHE_KEY_PREFIX}:{collection_id}"
    return f"{collection_key}:entries", f"{collection_key}:entry:"


def find_cached_answer(
    question_embedding: np.ndarray,
    collection_id: str,
    current_results: list[SearchResult],
    redis_client: redis.Redis | None = None,
) -> tuple[dict[str, object] | None, float | None, bool]:
    try:
        client = redis_client or get_redis_client()
        index_key, entry_prefix = _collection_keys(collection_id)
        entry_ids = client.smembers(index_key)
        if not entry_ids:
            return None, None, True

        entry_ids = list(entry_ids)
        entries = client.mget([f"{entry_prefix}{entry_id}" for entry_id in entry_ids])
        expired_ids = [entry_id for entry_id, value in zip(entry_ids, entries) if value is None]
        if expired_ids:
            client.srem(index_key, *expired_ids)
    except (redis.RedisError, ValueError):
        return None, None, False

    retrieved_chunk_ids = {result["chunk_id"] for result in current_results}
    question_vector = np.asarray(question_embedding, dtype=np.float32).reshape(-1)
    question_norm = float(np.linalg.norm(question_vector))
    if question_norm == 0:
        return None, None, True

    best_entry = None
    best_score = None
    threshold = get_similarity_threshold()
    for serialized_entry in entries:
        if serialized_entry is None:
            continue
        try:
            entry = json.loads(serialized_entry)
            if entry.get("collection_id") != collection_id:
                continue
            if not entry.get("answer", "").strip() or not entry.get("sources"):
                continue
            cached_chunk_ids = {source.get("chunk_id") for source in entry.get("sources", [])}
            if not retrieved_chunk_ids.intersection(cached_chunk_ids):
                continue

            cached_vector = np.asarray(entry["question_embedding"], dtype=np.float32).reshape(-1)
            if cached_vector.shape != question_vector.shape:
                continue
            cached_norm = float(np.linalg.norm(cached_vector))
            if cached_norm == 0:
                continue

            score = float(np.dot(question_vector, cached_vector) / (question_norm * cached_norm))
            if score >= threshold and (best_score is None or score > best_score):
                best_entry = entry
                best_score = score
        except (KeyError, TypeError, ValueError, json.JSONDecodeError):
            continue

    return best_entry, best_score, True


def store_cached_answer(
    question: str,
    question_embedding: np.ndarray,
    answer: str,
    sources: list[dict[str, object]],
    collection_id: str,
    redis_client: redis.Redis | None = None,
) -> bool:
    if not answer.strip() or is_unavailable_answer(answer) or not sources:
        return False

    entry_id = str(uuid4())
    entry = {
        "question": question,
        "question_embedding": np.asarray(question_embedding, dtype=np.float32).reshape(-1).tolist(),
        "answer": answer,
        "sources": sources,
        "collection_id": collection_id,
    }
    try:
        client = redis_client or get_redis_client()
        index_key, entry_prefix = _collection_keys(collection_id)
        client.set(
            f"{entry_prefix}{entry_id}",
            json.dumps(entry),
            ex=get_cache_ttl_seconds(),
        )
        client.sadd(index_key, entry_id)
        client.expire(index_key, get_cache_ttl_seconds())
    except (redis.RedisError, ValueError, TypeError):
        return False
    return True


def record_cache_hit() -> None:
    with _stats_lock:
        _stats["cache_hits"] += 1


def record_cache_miss() -> None:
    with _stats_lock:
        _stats["cache_misses"] += 1


def record_gemini_call() -> None:
    with _stats_lock:
        _stats["gemini_calls_made"] += 1


def get_cache_stats() -> dict[str, int | float | bool]:
    with _stats_lock:
        stats: dict[str, int | float | bool] = dict(_stats)
    lookups = stats["cache_hits"] + stats["cache_misses"]
    stats["cache_hit_rate"] = stats["cache_hits"] / lookups if lookups else 0.0
    stats["redis_connected"] = is_redis_available()
    return stats


def is_redis_available(redis_client: redis.Redis | None = None) -> bool:
    try:
        return bool((redis_client or get_redis_client()).ping())
    except (redis.RedisError, ValueError):
        return False