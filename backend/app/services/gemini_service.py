import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai
from google.genai import types

from app.services.faiss_service import SearchResult

DEFAULT_MODEL_NAME = "gemini-3.8-flash"
DEFAULT_TIMEOUT_SECONDS = 30
NOT_AVAILABLE_ANSWER = "The information is not available in the uploaded documents."
BACKEND_ENV_PATH = Path(__file__).resolve().parents[2] / ".env"


class GeminiServiceError(RuntimeError):
    """Raised when Gemini cannot be configured or return an answer."""


def is_unavailable_answer(answer: str) -> bool:
    unavailable_text = NOT_AVAILABLE_ANSWER.rstrip(".").casefold()
    return unavailable_text in answer.casefold()


def generate_answer(question: str, chunks: list[SearchResult]) -> str:
    load_dotenv(dotenv_path=BACKEND_ENV_PATH)
    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise GeminiServiceError("GEMINI_API_KEY is not configured in backend/.env.")

    model_name = os.getenv("GEMINI_MODEL", DEFAULT_MODEL_NAME).strip()
    if not model_name:
        model_name = DEFAULT_MODEL_NAME

    try:
        timeout_seconds = float(os.getenv("GEMINI_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
    except ValueError:
        timeout_seconds = float(DEFAULT_TIMEOUT_SECONDS)
    if timeout_seconds <= 0:
        timeout_seconds = float(DEFAULT_TIMEOUT_SECONDS)

    excerpts = "\n\n".join(
        f"Source: {chunk['source_filename']}, pages {chunk['page_numbers']}\n{chunk['text']}"
        for chunk in chunks
    )
    prompt = (
        "Answer the question using only the document excerpts below. "
        f"If they do not contain the answer, reply exactly: {NOT_AVAILABLE_ANSWER}\n\n"
        f"Question: {question}\n\nDocument excerpts:\n{excerpts}"
    )

    try:
        http_options = types.HttpOptions(timeout=timeout_seconds * 1000)
        client = genai.Client(api_key=api_key, http_options=http_options)
        response = client.models.generate_content(model=model_name, contents=prompt)
    except TimeoutError:
        raise GeminiServiceError("Gemini request timed out. Check connectivity and try again.")
    except Exception as error:
        error_name = type(error).__name__.lower()
        if "unauth" in error_name or "api key" in str(error).lower():
            raise GeminiServiceError("Gemini authentication failed. Check GEMINI_API_KEY.") from error
        if "timeout" in error_name or "timed out" in str(error).lower():
            raise GeminiServiceError("Gemini request timed out. Check connectivity and try again.") from error
        raise GeminiServiceError("Gemini could not generate an answer.") from error

    answer = response.text
    if not answer or not answer.strip():
        raise GeminiServiceError("Gemini returned an empty answer.")
    return answer.strip()