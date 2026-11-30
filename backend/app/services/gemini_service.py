import os
from pathlib import Path

from dotenv import load_dotenv
from google import genai

from app.services.faiss_service import SearchResult

MODEL_NAME = "gemini-2.5-flash"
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
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(model=MODEL_NAME, contents=prompt)
    except Exception as error:
        raise GeminiServiceError("Gemini could not generate an answer.") from error

    answer = response.text
    if not answer or not answer.strip():
        raise GeminiServiceError("Gemini returned an empty answer.")
    return answer.strip()