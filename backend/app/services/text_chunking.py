from typing import TypedDict
from uuid import uuid4

from app.services.pdf_processing import ExtractedPage


class TextChunk(TypedDict):
    chunk_id: str
    text: str
    source_filename: str
    page_numbers: list[int]


def create_text_chunks(
    pages: list[ExtractedPage],
    source_filename: str,
    chunk_size: int = 500,
    chunk_overlap: int = 50,
) -> list[TextChunk]:
    if chunk_size <= 0:
        raise ValueError("Chunk size must be greater than zero.")
    if chunk_overlap < 0 or chunk_overlap >= chunk_size:
        raise ValueError("Chunk overlap must be zero or more and smaller than chunk size.")

    words_with_pages = [
        (word, page["page_number"])
        for page in pages
        for word in page["content"].split()
    ]
    if not words_with_pages:
        return []

    chunks: list[TextChunk] = []
    step = chunk_size - chunk_overlap
    for start in range(0, len(words_with_pages), step):
        word_window = words_with_pages[start : start + chunk_size]
        if not word_window:
            continue

        chunk_text = " ".join(word for word, _ in word_window)
        page_numbers = list(dict.fromkeys(page_number for _, page_number in word_window))
        chunks.append(
            {
                "chunk_id": str(uuid4()),
                "text": chunk_text,
                "source_filename": source_filename,
                "page_numbers": page_numbers,
            }
        )

        if start + chunk_size >= len(words_with_pages):
            break

    return chunks