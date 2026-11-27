from io import BytesIO
from typing import TypedDict

from pypdf import PdfReader


class ExtractedPage(TypedDict):
    page_number: int
    content: str


class PDFExtraction(TypedDict):
    total_pages: int
    extracted_text: str
    pages: list[ExtractedPage]
    extraction_status: str


class InvalidPDFError(ValueError):
    """Raised when uploaded bytes cannot be read as a PDF."""


def extract_pdf_content(pdf_bytes: bytes) -> PDFExtraction:
    try:
        reader = PdfReader(BytesIO(pdf_bytes), strict=False)
        if reader.is_encrypted:
            raise InvalidPDFError("Encrypted PDFs are not supported.")

        pages: list[ExtractedPage] = []
        page_texts = []
        for page_number, page in enumerate(reader.pages, start=1):
            text = page.extract_text() or ""
            pages.append({"page_number": page_number, "content": text})
            page_texts.append(text)
    except InvalidPDFError:
        raise
    except Exception as error:
        raise InvalidPDFError("The uploaded file is not a valid or readable PDF.") from error

    extracted_text = "\n\n".join(page_texts)
    return {
        "total_pages": len(pages),
        "extracted_text": extracted_text,
        "pages": pages,
        "extraction_status": "success" if extracted_text.strip() else "no_text",
    }