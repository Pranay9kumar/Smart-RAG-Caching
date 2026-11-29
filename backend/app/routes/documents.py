from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from starlette.concurrency import run_in_threadpool

from app.services.embedding_service import EmbeddingServiceError, embed_texts
from app.services.faiss_service import vector_store
from app.services.pdf_processing import InvalidPDFError, extract_pdf_content
from app.services.text_chunking import create_text_chunks

router = APIRouter()
MAX_UPLOAD_SIZE = 10 * 1024 * 1024


@router.post("/api/documents/upload")
async def upload_document(
    file: UploadFile = File(...),
    chunk_size: int = Query(default=500, gt=0),
    chunk_overlap: int = Query(default=50, ge=0),
) -> dict[str, object]:
    try:
        if not file.filename or not file.filename.lower().endswith(".pdf"):
            raise HTTPException(status_code=415, detail="Only PDF files are accepted.")

        file_bytes = await file.read(MAX_UPLOAD_SIZE + 1)
        if not file_bytes:
            raise HTTPException(status_code=400, detail="The uploaded file is empty.")
        if len(file_bytes) > MAX_UPLOAD_SIZE:
            raise HTTPException(status_code=413, detail="The PDF must not exceed 10 MB.")

        try:
            extracted_content = extract_pdf_content(file_bytes)
        except InvalidPDFError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        try:
            chunks = create_text_chunks(
                extracted_content["pages"],
                file.filename,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        except ValueError as error:
            raise HTTPException(status_code=422, detail=str(error)) from error

        if chunks:
            try:
                vectors = await run_in_threadpool(
                    embed_texts,
                    [chunk["text"] for chunk in chunks],
                )
                await run_in_threadpool(vector_store.add_chunks, chunks, vectors)
            except EmbeddingServiceError as error:
                raise HTTPException(status_code=503, detail=str(error)) from error

        return {
            "filename": file.filename,
            **extracted_content,
            "total_chunks": len(chunks),
            "chunks": chunks,
        }
    finally:
        await file.close()