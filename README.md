# Smart RAG with Semantic Caching

## Overview

Smart RAG is a document-based question-answering backend built with Python and FastAPI. It extracts text from uploaded PDF files, creates text chunks, retrieves relevant passages, and can generate answers with Gemini. Redis stores previously generated answers as a semantic cache.

## Problem Statement

Traditional RAG systems retrieve relevant document passages before generating an answer, but repeated or similarly worded questions can trigger Gemini again. This project combines RAG with semantic caching so repeated questions may reuse a previously generated answer.

## Technologies

- Python 3.11
- FastAPI and Uvicorn
- `pypdf` for PDF text extraction
- Sentence Transformers with `all-MiniLM-L6-v2` for embeddings
- FAISS for in-memory vector similarity search
- Google `google-genai` SDK for Gemini answer generation
- Redis-compatible storage, including Memurai on Windows
- `redis-py` for the Redis client
- Swagger UI for API testing

## Architecture

```text
PDF Upload
   |
   v
Text Extraction -> Text Chunks -> Chunk Embeddings -> FAISS
                                                        |
Question -> Question Embedding -------------------------|
                                                        v
                                           Relevant Chunk Search
                                                        |
                                             Redis Cache Check
                                               |             |
                                          Cache hit      Cache miss
                                               |             |
                                            Return       Gemini
                                                            |
                                                     Redis Cache Store
                                                            |
                                                       Final Answer
```

## Complete Request Flow

### PDF upload

1. The client uploads a PDF to `POST /api/documents/upload`.
2. FastAPI validates the extension and file size.
3. `pypdf` extracts text page by page.
4. The chunking service creates 500-word chunks with 50-word overlap by default.
5. Sentence Transformers converts chunks to 384-dimensional normalized vectors.
6. FAISS stores the vectors and keeps matching metadata separately.

### Ask a question

1. `/api/ask` validates the question and `top_k` value.
2. The question is converted to a normalized embedding.
3. FAISS returns the most relevant chunks.
4. Redis is searched for a similar question in the same document collection.
5. A cache hit is accepted only when similarity is high enough, source chunk IDs overlap, and the collection matches.
6. On a cache miss, Gemini receives only the retrieved chunks and the question.
7. Gemini is instructed to answer only from those excerpts.
8. If content is unavailable, the API returns a standard unavailable message.
9. Successful answers are stored in Redis with a 24-hour TTL.

## Folder Structure

```text
backend/
  app/
    main.py
    routes/
      ask.py
      cache.py
      documents.py
      search.py
      system.py
    services/
      embedding_service.py
      faiss_service.py
      gemini_service.py
      pdf_processing.py
      semantic_cache.py
      text_chunking.py
  tests/
  .env.example
  requirements.txt
venv/
.env
.gitignore
README.md
```

## Installation

Requirements:

- Windows 11
- Python 3.11
- Memurai or another Redis-compatible server
- Internet access for the first Sentence Transformer model download and Gemini use

Create the virtual environment and install dependencies:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install -r backend\requirements.txt
```

## Configuration

Create the real environment file without adding it to Git:

```powershell
Copy-Item backend\.env.example backend\.env
```

Environment variables:

```text
PROJECT_NAME=Smart RAG with Semantic Caching
APP_STAGE=backend-foundation
FRONTEND_ORIGIN=http://localhost:5173
GEMINI_API_KEY=your_gemini_api_key_here
REDIS_URL=redis://localhost:6379/0
CACHE_SIMILARITY_THRESHOLD=0.90
CACHE_TTL_SECONDS=86400
```

Replace `GEMINI_API_KEY` with a real key locally. Never commit `backend/.env`.

Redis-compatible server:

- Memurai is currently the verified Windows-compatible option in this project.
- It should listen on `127.0.0.1:6379`.
- Verify it with:

```powershell
.\venv\Scripts\python.exe -c "import redis; r=redis.Redis.from_url('redis://127.0.0.1:6379/0'); print(r.ping())"
```

## Run the Backend

```powershell
.\venv\Scripts\python.exe -m uvicorn app.main:app --app-dir backend --host 127.0.0.1 --port 8000
```

Open:

- Backend: `http://127.0.0.1:8000`
- Swagger UI: `http://127.0.0.1:8000/docs`

## API Endpoints

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Welcome message |
| GET | `/health` | Health check |
| GET | `/api/status` | Project name and stage |
| POST | `/api/documents/upload` | Upload and index a PDF |
| POST | `/api/search` | Search chunks with FAISS only |
| POST | `/api/ask` | Retrieve chunks and generate an answer |
| GET | `/api/cache/stats` | Return cache counters |

### Upload example

In Swagger UI:

1. Open `POST /api/documents/upload`.
2. Set `chunk_size` and `chunk_overlap`, or use defaults.
3. Choose a PDF.
4. Execute.

### Ask example

Request:

```json
{
  "question": "What is machine learning?",
  "top_k": 3
}
```

Response shape:

```json
{
  "question": "What is machine learning?",
  "answer": "The answer based on uploaded document content.",
  "sources": [
    {
      "filename": "notes.pdf",
      "page_numbers": [2],
      "chunk_id": "chunk-123",
      "similarity_score": 0.82
    }
  ],
  "cache_hit": false,
  "similarity_score": null
}
```

On a cache hit:

```json
{
  "cache_hit": true,
  "similarity_score": 0.97
}
```

## Semantic Cache

A cache entry stores:

- Question text
- Question embedding
- Generated answer
- Source metadata
- Document collection ID

Cosine similarity is calculated in Python. Redis stores the entries and expirations.

A cache hit requires:

- Similarity at or above `CACHE_SIMILARITY_THRESHOLD`.
- The entry belongs to the current document collection.
- At least one cached source chunk matches the current retrieved chunk IDs.
- The answer is non-empty and is not an unsupported-document answer.

### Cache statistics

`GET /api/cache/stats` returns:

- `cache_hits`
- `cache_misses`
- `gemini_calls_made`
- `cache_hit_rate`
- `redis_connected`

Statistics reset when the backend restarts.

## Tests

Run the complete test suite:

```powershell
Push-Location backend
.\..\venv\Scripts\python.exe -m unittest discover -s tests -v
Pop-Location
```

Tests include chunking, FAISS metadata alignment, Redis cache safeguards, Gemini service mocking, endpoint behavior, and existing retrieval behavior.

## Known Limitations

- The FAISS index and uploaded documents remain in memory only.
- Cache statistics reset on backend restart.
- Uploaded PDF storage is not implemented.
- Gemini needs a valid key and available quota.
- The exact live Gemini result was not verified in the current audit because the provider call did not return within a two-minute timeout.
- Redis entries can become unavailable between application restarts if Memurai data is not persisted or if collection IDs change.
- A 0.90 threshold is a starting point and may need tuning.
- Chunk source metadata represents which extracted pages contributed to a chunk.

## Normal RAG vs RAG with Semantic Caching

Normal RAG always retrieves chunks and calls the generation model for a new answer.

RAG with semantic caching first checks whether a sufficiently similar question was already answered for the same document collection and current source chunks. It can skip the Gemini call on a valid cache hit.

## Interview Questions

1. What is RAG?  
   Retrieval-Augmented Generation retrieves document passages before a language model generates an answer.

2. Why use embeddings?  
   They represent meaning numerically so similar text can be found even when exact words differ.

3. What does FAISS do?  
   It stores vectors and quickly finds nearest vectors for similarity search.

4. Why normalize embeddings?  
   Normalized vectors allow inner product to represent cosine similarity.

5. How is chunk overlap useful?  
   It prevents information at a chunk boundary from being lost.

6. How does Redis store these entries?  
   It stores JSON entries and a collection-specific set of entry IDs, with per-entry and set TTLs.

7. How is cache similarity measured?  
   The dot product of normalized current and cached vectors is their cosine similarity.

8. Why use a collection ID?  
   It prevents an answer from one PDF collection being reused for a different collection.

9. Why check source chunk overlap?  
   It confirms that current retrieval supports the cached answer.

10. Why not cache unsupported answers?  
    An unavailable answer could later become relevant after documents change.

11. Why avoid storing the whole PDF in Gemini?  
    It limits cost and sends only the passages most relevant to the question.

12. How does the app handle Redis failure?  
    It returns a cache miss and continues to Gemini or reports a Gemini/embedding error if those services fail.

13. What is a cache miss?  
    No sufficiently similar and source-compatible entry was found.

14. Why is this cache initially in memory for statistics?  
    It keeps counters simple; the actual answer entries remain in Redis.

15. What are the largest limitations?  
    The FAISS and document state are process-local, cache state has no cross-process collection synchronization, and Gemini requires network credentials and quota.
