import tempfile
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated
from uuid import UUID

import psycopg
from fastapi import Depends, FastAPI, HTTPException, Request, UploadFile
from fastapi.responses import JSONResponse

from app.dependencies import Pipeline, close_store, get_pipeline, get_store
from app.rag.embed import MODEL_NAME
from app.rag.extract import UnreadablePdfError
from app.rag.generate import generate_answer
from app.rag.pipeline import DEFAULT_CHUNK_SIZE, DEFAULT_OVERLAP
from app.schemas import AskRequest, AskResponse, UploadResponse
from app.store import DocumentStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncGenerator[None]:
    """Code before `yield` runs at server start, code after it at shutdown."""
    yield
    close_store()


app = FastAPI(title="DocuRAG", version="0.1.0", lifespan=lifespan)

StoreDep = Annotated[DocumentStore, Depends(get_store)]
PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


@app.exception_handler(psycopg.OperationalError)
def database_unavailable(request: Request, error: psycopg.OperationalError):
    """Turn "cannot reach the database" into a clear 503 instead of a 500."""
    return JSONResponse(status_code=503, content={"detail": "Database is unavailable."})


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/documents", response_model=UploadResponse, status_code=201)
def upload_document(
    file: UploadFile, store: StoreDep, pipeline: PipelineDep
) -> UploadResponse:
    filename = file.filename or "document.pdf"

    # Read one byte more than the limit, so we can tell "too big" from "just fits".
    data = file.file.read(MAX_UPLOAD_BYTES + 1)
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (limit 20 MB).")
    if not data.startswith(b"%PDF-"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder) / "upload.pdf"
        path.write_bytes(data)
        try:
            records = pipeline.build_records(str(path))
        except UnreadablePdfError as error:  # anything else is our fault: a 500
            raise HTTPException(
                status_code=400, detail="Could not read the PDF. Is it damaged?"
            ) from error

    if not records:
        raise HTTPException(
            status_code=422,
            detail="No readable text found (is it a scanned PDF?).",
        )

    document_id = store.add(
        filename,
        records,
        embedding_model=MODEL_NAME,
        chunk_size=DEFAULT_CHUNK_SIZE,
        chunk_overlap=DEFAULT_OVERLAP,
    )
    return UploadResponse(
        document_id=document_id, filename=filename, chunks=len(records)
    )


@app.post("/documents/{document_id}/ask", response_model=AskResponse)
def ask(
    document_id: UUID,
    request: AskRequest,
    store: StoreDep,
    pipeline: PipelineDep,
) -> AskResponse:
    if store.get(str(document_id)) is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    vector = pipeline.embed_question(request.question)
    results = store.search(str(document_id), vector, request.k)
    try:
        reply = generate_answer(request.question, results, pipeline.ask_llm)
    except RuntimeError as error:
        raise HTTPException(
            status_code=502, detail=f"The language model call failed: {error}"
        ) from error
    return AskResponse(**reply)
