import tempfile
from pathlib import Path
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, UploadFile

from app.dependencies import Pipeline, get_pipeline, get_store
from app.rag.generate import generate_answer
from app.schemas import AskRequest, AskResponse, UploadResponse
from app.store import InMemoryStore

MAX_UPLOAD_BYTES = 20 * 1024 * 1024

app = FastAPI(title="DocuRAG", version="0.1.0")

StoreDep = Annotated[InMemoryStore, Depends(get_store)]
PipelineDep = Annotated[Pipeline, Depends(get_pipeline)]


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
        except Exception as error:  # damaged PDF, or a failure while indexing
            raise HTTPException(
                status_code=400, detail=f"Could not process the PDF: {error}"
            ) from error

    if not records:
        raise HTTPException(
            status_code=422,
            detail="No readable text found (is it a scanned PDF?).",
        )

    document_id = store.add(filename, records)
    return UploadResponse(
        document_id=document_id, filename=filename, chunks=len(records)
    )


@app.post("/documents/{document_id}/ask", response_model=AskResponse)
def ask(
    document_id: str,
    request: AskRequest,
    store: StoreDep,
    pipeline: PipelineDep,
) -> AskResponse:
    document = store.get(document_id)
    if document is None:
        raise HTTPException(status_code=404, detail="Document not found.")

    results = pipeline.search(request.question, document.records, request.k)
    try:
        reply = generate_answer(request.question, results, pipeline.ask_llm)
    except RuntimeError as error:
        raise HTTPException(
            status_code=502, detail=f"The language model call failed: {error}"
        ) from error
    return AskResponse(**reply)
