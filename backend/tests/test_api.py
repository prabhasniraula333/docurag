import pytest
from fastapi.testclient import TestClient

from app import main
from app.dependencies import Pipeline, get_pipeline, get_store
from app.main import app
from app.rag.extract import extract_pages
from app.rag.generate import NOT_FOUND_MESSAGE
from app.store import InMemoryStore

PDF_BYTES = b"%PDF-1.4 pretend this is a pdf"
RECORDS = [
    {"page": 7, "text": "We trained on 8 NVIDIA P100 GPUs.", "vector": [1.0, 0.0]},
]


def make_pipeline(build=None, embed_question=None, ask_llm=None):
    """Build a fake Pipeline. Any step can be replaced to test a specific case."""
    return Pipeline(
        build_records=build or (lambda path: RECORDS),
        # Dot product with the record's [1.0, 0.0] gives a score of 0.52.
        embed_question=embed_question or (lambda question: [0.52, 0.0]),
        ask_llm=ask_llm or (lambda prompt: "Eight P100 GPUs [1]."),
    )


@pytest.fixture
def client():
    """A test client with a fresh store and a default fake pipeline."""
    store = InMemoryStore()
    app.dependency_overrides[get_store] = lambda: store
    app.dependency_overrides[get_pipeline] = lambda: make_pipeline()
    yield TestClient(app)
    app.dependency_overrides.clear()


def use_pipeline(pipeline):
    app.dependency_overrides[get_pipeline] = lambda: pipeline


def upload(client, content=PDF_BYTES, name="paper.pdf"):
    return client.post("/documents", files={"file": (name, content, "application/pdf")})


def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_upload_returns_an_id_and_chunk_count(client):
    response = upload(client)

    assert response.status_code == 201
    body = response.json()
    assert body["filename"] == "paper.pdf"
    assert body["chunks"] == 1
    assert len(body["document_id"]) > 10


def test_upload_rejects_files_that_are_not_pdfs(client):
    response = upload(client, content=b"just some text", name="notes.txt")

    assert response.status_code == 400
    assert "PDF" in response.json()["detail"]


def test_upload_rejects_files_over_the_size_limit(client, monkeypatch):
    monkeypatch.setattr(main, "MAX_UPLOAD_BYTES", 10)

    response = upload(client)

    assert response.status_code == 413


def test_upload_of_a_pdf_without_text_is_rejected(client):
    use_pipeline(make_pipeline(build=lambda path: []))

    response = upload(client)

    assert response.status_code == 422
    assert "scanned" in response.json()["detail"]


def test_upload_of_an_unreadable_pdf_is_a_400_error(client):
    # PDF_BYTES is not a real PDF, so the real extractor cannot read it.
    use_pipeline(make_pipeline(build=extract_pages))

    response = upload(client)

    assert response.status_code == 400
    assert response.json() == {"detail": "Could not read the PDF. Is it damaged?"}


def test_a_server_fault_during_upload_is_a_500_without_details(client):
    def model_fails_to_load(path):
        raise OSError("cannot load the model from C:/private/path")

    use_pipeline(make_pipeline(build=model_fails_to_load))
    # By default TestClient re-raises server errors; here we want the response.
    quiet_client = TestClient(app, raise_server_exceptions=False)

    response = upload(quiet_client)

    assert response.status_code == 500
    assert "private" not in response.text


def test_ask_returns_the_answer_with_numbered_sources(client):
    document_id = upload(client).json()["document_id"]

    response = client.post(
        f"/documents/{document_id}/ask",
        json={"question": "How many GPUs?"},
    )

    assert response.status_code == 200
    body = response.json()
    assert body["answer"] == "Eight P100 GPUs [1]."
    assert [s["number"] for s in body["sources"]] == [1]
    assert body["sources"][0]["page"] == 7


def test_ask_passes_the_question_and_k_to_the_search(client):
    questions = []
    searches = []

    class RecordingStore(InMemoryStore):
        def search(self, document_id, query_vector, k):
            searches.append((document_id, query_vector, k))
            return super().search(document_id, query_vector, k)

    def recording_embed(question):
        questions.append(question)
        return [0.52, 0.0]

    store = RecordingStore()
    app.dependency_overrides[get_store] = lambda: store
    use_pipeline(make_pipeline(embed_question=recording_embed))
    document_id = upload(client).json()["document_id"]

    client.post(
        f"/documents/{document_id}/ask",
        json={"question": "  How many GPUs?  ", "k": 3},
    )

    assert questions == ["How many GPUs?"]
    assert searches == [(document_id, [0.52, 0.0], 3)]


def test_ask_about_an_unknown_document_is_a_404(client):
    unknown_id = "00000000-0000-0000-0000-000000000000"

    response = client.post(
        f"/documents/{unknown_id}/ask", json={"question": "Anything?"}
    )

    assert response.status_code == 404


def test_ask_with_a_badly_formed_id_is_a_422(client):
    response = client.post("/documents/nope/ask", json={"question": "Anything?"})

    assert response.status_code == 422


@pytest.mark.parametrize("body", [{"question": "   "}, {"question": ""}, {}])
def test_ask_rejects_a_blank_or_missing_question(client, body):
    document_id = upload(client).json()["document_id"]

    response = client.post(f"/documents/{document_id}/ask", json=body)

    assert response.status_code == 422


@pytest.mark.parametrize("k", [0, 11])
def test_ask_rejects_k_outside_the_allowed_range(client, k):
    document_id = upload(client).json()["document_id"]

    response = client.post(
        f"/documents/{document_id}/ask", json={"question": "Anything?", "k": k}
    )

    assert response.status_code == 422


def test_a_failing_language_model_gives_a_502(client):
    def failing_llm(prompt):
        raise RuntimeError("quota exceeded")

    use_pipeline(make_pipeline(ask_llm=failing_llm))
    document_id = upload(client).json()["document_id"]

    response = client.post(
        f"/documents/{document_id}/ask", json={"question": "Anything?"}
    )

    assert response.status_code == 502
    assert "quota exceeded" in response.json()["detail"]


def test_a_weak_match_returns_not_found_without_calling_the_model(client):
    def llm_must_not_run(prompt):
        raise AssertionError("the model should not be called")

    use_pipeline(
        make_pipeline(embed_question=lambda q: [0.05, 0.0], ask_llm=llm_must_not_run)
    )
    document_id = upload(client).json()["document_id"]

    response = client.post(
        f"/documents/{document_id}/ask", json={"question": "Capital of France?"}
    )

    assert response.status_code == 200
    assert response.json() == {"answer": NOT_FOUND_MESSAGE, "sources": []}
