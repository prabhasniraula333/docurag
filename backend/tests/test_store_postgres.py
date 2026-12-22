"""Tests for PostgresStore against a real database.

They use their own database, docurag_test, which is created and deleted by
this file. If the database is not reachable they are skipped, unless
REQUIRE_DATABASE=1 is set (as in CI): then they fail.
"""

import os
from pathlib import Path
from urllib.parse import urlsplit
from uuid import uuid4

import psycopg
import pytest
from pypdf import PdfWriter
from pypdf.generic import DecodedStreamObject, DictionaryObject, NameObject

from app.config import database_url
from app.rag.extract import extract_pages
from app.rag.retrieve import retrieve
from app.store_postgres import PostgresStore

TEST_DB = "docurag_test"
SCHEMA = Path(__file__).parents[1] / "db" / "schema.sql"


def vector(*values):
    """Return a 384-number vector that starts with `values`, then zeros."""
    return list(values) + [0.0] * (384 - len(values))


def record(text, values, page=1):
    return {"page": page, "text": text, "vector": vector(*values)}


def add(store, records, filename="paper.pdf"):
    return store.add(filename, records, "test-model", 800, 150)


@pytest.fixture(scope="session")
def test_url():
    """Create an empty test database once, and delete it after all tests."""
    try:
        url = database_url()
        if urlsplit(url).hostname not in ("127.0.0.1", "localhost"):
            pytest.skip("database tests only run against a local database")
        # autocommit: CREATE and DROP DATABASE cannot run inside a transaction.
        admin = psycopg.connect(url, autocommit=True, connect_timeout=3)
    except (RuntimeError, psycopg.OperationalError) as error:
        if os.environ.get("REQUIRE_DATABASE") == "1":
            pytest.fail(f"database not available: {error}")
        else:
            pytest.skip(f"database not available: {error}")

    new_url = urlsplit(url)._replace(path=f"/{TEST_DB}").geturl()
    with admin:
        admin.execute(f"DROP DATABASE IF EXISTS {TEST_DB} WITH (FORCE)")
        admin.execute(f"CREATE DATABASE {TEST_DB}")
        with psycopg.connect(new_url) as conn:
            conn.execute(SCHEMA.read_text(encoding="utf-8"))
        yield new_url
        admin.execute(f"DROP DATABASE {TEST_DB} WITH (FORCE)")


@pytest.fixture
def store(test_url):
    """A PostgresStore on empty tables."""
    with psycopg.connect(test_url) as conn:
        conn.execute("TRUNCATE documents CASCADE")
    store = PostgresStore(test_url)
    yield store
    store.close()


def count(test_url, table):
    with psycopg.connect(test_url) as conn:
        return conn.execute(f"SELECT count(*) FROM {table}").fetchone()[0]


def test_an_added_document_can_be_read_back(store):
    document_id = add(store, [record("hello", [1.0])])

    assert store.get(document_id).filename == "paper.pdf"


def test_an_unknown_id_gives_nothing(store):
    unknown_id = str(uuid4())

    assert store.get(unknown_id) is None
    assert store.search(unknown_id, vector(1.0), 5) == []


def test_search_returns_the_best_k_chunks_first(store):
    document_id = add(
        store,
        [
            record("unrelated", [0.0, 1.0], page=1),
            record("exact", [1.0, 0.0], page=2),
            record("close", [0.6, 0.8], page=3),
        ],
    )

    results = store.search(document_id, vector(1.0), 2)

    assert [r["text"] for r in results] == ["exact", "close"]
    assert [r["page"] for r in results] == [2, 3]
    assert [r["score"] for r in results] == pytest.approx([1.0, 0.6])


def test_search_gives_the_same_scores_as_retrieve(store):
    records = [record("a", [0.6, 0.8]), record("b", [0.8, 0.0, 0.6])]
    query = vector(0.48, 0.64, 0.6)
    document_id = add(store, records)

    from_sql = store.search(document_id, query, 2)
    from_python = retrieve(query, records, 2)

    assert [r["text"] for r in from_sql] == [r["text"] for r in from_python]
    assert [r["score"] for r in from_sql] == pytest.approx(
        [r["score"] for r in from_python]
    )


def test_search_only_looks_at_the_requested_document(store):
    first = add(store, [record("from first", [0.0, 1.0])])
    add(store, [record("from second", [1.0, 0.0])])

    results = store.search(first, vector(1.0), 5)

    assert [r["text"] for r in results] == ["from first"]


def test_a_failed_add_saves_nothing(store, test_url):
    records = [record("good", [1.0]), record("bad page", [1.0], page=0)]

    with pytest.raises(psycopg.errors.CheckViolation):
        add(store, records)

    assert count(test_url, "documents") == 0
    assert count(test_url, "chunks") == 0


def test_deleting_a_document_deletes_its_chunks(store, test_url):
    document_id = add(store, [record("one", [1.0]), record("two", [1.0])])

    with psycopg.connect(test_url) as conn:
        conn.execute("DELETE FROM documents WHERE id = %s", (document_id,))

    assert count(test_url, "chunks") == 0


def make_pdf_with_nul(path):
    """Write a one-page PDF whose text has a NUL character inside a word."""
    writer = PdfWriter()
    page = writer.add_blank_page(width=300, height=300)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    content = DecodedStreamObject()
    # \000 is how a PDF writes the character with code 0.
    content.set_data(b"BT /F1 12 Tf 20 200 Td (Trans\\000former) Tj ET")
    page[NameObject("/Contents")] = content
    writer.write(path)


def test_text_from_a_pdf_with_nul_characters_can_be_stored(store, tmp_path):
    pdf_path = tmp_path / "nul.pdf"
    make_pdf_with_nul(pdf_path)
    [(page, text)] = extract_pages(str(pdf_path))

    document_id = add(store, [record(text, [1.0], page=page)])

    results = store.search(document_id, vector(1.0), 1)
    assert results[0]["text"].strip() == "Transformer"
