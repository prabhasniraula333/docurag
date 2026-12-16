import threading
from collections.abc import Callable
from dataclasses import dataclass

from app.rag.llm import ask_gemini
from app.rag.pipeline import build_records, embed_question
from app.store import DocumentStore
from app.store_postgres import PostgresStore


@dataclass
class Pipeline:
    """The three steps that need the embedding model or the language model.

    The API only talks to this object, so tests can replace it with fakes.
    """

    build_records: Callable[[str], list[dict]]
    embed_question: Callable[[str], list[float]]
    ask_llm: Callable[[str], str]


_store: PostgresStore | None = None
_store_lock = threading.Lock()
_pipeline = Pipeline(
    build_records=build_records, embed_question=embed_question, ask_llm=ask_gemini
)


def get_store() -> DocumentStore:
    """Return the database store, creating it on the first request.

    The lock stops two simultaneous first requests from creating two pools.
    """
    global _store
    with _store_lock:
        if _store is None:
            _store = PostgresStore()
    return _store


def close_store() -> None:
    """Close the database connections, if any were opened."""
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
            _store = None


def get_pipeline() -> Pipeline:
    return _pipeline
