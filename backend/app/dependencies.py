from collections.abc import Callable
from dataclasses import dataclass

from app.rag.llm import ask_gemini
from app.rag.pipeline import build_records, search
from app.store import InMemoryStore


@dataclass
class Pipeline:
    """The three steps that need the embedding model or the language model.

    The API only talks to this object, so tests can replace it with fakes.
    """

    build_records: Callable[[str], list[dict]]
    search: Callable[[str, list[dict], int], list[dict]]
    ask_llm: Callable[[str], str]


_store = InMemoryStore()
_pipeline = Pipeline(build_records=build_records, search=search, ask_llm=ask_gemini)


def get_store() -> InMemoryStore:
    return _store


def get_pipeline() -> Pipeline:
    return _pipeline
