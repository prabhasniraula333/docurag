import sys
import threading
import time
from types import SimpleNamespace

import pytest

from app.rag import embed
from app.rag.embed import embed_texts


def dot(a, b):
    return sum(x * y for x, y in zip(a, b, strict=True))


def test_empty_list_returns_empty_list():
    vector = embed_texts([])
    assert vector == []


def test_bare_string_raises_error():
    with pytest.raises(TypeError):
        embed_texts("hello")


def test_vectors_have_length_one():
    vector = embed_texts(["the cat sat on the mat"])[0]
    length_squared = sum(x * x for x in vector)
    assert length_squared == pytest.approx(1.0, abs=1e-5)


def test_one_384_dimensions_vector_per_text():
    vectors = embed_texts(
        [
            "the cat sat on the mat",
            "the stock market crashed today",
            "the kitten is sitting on the wall",
        ]
    )
    assert len(vectors) == 3 and all(len(v) == 384 for v in vectors)


def test_same_text_gives_same_vector():
    first = embed_texts(["a football is round"])[0]
    second = embed_texts(["a football is round"])[0]
    assert first == pytest.approx(second)


def test_meaningful_texts_have_higher_score_than_unrelated():
    meaningful = dot(
        *embed_texts(["the cat sat on the mat", "the kitten sat on the rug"])
    )
    unrelated = dot(
        *embed_texts(["the cat sat on the mat", "the stock prices went up today"])
    )
    assert meaningful > unrelated + 0.2


def test_simultaneous_first_requests_load_the_model_once(monkeypatch):
    loads = []

    def slow_model(name):
        loads.append(name)
        time.sleep(0.2)  # long enough for the other threads to arrive
        return "the model"

    fake_library = SimpleNamespace(SentenceTransformer=slow_model)
    monkeypatch.setitem(sys.modules, "sentence_transformers", fake_library)
    monkeypatch.setattr(embed, "_model", None)

    threads = [threading.Thread(target=embed._get_model) for _ in range(3)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    assert len(loads) == 1
