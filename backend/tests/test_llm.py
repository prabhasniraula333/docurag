import pytest
from google.genai import errors

from app.rag import llm


class FakeResponse:
    def __init__(self, text):
        self.text = text


class FakeModels:
    def __init__(self, reply):
        self.reply = reply
        self.calls = []

    def generate_content(self, model, contents):
        self.calls.append({"model": model, "contents": contents})
        return FakeResponse(self.reply)


class FakeClient:
    def __init__(self, reply):
        self.models = FakeModels(reply)


def test_ask_gemini_returns_the_reply_text(monkeypatch):
    client = FakeClient("Hello there")
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    reply = llm.ask_gemini("Say hello")

    assert reply == "Hello there"
    assert client.models.calls == [
        {"model": llm.DEFAULT_MODEL, "contents": "Say hello"}
    ]


def test_model_can_be_chosen_with_an_environment_variable(monkeypatch):
    client = FakeClient("ok")
    monkeypatch.setattr(llm, "_client", client)
    monkeypatch.setenv("GEMINI_MODEL", "some-other-model")

    llm.ask_gemini("hi")

    assert client.models.calls[0]["model"] == "some-other-model"


def test_empty_reply_raises_an_error(monkeypatch):
    monkeypatch.setattr(llm, "_client", FakeClient(""))

    with pytest.raises(RuntimeError, match="no text"):
        llm.ask_gemini("hi")


def test_missing_key_raises_a_clear_error(monkeypatch):
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setattr(llm, "load_dotenv", lambda: None)
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        llm.ask_gemini("hi")


def test_api_error_is_wrapped_as_runtime_error(monkeypatch):
    class FailingModels:
        def generate_content(self, model, contents):
            raise errors.APIError(429, {"error": {"message": "quota exceeded"}})

    class FailingClient:
        models = FailingModels()

    monkeypatch.setattr(llm, "_client", FailingClient())

    with pytest.raises(RuntimeError, match="Gemini call failed"):
        llm.ask_gemini("hi")


def test_the_client_gives_up_after_a_time_limit(monkeypatch):
    settings = {}
    monkeypatch.setattr(llm, "_client", None)
    monkeypatch.setenv("GEMINI_API_KEY", "not-a-real-key")
    monkeypatch.setattr("google.genai.Client", lambda **kwargs: settings.update(kwargs))

    llm._get_client()

    # The library counts in milliseconds, so this is 30 seconds.
    assert settings["http_options"].timeout == 30_000
