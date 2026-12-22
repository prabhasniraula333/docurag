import threading

MODEL_NAME = "all-MiniLM-L6-v2"
_model = None
_model_lock = threading.Lock()


def _get_model():
    """Load the embedding model on first use and reuse it afterwards.

    The lock stops simultaneous first requests from each loading a copy.
    """
    global _model
    with _model_lock:
        if _model is None:
            from sentence_transformers import SentenceTransformer

            _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Return one vector (a list of floats) for each text, in the same order."""
    if isinstance(texts, str):
        raise TypeError("need a list of strings")
    if not texts:
        return []
    model = _get_model()
    return model.encode(texts, show_progress_bar=False).tolist()
