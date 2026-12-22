import os

import httpx2
from dotenv import load_dotenv
from google.genai import errors

# Model ids change over time. If this one is rejected, look up a current model
# in Google AI Studio and put it in .env as GEMINI_MODEL=...
DEFAULT_MODEL = "gemini-3.5-flash-lite"

# Without a limit, a stalled call would keep its request waiting forever.
TIMEOUT_MS = 30_000

_client = None


def _get_client():
    """Create the Gemini client on first use and reuse it afterwards."""
    global _client
    if _client is None:
        load_dotenv()
        if not os.environ.get("GEMINI_API_KEY"):
            raise RuntimeError(
                "GEMINI_API_KEY is not set. Add it to .env as "
                "GEMINI_API_KEY=your-key (Git ignores that file)."
            )
        from google import genai

        _client = genai.Client(http_options=genai.types.HttpOptions(timeout=TIMEOUT_MS))
    return _client


def ask_gemini(prompt: str) -> str:
    """Send a prompt to Gemini and return the reply text.

    This has the shape generate_answer expects of ask_llm: text in, text out.
    """
    client = _get_client()
    model = os.environ.get("GEMINI_MODEL") or DEFAULT_MODEL
    try:
        response = client.models.generate_content(model=model, contents=prompt)
    except (errors.APIError, httpx2.HTTPError, OSError) as error:
        raise RuntimeError(f"Gemini call failed: {error}") from error

    text = (response.text or "").strip()
    if not text:
        raise RuntimeError(
            "Gemini returned no text. The reply may have been blocked or empty."
        )
    return text
