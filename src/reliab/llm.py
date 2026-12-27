import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
RETRYABLE_STATUS = (429, 500, 502, 503, 504)


class LLMResponseError(ValueError):
    """Raised when the model response does not contain answer text."""


def extract_text(data: dict) -> str:
    try:
        parts = data["candidates"][0]["content"]["parts"]
    except (KeyError, IndexError, TypeError):
        preview = repr(data)[:300]
        raise LLMResponseError(
            f"Model response is missing candidates[0].content.parts text; "
            f"response data: {preview}"
        ) from None

    texts = []
    try:
        for part in parts:
            if not isinstance(part, dict) or part.get("thought"):
                continue
            text = part.get("text")
            if isinstance(text, str) and text:
                texts.append(text)
    except TypeError:
        texts = []
    if not texts:
        preview = repr(data)[:300]
        raise LLMResponseError(
            f"Model response has empty or invalid text at "
            f"candidates[0].content.parts[].text; response data: {preview}"
        )
    return "".join(texts)


def ask_model(
    question: str,
    model: str = "gemini-3.1-flash-lite",
    retries: int = 3,
) -> str:
    if retries < 1:
        raise ValueError("retries must be at least 1")
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not set")
    url = f"{BASE_URL}/{model}:generateContent"
    for attempt in range(retries):
        try:
            response = httpx.post(
                url,
                headers={"x-goog-api-key": api_key},
                json={"contents": [{"parts": [{"text": question}]}]},
                timeout=60.0,
            )
            response.raise_for_status()
        except httpx.TransportError:
            if attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
            continue
        except httpx.HTTPStatusError as error:
            retryable = error.response.status_code in RETRYABLE_STATUS
            if not retryable or attempt == retries - 1:
                raise
            time.sleep(5 * (attempt + 1))
            continue
        data = response.json()
        return extract_text(data)
