import os
import time

import httpx
from dotenv import load_dotenv

load_dotenv()

BASE_URL = "https://generativelanguage.googleapis.com/v1beta/models"
RETRYABLE_STATUS = (429, 500, 502, 503, 504)


def ask_model(
    question: str,
    model: str = "gemini-3.1-flash-lite",
    retries: int = 3,
) -> str:
    api_key = os.environ["GEMINI_API_KEY"]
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
        except httpx.TimeoutException:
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
        return data["candidates"][0]["content"]["parts"][0]["text"]