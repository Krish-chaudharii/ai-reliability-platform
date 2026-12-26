import hashlib
import json
import sqlite3
from contextlib import closing
from datetime import UTC, datetime
from pathlib import Path

from reliab.llm import ask_model


def make_key(model: str, prompt: str, sample_id: int = 0) -> str:
    payload = json.dumps(
        {"model": model, "prompt": prompt, "sample_id": sample_id},
        sort_keys=True,
        ensure_ascii=False,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class ResponseCache:
    def __init__(self, path: Path):
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.path)) as connection:
            with connection:
                connection.execute(
                    "CREATE TABLE IF NOT EXISTS responses "
                    "(key TEXT PRIMARY KEY, value TEXT, created_at TEXT)"
                )

    def get(self, key: str) -> str | None:
        with closing(sqlite3.connect(self.path)) as connection:
            row = connection.execute(
                "SELECT value FROM responses WHERE key = ?", (key,)
            ).fetchone()
        return None if row is None else str(row[0])

    def set(self, key: str, value: str) -> None:
        created_at = datetime.now(UTC).isoformat()
        with closing(sqlite3.connect(self.path)) as connection:
            with connection:
                connection.execute(
                    "INSERT OR REPLACE INTO responses (key, value, created_at) "
                    "VALUES (?, ?, ?)",
                    (key, value, created_at),
                )


def cached_ask(
    prompt: str,
    model: str,
    cache: ResponseCache,
    sample_id: int = 0,
    ask=ask_model,
) -> str:
    key = make_key(model, prompt, sample_id)
    cached_reply = cache.get(key)
    if cached_reply is not None:
        return cached_reply
    reply = ask(prompt, model=model)
    cache.set(key, reply)
    return reply
