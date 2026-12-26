from pathlib import Path

import pytest

from reliab.cache import ResponseCache, cached_ask, make_key


def test_make_key_is_stable_and_uses_all_inputs() -> None:
    original = make_key("model", "prompt", 1)

    assert original == make_key("model", "prompt", 1)
    assert original != make_key("other-model", "prompt", 1)
    assert original != make_key("model", "other prompt", 1)
    assert original != make_key("model", "prompt", 2)


def test_cached_ask_reuses_reply(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "nested" / "responses.sqlite")
    calls: list[tuple[str, str]] = []

    def fake_ask(prompt: str, *, model: str) -> str:
        calls.append((prompt, model))
        return "reply"

    assert cached_ask("prompt", "model", cache, ask=fake_ask) == "reply"
    assert cached_ask("prompt", "model", cache, ask=fake_ask) == "reply"
    assert calls == [("prompt", "model")]


def test_cached_ask_separates_sample_ids(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "responses.sqlite")
    calls: list[int] = []

    def fake_ask(prompt: str, *, model: str) -> str:
        calls.append(len(calls))
        return f"reply-{len(calls)}"

    assert cached_ask("prompt", "model", cache, sample_id=1, ask=fake_ask) == "reply-1"
    assert cached_ask("prompt", "model", cache, sample_id=2, ask=fake_ask) == "reply-2"
    assert len(calls) == 2


def test_failing_ask_stores_nothing(tmp_path: Path) -> None:
    cache = ResponseCache(tmp_path / "responses.sqlite")

    def failing_ask(prompt: str, *, model: str) -> str:
        raise RuntimeError("failed")

    with pytest.raises(RuntimeError, match="failed"):
        cached_ask("prompt", "model", cache, ask=failing_ask)

    assert cache.get(make_key("model", "prompt")) is None


def test_data_survives_new_cache_instance(tmp_path: Path) -> None:
    path = tmp_path / "responses.sqlite"
    cache = ResponseCache(path)
    cache.set("key", "reply")

    reopened = ResponseCache(path)

    assert reopened.get("key") == "reply"
