import httpx
import pytest

from reliab import llm


class FakeResponse:
    def __init__(self, status_code: int, data: dict | None = None):
        self.status_code = status_code
        self._data = data or {
            "candidates": [{"content": {"parts": [{"text": "answer"}]}}]
        }

    def raise_for_status(self) -> None:
        if self.status_code >= 400:
            request = httpx.Request("POST", "https://example.com")
            response = httpx.Response(self.status_code, request=request)
            raise httpx.HTTPStatusError("request failed", request=request, response=response)

    def json(self) -> dict:
        return self._data


def test_extract_text_skips_thought_parts():
    data = {
        "candidates": [
            {"content": {"parts": [{"text": "reasoning", "thought": True}, {"text": "answer"}]}}
        ]
    }

    assert llm.extract_text(data) == "answer"


def test_extract_text_keeps_single_plain_part():
    data = {"candidates": [{"content": {"parts": [{"text": "answer"}]}}]}

    assert llm.extract_text(data) == "answer"


def test_extract_text_raises_when_only_thought_parts():
    data = {
        "candidates": [
            {"content": {"parts": [{"text": "reasoning", "thought": True}]}}
        ]
    }

    with pytest.raises(llm.LLMResponseError):
        llm.extract_text(data)


def test_extract_text_keeps_part_with_false_thought():
    data = {
        "candidates": [
            {"content": {"parts": [{"text": "answer", "thought": False}]}}
        ]
    }

    assert llm.extract_text(data) == "answer"


def test_extract_text_joins_answer_parts_in_order():
    data = {
        "candidates": [
            {"content": {"parts": [{"text": "first "}, {"text": "second"}]}}
        ]
    }

    assert llm.extract_text(data) == "first second"


@pytest.fixture
def setup_llm(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "fake-key")
    monkeypatch.setattr(llm.time, "sleep", lambda _: None)


def test_ask_model_success(monkeypatch, setup_llm):
    monkeypatch.setattr(llm.httpx, "post", lambda *args, **kwargs: FakeResponse(200))

    assert llm.ask_model("question") == "answer"


def test_ask_model_retries_503_then_succeeds(monkeypatch, setup_llm):
    responses = iter([FakeResponse(503), FakeResponse(200)])
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(None)
        return next(responses)

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    assert llm.ask_model("question") == "answer"
    assert len(calls) == 2


def test_ask_model_does_not_retry_403(monkeypatch, setup_llm):
    calls = []

    def fake_post(*args, **kwargs):
        calls.append(None)
        return FakeResponse(403)

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    with pytest.raises(httpx.HTTPStatusError):
        llm.ask_model("question")
    assert len(calls) == 1


def test_ask_model_retries_connection_error(monkeypatch, setup_llm):
    request = httpx.Request("POST", "https://example.com")
    outcomes = iter([httpx.ConnectError("connection failed", request=request), FakeResponse(200)])

    def fake_post(*args, **kwargs):
        outcome = next(outcomes)
        if isinstance(outcome, Exception):
            raise outcome
        return outcome

    monkeypatch.setattr(llm.httpx, "post", fake_post)

    assert llm.ask_model("question") == "answer"


def test_ask_model_empty_candidates_raises_response_error(monkeypatch, setup_llm):
    monkeypatch.setattr(
        llm.httpx,
        "post",
        lambda *args, **kwargs: FakeResponse(200, {"candidates": []}),
    )

    with pytest.raises(llm.LLMResponseError, match="candidates"):
        llm.ask_model("question")


def test_ask_model_rejects_zero_retries(monkeypatch, setup_llm):
    with pytest.raises(ValueError, match="retries must be at least 1"):
        llm.ask_model("question", retries=0)
