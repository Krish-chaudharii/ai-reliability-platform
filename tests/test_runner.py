import pytest

from reliab.cache import ResponseCache, make_key
from reliab.dataset import EvalItem
from reliab.runner import RunResult, load_results, run_eval, save_results


def test_save_and_load_results(tmp_path):
    path = tmp_path / "run.jsonl"
    expected = [RunResult(1, "Question?", "Reference", "Answer", "model-a")]

    save_results(expected, path)

    assert load_results(path) == expected


def test_save_results_refuses_existing_file(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text("existing data\n", encoding="utf-8")

    with pytest.raises(FileExistsError, match="already exists"):
        save_results([], path)


def test_save_results_overwrites_when_requested(tmp_path):
    path = tmp_path / "run.jsonl"
    path.write_text("existing data\n", encoding="utf-8")
    expected = [RunResult(2, "New question?", "New reference", "New answer", "model-b")]

    save_results(expected, path, overwrite=True)

    assert load_results(path) == expected


def test_run_eval_stores_prompt_and_passage_metadata(monkeypatch):
    item = EvalItem(1, "Question?", "Reference", "A passage.", False)
    monkeypatch.setattr("reliab.runner.ask_model", lambda prompt, model: " Answer ")

    results = run_eval([item], "model", prompt_fn=lambda value: f"P: {value.context}")

    assert results[0].prompt == "P: A passage."
    assert results[0].context == "A passage."
    assert results[0].answerable is False


def test_run_eval_sample_id_controls_cache_key(tmp_path):
    item = EvalItem(23, "Question?", "Reference")
    cache = ResponseCache(tmp_path / "cache.sqlite")
    ask_calls = []

    def fake_ask(prompt, model):
        ask_calls.append((prompt, model))
        return "Answer"

    run_eval([item], "model", cache, ask=fake_ask)
    run_eval([item], "model", cache, ask=fake_ask)
    assert len(ask_calls) == 1

    run_eval([item], "model", cache, sample_id=1, ask=fake_ask)
    assert len(ask_calls) == 2


def test_run_eval_sleeps_only_for_uncached_calls(tmp_path, monkeypatch):
    item = EvalItem(1, "Question?", "Reference")
    cache = ResponseCache(tmp_path / "cache.sqlite")
    ask_calls = []
    sleeps = []
    def fake_cached_ask(prompt, model, cache, sample_id):
        key = make_key(model, prompt, sample_id)
        cached = cache.get(key)
        if cached is not None:
            return cached
        answer = "Answer"
        cache.set(key, answer)
        ask_calls.append((prompt, model))
        return answer

    monkeypatch.setattr("reliab.runner.cached_ask", fake_cached_ask)

    run_eval([item], "model", cache, min_interval=2.5, sleep=sleeps.append)
    run_eval([item], "model", cache, min_interval=2.5, sleep=sleeps.append)

    assert len(ask_calls) == 1
    assert sleeps == [2.5]


def test_load_results_accepts_old_format(tmp_path):
    path = tmp_path / "old.jsonl"
    path.write_text(
        '{"item_id": 1, "question": "Q", "reference": "R", '
        '"answer": "A", "model": "model"}\n',
        encoding="utf-8",
    )

    assert load_results(path) == [RunResult(1, "Q", "R", "A", "model")]
