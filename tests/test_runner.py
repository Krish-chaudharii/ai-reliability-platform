import pytest

from reliab.runner import RunResult, load_results, save_results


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
