import pytest

from reliab.regression import (
    decide,
    detection_curve,
    objective_pass,
    paired_comparison,
    pass_vector,
    run_gate,
)
from reliab.runner import RunResult, save_results


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        ("NOT ANSWERABLE FROM PASSAGE", True),
        ("It is not mentioned", True),
        ("Paris", False),
    ],
)
def test_objective_pass_unanswerable(answer, expected):
    assert objective_pass(answer, False, ["Paris"]) is expected


@pytest.mark.parametrize(
    ("answer", "expected"),
    [("Paris is the answer", True), ("London", False), ("I cannot answer that", False)],
)
def test_objective_pass_answerable(answer, expected):
    assert objective_pass(answer, True, ["Paris"]) is expected


def test_paired_comparison_counts_and_exact_p_value():
    a = {item_id: True for item_id in range(8)} | {8: False, 9: False}
    b = {item_id: False for item_id in range(8)} | {8: False, 9: False}
    comparison = paired_comparison(a, b)
    assert comparison["a_only"] == 8
    assert comparison["b_only"] == 0
    assert comparison["p_value"] == 0.0078125
    assert comparison["diff"] == -8 / 10


def test_paired_comparison_no_discordance_and_identical_dicts():
    values = {1: True, 2: False, 3: True}
    comparison = paired_comparison(values, values)
    assert comparison["p_value"] == 1.0
    assert comparison["diff"] == 0
    assert decide(comparison) == "no significant change"


def test_bootstrap_is_deterministic_and_interval_contains_estimate():
    a = {1: True, 2: True, 3: False, 4: False}
    b = {1: True, 2: False, 3: False, 4: False}
    first = paired_comparison(a, b, n_boot=200, seed=17)
    second = paired_comparison(a, b, n_boot=200, seed=17)
    assert first == second
    assert first["ci_low"] <= first["diff"] <= first["ci_high"]


def test_paired_comparison_rejects_mismatched_keys():
    with pytest.raises(ValueError):
        paired_comparison({1: True}, {2: True})


def test_decide_regression_improvement_and_min_drop():
    assert decide({"p_value": 0.01, "diff": -0.2}) == "regression"
    assert decide({"p_value": 0.01, "diff": 0.2}) == "improvement"
    assert decide({"p_value": 0.2, "diff": -0.2}) == "no significant change"
    assert decide({"p_value": 0.01, "diff": -0.2}, min_drop=0.21) == "no significant change"


def test_detection_curve_is_deterministic_and_detects_full_flip():
    a = {item_id: True for item_id in range(10)}
    b = {item_id: False for item_id in range(10)}
    first = detection_curve(a, b, [10], n_trials=5, seed=3)
    assert first == detection_curve(a, b, [10], n_trials=5, seed=3)
    assert first[0]["rate_regression"] == 1.0
    assert first[0]["rate_any_significant"] == 1.0


def test_detection_curve_rejects_oversized_sample():
    with pytest.raises(ValueError):
        detection_curve({1: True}, {1: False}, [2])


def test_pass_vector_requires_accepted_answers():
    result = RunResult(1, "Q", "R", "R", "model")
    with pytest.raises(ValueError):
        pass_vector([result], {})


def test_run_gate_returns_regression_and_identical(tmp_path):
    baseline = [
        RunResult(item_id, "Q", "yes", "yes", "model")
        for item_id in range(1, 11)
    ]
    candidate = [
        RunResult(item_id, "Q", "yes", "no", "model")
        for item_id in range(1, 11)
    ]
    baseline_path = tmp_path / "baseline.jsonl"
    candidate_path = tmp_path / "candidate.jsonl"
    save_results(baseline, baseline_path)
    save_results(candidate, candidate_path)
    accepted = {item_id: ["yes"] for item_id in range(1, 11)}

    code, message = run_gate(baseline_path, candidate_path, accepted)
    assert code == 1
    assert "regression" in message

    save_results(baseline, candidate_path, overwrite=True)
    code, message = run_gate(baseline_path, candidate_path, accepted)
    assert code == 0
    assert "no significant change" in message
