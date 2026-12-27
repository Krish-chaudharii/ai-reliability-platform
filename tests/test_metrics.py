import pytest

from reliab.metrics import (agreement, bootstrap_ci, cohen_kappa, confusion_counts,
                            majority_baseline_agreement)

HUMAN = ["correct"] * 7 + ["partly_correct"] * 3
ALWAYS_CORRECT = ["correct"] * 10


def test_agreement_of_always_correct_judge() -> None:
    assert agreement(HUMAN, ALWAYS_CORRECT) == pytest.approx(0.7)


def test_kappa_is_zero_for_always_correct_judge() -> None:
    assert cohen_kappa(HUMAN, ALWAYS_CORRECT) == pytest.approx(0.0)


def test_kappa_is_one_for_identical_labels() -> None:
    assert cohen_kappa(HUMAN, HUMAN) == pytest.approx(1.0)


def test_new_metric_helpers() -> None:
    assert confusion_counts(["a", "b", "a"], ["a", "a", "a"]) == {("a", "a"): 2, ("b", "a"): 1}
    assert majority_baseline_agreement(["a", "b", "a"]) == pytest.approx(2 / 3)
    first = bootstrap_ci(agreement, ["a", "b"], ["a", "b"], n_boot=50, seed=9)
    assert first == bootstrap_ci(agreement, ["a", "b"], ["a", "b"], n_boot=50, seed=9)
    assert first[0] <= agreement(["a", "b"], ["a", "b"]) <= first[1]


@pytest.mark.parametrize("a,b", [([], []), (["a"], []), (["a", "b"], ["a"])])
def test_new_metric_helpers_reject_invalid_lengths(a: list[str], b: list[str]) -> None:
    with pytest.raises(ValueError):
        confusion_counts(a, b)
    with pytest.raises(ValueError):
        bootstrap_ci(agreement, a, b)


def test_majority_baseline_rejects_empty() -> None:
    with pytest.raises(ValueError):
        majority_baseline_agreement([])
