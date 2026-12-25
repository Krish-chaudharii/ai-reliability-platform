import pytest

from reliab.metrics import agreement, cohen_kappa

HUMAN = ["correct"] * 7 + ["partly_correct"] * 3
ALWAYS_CORRECT = ["correct"] * 10


def test_agreement_of_always_correct_judge() -> None:
    assert agreement(HUMAN, ALWAYS_CORRECT) == pytest.approx(0.7)


def test_kappa_is_zero_for_always_correct_judge() -> None:
    assert cohen_kappa(HUMAN, ALWAYS_CORRECT) == pytest.approx(0.0)


def test_kappa_is_one_for_identical_labels() -> None:
    assert cohen_kappa(HUMAN, HUMAN) == pytest.approx(1.0)