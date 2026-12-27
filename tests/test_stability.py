import pytest

from reliab.stability import compare_label_sets


def test_compare_label_sets_identical() -> None:
    result = compare_label_sets({2: "correct", 1: "incorrect"}, {1: "incorrect", 2: "correct"})
    assert result == {
        "n": 2,
        "n_disagree": 0,
        "agreement": 1.0,
        "kappa": 1.0,
        "changed_ids": [],
    }


def test_compare_label_sets_reports_differences() -> None:
    result = compare_label_sets(
        {3: "incorrect", 1: "correct", 2: "partly_correct"},
        {1: "correct", 2: "incorrect", 3: "incorrect"},
    )
    assert result["n"] == 3
    assert result["n_disagree"] == 1
    assert result["changed_ids"] == [2]
    assert result["agreement"] == pytest.approx(2 / 3)


def test_compare_label_sets_requires_matching_ids() -> None:
    with pytest.raises(ValueError, match="exactly the same item IDs"):
        compare_label_sets({1: "correct"}, {2: "correct"})
