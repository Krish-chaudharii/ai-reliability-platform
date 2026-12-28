import pytest

from reliab.secondpass import behavior, merge_second_pass, select_second_pass_ids


def test_select_second_pass_ids_filters_auto_unanswerable_rows() -> None:
    rows = [
        {"item_id": 3, "source": "auto"},
        {"item_id": 1, "source": "human"},
        {"item_id": 2, "source": "auto"},
    ]
    assert select_second_pass_ids(rows, {1: False, 2: True, 3: False}) == [3]


def test_select_second_pass_ids_rejects_missing_id() -> None:
    with pytest.raises(ValueError, match="Missing answerable flag"):
        select_second_pass_ids([{"item_id": 8, "source": "auto"}], {})


def test_select_second_pass_ids_rejects_duplicate_id() -> None:
    rows = [{"item_id": 8, "source": "auto"}, {"item_id": 8, "source": "human"}]
    with pytest.raises(ValueError, match="Duplicate item_id"):
        select_second_pass_ids(rows, {8: False})


def test_behavior_classifies_abstentions_and_answers() -> None:
    assert behavior("NOT ANSWERABLE FROM PASSAGE") == "abstained"
    assert behavior("The passage does not mention that detail.") == "abstained"
    assert behavior("The answer is 42.") == "answered"


def test_merge_second_pass_prefers_human_and_reports_behavior_agreement() -> None:
    first = [
        {"item_id": 1, "label": "correct", "note": "auto one", "source": "auto"},
        {"item_id": 2, "label": "incorrect", "note": "human first", "source": "human"},
        {"item_id": 3, "label": "partly_correct", "note": "auto three", "source": "auto"},
    ]
    second = [
        {"item_id": 3, "label": "partly_correct", "note": "reviewed three"},
        {"item_id": 1, "label": "incorrect", "note": "reviewed one"},
    ]
    merged, report = merge_second_pass(first, second, {1: "answered", 3: "abstained"})
    assert merged == [
        {"item_id": 1, "label": "incorrect", "note": "reviewed one", "source": "human", "first_pass_label": "correct"},
        {"item_id": 2, "label": "incorrect", "note": "human first", "source": "human", "first_pass_label": ""},
        {"item_id": 3, "label": "partly_correct", "note": "reviewed three", "source": "human", "first_pass_label": "partly_correct"},
    ]
    assert report == {
        "n_total": 3,
        "n_second_pass": 2,
        "n_agree": 1,
        "agreement_by_behavior": {
            "abstained": {"n": 1, "agree": 1},
            "answered": {"n": 1, "agree": 0},
        },
        "label_counts": {"incorrect": 2, "partly_correct": 1},
    }


@pytest.mark.parametrize("label", ["", "unknown"])
def test_merge_second_pass_rejects_invalid_second_pass_label(label: str) -> None:
    first = [{"item_id": 1, "label": "correct", "note": "", "source": "auto"}]
    second = [{"item_id": 1, "label": label, "note": ""}]
    with pytest.raises(ValueError, match="label"):
        merge_second_pass(first, second, {1: "answered"})


def test_merge_second_pass_rejects_second_pass_id_missing_from_first() -> None:
    with pytest.raises(ValueError, match="not in first-pass"):
        merge_second_pass([], [{"item_id": 1, "label": "correct", "note": ""}], {1: "answered"})


def test_merge_second_pass_rejects_second_pass_id_with_human_source() -> None:
    first = [{"item_id": 1, "label": "correct", "note": "", "source": "human"}]
    second = [{"item_id": 1, "label": "correct", "note": ""}]
    with pytest.raises(ValueError, match="auto source"):
        merge_second_pass(first, second, {1: "answered"})


@pytest.mark.parametrize(
    ("first", "second"),
    [
        (
            [
                {"item_id": 1, "label": "correct", "note": "", "source": "auto"},
                {"item_id": 1, "label": "incorrect", "note": "", "source": "auto"},
            ],
            [],
        ),
        (
            [{"item_id": 1, "label": "correct", "note": "", "source": "auto"}],
            [
                {"item_id": 1, "label": "correct", "note": ""},
                {"item_id": 1, "label": "incorrect", "note": ""},
            ],
        ),
    ],
)
def test_merge_second_pass_rejects_duplicate_ids(first: list[dict], second: list[dict]) -> None:
    with pytest.raises(ValueError, match="Duplicate item_id"):
        merge_second_pass(first, second, {1: "answered"})
