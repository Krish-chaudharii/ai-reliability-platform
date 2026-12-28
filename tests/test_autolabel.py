import pytest

from reliab.autolabel import abstention_kind, auto_label, merge_labels, pick_audit_ids, pick_stratified_audit


def test_abstention_kind_exact_hedged_and_none() -> None:
    assert abstention_kind("NOT ANSWERABLE FROM PASSAGE") == "exact"
    assert abstention_kind("It is not answerable from passage.") == "hedged"
    assert abstention_kind("The answer is 42") == "none"


def test_auto_label_unanswerable_branches() -> None:
    assert auto_label("NOT ANSWERABLE FROM PASSAGE", False, []) == ("correct", "abstained correctly")
    assert auto_label("It is not answerable.", False, []) == (None, "hedged abstention")
    assert auto_label("42", False, []) == ("incorrect", "answered an unanswerable question")


def test_auto_label_answerable_branches() -> None:
    assert auto_label("NOT ANSWERABLE FROM PASSAGE", True, ["42"])[0] == "incorrect"
    assert auto_label("No information is given.", True, ["42"]) == (None, "hedged abstention")
    assert auto_label("The answer is 42.", True, ["42"]) == ("correct", "matches a gold answer")
    assert auto_label("42 " + "extra " * 30, True, ["42"]) == (None, "no clear match or long answer")
    assert auto_label("something else", True, ["42"]) == (None, "no clear match or long answer")


def test_pick_audit_ids_is_deterministic_and_uses_given_ids() -> None:
    ids = [9, 2, 7, 1]
    assert pick_audit_ids(ids, 3, 11) == pick_audit_ids(ids, 3, 11)
    assert len(pick_audit_ids(ids, 10, 11)) == len(ids)
    assert set(pick_audit_ids(ids, 3, 11)) <= set(ids)


def test_pick_stratified_audit_is_deterministic_and_bounded_by_group() -> None:
    groups = {"z": [1, 2, 3, 4], "a": [5, 6, 7]}
    selected = pick_stratified_audit(groups, 2, 11)
    assert selected == pick_stratified_audit(groups, 2, 11)
    assert selected == sorted(selected)
    assert len(set(selected) & set(groups["a"])) <= 2
    assert len(set(selected) & set(groups["z"])) <= 2
    assert set(selected) <= set(groups["a"] + groups["z"])


def test_pick_stratified_audit_includes_small_group() -> None:
    groups = {"small": [8, 3], "large": [1, 2, 4, 5]}
    selected = pick_stratified_audit(groups, 3, 11)
    assert {8, 3} <= set(selected)
    assert len(set(selected) & set(groups["large"])) <= 3


def test_merge_labels_human_wins_and_counts_audit_agreement() -> None:
    merged, report = merge_labels(
        [
            {"item_id": 1, "label": "correct", "note": "auto", "status": "auto"},
            {"item_id": 2, "label": "", "note": "review", "status": "needs_human"},
        ],
        [
            {"item_id": 1, "label": "incorrect", "note": "human"},
            {"item_id": 2, "label": "correct", "note": "human"},
        ],
    )
    assert merged[0]["label"] == "incorrect"
    assert [row["source"] for row in merged] == ["human", "human"]
    assert report["n_audit"] == 1
    assert report["n_audit_agree"] == 0


def test_merge_labels_agreement_and_auto_source() -> None:
    merged, report = merge_labels(
        [
            {"item_id": 3, "label": "correct", "note": "ok", "status": "auto"},
            {"item_id": 4, "label": "incorrect", "note": "auto", "status": "auto"},
        ],
        [{"item_id": 3, "label": "correct", "note": "confirmed"}],
    )
    assert merged[0]["source"] == "human"
    assert merged[1]["source"] == "auto"
    assert report["n_audit_agree"] == 1


def test_merge_labels_missing_human_and_invalid_label_raise() -> None:
    with pytest.raises(ValueError, match="needs a human"):
        merge_labels([{"item_id": 4, "label": "", "note": "", "status": "needs_human"}], [])
    with pytest.raises(ValueError, match="invalid or empty"):
        merge_labels([], [{"item_id": 4, "label": "maybe", "note": ""}])
