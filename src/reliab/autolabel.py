import random
import re
from collections import Counter
from collections.abc import Iterable

from reliab.labels import VALID_LABELS
from reliab.prompts import ABSTAIN_PHRASE
from reliab.scoring import contains_match, normalize

ABSTAIN_CUES = (
    "not answerable",
    "not mentioned",
    "not stated",
    "not specified",
    "no information",
    "does not say",
    "does not mention",
    "does not state",
    "does not specify",
    "does not contain",
    "doesn't say",
    "doesn't mention",
    "cannot be determined",
    "unanswerable",
)


def _contains_phrase(text: str, phrase: str) -> bool:
    return bool(phrase) and re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", text) is not None


def abstention_kind(answer: str) -> str:
    normalized_answer = normalize(answer)
    normalized_phrase = normalize(ABSTAIN_PHRASE)
    if normalized_answer == normalized_phrase:
        return "exact"
    cues = (normalized_phrase, *(normalize(cue) for cue in ABSTAIN_CUES))
    if any(_contains_phrase(normalized_answer, cue) for cue in cues):
        return "hedged"
    return "none"


def auto_label(
    answer: str,
    answerable: bool,
    references: Iterable[str],
    max_words: int = 30,
) -> tuple[str | None, str]:
    abstention = abstention_kind(answer)
    if not answerable:
        if abstention == "exact":
            return "correct", "abstained correctly"
        if abstention == "hedged":
            return None, "hedged abstention"
        return "incorrect", "answered an unanswerable question"
    if abstention == "exact":
        return "incorrect", "abstained although answerable"
    if abstention == "hedged":
        return None, "hedged abstention"
    if len(normalize(answer).split()) <= max_words and any(
        reference.strip() and contains_match(answer, reference)
        for reference in references
    ):
        return "correct", "matches a gold answer"
    return None, "no clear match or long answer"


def pick_audit_ids(auto_ids: list[int], n: int, seed: int) -> list[int]:
    ids = sorted(auto_ids)
    return random.Random(seed).sample(ids, min(max(n, 0), len(ids)))


def pick_stratified_audit(groups: dict[str, list[int]], n_per_group: int, seed: int) -> list[int]:
    selected: set[int] = set()
    for name in sorted(groups):
        selected.update(pick_audit_ids(groups[name], n_per_group, seed))
    return sorted(selected)


def merge_labels(
    auto_rows: list[dict], human_rows: list[dict]
) -> tuple[list[dict], dict]:
    auto_by_id = {int(row["item_id"]): row for row in auto_rows}
    human_by_id = {int(row["item_id"]): row for row in human_rows}
    for item_id, row in human_by_id.items():
        label = str(row.get("label", "")).strip()
        if not label or label not in VALID_LABELS:
            raise ValueError(f"Item {item_id}: invalid or empty human label '{label}'")
    for item_id, row in auto_by_id.items():
        if row.get("status") == "needs_human" and item_id not in human_by_id:
            raise ValueError(f"Item {item_id} needs a human label")
        if row.get("status") not in {"auto", "needs_human"}:
            raise ValueError(f"Item {item_id}: invalid auto status")

    merged: list[dict] = []
    n_audit = 0
    n_audit_agree = 0
    for item_id in sorted(set(auto_by_id) | set(human_by_id)):
        auto = auto_by_id.get(item_id)
        human = human_by_id.get(item_id)
        if human is not None:
            if auto is not None and auto.get("status") == "auto":
                n_audit += 1
                n_audit_agree += int(str(auto.get("label", "")).strip() == str(human["label"]).strip())
            merged.append({
                "item_id": item_id,
                "label": str(human["label"]).strip(),
                "note": str(human.get("note", "")).strip(),
                "source": "human",
            })
        elif auto is not None and auto.get("status") == "auto":
            merged.append({
                "item_id": item_id,
                "label": str(auto.get("label", "")).strip(),
                "note": str(auto.get("note", "")).strip(),
                "source": "auto",
            })
        else:
            raise ValueError(f"Item {item_id} has no label in either file")

    counts = Counter(row["label"] for row in merged)
    report = {
        "n_total": len(merged),
        "n_auto": sum(row["source"] == "auto" for row in merged),
        "n_human": sum(row["source"] == "human" for row in merged),
        "n_audit": n_audit,
        "n_audit_agree": n_audit_agree,
        "label_counts": dict(sorted(counts.items())),
    }
    return merged, report
