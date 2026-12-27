from reliab.metrics import agreement, cohen_kappa


def compare_label_sets(a: dict[int, str], b: dict[int, str]) -> dict:
    if set(a) != set(b):
        raise ValueError("label sets must have exactly the same item IDs")
    ids = sorted(a)
    labels_a = [a[item_id] for item_id in ids]
    labels_b = [b[item_id] for item_id in ids]
    changed_ids = [item_id for item_id in ids if a[item_id] != b[item_id]]
    return {
        "n": len(ids),
        "n_disagree": len(changed_ids),
        "agreement": agreement(labels_a, labels_b),
        "kappa": cohen_kappa(labels_a, labels_b),
        "changed_ids": changed_ids,
    }
