import math
import random
from pathlib import Path

from reliab.autolabel import abstention_kind
from reliab.runner import RunResult, load_results
from reliab.scoring import contains_match


def objective_pass(answer: str, answerable: bool, references: list[str]) -> bool:
    abstained = abstention_kind(answer) != "none"
    if not answerable:
        return abstained
    return not abstained and any(
        reference.strip() and contains_match(answer, reference)
        for reference in references
    )


def pass_vector(
    results: list[RunResult], accepted: dict[int, list[str]]
) -> dict[int, bool]:
    vector: dict[int, bool] = {}
    for result in results:
        if result.item_id not in accepted:
            raise ValueError(f"Item {result.item_id} has no accepted answers")
        vector[result.item_id] = objective_pass(
            result.answer, result.answerable, accepted[result.item_id]
        )
    return vector


def _exact_p_value(a_only: int, b_only: int) -> float:
    discordant = a_only + b_only
    if discordant == 0:
        return 1.0
    tail = min(a_only, b_only)
    return min(
        1.0,
        2 * sum(math.comb(discordant, k) for k in range(tail + 1)) / 2**discordant,
    )


def _percentile(values: list[float], percentile: float) -> float:
    ordered = sorted(values)
    position = (len(ordered) - 1) * percentile
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] + (ordered[upper] - ordered[lower]) * fraction


def paired_comparison(
    a: dict[int, bool], b: dict[int, bool], n_boot: int = 2000, seed: int = 0
) -> dict:
    if a.keys() != b.keys() or not a:
        raise ValueError("Pass vectors must have the same non-empty item ids")
    ids = sorted(a)
    n = len(ids)
    a_only = sum(a[item_id] and not b[item_id] for item_id in ids)
    b_only = sum(b[item_id] and not a[item_id] for item_id in ids)
    rng = random.Random(seed)
    boot_diffs = []
    for _ in range(n_boot):
        sample = [rng.choice(ids) for _ in range(n)]
        boot_diffs.append(sum(int(b[item_id]) - int(a[item_id]) for item_id in sample) / n)
    differences = [int(b[item_id]) - int(a[item_id]) for item_id in ids]
    return {
        "n": n,
        "pass_a": sum(a.values()) / n,
        "pass_b": sum(b.values()) / n,
        "diff": sum(differences) / n,
        "a_only": a_only,
        "b_only": b_only,
        "ci_low": _percentile(boot_diffs, 0.025),
        "ci_high": _percentile(boot_diffs, 0.975),
        "p_value": _exact_p_value(a_only, b_only),
    }


def decide(comparison: dict, alpha: float = 0.05, min_drop: float = 0.0) -> str:
    if comparison["p_value"] < alpha and comparison["diff"] < 0:
        if -comparison["diff"] >= min_drop:
            return "regression"
    elif comparison["p_value"] < alpha and comparison["diff"] > 0:
        return "improvement"
    return "no significant change"


def detection_curve(
    a: dict[int, bool],
    b: dict[int, bool],
    sizes: list[int],
    n_trials: int = 500,
    seed: int = 0,
    alpha: float = 0.05,
) -> list[dict]:
    if a.keys() != b.keys() or not a:
        raise ValueError("Pass vectors must have the same non-empty item ids")
    ids = sorted(a)
    rng = random.Random(seed)
    output = []
    for size in sizes:
        if size > len(ids):
            raise ValueError(f"Sample size {size} exceeds {len(ids)} items")
        regression_count = 0
        significant_count = 0
        for _ in range(n_trials):
            sampled = rng.sample(ids, size)
            a_only = sum(a[item_id] and not b[item_id] for item_id in sampled)
            b_only = sum(b[item_id] and not a[item_id] for item_id in sampled)
            p_value = _exact_p_value(a_only, b_only)
            rate_a = sum(a[item_id] for item_id in sampled) / size
            rate_b = sum(b[item_id] for item_id in sampled) / size
            if p_value < alpha:
                significant_count += 1
                if rate_b < rate_a:
                    regression_count += 1
        output.append(
            {
                "size": size,
                "rate_regression": regression_count / n_trials,
                "rate_any_significant": significant_count / n_trials,
            }
        )
    return output


def run_gate(
    baseline_path: Path,
    candidate_path: Path,
    accepted: dict[int, list[str]],
    alpha: float = 0.05,
    min_drop: float = 0.0,
) -> tuple[int, str]:
    baseline = pass_vector(load_results(baseline_path), accepted)
    candidate = pass_vector(load_results(candidate_path), accepted)
    comparison = paired_comparison(baseline, candidate)
    decision = decide(comparison, alpha, min_drop)
    message = (
        f"Pass rate: baseline {comparison['pass_a']:.1%}, candidate "
        f"{comparison['pass_b']:.1%}\n"
        f"Difference (candidate - baseline): {comparison['diff']:.1%} "
        f"(95% CI {comparison['ci_low']:.1%} to {comparison['ci_high']:.1%})\n"
        f"Discordant pairs: baseline only {comparison['a_only']}, candidate "
        f"only {comparison['b_only']}\n"
        f"Exact p-value: {comparison['p_value']:.6g}\nDecision: {decision}"
    )
    return (1 if decision == "regression" else 0), message
