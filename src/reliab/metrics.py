from collections import Counter
import random
from collections.abc import Callable


def agreement(a: list[str], b: list[str]) -> float:
    return sum(x == y for x, y in zip(a, b)) / len(a)


def cohen_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    observed = agreement(a, b)
    count_a = Counter(a)
    count_b = Counter(b)
    expected = sum(count_a[label] * count_b[label] for label in count_a) / (n * n)
    if expected == 1:
        return 1.0
    return (observed - expected) / (1 - expected)


def _validate_pair(a: list[str], b: list[str]) -> None:
    if not a or not b:
        raise ValueError("inputs must not be empty")
    if len(a) != len(b):
        raise ValueError("inputs must have equal lengths")


def confusion_counts(a: list[str], b: list[str]) -> dict[tuple[str, str], int]:
    _validate_pair(a, b)
    return dict(Counter(zip(a, b)))


def majority_baseline_agreement(labels: list[str]) -> float:
    if not labels:
        raise ValueError("labels must not be empty")
    return Counter(labels).most_common(1)[0][1] / len(labels)


def bootstrap_ci(
    metric: Callable[[list[str], list[str]], float],
    a: list[str],
    b: list[str],
    n_boot: int = 2000,
    seed: int = 0,
    alpha: float = 0.05,
) -> tuple[float, float]:
    _validate_pair(a, b)
    if n_boot <= 0:
        raise ValueError("n_boot must be positive")
    if not 0 < alpha < 1:
        raise ValueError("alpha must be between 0 and 1")
    rng = random.Random(seed)
    samples: list[float] = []
    for _ in range(n_boot):
        indices = [rng.randrange(len(a)) for _ in a]
        samples.append(metric([a[i] for i in indices], [b[i] for i in indices]))
    samples.sort()
    lower = (alpha / 2) * (n_boot - 1)
    upper = (1 - alpha / 2) * (n_boot - 1)

    def percentile(position: float) -> float:
        low = int(position)
        high = min(low + 1, n_boot - 1)
        weight = position - low
        return samples[low] * (1 - weight) + samples[high] * weight

    return percentile(lower), percentile(upper)
