import json
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass
from pathlib import Path

from reliab.cache import ResponseCache, cached_ask, make_key
from reliab.dataset import EvalItem
from reliab.llm import ask_model

@dataclass(frozen=True)
class RunResult:
    item_id: int
    question: str
    reference: str
    answer: str
    model: str
    context: str = ""
    answerable: bool = True
    prompt: str = ""

def run_eval(
    items: list[EvalItem],
    model: str,
    cache: ResponseCache | None = None,
    *,
    prompt_fn: Callable[[EvalItem], str] | None = None,
    min_interval: float = 0.0,
    sleep: Callable[[float], None] = time.sleep,
) -> list[RunResult]:
    results: list[RunResult] = []
    for item in items:
        prompt = item.question if prompt_fn is None else prompt_fn(item)
        cached = (
            cache is not None
            and cache.get(make_key(model, prompt, item.item_id)) is not None
        )
        if cache is None:
            answer = ask_model(prompt, model=model)
        else:
            answer = cached_ask(
                prompt, model=model, cache=cache, sample_id=item.item_id
            )
        if min_interval > 0 and cache is not None and not cached:
            sleep(min_interval)
        results.append(
            RunResult(
                item_id=item.item_id,
                question=item.question,
                reference=item.reference,
                answer=answer.strip(),
                model=model,
                context=item.context,
                answerable=item.answerable,
                prompt=prompt,
            )
        )
    return results

def save_results(results: list[RunResult], path: Path, *, overwrite: bool = False) -> None:
    if path.exists() and not overwrite:
        raise FileExistsError(f"Results file already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in results:
            f.write(json.dumps(asdict(r), ensure_ascii=False) + "\n")

def load_results(path: Path) -> list[RunResult]:
    results: list[RunResult] = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            data = json.loads(line)
            data.setdefault("context", "")
            data.setdefault("answerable", True)
            data.setdefault("prompt", "")
            results.append(RunResult(**data))
    return results
