import json
from dataclasses import asdict, dataclass
from pathlib import Path

from reliab.dataset import EvalItem
from reliab.llm import ask_model
from reliab.cache import ResponseCache, cached_ask

@dataclass(frozen=True)
class RunResult:
    item_id: int
    question: str
    reference: str
    answer: str
    model: str

def run_eval(
    items: list[EvalItem], model: str, cache: ResponseCache | None = None
) -> list[RunResult]:
    results: list[RunResult] = []
    for item in items:
        if cache is None:
            answer = ask_model(item.question, model=model)
        else:
            answer = cached_ask(
                item.question, model=model, cache=cache, sample_id=item.item_id
            )
        results.append(
            RunResult(
                item_id=item.item_id,
                question=item.question,
                reference=item.reference,
                answer=answer.strip(),
                model=model,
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
            results.append(RunResult(**json.loads(line)))
    return results
