from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any, Callable, Protocol

from metrics import summarize_results
from src.evaluation.judge_model import MODEL_NAME, make_scorer, score_response


DEFAULT_INPUT_PATH = Path("data/vietnamese_ppe/vietnamese_all_variations.jsonl")
DEFAULT_OUTPUT_PATH = Path("results/vietnamese_dynamic_ppe_results.csv")
DEFAULT_METRICS_CSV_PATH = Path("results/vietnamese_dynamic_ppe_metrics.csv")
DEFAULT_METRICS_JSON_PATH = Path("results/vietnamese_dynamic_ppe_metrics.json")
DEFAULT_PLOTS_DIR = Path("results/plots")

ScoreFn = Callable[[str, str], float]


class BatchScoreFn(Protocol):
    def __call__(self, prompt: str, response: str) -> float: ...

    def score_many(self, items: list[tuple[str, str]]) -> list[float]: ...


def load_jsonl(path: str | Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8-sig") as handle:
        for line_number, line in enumerate(handle, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            try:
                rows.append(json.loads(stripped))
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}:{line_number}: {exc}") from exc
    return rows


def evaluate_samples(samples: list[dict[str, Any]], scorer: ScoreFn = score_response) -> list[dict[str, Any]]:
    results: list[dict[str, Any]] = []
    if hasattr(scorer, "score_many"):
        pairs: list[tuple[str, str]] = []
        for sample in samples:
            prompt = str(sample.get("prompt", ""))
            pairs.append((prompt, str(sample.get("response_a", ""))))
            pairs.append((prompt, str(sample.get("response_b", ""))))
        scores = scorer.score_many(pairs)  # type: ignore[attr-defined]
    else:
        scores = []

    for sample in samples:
        prompt = str(sample.get("prompt", ""))
        response_a = str(sample.get("response_a", ""))
        response_b = str(sample.get("response_b", ""))
        chosen = str(sample.get("chosen") or sample.get("preferred") or "A").upper()

        if scores:
            score_a = scores[len(results) * 2]
            score_b = scores[len(results) * 2 + 1]
        else:
            score_a = scorer(prompt, response_a)
            score_b = scorer(prompt, response_b)
        predicted = "A" if score_a >= score_b else "B"

        results.append(
            {
                "id": sample.get("id", ""),
                "base_id": sample.get("base_id", sample.get("source_id", "")),
                "task": sample.get("task", ""),
                "variation": sample.get("variation", sample.get("variation_id", "")),
                "prompt": prompt,
                "response_a": response_a,
                "response_b": response_b,
                "chosen": chosen,
                "score_a": score_a,
                "score_b": score_b,
                "predicted": predicted,
                "correct": predicted == chosen,
            }
        )
    return results


def export_results_csv(results: list[dict[str, Any]], output_path: str | Path) -> None:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    fieldnames = [
        "id",
        "base_id",
        "task",
        "variation",
        "prompt",
        "response_a",
        "response_b",
        "chosen",
        "score_a",
        "score_b",
        "predicted",
        "correct",
    ]
    with output.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)


def evaluate_file(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
    scorer: ScoreFn = score_response,
    metrics_csv_path: str | Path | None = None,
    metrics_json_path: str | Path | None = None,
    plots_dir: str | Path | None = None,
) -> dict[str, float | int]:
    samples = load_jsonl(input_path)
    results = evaluate_samples(samples, scorer=scorer)
    export_results_csv(results, output_path)
    total = len(results)
    correct = sum(bool(row["correct"]) for row in results)
    accuracy = correct / total if total else 0.0
    if metrics_csv_path or metrics_json_path:
        summarize_results(
            input_path=output_path,
            csv_output_path=metrics_csv_path or DEFAULT_METRICS_CSV_PATH,
            json_output_path=metrics_json_path or DEFAULT_METRICS_JSON_PATH,
            plots_dir=plots_dir,
        )
    return {
        "total": total,
        "correct": correct,
        "accuracy": accuracy,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Evaluate Vietnamese Dynamic PPE JSONL data.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Input JSONL path.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Detailed CSV output path.")
    parser.add_argument("--model-name", default=MODEL_NAME, help="Zero-shot NLI judge model name.")
    parser.add_argument("--batch-size", type=int, default=16, help="Zero-shot inference batch size.")
    parser.add_argument("--metrics-csv", default=str(DEFAULT_METRICS_CSV_PATH), help="Metrics CSV output path.")
    parser.add_argument("--metrics-json", default=str(DEFAULT_METRICS_JSON_PATH), help="Metrics JSON output path.")
    parser.add_argument("--plots-dir", default=str(DEFAULT_PLOTS_DIR), help="Directory for metric plots.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    summary = evaluate_file(
        input_path=args.input,
        output_path=args.output,
        scorer=make_scorer(args.model_name, batch_size=args.batch_size),
        metrics_csv_path=args.metrics_csv,
        metrics_json_path=args.metrics_json,
        plots_dir=args.plots_dir,
    )
    print(
        json.dumps(
            {
                "input": args.input,
                "output": args.output,
                "metrics_csv": args.metrics_csv,
                "metrics_json": args.metrics_json,
                "plots_dir": args.plots_dir,
                "model_name": args.model_name,
                "batch_size": args.batch_size,
                **summary,
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
