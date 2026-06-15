from __future__ import annotations

import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any


DEFAULT_INPUT_PATH = Path("results/vietnamese_dynamic_ppe_results.csv")
DEFAULT_CSV_OUTPUT_PATH = Path("results/vietnamese_dynamic_ppe_metrics.csv")
DEFAULT_JSON_OUTPUT_PATH = Path("results/vietnamese_dynamic_ppe_metrics.json")
DEFAULT_PLOTS_DIR = Path("results/plots")


def load_results_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def compute_metrics(rows: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "overall_accuracy": _accuracy(rows),
        "accuracy_by_task": _accuracy_by(rows, "task"),
        "accuracy_by_variation": _accuracy_by(rows, "variation"),
        "accuracy_by_task_and_variation": _accuracy_by_pair(rows, "task", "variation"),
        "chosen_distribution": _distribution(rows, "chosen"),
        "predicted_distribution": _distribution(rows, "predicted"),
        "confusion_chosen_vs_predicted": _confusion(rows, "chosen", "predicted"),
        "consistency_score_by_task": _consistency_by_task(rows),
        "total": len(rows),
    }


def export_metrics(metrics: dict[str, Any], csv_output_path: str | Path, json_output_path: str | Path) -> None:
    csv_path = Path(csv_output_path)
    json_path = Path(json_output_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)

    with csv_path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["metric", "task", "variation", "label", "predicted", "value", "count"])
        writer.writeheader()
        _write_metric_rows(writer, metrics)

    json_path.write_text(json.dumps(metrics, ensure_ascii=False, indent=2), encoding="utf-8")


def summarize_results(
    input_path: str | Path = DEFAULT_INPUT_PATH,
    csv_output_path: str | Path = DEFAULT_CSV_OUTPUT_PATH,
    json_output_path: str | Path = DEFAULT_JSON_OUTPUT_PATH,
    plots_dir: str | Path | None = None,
) -> dict[str, Any]:
    rows = load_results_csv(input_path)
    metrics = compute_metrics(rows)
    export_metrics(metrics, csv_output_path, json_output_path)
    if plots_dir is not None:
        export_plots(rows, metrics, plots_dir)
    return metrics


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Summarize Vietnamese Dynamic PPE evaluation results.")
    parser.add_argument("--input", default=str(DEFAULT_INPUT_PATH), help="Detailed evaluation CSV path.")
    parser.add_argument("--csv-output", default=str(DEFAULT_CSV_OUTPUT_PATH), help="Metrics CSV output path.")
    parser.add_argument("--json-output", default=str(DEFAULT_JSON_OUTPUT_PATH), help="Metrics JSON output path.")
    parser.add_argument("--plots-dir", default=str(DEFAULT_PLOTS_DIR), help="Directory for metric plots.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    metrics = summarize_results(
        input_path=args.input,
        csv_output_path=args.csv_output,
        json_output_path=args.json_output,
        plots_dir=args.plots_dir,
    )
    print(json.dumps(metrics, ensure_ascii=False, indent=2))


def _accuracy(rows: list[dict[str, str]]) -> dict[str, float | int]:
    total = len(rows)
    correct = sum(_as_bool(row.get("correct", "")) for row in rows)
    return {
        "accuracy": correct / total if total else 0.0,
        "correct": correct,
        "total": total,
    }


def _accuracy_by(rows: list[dict[str, str]], column: str) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        groups[row.get(column, "") or "unknown"].append(row)
    return {key: _accuracy(group) for key, group in sorted(groups.items())}


def _accuracy_by_pair(
    rows: list[dict[str, str]],
    first_column: str,
    second_column: str,
) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        first = row.get(first_column, "") or "unknown"
        second = row.get(second_column, "") or "unknown"
        groups[f"{first}/{second}"].append(row)
    return {key: _accuracy(group) for key, group in sorted(groups.items())}


def _distribution(rows: list[dict[str, str]], column: str) -> dict[str, dict[str, float | int]]:
    counts = Counter((row.get(column, "") or "unknown").upper() for row in rows)
    total = sum(counts.values())
    return {
        key: {
            "count": count,
            "share": count / total if total else 0.0,
        }
        for key, count in sorted(counts.items())
    }


def _confusion(rows: list[dict[str, str]], expected_column: str, predicted_column: str) -> dict[str, int]:
    counts = Counter(
        (
            (row.get(expected_column, "") or "unknown").upper(),
            (row.get(predicted_column, "") or "unknown").upper(),
        )
        for row in rows
    )
    return {f"{chosen}->{predicted}": count for (chosen, predicted), count in sorted(counts.items())}


def _consistency_by_task(rows: list[dict[str, str]]) -> dict[str, dict[str, float | int]]:
    task_groups: dict[str, dict[str, list[bool]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        task = row.get("task", "") or "unknown"
        base_id = row.get("base_id", "") or row.get("id", "") or "unknown"
        task_groups[task][base_id].append(_as_bool(row.get("correct", "")))

    output: dict[str, dict[str, float | int]] = {}
    for task, base_groups in sorted(task_groups.items()):
        total_groups = len(base_groups)
        consistent_groups = sum(1 for values in base_groups.values() if len(set(values)) <= 1)
        output[task] = {
            "consistency_score": consistent_groups / total_groups if total_groups else 0.0,
            "consistent_groups": consistent_groups,
            "total_groups": total_groups,
        }
    return output


def _write_metric_rows(writer: csv.DictWriter, metrics: dict[str, Any]) -> None:
    overall = metrics["overall_accuracy"]
    writer.writerow(
        {
            "metric": "overall_accuracy",
            "task": "",
            "variation": "",
            "label": "",
            "predicted": "",
            "value": overall["accuracy"],
            "count": overall["total"],
        }
    )

    for task, values in metrics["accuracy_by_task"].items():
        writer.writerow(
            {
                "metric": "accuracy_by_task",
                "task": task,
                "variation": "",
                "label": "",
                "predicted": "",
                "value": values["accuracy"],
                "count": values["total"],
            }
        )

    for variation, values in metrics["accuracy_by_variation"].items():
        writer.writerow(
            {
                "metric": "accuracy_by_variation",
                "task": "",
                "variation": variation,
                "label": "",
                "predicted": "",
                "value": values["accuracy"],
                "count": values["total"],
            }
        )

    for key, values in metrics["accuracy_by_task_and_variation"].items():
        task, variation = key.split("/", 1)
        writer.writerow(
            {
                "metric": "accuracy_by_task_and_variation",
                "task": task,
                "variation": variation,
                "label": "",
                "predicted": "",
                "value": values["accuracy"],
                "count": values["total"],
            }
        )

    for label, values in metrics["chosen_distribution"].items():
        writer.writerow(
            {
                "metric": "chosen_distribution",
                "task": "",
                "variation": "",
                "label": label,
                "predicted": "",
                "value": values["share"],
                "count": values["count"],
            }
        )

    for label, values in metrics["predicted_distribution"].items():
        writer.writerow(
            {
                "metric": "predicted_distribution",
                "task": "",
                "variation": "",
                "label": label,
                "predicted": "",
                "value": values["share"],
                "count": values["count"],
            }
        )

    for key, count in metrics["confusion_chosen_vs_predicted"].items():
        chosen, predicted = key.split("->", 1)
        writer.writerow(
            {
                "metric": "confusion_chosen_vs_predicted",
                "task": "",
                "variation": "",
                "label": chosen,
                "predicted": predicted,
                "value": count,
                "count": count,
            }
        )

    for task, values in metrics["consistency_score_by_task"].items():
        writer.writerow(
            {
                "metric": "consistency_score_by_task",
                "task": task,
                "variation": "",
                "label": "",
                "predicted": "",
                "value": values["consistency_score"],
                "count": values["total_groups"],
            }
        )


def _as_bool(value: object) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().casefold() in {"true", "1", "yes", "y"}


def export_plots(rows: list[dict[str, str]], metrics: dict[str, Any], output_dir: str | Path) -> None:
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        return

    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)

    _plot_accuracy_map(
        metrics["accuracy_by_task"],
        output / "accuracy_by_task.png",
        "Accuracy by task",
        xlabel_rotation=20,
    )
    _plot_accuracy_map(
        metrics["accuracy_by_variation"],
        output / "accuracy_by_variation.png",
        "Accuracy by variation",
        xlabel_rotation=20,
    )
    _plot_distribution(metrics["chosen_distribution"], output / "chosen_distribution.png", "Chosen distribution")
    _plot_distribution(metrics["predicted_distribution"], output / "predicted_distribution.png", "Predicted distribution")
    _plot_confusion(metrics["confusion_chosen_vs_predicted"], output / "confusion_chosen_vs_predicted.png")


def _plot_accuracy_map(values: dict[str, dict[str, float | int]], path: Path, title: str, xlabel_rotation: int = 0) -> None:
    import matplotlib.pyplot as plt

    labels = list(values.keys())
    accuracies = [float(item["accuracy"]) for item in values.values()]
    fig, ax = plt.subplots(figsize=(max(6, len(labels) * 1.4), 4))
    ax.bar(labels, accuracies, color="#2f6f9f")
    ax.set_ylim(0, 1)
    ax.set_ylabel("Accuracy")
    ax.set_title(title)
    ax.tick_params(axis="x", rotation=xlabel_rotation)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_distribution(values: dict[str, dict[str, float | int]], path: Path, title: str) -> None:
    import matplotlib.pyplot as plt

    labels = list(values.keys())
    counts = [int(item["count"]) for item in values.values()]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.bar(labels, counts, color="#5d8f3f")
    ax.set_ylabel("Count")
    ax.set_title(title)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def _plot_confusion(values: dict[str, int], path: Path) -> None:
    import matplotlib.pyplot as plt

    labels = ["A", "B"]
    matrix = [[values.get(f"{chosen}->{predicted}", 0) for predicted in labels] for chosen in labels]
    fig, ax = plt.subplots(figsize=(4, 4))
    image = ax.imshow(matrix, cmap="Blues")
    ax.set_xticks(range(len(labels)), labels=labels)
    ax.set_yticks(range(len(labels)), labels=labels)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Chosen")
    ax.set_title("Chosen vs predicted")
    for row_index, row in enumerate(matrix):
        for col_index, value in enumerate(row):
            ax.text(col_index, row_index, str(value), ha="center", va="center")
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    main()
