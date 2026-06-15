from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any


DEFAULT_INPUT_DIR = Path("data/vietnamese_ppe")
DEFAULT_OUTPUT_PATH = DEFAULT_INPUT_DIR / "vietnamese_all_variations.jsonl"


def discover_jsonl_files(input_dir: str | Path, output_path: str | Path) -> list[Path]:
    input_path = Path(input_dir)
    aggregate_path = Path(output_path)
    if not input_path.exists():
        return []

    return sorted(
        path
        for path in input_path.glob("*.jsonl")
        if path.resolve() != aggregate_path.resolve()
    )


def merge_jsonl_files(files: list[Path], output_path: str | Path) -> dict[str, Any]:
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)

    task_counts: Counter[str] = Counter()
    variation_counts: Counter[str] = Counter()
    task_variation_counts: Counter[tuple[str, str]] = Counter()
    total = 0

    with output.open("w", encoding="utf-8") as writer:
        for file_path in files:
            with file_path.open("r", encoding="utf-8-sig") as reader:
                for line_number, line in enumerate(reader, start=1):
                    stripped = line.strip()
                    if not stripped:
                        continue
                    try:
                        sample = json.loads(stripped)
                    except json.JSONDecodeError as exc:
                        raise ValueError(f"Invalid JSON in {file_path}:{line_number}: {exc}") from exc

                    task = str(sample.get("task") or "unknown")
                    variation = str(sample.get("variation") or "unknown")
                    task_counts[task] += 1
                    variation_counts[variation] += 1
                    task_variation_counts[(task, variation)] += 1
                    total += 1
                    writer.write(json.dumps(sample, ensure_ascii=False) + "\n")

    return {
        "total": total,
        "files": [str(path) for path in files],
        "by_task": dict(sorted(task_counts.items())),
        "by_variation": dict(sorted(variation_counts.items())),
        "by_task_and_variation": {
            f"{task}/{variation}": count
            for (task, variation), count in sorted(task_variation_counts.items())
        },
    }


def build_all(
    input_dir: str | Path = DEFAULT_INPUT_DIR,
    output_path: str | Path = DEFAULT_OUTPUT_PATH,
) -> dict[str, Any]:
    files = discover_jsonl_files(input_dir, output_path)
    return merge_jsonl_files(files, output_path)


def print_statistics(stats: dict[str, Any], output_path: str | Path) -> None:
    print(f"Output: {output_path}")
    print(f"Files merged: {len(stats['files'])}")
    print(f"Total samples: {stats['total']}")

    print("\nBy task:")
    _print_counter(stats["by_task"])

    print("\nBy variation:")
    _print_counter(stats["by_variation"])

    print("\nBy task and variation:")
    _print_counter(stats["by_task_and_variation"])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Merge Vietnamese PPE variation JSONL files.")
    parser.add_argument("--input-dir", default=str(DEFAULT_INPUT_DIR), help="Directory containing JSONL files.")
    parser.add_argument("--output", default=str(DEFAULT_OUTPUT_PATH), help="Merged output JSONL path.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stats = build_all(input_dir=args.input_dir, output_path=args.output)
    print_statistics(stats, args.output)


def _print_counter(counter: dict[str, int]) -> None:
    if not counter:
        print("  (none)")
        return
    for key, count in counter.items():
        print(f"  {key}: {count}")


if __name__ == "__main__":
    main()
