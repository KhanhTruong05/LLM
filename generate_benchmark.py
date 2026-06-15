from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path
from typing import Any

from build_all import merge_jsonl_files
from src.conversion.convert_vianli import convert_vianli
from src.conversion.convert_viquad import convert_viquad
from src.conversion.convert_vsfc import convert_vsfc
from src.variations.hard_negative import hard_negative_samples
from src.variations.noisy import noisy_samples
from src.variations.paraphrase import paraphrase_samples


DEFAULT_OUTPUT_DIR = Path("data/vietnamese_ppe")
MODE_SIZES = {
    "demo": {"max_per_label": 2, "max_viquad": 6},
    "medium": {"max_per_label": 50, "max_viquad": 150},
    "full": {"max_per_label": None, "max_viquad": None},
}


def generate_benchmark(
    mode: str,
    output_dir: str | Path = DEFAULT_OUTPUT_DIR,
    seed: int = 42,
    split: str = "train",
    resume: bool = False,
) -> dict[str, Any]:
    if mode not in MODE_SIZES:
        raise ValueError(f"Unknown mode {mode!r}. Expected one of: {', '.join(MODE_SIZES)}")

    output = Path(output_dir) / mode
    output.mkdir(parents=True, exist_ok=True)
    sizes = MODE_SIZES[mode]

    clean_paths = {
        "vianli": output / "vianli_clean.jsonl",
        "vsfc": output / "vsfc_clean.jsonl",
        "viquad": output / "viquad_clean.jsonl",
    }

    if not (resume and all(path.exists() for path in clean_paths.values())):
        convert_vianli(
            output_path=clean_paths["vianli"],
            split=split,
            max_per_label=sizes["max_per_label"],
            seed=seed,
        )
        convert_vsfc(
            output_path=clean_paths["vsfc"],
            split=split,
            max_per_label=sizes["max_per_label"],
            seed=seed + 1,
        )
        convert_viquad(
            output_path=clean_paths["viquad"],
            split=split,
            max_samples=sizes["max_viquad"],
            seed=seed + 2,
        )

    clean_samples = []
    for path in clean_paths.values():
        clean_samples.extend(load_jsonl(path))

    variations = {
        "clean": clean_samples,
        "paraphrase": paraphrase_samples(clean_samples),
        "noisy": noisy_samples(clean_samples),
        "hard_negative": hard_negative_samples(clean_samples),
    }
    variation_paths = []
    for name, samples in variations.items():
        path = output / f"{name}.jsonl"
        write_jsonl(path, samples)
        variation_paths.append(path)

    aggregate_path = output / f"vietnamese_dynamic_ppe_{mode}.jsonl"
    stats = merge_jsonl_files(variation_paths, aggregate_path)
    stats["mode"] = mode
    stats["output_dir"] = str(output)
    stats["aggregate_path"] = str(aggregate_path)
    stats["chosen_distribution"] = dict(Counter(sample.get("chosen", "unknown") for sample in load_jsonl(aggregate_path)))
    return stats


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


def write_jsonl(path: str | Path, rows: list[dict[str, Any]]) -> None:
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Generate Vietnamese Dynamic PPE JSONL checkpoints.")
    parser.add_argument("--mode", choices=sorted(MODE_SIZES), default="demo", help="Benchmark size.")
    parser.add_argument("--output-dir", default=str(DEFAULT_OUTPUT_DIR), help="Base output directory.")
    parser.add_argument("--seed", type=int, default=42, help="Fixed random seed.")
    parser.add_argument("--split", default="train", help="Dataset split to load.")
    parser.add_argument("--resume", action="store_true", help="Reuse existing clean JSONL files if present.")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    stats = generate_benchmark(
        mode=args.mode,
        output_dir=args.output_dir,
        seed=args.seed,
        split=args.split,
        resume=args.resume,
    )
    print(json.dumps(stats, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
