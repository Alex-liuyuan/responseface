from __future__ import annotations

import argparse
import json
from pathlib import Path

from datasets import load_dataset


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download the CaseHold law QA dataset into input/lawQA/raw."
    )
    parser.add_argument(
        "--output-dir",
        default="input/lawQA/raw",
        help="Directory to store normalized jsonl splits.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    dataset = load_dataset("casehold/casehold", "all")
    split_map = {
        "train": "train",
        "validation": "dev",
        "test": "test",
    }

    for source_split, target_split in split_map.items():
        output_path = output_dir / f"{target_split}.jsonl"
        with output_path.open("w", encoding="utf-8") as f:
            for row in dataset[source_split]:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"saved {source_split} -> {output_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
