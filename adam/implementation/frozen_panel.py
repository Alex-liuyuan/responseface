"""Reconstruct the published input views from the four source datasets."""
from collections import defaultdict
from functools import partial
import csv
import hashlib
import json
import os
from pathlib import Path
import sys

from app.experiment.g7 import dataset
from app.experiment.g7.fig4a.text_data import load_text_samples
from scripts.data import convert

ROOT = Path(__file__).resolve().parents[1]


def text_samples(domain, path, split):
    return load_text_samples(dataset_id=domain, dataset_path=path, split=split,
                             limit=None, offset=0, selection="sequential", sample_seed=20261127)


def visual_samples(domain, path):
    if domain == "mmstar":
        rows = dataset._iter_mmstar_rows(path, include_image=True)
        for row in rows:
            yield dataset._build_mmstar_sample(row, *dataset._parse_mmstar_index(row["index"]))
        return
    csv.field_size_limit(sys.maxsize)
    with path.open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream, delimiter="\t"))
    images = {row["index"]: row["image"] for row in rows if not row["image"].isdigit()}
    for row in rows:
        if row["image"].isdigit():
            row["image"] = images[row["image"]]
        yield dataset._build_mmbench_sample(row, *dataset._parse_index(row["index"]))


def source_path(domain, info):
    folder = Path(os.environ.get("ADMA_DATA_DIR", ROOT / "data"))
    path = Path(os.environ.get("ADMA_" + domain.upper(), folder / info["filename"]))
    with path.open("rb") as stream:
        sha = hashlib.file_digest(stream, "sha256").hexdigest()
    if sha != info["sha256"]:
        raise ValueError(f"Source hash mismatch for {domain}: {path}")
    return path


def restore(manifest):
    required = {(e["domain"], e["base_id"]) for e in manifest["panel"]}
    groups = defaultdict(list)
    for domain, info in manifest["sources"]["datasets"].items():
        path = source_path(domain, info)
        if domain in {"lawqa", "finqa"}:
            samples = text_samples(domain, path, "test" if domain == "lawqa" else "train")
        else:
            samples = visual_samples(domain, path)
        for sample in samples:
            key = (domain, sample.base_id)
            if key in required:
                groups[key].append(convert(domain, sample))
    result = []
    for row in manifest["panel"]:
        views = groups[row["domain"], row["base_id"]]
        if [view.fingerprint() for view, _ in views] != row["input"]:
            raise ValueError(f"Input fingerprint mismatch for {row['domain']} {row['base_id']}")
        result.append(views)
    return result


if __name__ == "__main__":
    panel = restore(json.loads((ROOT / "raw/frozen/PROTOCOL.json").read_text()))
    print(f"Verified {len(panel)} base questions, {sum(map(len, panel))} input variants")
