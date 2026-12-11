"""Restore training views in the order recorded for each original question."""
import json
from collections import defaultdict
from pathlib import Path

from frozen_panel import ROOT, source_path, text_samples, visual_samples
from scripts.data import convert


def build_lookup(folder):
    inputs = json.loads((folder / "inputs.json").read_text())
    reference = {(r["domain"], r["base_id"]): r["input"] for r in inputs}
    panel = json.loads((ROOT / "results/PANEL.json").read_text())
    groups = defaultdict(list)
    for domain, info in panel["datasets"].items():
        if domain == "finqa":
            finance = json.loads((folder / "finance_sources.json").read_text())
            sources = (text_samples(domain, source_path("finqa_" + split, meta), split)
                       for split, meta in finance.items())
        else:
            path = source_path(domain, info)
            sources = [text_samples(domain, path, "test") if domain == "lawqa" else visual_samples(domain, path)]
        for samples in sources:
            for sample in samples:
                key = (domain, sample.base_id)
                if key in reference:
                    groups[key].append(convert(domain, sample))
    lookup = {}
    for key, hashes in reference.items():
        variants = {v.fingerprint(): (v, gold) for v, gold in groups[key]}
        lookup[key] = [variants[h] for h in hashes]
    return lookup


if __name__ == "__main__":
    print("Verified training, calibration and diagnostic inputs for", len(build_lookup(ROOT / "raw/training")), "base questions")
