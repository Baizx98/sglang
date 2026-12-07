"""Aggregate physical LRU/LFU replay and transfer calibration choices unchanged."""

import argparse
from collections import defaultdict
import csv
import json
from pathlib import Path

from horizonkv_activation_cache import export, save
from horizonkv_live_lru_lfu import FREQUENCY, HYBRIDS


WORKLOADS = ("swe-main", "swe-holdout", "chat", "qasper")
FAMILIES = {
    "lfu": tuple(p.name for p in FREQUENCY),
    "quota": tuple(p.name for p in HYBRIDS if p.quota),
    "credit": tuple(p.name for p in HYBRIDS if p.credit_quarters),
}
KEYS = ("policy", "nominal_rows", "effective_rows", "extra_bytes_per_layer", "prefetch_width")


def add(total, row, fields):
    for field in fields:
        total[field] += int(row[field])


def reduce(paths):
    summary = defaultdict(lambda: defaultdict(int))
    layers = defaultdict(lambda: defaultdict(int))
    for path in paths:
        with path.open() as stream:
            reader = csv.DictReader(stream)
            metrics = [field for field in reader.fieldnames if field not in
                       (*KEYS, "layer", "phase", "batch", "live_verified")]
            for row in reader:
                p, n, e, extra, width = (row[key] for key in KEYS)
                setting = (p, int(n), int(e), int(extra), int(width))
                add(summary["full", setting], row, metrics)
                if row["phase"] == "occupied":
                    add(summary["occupied", setting], row, metrics)
                    add(layers[int(row["layer"]), setting], row, metrics)
                    add(summary[f"occupied-b{row['batch']}", setting], row, metrics)
    return summary, layers


def h2d(row):
    return row["prefetch"] + row["demand"]


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", type=Path)
    ap.add_argument("out", type=Path)
    cfg = ap.parse_args()
    results = {}
    for workload in WORKLOADS:
        root = cfg.runs / workload
        manifest = json.loads((root / "manifest.json").read_text())
        verified = manifest["verified_frames"]
        assert verified == manifest["model_steps"] * manifest["layer_count"]
        results[workload] = reduce([root / "layer-batch.csv", root / "recency-layer-batch.csv"])
    calibration = results["swe-main"][0]
    picked = {}
    selected = []
    for (view, setting), row in calibration.items():
        p, n, _, _, width = setting
        if view == "occupied" and p == "lru":
            costs = {k[1][0]: h2d(r) for k, r in calibration.items()
                     if k[0] == view and k[1][1] == n and k[1][4] == width}
            picked[n, width] = {
                name: min(policies, key=lambda policy: (costs[policy], policy))
                for name, policies in FAMILIES.items()
            }
            selected.append(dict(nominal_rows=n, prefetch_width=width,
                                 **picked[n, width]))
    compact, aggregate = [], []
    for workload, (totals, layers) in results.items():
        baseline = {(view, n, width): row for (view, (p, n, _, _, width)), row
                    in totals.items() if p == "lru"}
        for (view, (p, n, e, extra, width)), row in sorted(totals.items()):
            primary = h2d(baseline[view, n, width])
            assert row["selected"] == baseline[view, n, width]["selected"]
            choice = next((family for family, policy in picked[n, width].items() if policy == p), "")
            aggregate.append(dict(workload=workload, view=view, policy=p, selected_family=choice,
                                  nominal_rows=n, effective_rows=e, extra_bytes_per_layer=extra,
                                  prefetch_width=width, **row, h2d=h2d(row),
                                  delta_h2d_pct=100 * (h2d(row) / primary - 1)))
        for (layer, (p, n, e, extra, width)), row in sorted(layers.items()):
            choice = next((family for family, policy in picked[n, width].items() if policy == p), "")
            if p in ("lru", "lru-incumbent") or choice:
                compact.append(dict(workload=workload, layer=layer, policy=p, selected_family=choice,
                                    nominal_rows=n, effective_rows=e, prefetch_width=width,
                                    extra_bytes_per_layer=extra, **row, h2d=h2d(row)))
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out / "summary.csv", aggregate)
    export(cfg.out / "occupied-by-layer.csv", compact)
    save(cfg.out / "calibration.json", sorted(selected, key=lambda x: (x["nominal_rows"], x["prefetch_width"])))


if __name__ == "__main__":
    main()
