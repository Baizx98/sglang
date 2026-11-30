"""Select policies on calibration units and publish unseen paired results."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import export

COUNTS = ("requests", "demand_loads", "prefetch_loads", "repeated_h2d",
          "reload_after_eviction", "unused_evicted", "unused_at_end",
          "displaced_demand", "rescued_demand")
REFERENCE = ("lru", "lru-hit", "lru2", "lru-touch", "lfu")
HINT = ("lfu-pred", "lfu-issued", "lfu-rankissued", "lfu-guard-pred", "lfu-guard-issued")
BASE_POLICY = "lfu:16:0"
STEP_PREDICTION = "lfu-pred:16:0.5"


def read(root):
    tables = defaultdict(lambda: defaultdict(lambda: defaultdict(dict)))
    coverage = {}
    with (root / "cells.csv").open() as file:
        for row in csv.DictReader(file):
            dataset = row["dataset"]
            length = row["length"] if dataset.startswith("RULER") else "all"
            panel = (dataset, length, int(row["batch"]), int(row["capacity_per_request"]),
                     int(row["budget"]))
            key = (row["unit"], int(row["layer"]))
            group = tables[panel][(row["split"], row["view"])][key]
            policy = row["policy"]
            result = np.array([int(row[x]) for x in COUNTS], dtype=np.int64)
            group[policy] = group.get(policy, 0) + result
            coverage[panel, row["split"], row["unit"], int(row["layer"]), row["turn"]] = (
                int(row["topm_hits"]), int(row["topm_demand"]))
    return tables, coverage


def group_by_unit(rows, choice, baseline, layer=None):
    result = defaultdict(lambda: np.zeros((2, len(COUNTS)), dtype=np.int64))
    for (unit, level), values in rows.items():
        if layer is not None and level != layer:
            continue
        selected = choice if isinstance(choice, str) else choice[level]
        reference = baseline if isinstance(baseline, str) else baseline[level]
        result[unit][0] += values[reference]
        result[unit][1] += values[selected]
    return np.stack([result[unit] for unit in sorted(result)])


def choose(rows, families, layer=None):
    costs = defaultdict(int)
    for (_, level), values in rows.items():
        if layer is not None and level != layer:
            continue
        for policy, counts in values.items():
            if policy.split(":")[0] in families:
                costs[policy] += int(counts[1] + counts[2])
    return min(costs, key=lambda label: (costs[label], label))


def report(panel, group, label, selected, reference, view, rng, level=None):
    pairs = group_by_unit(group, selected, reference, level)
    base, result = pairs.sum(axis=0)
    traffic = pairs[:, :, 1] + pairs[:, :, 2]
    boot = rng.integers(0, len(traffic), size=(2000, len(traffic)))
    h2d = traffic[boot].sum(axis=1)
    proportions = 1 - h2d[:, 1] / h2d[:, 0]
    dataset, length, batch, capacity, issue = panel
    def policy(v):
        return v if isinstance(v, str) else "|".join(f"{k}={p}" for k, p in sorted(v.items()))
    return dict(dataset=dataset, length=length, batch=batch, capacity=capacity, issue=issue,
        view=view, layer=level if level is not None else "all", comparison=label,
        policy=policy(selected), reference=policy(reference), units=len(pairs),
        saved=1 - (result[1] + result[2]) / (base[1] + base[2]),
        low=float(np.quantile(proportions, .025)), high=float(np.quantile(proportions, .975)),
        **dict(zip(COUNTS, map(int, result), strict=True)),
        **{f"ref_{name}": int(count) for name, count in zip(COUNTS, base, strict=True)})


def compare(root, output):
    tables, coverage = read(root)
    rng = np.random.default_rng(20261130)
    pooled, by_layer = [], []
    for panel, rows in sorted(tables.items()):
        actual = ("sensitivity", "all") in rows
        issue = panel[-1]
        if actual:
            group = rows["sensitivity", "all"]
            for policy in sorted(next(iter(group.values()))):
                pooled.append(report(panel, group, "recorded", policy, "lru:1:0", "all", rng))
            continue
        calibration, test = rows["calibration", "all"], rows["test", "all"]
        assert not ({x[0] for x in calibration} & {x[0] for x in test})
        baseline = choose(calibration, REFERENCE)
        layers = sorted({key[1] for key in calibration})
        strongest = REFERENCE + HINT + ("lfu-guard",)
        chosen = choose(calibration, strongest)
        layer_base = {l: choose(calibration, REFERENCE, l) for l in layers}
        layer_policy = {l: choose(calibration, strongest, l) for l in layers}
        choices = [
            ("ordinary-lru", "lru:1:0", baseline),
            ("hit-priority-lru", "lru-hit:1:0", baseline),
            ("step-lfu", choose(calibration, ("lfu",)), baseline),
            ("topm-only", "pred:1:0", baseline),
            ("full-topm", choose(calibration, ("lfu-pred",)), baseline),
            ("guard-only", "lfu-guard:16:0", BASE_POLICY),
            ("guard-vs-strong", "lfu-guard:16:0", baseline),
            ("guard-full", "lfu-guard-pred:16:2", "lfu-pred:16:2"),
            ("calibrated-best", chosen, baseline),
            ("per-layer-best", layer_policy, layer_base),
            ("per-layer-history", layer_base, baseline),
            ("matched-full-topm", STEP_PREDICTION, BASE_POLICY),
        ]
        if issue > 0:
            choices += [
                ("issued-binary", choose(calibration, ("lfu-issued",)), baseline),
                ("guard-issued", "lfu-guard-issued:16:2", "lfu-issued:16:2"),
            ]
            for weight in (0.5, 2):
                w = f"{weight:g}"
                binary = f"lfu-issued:16:{w}"
                ranked = f"lfu-rankissued:16:{w}"
                choices.extend([
                    (f"matched-issued-{w}", binary, BASE_POLICY),
                    (f"matched-rank-{w}", ranked, binary),
                    (f"matched-extra-{w}", f"lfu-pred:16:{w}", ranked),
                ])
        if panel[0] != "RULER":
            choices.extend([
                ("turn-only", "turn:1:0", baseline),
                ("role-only", "role:1:0", baseline),
                ("matched-turn", "lfu-turn:16:0:2", BASE_POLICY),
                ("matched-role", "lfu-role:16:0:2", BASE_POLICY),
                ("matched-full-turn", "lfu-pred-turn:16:0.5:2", STEP_PREDICTION),
                ("matched-full-role", "lfu-pred-role:16:0.5:2", STEP_PREDICTION),
                ("turn-over-strong",
                 choose(calibration, ("lfu-turn", "lfu-pred-turn")), chosen),
            ])
        views = ("all", "first4") if ("test", "first4") in rows else ("all",)
        for view in views:
            group = rows["test", view]
            for name, policy, ref in choices:
                pooled.append(report(panel, group, name, policy, ref, view, rng))
                for layer in layers:
                    by_layer.append(report(panel, group, name, policy, ref, view, rng, layer))
    output.mkdir(parents=True, exist_ok=True)
    export(output / "summary.csv", pooled)
    if by_layer:
        export(output / "by-layer.csv", by_layer)
    aggregated = defaultdict(lambda: [0, 0])
    for (panel, split, _, layer, _), (n, d) in coverage.items():
        group = aggregated[(*panel, split, layer)]
        group[0] += n
        group[1] += d
    export(output / "candidate-quality.csv", [
        dict(dataset=k[0], length=k[1], batch=k[2], capacity=k[3], issue=k[4], split=k[5],
             layer=k[6], topm_hits=x, topm_demand=y) for k, (x, y) in sorted(aggregated.items())])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    compare(opts.root, opts.output)
