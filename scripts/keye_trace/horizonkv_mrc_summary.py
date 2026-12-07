"""Compare held-out low-hit layers and replay fixed layer-capacity assignments."""

import argparse
from collections import defaultdict
import csv
import gzip
from pathlib import Path

from allocate_horizonkv_layer_budget import Option, allocate
from horizonkv_activation_cache import export


RULER = ("ruler-32k", "ruler-64k", "ruler-128k")
SWE = ("swe-main", "swe-holdout")
WORKLOADS = (*RULER, "longbench-v2", *SWE)
EVALUATIONS = (
    *((w, "calibration", w, "test") for w in RULER),
    ("ruler-128k", "calibration", "longbench-v2", "test-0"),
    ("ruler-128k", "calibration", "longbench-v2", "test-1"),
    ("swe-main", "physical", "swe-holdout", "physical"),
)
VIEWS = (("all", 0, 101), ("low", 0, 80), ("medium", 80, 90),
         ("high", 90, 101), ("under90", 0, 90), ("at_least95", 95, 101))
BASELINES = ("lru", "incumbent", "hash-order", "early-row", "lfu4", "lfu16")
NUMBERS = ("layer", "capacity", "effective_capacity", "extra_bytes_per_layer", "steps",
           "max_step_demand", "selected", "hits", "prefetch", "prefetch_used",
           "demand", "repeat", "reload", "evictions", "h2d")


def read(root):
    records = []
    for work in WORKLOADS:
        with (root / work / "mrc.csv").open() as stream:
            for row in csv.DictReader(stream):
                row.update({field: int(row[field]) for field in NUMBERS})
                records.append(row)
    return records


def evaluate(curves):
    index = {(r["workload"], r["wave"], r["layer"], r["capacity"], r["policy"]): r
             for r in curves if r["window"] == "steady"}
    assert len(index) == sum(r["window"] == "steady" for r in curves)
    gates, picks = [], []
    for train, train_wave, test, test_wave in EVALUATIONS:
        for cap in (1024, 2048, 3072, 4096, 5120, 6144, 7168, 7819, 8192, 10240, 12288):
            def get(work, wave, layer, policy):
                return index.get((work, wave, layer, cap, policy))
            for layer in range(48):
                baseline = get(test, test_wave, layer, "lru")
                train_lru = get(train, train_wave, layer, "lru")
                options = [get(train, train_wave, layer, p) for p in BASELINES]
                best = min((r for r in options if r), key=lambda row: row["h2d"])
                rank = get(train, train_wave, layer, "native-order")
                if (100 * train_lru["hits"] < 90 * train_lru["selected"]
                        and 100 * rank["h2d"] <= 98 * best["h2d"]):
                    gated = "native-order"
                else:
                    gated = "lru"
                decisions = (("frozen-best-baseline", best["policy"]), ("gated-native", gated))
                for policy, pick in decisions:
                    measured = get(test, test_wave, layer, pick)
                    assert measured["selected"] == baseline["selected"]
                    gates.append(dict(measured, policy=policy))
                    picks.append(dict(workload=test, wave=test_wave, capacity=cap, layer=layer,
                                      policy=policy, chosen=pick, calibration_workload=train,
                                      calibration_wave=train_wave, baseline_hits=train_lru["hits"],
                                      baseline_selected=train_lru["selected"]))
    return gates, picks, index


def aggregate(curves):
    groups = defaultdict(lambda: defaultdict(int))
    original = {(r["workload"], r["wave"], r["layer"], r["capacity"]): r for r in curves
                if r["policy"] == "lru" and r["window"] == "steady"}
    for r in curves:
        if r["window"] != "steady":
            continue
        work, wave, layer, cap, policy = (r[k] for k in ("workload", "wave", "layer", "capacity", "policy"))
        ref = original[work, wave, layer, cap]
        for label, low, high in VIEWS:
            if not low * ref["selected"] <= 100 * ref["hits"] < high * ref["selected"]:
                continue
            dst = groups[work, wave, cap, policy, label]
            dst["layers"] += 1
            dst["reference_h2d"] += ref["h2d"]
            dst["reference_hits"] += ref["hits"]
            dst["layer_h2d_wins"] += int(r["h2d"] < ref["h2d"])
            for field in ("selected", "hits", "h2d", "demand", "prefetch", "prefetch_used", "repeat", "reload"):
                dst[field] += r[field]
    return [dict(workload=key[0], wave=key[1], capacity=key[2], policy=key[3], hit_band=key[4], **v)
            for key, v in sorted(groups.items())]


def layer_budgets(index):
    grid = (1, 2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 24, 32)
    results, vectors = [], []
    for train, train_wave, test, test_wave in EVALUATIONS:
        def row(work, wave, layer, capacity):
            return index[work, wave, layer, capacity * 1024, "lru"]
        options = [[Option(cap, row(train, train_wave, layer, cap)["h2d"]) for cap in grid]
                   for layer in range(48)]
        # PP2 source stages keep their own fixed persistent HBM budget.
        stages = [(0, 48)] if train in SWE else [(0, 24), (24, 48)]
        for uniform in (2, 4, 6, 8, 12):
            picked = []
            for start, end in stages:
                size = end - start
                assigned = allocate(options[start:end], size * uniform)
                assert sum(assigned) <= size * uniform
                picked.extend(assigned)
            before, after, demand_before, demand_after = 0, 0, 0, 0
            for layer, cap in enumerate(picked):
                base, tuned = row(test, test_wave, layer, uniform), row(test, test_wave, layer, cap)
                before += base["h2d"]
                after += tuned["h2d"]
                demand_before += base["demand"]
                demand_after += tuned["demand"]
                vectors.append(dict(workload=test, wave=test_wave, uniform_rows=uniform*1024,
                                    layer=layer, allocated_rows=cap*1024))
            results.append(dict(workload=test, wave=test_wave, calibration_workload=train,
                                calibration_wave=train_wave, uniform_rows=uniform*1024,
                                total_rows=48*uniform*1024, allocated_rows=1024*sum(picked),
                                min_rows=1024*min(picked), max_rows=1024*max(picked),
                                uniform_h2d=before, allocated_h2d=after,
                                uniform_demand=demand_before, allocated_demand=demand_after))
    return results, vectors


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("out", type=Path)
    cfg = ap.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    curves = read(cfg.root)
    gated, picks, index = evaluate(curves)
    budget, vectors = layer_budgets(index)
    export(cfg.out / "capacity-summary.csv", aggregate(curves + gated))
    export(cfg.out / "frozen-gate.csv", picks)
    export(cfg.out / "layer-allocation.csv", budget)
    export(cfg.out / "layer-allocation-vectors.csv", vectors)
    with gzip.open(cfg.out / "capacity-by-layer.csv.gz", "wt", newline="") as stream:
        writer = csv.DictWriter(stream, list(curves[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(curves + gated)


if __name__ == "__main__":
    main()
