"""Freeze layer budgets on calibration traces and score them on holdout traces."""

import argparse
from collections import defaultdict
import csv
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_layer_budget import CAPACITIES, TOTALS


STRATA = ("dataset", "length", "batch", "issue")
KEY_FIELDS = (*STRATA, "split", "layer", "capacity_per_request", "policy")
HISTORY = ("lru", "lru-hit", "lfu4", "lfu16")
UNIFORM = (2048, 4096, 8192)
ONLINE_ARMS = ("A", "B", "C", "D", "step-uniform", "guard-uniform", "guard-allocated",
               "history-pp2-allocated", "guard-pp2-allocated")
SEED = 20261201
BOOTSTRAPS = 2000


@dataclass(frozen=True)
class Option:
    capacity: int
    h2d: int


def allocate(curves, budget):
    """Solve discrete multiple-choice allocation without convexity assumptions."""
    minimum = [min(p.capacity for p in curve) for curve in curves]
    extra = budget - sum(minimum)
    if extra < 0:
        raise ValueError("Budget cannot cover one option per layer")
    costs = {0: 0}
    parents = []
    for curve, low in zip(curves, minimum, strict=True):
        next_costs, back = {}, {}
        for point in sorted(curve, key=lambda p: p.capacity):
            for used, cost in costs.items():
                new_used = used + point.capacity - low
                if new_used > extra:
                    continue
                new_cost = cost + point.h2d
                if new_cost < next_costs.get(new_used, float("inf")):
                    next_costs[new_used] = new_cost
                    back[new_used] = used, point.capacity
        costs = next_costs
        parents.append(back)
    used = min(costs, key=lambda n: (costs[n], n))
    capacities = []
    for back in reversed(parents):
        used, cap = back[used]
        capacities.append(cap)
    return tuple(reversed(capacities))


def parse(row):
    for field in (*KEY_FIELDS, *TOTALS, "bytes_per_row"):
        if field not in ("dataset", "split", "policy"):
            row[field] = int(row[field]) if row[field] != "" else None
    return row


def read(path):
    with path.open(newline="") as stream:
        yield from (parse(r) for r in csv.DictReader(stream))


def transfers(row):
    return row["demand_loads"] + row["prefetch_loads"]


def allocate_fixed_stages(curves, rows_per_layer):
    # Each half owns its own storage budget, as in the measured PP2 model layout.
    half = len(curves) // 2
    return (allocate(curves[:half], half * rows_per_layer) +
            allocate(curves[half:], (len(curves) - half) * rows_per_layer))


def summarize(plan, rows):
    out = {x: plan[x] for x in (*STRATA, "split", "budget_rows_per_request", "arm")}
    for x in TOTALS:
        out[x] = None if rows[0][x] is None else sum(r[x] for r in rows)
    out["bytes_per_row"] = rows[0]["bytes_per_row"]
    used = sum(r["capacity_per_request"] for r in rows)
    out["capacity_used_per_request"] = used
    out["capacity_slack_per_request"] = plan["budget_rows_per_request"] - used
    out["resident_kv_bytes"] = used * out["batch"] * out["bytes_per_row"]
    out["resident_metadata_budget_bytes_8b_per_row"] = used * out["batch"] * 8
    out["staging_upper_bound_single_layer_bytes"] = (2048 + out["issue"]) * out["batch"] * out["bytes_per_row"]
    out["h2d_bytes"] = transfers(out) * out["bytes_per_row"]
    out["repeated_h2d_bytes"] = out["repeated_h2d"] * out["bytes_per_row"]
    out["demand_miss_fraction"] = out["demand_loads"] / out["requests"]
    updates = out["rank_updates"]
    out["rank_updates_per_traced_demand"] = updates / out["requests"] if updates is not None else None
    return out


def generate(index):
    strata = sorted({k[:len(STRATA)] for k in index})
    nr = 48
    deployable = [cap for cap in CAPACITIES if cap >= 2048]
    summary, layers = [], []
    for group in strata:
        def row(split, layer, cap, policy):
            return index[(*group, split, layer, cap, policy)]

        def curves(split, family):
            return [[Option(cap, transfers(row(split, l, cap, family[l]))) for cap in deployable]
                    for l in range(nr)]

        for uniform in UNIFORM:
            budget = nr * uniform
            family = tuple(min(HISTORY, key=lambda p: transfers(row("calibration", l, uniform, p)))
                           for l in range(nr))
            history_curve = curves("calibration", family)
            frozen = allocate(history_curve, budget)
            guard = ("guard",) * nr
            guard_curve = curves("calibration", guard)
            frozen_guard = allocate(guard_curve, budget)
            stage_history = allocate_fixed_stages(history_curve, uniform)
            stage_guard = allocate_fixed_stages(guard_curve, uniform)
            same = (uniform,) * nr
            for split in ("calibration", "test"):
                policy_oracle = ("oracle",) * nr
                arms = {
                    "A": (same, family), "B": (same, ("spacetime",) * nr),
                    "C": (frozen, family), "D": (frozen, ("spacetime",) * nr),
                    "step-uniform": (same, ("step",) * nr),
                    "guard-uniform": (same, guard),
                    "guard-allocated": (frozen_guard, guard),
                    "history-pp2-allocated": (stage_history, family),
                    "guard-pp2-allocated": (stage_guard, guard),
                    "history-allocation-ceiling": (allocate(curves(split, family), budget), family),
                    "oracle-allocation": (allocate(curves(split, policy_oracle), budget), policy_oracle),
                }
                current = {}
                for arm, (caps, policies) in arms.items():
                    plan = dict(zip(STRATA, group, strict=True)) | dict(
                        split=split, budget_rows_per_request=budget, arm=arm)
                    selected = [row(split, l, caps[l], policies[l]) for l in range(nr)]
                    if split == "test" and arm == "C":
                        assert sum(caps) <= budget
                    results = summarize(plan, selected)
                    current[arm] = results
                    summary.append(results)
                    for r in selected:
                        layers.append(r | plan)
                assert current["oracle-allocation"]["h2d_bytes"] <= current["history-allocation-ceiling"]["h2d_bytes"]
                assert current["history-allocation-ceiling"]["h2d_bytes"] <= min(current["A"]["h2d_bytes"], current["C"]["h2d_bytes"])
                assert len({r["requests"] for r in current.values()}) == 1
    return summary, layers


def compare_units(path, layers):
    wanted = defaultdict(list)
    for row in layers:
        if row["split"] == "test" and row["arm"] in ONLINE_ARMS:
            key = tuple(row[f] for f in KEY_FIELDS)
            wanted[key].append((row["budget_rows_per_request"], row["arm"]))
    cells = defaultdict(lambda: defaultdict(lambda: [0, 0, 0, 0]))
    for row in read(path):
        arms = wanted.get(tuple(row[f] for f in KEY_FIELDS))
        if arms:
            group = tuple(row[f] for f in STRATA)
            for budget, arm in arms:
                agg = cells[(*group, budget)][row["unit"], arm]
                agg[0] += transfers(row)
                agg[1] += row["demand_loads"]
                agg[2] += row["repeated_h2d"]
                agg[3] += 1
    rng = np.random.default_rng(SEED)
    results = []
    comparisons = (("B", "A"), ("C", "A"), ("D", "C"), ("D", "B"), ("D", "A"),
                   ("B", "step-uniform"), ("step-uniform", "A"), ("guard-uniform", "A"),
                   ("guard-allocated", "guard-uniform"), ("D", "guard-allocated"),
                   ("history-pp2-allocated", "A"), ("guard-pp2-allocated", "guard-uniform"))
    for key, values in sorted(cells.items()):
        units = sorted({unit for unit, arm in values})
        assert len(units) == (13 if key[2] == 1 else 3)
        assert all(vals[3] == 48 for vals in values.values())
        resample = rng.integers(0, len(units), size=(BOOTSTRAPS, len(units)))
        for arm, reference in comparisons:
            base = np.array([values[unit, reference] for unit in units])
            candidate = np.array([values[unit, arm] for unit in units])
            assert np.all((base[:, 3] == 48) & (candidate[:, 3] == 48))
            for i, metric in enumerate(("h2d", "demand", "repeat")):
                b, a = base[:, i], candidate[:, i]
                sums = b[resample].sum(axis=1)
                changes = 1 - a[resample].sum(axis=1)[sums != 0] / sums[sums != 0]
                ci = np.percentile(changes, [2.5, 97.5]).tolist() if len(changes) else [None, None]
                results.append(dict(zip((*STRATA, "budget_rows_per_request"), key, strict=True)) |
                    dict(arm=arm, reference=reference, metric=metric, units=len(units),
                         improved=int((a < b).sum()), tied=int((a == b).sum()),
                         ratio_saved=1 - int(a.sum()) / int(b.sum()) if b.sum() else None,
                         bootstrap_2_5=ci[0], bootstrap_97_5=ci[1]))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    summary_path, unit_path = (args.root / x for x in ("mrc-summary.csv", "mrc-by-unit.csv"))
    index = {tuple(r[x] for x in KEY_FIELDS): r for r in read(summary_path)}
    summary, layers = generate(index)
    export(args.root / "budget-summary.csv", summary)
    export(args.root / "budget-by-layer.csv", layers)
    export(args.root / "budget-deltas.csv", compare_units(unit_path, layers))
    save(args.root / "budget-manifest.json", dict(
        summary_sha256=digest(summary_path), units_sha256=digest(unit_path),
        code_sha256=digest(Path(__file__)), bootstrap=dict(seed=SEED, draws=BOOTSTRAPS),
        objective="minimize historical demand plus fixed-prefetch H2D rows",
        candidate_capacities=[c for c in CAPACITIES if c >= 2048],
        uniform_per_layer=UNIFORM, tie_break="minimum used budget, then stable ascending options",
        strata=STRATA, history_tie_order=HISTORY,
        split_contract="A/C history per layer and C/D capacity vector frozen on calibration"))


if __name__ == "__main__":
    main()
