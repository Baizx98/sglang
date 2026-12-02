"""Reconcile retention policies against their peak global HBM budget."""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

from horizonkv_activation_cache import export
from horizonkv_retention_timing import REBATE, ROW_BYTES

ORDINARY = ("guard", "lfu4", "lfu16", "lru-hit", "step", "spacetime")


def read(path):
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            yield {k: int(v) if v.isdigit() else v for k, v in row.items()}


def by_wave(rows, eligible, fields):
    waves = defaultdict(lambda: dict.fromkeys(fields, 0))
    for row in rows:
        if eligible(row):
            key = (row["unit"], row["split"], row["length"], row["capacity_per_request"])
            bucket = waves[key]
            for f in fields:
                bucket[f] += row[f]
    return waves


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--timing", required=True, type=Path)
    p.add_argument("--neighbor", required=True, type=Path)
    p.add_argument("--mrc", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    a.out.mkdir(exist_ok=True, parents=True)
    stays = list(read(a.timing / "retention-by-layer.csv"))
    late = list(read(a.timing / "lifetime-by-wave.csv"))
    neighbor = list(read(a.neighbor / "neighbor-by-layer.csv"))
    fields = ("batch_guard", "next_topm_ideal", "current_topm", "causal_rank_trend", "requests",
              *(f"guard_plus_{k}" for k in REBATE),
              *(f"lease_plus_{k}" for k in REBATE[:3]))
    data = by_wave(stays, lambda r: True, fields)

    refs = defaultdict(lambda: defaultdict(int))
    neighbor_refs = defaultdict(lambda: defaultdict(int))
    compulsory = defaultdict(int)
    for r in read(a.mrc):
        if r["batch"] != 4 or r["issue"] != 0 or r["capacity_per_request"] not in (2048, 4096):
            continue
        key = (r["unit"], r["split"], r["length"], r["capacity_per_request"])
        policy = r["policy"]
        if policy == "guard":
            compulsory[key] += r["demand_loads"] - r["repeated_h2d"]
        if policy in ORDINARY:
            refs[key][policy] += r["demand_loads"]
            if 1 <= r["layer"] <= 46:
                neighbor_refs[key][policy] += r["demand_loads"]
    for controls, scope in ((refs, "all"), (neighbor_refs, "neighbors")):
        counts = defaultdict(lambda: defaultdict(int))
        for (_, split, length, cap), row in controls.items():
            if split == "calibration":
                for mode, n in row.items():
                    counts[length, cap][mode] += n
        if scope == "all":
            winners = {k: min(v, key=lambda m: (v[m], m)) for k, v in counts.items()}
        else:
            neighbor_winners = {k: min(v, key=lambda m: (v[m], m)) for k, v in counts.items()}

    exports = []
    for raw in late:
        unit, split, length, cap, batch = (raw[x] for x in (
            "unit", "split", "length", "capacity_per_request", "batch"))
        key = (unit, split, length, cap)
        baseline = winners[length, cap]
        # Give both policies the existing demand scratch. For dominance, let
        # the delayed policy use all of it to cover cross-step retention even
        # at the token boundary. No real allocator can need less total HBM.
        demand_stage = batch * 2048
        late_rows = cap * batch * 48 + raw["token_boundary_peak_rows"]
        physical = max(late_rows, cap * batch * 48 + demand_stage)
        feasible = [k for k in REBATE if (cap + k) * batch * 48 + demand_stage <= physical]
        comparable = max(feasible, default=0)
        control = f"guard_plus_{comparable}" if comparable else "batch_guard"
        exports.append(raw | data[key] | dict(
            compulsory=compulsory[key], reference=baseline, reference_miss=refs[key][baseline],
            minimum_physical_bytes=physical * ROW_BYTES, best_affordable_uniform_add=comparable,
            rebate_miss=data[key][control],
            rebate_physical_bytes=((cap + comparable) * batch * 48 + demand_stage) * ROW_BYTES))
    export(a.out / "timing-paired.csv", exports)

    totals = [k for k in neighbor[0] if k.endswith(("_miss", "_repeat"))]
    totals += ["requests", "fresh_supported", "fresh_supported_next_use",
               "fresh_unsupported", "fresh_unsupported_next_use"]
    derived = []
    for (name, split, length, cap), row in by_wave(
        neighbor, lambda r: 1 <= r["layer"] <= 46, totals
    ).items():
        key = (name, split, length, cap)
        comparator = neighbor_winners[length, cap]
        derived.append(dict(unit=name, split=split, length=length, capacity_per_request=cap,
                            reference=comparator, reference_miss=neighbor_refs[key][comparator]) | row)
    export(a.out / "neighbor-paired.csv", derived)


if __name__ == "__main__":
    main()
