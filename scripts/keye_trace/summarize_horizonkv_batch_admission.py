"""Build frozen-baseline and paired comparisons for the batch admission sweep."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import digest, export, save

CONDITION = ("length", "batch", "capacity_per_request", "issue")
ELIGIBLE = ("guard", "lfu4", "lru-hit", "lfu16", "lru")
COUNTS = ("demand_loads", "prefetch_loads", "repeated_h2d")
SEED = 20261201
DRAWS = 4000


def collect(analysis, prior, include_layer_zero):
    current = {}
    for row in csv.DictReader(analysis.open()):
        if row["layer"] == "0" and not include_layer_zero:
            continue
        values = tuple(int(row[k]) for k in COUNTS)
        key = tuple(int(row[k]) for k in CONDITION)
        layer = int(row["layer"])
        unit, mode, split = row["unit"], row["policy"], row["split"]
        current[key, layer, unit, mode, split] = values

    original = {}
    scores = defaultdict(int)
    strata = {(key, layer) for key, layer, _, _, _ in current}
    for row in csv.DictReader(prior.open()):
        key = tuple(int(row[k]) for k in CONDITION)
        layer = int(row["layer"])
        unit, mode, split = row["unit"], row["policy"], row["split"]
        if mode not in ELIGIBLE or (key, layer) not in strata:
            continue
        values = tuple(int(row[k]) for k in COUNTS)
        slot = key, layer, unit, mode, split
        if mode in ("guard", "lfu4") and slot in current:
            assert current[slot] == values
        original[slot] = values
        if split == "calibration":
            scores[key, layer, mode] += sum(values[:2])

    chosen = {}
    for key, layer, unit, mode, split in list(current):
        if mode != "guard":
            continue
        selection_key = key, layer
        if selection_key not in chosen:
            chosen[selection_key] = min(ELIGIBLE, key=lambda mode: scores[key, layer, mode])
        baseline = chosen[selection_key]
        current[key, layer, unit, "calibrated-eager", split] = original[key, layer, unit, baseline, split]
    return current, chosen


def aggregate(current):
    aggregated = defaultdict(lambda: defaultdict(lambda: np.zeros(len(COUNTS), dtype=np.int64)))
    for (key, _, unit, policy, split), value in current.items():
        aggregated[key, split][unit, policy] += value
    return aggregated


def compare(aggregated):
    rng = np.random.default_rng(SEED)
    comparisons = (
        ("guard-batch", "guard"), ("guard-deferred", "guard"),
        ("guard-union", "guard"), ("guard-union", "guard-deferred"),
        ("lfu4-union", "lfu4"), ("guard-deferred", "calibrated-eager"),
        ("guard-union", "calibrated-eager"), ("lfu4-union", "calibrated-eager"),
        ("optional-phase-oracle", "mandatory-phase-oracle"),
        ("staged-step-oracle", "optional-phase-oracle"),
        ("staged-step-oracle", "calibrated-eager"),
    )
    output = []
    for (key, split), data in sorted(aggregated.items()):
        if split != "test":
            continue
        units = sorted({unit for unit, _ in data})
        assert len(units) == (13 if key[1] == 1 else 3)
        sample = rng.integers(0, len(units), (DRAWS, len(units)))
        selected = comparisons
        if (units[0], "guard-critical-union") in data:
            selected += (("guard-critical-union", "guard-union"),
                         ("guard-critical-union", "guard-adjacent-union"),
                         ("guard-critical-union", "calibrated-eager"))
        for arm, baseline in selected:
            assert all((unit, mode) in data for unit in units for mode in (arm, baseline))
            a = np.stack([data[unit, arm] for unit in units])
            b = np.stack([data[unit, baseline] for unit in units])
            metrics = [("h2d", a[:, :2].sum(axis=1), b[:, :2].sum(axis=1))]
            metrics.extend((f, a[:, i], b[:, i]) for i, f in enumerate(COUNTS))
            for metric, treatment, control in metrics:
                resampled = control[sample].sum(axis=1)
                valid = resampled > 0
                replays = 1 - treatment[sample].sum(axis=1)[valid] / resampled[valid]
                lo, hi = np.percentile(replays, (2.5, 97.5)).tolist() if len(replays) else (None, None)
                denom = int(control.sum())
                result = 1 - int(treatment.sum()) / denom if denom else None
                output.append(dict(zip(CONDITION, key, strict=True)) |
                              dict(arm=arm, baseline=baseline, metric=metric, units=len(units),
                                   improved=int((treatment < control).sum()),
                                   tied=int((treatment == control).sum()),
                                   treatment=int(treatment.sum()), baseline_rows=denom,
                                   fraction_saved=result, p025=lo, p975=hi))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", type=Path)
    parser.add_argument("--prior", type=Path, required=True)
    parser.add_argument("--include-layer-zero", action="store_true")
    args = parser.parse_args()
    latest = args.analysis / "by-unit.csv"
    data, chosen = collect(latest, args.prior, args.include_layer_zero)
    export(args.analysis / "paired.csv", compare(aggregate(data)))
    export(args.analysis / "eager-selection.csv", [
        dict(zip(CONDITION, key, strict=True)) | dict(layer=layer, policy=policy)
        for (key, layer), policy in sorted(chosen.items())])
    save(args.analysis / "paired-manifest.json", dict(
        analysis_sha256=digest(latest), prior_sha256=digest(args.prior),
        code_sha256=digest(Path(__file__)), bootstrap_seed=SEED, resamples=DRAWS,
        candidate_baselines=ELIGIBLE, baseline_selection="Per layer, minimum calibration H2D rows",
        layers=sorted({key[1] for key in data})))


if __name__ == "__main__":
    main()
