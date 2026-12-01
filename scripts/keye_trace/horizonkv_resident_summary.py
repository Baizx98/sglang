"""Create paired traffic, victim, and conditional contrasts from resident replay."""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd


PANEL = ["dataset", "length", "batch", "capacity", "prefetch"]
HISTORY = ("lru", "lru-hit", "lfu4", "lfu16", "lfu64", "guard")
BASE = HISTORY + ("guard-pred",)
PAIRINGS = (("lfu16", "step"), ("step", "joint"), ("step", "prev"), ("joint", "joint-topm"))
SEED = 20261201
MEASURES = ["h2d_rows", "demand_loads", "prefetch_loads", "repeated_h2d",
            "reload_after_eviction", "demand"]

def compare_traffic(test, a, b, rng):
    baseline, trial = test.loc[a], test.loc[b]
    if not baseline.index.equals(trial.index):
        raise ValueError(f"unpaired test samples: {a} vs {b}")
    n = len(baseline)
    draws = rng.integers(0, n, (4000, n))
    baseline_draw = baseline.h2d_rows.to_numpy()[draws].sum(axis=1)
    trial_draw = trial.h2d_rows.to_numpy()[draws].sum(axis=1)
    lower, upper = np.quantile((baseline_draw - trial_draw) / baseline_draw, (.025, .975))
    b_sum, t_sum = baseline.sum(), trial.sum()
    unit_effect = (baseline.h2d_rows - trial.h2d_rows) / baseline.h2d_rows
    result = dict(baseline=a, trial=b, units=n,
                  h2d_reduction=(b_sum.h2d_rows - t_sum.h2d_rows) / b_sum.h2d_rows,
                  bootstrap_p025=lower, bootstrap_p975=upper,
                  unit_min=unit_effect.min(), unit_max=unit_effect.max())
    result.update({f"{measure}_{label}": int(values[measure])
                   for label, values in (("baseline", b_sum), ("trial", t_sum))
                   for measure in MEASURES})
    return result


def report_traffic(data):
    rows = []
    rng = np.random.default_rng(SEED)
    for index, group in data[data.layer > 0].groupby(PANEL):
        calibration = group[group.split == "calibration"].groupby("policy").h2d_rows.sum()
        history = calibration.loc[calibration.index.intersection(HISTORY)].idxmin()
        former = calibration.loc[calibration.index.intersection(BASE)].idxmin()
        test = group[group.split == "test"].groupby(["policy", "unit"])[MEASURES].sum()
        pairs = list(PAIRINGS)
        pairs.extend(((history, "joint"), (former, "joint"), (former, "joint-topm")))
        for a, b in dict.fromkeys(pairs):
            if a not in test.index or b not in test.index:
                continue
            result = dict(zip(PANEL, index, strict=True), calibration_history=history,
                          calibration_baseline=former, **compare_traffic(test, a, b, rng))
            rows.append(result)
    return pd.DataFrame(rows)


def report_guard_layer(data, reference):
    guard, guard_layer = "guard-pred", "guard-pred-layer"
    key = [*PANEL, "split", "unit", "layer", "turn", "policy"]
    left = data[data.policy == guard].set_index(key).sort_index()
    reference = reference[reference.policy == guard].set_index(key).reindex(left.index)
    if not np.array_equal(left[MEASURES], reference[MEASURES]):
        raise AssertionError("guard-pred baseline differs from the original replay")
    fields = [*PANEL, "split"]
    rng = np.random.default_rng(SEED)
    rows = []
    for index, subset in data.groupby(fields):
        paired = list(subset.groupby("layer"))
        for layer, group in [(-1, subset), *paired]:
            table = group.groupby(["policy", "unit"])[MEASURES].sum()
            rows.append(dict(zip(fields, index, strict=True), layer=layer,
                             **compare_traffic(table, guard, guard_layer, rng)))
    return pd.DataFrame(rows)


def standardize(data, key, kind, control, low, high, min_count):
    subset = data[(data.kind == kind) & control(data)]
    strata = ["layer", "x"]
    low = subset[subset.y.isin(low)].groupby(strata)[["eligible", "reused"]].sum()
    high = subset[subset.y.isin(high)].groupby(strata)[["eligible", "reused"]].sum()
    matched = low.join(high, lsuffix="_lo", rsuffix="_hi", how="inner")
    matched = matched[(matched.eligible_lo >= min_count) & (matched.eligible_hi >= min_count)]
    if matched.empty:
        return None
    weights = matched[["eligible_lo", "eligible_hi"]].min(axis=1)
    p_low = float(np.average(matched.reused_lo / matched.eligible_lo, weights=weights))
    p_high = float(np.average(matched.reused_hi / matched.eligible_hi, weights=weights))
    return dict(**key, kind=kind, strata=len(matched), eligible_lo=int(matched.eligible_lo.sum()),
                eligible_hi=int(matched.eligible_hi.sum()), matched_weight=int(weights.sum()),
                p_lo=p_low, p_hi=p_high, p_delta=p_high - p_low)


def report_conditions(data, min_count):
    keys = [*PANEL, "split", "phase", "horizon"]
    rows = []
    for index, group in data.groupby(keys):
        key = dict(zip(keys, index, strict=True))
        for item in (
            standardize(group, key, "freq_layer", lambda d: d.layer_j == 4,
                        (0,), (3, 4), min_count),
            standardize(group, key, "freq_run", lambda d: (d.x // 8 == 1) & (d.layer > 0),
                        (1,), range(3, 9), min_count),
        ):
            if item is not None:
                rows.append(item)
    return pd.DataFrame(rows)


def report_victims(data):
    keys = [*PANEL, "split", "phase", "mode", "policy", "horizon"]
    fields = ["eligible", "reused", "reloaded", "demand_reloaded", "prefetch_reloaded",
              "seen", "known_next", "right_censored"]
    totals = data[data.layer > 0].groupby(keys)[fields].sum(min_count=1).reset_index()
    totals["p_reuse"] = totals.reused / totals.eligible
    totals["p_reload"] = totals.reloaded / totals.eligible
    return totals


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("path", type=Path)
    parser.add_argument("--minimum-stratum", type=int, default=100)
    parser.add_argument("--guard-reference", type=Path)
    args = parser.parse_args()
    root = args.path
    data = pd.read_csv(root / "traffic.csv")
    victims = pd.read_csv(root / "victims.csv")
    index = [*PANEL, "split", "unit", "turn", "layer", "policy"]
    observed = victims[(victims["mode"] == "executed") & (victims.horizon == 1)]
    accounted = observed.groupby(index).seen.sum()
    expected = data.set_index(index).evictions.sort_index()
    if not np.array_equal(accounted.reindex(expected.index), expected):
        raise AssertionError("executed victim exposures do not account for all evictions")
    report_victims(victims).to_csv(root / "victim-summary.csv", index=False)
    if args.guard_reference:
        ref = pd.read_csv(args.guard_reference)
        report_guard_layer(data, ref).to_csv(root / "traffic-summary.csv", index=False)
    else:
        report_traffic(data).to_csv(root / "traffic-summary.csv", index=False)
        figures = pd.read_csv(root / "figure-inputs.csv")
        report_conditions(figures, args.minimum_stratum).to_csv(root / "condition-contrasts.csv",
                                                               index=False)


if __name__ == "__main__":
    main()
