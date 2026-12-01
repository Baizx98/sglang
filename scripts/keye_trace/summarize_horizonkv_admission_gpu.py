"""Summaries of uninstrumented GPU latency and separately probed CUDA events."""

import argparse
from collections import defaultdict
import csv
from pathlib import Path
from statistics import median

import numpy as np

from horizonkv_activation_cache import digest, export, save

KEY = ("length", "batch", "unit", "layer", "nominal_resident_per_request", "window",
       "issue", "policy")
BOOTSTRAP = 4000
SEED = 20261201


def register_times(timings, timeline):
    steady, probed, context = defaultdict(list), defaultdict(list), {}
    for row in csv.DictReader(timings.open()):
        key = tuple(row[k] for k in KEY)
        assert float(row["attention_max_abs"]) == 0.0 and int(row["checked_steps"]) >= 3
        step_count = int(row["steps"])
        steady[key].append(float(row["elapsed_us"]) / step_count)
        context[key] = dict(steps=step_count, resident_per_request=int(row["resident_per_request"]),
                            physical_rows=int(row["physical_rows"]),
                            requests=int(row["requests"]), demand_loads=int(row["demand_loads"]),
                            prefetched=int(row["prefetch_loads"]), repeats=0)
    for row in csv.DictReader(timeline.open()):
        key = tuple(row[k] for k in KEY)
        i_ready, joined, recalled, done = [float(row[k]) for k in (
            "index_ready_us", "join_us", "recall_end_us", "attention_end_us")]
        p_end = float(row["prefetch_end_us"]) if row["prefetch_end_us"] else 0
        p_start = float(row["prefetch_start_us"]) if row["prefetch_start_us"] else 0
        assert i_ready <= joined <= recalled <= done and p_end <= joined and p_start <= p_end
        probed[key].append((done, joined - i_ready, recalled - joined,
                            done - recalled, p_end - p_start, i_ready))
    assert set(steady) == set(probed)
    cases = {}
    fields = ("probe_total_us", "exposed_prefetch_us", "recall_us",
              "attention_us", "prefetch_stream_us", "index_ready_us")
    for k, v in steady.items():
        t = context[k]
        t["repeats"] = len(v)
        assert len(probed[k]) % t["steps"] == 0
        stats = np.asarray(probed[k])
        row = dict(zip(KEY, k, strict=True)) | t | dict(
            graph_us_per_step=median(v), graph_min_us_per_step=min(v), graph_max_us_per_step=max(v),
            h2d_bytes=(t["demand_loads"] + t["prefetched"]) * 2048,
            peak_payload_bytes=t["physical_rows"] * 2048)
        for i, field in enumerate(fields):
            row[field] = float(np.mean(stats[:, i]))
            row[field.removesuffix("_us") + "_p95_us"] = float(np.quantile(stats[:, i], .95))
        cases[k] = row
    return cases


def compare(cases):
    rng = np.random.default_rng(SEED)
    comparisons = []
    pairs = ((p, arm, q, control)
             for p, arm, q, control in (
                 ("512", "guard-union", "512", "guard"), ("2048", "guard-union", "2048", "guard"),
                 ("2048", "guard-union", "2048", "lfu4"), ("512", "guard-union", "0", "guard"),
                 ("2048", "guard-union", "0", "guard"), ("2048", "guard-union", "0", "lfu4"),
                 ("2048", "guard-union", "0", "hit-lru"), ("2048", "guard-union", "512", "guard-union"),
                 ("512", "guard-union", "0", "lfu4"), ("512", "guard-union", "0", "hit-lru")))
    conditions = sorted({(k[0], k[1], k[4], k[5]) for k in cases})
    for issue, policy, prior_issue, prior_policy in pairs:
        for length, batch, cap, window in conditions:
            units = defaultdict(list)
            for key, trial in cases.items():
                if (key[0], key[1], key[4], *key[5:]) != (length, batch, cap, window, issue, policy):
                    continue
                ref = cases.get((*key[:-2], prior_issue, prior_policy))
                if ref is not None:
                    assert ref["peak_payload_bytes"] == trial["peak_payload_bytes"]
                    units[key[2]].append((trial, ref))
            if not units:
                continue
            draws = rng.integers(0, len(units), size=(BOOTSTRAP, len(units)))
            for field in ("graph_us_per_step", "exposed_prefetch_us", "recall_us", "h2d_bytes",
                          "demand_loads"):
                trial, ref = np.asarray([[sum(t[field] for t, _ in unit),
                                         sum(r[field] for _, r in unit)]
                                        for unit in units.values()]).T
                candidates = trial[draws].sum(axis=1)
                base = ref[draws].sum(axis=1)
                valid = base > 0
                bounds = np.percentile(1 - candidates[valid] / base[valid], (2.5, 97.5)) if valid.any() else [None, None]
                comparisons.append(dict(length=length, batch=batch, nominal_resident_per_request=cap,
                                        window=window, issue=issue, policy=policy, prior_issue=prior_issue,
                                        prior_policy=prior_policy, metric=field, waves=len(units),
                                        improved_waves=int((trial < ref).sum()),
                                        layer_wave_cases=sum(map(len, units.values())),
                                        fraction_saved=float(1 - trial.sum()/ref.sum()) if ref.sum() else None,
                                        p025=bounds[0], p975=bounds[1]))
    return comparisons


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--fixed-p0", type=Path)
    args = parser.parse_args()
    timings, timeline = (args.directory / f"gpu-{f}.csv" for f in ("timings", "timeline"))
    cases = register_times(timings, timeline)
    export(args.directory / "gpu-cases.csv", list(cases.values()))
    export(args.directory / "gpu-paired.csv", compare(cases))
    metadata = dict(timing_sha=digest(timings),
        timeline_sha=digest(timeline), code_sha=digest(Path(__file__)), bootstrap=BOOTSTRAP,
        seed=SEED, unit="paired wave; both layer measurements of a wave are resampled together")
    if args.fixed_p0:
        fixed_timings, fixed_timeline = (args.fixed_p0 / f"gpu-{f}.csv"
                                        for f in ("timings", "timeline"))
        fixed = register_times(fixed_timings, fixed_timeline)
        high = {k: v for k, v in cases.items() if k[-2] == "2048"}
        assert all(k[-2] == "0" and v["resident_per_request"] == int(k[4])
                   and (*k[:-2], "2048", "guard-union") in high for k, v in fixed.items())
        matched = [r for r in compare(high | fixed) if r["prior_issue"] == "0"]
        export(args.directory / "gpu-fixed-p0-cases.csv", list(fixed.values()))
        export(args.directory / "gpu-fixed-p0-paired.csv", matched)
        metadata.update(fixed_p0_timing_sha=digest(fixed_timings),
                        fixed_p0_timeline_sha=digest(fixed_timeline))
    save(args.directory / "summary-manifest.json", metadata)


if __name__ == "__main__":
    main()
