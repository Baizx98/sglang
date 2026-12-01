"""Exact offline trade-off between H2D volume and loads on the demand path."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import subprocess

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import csc_matrix

from horizonkv_activation_cache import digest, export, save
from horizonkv_batch_admission import input_arrays, make_oracle, replay_oracle
from horizonkv_belady import compile_belady
from horizonkv_layer_budget import jobs, SEED

LAYERS = (1, 12, 24, 47)
CAPACITIES = (4096, 8192)
ISSUES = (512, 2048)
OPTIONAL = None


def interval_histogram(universe, demands, ranked, issue):
    """Aggregate repeated [previous reference, next reference) intervals."""
    n = len(demands)
    histogram = np.zeros(n * n * 2, dtype=np.int64)
    last = np.full(universe, -1, dtype=np.int32)
    access_count = demand_only_count = 0
    for step, (demand, pred) in enumerate(zip(demands, ranked, strict=True)):
        issued = pred[:issue]
        critical = demand[~np.isin(demand, issued, assume_unique=True)]
        access_count += len(issued) + len(critical)
        demand_only_count += len(critical)
        for is_critical, rows in enumerate((issued, critical)):
            previous = last[rows]
            keys = 2 * (previous[previous >= 0] * n + step) + is_critical
            np.add.at(histogram, keys, 1)
            last[rows] = step
    idx = np.flatnonzero(histogram)
    interval, is_critical = np.divmod(idx, 2)
    start, end = np.divmod(interval, n)
    timeline = np.arange(max(0, n - 1))[:, None]
    capacity_constraints = csc_matrix((start <= timeline) & (timeline < end), dtype=np.float64)
    return capacity_constraints, histogram[idx], is_critical, access_count, demand_only_count


def solve(problem, capacity, objective):
    constraint, multiplicities, critical, traffic, blocking = problem
    if not len(multiplicities):
        return traffic, blocking
    # Consecutive ones in each interval column give an integral flow
    # polytope. Bounds aggregate identical intervals without losing choices.
    if objective == "traffic-first":
        reward = blocking + 1 + critical
    elif objective == "demand-first":
        reward = 1 + (traffic + 1) * critical
    else:
        raise ValueError(objective)
    result = linprog(-reward.astype(np.float64), A_ub=constraint,
                     b_ub=np.full(constraint.shape[0], capacity),
                     bounds=np.column_stack((np.zeros_like(multiplicities), multiplicities)),
                     method="highs")
    if not result.success:
        raise ValueError(result.message)
    chosen = np.rint(result.x).astype(np.int64)
    assert np.allclose(chosen, result.x, atol=1e-6, rtol=0)
    assert np.all((0 <= chosen) & (chosen <= multiplicities))
    assert np.all(constraint @ chosen <= capacity)
    return int(traffic - chosen.sum()), int(blocking - critical @ chosen)


def previous_coverage(demand, ranked, issue):
    """Match adjacent reuse on same last-use age and prior binary streak."""
    counts = np.zeros((2, 2, 3), dtype=np.int64)
    for step in range(2, len(demand)):
        prev = demand[step - 1]
        covered = np.isin(prev, ranked[step - 1][:issue], assume_unique=True)
        reused = np.isin(prev, demand[step], assume_unique=True)
        blocking = reused & ~np.isin(prev, ranked[step][:issue], assume_unique=True)
        streak = np.isin(prev, demand[step - 2], assume_unique=True)
        for i, j in itertools.product((0, 1), repeat=2):
            mask = (covered == i) & (streak == j)
            counts[i, j] += [mask.sum(), (mask & reused).sum(), (mask & blocking).sum()]
    return counts


def replay(task):
    unit, split, length, batch, records, layer = task
    universe, demand, ranked = input_arrays(records, layer)
    rows, diagnostic = [], []
    for issue in ISSUES:
        effective_issue = issue * batch
        problem = interval_histogram(universe, demand, ranked, effective_issue)
        fused = make_oracle(demand, ranked, effective_issue, union=True)
        history = previous_coverage(demand, ranked, effective_issue)
        for i, j in itertools.product((0, 1), repeat=2):
            n, reused, blocking = map(int, history[i, j])
            assert 0 <= blocking <= reused <= n
            diagnostic.append(dict(unit=unit, length=length, batch=batch, layer=layer, issue=issue,
                                   preceding_prefetch_member=i, preceding_two_step_streak=j,
                                   eligible=n, reused=reused, demand_only=blocking))
        for cap in CAPACITIES:
            actual_capacity = cap * batch
            opt = replay_oracle(OPTIONAL, *fused, actual_capacity)
            traffic_first = solve(problem, actual_capacity, "traffic-first")
            demand_first = solve(problem, actual_capacity, "demand-first")
            assert traffic_first[0] == opt["prefetch_loads"] + opt["demand_loads"]
            assert traffic_first[0] <= demand_first[0] and traffic_first[1] >= demand_first[1]
            for objective, (traffic, demand_only) in zip(
                ("traffic-first", "demand-first"), (traffic_first, demand_first), strict=True
            ):
                rows.append(dict(unit=unit, split=split, length=length, batch=batch, layer=layer,
                                 issue=issue, capacity_per_request=cap, objective=objective,
                                 h2d_rows=traffic, critical_h2d_rows=demand_only,
                                 prefetch_h2d_rows=traffic-demand_only, bytes_per_row=2048,
                                 unique_interval_groups=problem[0].shape[1]))
    return rows, diagnostic


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    global OPTIONAL
    OPTIONAL = compile_belady(out)
    units = [(name, split, length, batch, records)
             for name, split, length, batch, records, start, _ in jobs(source, (4,), False)
             if start == 0 and split == "test"]
    tasks = [(*unit, layer) for unit, layer in itertools.product(units, LAYERS)]
    rows, diagnostic = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for results, coverage in pool.map(replay, tasks, chunksize=1):
            rows.extend(results)
            diagnostic.extend(coverage)
    export(out / "oracle-by-unit.csv", rows)
    export(out / "coverage-by-unit.csv", diagnostic)
    save(out / "manifest.json", dict(
        source=str(source), code_sha256=digest(Path(__file__)),
        requests_sha256=digest(source / "requests.jsonl"),
        events_sha256=digest(source / "events/manifest.jsonl"),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        rows=len(rows), coverage_rows=len(diagnostic), units=len(units),
        seed=SEED, layers=LAYERS, capacities=CAPACITIES, issues=ISSUES,
        metric="Demand-only transfers assume all issued prefetches are complete before native Top-k",
        contract="Any fetched row may enter persistent HBM at step end under equal-size row capacity"))


if __name__ == "__main__":
    main()
