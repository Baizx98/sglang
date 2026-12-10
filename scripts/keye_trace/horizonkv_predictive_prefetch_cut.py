"""Replay transfer priorities independently of §4.2 candidates and retention."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import json
import multiprocessing
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_mrc_rank_hysteresis import counter
from horizonkv_mrc_replay import compile_native, make_tape
from horizonkv_mrc_rerank_order import CANDIDATE_WIDTHS, COHORTS, load_request_arrays
from horizonkv_mrc_staging_budget import FIRST, ROW_BYTES


CAPACITIES = (6144, 8192)
RETENTION = ("incumbent", "incumbent-rank-bin32")
METHODS = (
    "fixed", "pooled-rank", "pooled-history", "pooled-rank-plus-history",
    "early-then-rank-plus-history", "oracle",
)
BUDGETS = (256, 512, 1024, 2048, 4096)
NATIVE = None


def load_wave(layer, requests, paths):
    choices, predictions = {width: [] for width in CANDIDATE_WIDTHS}, []
    writes, base = [], 0
    for request, path in zip(requests, paths, strict=True):
        prompt = int(request["prompt_tokens"])
        candidates, scores, _, current = load_request_arrays(path, request["request_id"], layer, prompt)
        predictions.append((candidates[:, 1:max(CANDIDATE_WIDTHS)] + base).astype(np.int32))
        writes.append((current[:, 0] + base).astype(np.int32))
        for width, options in choices.items():
            order = np.argsort(-scores[:, :width], axis=1, kind="stable")[:, :2048]
            picked = np.take_along_axis(candidates[:, :width], order, axis=1)
            options.append(np.where(picked != current, picked + base, -1).astype(np.int32))
        base += prompt + 64
    return (
        base,
        {width: np.stack(demand, axis=1) for width, demand in choices.items()},
        np.stack(predictions, axis=1),
        np.stack(writes, axis=1),
    )


def retained(pool, tape, base_prediction, capacity, policy):
    """Return per-step cache hits on true rows and stock P512 for auditing."""
    counts = counter(NATIVE, tape)(capacity, policy)
    age = np.full(pool, -1, dtype=np.int16)
    resident = np.empty(0, dtype=np.int32)
    for step, (demand, rank, writes, prediction, expected) in enumerate(
        zip(tape.demands, tape.native, tape.writes, base_prediction, counts, strict=True)
    ):
        resident = resident[~np.isin(resident, writes, assume_unique=True)]
        hit = np.isin(demand, resident, assume_unique=True)
        copy = prediction[~np.isin(prediction, resident, assume_unique=True)]
        used = np.isin(copy, demand, assume_unique=True).sum()
        np.testing.assert_array_equal(
            [demand.size, hit.sum(), copy.size, used, demand.size - hit.sum() - used],
            expected[:5],
        )
        kept_hits = demand[hit]
        miss = demand[~hit]
        if policy == "incumbent-rank-bin32":
            bins = (rank[~hit].astype(np.int32) - 1) // 32
            miss = miss[np.lexsort((-miss, -bins))]
        else:
            miss = miss[::-1]  # tape IDs are sorted, larger ID wins a same-step tie.
        admits = miss[:capacity - kept_hits.size]
        space = capacity - kept_hits.size - admits.size
        old = resident[~np.isin(resident, demand, assume_unique=True)]
        old = old[np.lexsort((-old, -age[old]))[:space]]
        yield resident, demand[~hit], admits
        resident = np.concatenate((kept_hits, admits, old))
        age[demand] = step


def choices_for_step(predicted, resident, missing, previous, was_selected):
    # Rows from the four disjoint physical ranges are unique. Traversing by
    # prediction rank gives every request the same priority at equal rank.
    per_request = predicted.shape[0]
    ranked = predicted.T.reshape(-1)
    ordinals = np.arange(ranked.size) // per_request
    absent = ~resident[ranked]
    candidates = ranked[absent]
    ordinals = ordinals[absent]
    recent = was_selected[candidates]
    bonus = 512 * recent
    priority = np.argsort(ordinals - bonus, kind="stable")
    early = previous[~resident[previous]]
    return (
        (candidates, ordinals),
        candidates,
        np.concatenate((candidates[recent], candidates[~recent])),
        candidates[priority],
        early,
        candidates[missing[candidates]],
    )


def select(method, lists, budget):
    fixed, rank, history, blended, early, oracle = lists
    if method == "fixed":
        candidates, ordinals = fixed
        return candidates[ordinals < budget // 4], 0
    if method == "early-then-rank-plus-history":
        first = early[:budget // 4]
        second = blended[~np.isin(blended, first, assume_unique=True)]
        return np.concatenate((first, second[:budget - first.size])), first.size
    ranked = {"pooled-rank": rank, "pooled-history": history,
              "pooled-rank-plus-history": blended, "oracle": oracle}[method]
    return ranked[:budget], 0


def measure(job):
    cohort, layer, requests, sources = job
    pool, demand_views, predicted, writes = load_wave(layer, requests, sources)
    results = []
    for width, capacity, policy in product(CANDIDATE_WIDTHS, CAPACITIES, RETENTION):
        all_demands = demand_views[width]
        candidates = predicted[:, :, :width - 1]
        base = candidates[:, :, :512]
        tape = make_tape(pool, all_demands, base, writes)
        totals = {key: np.zeros(8, dtype=np.int64) for key in product(METHODS, BUDGETS)}
        is_resident, is_missing, is_admitted, was_selected = np.zeros((4, pool), dtype=bool)
        previous = np.empty(0, dtype=np.int32)
        for step, (resident, missing, admits) in enumerate(
            retained(pool, tape, tape.prefetch, capacity, policy)
        ):
            if step >= FIRST:
                is_resident[resident] = True
                is_missing[missing] = True
                is_admitted[admits] = True
                was_selected[previous] = True
                lists = choices_for_step(candidates[step], is_resident, is_missing, previous, was_selected)
                for (method, budget), stats in totals.items():
                    issued, early = select(method, lists, budget)
                    used = is_missing[issued]
                    blocking = missing.size - used.sum()
                    promotions = is_admitted[issued].sum()
                    values = (issued.size, used.sum(), blocking, early, used[:early].sum(),
                              promotions, missing.size, tape.demands[step].size)
                    stats += values
                is_resident[resident] = False
                is_missing[missing] = False
                is_admitted[admits] = False
                was_selected[previous] = False
            order = all_demands[step].T.reshape(-1)
            previous = order[order >= 0]
        for (method, budget), stats in totals.items():
            p, used, blocking, early, early_used, promotions, missing, required = map(int, stats)
            assert blocking + used == missing
            results.append(dict(cohort=cohort, layer=layer, width=width, capacity=capacity,
                                policy=policy, method=method, transfer_budget_rows=budget,
                                steps=len(tape.demands) - FIRST, selected=required,
                                nonresident=missing, prefetched=p, useful=used, demand=blocking,
                                total_h2d=p + blocking, early=early, early_useful=early_used,
                                promotions=promotions))
    return results


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shadow", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--layers", type=int, nargs="+", default=list(range(1, 48)))
    p.add_argument("--cohorts", nargs="+", default=COHORTS)
    cfg = p.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    source = cfg.shadow / "inputs.json"
    frozen = json.loads(source.read_text())
    manifest = Path(frozen["events_manifest"])
    assert digest(manifest) == frozen["manifest_sha256"]
    entries = [json.loads(row) for row in manifest.read_text().splitlines()]
    paths = {(e["request_id"], e["target_layer_id"]): manifest.parent / e["file"] for e in entries}
    jobs = []
    for wave in frozen["waves"]:
        cohort = f'{wave["workload"]}-{wave["wave"]}'
        if cohort in cfg.cohorts:
            jobs.extend((cohort, layer, wave["requests"],
                         [paths[r["request_id"], layer] for r in wave["requests"]])
                        for layer in cfg.layers)
    if len(jobs) != len(cfg.cohorts) * len(cfg.layers):
        p.error("An unknown or duplicate cohort was provided")
    global NATIVE
    NATIVE = compile_native(cfg.out)
    rows = []
    with ProcessPoolExecutor(cfg.workers, mp_context=multiprocessing.get_context("fork")) as pool:
        for i, result in enumerate(pool.map(measure, jobs), 1):
            rows.extend(result)
            if i % 12 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} layers checked", flush=True)
    export(cfg.out / "predictive-prefetch.csv", rows)
    save(cfg.out / "predictive-prefetch.json", dict(
        source=str(source), inputs_sha256=digest(source), manifest_sha256=digest(manifest),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        replay_sha256=digest(Path(__file__)), row_bytes=ROW_BYTES, warmup=FIRST,
        layers=cfg.layers, cohorts=cfg.cohorts, widths=CANDIDATE_WIDTHS,
        capacities=CAPACITIES, budgets=BUDGETS, rows=len(rows),
        scope="Counts all prefetches as ready before demand. Requires a device deadline replay for timing.",
    ))


if __name__ == "__main__":
    main()
