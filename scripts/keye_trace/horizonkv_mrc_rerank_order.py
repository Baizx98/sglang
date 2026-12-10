"""Test same-step retention using only the §4.2 candidate re-rank outputs."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import multiprocessing
from pathlib import Path

import numpy as np

from analyze_horizonkv_predictive import load_chunk
from horizonkv_activation_cache import digest, export, save
from horizonkv_mrc_replay import METRICS, compile_native, concatenate, make_tape, read_shadow


COHORTS = ("ruler-128k-test", "longbench-v2-test-0", "longbench-v2-test-1")
CANDIDATE_WIDTHS = (3072, 8192)
POLICIES = {"lru": 0, "incumbent": 1, "rerank-order": 2, "lfu4": 5, "lfu16": 6,
            "early-row": 8, "full-order-covered": 2, "rerank-order-bin32": 2}


def load_request_arrays(path, request_id, layer, prompt):
    source = load_chunk(path)
    assert source["request_id"] == request_id and source["target_layer_id"] == layer
    assert source["exact_main"] and not source["prediction_uses_current_key"]
    events = source["rows"]
    assert [r["step"] for r in events] == list(range(64))
    assert [r["context_len"] for r in events] == list(range(prompt + 1, prompt + 65))
    candidates = np.stack([r["candidates"].numpy().reshape(-1) for r in events])
    scores = np.stack([r["candidate_scores"].numpy().reshape(-1) for r in events])
    exact = np.stack([r["exact_indices"].numpy().reshape(-1) for r in events])
    assert np.isfinite(scores[:, :max(CANDIDATE_WIDTHS)]).all()
    current = (prompt + np.arange(64))[:, None]
    np.testing.assert_array_equal(candidates[:, :1], current)
    assert np.all(candidates[:, :max(CANDIDATE_WIDTHS)] >= 0)
    assert np.all(candidates[:, :max(CANDIDATE_WIDTHS)] <= current)
    assert np.all(np.diff(np.sort(candidates[:, :max(CANDIDATE_WIDTHS)], axis=1), axis=1) > 0)
    return candidates, scores, exact, current


def load_request(path, request_id, layer, prompt, base):
    candidates, scores, exact, current = load_request_arrays(path, request_id, layer, prompt)
    rank = np.zeros((len(exact), prompt + 64), dtype=np.uint16)
    np.put_along_axis(rank, exact, np.broadcast_to(np.arange(2048, 0, -1), exact.shape), axis=1)
    possible = {}
    for width in CANDIDATE_WIDTHS:
        # Recreate the candidate-only selection from recorded inputs. For
        # equal scores, smaller position in the candidate list comes first.
        order = np.argsort(-scores[:, :width], axis=1, kind="stable")[:, :2048]
        picked = np.take_along_axis(candidates[:, :width], order, axis=1)
        full_rank = np.take_along_axis(rank, picked, axis=1)
        valid = picked != current
        hit = ((full_rank > 0) & valid).sum(axis=1)
        needed = (exact != current).sum(axis=1)
        possible[width] = (np.where(valid, picked + base, -1).astype(np.int32), full_rank, hit, needed)
    return possible


def measure(task):
    cohort, layer, requests, source_paths, tape_path, output_tape = task
    shadow = read_shadow(tape_path)
    offset, data = 0, []
    for request, path in zip(requests, source_paths, strict=True):
        prompt = int(request["prompt_tokens"])
        data.append(load_request(path, request["request_id"], layer, prompt, offset))
        offset += prompt + 64
    assert shadow.pool == offset
    p = concatenate(shadow.prefetch)
    w = concatenate(shadow.writes)
    rows, recalls = [], []
    for width in CANDIDATE_WIDTHS:
        demands, full_rank, covered, exact = (np.stack(a, axis=1) for a in
                                             zip(*(entry[width] for entry in data), strict=True))
        if output_tape is not None and width == max(CANDIDATE_WIDTHS):
            with np.load(tape_path, allow_pickle=False) as original:
                np.savez(output_tape, demands=demands, prefetch=original["prefetch"],
                         writes=original["writes"], strength=full_rank, pool_rows=shadow.pool)
        tape = make_tape(shadow.pool, demands, shadow.prefetch, shadow.writes, full_rank)
        d = concatenate(tape.demands)
        signals = {"full-order-covered": np.concatenate(tape.candidate),
                   "early-row": np.concatenate(tape.early)}
        rank = np.concatenate(tape.native)
        signals["rerank-order-bin32"] = (rank - 1) // 32 + 1
        for i, request in enumerate(requests):
            recalls.append(dict(cohort=cohort, layer=layer, width=width, request=request["request_id"],
                                exact=int(exact[8:, i].sum()), covered=int(covered[8:, i].sum())))
        for cap in (4096, 6144, 8192):
            for policy, index in POLICIES.items():
                effective = cap - (8 * tape.pool + 2047) // 2048 if policy.startswith("lfu") else cap
                if effective <= 0:
                    continue
                values = np.zeros((64, len(METRICS)), dtype=np.int64)
                args = (*d, signals.get(policy, rank), *p, *w, values)
                native(effective, tape.pool, 64, index, *(a.ctypes.data for a in args))
                np.testing.assert_array_equal(values[:, 0], values[:, 1] + values[:, 3] + values[:, 4])
                for window, view in (("full", slice(None)), ("steady", slice(8, None))):
                    row = dict(cohort=cohort, layer=layer, width=width, capacity=cap,
                               effective_capacity=effective, policy=policy, window=window)
                    row.update(zip(METRICS, values[view].sum(axis=0).tolist(), strict=True))
                    row["h2d"] = row["prefetch"] + row["demand"]
                    rows.append(row)
    return rows, recalls


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shadow", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--gpu-tape-layers", nargs="+", type=int, default=[])
    cfg = p.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    if cfg.gpu_tape_layers:
        (cfg.out / "gpu-tapes").mkdir(exist_ok=True)
    source = cfg.shadow / "inputs.json"
    inputs = json.loads(source.read_text())
    manifest = Path(inputs["events_manifest"])
    assert digest(manifest) == inputs["manifest_sha256"]
    entries = [json.loads(line) for line in manifest.read_text().splitlines()]
    paths = {(e["request_id"], e["target_layer_id"]): manifest.parent / e["file"] for e in entries}
    jobs = []
    for wave in inputs["waves"]:
        cohort = f'{wave["workload"]}-{wave["wave"]}'
        if cohort not in COHORTS:
            continue
        requests = wave["requests"]
        for layer in range(1, 48):
            tapes = [paths[r["request_id"], layer] for r in requests]
            name = f"{cohort}-l{layer:02d}.npz"
            output = cfg.out / "gpu-tapes" / name if layer in cfg.gpu_tape_layers else None
            jobs.append((cohort, layer, requests, tapes, cfg.shadow / name, output))
    assert len(jobs) == len(COHORTS) * 47
    # Compile once, then load the same library in all processes.
    global native
    native = compile_native(cfg.out)
    with ProcessPoolExecutor(max_workers=cfg.workers,
                             mp_context=multiprocessing.get_context("fork")) as executor:
        rows, recall = [], []
        for i, (part, coverage) in enumerate(executor.map(measure, jobs), 1):
            rows.extend(part)
            recall.extend(coverage)
            if i % 24 == 0:
                print(f"{i}/{len(jobs)} layers verified", flush=True)
    export(cfg.out / "rerank-order-by-layer.csv", rows)
    export(cfg.out / "rerank-same-state-coverage.csv", recall)
    save(cfg.out / "rerank-order.json", dict(
        inputs=str(source), inputs_sha256=digest(source),
        manifest_sha256=inputs["manifest_sha256"], rows=len(rows), coverage_rows=len(recall),
        candidate_widths=CANDIDATE_WIDTHS,
    ))


if __name__ == "__main__":
    main()
