"""Pair rank partitions and incumbent retention on layers unused by the pilot."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_live_physical_replay import read_tape
from horizonkv_mrc_replay import compile_native, concatenate, make_tape, read_shadow
from horizonkv_mrc_staging_budget import CAP, FIRST, split_counts

PILOT_LAYERS = {1, 12, 24, 36, 47}
POLICIES = {
    "lru": (None, None, 0),
    "incumbent": (None, "first", 1),
    "rank-bin32": (32, None, 2),
    "rank-half-incumbent": (1024, "tie", 9),
    "incumbent-rank-bin32": (32, "first", 15),
}


def counter(native, tape):
    raw_rank = np.concatenate(tape.native)
    demand, prefetch, writes = (concatenate(src) for src in (tape.demands, tape.prefetch, tape.writes))

    def run(capacity, name):
        width, _, index = POLICIES[name]
        signal = raw_rank if width is None or index == 15 else (raw_rank - 1) // width
        if index == 9:
            # RankIncumbent bins the input in groups of 32 then adds hit status.
            signal = signal * 32
        steps = len(tape.demands)
        stats = np.zeros((steps, 8), dtype=np.int64)
        args = (*demand, signal, *prefetch, *writes, stats)
        native(capacity, tape.pool, steps, index, *(a.ctypes.data for a in args))
        return stats

    return run


def measure(native, path):
    cohort, layer = path.stem.rsplit("-l", 1)
    layer = int(layer)
    tape = read_shadow(path)
    counts = counter(native, tape)

    for name, (width, hit_order, _) in POLICIES.items():
        stats = counts(CAP, name)
        split = np.asarray(list(split_counts(tape, CAP, width, hit_order)))
        np.testing.assert_array_equal(split[:, :5], stats[:, :5])

        totals = split[FIRST:].sum(axis=0)
        yield dict(cohort=cohort, layer=layer, pilot=layer in PILOT_LAYERS,
                   policy=name, steps=len(tape.demands) - FIRST,
                   prefetch=int(totals[2]), demand=int(totals[4]), h2d=int(totals[2] + totals[4]),
                   bypass_hits=int(totals[6]), d2d_prefetch=int(totals[7]), d2d_host=int(totals[8]),
                   peak_scratch=int(split[:, 9].max()))


def physical(native, root, workers):
    frozen = root / "frozen.json"
    trace = root / "lru/probe/probe_rank_00.jsonl"
    allocation, layers, cut, checked = read_tape(trace, json.loads(frozen.read_text()))
    row_bytes = 48 * 2048
    recorded = allocation["persistent_hbm_main_kv_bytes"] // row_bytes

    def layer(task):
        index, frames = task
        tape = make_tape(allocation["host_main_kv_bytes"] // row_bytes,
                         [f.demands for f in frames], [f.prefetch for f in frames],
                         [f.writes for f in frames])
        counts = counter(native, tape)
        expected = np.array([f.expected for f in frames])
        np.testing.assert_array_equal(counts(recorded, "lru")[:, (2, 4)], expected)
        for name in POLICIES:
            stats = counts(CAP, name)[FIRST:cut].sum(axis=0)
            yield dict(cohort=root.name, layer=index, policy=name, steps=cut - FIRST,
                       prefetch=int(stats[2]), demand=int(stats[4]), h2d=int(stats[2] + stats[4]))

    with ThreadPoolExecutor(max_workers=workers) as executor:
        rows = [r for part in executor.map(lambda job: list(layer(job)), enumerate(layers)) for r in part]
    return rows, {"trace": digest(trace), "frozen": digest(frozen), "frames": checked["physical_batch"]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes", type=Path)
    parser.add_argument("--physical", action="append", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=14)
    cfg = parser.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    if not cfg.tapes and not cfg.physical:
        parser.error("provide --tapes, --physical, or both")
    native = compile_native(cfg.out)
    if cfg.tapes:
        paths = sorted(cfg.tapes.glob("*.npz"))
        assert len(paths) == 3 * 47
        with ThreadPoolExecutor(max_workers=cfg.workers) as executor:
            rows = [r for part in executor.map(lambda p: list(measure(native, p)), paths) for r in part]
        export(cfg.out / "rank-hysteresis.csv", rows)
        save(cfg.out / "rank-hysteresis.json", dict(
            tapes={p.name: digest(p) for p in paths}, pilot_layers=sorted(PILOT_LAYERS),
            warmup=FIRST, persistent_rows=CAP))
    if cfg.physical:
        rows, checks = [], {}
        for path in cfg.physical:
            batch, audit = physical(native, path, cfg.workers)
            rows.extend(batch)
            checks[path.name] = audit
        export(cfg.out / "physical.csv", rows)
        save(cfg.out / "physical.json", dict(checks=checks, warmup=FIRST, persistent_rows=CAP))



if __name__ == "__main__":
    main()
