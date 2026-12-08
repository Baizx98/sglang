"""Replay bounded age credit from the most recent true Top-k order."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_mrc_replay import (
    METRICS,
    POLICIES,
    compile_native,
    concatenate,
    make_tape,
    memory_charge,
    read_shadow,
)
from horizonkv_live_physical_replay import read_tape


AGE_POLICIES = ("native-age1", "native-age2", "native-age4", "native-age8", "recent-two")
POLICIES = (*POLICIES, *AGE_POLICIES)
CAPACITIES = (6144, 8192, 10240, 12288, 16384, 32768)
CONTROLS = ("lru", "incumbent", "native-order", "score-bridge", "lfu4", "lfu16")


def measure(native, cohort, layer, tape, cut, audited_capacity=None):
    demand = concatenate(tape.demands)
    prefetch = concatenate(tape.prefetch)
    writes = concatenate(tape.writes)
    rank = np.concatenate(tape.native)
    scores = np.concatenate(tape.candidate) if tape.candidate is not None else None
    steps = len(tape.demands)
    capacities = sorted(set(CAPACITIES + ((audited_capacity,) if audited_capacity else ())))

    for cap in capacities:
        for policy in (*CONTROLS, *AGE_POLICIES):
            if policy == "score-bridge" and scores is None:
                continue
            extra = 2 * cap if policy in AGE_POLICIES else memory_charge(policy, cap, tape.pool)
            capacity = cap - (extra + 2047) // 2048
            signal = scores if policy == "score-bridge" else rank
            values = np.zeros((steps, len(METRICS)), dtype=np.int64)
            args = (*demand, signal, *prefetch, *writes, values)
            native(capacity, tape.pool, steps, POLICIES.index(policy), *(a.ctypes.data for a in args))
            np.testing.assert_array_equal(values[:, 0], values[:, 1] + values[:, 3] + values[:, 4])
            if policy == "lru" and cap == audited_capacity:
                np.testing.assert_array_equal(values[:, (2, 4)], tape.expected)
            for window, view in (("full", slice(None)), ("steady", slice(8, cut))):
                row = dict(cohort=cohort, layer=layer, policy=policy, capacity=cap,
                           effective_capacity=capacity, extra_bytes=extra, steps=len(values[view]),
                           window=window)
                row.update(zip(METRICS, values[view].sum(axis=0).tolist(), strict=True))
                row["h2d"] = row["prefetch"] + row["demand"]
                yield row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow", type=Path, required=True)
    parser.add_argument("--physical", action="append", type=Path, default=[])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    native = compile_native(args.out)
    sources = [args.shadow / "inputs.json"]

    def shadow(path):
        cohort, layer = path.stem.rsplit("-l", 1)
        return list(measure(native, cohort, int(layer), read_shadow(path), 64))

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        paths = sorted(args.shadow.glob("*-l*.npz"))
        assert len(paths) == 8 * 48
        rows = [row for batch in executor.map(shadow, paths) for row in batch]
        for root in args.physical:
            frozen = root / "frozen.json"
            trace = root / "lru/probe/probe_rank_00.jsonl"
            sources.extend((frozen, trace))
            allocation, tapes, cut, counts = read_tape(trace, json.loads(frozen.read_text()))
            pool = allocation["host_main_kv_bytes"] // (48 * 2048)
            audited = allocation["persistent_hbm_main_kv_bytes"] // (48 * 2048)

            def physical(task):
                layer, frames = task
                tape = make_tape(pool, [f.demands for f in frames], [f.prefetch for f in frames],
                                 [f.writes for f in frames],
                                 expected=np.array([f.expected for f in frames]))
                return list(measure(native, root.name, layer, tape, cut, audited))

            rows.extend(row for batch in executor.map(physical, enumerate(tapes)) for row in batch)
            print(root.name, counts["physical_batch"], flush=True)
    export(args.out / "native-age-by-layer.csv", rows)
    save(args.out / "native-age.json", dict(sources={str(p): digest(p) for p in sources},
                                           capacities=CAPACITIES, rows=len(rows), row_bytes=2048))


if __name__ == "__main__":
    main()
