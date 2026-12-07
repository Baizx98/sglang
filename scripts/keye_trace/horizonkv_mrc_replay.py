"""Measure per-layer capacity curves on identical true accesses and prefetch inputs."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import ctypes
from dataclasses import dataclass
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_live_physical_replay import read_tape


CAPACITIES = (1024, 2048, 3072, 4096, 5120, 6144, 7168, 8192, 10240, 12288,
              15925, 16384, 24576, 26041, 32768)
POLICY_CAPACITIES = (1024, 2048, 3072, 4096, 5120, 6144, 7168, 7819, 8192, 10240, 12288)
POLICIES = ("lru", "incumbent", "native-order", "candidate-score", "score-bridge", "lfu4", "lfu16",
            "hash-order", "early-row", "native-incumbent")
METRICS = ("selected", "hits", "prefetch", "prefetch_used", "demand", "repeat", "reload", "evictions")


@dataclass
class Tape:
    pool: int
    demands: list
    prefetch: list
    writes: list
    native: list
    candidate: list | None
    early: list
    expected: np.ndarray | None = None


def native_rank(rows):
    return np.broadcast_to(np.arange(rows.shape[-1], 0, -1, dtype=np.uint16), rows.shape)


def signal_rows(rows, candidate):
    valid = rows >= 0
    ids, inverse = np.unique(rows[valid], return_inverse=True)
    native = np.zeros(ids.size, dtype=np.uint16)
    np.maximum.at(native, inverse, native_rank(rows)[valid])
    early = np.zeros_like(native)
    ranks = rows.shape[-1] - np.argsort(np.argsort(rows, axis=-1), axis=-1)
    np.maximum.at(early, inverse, ranks[valid].astype(np.uint16))
    if candidate is None:
        return ids, native, None, early
    scores = np.zeros(ids.size, dtype=np.uint16)
    np.maximum.at(scores, inverse, candidate[valid])
    return ids, native, scores, early


def make_tape(pool, layers, predictions, writes, strengths=None, expected=None):
    if strengths is None:
        strengths = [None] * len(layers)
        assert all(len(d) > 0 for d in layers)
    triples = [signal_rows(d, s) for d, s in zip(layers, strengths, strict=True)]
    d, n, s, e = zip(*triples, strict=True)
    return Tape(int(pool), d, [np.unique(p[p >= 0]) for p in predictions], writes,
                n, None if s[0] is None else s, e, expected)


def read_shadow(path):
    with np.load(path, allow_pickle=False) as raw:
        strength = raw["strength"] if raw["prefetch"].shape[-1] else None
        return make_tape(raw["pool_rows"], raw["demands"], raw["prefetch"], raw["writes"],
                         strength)


def concatenate(rows):
    return np.cumsum([0, *(p.size for p in rows)], dtype=np.int64), np.concatenate(rows)


def compile_native(root):
    library = root / "mrc_replay.so"
    subprocess.run(["g++", "-O3", "-std=c++17", "-Wall", "-Wextra", "-shared", "-fPIC",
                    str(Path(__file__).with_suffix(".cpp")), "-o", library], check=True)
    fn = ctypes.CDLL(str(library.resolve())).replay_mrc
    fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 8
    fn.restype = None
    return fn


def memory_charge(policy, capacity, pool):
    if policy in ("lfu4", "lfu16"):
        return 8 * pool
    if policy == "score-bridge":
        return 2 * capacity
    return 0


def rows_for(tape, native, oracle, workload, wave, layer, occupied, recorded_capacity):
    true_packed = concatenate(tape.demands)
    prefetch_packed = concatenate(tape.prefetch)
    writes_packed = concatenate(tape.writes)
    matched_union = [np.union1d(d, p) for d, p in zip(tape.demands, tape.prefetch, strict=True)]
    union_packed = pack(matched_union, tape.writes)
    demand_packed = pack(tape.demands, tape.writes)
    union_prediction = np.concatenate([
        np.isin(a, p, assume_unique=True) for a, p in zip(matched_union, tape.prefetch, strict=True)
    ])
    union_demand = np.concatenate([
        np.isin(a, d, assume_unique=True) for a, d in zip(matched_union, tape.demands, strict=True)
    ])
    lengths = np.diff(true_packed[0])
    steps = len(lengths)
    views = {"full": slice(None), "steady": slice(8, occupied)}
    if tape.expected is not None:
        views["occupied"] = slice(0, occupied)
    ranks = {"native-order": np.concatenate(tape.native)}
    ranks["native-incumbent"] = ranks["native-order"]
    ranks["early-row"] = np.concatenate(tape.early)
    hashed = true_packed[1].astype(np.uint32)
    hashed = (hashed ^ (hashed >> 16)) * np.uint32(0x7FEB352D)
    hashed = (hashed ^ (hashed >> 15)) * np.uint32(0x846CA68B)
    ranks["hash-order"] = ((hashed ^ (hashed >> 16)) & 2047).astype(np.uint16)
    if tape.candidate is not None:
        ranks["candidate-score"] = ranks["score-bridge"] = np.concatenate(tape.candidate)
    no_rank = np.zeros_like(ranks["native-order"])

    def output(policy, capacity, effective, extra, values, oracle_target=""):
        for view, mask in views.items():
            m = values[mask].sum(axis=0)
            result = dict(workload=workload, wave=wave, layer=layer, window=view,
                          policy=policy, capacity=capacity, effective_capacity=effective,
                          extra_bytes_per_layer=extra, oracle_target=oracle_target,
                          steps=int(lengths[mask].size), max_step_demand=int(lengths[mask].max()))
            result.update(zip(METRICS, m.tolist(), strict=True))
            result["h2d"] = result["prefetch"] + result["demand"]
            yield result

    for cap in sorted(set(CAPACITIES + POLICY_CAPACITIES)):
        for index, policy in enumerate(POLICIES):
            if index and cap not in POLICY_CAPACITIES:
                continue
            if policy in ("candidate-score", "score-bridge") and policy not in ranks:
                continue
            extra = memory_charge(policy, cap, tape.pool)
            effective = cap - (extra + 2047) // 2048
            if effective <= 0:
                continue
            values = np.zeros((steps, len(METRICS)), dtype=np.int64)
            args = (*true_packed, ranks.get(policy, no_rank), *prefetch_packed, *writes_packed, values)
            native(effective, tape.pool, steps, index, *(a.ctypes.data for a in args))
            assert (values[:, 0] == values[:, 1] + values[:, 3] + values[:, 4]).all()
            if tape.expected is not None and policy == "lru" and cap == recorded_capacity:
                np.testing.assert_array_equal(values[:, (2, 4)], tape.expected)
            yield from output(policy, cap, effective, extra, values)
        if cap in CAPACITIES:
            hits = run(oracle, cap, demand_packed)
            values = np.full((steps, len(METRICS)), -1, dtype=np.int64)
            values[:, 0] = lengths
            values[:, 1] = np.add.reduceat(hits, true_packed[0][:-1])
            values[:, 2:4] = 0
            values[:, 4] = lengths - values[:, 1]
            yield from output("belady-p0", cap, cap, 0, values, "true")
            hits = run(oracle, cap, union_packed)
            offsets = union_packed[1][0][:-1]
            misses = hits == 0
            values[:, 1] = np.add.reduceat(hits & union_demand, offsets)
            values[:, 2] = np.add.reduceat(misses & union_prediction, offsets)
            values[:, 3] = np.add.reduceat(misses & union_demand & union_prediction, offsets)
            values[:, 4] = lengths - values[:, 1] - values[:, 3]
            yield from output("belady-p512", cap, cap, 0, values, "true+prefetch")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--shadow", type=Path)
    source.add_argument("--physical", type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    cfg = ap.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    native = compile_native(cfg.out)
    oracle = compile_belady(cfg.out)
    if cfg.shadow:
        paths = sorted(cfg.shadow.glob(f"{cfg.label}-*-l*.npz"))
        assert len(paths) == 96
        manifest = dict(source=str(cfg.shadow / "inputs.json"), source_sha256=digest(cfg.shadow / "inputs.json"),
                        verified_physical_frames=0)

        def execute(path):
            wave, layer = path.stem.removeprefix(cfg.label + "-").rsplit("-l", 1)
            tape = read_shadow(path)
            result = list(rows_for(tape, native, oracle, cfg.label, wave, int(layer), 64, None))
            print(path.stem, flush=True)
            return result
        jobs = paths
    else:
        frozen = cfg.physical / "frozen.json"
        probe = cfg.physical / "lru/probe/probe_rank_00.jsonl"
        alloc, layers, cut, counts = read_tape(probe, json.loads(frozen.read_text()))
        assert alloc["layer_count"] == 48
        recorded = alloc["persistent_hbm_main_kv_bytes"] // (48 * 2048)
        assert recorded in CAPACITIES
        pool = alloc["host_main_kv_bytes"] // (48 * 2048)
        manifest = dict(source=str(probe), source_sha256=digest(probe), frozen_sha256=digest(frozen),
                        verified_physical_frames=counts["physical_batch"], recorded_capacity=recorded,
                        occupied_steps=cut, model_steps=len(layers[0]))

        def execute(item):
            layer, frames = item
            tape = make_tape(pool, [f.demands for f in frames], [f.prefetch for f in frames],
                             [f.writes for f in frames], expected=np.array([f.expected for f in frames]))
            result = list(rows_for(tape, native, oracle, cfg.label, "physical", layer, cut, recorded))
            print(cfg.label, layer, flush=True)
            return result
        jobs = enumerate(layers)

    with ThreadPoolExecutor(max_workers=cfg.workers) as executor:
        records = [r for result in executor.map(execute, jobs) for r in result]
    export(cfg.out / "mrc.csv", records)
    save(cfg.out / "manifest.json", dict(**manifest, curves=list(CAPACITIES), variants=list(POLICY_CAPACITIES),
                                         result_rows=len(records), row_bytes=2048))


if __name__ == "__main__":
    main()
