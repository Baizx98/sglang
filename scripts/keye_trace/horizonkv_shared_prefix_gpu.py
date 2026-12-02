"""Replay request-private and canonical prefix slots in one physical GPU arena."""
import argparse
from pathlib import Path
import os
import subprocess

import numpy as np
import torch

from horizonkv_activation_cache import arrays, digest, export, save
from horizonkv_admission_gpu import (GPU, K, Payload, Step, NativeIndexerWindow,
                                     as_cuda, attention_rows, timings)
from horizonkv_shared_prefix import Retain, group_cases, map_ids, read_inputs


def selection(records, layer, bases):
    pairs = [arrays(r, layer, True) for r in records]
    demand, hint = [], []
    for actual, candidates in zip(zip(*(p[0] for p in pairs)), zip(*(p[1] for p in pairs)), strict=True):
        demand.append(np.concatenate([x[x >= 0] + base for base, x in zip(bases[:-1], actual)]))
        hint.append([x[x >= 0] + base for base, x in zip(bases[:-1], candidates)])
    return demand, hint


def build(demand, hints, aliases, bases, capacity, issue, pool, mode):
    cache = Retain(len(aliases), capacity, "lfu4")
    labels = aliases if mode != "private" else np.arange(len(aliases), dtype=np.int32)
    resident, plan, truth = {}, [], []
    used = np.zeros(pool, dtype=bool)
    for t, (ids, candidate) in enumerate(zip(demand, hints, strict=True)):
        logical = attention_rows(ids, bases)
        logical_exact = labels[ids]
        logical_pred = labels[np.concatenate([x[:issue] for x in candidate])]
        exact = np.unique(logical_exact)
        pred = np.unique(logical_pred)
        speculate = np.setdiff1d(pred, cache.resident, assume_unique=True)
        visible = np.union1d(cache.resident, speculate)
        missing = np.setdiff1d(exact, visible, assume_unique=True)
        if mode == "canonical-duplicate-dma":
            speculate = logical_pred[np.isin(logical_pred, speculate)]
            missing = logical_exact[np.isin(logical_exact, missing)]
        used.fill(False)
        used[list(resident.values())] = True
        free = np.flatnonzero(~used)
        ps = free[:len(speculate)].astype(np.int32)
        ds = free[len(ps):len(ps) + len(missing)].astype(np.int32)
        assert len(ds) == len(missing)
        fetched = resident | dict(zip(speculate, ps, strict=True)) | dict(zip(missing, ds, strict=True))
        step = np.array([fetched[labels[s]] if s >= 0 else -1 for s in logical.ravel()],
                        dtype=np.int32).reshape(logical.shape)
        identity = np.where(logical >= 0, aliases[logical.clip(min=0)], -1)
        plan.append(Step(aliases[speculate], ps, aliases[missing], ds, step))
        truth.append(identity)
        cache.commit(exact, t)
        resident = {i: fetched[i] for i in cache.resident}
    return plan, truth


def check(data, steps, truth):
    for t, step in enumerate(steps):
        data.copy(step.prefetch_source, step.prefetch_slot)
        data.copy(step.demand_source, step.demand_slot)
        if t in {0, len(steps) // 2, len(steps) - 1}:
            data.verify_slots(step.attention_slot, truth[t])
            actual = data.attention(step.attention_slot).clone()
            expected = data.reference(truth[t])
            assert torch.equal(expected, actual)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=9)
    p.add_argument("--unit", nargs="+", default=["BFCL-8192-00", "LongBench-32768-01",
                                                "LongBench-v2-32768-00"])
    p.add_argument("--layers", nargs="+", type=int, default=[8, 36])
    p.add_argument("--capacity", nargs="+", type=int, default=[1024, 2048, 4096])
    p.add_argument("--issues", nargs="+", type=int, default=[0, 512])
    p.add_argument("--windows", nargs="+", choices=("closed", "native"), default=["native"])
    p.add_argument("--modes", nargs="+", choices=("private", "canonical-duplicate-dma", "shared"),
                   default=["private", "canonical-duplicate-dma", "shared"])
    cfg = p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == GPU and torch.cuda.device_count() == 1
    assert "A6000" in torch.cuda.get_device_name()
    torch.set_num_threads(2)
    root, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    source_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    source_hash = digest(Path(__file__))
    cases = [x for x in group_cases(read_inputs(root), "test") if x[0] in cfg.unit]
    assert len(cases) == len(set(cfg.unit))
    rows = []
    rng = np.random.default_rng(20261202)
    with torch.inference_mode():
        for unit, dataset, _, length, records in cases:
            bases, alias, common, _ = map_ids(records)
            batch = len(records)
            data = Payload(int(bases[-1]), batch * (max(cfg.capacity) + K + max(cfg.issues)), batch)
            native = NativeIndexerWindow(bases) if "native" in cfg.windows else None
            for layer in cfg.layers:
                ds, ps = selection(records, layer, bases)
                for c in cfg.capacity:
                    for p in cfg.issues:
                        peak = batch * (c + K + max(cfg.issues))
                        data.allocate_pool(peak)
                        for arm in rng.permutation(cfg.modes):
                            plan, gold = build(ds, ps, alias, bases, c * batch, p, peak, arm)
                            steps = [as_cuda(s) for s in plan]
                            check(data, steps, gold)
                            for window in cfg.windows:
                                ms, _ = timings(data, steps, native if window == "native" else None,
                                                cfg.repeats, 1)
                                loads = sum(len(s.demand_source) + len(s.prefetch_source) for s in plan)
                                first = len(plan[0].demand_source) + len(plan[0].prefetch_source)
                                rows.extend(dict(unit=unit, dataset=dataset, length=length, layer=layer,
                                                 common_prompt_tokens=common, capacity_per_request=c,
                                                 issue=p, mode=arm, windows=window, physical_rows=peak,
                                                 steps=len(ds), h2d_rows=loads, first_step_rows=first, repeats=i,
                                                 elapsed_us=elapsed) for i, elapsed in enumerate(ms))
            del data, native
            print(unit, flush=True)
    export(out / "shared-prefix-gpu.csv", rows)
    save(out / "manifest.json", dict(
        source=str(root), gpu=GPU, cuda=torch.version.cuda, torch=str(torch.__version__),
        input_sha256={f: digest(root / f) for f in ("requests.jsonl", "events/manifest.jsonl")},
        commit=source_commit, code_sha256=source_hash, rows=len(rows),
        params={k: str(v) if isinstance(v, Path) else v for k, v in vars(cfg).items()},
        contract="Actual transfers and Keye sparse attention on real access addresses. "
                 "Seeded BF16 payload tied to the canonical identity, and offline cache plans."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
