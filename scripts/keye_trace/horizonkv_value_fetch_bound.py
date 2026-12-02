"""Measure a local error bound for skipping DRAM value heads after QK."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_shared_prefix import Retain

LAYERS = (1, 12, 24, 36, 47)
STEPS = (8, 16, 32)
CAPACITIES = (2048, 4096)
EPS = (0.005, 0.01, 0.02)


def measure(q, keys, values, misses, scale):
    # A V head is shared by several query heads. To drop its PCIe read,
    # conservatively bound the change for every query head in the group.
    from numpy.linalg import norm

    heads = keys.shape[1]
    q = q.reshape(heads, -1, keys.shape[-1])
    out = []
    for h in range(heads):
        k, v = keys[:, h, :], values[:, h, :]
        s = np.asarray(q[h] @ k.T * scale, dtype=np.float64)
        w = np.exp(s - s.max(axis=1, keepdims=True))
        w /= w.sum(axis=1, keepdims=True)
        exact = w @ v
        vmax = norm(v, axis=1).max()
        delta_bound = w[:, misses] * (norm(v[misses], axis=1) / max(vmax, 1e-12))
        order = np.argsort(delta_bound.max(axis=0))
        progression = delta_bound[:, order].cumsum(axis=1).max(axis=0)
        indices = np.flatnonzero(misses)[order]
        for eps in EPS:
            count = np.searchsorted(progression, eps, side="right")
            removed = indices[:count]
            actual = norm(w[:, removed] @ v[removed], axis=1).max() / max(vmax, 1e-12)
            assert actual <= eps + 1e-9
            rel = norm(w[:, removed] @ v[removed], axis=1) / np.maximum(norm(exact, axis=1), 1e-12)
            out.append((h, eps, len(indices), count, float(actual), float(rel.max())))
    return out


def worker(task):
    root, request, layer, rank = task
    import torch

    torch.set_num_threads(1)
    rid = request["rid"]
    prefix = f"{rid}_layer{layer:02d}_rank{rank:02d}"
    history = root / f"{prefix}_history.pt"
    first = torch.load(history, weights_only=True, map_location="cpu", mmap=True)
    length = int(first["length"])
    k, v = first["main_k"], first["main_v"]
    assert k.dtype == v.dtype == torch.bfloat16
    shape = (length + max(STEPS), *k.shape[1:])
    # Materialize only the original BF16 words plus new rows from the capture.
    keys = torch.empty(shape, dtype=k.dtype)
    vals = torch.empty_like(keys)
    keys[:length] = k
    vals[:length] = v
    probes = {c: Retain(len(keys), c, "lfu4") for c in CAPACITIES}
    rows = []
    for t in range(max(STEPS) + 1):
        frame = torch.load(root / f"{prefix}_batchstep{t:03d}.pt", weights_only=True,
                           map_location="cpu", mmap=True)
        assert frame["request_ids"] == [rid] and frame["steps"] == [t]
        at = length + t - 1
        assert int(frame["seq_lens"][0]) == at + 1
        kv = frame["deltas"][0]
        keys[at] = kv["main_k"]
        vals[at] = kv["main_v"]
        idx = frame["topk"][0].long()
        idx = idx[idx >= 0]
        assert (idx <= at).all() and idx.unique().numel() == idx.numel()
        ids = idx.numpy().astype(np.int32)
        demand = ids[ids != at]
        if t in STEPS:
            exact_q = frame["query"][0].float().numpy()
            exact_k, exact_v = keys[idx].float().numpy(), vals[idx].float().numpy()
            for c, policy in probes.items():
                miss = ~np.isin(ids, policy.resident) & (ids != at)
                metrics = measure(exact_q, exact_k, exact_v, miss, 1 / np.sqrt(keys.shape[-1]))
                for h, eps, n, skipped, relative_bound, relative_actual in metrics:
                    rows.append(dict(unit=rid, layer=layer, tp_rank=rank, step=t, kv_head=h,
                                     prompt_tokens=request["prompt_tokens"], workload=request["workload"],
                                     capacity=c, epsilon=eps, miss_heads=n, skipped_heads=skipped,
                                     error_over_vmax=relative_bound, error_over_attn=relative_actual))
        for policy in probes.values():
            policy.commit(demand, t)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    requests = []
    files = sorted(source.glob("input-wave*.json"))
    for path in files:
        records = json.loads(path.read_text())
        if len(records) == 1:
            requests.extend(records)
    # Sample across actual workload classes and observed lengths, using only
    # prompt metadata and file completeness, before inspecting concentration.
    groups = {}
    tasks = []
    for r in requests:
        length = 1 << (r["prompt_tokens"] - 1).bit_length()
        key = r["workload"], length
        if groups.get(key, 0) >= 2:
            continue
        rid, root = r["rid"], source / "fixtures"
        candidates = [(root, r, layer, rank) for layer in LAYERS for rank in (0, 1)]
        if not all(all((root / f"{rid}_layer{l:02d}_rank{n:02d}_{suffix}.pt").exists()
                       for suffix in ("history", f"batchstep{max(STEPS):03d}"))
                   for _, _, l, n in candidates):
            continue
        groups[key] = groups.get(key, 0) + 1
        tasks.extend(candidates)
    if args.smoke:
        tasks = tasks[:1]
    print(f"{len(tasks)} real layer-rank cases", flush=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(chain.from_iterable(pool.map(worker, tasks)))
    export(out / "value-fetch-bound.csv", rows)
    save(out / "manifest.json", dict(source=str(source), capacities=CAPACITIES,
             task_fixtures=[dict(unit=r["rid"], layer=l, tp_rank=n) for _, r, l, n in tasks],
             input_sha256={f.name: digest(f) for f in files}, eps=EPS, steps=STEPS,
             code_sha256=digest(Path(__file__)), rows=len(rows), seed=None,
             commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
             contract="Exact softmax using FP64 probabilities of float32 QK. V head omitted only "
                      "if the triangle inequality certifies an output error relative to max V norm."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
