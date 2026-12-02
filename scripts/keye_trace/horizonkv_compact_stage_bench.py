"""Measure the live HostLayer gather and sparse attention on canonical slots."""
import argparse
import math
import os
from pathlib import Path
import subprocess
from time import perf_counter_ns

import numpy as np
import torch

from horizonkv_activation_cache import digest, export, save
from horizonkv_admission_gpu import DIM, GPU, HEADS, K, attention_rows
from horizonkv_shared_prefix import group_cases, map_ids, read_inputs
from horizonkv_shared_prefix_gpu import selection
from sglang.srt.layers.attention.keye_dsa_sm80 import KeyeDSAWorkspace, keye_dsa_paged_attention
from sglang.srt.layers.attention.keye_topk.horizonkv_probe import HostLayer

SEED = 20261202
OPTION = "KEYE_HORIZON_COMPACT_BATCH_KV"
MODES = ("original", "compact")


def execute(cache, slots, layer, q, workspace, capture):
    cache.resident.clear()
    cache.free.clear()
    cache.free.extend(range(cache.capacity))
    outputs = []
    for selected in slots:
        k, v, mapped = cache.stage(selected, None, layer, selected)
        result = keye_dsa_paged_attention(q, k, v, mapped, num_q_heads=32,
                                          head_dim=DIM, sm_scale=1 / math.sqrt(DIM),
                                          is_decode=True, workspace=workspace)
        if capture:
            outputs.append(result.clone())
    return outputs


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--unit", nargs="+", required=True)
    p.add_argument("--layers", nargs="+", type=int, default=(8, 36))
    p.add_argument("--capacity-per-request", type=int, default=2048)
    p.add_argument("--paired-repeats", type=int, default=11)
    cfg = p.parse_args()
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == GPU and torch.cuda.device_count() == 1
    assert not (os.getenv("KEYE_HORIZON_PROBE_DIR") or os.getenv("KEYE_HORIZON_CAPACITY_DIR"))
    torch.set_num_threads(1)
    root, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    cases = [x for x in group_cases(read_inputs(root), "test") if x[0] in cfg.unit]
    assert len(cases) == len(set(cfg.unit))
    rng = np.random.default_rng(SEED)
    gen = torch.Generator().manual_seed(SEED)
    workspace = KeyeDSAWorkspace()
    rows = []
    with torch.inference_mode():
        for unit, dataset, _, length, records in cases:
            bases, aliases, common, _ = map_ids(records)
            batch = len(records)
            cache = HostLayer(int(bases[-1]), HEADS, DIM, torch.bfloat16, "cuda",
                              batch * cfg.capacity_per_request)
            cache.k.normal_(0, .125, generator=gen)
            cache.v.normal_(0, .125, generator=gen)
            q = torch.empty((batch, 32, DIM), dtype=torch.bfloat16).normal_(
                0, .125, generator=gen).cuda()
            for layer in cfg.layers:
                demand, _ = selection(records, layer, bases)
                logical = [attention_rows(x, bases) for x in demand]
                slots = [torch.from_numpy(np.where(x >= 0, aliases[x.clip(min=0)], -1))
                         for x in logical]
                stage_original = len(slots) * batch * K
                stage_compact = 0
                for s in slots:
                    valid = s[s >= 0].numpy()
                    unique = len(np.unique(valid))
                    stage_compact += unique if unique < len(valid) else batch * K
                checked = {}
                for mode in MODES:
                    os.environ[OPTION] = "1" if mode == "compact" else "0"
                    checked[mode] = execute(cache, slots, layer, q, workspace, True)
                    execute(cache, slots, layer, q, workspace, False)
                assert all(torch.equal(x, y) for x, y in zip(*checked.values(), strict=True))
                del checked
                for repeat in range(cfg.paired_repeats):
                    for mode in rng.permutation(MODES):
                        os.environ[OPTION] = "1" if mode == "compact" else "0"
                        torch.cuda.synchronize()
                        begin = perf_counter_ns()
                        execute(cache, slots, layer, q, workspace, False)
                        torch.cuda.synchronize()
                        elapsed = (perf_counter_ns() - begin) / 1000
                        rows.append(dict(unit=unit, dataset=dataset, layer=layer, context=length,
                                         common_prompt_tokens=common, mode=str(mode), repeat=repeat,
                                         steps=len(slots), elapsed_us=elapsed, verified_steps=len(slots),
                                         stage_rows=stage_compact if mode == "compact" else stage_original))
            del cache
            print(unit, flush=True)
    export(out / "compact-stage.csv", rows)
    save(out / "manifest.json", dict(
        source=str(root), gpu=GPU, cuda=torch.version.cuda, torch=str(torch.__version__),
        source_hashes={s: digest(root / s) for s in ("requests.jsonl", "events/manifest.jsonl")},
        commit=commit, seed=SEED, rows=len(rows), capacity_per_request=cfg.capacity_per_request,
        contract="Live CPU lookup and real HostLayer H2D plus actual DSA attention; BF16 payload "
                 "seeded, canonical slots and logical order taken from real selection traces."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
