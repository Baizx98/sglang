"""Check GPU compact placement and shared-bank ordering against the CPU replay."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
import torch

from horizonkv_activation_cache import save
from horizonkv_live_physical_replay import Frame, replay
from sglang.srt.layers.attention.keye_topk.compact_turn_gpu import CompactLiveCache


POOL = 12000
BATCH = 2
K = 2048
P = 512
LAYERS = 3
STEPS = 10
SEED = 20261207


def inputs():
    generator = np.random.default_rng(SEED)
    for layer in range(LAYERS):
        frames = []
        for step in range(STEPS):
            base = (step // 2 * 1200 + layer * 353) % 7300
            owners = (1, 2) if step % 3 else (4, 2)
            active = owners[0] | owners[1]
            if step % 4 == 0:
                active |= 1
            a = generator.choice(np.arange(base, base + 3350), K, replace=False)
            b = generator.choice(np.arange(base + 1200, base + 4900), K, replace=False)
            selected = np.array([a, b], dtype=np.int32)
            selected[1, -4:] = -1
            prefetch = np.concatenate((a[:P], b[:P])).astype(np.int32)
            prefetch[:32] = generator.choice(POOL, 32, replace=False)
            raw = np.concatenate((np.unique(prefetch), [-1])).astype(np.int32)
            frames.append((Frame(np.array([base], dtype=np.int32), raw[raw >= 0], selected,
                                 owners, active, 0, (0, 0), None), prefetch))
        yield frames


def run(pause):
    generator = torch.Generator().manual_seed(SEED)
    bank = [tuple(torch.empty((BATCH * P, 512), device="cuda", dtype=torch.bfloat16)
                  for _ in range(2)) for _ in range(2)]
    caches, refs, raw_inputs, old_results = [], [], list(inputs()), []
    for layer in range(LAYERS):
        cpu = tuple(torch.randint(0, 16384, (POOL, 512), dtype=torch.int16, generator=generator)
                    .view(torch.bfloat16).pin_memory() for _ in range(2))
        caches.append(CompactLiveCache(*cpu, 4560, BATCH, P, STEPS + 1, "cuda", pause, bank[layer % 2]))
        refs.append(tuple(t.cuda() for t in cpu))
        frames = [f for f, _ in raw_inputs[layer]]
        past = []

        def observe(_step, _frame, pool, _ages, victims):
            keep = np.ones(len(pool), dtype=bool)
            keep[victims] = False
            past.append(pool[keep].tolist())

        counts, _ = replay(frames, caches[-1].capacity, POOL, "pause" if pause else "lru",
                           512, STEPS, False, commit_observer=observe)
        old_results.append((counts, past))

    copies, checks = [[] for _ in range(LAYERS)], []
    for step in range(STEPS):
        for layer in range(LAYERS):
            frame, _ = raw_inputs[layer][step]
            caches[layer].invalidate(torch.as_tensor(frame.writes, device="cuda"))

        def issue(layer):
            _, pref = raw_inputs[layer][step]
            caches[layer].issue(torch.as_tensor(pref, device="cuda"))

        issue(0)
        for layer, cache in enumerate(caches):
            if layer + 1 < LAYERS:
                issue(layer + 1)
            frame, pref = raw_inputs[layer][step]
            ids = torch.as_tensor(frame.demands, device="cuda")
            k, v, slots, _ = cache.stage(ids, torch.tensor(frame.owners, device="cuda", dtype=torch.int32),
                                         frame.active, False)
            demand_count = (cache.host_src[:ids.numel()] >= 0).sum()
            prefetch_count = (cache.pref_src[:pref.size] >= 0).sum()
            copies[layer].append(torch.stack((prefetch_count, demand_count)))
            valid = (ids >= 0)
            for observed, gold in zip((k, v), refs[layer], strict=True):
                # Use masked gathers so no host scalar is needed while
                # scheduling later layers and reusing the two staging banks.
                actual = observed.view(torch.int16)[slots.clamp_min(0)]
                desired = gold.view(torch.int16)[ids.clamp_min(0)]
                checks.append(((actual == desired) | ~valid[..., None]).all())
            checks.append(((slots >= 0) == valid).all())
            keep = torch.zeros(POOL, dtype=torch.bool, device="cuda")
            keep[torch.as_tensor(old_results[layer][1][step], device="cuda")] = True
            checks.append(((cache.map[:POOL] >= 0) == keep).all())
        for cache in caches:
            cache.finish_decode(0)
    assert bool(torch.stack(checks).all()), "Shared-bank row bytes or GPU victim set mismatch"
    for layer, observed in enumerate(copies):
        expected = old_results[layer][0]
        assert torch.stack(observed).sum(dim=0).tolist() == [
            expected["prefetch_rows"], expected["demand_rows"],
        ]
    return dict(pause=pause, layers=LAYERS, steps=STEPS, checked_tensors=len(checks),
                payload_rows=sum(c.capacity for c in caches), metadata_bytes=sum(c.metadata_bytes for c in caches))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    cfg = p.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    properties = torch.cuda.get_device_properties(0)
    evidence = dict(
        device=properties.name, uuid=str(properties.uuid), seed=SEED,
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        checks=[run(False), run(True)],
        contract="Functional synthetic Main KV byte, cache map, alias, overlap and phase check only.",
    )
    save(cfg.out / "compact-check.json", evidence)
    print(json.dumps(evidence), flush=True)


if __name__ == "__main__":
    main()
