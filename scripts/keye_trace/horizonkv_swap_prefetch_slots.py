"""Audit metadata-only prefetch promotion in a shared physical KV arena."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_mrc_rank_hysteresis import POLICIES, counter
from horizonkv_mrc_replay import compile_native, read_shadow
from horizonkv_mrc_staging_budget import CAP, FIRST, PREFETCH_ROWS, ROW_BYTES, split_frames
from horizonkv_predictive_prefetch_cut import RETENTION


DEMAND_ROWS = 4 * 2048
ARENA_LAYERS = 48
BANKS = 2
BYPASS_ROWS = DEMAND_ROWS - CAP


def plan_one(path, native):
    tape = read_shadow(path)
    plans = {}
    for policy in RETENTION:
        width, hit, _ = POLICIES[policy]
        frames = list(split_frames(tape, CAP, width, hit, plan=True))
        reference = counter(native, tape)(CAP, policy)
        np.testing.assert_array_equal(np.asarray([f.counts[:5] for f in frames]), reference[:, :5])
        assert all(f.counts[8] == 0 for f in frames)
        plans[policy] = frames
    return tape, plans


def verify_cohort(cohort, paths, native):
    # The per-layer host histories are disjoint by construction. Tag their
    # contents independently even when two layers use the same logical row ID.
    layers = sorted(int(p.stem.rsplit("-l", 1)[1]) for p in paths)
    assert layers == list(range(1, ARENA_LAYERS))
    tapes, plans = zip(*(plan_one(path, native) for path in sorted(paths)), strict=True)
    input_bases = np.cumsum([0, *(t.pool for t in tapes)], dtype=np.int64)
    pool = ARENA_LAYERS * CAP + BANKS * PREFETCH_ROWS + BYPASS_ROWS
    initial = np.arange(pool, dtype=np.int32)
    bypass = initial[-BYPASS_ROWS:]
    results = []
    for policy in RETENTION:
        payload = np.full(pool, -1, dtype=np.int64)
        resident = initial[:ARENA_LAYERS * CAP].reshape(ARENA_LAYERS, CAP).copy()
        bank = initial[ARENA_LAYERS * CAP:-BYPASS_ROWS].reshape(BANKS, PREFETCH_ROWS).copy()
        transfers = np.zeros((len(tapes), 3), dtype=np.int64)
        read_checks = np.zeros(len(tapes), dtype=np.int64)
        frames = [p[policy] for p in plans]
        for step in range(len(frames[0])):
            owners = [-1] * BANKS

            def issue(index):
                slot = index % BANKS
                assert owners[slot] == -1
                plan = frames[index][step]
                payload[bank[slot, :len(plan.prefetch)]] = input_bases[index] + plan.prefetch
                owners[slot] = index

            issue(0)
            for index, layer in enumerate(layers):
                slot = index % BANKS
                assert owners[slot] == index
                if index + 1 < len(layers):
                    issue(index + 1)
                plan = frames[index][step]
                payload[resident[layer, plan.direct_dest]] = input_bases[index] + plan.direct_host
                payload[bypass[:len(plan.scratch_host)]] = input_bases[index] + plan.scratch_host
                visible = np.concatenate((resident[layer], bank[slot], bypass))
                want = input_bases[index] + tapes[index].demands[step]
                np.testing.assert_array_equal(payload[visible[plan.virtual_slots]], want)
                # Only swap published addresses after this layer's consumer.
                incoming = bank[slot, plan.promote_src].copy()
                released = resident[layer, plan.promote_dest].copy()
                resident[layer, plan.promote_dest] = incoming
                bank[slot, plan.promote_src] = released
                np.testing.assert_array_equal(payload[resident[layer, plan.promote_dest]],
                                              input_bases[index] + plan.prefetch[plan.promote_src])
                assert len(np.intersect1d(resident[layer], bank[slot])) == 0
                owners[slot] = -1
                read_checks[index] += want.size
                if step >= FIRST:
                    transfers[index] += plan.counts[2], plan.counts[4], len(incoming)
            assert owners == [-1] * BANKS
            np.testing.assert_array_equal(np.sort(np.concatenate((resident.ravel(), bank.ravel(), bypass))),
                                          initial)
        for layer, counts, checked in zip(layers, transfers, read_checks, strict=True):
            prefetch, demand, old_d2d = map(int, counts)
            results.append(dict(cohort=cohort, layer=layer, policy=policy, steps=len(frames[0])-FIRST,
                               checked_unique_reads=int(checked), prefetch_rows=prefetch,
                               demand_rows=demand, promoted_rows=old_d2d,
                               copy_promote_d2d_rows=old_d2d, swap_promote_d2d_rows=0))
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tapes", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    files = sorted(args.tapes.glob("*.npz"))
    groups = {}
    for path in files:
        groups.setdefault(path.stem.rsplit("-l", 1)[0], []).append(path)
    assert groups
    native = compile_native(args.out)
    with ThreadPoolExecutor(max_workers=min(4, len(groups))) as executor:
        results = executor.map(lambda item: verify_cohort(*item, native), groups.items())
    rows = [row for group in results for row in group]
    export(args.out / "slot-swaps.csv", rows)
    save(args.out / "slot-swaps.json", dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        code_sha256=digest(Path(__file__)), tapes={p.name: digest(p) for p in files},
        persistent_rows_per_layer=CAP, prefetch_rows_per_bank=PREFETCH_ROWS,
        bypass_rows=BYPASS_ROWS, model_layers=ARENA_LAYERS, banks=BANKS, first=FIRST,
        row_bytes=ROW_BYTES, new_address_bytes=(ARENA_LAYERS * CAP + BANKS * PREFETCH_ROWS) * 4,
        contract="Address replay. Logical retention and physical host copies stay identical.",
    ))


if __name__ == "__main__":
    main()
