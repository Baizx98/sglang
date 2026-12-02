"""Replay one physical Main KV identity per shared prefix and model layer."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from itertools import chain
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import arrays, digest, export, jsonl, save

LAYERS = (1, 8, 16, 24, 36, 47)
CAPACITIES = (1024, 2048, 4096)
ISSUES = (0, 512)
BATCH = 4
BYTES = 2048


def common(a, b):
    return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def read_inputs(root, layers=LAYERS):
    chunks = {(r["request_id"], r["target_layer_id"]): root / "events" / r["file"]
              for r in jsonl(root / "events/manifest.jsonl")}
    cohorts = defaultdict(list)
    config = root / "run-config.json"
    steps = json.loads(config.read_text())["steps"] if config.is_file() else 64
    for r in jsonl(root / "requests.jsonl"):
        assert len(r["input_ids"]) == r["prompt_tokens"]
        r["steps"] = steps
        r["chunks"] = {l: chunks[r["rid"], l] for l in layers}
        cohorts[r["dataset"], r["split"], r["length_bucket_upper"]].append(r)
    return cohorts


def group_cases(cohorts, split, smoke=False):
    for (dataset, fold, length), records in sorted(cohorts.items()):
        if fold != split:
            continue
        # Lexicographic order makes the longest common prefix of any
        # consecutive group equal to that of its first and last requests.
        # Form cohorts using input tokens only, before reading the access traces.
        distinct = {r["input_ids_sha256"]: r for r in records}
        rows = sorted(distinct.values(), key=lambda r: (r["input_ids"], r["rid"]))
        index = 0
        while len(rows) >= BATCH:
            offset = max(range(len(rows) - BATCH + 1),
                         key=lambda i: common(rows[i]["input_ids"], rows[i + BATCH - 1]["input_ids"]))
            group = rows[offset:offset + BATCH]
            del rows[offset:offset + BATCH]
            name = f"{dataset}-{length}-{index:02}"
            yield name, dataset, fold, length, group
            index += 1
            if smoke:
                return


def unrelated_documents(cohorts, split):
    pools = defaultdict(list)
    for (_, fold, _), records in cohorts.items():
        if fold == split:
            for row in records:
                pools[row["document_sha256"]].append(row)
    documents = [sorted(items, key=lambda r: r["rid"]) for _, items in sorted(pools.items())]
    assert len(documents) >= BATCH and all(len(rows) == BATCH for rows in documents)
    for i in range(len(documents)):
        group = [documents[(i + j) % len(documents)][j] for j in range(BATCH)]
        yield f"unrelated-{i:02}", group[0]["dataset"], split, max(
            r["length_bucket_upper"] for r in group), group


def combine_waves(cases, documents_per_wave):
    for offset in range(0, len(cases) - documents_per_wave + 1, documents_per_wave):
        selected = cases[offset:offset + documents_per_wave]
        _, dataset, split, _, _ = selected[0]
        assert all(c[1:3] == (dataset, split) for c in selected)
        rows = list(chain.from_iterable(c[4] for c in selected))
        assert len({r["input_ids_sha256"] for r in rows}) == len(rows)
        yield f"combined-{offset:02}", dataset, split, max(c[3] for c in selected), rows


def map_ids(records):
    maps = []
    bases = np.cumsum([0] + [r["prompt_tokens"] + r["steps"] for r in records])
    share_len = []
    physical = np.arange(bases[-1], dtype=np.int32)
    for i, (start, stop) in enumerate(zip(bases[:-1], bases[1:], strict=True)):
        ids = physical[start:stop].copy()
        a = records[i]["input_ids"]
        # This experiment represents branches in one already-authorized prefix
        # namespace, using the same model, positions and original prefix state.
        # Share complete 64-row host pages; suffix pages remain private.
        candidates = [(common(a, records[j]["input_ids"]) // 64 * 64, j)
                      for j in range(i)]
        length, owner = max(candidates, default=(0, -1))
        if length:
            ids[:length] = maps[owner][:length]
        share_len.append(length)
        maps.append(ids)
    all_common = min(common(records[0]["input_ids"], r["input_ids"]) for r in records[1:])
    return bases, np.concatenate(maps), all_common, int(sum(share_len))


class Retain:
    def __init__(self, size, cap, mode):
        self.capacity = cap
        self.mode = mode
        self.resident = np.empty(0, dtype=np.int32)
        self.last = np.full(size, -1, dtype=np.int16)
        self.heat = np.zeros(size, dtype=np.float64)

    def commit(self, demand, t):
        self.last[demand] = t
        self.heat[demand] += 2 ** (t / 4)
        pool = np.union1d(self.resident, demand)
        if len(pool) > self.capacity:
            if self.mode == "lfu4":
                order = np.lexsort((pool, self.last[pool], self.heat[pool]))
            else:
                order = np.lexsort((pool, self.last[pool]))
            pool = pool[order[-self.capacity:]]
        self.resident = pool


def simulate(exact, predicted, canonical, cap, policy, issue, scope):
    cache = Retain(len(canonical), cap, policy)
    logical_requests = hit = h2d_p = h2d_d = 0
    collapsed_requests = compressed_p = compressed_d = ghost_p = ghost_d = 0
    repeated_p = repeated_d = 0
    identity = canonical if scope == "shared" else np.arange(len(canonical), dtype=np.int32)
    for t, (raw, guesses) in enumerate(zip(exact, predicted, strict=True)):
        d = identity[raw]
        logical_requests += len(d)
        collapsed_requests += len(np.unique(canonical[raw]))
        hit += np.count_nonzero(np.isin(d, cache.resident))
        d = np.unique(d)
        if issue:
            # Identical issued Top-M prefix for each logical request.
            pred = identity[np.concatenate([x[:issue] for x in guesses])]
        else:
            pred = np.empty(0, dtype=np.int32)
        p = np.unique(pred)
        p_absent = np.setdiff1d(p, cache.resident, assume_unique=True)
        available = np.union1d(cache.resident, p_absent)
        d_absent = np.setdiff1d(d, available, assume_unique=True)
        h2d_p += len(p_absent)
        h2d_d += len(d_absent)
        if scope == "private":
            # Same-step duplicate DMA alone. Private copies are still charged
            # against the resident capacity and their own policy is unchanged.
            p_merged = np.unique(canonical[p_absent])
            d_merged = np.setdiff1d(np.unique(canonical[d_absent]), p_merged, assume_unique=True)
            compressed_p += len(p_merged)
            compressed_d += len(d_merged)
            # Stronger conservative reference: consult all already-resident
            # aliases, but keep the original private cache admission/occupancy.
            known = np.unique(canonical[cache.resident])
            p_borrowed = np.setdiff1d(p_merged, known, assume_unique=True)
            d_borrowed = np.setdiff1d(d_merged, known, assume_unique=True)
            ghost_p += len(p_borrowed)
            ghost_d += len(d_borrowed)
        else:
            # HostLayer already uses a canonical resident directory. Its
            # scatter gather still stages each occurrence of a physical miss.
            repeated_p += np.count_nonzero(np.isin(pred, p_absent))
            repeated_d += np.count_nonzero(np.isin(identity[raw], d_absent))
        cache.commit(d, t)
    rows = [(scope, h2d_p, h2d_d)]
    if scope == "private":
        rows += [("dma-coalesced", compressed_p, compressed_d), ("borrow-resident", ghost_p, ghost_d)]
    else:
        rows.append(("canonical-duplicate-dma", repeated_p, repeated_d))
    return [dict(scope=kind, policy=policy, capacity_per_request=cap // len(predicted[0]), issue=issue,
                 requests=logical_requests, unique_within_step=collapsed_requests,
                 private_or_shared_start_hits=hit, prefetch_loads=pre,
                 demand_loads=needed, bytes_per_row=BYTES) for kind, pre, needed in rows]


def worker(task):
    (name, dataset, fold, length, records), layer = task
    bases, aliases, all_common, saved_rows = map_ids(records)
    packs = [arrays(r, layer, True) for r in records]
    d = [np.concatenate([x[x >= 0] + start for x, start in zip(rows, bases[:-1], strict=True)])
         for rows in zip(*(p[0] for p in packs), strict=True)]
    p = [tuple(x[x >= 0] + start for x, start in zip(rows, bases[:-1], strict=True))
         for rows in zip(*(p[1] for p in packs), strict=True)]
    assert all(len(np.unique(ids)) == len(ids) for ids in d)
    assert all(len(np.unique(ids)) == len(ids) for group in p for ids in group)
    working_set = np.unique(np.concatenate(d))
    working_counts = dict(logical_distinct_rows=len(working_set),
                          canonical_distinct_rows=len(np.unique(aliases[working_set])))
    rows = []
    for cap in CAPACITIES:
        for issue in ISSUES:
            for replacement in ("lru", "lfu4"):
                for scope in ("private", "shared"):
                    rows.extend(simulate(d, p, aliases, cap * len(records), replacement, issue, scope))
    info = dict(unit=name, dataset=dataset, split=fold, length_bucket=length, batch=len(records),
                layer=layer, common_prompt_tokens=all_common, dedup_prompt_rows=saved_rows,
                min_prompt_tokens=min(r["prompt_tokens"] for r in records))
    return [info | working_counts | r for r in rows]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--split", default="test")
    parser.add_argument("--layers", nargs="+", type=int, choices=range(1, 48), default=LAYERS)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--unrelated-documents", action="store_true")
    parser.add_argument("--combine", type=int, choices=(1, 2, 4), default=1,
                        help="Merge disjoint four-question document groups in one batch")
    cfg = parser.parse_args()
    source, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    layers = tuple(dict.fromkeys(cfg.layers))
    if cfg.smoke:
        layers = layers[:1]
    cohorts = read_inputs(source, layers)
    cases = list(unrelated_documents(cohorts, cfg.split) if cfg.unrelated_documents else
                 group_cases(cohorts, cfg.split, cfg.smoke and cfg.combine == 1))
    if cfg.combine > 1:
        cases = list(combine_waves(cases, cfg.combine))
    if cfg.smoke:
        cases = cases[:1]
    manifest = [dict(unit=name, dataset=dataset, split=split, length_bucket=length,
                     request_ids=[r["rid"] for r in rs], case_ids=[r["case_id"] for r in rs],
                     input_hashes=[r["input_ids_sha256"] for r in rs])
                for name, dataset, split, length, rs in cases]
    tasks = [(case, l) for case in cases for l in layers]
    print(f"{len(cases)} B{BATCH * cfg.combine} cohorts, {len(tasks)} layer cases", flush=True)
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        rows = list(chain.from_iterable(pool.map(worker, tasks)))
    export(out / "shared-prefix-by-layer.csv", rows)
    save(out / "manifest.json", dict(
        source=str(source), code_sha256=digest(Path(__file__)),
        input_sha256={f: digest(source / f) for f in ("requests.jsonl", "events/manifest.jsonl")},
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        cohorts=manifest, capacities=CAPACITIES, issues=ISSUES, layers=layers,
        batch=BATCH * cfg.combine, alignment_rows=64, smoke=cfg.smoke, rows=len(rows),
        unrelated_documents=cfg.unrelated_documents,
        contract="Distinct actual prompts grouped by matching input prefix; synchronized replay "
                 "of recorded steps; physical aliases model established prefix-cache identity."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
