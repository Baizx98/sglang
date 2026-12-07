"""Build aligned B4 tapes from distinct audited Keye shadow request streams."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import csv
import json
from pathlib import Path

import numpy as np

from analyze_horizonkv_predictive import load_chunk
from horizonkv_activation_cache import digest, save


TASKS = ("niah_multikey_1", "qa_1", "vt", "cwe")
LONG_DOMAINS = ("Code Repository Understanding", "Long In-context Learning",
                "Long Structured Data Understanding", "Long-dialogue History Understanding")
K = 2048
P = 512


def select_waves(requests):
    for length in (32768, 65536, 131072):
        for split in ("calibration", "test"):
            wave = []
            for task in TASKS:
                candidates = [r for r in requests if r["dataset"] == "RULER"
                              and int(r["length_bucket"]) == length
                              and r["split"] == split and r["task_name"] == task]
                assert len(candidates) == 1
                wave.append(candidates[0])
            yield f"ruler-{length//1024}k", split, wave
    domains = []
    for task in LONG_DOMAINS:
        domains.append(sorted((r for r in requests if r["dataset"] == "LongBench-v2"
                               and r["task_name"] == task and r["split"] == "test"
                               and int(r["prompt_tokens"]) >= 81920),
                              key=lambda row: row["request_id"])[:2])
    assert all(len(rows) == 2 for rows in domains)
    for i in range(2):
        yield "longbench-v2", f"test-{i}", [rows[i] for rows in domains]


def load_layer(job):
    label, split, layer, wave, paths, target = job
    demand, prediction, strength, raw_writes = [], [], [], []
    offset = 0
    for meta, path in zip(wave, paths, strict=True):
        trace = load_chunk(path)
        assert trace["target_layer_id"] == max(1, layer) and trace["request_id"] == meta["request_id"]
        assert trace["schema_version"] == 2 and trace["exact_main"]
        assert not trace["prediction_uses_current_key"]
        tokens = int(meta["prompt_tokens"])
        rows = trace["rows"]
        assert [r["step"] for r in rows] == list(range(64))
        for row in rows:
            assert row["context_len"] == tokens + row["step"] + 1
        topk_field = "exact_indices" if layer else "previous_layer_indices"
        exact = np.stack([r[topk_field].numpy().reshape(-1) for r in rows]).astype(np.int32)
        assert exact.shape == (64, K)
        current = tokens + np.arange(64, dtype=np.int32)
        if layer:
            top = np.stack([r["candidates"].numpy().reshape(-1)[:P+1] for r in rows]).astype(np.int32)
            np.testing.assert_array_equal(top[:, 0], current)
            cand = top[:, 1:]
        else:
            cand = np.empty((64, 0), dtype=np.int32)
        for a in (exact, cand):
            assert np.all(a >= 0) and np.all(a < tokens + np.arange(1, 65)[:, None])
            assert np.all(np.diff(np.sort(a, axis=1), axis=1) > 0)
        # Scores are calibrated within each request and step. Uncovered exact
        # rows receive no candidate-score priority. Original native order is
        # kept separately, with no assumption of an ordered Top-k kernel.
        score_rank = np.zeros_like(exact, dtype=np.uint16)
        for step, row in enumerate(rows if layer else ()):
            ids = row["candidates"].numpy().reshape(-1)
            scores = row["candidate_scores"].numpy().reshape(-1)
            order = np.argsort(-scores, kind="stable")
            value_by_position = np.zeros(row["context_len"], dtype=np.uint16)
            covered = ids[order] >= 0
            value_by_position[ids[order[covered]]] = len(order) - np.flatnonzero(covered)
            score_rank[step] = value_by_position[exact[step]]
        demand.append(np.where(exact == current[:, None], -1, exact + offset))
        prediction.append(cand + offset)
        strength.append(score_rank)
        raw_writes.append(current + offset)
        offset += tokens + 64
    np.savez(target, demands=np.stack(demand, axis=1), prefetch=np.stack(prediction, axis=1),
             strength=np.stack(strength, axis=1), writes=np.stack(raw_writes, axis=1),
             pool_rows=offset)
    return label, split, layer


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=8)
    cfg = ap.parse_args()
    cfg.out.mkdir(parents=True, exist_ok=True)
    metadata = cfg.root / "tables/request-metadata.csv"
    with metadata.open() as stream:
        waves = list(select_waves(list(csv.DictReader(stream))))
    event_dir = cfg.root / "combined330/events"
    manifest = event_dir / "manifest.jsonl"
    with manifest.open() as stream:
        entries = [json.loads(line) for line in stream]
    paths = {(r["request_id"], r["target_layer_id"]): event_dir / r["file"] for r in entries}
    assert len(paths) == len(entries)
    jobs = []
    for label, split, wave in waves:
        for layer in range(48):
            target = cfg.out / f"{label}-{split}-l{layer:02}.npz"
            jobs.append((label, split, layer, wave,
                         [paths[meta["request_id"], max(1, layer)] for meta in wave], target))
    with ProcessPoolExecutor(max_workers=cfg.workers) as executor:
        for i, result in enumerate(executor.map(load_layer, jobs), 1):
            if i % 24 == 0:
                print(i, len(jobs), result, flush=True)
    save(cfg.out / "inputs.json", dict(
        metadata=str(metadata), events_manifest=str(manifest),
        metadata_sha256=digest(metadata), manifest_sha256=digest(manifest),
        waves=[dict(workload=name, wave=split, requests=wave) for name, split, wave in waves],
        files=len(jobs), layers=list(range(48)),
        source_note="PP2 exact-main single-request streams aligned offline, disjoint request namespaces",
    ))


if __name__ == "__main__":
    main()
