"""Charge Main KV directories to model-wide HBM on identical §4.2 accesses."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
import multiprocessing
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, save
from horizonkv_mrc_rank_hysteresis import counter
from horizonkv_mrc_replay import compile_native, make_tape
from horizonkv_packed_row import (
    DIRECTORY_BLOCK, ELEMENTS, HEADS, PACKED_BYTES, RAW_BYTES, SCATTER_ESCAPES, bf16_words, encode,
)
from horizonkv_predictive_prefetch_cut import load_wave
from horizonkv_mrc_rerank_order import CANDIDATE_WIDTHS, COHORTS
from horizonkv_mrc_staging_budget import CAP, FIRST, PREFETCH_ROWS


LAYERS = 48
WORKING_SET = 4 * 2048
CODEBOOK_BYTES = 128
POLICIES = ("incumbent", "incumbent-rank-bin32")
NATIVE = None


def allocation(rows, directory):
    shared = 2 * PREFETCH_ROWS + WORKING_SET - rows
    return (LAYERS * rows + shared) * RAW_BYTES + LAYERS * directory


def effective_capacity(directory):
    # Released persistent slots also increase the single shared bypass tail.
    charged = math.ceil(LAYERS * directory / ((LAYERS - 1) * RAW_BYTES))
    rows = CAP - charged
    assert 0 < rows <= CAP
    assert allocation(rows, directory) <= allocation(CAP, 0)
    assert not directory or allocation(rows + 1, directory) > allocation(CAP, 0)
    return rows


def required_pack_fraction(reference_rows, rows):
    saving = (RAW_BYTES - PACKED_BYTES) / RAW_BYTES
    return max(0.0, (1 - reference_rows / rows) / saving) if rows else 0.0


def measure(task):
    cohort, layer, requests, sources = task
    pool, demand_views, predicted, writes = load_wave(layer, requests, sources)
    directories = {
        "raw": 0,
        "per-row": 8 * pool + CODEBOOK_BYTES,
        "block-bitmap": math.ceil(pool / DIRECTORY_BLOCK) * 16 + CODEBOOK_BYTES,
        "fixed-row-bitmap": math.ceil(pool / 32) * 4 + CODEBOOK_BYTES + 2 * HEADS * 256,
    }
    output = []
    for width in CANDIDATE_WIDTHS:
        tape = make_tape(pool, demand_views[width], predicted[:, :, :512], writes)
        run = counter(NATIVE, tape)
        for policy in POLICIES:
            reference = run(CAP, policy)
            ref_prefetch, ref_demand = map(int, reference[FIRST:].sum(axis=0)[[2, 4]])
            for layout, directory in directories.items():
                capacity = effective_capacity(directory)
                stats = reference if layout == "raw" else run(capacity, policy)
                np.testing.assert_array_equal(stats[:, 0], reference[:, 0])
                selected, hits, prefetch, used, demand = map(int, stats[FIRST:].sum(axis=0)[:5])
                assert hits + used + demand == selected
                total = prefetch + demand
                output.append(dict(cohort=cohort, layer=layer, width=width, policy=policy,
                                   layout=layout, logical_pool_rows=pool, directory_bytes_per_layer=directory,
                                   persistent_rows=capacity, model_budget_bytes=allocation(capacity, directory),
                                   steps=len(stats) - FIRST, selected_rows=selected, hits=hits,
                                   prefetch_rows=prefetch, demand_rows=demand, h2d_rows=total,
                                   reference_demand_rows=ref_demand, reference_h2d_rows=ref_prefetch + ref_demand,
                                   fraction_packed_to_match_demand=required_pack_fraction(ref_demand, demand),
                                   fraction_packed_to_match_total=required_pack_fraction(ref_prefetch + ref_demand, total)))
    return output


def sample_payloads(capture, tables):
    """Check frozen palettes on independent real long-context Main KV."""
    import torch

    manifest = json.loads((capture / "long-input-manifest.json").read_text())
    fixtures = capture / "fixtures"
    records = [json.loads(line) for line in (fixtures / "manifest_rank00.jsonl").read_text().splitlines()]
    inputs = {(row["request_ids"][0].split("__")[1], row["layer"]): row
              for row in records if row["steps"] == [0]}
    output = []
    def load(name):
        return torch.load(fixtures / name, weights_only=True, map_location="cpu", mmap=True)

    with np.load(tables, allow_pickle=False) as codebooks:
        for group in manifest["groups"]:
            if group["label"] not in ("RULER64K", "QA100K", "RULER128K"):
                continue
            for wave in group["waves"]:
                for layer in (12, 36):
                    record = inputs[f"wave{wave:03d}", layer]
                    frame = load(record["file"])
                    length = int(frame["seq_lens"][0])
                    prefix = f"{record['request_ids'][0]}_layer{layer:02d}_rank"
                    first, second = (load(f"{prefix}{rank:02d}_history.pt") for rank in (0, 1))
                    assert first["length"] == second["length"] == length
                    selected = frame["topk"][0]
                    intervals = dict(
                        native_selected=torch.unique(selected[(selected >= 0) & (selected < length - 1)]).long(),
                        uniform_history=torch.linspace(0, length - 2, 2048).long(),
                    )
                    for sample, ids in intervals.items():
                        assert ids.unique().numel() == ids.numel()
                        words = np.concatenate([
                            bf16_words(torch.cat((first[field][ids], second[field][ids]), dim=1))
                            for field in ("main_k", "main_v")
                        ], axis=1).reshape(-1, ELEMENTS)
                        _, _, size, escapes = encode(words, codebooks[f"layer{layer:02d}"])
                        scatter_rows = int((escapes <= SCATTER_ESCAPES).sum())
                        output.append(dict(group=group["label"], wave=wave, layer=layer, sample=sample,
                                           context=length, rows=len(size), packed_rows=int((size==PACKED_BYTES).sum()),
                                           codec_bytes=int(size.sum()), raw_bytes=len(size)*RAW_BYTES,
                                           zero_escape_rows=int((escapes == 0).sum()),
                                           scatter_packed_rows=scatter_rows,
                                           scatter_codec_bytes=scatter_rows * PACKED_BYTES + (len(size) - scatter_rows) * RAW_BYTES))
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shadow", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cohorts", nargs="+", default=(*COHORTS, "ruler-64k-test"))
    parser.add_argument("--payload-capture", type=Path)
    parser.add_argument("--tables", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.payload_capture is not None:
        if args.tables is None:
            parser.error("--payload-capture needs --tables")
        sample = sample_payloads(args.payload_capture, args.tables)
        export(args.out / "payload-samples.csv", sample)
        save(args.out / "payload-samples.json", dict(
            capture=str(args.payload_capture), tables_sha256=digest(args.tables),
            source_sha256=digest(args.payload_capture / "fixtures/manifest_rank00.jsonl"),
            rows=len(sample), timing_claims=False,
        ))
    if args.shadow is None:
        if args.payload_capture is None:
            parser.error("provide --shadow or --payload-capture")
        return
    source = args.shadow / "inputs.json"
    frozen = json.loads(source.read_text())
    manifest = Path(frozen["events_manifest"])
    assert digest(manifest) == frozen["manifest_sha256"]
    entries = [json.loads(line) for line in manifest.read_text().splitlines()]
    paths = {(row["request_id"], row["target_layer_id"]): manifest.parent / row["file"]
             for row in entries}
    jobs = []
    for wave in frozen["waves"]:
        cohort = f'{wave["workload"]}-{wave["wave"]}'
        if cohort in args.cohorts:
            requests = wave["requests"]
            for layer in range(1, LAYERS):
                jobs.append((cohort, layer, requests, [paths[r["request_id"], layer] for r in requests]))
    if len(jobs) != len(args.cohorts) * (LAYERS - 1):
        parser.error("Unknown or duplicate cohort")
    global NATIVE
    NATIVE = compile_native(args.out)
    rows = []
    with ProcessPoolExecutor(args.workers, mp_context=multiprocessing.get_context("fork")) as workers:
        for index, result in enumerate(workers.map(measure, jobs), 1):
            rows.extend(result)
            if index % 24 == 0 or index == len(jobs):
                print(f"{index}/{len(jobs)} layers verified", flush=True)
    export(args.out / "codec-budget.csv", rows)
    save(args.out / "codec-budget.json", dict(
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        script_sha256=digest(Path(__file__)), input_sha256=digest(source),
        manifest_sha256=digest(manifest), raw_model_budget_bytes=allocation(CAP, 0),
        raw_record_bytes=RAW_BYTES, compressed_record_bytes=PACKED_BYTES,
        fixed_prefetch_rows=PREFETCH_ROWS, model_layers=LAYERS, first=FIRST,
        counts="Online demand-confirmed residency replay. Byte estimates depend on actual packed fractions.",
    ))


if __name__ == "__main__":
    main()
