"""Compare Keye HostLayer gathers using live radix aliases and concurrent requests."""
import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from horizonkv_activation_cache import digest, export, jsonl, save
from horizonkv_predictive_runtime import inventory, post
from horizonkv_shared_prefix import BATCH, common

GPUS = ("GPU-19717dbe-cbf8-b0b8-744d-1cb9a9365822",
        "GPU-79886749-8f57-63a5-8c8e-8a68a085565a")
MODES = ("original", "compact")
PREFIX = "sharedlive__"
SEED = 20261202


def make_waves(source):
    docs = defaultdict(list)
    for r in jsonl(source):
        docs[r["group"]].append(r)
    by_bucket = defaultdict(list)
    for name, rows in sorted(docs.items()):
        assert len(rows) == BATCH
        assert len({r["input_ids_sha256"] for r in rows}) == BATCH
        by_bucket[rows[0]["length_bucket_upper"]].append((name, rows))
    chosen = [rows for variants in by_bucket.values() for _, rows in variants[:2]]
    chosen.sort(key=lambda rows: max(r["prompt_tokens"] for r in rows))
    # Reuse the same four distinct requests in a fresh batch after intervening
    # allocations. The unrelated control takes four distinct source papers.
    waves = [("short", chosen[0]), ("long", chosen[-1]),
             ("unrelated", [rows[0] for rows in chosen]), ("short-repeat", chosen[0])]
    final = []
    for name, rows in waves:
        n = min(common(rows[0]["input_ids"], row["input_ids"]) for row in rows[1:])
        shared = n // 64 * 64
        requests = [dict(input_ids=r["input_ids"], rid=f"{PREFIX}{name}__{i}",
                         original_id=r["rid"], input_sha256=r["input_ids_sha256"])
                    for i, r in enumerate(rows)]
        final.append(dict(name=name, aligned_prefix=shared, requests=requests))
    assert final[2]["aligned_prefix"] == 0
    return final


def launch(root, mode, cfg, waves):
    deadline = time.monotonic() + 45
    while True:
        try:
            selected = inventory(GPUS, require_idle=True)
            break
        except RuntimeError as exc:
            if "another compute process" not in str(exc) or time.monotonic() >= deadline:
                raise
            time.sleep(2)
    root.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KEYE_", "SGLANG_"))}
    options = dict(
        CUDA_VISIBLE_DEVICES=",".join(GPUS), KEYE_SM80_DSA="1", KEYE_SM80_EXACT_TOPK="1",
        KEYE_HORIZON_STORAGE="lru", KEYE_HORIZON_HOST_RADIX="1",
        KEYE_HORIZON_CACHE_TOKENS=str(cfg.capacity * BATCH),
        KEYE_HORIZON_COMPACT_BATCH_KV="1" if mode == "compact" else "0",
        KEYE_HORIZON_CANONICAL_PREFETCH_WIDTH=str(cfg.prefetch_width),
        KEYE_HORIZON_PROBE_DIR=str(root / "probe"), KEYE_HORIZON_RID_PREFIX=PREFIX,
        KEYE_HORIZON_SELECTION_PREFIX=PREFIX, KEYE_HORIZON_SAVE_SET_STEPS="0",
        KEYE_SM80_PREFILL_SCORE_CHUNK="64", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4",
        PYTHONUNBUFFERED="1", SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="false")
    env.update(options)
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path",
               "/Tan/model/Keye-VL-2.0-30B-A3B", "--trust-remote-code", "--host", "127.0.0.1",
               "--port", str(cfg.port), "--tp-size", "1", "--pp-size", "2",
               "--pp-max-micro-batch-size", str(BATCH), "--attention-backend", "keye_sa",
               "--context-length", "12288", "--max-total-tokens", "48000",
               "--max-running-requests", str(BATCH), "--chunked-prefill-size", "4096",
               "--mem-fraction-static", ".90", "--disable-cuda-graph",
               "--disable-custom-all-reduce", "--disable-overlap-schedule",
               "--dtype", "bfloat16", "--random-seed", str(SEED), "--skip-server-warmup"]
    save(root / "launch.json", dict(command=command, environment=options, devices=selected,
         commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()))
    with (root / "server.log").open("x") as log:
        server = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                  start_new_session=True)
    url = f"http://127.0.0.1:{cfg.port}"
    try:
        deadline = time.monotonic() + 700
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"{mode} server exited with {server.returncode}")
            try:
                with urlopen(url + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(2)
        else:
            raise TimeoutError(f"Keye server {mode} did not become ready")
        for wave in waves:
            # PP can retire the batch after the last response reaches HTTP.
            post(url + "/flush_cache?timeout=30", {})
            rs = wave["requests"]
            prefix = wave["aligned_prefix"]
            if prefix:
                post(url + "/generate", dict(input_ids=rs[0]["input_ids"][:prefix],
                     rid=f"warmup__{wave['name']}", sampling_params=dict(temperature=0,
                     max_new_tokens=1, ignore_eos=True)))
            response = post(url + "/generate", dict(
                input_ids=[r["input_ids"] for r in rs], rid=[r["rid"] for r in rs],
                sampling_params=dict(temperature=0, max_new_tokens=cfg.steps + 1,
                                      ignore_eos=True), stream=False, return_logprob=True))
            assert isinstance(response, list) and len(response) == BATCH
            assert all(len(r["output_ids"]) == cfg.steps + 1 for r in response)
            save(root / f"response-{wave['name']}.json", response)
            print(mode, wave["name"], "cached input tokens", [
                r["meta_info"].get("cached_tokens") for r in response], flush=True)
        # Give the asynchronous probe writer a chance to finish via its
        # reported count. Its completion flush is independent of responses.
        goal = len(waves) * 48 * BATCH * cfg.steps
        deadline = time.monotonic() + 90
        while time.monotonic() < deadline:
            files = sorted((root / "probe").glob("probe_rank_*.jsonl"))
            logged = sum(sum(len(x["request_ids"]) for x in jsonl(f) if
                             x["kind"] == "physical_batch") for f in files)
            if logged == goal:
                return
            time.sleep(1)
        raise RuntimeError(f"{mode} physical audit emitted {logged}/{goal} request frames")
    finally:
        if server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL)
                server.wait()


def summarize(root, waves, steps, prefetch_width):
    per_mode = {}
    for mode in MODES:
        frames = defaultdict(dict)
        for file in sorted((root / mode / "probe").glob("probe_rank_*.jsonl")):
            for r in jsonl(file):
                if r["kind"] != "physical_batch":
                    continue
                ids = r["request_ids"]
                ticks = r["decode_steps"]
                k = tuple(sorted(zip(ids, ticks, strict=True)))
                frame = (r["layer_id"], k)
                assert frame not in frames, frame
                frames[frame] = r
        per_mode[mode] = frames
    left, right = (per_mode[m] for m in MODES)
    assert left.keys() == right.keys(), "Online batches or decode steps differ across arms"
    windows = defaultdict(list)
    for (layer, key), a in left.items():
        b = right[layer, key]
        assert a["topk_by_request"] == b["topk_by_request"], (layer, key)
        assert a.get("prefetch_candidates") == b.get("prefetch_candidates"), (layer, key)
        if prefetch_width and layer:
            assert set(a["prefetch_candidates"]) == set(a["request_ids"])
        else:
            assert a.get("prefetch_candidates") is None
        for f in ("logical_selected", "physical_selected", "main_row_bytes"):
            assert a[f] == b[f], (layer, key, f)
        assert a["miss_copies"] >= b["miss_copies"]
        assert a.get("prefetch_copies", 0) >= b.get("prefetch_copies", 0)
        win = key[0][0].split("__")[1]
        assert all(rid.split("__")[1] == win for rid, _ in key)
        windows[win].append(dict(wave=win, layer=layer,
                batch=len(key), max_step=max(t for _, t in key),
                logical_rows=a["logical_selected"], physical_rows=a["physical_selected"],
                original_miss_copies=a["miss_copies"], compact_miss_copies=b["miss_copies"],
                original_prefetch_copies=a.get("prefetch_copies", 0),
                compact_prefetch_copies=b.get("prefetch_copies", 0),
                prefetch_candidates_verified=(a.get("prefetch_candidates") is not None),
                original_staged_rows=a["staged_rows"], compact_staged_rows=b["staged_rows"],
                bytes_per_row=a["main_row_bytes"]))
    for w in waves:
        a, b = (json.loads((root / m / f"response-{w['name']}.json").read_text())
                for m in MODES)
        assert [r["output_ids"] for r in a] == [r["output_ids"] for r in b]
        for x, y in zip(a, b, strict=True):
            for k in ("output_token_logprobs",):
                assert x["meta_info"][k] == y["meta_info"][k], (w["name"], k)
        group = windows[w["name"]]
        assert sum(r["batch"] for r in group) == steps * 48 * BATCH
        if w["aligned_prefix"]:
            assert any(r["physical_rows"] < r["logical_rows"] for r in group if r["batch"] == BATCH)
        else:
            assert all(r["physical_rows"] == r["logical_rows"] for r in group)
    export(root / "live-by-frame.csv", [r for records in windows.values() for r in records])
    save(root / "audit.json", dict(steps=steps, layers=48, modes=MODES, model_outputs_equal=True,
         prefetch_width=prefetch_width, prefetch_candidate_identity_verified=bool(prefetch_width),
         token_logprobs_equal=True, exact_topk_equal=True,
         waves={w["name"]: dict(aligned_prefix=w["aligned_prefix"],
                matched_batches=len(windows[w["name"]]),
                matched_full_batches=sum(r["batch"] == BATCH for r in windows[w["name"]]))
                for w in waves}))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--requests", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--port", type=int, default=31391)
    p.add_argument("--capacity", type=int, default=2048)
    p.add_argument("--steps", type=int, default=12)
    p.add_argument("--prefetch-width", type=int, choices=(0, 512), default=0)
    p.add_argument("--mode", choices=(*MODES, "both", "audit"), default="both")
    cfg = p.parse_args()
    cfg.out = cfg.out.resolve()
    cfg.out.mkdir(exist_ok=True, parents=True)
    waves = make_waves(cfg.requests.resolve())
    save(cfg.out / "frozen.json", dict(input_sha256=digest(cfg.requests), seed=SEED,
         capacity=cfg.capacity, steps=cfg.steps, prefetch_width=cfg.prefetch_width, waves=[
            w | {"requests": [{k: v for k, v in r.items() if k != "input_ids"}
                              for r in w["requests"]]} for w in waves]))
    modes = MODES if cfg.mode == "both" else () if cfg.mode == "audit" else (cfg.mode,)
    for mode in modes:
        launch(cfg.out / mode, mode, cfg, waves)
    if all(all((cfg.out / mode / f"response-{w['name']}.json").exists() for w in waves)
           for mode in MODES):
        summarize(cfg.out, waves, cfg.steps, cfg.prefetch_width)
    print(cfg.out, flush=True)


if __name__ == "__main__":
    main()
