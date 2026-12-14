"""Collect real C1 long-context fixtures on A6000+L40S, excluding all timing."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
import urllib.request

from horizonkv_single_runtime import GPU, INPUT_GPUS, REPO, notify, save, update
from horizonkv_predictive_runtime import inventory
from run_horizonkv_motivation import run_wave


def freeze(root, samples, selected_groups, layers, input_gpus):
    source = REPO / "data/horizonkv-motivation/2026-10-14_pilot-v01/workloads-v02/requests.jsonl"
    rows = [json.loads(line) for line in source.read_text().splitlines()]
    ruler = lambda bucket: sorted([r for r in rows if r["task"] == "niah_multikey_1" and
                                   r["length_bucket_upper"] == bucket], key=lambda r: r["case_id"])[:samples]
    qa = lambda target, lo, hi: sorted([r for r in rows if r["task"] == "Single-Document QA" and
                                      lo <= r["prompt_tokens"] <= hi],
                                     key=lambda r: (abs(r["prompt_tokens"]-target), r["case_id"]))[:samples]
    groups = [("QA16K", qa(16384, 8192, 16384)), ("RULER32K", ruler(32768)),
              ("RULER64K", ruler(65536)), ("QA100K", qa(100000, 90000, 110000)),
              ("RULER128K", ruler(131072))]
    waves = []
    group_records = []
    for label, selected in groups:
        if selected_groups and label not in selected_groups:
            continue
        assert len(selected) == samples, (label, len(selected))
        first = len(waves)
        for row in selected:
            assert row["prompt_tokens"] + 48 <= 131328
            waves.append(dict(wave=len(waves), group=label, rows=[row]))
        group_records.append(dict(label=label, first_wave=first, waves=list(range(first, len(waves))),
                                  case_ids=[r["case_id"] for r in selected],
                                  actual_input_tokens=[r["prompt_tokens"] for r in selected]))
    manifest = dict(source=str(source), source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
                    selection="Outcome-independent first case IDs for RULER; closest actual input length for QA; no truncation/repetition",
                    seed=20261014, groups=group_records, waves=waves,
                    input_gpus=input_gpus, layers=layers, capture_concurrency=1,
                    note="C1 collection avoids full-model HBM OOM; any merged C4 layer replay is not C4 end-to-end serving")
    save(root / "long-input-manifest.json", manifest)
    return manifest


def check_wave(result, item, fixtures, layers, ranks, steps):
    row, = item["rows"]
    rid = f"replay__wave{item['wave']:03d}__{row['case_id']}"
    if len(result) != 1 or result[0]["rid"] != rid:
        raise RuntimeError(f"Missing response for {rid}")
    response = result[0]["response"]
    meta = response.get("meta_info", {})
    finish = meta.get("finish_reason") or {}
    outputs = response.get("output_ids", [])
    if finish.get("type") not in {"stop", "length"} or meta.get("prompt_tokens") != row["prompt_tokens"]:
        raise RuntimeError(f"{rid} did not finish on the full prompt: {finish}")
    captured = min(steps, len(outputs) - 1)
    if captured < 1:
        raise RuntimeError(f"{rid} produced no Decode frames")
    for rank in range(ranks):
        manifest = fixtures / f"manifest_rank{rank:02d}.jsonl"
        records = (json.loads(line) for line in manifest.read_text().splitlines()) if manifest.is_file() else ()
        frames = {(r["layer"], r["steps"][0]): fixtures / r["file"]
                  for r in records if r["request_ids"] == [rid]}
        for layer in layers:
            history = fixtures / f"{rid}_layer{layer:02d}_rank{rank:02d}_history.pt"
            if not history.is_file() or not history.stat().st_size:
                raise RuntimeError(f"Missing history fixture {history}")
            for step in range(captured):
                frame = frames.get((layer, step))
                if frame is None or not frame.is_file() or not frame.stat().st_size:
                    raise RuntimeError(f"Missing frame for {rid}, rank {rank}, layer {layer}, step {step}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--samples", type=int, default=4)
    parser.add_argument("--freeze-only", action="store_true")
    parser.add_argument("--start-wave", type=int, default=0)
    parser.add_argument("--groups", nargs="+", choices=("QA16K", "RULER32K", "RULER64K", "QA100K", "RULER128K"))
    parser.add_argument("--layers", type=int, nargs="+", default=(1, 12, 24, 36, 47))
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--port", type=int, default=31121)
    parser.add_argument("--startup-timeout", type=int, default=900)
    parser.add_argument("--single-l40s", action="store_true")
    parser.add_argument("--max-total-tokens", type=int, default=140000)
    parser.add_argument("--cpu-offload-gb", type=int, default=34,
                        help="Offload allowance for single-L40S input collection")
    parser.add_argument("--quiet-notify", action="store_true")
    args = parser.parse_args()
    root = args.run_dir.resolve()
    gpus = INPUT_GPUS[1:] if args.single_l40s else INPUT_GPUS
    manifest_path = root / "long-input-manifest.json"
    manifest = (json.loads(manifest_path.read_text()) if manifest_path.exists()
                else freeze(root, args.samples, args.groups, args.layers, gpus))
    if args.freeze_only:
        print(json.dumps(manifest["groups"]))
        return
    if manifest["input_gpus"] != gpus or tuple(manifest.get("layers", args.layers)) != tuple(args.layers):
        parser.error("GPU selection or layers differ from the frozen capture")
    longest = max(row["prompt_tokens"] for wave in manifest["waves"] for row in wave["rows"])
    if args.max_total_tokens < longest + args.steps + 8:
        parser.error("The token pool must fit the longest frozen prompt and generated tokens")
    fixtures = root / "fixtures"
    completed = set()
    for item in manifest["waves"]:
        path = root / f"input-wave{item['wave']:03d}.json"
        if path.exists():
            check_wave(json.loads(path.read_text()), item, fixtures, args.layers, len(gpus), args.steps)
            completed.add(item["wave"])
    inventory(gpus, require_idle=True)
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path", "/Tan/model/Keye-VL-2.0-30B-A3B",
               "--trust-remote-code", "--host", "127.0.0.1", "--port", str(args.port), "--tp-size", str(len(gpus)),
               "--attention-backend", "keye_sa", "--context-length", "131328",
               "--max-total-tokens", str(args.max_total_tokens),
               "--max-running-requests", "1", "--chunked-prefill-size", "1024", "--mem-fraction-static", "0.85",
               "--disable-cuda-graph", "--disable-custom-all-reduce", "--disable-radix-cache",
               "--disable-overlap-schedule", "--dtype", "bfloat16", "--random-seed", "20261014"]
    if args.single_l40s:
        command.extend(("--cpu-offload-gb", str(args.cpu_offload_gb), "--skip-server-warmup"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=",".join(gpus), KEYE_SM80_DSA="1",
               KEYE_SM80_EXACT_TOPK="1", KEYE_LAYER_REPLAY_DIR=str(fixtures),
               KEYE_LAYER_REPLAY_LAYERS=",".join(map(str, args.layers)),
               KEYE_LAYER_REPLAY_STEPS=str(args.steps),
               OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    if args.single_l40s:
        env["SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION"] = "false"
    save(root / "long-capture-command.json", dict(command=command, gpus=gpus, layers=args.layers, steps=args.steps,
         source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO, text=True).strip(),
         timing_evidence=False))
    server = None
    try:
        with (root / "long-capture-server.log").open("w") as log:
            server = subprocess.Popen(command, env=env, cwd=REPO, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        update(root, phase="loading_long_input_model", child_pid=server.pid, total_waves=len(manifest["waves"]),
               detail="单请求长输入采集，无性能测量。")
        deadline = time.monotonic() + args.startup_timeout
        url = f"http://127.0.0.1:{args.port}"
        while time.monotonic() < deadline:
            if server.poll() is not None:
                raise RuntimeError(f"long input server exited {server.returncode}")
            try:
                with urllib.request.urlopen(url + "/health", timeout=2) as response:
                    if response.status == 200:
                        break
            except OSError:
                pass
            time.sleep(3)
        else:
            raise TimeoutError("long input server startup")
        with urllib.request.urlopen(url + "/server_info", timeout=15) as response:
            limit = json.load(response)["max_req_input_len"]
        if longest >= limit:
            raise RuntimeError(f"Server input limit {limit} cannot fit frozen prompt of {longest} tokens")
        for ordinal, item in enumerate(manifest["waves"]):
            wave = item["wave"]
            if wave in completed or wave < args.start_wave:
                continue
            update(root, phase="collecting_long_inputs", completed_waves=len(completed),
                   detail=f"{item['group']} C1 wave {ordinal+1}/{len(manifest['waves'])}; L={item['rows'][0]['prompt_tokens']}")
            result = run_wave(url, item["rows"], f"replay__wave{wave:03d}", args.steps + 8, 1800)
            check_wave(result, item, fixtures, args.layers, len(gpus), args.steps)
            save(root / f"input-wave{wave:03d}.json", result)
            completed.add(wave)
            if not args.quiet_notify and (ordinal+1) % args.samples == 0:
                notify(f"HorizonKV长输入：{item['group']}真实输入{ordinal+1}/{len(manifest['waves'])}完成；采集耗时不作性能结果。")
        complete = len(completed) == len(manifest["waves"])
        if complete:
            save(root / "long-input-complete.json", dict(waves=len(completed)))
        update(root, phase="long_inputs_completed" if complete else "long_inputs_partial",
               completed_waves=len(completed), detail="长输入采集结束，已核验生成和逐层回放文件。")
    finally:
        if server is not None and server.poll() is None:
            os.killpg(server.pid, signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid, signal.SIGKILL); server.wait()
        update(root, child_pid=None)


if __name__ == "__main__":
    main()
