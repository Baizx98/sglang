"""Freeze Agent and tool-free dialogue inputs and capture exact Keye Main KV."""
import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time
from urllib.request import urlopen

from horizonkv_activation_cache import digest, jsonl, save
from horizonkv_predictive_runtime import inventory, post
from run_horizonkv_shared_prefix_live import GPUS

SEED = 20261202
LAYERS = (1, 12, 24, 36, 47)


def hash_ids(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def agent_inputs(root):
    inputs = []
    for data, maximum in (("swe", 4), ("bfcl", 2)):
        groups = defaultdict(list)
        for r in jsonl(root / "cohort-v2" / f"{data}-requests.jsonl"):
            if 3072 <= r["prompt_tokens"] <= 32768:
                groups[r["session_id"]].append(r)
        groups = {k: vals for k, vals in groups.items() if len(vals) >= 2}
        names = sorted(groups, key=lambda s: hashlib.sha256(f"{SEED}:{s}".encode()).digest())
        assert len(names) >= maximum
        for i, group in enumerate(names[:maximum]):
            ordered = sorted(groups[group], key=lambda r: r["turn"])
            for r in (ordered[0], ordered[-1]):
                inputs.append(dict(dataset="SWE-bench Verified" if data == "swe" else "BFCL",
                    split="calibration" if i == 0 else "test", session=group, turn=r["turn"],
                    source_rid=r["rid"], input_ids=r["input_ids"]))
    return inputs


def agent_turn_inputs(root, turns=4):
    """Select a chronological middle window from each held-out SWE session."""
    by_session = defaultdict(list)
    for row in jsonl(root / "cohort-v2" / "swe-requests.jsonl"):
        if row["split"] == "heldout" and 3072 <= row["prompt_tokens"] <= 32768:
            by_session[row["session_id"]].append(row)
    inputs = []
    for session, rows in sorted(by_session.items()):
        ordered = sorted(rows, key=lambda r: r["turn"])
        start = max(0, (len(ordered)-turns)//2)
        window = ordered[start:start+turns]
        if len(window) != turns or any(b["turn"] != a["turn"]+1 for a, b in zip(window, window[1:])):
            raise ValueError(f"No consecutive middle window for {session}")
        for row in window:
            inputs.append(dict(dataset=row["dataset"], split="test", session=session,
                               turn=row["turn"], source_rid=row["rid"], input_ids=row["input_ids"]))
    if len(by_session) < 5:
        raise ValueError("The four-concurrent schedule needs at least five distinct sessions")
    return inputs


def chat_inputs(root, sessions=4, turns=2, calibration_sessions=1):
    import pyarrow.parquet as pq
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained("/Tan/model/Keye-VL-2.0-30B-A3B", trust_remote_code=True)
    found = []
    selected = 0
    for f in sorted(root.glob("*.parquet")):
        parquet = pq.ParquetFile(f)
        for batch in parquet.iter_batches(batch_size=256, columns=["conversation_id", "conversation", "language"]):
            for row in batch.to_pylist():
                messages = row["conversation"]
                if (row["language"] != "English" or len(messages) < 6
                        or any(m["role"] not in ("user", "assistant") for m in messages)):
                    continue
                if sum(len(m["content"]) for m in messages) < 14000:
                    continue
                eligible = []
                for i, m in enumerate(messages):
                    if i >= 2 and m["role"] == "user":
                        prompt = tok.apply_chat_template(messages[:i+1], tokenize=False,
                                                         add_generation_prompt=True)
                        ids = tok.encode(prompt, add_special_tokens=False)
                        if 3072 <= len(ids) <= 32768:
                            eligible.append((i // 2, ids))
                if len(eligible) < turns:
                    continue
                session = row["conversation_id"]
                positions = [i*(len(eligible)-1)//(turns-1) for i in range(turns)]
                for index in positions:
                    t, ids = eligible[index]
                    found.append(dict(dataset="LMSYS-Chat-1M", split="calibration" if selected < calibration_sessions else "test",
                                      session=session, turn=t, source_rid=f"{session}:{t}", input_ids=ids))
                selected += 1
                if selected == sessions:
                    return found
    raise ValueError("Insufficient multi-turn chat dialogues")


def freeze(out, agent, chat, history_only=False, agent_multi_only=False):
    if agent_multi_only:
        rows = agent_turn_inputs(agent)
    elif history_only:
        rows = chat_inputs(chat, sessions=6, turns=4, calibration_sessions=2)
    else:
        rows = agent_inputs(agent) + chat_inputs(chat)
    for i, r in enumerate(rows):
        r.update(rid=f"replay__kvrows__{i:03d}", input_sha256=hash_ids(r["input_ids"]),
                 prompt_tokens=len(r["input_ids"]))
    assert len({r["input_sha256"] for r in rows}) == len(rows)
    path = out / "requests.jsonl"
    path.write_text("".join(json.dumps(x) + "\n" for x in rows))
    save(out / "selection.json", dict(seed=SEED, source_agent=str(agent) if agent else None, source_chat=str(chat),
          requests_sha256=digest(path), layers=LAYERS, requests=[
              {k:v for k,v in r.items() if k != "input_ids"} for r in rows]))
    return rows


def freeze_paired(out, source):
    selection = json.loads((source / "selection.json").read_text())
    frozen = source / "requests.jsonl"
    assert digest(frozen) == selection["requests_sha256"]
    tails = {}
    for row in jsonl(frozen):
        assert hash_ids(row["input_ids"]) == row["input_sha256"]
        if row["split"] == "test":
            key = (row["dataset"], row["session"])
            if key not in tails or tails[key]["turn"] < row["turn"]:
                tails[key] = row
    rows = list(tails.values())
    path = out / "requests.jsonl"
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    selection.update(requests_sha256=digest(path), paired_inputs_sha256=digest(frozen),
                     requests=[{k: v for k, v in row.items() if k != "input_ids"}
                               for row in rows])
    save(out / "selection.json", selection)
    return rows


def capture(out, rows, steps, port, solo, capture_lookahead=False, reuse_prefix=False):
    gpus = GPUS[:1] if solo else GPUS
    devices = inventory(gpus, require_idle=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("KEYE_", "SGLANG_"))}
    opts = dict(CUDA_VISIBLE_DEVICES=",".join(gpus),
                KEYE_SM80_DSA="1", KEYE_SM80_EXACT_TOPK="1", KEYE_SM80_PREFILL_SCORE_CHUNK="64",
                KEYE_LAYER_REPLAY_DIR=str(out / "fixtures"),
                KEYE_LAYER_REPLAY_LAYERS=",".join(map(str, LAYERS)), KEYE_LAYER_REPLAY_STEPS=str(steps),
                SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="false",
                OPENBLAS_NUM_THREADS="4", OMP_NUM_THREADS="4")
    if capture_lookahead:
        opts.update(KEYE_LOOKAHEAD_TRACE_DIR=str(out / "lookahead"),
                    KEYE_LOOKAHEAD_RID_PREFIX="replay__kvrows__",
                    KEYE_LOOKAHEAD_DECODE_STEPS=str(steps),
                    KEYE_LOOKAHEAD_MAX_K="3072")
    if reuse_prefix:
        opts["KEYE_LAYER_REPLAY_PHYSICAL"] = "1"
    env.update(opts)
    command = [sys.executable, "-m", "sglang.launch_server", "--model-path",
               "/Tan/model/Keye-VL-2.0-30B-A3B", "--attention-backend", "keye_sa",
               "--trust-remote-code", "--host", "127.0.0.1", "--port", str(port),
               "--pp-size", str(len(gpus)), "--tp-size", "1", "--max-running-requests", "1",
               "--context-length", "33792", "--max-total-tokens", "35072",
               "--chunked-prefill-size", "4096", "--mem-fraction-static", ".90",
               "--disable-cuda-graph", "--disable-custom-all-reduce",
               "--disable-overlap-schedule", "--dtype", "bfloat16",
               "--random-seed", str(SEED), "--skip-server-warmup"]
    if not reuse_prefix:
        command += ["--disable-radix-cache"]
    if solo:
        command += ["--cpu-offload-gb", "28"]
    save(out / "launch.json", dict(devices=devices, cmd=command, env=opts, input_sha256=digest(out/"requests.jsonl"),
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
         steps=steps, contract="Exact BF16 natively selected Decode on real prompts. Capture only."))
    with (out / "server.log").open("x") as f:
        proc = subprocess.Popen(command, env=env, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    url = f"http://127.0.0.1:{port}"
    try:
        for _ in range(350):
            if proc.poll() is not None:
                raise RuntimeError(f"Keye model stopped: {proc.returncode}")
            try:
                with urlopen(url + "/health", timeout=2):
                    break
            except OSError:
                time.sleep(2)
        else:
            raise TimeoutError("Keye model startup")
        previous_session = None
        prefix_counts = {}
        for i, r in enumerate(rows):
            session = r["dataset"], r["session"]
            if not reuse_prefix or session != previous_session:
                post(url + "/flush_cache?timeout=30", {})
            previous_session = session
            ans = post(url + "/generate", dict(input_ids=r["input_ids"], rid=r["rid"],
                       sampling_params=dict(temperature=0, max_new_tokens=steps+1, ignore_eos=True)))
            assert len(ans["output_ids"]) == steps + 1
            if reuse_prefix:
                cached = ans["meta_info"]["cached_tokens"]
                assert 0 <= cached <= r["prompt_tokens"]
                prefix_counts[r["rid"]] = cached
                save(out / "prefix-counts.json", prefix_counts)
            for layer in LAYERS:
                rank = int(not solo and layer >= 24)
                prefix = out / "fixtures" / f"{r['rid']}_layer{layer:02d}_rank{rank:02d}_"
                assert Path(str(prefix)+"history.pt").is_file()
                for t in range(steps):
                    assert Path(str(prefix)+f"batchstep{t:03d}.pt").is_file()
                if capture_lookahead:
                    traces = list((out / "lookahead").glob(f"chunk_*_{r['rid']}_target_layer_{layer:02d}_steps_*.pt"))
                    assert len(traces) == 1, (r["rid"], layer)
            save(out / "progress.json", dict(complete=i+1,total=len(rows),last_request=r["rid"]))
            print(i+1, len(rows), r["dataset"], r["prompt_tokens"], flush=True)
    finally:
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
    save(out / "capture-complete.json", dict(requests=len(rows), steps=steps, layers=LAYERS,
        capture_lookahead=capture_lookahead, reuse_prefix=reuse_prefix))


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent", type=Path)
    p.add_argument("--chat", type=Path)
    p.add_argument("--paired-inputs", type=Path,
                   help="Capture exact and predicted selections on each held-out session's latest frozen prompt")
    p.add_argument("--chat-history-only", action="store_true",
                   help="Capture four paired true/predicted turns per dialogue, with six distinct conversations")
    p.add_argument("--agent-multi-only", action="store_true",
                   help="Capture four consecutive paired true/predicted turns per held-out SWE session")
    p.add_argument("--reuse-prefix", action="store_true",
                   help="Keep the model's actual Radix prefix between consecutive turns of one session")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--steps",type=int,default=16)
    p.add_argument("--port",type=int,default=31402)
    p.add_argument("--solo-a6000", action="store_true",
                   help="Collect inputs with CPU weight offload, without a second GPU")
    cfg=p.parse_args()
    if cfg.paired_inputs and (cfg.agent or cfg.chat or cfg.chat_history_only or cfg.agent_multi_only):
        p.error("--paired-inputs reuses the frozen inputs and cannot be combined with new input options")
    if cfg.chat_history_only and (cfg.agent or not cfg.chat):
        p.error("--chat-history-only requires --chat and excludes --agent")
    if cfg.agent_multi_only and (not cfg.agent or cfg.chat or cfg.chat_history_only):
        p.error("--agent-multi-only requires --agent and excludes the chat input modes")
    if cfg.reuse_prefix and not (cfg.agent_multi_only or cfg.chat_history_only):
        p.error("--reuse-prefix requires a chronological multi-turn capture mode")
    if not (cfg.paired_inputs or cfg.chat_history_only or cfg.agent_multi_only or (cfg.agent and cfg.chat)):
        p.error("provide --agent and --chat, a multi-turn capture mode, or --paired-inputs")
    lookahead = bool(cfg.paired_inputs or cfg.chat_history_only or cfg.agent_multi_only)
    if lookahead and not cfg.solo_a6000:
        p.error("paired same-state traces currently use --solo-a6000")
    out=cfg.out.resolve()
    out.mkdir(parents=True,exist_ok=True)
    if cfg.paired_inputs:
        rows = freeze_paired(out, cfg.paired_inputs.resolve())
    else:
        rows = freeze(out, cfg.agent.resolve() if cfg.agent else None, cfg.chat.resolve() if cfg.chat else None,
                      cfg.chat_history_only, cfg.agent_multi_only)
    capture(out, rows, cfg.steps, cfg.port, cfg.solo_a6000, lookahead, cfg.reuse_prefix)


if __name__=="__main__":
    main()
