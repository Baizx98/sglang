"""Exercise turn-aware residency in the live Keye HostStore and real Indexer."""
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
from run_horizonkv_shared_prefix_live import GPUS, SEED

MODES = ("lru", "pause")
L40S = "GPU-79886749-8f57-63a5-8c8e-8a68a085565a"
PREFIX = "turnlive__"
OWNERS = ((0,1,2,3),(2,3,4,5),(0,1,4,5))*2
COHORTS = {
    "swe": ("SWE-bench Verified", OWNERS),
    "chat": ("LMSYS-Chat-1M", ((0, 1, 2, 3),) * 4),
}


def single_turn_waves(source, steps, tail_steps):
    groups = defaultdict(list)
    for row in jsonl(source):
        if (row["dataset"], row["split"]) == ("QASPER", "test"):
            groups[row["group"]].append(row)
    assert len(groups) == 6 and all(len(group) == 4 for group in groups.values())
    ordered = [iter(sorted(rows, key=lambda row: row["rid"])) for _, rows in sorted(groups.items())]
    schedule = []
    for wave in range(len(ordered)):
        requests = []
        for position in range(4):
            row = next(ordered[(wave + position) % len(ordered)])
            owner = 4 * wave + position
            requests.append(dict(
                rid=f"{PREFIX}{owner}__0", owner=owner, input_ids=row["input_ids"],
                prompt_tokens=row["prompt_tokens"], source_rid=row["rid"],
                decode_steps=steps + (tail_steps if position >= 2 else 0),
                sha256=row["input_ids_sha256"],
            ))
        schedule.append(requests)
    assert len({r["sha256"] for wave in schedule for r in wave}) == 24
    return schedule


def waves(source, steps, tail_steps, cohort="swe"):
    if cohort == "qasper":
        return single_turn_waves(source, steps, tail_steps)
    dataset, schedule_owners = COHORTS[cohort]
    sessions=defaultdict(list)
    for item in jsonl(source):
        if item["split"]=="test" and item["dataset"]==dataset:
            sessions[item["session"]].append(item)
    assert len(sessions) == len({owner for group in schedule_owners for owner in group})
    assert all(len(group) == 4 for group in sessions.values())
    orders=[iter(sorted(rows,key=lambda row:row["turn"])) for _,rows in sorted(sessions.items())]
    schedule=[]
    for owners in schedule_owners:
        requests=[]
        for position,owner in enumerate(owners):
            row=next(orders[owner])
            requests.append(dict(rid=f"{PREFIX}{owner}__{row['turn']}",owner=owner,
                 input_ids=row["input_ids"],prompt_tokens=row["prompt_tokens"],
                 decode_steps=steps+(tail_steps if position>=2 else 0),
                 source_rid=row["source_rid"],sha256=row["input_sha256"]))
        schedule.append(requests)
    assert all(next(it,None) is None for it in orders)
    assert len({r["sha256"] for g in schedule for r in g}) == sum(map(len, schedule))
    return schedule


def launch(root, mode, cfg, schedule):
    # Worker shutdown can return before the CUDA driver releases its context.
    selected=inventory((cfg.gpu_uuid,),require_idle=True,idle_grace_seconds=15)
    root.mkdir(exist_ok=True)
    env={k:v for k,v in os.environ.items() if not k.startswith(("KEYE_","SGLANG_"))}
    opts=dict(CUDA_VISIBLE_DEVICES=cfg.gpu_uuid,KEYE_SM80_DSA="1",KEYE_SM80_EXACT_TOPK="1",
        KEYE_HORIZON_STORAGE="lru",KEYE_HORIZON_HOST_RADIX="1",
        KEYE_HORIZON_CACHE_TOKENS=str(4*cfg.capacity),KEYE_HORIZON_COMPACT_BATCH_KV="1",
        KEYE_HORIZON_CANONICAL_PREFETCH_WIDTH="512",
        KEYE_HORIZON_TURN_POLICY="lru" if cfg.ranked_admission else mode,
        KEYE_HORIZON_PROBE_DIR=str(root/"probe"),KEYE_HORIZON_RID_PREFIX=PREFIX,
        KEYE_HORIZON_SELECTION_PREFIX=PREFIX,KEYE_SM80_PREFILL_SCORE_CHUNK="64",
        OPENBLAS_NUM_THREADS="4",OMP_NUM_THREADS="4",PYTHONUNBUFFERED="1",
        SGLANG_ENABLE_HEALTH_ENDPOINT_GENERATION="false")
    if cfg.device_cache:
        opts.update(KEYE_HORIZON_TURN_GPU="1",KEYE_HORIZON_TURN_BATCH="4",
                    KEYE_HORIZON_TURN_TICKS=str(sum(r["decode_steps"] for w in schedule for r in w)+1))
    if cfg.defer_eviction:
        opts["KEYE_HORIZON_TURN_DEFER_COMMIT"] = "1"
    if cfg.capture_physical:
        opts["KEYE_HORIZON_PHYSICAL_TRACE"] = "1"
    if cfg.ranked_admission:
        opts["KEYE_HORIZON_SHARED_ADMISSION"] = "rank" if mode == "rank" else "incumbent"
        opts["KEYE_HORIZON_SHARED_SELECTOR"] = cfg.admission_selector
        if cfg.async_prefetch:
            opts["KEYE_HORIZON_SHARED_ASYNC"] = "1"
        if cfg.packed_rank:
            opts["KEYE_HORIZON_SHARED_PACKED_RANK"] = "1"
    if cfg.lookahead_execution:
        opts["KEYE_HORIZON_LOOKAHEAD_EXECUTION"] = cfg.lookahead_execution
        opts["KEYE_HORIZON_LOOKAHEAD_PROFILE"] = "1"
        opts["KEYE_RESCORE_USE_LAYERS"] = ",".join(map(str, range(1, 48)))
        opts["KEYE_RESCORE_CANDIDATE_K"] = str(cfg.candidate_width)
    if cfg.gpu_writeback:
        opts["KEYE_HORIZON_GPU_WRITEBACK"] = "1"
    if cfg.compact_demand:
        opts["KEYE_HORIZON_COMPACT_DEMAND"] = "1"
    if cfg.packed_kv_tables is not None:
        opts["KEYE_HORIZON_PACKED_KV_TABLES"] = str(cfg.packed_kv_tables.resolve())
    if cfg.shared_staging:
        opts["KEYE_HORIZON_TURN_COMPACT"] = "1"
    if cfg.dynamic:
        turns=defaultdict(list)
        for req in schedule[0]:
            turns[req["owner"]].append(req["rid"])
        path=root/"turn-schedule.json"
        save(path,turns)
        opts["KEYE_HORIZON_TURN_SCHEDULE"]=str(path)
    env.update(opts)
    cmd=[sys.executable,"-m","sglang.launch_server","--model-path",
         "/Tan/model/Keye-VL-2.0-30B-A3B","--trust-remote-code","--host","127.0.0.1",
         "--port",str(cfg.port),"--tp-size","1","--pp-size","1","--attention-backend","keye_sa",
         "--context-length","22528","--max-total-tokens",str(cfg.logical_pool_limit),"--max-running-requests","4",
         "--chunked-prefill-size","4096","--mem-fraction-static",str(cfg.mem_fraction_static),
         "--disable-cuda-graph",
         "--disable-custom-all-reduce","--disable-overlap-schedule",
         "--cpu-offload-gb",str(cfg.cpu_offload_gb),
         "--dtype","bfloat16","--random-seed",str(SEED),"--skip-server-warmup"]
    save(root/"launch.json",dict(devices=selected,command=cmd,environment=opts,
         commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()))
    with (root/"server.log").open("x") as log:
        server=subprocess.Popen(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,start_new_session=True)
    url=f"http://127.0.0.1:{cfg.port}"
    try:
        deadline=time.monotonic()+cfg.startup_timeout
        while time.monotonic()<deadline:
            if server.poll() is not None:
                raise RuntimeError(f"Server exited with {server.returncode}; see {root/'server.log'}")
            try:
                with urlopen(url+"/health",timeout=2):
                    break
            except OSError:
                time.sleep(2)
        else:
            raise TimeoutError("Keye server startup")
        run_waves(url,root,mode,cfg,schedule)
    finally:
        if server.poll() is None:
            os.killpg(server.pid,signal.SIGTERM)
            try:
                server.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(server.pid,signal.SIGKILL)
                server.wait()


def run_waves(url,root,mode,cfg,schedule):
    for wave,requests in enumerate(schedule):
        if cfg.prime:
            prepared=[]
            for r in requests:
                n=(len(r["input_ids"])-1)//64*64
                prior=post(url+"/generate",dict(input_ids=r["input_ids"][:n],
                    rid=f"prime__{r['rid']}",sampling_params=dict(temperature=0,max_new_tokens=1)))
                assert len(prior["output_ids"])==1
                prepared.append(dict(rid=r["rid"],prefill_tokens=n,
                                     reused_tokens=prior["meta_info"]["cached_tokens"]))
            save(root/f"prepared-{wave}.json",prepared)
        response=post(url+"/generate",dict(input_ids=[r["input_ids"] for r in requests],
            rid=[r["rid"] for r in requests],sampling_params=[
                dict(temperature=0,max_new_tokens=r["decode_steps"]+1,ignore_eos=True)
                for r in requests],stream=False,return_logprob=True))
        assert len(response)==len(requests)
        assert all(len(r["output_ids"])==req["decode_steps"]+1
                   for r,req in zip(response,requests,strict=True))
        save(root/f"response-{wave}.json",response)
        print(mode,wave,"cached",[r["meta_info"].get("cached_tokens") for r in response],flush=True)
    steps = sum(r["decode_steps"] for wave in schedule for r in wave)
    for _ in range(100):
        path=root/"probe/probe_rank_00.jsonl"
        rows=list(jsonl(path)) if path.exists() else []
        frames = sum(len(x["request_ids"]) for x in rows if x["kind"] == "physical_batch")
        commits = sum(len(x["request_ids"]) for x in rows if x["kind"] == "turn_commit")
        completion_probe = cfg.defer_eviction or (cfg.ranked_admission and cfg.capture_physical)
        if frames == 48*steps and (not completion_probe or commits == steps):
            return
        time.sleep(1)
    raise RuntimeError("Incomplete layer probes")


def interrupted(_signal,_frame):
    raise KeyboardInterrupt


def data(path):
    rows={}
    timings={}
    commits = {}
    allocation = None
    for item in jsonl(path/"probe/probe_rank_00.jsonl"):
        if item["kind"] == "allocation":
            assert allocation is None
            allocation = item
        kind = item["kind"]
        if kind not in ("physical_batch", "span", "turn_commit"):
            continue
        key=tuple(sorted(zip(item["request_ids"],item["decode_steps"],strict=True)))
        if kind == "physical_batch":
            table, k = rows, (item["layer_id"], key)
        else:
            table, k = (commits if kind == "turn_commit" else timings), key
        assert k not in table
        table[k]=item
    assert allocation is not None
    return rows, timings, commits, allocation


def audit(root, schedule, deferred=False, modes=MODES, completion_probe=False):
    test_mode = modes[1]
    by_wave={r["rid"]:wave for wave,g in enumerate(schedule) for r in g}
    for wave,_ in enumerate(schedule):
        a,b=(json.loads((root/m/f"response-{wave}.json").read_text()) for m in modes)
        for x,y in zip(a,b,strict=True):
            assert x["output_ids"]==y["output_ids"]
            assert x["meta_info"]["output_token_logprobs"]==y["meta_info"]["output_token_logprobs"]
            assert x["meta_info"]["cached_tokens"]==y["meta_info"]["cached_tokens"]
    (left,lt,lc,allocation),(right,rt,rc,right_allocation)=(data(root/m) for m in modes)
    if left.keys()!=right.keys() or tuple(lt)!=tuple(rt):
        raise ValueError("Actual live batches or their order differed; no paired comparison")
    assert allocation == right_allocation, "The live arms used different cache allocations"
    if deferred or completion_probe:
        assert tuple(lc) == tuple(rc) == tuple(lt), "Every matched Decode batch must commit"
        assert all(lc[k]["completed_owner_mask"] == rc[k]["completed_owner_mask"] for k in lc)
    else:
        assert not lc and not rc
    gpu_cache = allocation["gpu_cache_metadata_bytes"] > 0
    previous_saturated = {}
    rows,times=[],[]
    for (layer,key),a in left.items():
        b=right[layer,key]
        for k in ("topk_by_request","prefetch_candidates","logical_selected","physical_selected","main_row_bytes"):
            assert a[k]==b[k],(layer,key,k)
        assert (a["prefetch_candidates"] is not None)==(layer>0)
        wave=by_wave[key[0][0]]
        assert all(by_wave[rid]==wave for rid,_ in key)
        mask = a.get("active_or_ready_mask", -1)
        assert mask == b.get("active_or_ready_mask", -1), (layer, key, "owner mask")
        divisor = allocation["layer_count"] * a["main_row_bytes"]
        resident_capacity, remainder = divmod(allocation["persistent_hbm_main_kv_bytes"], divisor)
        assert not remainder
        # In both policies all current consumers are active. When they fill
        # the pool, both commits keep only those rows, with the same ID tie.
        completed = lc[key]["completed_owner_mask"] if deferred or completion_probe else 0
        saturated = (test_mode == "pause" and gpu_cache and not completed
                     and a["physical_selected"] >= resident_capacity)
        inherited_equal_cache = previous_saturated.get(layer, False)
        if inherited_equal_cache:
            assert a["miss_copies"] == b["miss_copies"], (layer, key, "post-saturation demand")
            assert a["prefetch_copies"] == b["prefetch_copies"], (layer, key, "post-saturation prefetch")
        previous_saturated[layer] = saturated
        rows.append(dict(wave=wave,layer=layer,batch=len(key),max_step=max(s for _,s in key),
            lru_demand=a["miss_copies"], lru_prefetch=a["prefetch_copies"],
            **{f"{test_mode}_demand": b["miss_copies"], f"{test_mode}_prefetch": b["prefetch_copies"]},
            **({"lru_d2d": a["promotion_copies"], "rank_d2d": b["promotion_copies"]}
               if test_mode == "rank" else {}),
            logical_rows=a["logical_selected"],physical_rows=a["physical_selected"],row_bytes=a["main_row_bytes"],
            resident_capacity=resident_capacity,active_or_ready_mask=mask,completed_owner_mask=completed,
            saturates_resident=int(saturated),follows_saturated=int(inherited_equal_cache)))
    steps=sum(r["decode_steps"] for wave in schedule for r in wave)
    assert sum(r["batch"] for r in rows)==steps*48
    for key,a in lt.items():
        b=rt[key]
        timing = dict(wave=by_wave[key[0][0]],batch=len(key),max_step=max(s for _,s in key),
                      lru_model_ms=a["cuda_stream_span_ms"],
                      **{f"{test_mode}_model_ms": b["cuda_stream_span_ms"]})
        if deferred:
            timing.update(lru_commit_ms=lc[key]["cuda_stream_span_ms"],
                          pause_commit_ms=rc[key]["cuda_stream_span_ms"],
                          lru_decode_with_commit_ms=lc[key]["end_from_model_ms"],
                          pause_decode_with_commit_ms=rc[key]["end_from_model_ms"])
        times.append(timing)
    export(root/"live-traffic.csv",rows)
    export(root/"live-timing.csv",times)
    save(root/"audit.json",dict(request_steps=steps,waves=len(schedule),requests=sum(map(len,schedule)),
        matched_layer_batches=len(rows),matched_model_steps=len(times),fixed_prefetch=512,
        same_all_target_selection=True,same_logits_for_generated_tokens=True,
        same_cached_prefix_counts=True,
        matched_deferred_commits=len(lc),
        matched_owner_mask_frames=sum(r["active_or_ready_mask"] >= 0 for r in rows),
        saturated_commits=sum(r["saturates_resident"] for r in rows),
        verified_equal_after_saturation=sum(r["follows_saturated"] for r in rows),
        policies=modes, hardware=f"single {allocation['gpu_name']}, CPU-offloaded weights",
        contract="Paired full model HostStore. Probe timing is descriptive with CPU-offloaded weights."))


def audit_ranked_positions(root, frozen):
    """Check device-issued row copies against the independent CPU policy."""
    import numpy as np

    from horizonkv_live_physical_replay import read_tape
    from horizonkv_mrc_rank_hysteresis import counter
    from horizonkv_mrc_replay import compile_native, make_tape

    native = compile_native(root)
    result = {}
    for arm, policy in (("lru", "incumbent"), ("rank", "incumbent-rank-bin32")):
        path = root / arm / "probe/probe_rank_00.jsonl"
        allocation, layers, occupied, counts = read_tape(path, frozen)
        row_bytes = 2048 * allocation["layer_count"]
        pool = allocation["host_main_kv_bytes"] // row_bytes
        capacity = allocation["persistent_hbm_main_kv_bytes"] // row_bytes
        for frames in layers:
            tape = make_tape(pool, [f.demands for f in frames], [f.prefetch for f in frames],
                             [f.writes for f in frames])
            stats = counter(native, tape)(capacity, policy)
            expected = np.array([f.expected for f in frames])
            np.testing.assert_array_equal(stats[:, (2, 4)], expected)
        result[arm] = dict(capacity=capacity, frames=counts["physical_batch"],
                           occupied_model_steps=occupied, trace_sha256=digest(path))
    save(root / "verified-ranked-positions.json", result)


def main():
    signal.signal(signal.SIGHUP,interrupted)
    signal.signal(signal.SIGTERM,interrupted)
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture",required=True,type=Path)
    p.add_argument("--cohort", choices=(*COHORTS, "qasper"), default="swe")
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--port",type=int,default=31414)
    p.add_argument("--gpu-uuid", choices=(GPUS[0], L40S), default=GPUS[0],
                   help="Use the A6000 for timing, or the L40S for functional validation")
    p.add_argument("--capacity",type=int,default=2048)
    p.add_argument("--steps",type=int,default=8)
    p.add_argument("--tail-steps",type=int,default=0,
                   help="Give two requests per wave extra Decode steps after the other two finish")
    p.add_argument("--device-cache",action="store_true",help="Use live GPU lookup, ranking and row copies")
    p.add_argument("--prime",action="store_true",
                   help="Prefill all but the final page before timing each distinct four-request wave")
    p.add_argument("--dynamic",action="store_true",
                   help="Run all turns through the deterministic Decode-clock admission gate")
    p.add_argument("--defer-eviction", action="store_true",
                   help="Commit GPU cache eviction after sampling and request completion")
    p.add_argument("--capture-physical", action="store_true",
                   help="Record actual KV row identities and writes for offline replay")
    p.add_argument("--shared-staging", action="store_true",
                   help="Share adjacent-layer prefetch buffers and place true KV misses directly")
    p.add_argument("--ranked-admission", action="store_true",
                   help="Pair incumbent LRU and score-ordered admission with shared KV staging")
    p.add_argument("--packed-rank", action="store_true",
                   help="Fold duplicate-rank reduction into the directory update")
    p.add_argument("--async-prefetch", action="store_true",
                   help="Use a separate stream for shared KV prefetch")
    p.add_argument("--admission-selector", choices=("topk", "bucket"), default="topk",
                   help="Deterministic device-side selector for --ranked-admission")
    p.add_argument("--lookahead-execution", choices=("serial", "async"),
                   help="Produce the candidate list one layer early and consume it in target rerank")
    p.add_argument("--gpu-writeback", action="store_true",
                   help="Write decode Main KV to pinned host rows from the device")
    p.add_argument("--compact-demand", action="store_true",
                   help="Use the device-counted demand copy plan for shared admission")
    p.add_argument("--packed-kv-tables", type=Path,
                   help="Use lossless mutable host records on layers with a frozen codebook")
    p.add_argument("--candidate-width", type=int, choices=(3072, 8192), default=3072)
    p.add_argument("--startup-timeout", type=float, default=720,
                   help="Maximum seconds to wait for the model worker")
    p.add_argument("--cpu-offload-gb", type=int, default=28,
                   help="BF16 model weight budget in host memory, in GiB")
    p.add_argument("--mem-fraction-static", type=float, default=0.90,
                   help="SGLang memory fraction for profiling the maximum logical KV pool")
    p.add_argument("--logical-pool-limit", type=int, default=65536,
                   help="Cap the physical token pool for fixed-capacity comparisons")
    p.add_argument("--mode",choices=(*MODES,"rank","both","audit"),default="both")
    cfg=p.parse_args()
    modes = ("lru", "rank") if cfg.ranked_admission else MODES
    if cfg.mode not in (*modes, "both", "audit"):
        p.error(f"--mode must be one of {', '.join((*modes, 'both', 'audit'))}")
    if not cfg.ranked_admission and (cfg.admission_selector != "topk" or cfg.async_prefetch or cfg.packed_rank):
        p.error("Selector, prefetch and rank options require --ranked-admission")
    if cfg.lookahead_execution and not cfg.async_prefetch:
        p.error("--lookahead-execution requires --async-prefetch")
    if cfg.gpu_writeback and not cfg.ranked_admission:
        p.error("--gpu-writeback requires --ranked-admission")
    if cfg.compact_demand and not cfg.ranked_admission:
        p.error("--compact-demand requires --ranked-admission")
    if cfg.packed_kv_tables is not None and (not cfg.compact_demand or not cfg.packed_kv_tables.is_file()):
        p.error("--packed-kv-tables requires an existing codebook and --compact-demand")
    if cfg.ranked_admission and (
        not cfg.device_cache or cfg.defer_eviction or cfg.shared_staging or not 0 < cfg.capacity <= 2048
    ):
        p.error("--ranked-admission requires --device-cache and a per-request capacity of 1–2048")
    cfg.out=cfg.out.resolve()
    cfg.out.mkdir(exist_ok=True,parents=True)
    source=cfg.capture/"requests.jsonl"
    if cfg.steps<1 or cfg.tail_steps<0:
        p.error("steps must be positive and tail steps nonnegative")
    if cfg.dynamic and not (cfg.device_cache and cfg.prime):
        p.error("--dynamic requires --device-cache and --prime")
    if cfg.defer_eviction and not cfg.device_cache:
        p.error("--defer-eviction requires --device-cache")
    if cfg.capture_physical and not (cfg.defer_eviction or cfg.ranked_admission):
        p.error("--capture-physical requires --defer-eviction or --ranked-admission")
    if cfg.shared_staging and not cfg.defer_eviction:
        p.error("--shared-staging requires --defer-eviction for the batch completion hook")
    if cfg.startup_timeout <= 0:
        p.error("--startup-timeout must be positive")
    if cfg.cpu_offload_gb < 0:
        p.error("--cpu-offload-gb must be nonnegative")
    if not 0 < cfg.mem_fraction_static < 1:
        p.error("--mem-fraction-static must be between 0 and 1")
    if cfg.logical_pool_limit < 64 or cfg.logical_pool_limit % 64:
        p.error("--logical-pool-limit must be a positive multiple of 64")
    schedule=waves(source,cfg.steps,cfg.tail_steps,cfg.cohort)
    if cfg.dynamic:
        indexed=defaultdict(list)
        for wave in schedule:
            for req in wave:
                indexed[req["owner"]].append(req)
        schedule=[[req for _,turns in sorted(indexed.items()) for req in turns]]
    frozen = dict(seed=SEED,source=digest(source),cohort=cfg.cohort,capacity=cfg.capacity,steps=cfg.steps,
        tail_steps=cfg.tail_steps,prime=cfg.prime,device_cache=cfg.device_cache,dynamic=cfg.dynamic,
        defer_eviction=cfg.defer_eviction,startup_timeout=cfg.startup_timeout,
        cpu_offload_gb=cfg.cpu_offload_gb,mem_fraction_static=cfg.mem_fraction_static,
        capture_physical=cfg.capture_physical, shared_staging=cfg.shared_staging,
        ranked_admission=cfg.ranked_admission,
        waves=[[{k:v for k,v in r.items() if k!="input_ids"} for r in w] for w in schedule])
    if cfg.admission_selector != "topk":
        frozen["admission_selector"] = cfg.admission_selector
    if cfg.async_prefetch:
        frozen["async_prefetch"] = True
    if cfg.packed_rank:
        frozen["packed_rank"] = True
    if cfg.lookahead_execution:
        frozen["lookahead_execution"] = cfg.lookahead_execution
        frozen["candidate_width"] = cfg.candidate_width
    if cfg.gpu_writeback:
        frozen["gpu_writeback"] = True
    if cfg.compact_demand:
        frozen["compact_demand"] = True
    if cfg.packed_kv_tables is not None:
        frozen["packed_kv_tables_sha256"] = digest(cfg.packed_kv_tables)
    if cfg.logical_pool_limit != 65536:
        frozen["logical_pool_limit"] = cfg.logical_pool_limit
    if cfg.gpu_uuid != GPUS[0]:
        frozen["gpu_uuid"] = cfg.gpu_uuid
    frozen_path = cfg.out/"frozen.json"
    if frozen_path.exists():
        previous = json.loads(frozen_path.read_text())
        previous.setdefault("cpu_offload_gb", 28)
        previous.setdefault("mem_fraction_static", 0.90)
        previous.setdefault("defer_eviction", False)
        previous.setdefault("capture_physical", False)
        previous.setdefault("shared_staging", False)
        previous.setdefault("ranked_admission", False)
        previous.setdefault("cohort", "swe")
        if previous.get("admission_selector", "topk") != cfg.admission_selector:
            p.error("Existing experiment uses a different admission selector")
        if previous.get("async_prefetch", False) != cfg.async_prefetch:
            p.error("Existing experiment uses a different prefetch stream mode")
        if previous.get("compact_demand", False) != cfg.compact_demand:
            p.error("Existing experiment uses a different demand transfer mode")
        if previous.get("packed_kv_tables_sha256") != frozen.get("packed_kv_tables_sha256"):
            p.error("Existing experiment uses different packed KV codebooks")
        if previous.get("logical_pool_limit", 65536) != cfg.logical_pool_limit:
            p.error("Existing experiment uses a different logical pool limit")
        if previous.get("packed_rank", False) != cfg.packed_rank:
            p.error("Existing experiment uses a different rank encoding")
        if cfg.mode != "audit" and previous.get("gpu_writeback", False) != cfg.gpu_writeback:
            p.error("Existing experiment uses a different writeback path")
        # Startup timeout does not affect requests, runtime or GPU allocation.
        comparable = {k for k in frozen if k != "startup_timeout"}
        if cfg.mode == "audit":
            comparable &= previous.keys()
        mismatches = sorted(k for k in comparable if previous.get(k) != frozen.get(k))
        if mismatches:
            p.error(f"Existing experiment uses different settings: {', '.join(mismatches)}")
    else:
        save(frozen_path, frozen)
    for mode in modes if cfg.mode == "both" else (() if cfg.mode == "audit" else (cfg.mode,)):
        launch(cfg.out/mode,mode,cfg,schedule)
    if all((cfg.out/m/f"response-{len(schedule)-1}.json").exists() for m in modes):
        audit(cfg.out, schedule, deferred=cfg.defer_eviction, modes=modes,
              completion_probe=cfg.ranked_admission and cfg.capture_physical)
        if cfg.ranked_admission and cfg.capture_physical and cfg.dynamic:
            audit_ranked_positions(cfg.out, frozen)


if __name__=="__main__":
    main()
