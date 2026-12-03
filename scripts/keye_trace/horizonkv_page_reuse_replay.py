"""Test low-metadata spatial and native-rank admission with fixed P512."""

import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, jsonl, save
from horizonkv_idle_residency import Tick, occupied_window, replay
from horizonkv_short_reuse_replay import POLICIES, agent_sessions, fixed_schedule, read_agent_call, sizes_for
from horizonkv_turn_clock_replay import PREFETCH, cohort, index_capture, read_call


PAGE = 64
TOPK = 2048
RANKERS = ("native-tie", "page-tie", "page-reuse", "pause-native", "pressure-aware")


class SpatialRanker:
    def __init__(self, sizes, capacity, batch, policy):
        self.offsets = np.cumsum([0, *sizes], dtype=np.int32)
        count = [(length+PAGE-1)//PAGE for length in sizes]
        self.page_offsets = np.cumsum([0, *count], dtype=np.int32)
        self.heat = np.zeros(self.page_offsets[-1], dtype=np.float32)
        self.current = np.zeros_like(self.heat)
        self.policy = policy
        self.capacity = capacity
        self.dormant = np.zeros(len(sizes), dtype=bool)
        self.uses_pages = policy in ("page-tie", "page-reuse", "pressure-aware")
        self.uses_pause = policy in ("pause-native", "pressure-aware")
        # Charge page state and a 32-bit score per possible eligible row.
        self.metadata_bytes = 4*(capacity+batch*TOPK) + self.offsets.nbytes
        if self.uses_pages:
            self.metadata_bytes += self.page_offsets.nbytes + self.heat.nbytes + self.current.nbytes
        if self.uses_pause:
            self.metadata_bytes += self.dormant.nbytes

    def __call__(self, event, pool, last, pressure):
        if self.uses_pages:
            self.current.fill(0)
            for i, prefix in event.start:
                a, b = self.page_offsets[i:i+2]
                self.heat[a+prefix//PAGE:b] = 0
            for i, _, demand, _ in event.run:
                np.add.at(self.current, self.page_offsets[i]+demand//PAGE, 1/PAGE)
            self.heat *= 0.5
            self.heat += 0.5*self.current
        if self.uses_pause:
            for i, _ in event.start:
                self.dormant[i] = False
            for i, _ in event.end:
                self.dormant[i] = True
        if pressure <= 0:
            return None

        native = np.zeros(len(pool), dtype=np.float32)
        for i, _, demand, _ in event.run:
            rows = self.offsets[i]+demand
            take = np.searchsorted(pool, rows)
            assert np.array_equal(pool[take], rows)
            native[take] = 1-np.arange(len(demand), dtype=np.float32)/TOPK
        if self.policy == "native-tie":
            return last.astype(np.float32) + 0.5*native

        owner = np.searchsorted(self.offsets, pool, side="right")-1
        age = event.step-last
        current_demands = sum(len(d) for _, _, d, _ in event.run)
        if self.policy == "pause-native" or (
            self.policy == "pressure-aware" and 4*current_demands >= 3*self.capacity
        ):
            paused = self.dormant.copy()
            paused[list(event.ready)] = False
            effective_age = np.where(paused[owner], 4*age+3, age)
            return -effective_age.astype(np.float32) + 0.5*native

        page = self.page_offsets[owner]+(pool-self.offsets[owner])//PAGE
        density = self.heat[page]
        if self.policy == "page-tie":
            return last.astype(np.float32) + 0.75*density + 0.125*native
        recency = 1.0/(1+age)
        return recency + 0.75*density + 0.0625*native


def live_membership(probe, requests, streams):
    names = {req["rid"]: (req["owner"], turn)
             for owner_group in requests for turn, req in enumerate(owner_group)}
    layer_zero = {}
    rows = jsonl(probe)
    for row in rows:
        if row["kind"] == "physical_batch" and row["layer_id"] == 0:
            key = tuple(zip(row["request_ids"], row["decode_steps"], strict=True))
            assert key not in layer_zero
            layer_zero[key] = row["active_or_ready_mask"]
    seen = set()
    for row in rows:
        if row["kind"] != "turn_commit":
            continue
        tick = len(seen)
        key = tuple(zip(row["request_ids"], row["decode_steps"], strict=True))
        assert key not in seen
        seen.add(key)
        start, run, end = [], [], []
        owners = set()
        for rid, local in key:
            owner, turn = names[rid]
            owners.add(owner)
            call = streams[owner][turn]
            if local == 0:
                start.append((owner, call.prefix))
            run.append((owner, local, *call.frames[local]))
            if row["completed_owner_mask"] & (1 << owner):
                assert local+1 == len(call.frames)
                end.append((owner, call.prompt))
        ready = {owner for owner in range(len(streams))
                 if owner not in owners and layer_zero[key] & (1 << owner)}
        yield Tick(tick, start, run, end, ready)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    formats = p.add_mutually_exclusive_group(required=True)
    formats.add_argument("--capture", type=Path, help="Paired Radix capture")
    formats.add_argument("--agent", type=Path, help="Longer held-out SWE-bench trace")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--capacity", type=int, required=True)
    p.add_argument("--steps", type=int, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=(1, 12, 24, 36, 47))
    p.add_argument("--frozen-live", type=Path, help="Use only the archived calls in this live run")
    p.add_argument("--observed-probe", type=Path, help="Use the recorded Decode batch membership")
    p.add_argument("--live-responses", type=Path,
                   help="Cap token-prefix reuse by the KV cache counts reported by the live server")
    cfg = p.parse_args()
    if (cfg.frozen_live and not cfg.agent) or (
        (cfg.observed_probe or cfg.live_responses) and not cfg.frozen_live
    ):
        p.error("Live call selection requires --agent; live inputs also require --frozen-live")
    live_requests = None
    if cfg.capture:
        sessions = cohort(cfg.capture)
        paths = index_capture(cfg.capture)
        requests = cfg.capture/"requests.jsonl"
    else:
        sessions = list(agent_sessions(cfg.agent, "heldout").values())
        requests = cfg.agent/"cohort-v2/swe-requests.jsonl"
        if cfg.frozen_live:
            frozen = json.loads(cfg.frozen_live.read_text())
            assert frozen["dynamic"] and all(req["decode_steps"] == cfg.steps for req in frozen["waves"][0])
            archived = {row["rid"]: row for group in sessions for row in group}
            live_requests = [[req for req in frozen["waves"][0] if req["owner"] == owner]
                             for owner in range(len(sessions))]
            sessions = [[archived[req["source_rid"]] for req in group] for group in live_requests]
            if cfg.live_responses:
                responses = json.loads(cfg.live_responses.read_text())
                cached = {req["source_rid"]: resp["meta_info"]["cached_tokens"]
                          for req, resp in zip(frozen["waves"][0], responses, strict=True)}
                for group in sessions:
                    for row in group:
                        row["shared_prefix_tokens"] = min(row["shared_prefix_tokens"], cached[row["rid"]])
    batch = min(len(sessions)-1, 4)
    results = []
    for layer in cfg.layers:
        if cfg.capture:
            streams = [[read_call(paths, row, layer, cfg.steps, ranked=True) for row in group]
                       for group in sessions]
        else:
            streams = [[read_agent_call(cfg.agent, row, layer, cfg.steps) for row in group]
                       for group in sessions]
        sizes = sizes_for(streams)
        if cfg.observed_probe:
            full = list(live_membership(cfg.observed_probe, live_requests, streams))
            assert sum(len(tick.run) for tick in full) == sum(map(len, streams))*cfg.steps
        else:
            full = fixed_schedule(streams, batch)
        for window, events in (("full", full), ("occupied", list(occupied_window(full, streams)))):
            for policy in (*POLICIES, *RANKERS):
                ranker = (SpatialRanker(sizes, cfg.capacity, batch, policy)
                          if policy not in POLICIES else None)
                stats, _, charge = replay(events, sizes, cfg.capacity, PREFETCH,
                                           "lru" if ranker else policy, ranker=ranker)
                results.append(dict(dataset=sessions[0][0]["dataset"], layer=layer, window=window,
                                    policy=policy, batch=batch, capacity=cfg.capacity,
                                    metadata_rows=charge, **stats))
        print(f"Layer {layer} done", flush=True)
    cfg.out.mkdir(parents=True, exist_ok=True)
    export(cfg.out/"page-reuse.csv", results)
    save(cfg.out/"manifest.json", dict(capture=str(cfg.capture or cfg.agent), rng_seed=None,
        prefix_source=("physical prefix length" if cfg.capture else
                       "token prefix capped by live cache count" if cfg.live_responses else
                       "token prefix length"),
        frozen_live_digest=digest(cfg.frozen_live) if cfg.frozen_live else None,
        observed_probe_digest=digest(cfg.observed_probe) if cfg.observed_probe else None,
        live_responses_digest=digest(cfg.live_responses) if cfg.live_responses else None,
        requests_digest=digest(requests), source_digest=digest(Path(__file__)),
        source_commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        device="CPU", rows=len(results), layers=cfg.layers, steps=cfg.steps, page_rows=PAGE,
        batch=batch, capacity=cfg.capacity, prefetch=PREFETCH))


if __name__ == "__main__":
    main()
