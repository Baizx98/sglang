"""Replay causal short-reuse ranking on held-out Keye sessions."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
import subprocess

import numpy as np
import torch
from torch import nn

from horizonkv_activation_cache import digest, export, jsonl, save
from horizonkv_idle_residency import Call, future_use, occupied_window, replay, schedule
from horizonkv_session_budget import SEED, clean
from horizonkv_turn_clock_replay import PREFETCH, cohort, index_capture, read_call


HORIZON = 4
RANK_WIDTH = 2048
SCORE_TILE = 256
POLICIES = ("lru", "lfu4", "guard4", "guard16", "ttl4", "ttl16", "ttl32", "sleep-lru")


class History:
    """Only issued candidates, real consumption ranks and past request state."""

    def __init__(self, sizes):
        self.offsets = np.cumsum([0, *sizes], dtype=np.int32)
        self.owner = np.repeat(np.arange(len(sizes), dtype=np.uint8), sizes)
        n = len(self.owner)
        self.last = np.full(n, -256, dtype=np.int32)
        self.previous = self.last.copy()
        self.predicted = self.last.copy()
        self.rank = np.full(n, RANK_WIDTH, dtype=np.int16)
        self.delta = np.zeros(n, dtype=np.int16)
        self.pred_rank = np.full(n, PREFETCH, dtype=np.int16)
        self.active = np.zeros(len(sizes), dtype=np.uint8)
        self.local = np.zeros(len(sizes), dtype=np.uint16)

    @property
    def metadata_bytes(self):
        return sum(value.nbytes for value in vars(self).values())

    def advance(self, event):
        self.active[:] = False
        self.active[list(event.ready)] = True
        for i, prefix in event.start:
            a, b = self.offsets[i:i+2]
            dead = slice(a+prefix, b)
            self.last[dead] = self.previous[dead] = self.predicted[dead] = -256
            self.rank[dead] = RANK_WIDTH
            self.pred_rank[dead] = PREFETCH
            self.delta[dead] = 0
        for i, local, demand, prediction in event.run:
            self.active[i] = True
            self.local[i] = local
            d = demand + self.offsets[i]
            p = prediction[:PREFETCH] + self.offsets[i]
            rank = np.arange(len(d), dtype=np.int16)
            self.delta[d] = np.where((event.step-self.last[d] <= 4) & (local > 0),
                                     self.rank[d]-rank, 0)
            self.rank[d] = rank
            self.previous[d] = self.last[d]
            self.last[d] = event.step
            self.predicted[p] = event.step
            self.pred_rank[p] = np.arange(len(p), dtype=np.int16)

    def features(self, rows, step):
        age = step-self.last[rows]
        gap = self.last[rows]-self.previous[rows]
        p_age = step-self.predicted[rows]
        owners = self.owner[rows]
        # History-only ablation drops the last three columns.
        return np.column_stack((np.minimum(age, 12)/12,
            age == 0, age <= 1, np.minimum(gap, 12)/12,
            np.minimum(p_age, 12)/12, p_age == 0,
            self.active[owners], np.minimum(self.local[owners], 8)/8,
            self.rank[rows]/RANK_WIDTH, self.delta[rows]/RANK_WIDTH,
            self.pred_rank[rows]/PREFETCH)).astype(np.float32)


class Ranker:
    def __init__(self, sizes, model, dimensions, capacity, batch, blend):
        self.history = History(sizes)
        self.model = model
        self.dimensions = dimensions
        self.blend = blend
        model_bytes = sum(p.numel()*p.element_size() for p in model.parameters())
        # One output score per eligible row, and bounded inference tiles.
        scratch = 4*(capacity+batch*RANK_WIDTH+SCORE_TILE*(11+16+2))
        self.metadata_bytes = self.history.metadata_bytes + model_bytes + scratch

    @torch.inference_mode()
    def __call__(self, event, pool, _last, pressure):
        self.history.advance(event)
        if pressure <= 0:
            return None
        scores = np.empty(len(pool), dtype=np.float32)
        for start in range(0, len(pool), SCORE_TILE):
            rows = pool[start:start+SCORE_TILE]
            x = self.history.features(rows, event.step)[:, :self.dimensions]
            scores[start:start+len(rows)] = torch.sigmoid(self.model(torch.from_numpy(x))).flatten().numpy()
        if self.blend:
            scores += self.blend * np.exp2(-(event.step-self.history.last[pool])/2)
        return scores


def fixed_schedule(streams, batch):
    return [replace(tick, step=i) for i, tick in enumerate(schedule(streams, batch, "mixed"))]


def sizes_for(streams):
    return [max(call.prompt+len(call.frames) for call in group) for group in streams]


def agent_sessions(root, split, max_turns=None):
    manifest = root/"cohort-v2/swe-requests.jsonl"
    sessions = {}
    for row in jsonl(manifest):
        if row["split"] != split:
            continue
        row.pop("input_ids")
        sessions.setdefault(row["session_id"], []).append(row)
    for rows in sessions.values():
        rows.sort(key=lambda row: row["turn"])
    return {key: sessions[key][-max_turns:] if max_turns else sessions[key] for key in sorted(sessions)}


def read_agent_call(root, row, layer, steps):
    capture = root/"agent-capture"
    header = json.loads((capture/"turns"/(row["rid"]+".json")).read_text())
    frames = []
    for item in header["chunks"]:
        if item["layer"] != layer:
            continue
        with np.load(capture/"events"/item["file"], allow_pickle=False) as chunk:
            for step, n, d, p in zip(chunk["step"], chunk["context_len"], chunk["true_topk"],
                                     chunk["predicted_topm"], strict=True):
                assert step == len(frames) and p[0] == n-1 == row["prompt_tokens"]+step
                frames.append((clean(d[d != n-1]), clean(p[1:PREFETCH+1])))
                if len(frames) == steps:
                    return Call(row["prompt_tokens"], row["shared_prefix_tokens"], frames)
    raise ValueError(f"Incomplete agent trace for {row['rid']} at layer {layer}")


def samples(ticks, sizes, capacity, seed):
    state = History(sizes)
    rng = np.random.default_rng(seed)
    futures = future_use(ticks, state.offsets, PREFETCH)
    following = np.full(len(state.owner), 2**30, dtype=np.int32)
    features, labels = [], []

    def observe(event, _prefetch, _demand, pool, _last, _owner, _asleep, keep):
        state.advance(event)
        accessed, next_use = futures[event.step]
        following[accessed] = next_use
        if len(pool) == len(keep) or event.step+HORIZON >= len(ticks):
            return
        chosen = rng.choice(pool, size=min(256, len(pool)), replace=False)
        gap = following[chosen]-event.step
        assert (gap > 0).all()
        features.append(state.features(chosen, event.step))
        labels.append(np.where(gap <= HORIZON, np.exp2(-(gap.clip(1, HORIZON)-1)/2), 0.0))

    replay(ticks, sizes, capacity, PREFETCH, "lru", observe_commit=observe)
    return np.concatenate(features), np.concatenate(labels).astype(np.float32)


def train(x, y, dimensions, seed):
    torch.manual_seed(seed)
    model = nn.Sequential(nn.Linear(dimensions, 16), nn.ReLU(), nn.Linear(16, 1))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.003)
    loss = nn.BCEWithLogitsLoss()
    x = torch.from_numpy(x[:, :dimensions])
    target = torch.from_numpy(y[:, None])
    for _ in range(10):
        for idx in torch.randperm(len(x)).split(1024):
            optimizer.zero_grad()
            err = loss(model(x[idx]), target[idx])
            err.backward()
            optimizer.step()
    return model.eval()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--development", type=Path, required=True)
    p.add_argument("--swe", type=Path, required=True)
    p.add_argument("--chat", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--layers", nargs="+", type=int, default=(1, 12, 24, 36, 47))
    cfg = p.parse_args()
    torch.set_num_threads(1)
    dev = agent_sessions(cfg.development, "development", max_turns=10)
    cases = [(root, cohort(root), index_capture(root), steps, capacity)
             for root, steps, capacity in ((cfg.swe, 10, 7819), (cfg.chat, 12, 11969))]
    assert not set(dev) & {group[0]["session"] for group in cases[0][1]}
    results, training = [], []
    cfg.out.mkdir(parents=True, exist_ok=True)
    for layer in cfg.layers:
        development_streams = [
            [read_agent_call(cfg.development, row, layer, 16) for row in rows]
            for rows in dev.values()
        ]
        ticks = fixed_schedule(development_streams, batch=4)
        x, y = samples(ticks, sizes_for(development_streams), 7819, SEED+layer)
        models = {n: train(x, y, n, SEED+layer) for n in (8, 11)}
        training.append(dict(layer=layer, sampled_rows=len(y), mean_label=float(y.mean())))
        for root, sessions, paths, steps, capacity in cases:
            streams = [[read_call(paths, row, layer, steps, ranked=True) for row in group]
                       for group in sessions]
            sizes = sizes_for(streams)
            batch = min(len(sessions)-1, 4)
            full = fixed_schedule(streams, batch)
            for window, events in (("full", full), ("occupied", list(occupied_window(full, streams)))):
                common = dict(dataset=sessions[0][0]["dataset"], layer=layer, window=window,
                              ticks=len(events), batch=batch, capacity=capacity)
                arms = [(name, None, name, capacity) for name in POLICIES]
                for n, model in models.items():
                    for blend in (0.0, 0.25):
                        ranker = Ranker(sizes, model, n, capacity, batch, blend)
                        arms.append((f"learned-{n}-recency-{blend:g}", ranker, "lru", capacity))
                ranker = Ranker(sizes, models[11], 11, capacity, batch, 0.0)
                charge_rows = (ranker.metadata_bytes+2047)//2048
                arms.append(("lru-matched-rows", None, "lru", capacity-charge_rows))
                arms.append(("sleep-lru-matched-rows", None, "sleep-lru", capacity-charge_rows))
                ranker.metadata_bytes = 0
                arms.append(("learned-11-uncharged", ranker, "lru", capacity))
                for name, ranker, baseline, available in arms:
                    stats, _, charge = replay(events, sizes, available, PREFETCH, baseline, ranker=ranker)
                    assert capacity > charge
                    results.append(dict(common, policy=name, metadata_rows=capacity-available+charge, **stats))
        print(f"Layer {layer}, trained on {len(y):,} rows and evaluated both cohorts", flush=True)
    export(cfg.out/"short-reuse.csv", results)
    export(cfg.out/"training.csv", training)
    save(cfg.out/"manifest.json", dict(source_commit=subprocess.check_output(
        ["git", "rev-parse", "HEAD"], text=True).strip(), source_digest=digest(Path(__file__)),
        device="CPU", rng_seed=SEED, layers=cfg.layers, development=list(dev), prefetch=PREFETCH,
        training_call_ids=[row["rid"] for rows in dev.values() for row in rows],
        source_sha256={str(root): digest(root/"requests.jsonl") for root, *_ in cases},
        labels="Recency-discounted time to next fixed P512 or true demand, up to four Decode ticks.",
        rows=len(results)))


if __name__ == "__main__":
    main()
