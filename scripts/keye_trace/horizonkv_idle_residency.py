"""Replay row retention across interleaved Agent calls with explicit idle gaps."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import arrays, digest, export, jsonl, prefix_length, read_agent, save
from horizonkv_belady import compile_belady, pack, run
from horizonkv_packed_row import load_case, read_capture
from horizonkv_session_budget import SEED, chat_frames, clean

POLICIES = ("lru", "lfu4", "guard4", "guard16", "lease256", "ready256", "lease512",
            "lease256-charged", "turn-lru", "turn-guard", "turn-early", "turn-guard-charged",
            "turn-early-expire", "turn-early-expire-lru", "turn-early-expire-charged",
            "bitmap-expire", "priced-lru", "priced-guard", "priced-ready", "priced-uncovered",
            "priced-lru-start", "priced-guard-start", "priced-guard-start-high", "priced-guard-ready",
            "feedback-lru", "feedback-guard", "feedback-guard-flat",
            "admit-lru", "admit-guard", "admit-lru-ring", "admit-guard-ring",
            "sleep-lru", "sleep-guard", "sleep-lru-no-ready", "sleep-lru-half", "sleep-lru-grace",
            "ttl4", "ttl16", "ttl32")
EMPTY = np.empty(0, dtype=np.int32)
ORACLE = None
OFFLINE_HORIZONS = (1, 4, 16, 64)


@dataclass
class Call:
    prompt: int
    prefix: int
    frames: list


@dataclass
class Tick:
    step: int
    start: list
    run: list
    end: list
    ready: set


class EarlyReturnHistory:
    """Three early-access bitmaps for each independently versioned session."""

    def __init__(self, sizes):
        lengths = np.asarray(sizes, dtype=np.int32)
        self.rows = np.cumsum(np.r_[0, lengths], dtype=np.int32)
        self.byte_bounds = np.cumsum(np.r_[0, (lengths+7)//8], dtype=np.int32)
        self.bits = np.zeros((3, self.byte_bounds[-1]), dtype=np.uint8)
        self.wait = np.full(len(sizes), 16, dtype=np.float32)
        self.observed = np.zeros(len(sizes), dtype=bool)

    @property
    def budget_bytes(self):
        return self.bits.nbytes + self.byte_bounds.nbytes + self.wait.nbytes + self.observed.nbytes

    def begin(self, owner, prefix, wait):
        start, stop = self.byte_bounds[owner:owner+2]
        self.bits[2, start:stop] = self.bits[1, start:stop]
        self.bits[1, start:stop] = self.bits[0, start:stop]
        self.bits[0, start:stop] = 0
        boundary = start + prefix//8
        self.bits[:, boundary+1:stop] = 0
        if boundary < stop:
            self.bits[:, boundary] &= np.uint8((1 << (prefix%8))-1)
        if wait is not None:
            self.wait[owner] = ((self.wait[owner]+wait)/2 if self.observed[owner] else wait)
            self.observed[owner] = True

    def touch(self, owner, local_ids):
        byte = self.byte_bounds[owner] + local_ids//8
        mask = (1 << (local_ids%8)).astype(np.uint8)
        np.bitwise_or.at(self.bits[0], byte, mask)

    def returning(self, pool, owners, stopped, local_step, tick):
        position = pool-self.rows[owners]
        byte = self.byte_bounds[owners] + position//8
        mask = (1 << (position%8)).astype(np.uint8)
        current, last, older = self.bits[:, byte]
        idle = stopped[owners]>=0
        waiting = tick - stopped[owners]
        repeated_earlier = (last & older & mask)!=0
        repeated_now = (current & last & mask)!=0
        warm_idle = idle & (waiting<=64) & (repeated_now|repeated_earlier)
        cold_active = ~idle & (local_step[owners]<3) & repeated_earlier & ((current & mask)==0)
        return warm_idle, cold_active, waiting


class RetentionFeedback:
    """Bounded sample of swaps, settled by the first observed transfer use."""

    def __init__(self, slots=512, horizon=16, shared=False):
        self.ids = np.full((slots, 2), -1, dtype=np.int32)
        self.deadline = np.full(slots, -1, dtype=np.int32)
        self.group = np.zeros(slots, dtype=np.uint8)
        self.credit = np.zeros(2, dtype=np.float32)
        self.horizon = horizon
        self.shared = shared
        self.rng = np.random.default_rng(SEED)
        self.added = 0
        self.expired = 0
        self.wins = np.zeros(2, dtype=np.int64)
        self.losses = np.zeros(2, dtype=np.int64)
        self.ties = 0

    @property
    def budget_bytes(self):
        return self.ids.nbytes + self.deadline.nbytes + self.group.nbytes + self.credit.nbytes + 64

    def invalidate(self, start, stop):
        # Rows at the same logical position can now identify different KV.
        self.ids[(self.ids >= start) & (self.ids < stop)] = -1

    def observe(self, tick, prefetch, demand):
        active = (self.deadline >= tick) & np.any(self.ids >= 0, axis=1)
        self.expired += np.count_nonzero((self.deadline >= 0) & ~active)
        self.deadline[~active] = -1
        slots = np.flatnonzero(active)
        if not len(slots):
            return
        ids = self.ids[slots]
        prefetched = np.isin(ids, prefetch)
        demanded = np.isin(ids, demand)
        # An exposed demand carries one extra unit of cost in this pilot.
        cost = (prefetched | demanded).astype(np.int8) + (demanded & ~prefetched)
        settled = np.any(cost, axis=1)
        delta = cost[settled, 0] - cost[settled, 1]
        groups = self.group[slots[settled]]
        self.deadline[slots[settled]] = -1
        self.ties += np.count_nonzero(delta == 0)
        for group in range(1 if self.shared else 2):
            updates = delta[groups == group]
            if len(updates):
                self.wins[group] += np.count_nonzero(updates > 0)
                self.losses[group] += np.count_nonzero(updates < 0)
                self.credit[group] = .75*self.credit[group] + .25*updates.mean()/2

    def remember(self, tick, promoted, displaced, starting):
        free = np.flatnonzero(self.deadline < 0)
        # Keep room for observations initiated at later ticks.
        n = min(len(promoted), len(free), len(self.deadline)//self.horizon)
        if n:
            sample = self.rng.choice(len(promoted), n, replace=False)
            slots = free[:n]
            self.ids[slots, 0] = promoted[sample]
            self.ids[slots, 1] = displaced[sample]
            self.group[slots] = 0 if self.shared else starting[sample]
            self.deadline[slots] = tick + self.horizon
            self.added += n

    def summary(self):
        return dict(feedback_pairs=self.added, feedback_ties=int(self.ties),
                    feedback_expired=int(self.expired),
                    feedback_idle_wins=int(self.wins[0]), feedback_idle_losses=int(self.losses[0]),
                    feedback_start_wins=int(self.wins[1]), feedback_start_losses=int(self.losses[1]),
                    feedback_idle_credit=float(self.credit[0]),
                    feedback_start_credit=float(self.credit[1]))


class RecentPrefetch:
    """Track recent repeat appearances using only issued row lists."""

    def __init__(self, limit):
        self.previous = EMPTY
        self.repeated = [EMPTY] * 3
        self.limit = limit

    @property
    def budget_bytes(self):
        return 4*self.limit*np.dtype(np.int32).itemsize + 64

    def advance(self, wanted, tick, delta):
        repeated = (np.intersect1d(wanted, self.previous, assume_unique=True)
                    if delta == 1 else EMPTY)
        for expired in range(tick-min(delta, 3)+1, tick):
            self.repeated[expired % 3] = EMPTY
        for age in (1, 2):
            slot = (tick-age) % 3
            self.repeated[slot] = np.setdiff1d(self.repeated[slot], wanted, assume_unique=True)
        self.repeated[tick % 3] = repeated
        self.previous = wanted
        assert len(wanted) <= self.limit
        return repeated

    def invalidate(self, start, stop):
        def valid(ids):
            return ids[(ids < start) | (ids >= stop)]
        self.previous = valid(self.previous)
        self.repeated = [valid(ids) for ids in self.repeated]

    def value(self, pool, tick):
        result = np.zeros(len(pool), dtype=np.float64)
        for age in (2, 1, 0):
            result[np.isin(pool, self.repeated[(tick-age) % 3], assume_unique=True)] = 1/(1+age)
        return result


def cohort(agent, dialogue, layers, max_steps):
    teams = defaultdict(list)
    for data, session, _, rows in read_agent(agent):
        fold = rows[0].get("split")
        if fold is None:
            fold = ("development" if int(sha256(f"{SEED}/{session}".encode()).hexdigest(),16) % 3 == 0
                    else "heldout")
        if fold != "pilot":
            teams[data, fold].append((session, rows))
    for (data, fold), groups in sorted(teams.items()):
        groups.sort(key=lambda item: sha256(f"{SEED}/{item[0]}".encode()).digest())
        if len(groups)<4:
            continue
        groups_count = max(1, len(groups)//6)
        for idx, positions in enumerate(np.array_split(np.arange(len(groups)),groups_count)):
            selected = [groups[i] for i in positions]
            for layer in layers:
                yield (data, fold, idx, selected, layer, max_steps, None)
    selected, _, _ = read_capture(dialogue)
    inputs = {r["rid"]:r["input_ids"] for r in jsonl(dialogue/"requests.jsonl")}
    grouped = defaultdict(list)
    for item in selected:
        if item["dataset"]=="LMSYS-Chat-1M" and item["split"]=="test":
            grouped[item["session"]].append(item)
    for items in grouped.values():
        items.sort(key=lambda r:r["turn"])
        prior = []
        for item in items:
            item["shared_prefix_tokens"] = prefix_length(prior, inputs[item["rid"]])
            prior = inputs[item["rid"]]
    for layer in layers:
        yield ("LMSYS-Chat-1M","heldout",0,list(grouped.items()),layer,max_steps,dialogue)


def record(row, layer, max_steps, dialogue, paired_dialogue):
    n = row["prompt_tokens"]
    if dialogue:
        _, _, steps = read_capture(dialogue)
        if paired_dialogue:
            k = chat_frames(dialogue, row, layer, steps)
        else:
            _, d, _, _ = load_case(dialogue, row, layer, steps)
            k = [(x, EMPTY) for x in d]
    else:
        d,p = arrays(row, layer, False)
        k = [(clean(x),clean(y)) for x,y in zip(d[:max_steps],p[:max_steps],strict=True)]
    assert k
    return Call(n, row["shared_prefix_tokens"], k)


def schedule(streams, batch, gap):
    now = 0
    state = np.zeros(len(streams),dtype=np.int32)
    wake = np.zeros(len(streams),dtype=np.int32)
    running={}
    while running or any(i<len(s) for i,s in zip(state,streams,strict=True)):
        queue = sorted((int(wake[i]),i) for i,s in enumerate(streams)
                       if i not in running and state[i]<len(s) and wake[i]<=now)
        start=[]
        for _,i in queue[:batch-len(running)]:
            running[i]=0
            start.append((i,streams[i][state[i]].prefix))
        if not running:
            now = min(int(wake[i]) for i,s in enumerate(streams) if state[i]<len(s))
            continue
        issued=[]; end=[]
        for i,t in sorted(running.items()):
            call=streams[i][state[i]]
            issued.append((i,t,*call.frames[t]))
            if t+1==len(call.frames):
                state[i]+=1
                end.append((i, call.prompt))
                if gap=="mixed":
                    delay=(4,32)[(i+state[i])%2]
                elif gap=="staggered":
                    delay=(1,4,8,16,32,64)[(2*i+state[i])%6]
                else:
                    delay=gap
                wake[i]=now+delay+1
            else:
                running[i]+=1
        for i,_ in end:
            del running[i]
        ready=set(i for _,i in queue if i not in {x for x,_ in start})
        yield Tick(now,start,issued,end,ready)
        now+=1


def occupied_window(ticks, streams):
    """End evaluation before the first session runs out of recorded turns."""
    remaining = [len(turns) for turns in streams]
    for tick in ticks:
        for owner, _ in tick.end:
            remaining[owner] -= 1
        if min(remaining)==0:
            break
        yield tick


def future_use(ticks, offsets, issue):
    """Label each access with the next access to the same physical version."""
    never = np.iinfo(np.int32).max
    following = np.full(offsets[-1], never, dtype=np.int32)
    frames = []
    for event in reversed(ticks):
        union = np.concatenate([
            np.union1d(d, p[:issue]) + offsets[owner] for owner, _, d, p in event.run])
        frames.append((union, following[union]))
        following[union] = event.step
        for owner, prefix in event.start:
            following[offsets[owner]+prefix:offsets[owner+1]] = never
    return list(reversed(frames))


def replay(ticks, sizes, capacity, issue, policy, audit=None, max_active=None, horizon=None,
           observe_commit=None, active_through_commit=False, oracle_admit_prefetch=True,
           ranker=None):
    offsets=np.cumsum([0]+sizes,dtype=np.int32)
    n=int(offsets[-1])
    resident=np.zeros(n,dtype=bool)
    real_last=np.full(n,-1,dtype=np.int32)
    heat=np.zeros(n,dtype=np.float32)
    repeated=np.zeros(n,dtype=bool)
    count=np.zeros(n,dtype=np.int16)
    seen=np.zeros(n,dtype=bool)
    discarded=np.zeros(n,dtype=bool)
    anchor=np.zeros(n,dtype=bool)
    owner_turn=np.full(len(sizes),-1,dtype=np.int16)
    local_step=np.full(len(sizes),-1,dtype=np.int16)
    last_turn=np.full(n,-2,dtype=np.int16)
    turn_streak=np.zeros(n,dtype=np.uint8)
    last_early=np.full(n,-2,dtype=np.int16)
    early_streak=np.zeros(n,dtype=np.uint8)
    hints=np.zeros(n,dtype=np.float32)
    prior_hints=EMPTY
    dormant_since=np.full(len(sizes),-1,dtype=np.int32)
    owner=np.repeat(np.arange(len(sizes),dtype=np.int32),sizes)
    counters=np.zeros(12,dtype=np.int64)
    lease=512 if policy=="lease512" else 256
    is_lease="lease" in policy or policy=="ready256"
    across_calls=policy.startswith("turn-")
    early_policy=policy.startswith("turn-early")
    expiring=policy.startswith("turn-early-expire")
    adaptive=policy.startswith("feedback-")
    admit=policy.startswith("admit-")
    sleep=policy.startswith("sleep-")
    ttl=int(policy[3:]) if policy.startswith("ttl") else 0
    ring=RecentPrefetch(issue*(max_active or len(sizes))) if policy.endswith("-ring") else None
    dense_admit=admit and ring is None
    price=policy.startswith("priced-") or adaptive
    guard="guard" in policy
    feedback=RetentionFeedback(shared=policy.endswith("-flat")) if adaptive else None
    pref_last=np.full(n,-2,dtype=np.int32) if dense_admit else None
    pref_repeat=np.zeros(n,dtype=bool) if dense_admit else None
    if horizon is not None:
        assert policy in ("lru", "guard4") and feedback is None and not admit
        oracle_frames=future_use(ticks,offsets,issue)
        oracle_next=np.full(n,np.iinfo(np.int32).max,dtype=np.int32)
    bitmap=EarlyReturnHistory(sizes) if (price or policy=="bitmap-expire") else None
    budget_meta=0
    if policy=="lease256-charged":
        budget_meta=2*n+lease*len(sizes)*4
    elif policy in ("turn-guard-charged","turn-early-expire-charged"):
        budget_meta=3*n
    elif policy.startswith("segmented-"):
        budget_meta=2*n
    elif bitmap is not None:
        budget_meta=bitmap.budget_bytes
    if feedback is not None:
        budget_meta+=feedback.budget_bytes
    if dense_admit:
        budget_meta+=pref_last.nbytes+pref_repeat.nbytes
    if ring is not None:
        budget_meta+=ring.budget_bytes
    if ranker is not None:
        budget_meta += ranker.metadata_bytes
    charge=(budget_meta+2047)//2048
    half=16 if policy=="guard16" else 4
    p95=[]
    last_tick=-1
    for frame,event in enumerate(ticks):
        t=event.step
        hints[prior_hints]=0
        current_hints=[]
        observed_prefetch=[]
        observed_demand=[]
        if observe_commit is not None:
            transfer_prefetch=[]
            transfer_demand=[]
        for i,prefix in event.start:
            if bitmap is not None:
                wait = t-dormant_since[i] if dormant_since[i]>=0 else None
                bitmap.begin(i, prefix, wait)
            a,b=offsets[i:i+2]
            k=slice(a+prefix,b)
            if feedback is not None:
                feedback.invalidate(a+prefix,b)
            if dense_admit:
                pref_last[k]=-2
                pref_repeat[k]=False
            if ring is not None:
                ring.invalidate(a+prefix,b)
            resident[k]=False
            real_last[k]=-1
            heat[k]=0
            repeated[k]=False
            last_turn[k]=-2
            last_early[k]=-2
            turn_streak[k]=0
            early_streak[k]=0
            seen[k]=False
            discarded[k]=False
            count[a:b]=0
            anchor[a:b]=False
            dormant_since[i]=-1
            owner_turn[i]+=1
        phase0=0
        for i,local,d,p in event.run:
            local_step[i]=local
            if bitmap is not None and local<4:
                early = np.setdiff1d(d, p[:issue], assume_unique=True) if policy=="priced-uncovered" else d
                bitmap.touch(i, early)
            d=d+offsets[i]
            wanted=p[:issue]+offsets[i]
            if feedback is not None or ring is not None:
                observed_prefetch.append(wanted)
            if feedback is not None:
                observed_demand.append(d)
            if len(p):
                all_predictions=p+offsets[i]
                hints[all_predictions]=2-np.arange(len(p),dtype=np.float32)/len(p)
                current_hints.append(all_predictions)
            hits=resident[d]
            pre=wanted[~resident[wanted]]
            used=np.intersect1d(pre,d[~hits],assume_unique=True)
            missing=np.setdiff1d(d[~hits],used,assume_unique=True)
            if observe_commit is not None:
                transfer_prefetch.append(pre)
                transfer_demand.append(missing)
            moved=np.concatenate((pre,missing))
            counters[:7]+=(len(d),int(hits.sum()),len(missing),len(pre),len(used),
                           int(seen[moved].sum()),int(discarded[moved].sum()))
            if local<4:
                counters[7:10]+=(len(d),len(moved),len(missing))
            counters[10] += len(moved) if local>=4 else 0
            phase0+=len(missing)
            seen[moved]=True
            last=real_last[d]
            heat[d]=1+heat[d]*np.exp2((last-t)/half)
            real_last[d]=t
            repeated[d]=last>=0
            if across_calls:
                now=owner_turn[i]
                newly_used=d[last_turn[d]!=now]
                turn_streak[newly_used]=np.where(last_turn[newly_used]==now-1,
                                                  turn_streak[newly_used]+1, 1)
                last_turn[newly_used]=now
                if local<4 and early_policy:
                    first=d[last_early[d]!=now]
                    early_streak[first]=np.where(last_early[first]==now-1,early_streak[first]+1,1)
                    last_early[first]=now
            count[d]+=1
            resident[d]=True
            if dense_admit:
                # Consecutive issued-list appearances can save another
                # transfer even when neither has been consumed by Attention.
                pref_repeat[wanted]=pref_last[wanted]==t-1
                pref_last[wanted]=t
                resident[wanted[pref_repeat[wanted]]]=True
        if feedback is not None:
            feedback.observe(t,np.concatenate(observed_prefetch),np.concatenate(observed_demand))
        if ring is not None:
            resident[ring.advance(np.concatenate(observed_prefetch),t,t-last_tick)]=True
        if horizon is not None:
            accessed,next_use=oracle_frames[frame]
            oracle_next[accessed]=next_use
            if oracle_admit_prefetch:
                resident[accessed[next_use-t<=horizon]]=True
        last_tick=t
        p95.append(phase0)
        prior_hints=np.concatenate(current_hints) if current_hints else EMPTY
        for i, old_prompt in event.end:
            a,b=offsets[i:i+2]
            dormant_since[i]=t
            if is_lease:
                ids=np.flatnonzero(resident[a:a+old_prompt])+a
                ids=ids[count[ids]>=2]
                order=np.lexsort((ids,real_last[ids],count[ids]))
                anchor[ids[order[-lease:]]]=True
        pool=np.flatnonzero(resident)
        excess=len(pool)-(capacity-charge)
        scores = ranker(event, pool, real_last[pool], excess) if ranker is not None else None
        if excess>0:
            if scores is not None:
                order = np.lexsort((pool, real_last[pool], scores))
            elif policy=="lru":
                order=np.lexsort((pool,real_last[pool]))
            elif policy.startswith("segmented-"):
                recent = np.lexsort((pool, real_last[pool]))
                protected_limit = (capacity-charge) * int(policy.rsplit("-", 1)[1]) // 100
                repeated_access = recent[count[pool[recent]] >= 2]
                protected = np.zeros(len(pool), dtype=bool)
                protected[repeated_access[max(0, len(repeated_access)-protected_limit):]] = True
                order = np.lexsort((pool, real_last[pool], protected))
            else:
                age=t-real_last[pool]
                value=heat[pool]*np.exp2(-age/half)
                protected=repeated[pool] & (age<=2) & (value>=1.5)
                if policy=="lfu4":
                    protected[:]=False
                else:
                    value+=hints[pool]
                held=anchor[pool] & (dormant_since[owner[pool]]>=0) & (t-dormant_since[owner[pool]]<=64)
                if policy=="ready256":
                    held &= np.isin(owner[pool],list(event.ready))
                if across_calls:
                    pool_owner=owner[pool]
                    owner_epoch=owner_turn[pool_owner]
                    streak=early_streak[pool] if early_policy else turn_streak[pool]
                    observed=last_early[pool] if early_policy else last_turn[pool]
                    since=dormant_since[pool_owner]
                    held=(streak>=2) & (owner_epoch-observed<=1) & ((since<0)|(t-since<=64))
                    if expiring:
                        # Give an already-used row back to the regular rank.
                        # After the fourth step the earlier call adds no priority.
                        active_window=(local_step[pool_owner]<3)&(observed<owner_epoch)
                        held &= (since>=0)|active_window
                    if policy in ("turn-lru","turn-early-expire-lru"):
                        protected=age==0
                        value=real_last[pool]
                if bitmap is not None:
                    owners=owner[pool]
                    waiting, starting, elapsed=bitmap.returning(pool,owners,dormant_since,local_step,t)
                    if policy=="bitmap-expire":
                        held=waiting|starting
                    else:
                        if audit is not None or feedback is not None:
                            base_order = (np.lexsort((pool,real_last[pool],value,protected))
                                          if guard
                                          else np.lexsort((pool,real_last[pool])))
                        ready=np.isin(owners,list(event.ready))
                        if policy in ("priced-ready","priced-guard-ready"):
                            waiting &= ready
                        if "-start" in policy:
                            waiting[:]=False
                        # Use only observed waits, joined readiness and the
                        # past early-access intersections, never wake_at.
                        estimated=bitmap.wait[owners]
                        delay=np.where(ready,0,np.abs(elapsed-estimated))
                        floor=1.0 if policy.endswith("-high") else .5
                        idle_floor=.5
                        if feedback is not None:
                            # Retain a small nonzero score so later swaps can
                            # report again after a workload phase change.
                            idle_floor*=max(.125,1+2*feedback.credit[0])
                            group=0 if feedback.shared else 1
                            floor*=max(.125,1+2*feedback.credit[group])
                        bonus=np.where(starting,floor,np.where(waiting,idle_floor/(1+delay),0))
                        if guard:
                            value=np.maximum(value,bonus)
                        else:
                            protected=age==0
                            value=np.maximum(1.0/(age+1),bonus)
                if admit:
                    if ring is None:
                        recent=t-pref_last[pool]
                        pref_value=np.where(pref_repeat[pool] & (recent<=2),1/(1+recent),0)
                    else:
                        pref_value=ring.value(pool,t)
                    if guard:
                        value=np.maximum(value,.35*pref_value)
                    else:
                        protected=age==0
                        value=np.maximum(1.0/(1+age),.2*pref_value)
                if sleep:
                    # A stopped owner cannot reuse a row while it is absent
                    # from the ready queue. Preserve its relative ranking.
                    owners=owner[pool]
                    unavailable=dormant_since[owners]>=0
                    if policy!="sleep-lru-no-ready":
                        unavailable &= ~np.isin(owners,list(event.ready))
                    if active_through_commit and event.end:
                        # In the live scheduler, the cache commits before
                        # this batch's sampled request completions are known.
                        unavailable &= ~np.isin(owners, [i for i, _ in event.end])
                    if policy=="sleep-lru-grace":
                        unavailable &= t-dormant_since[owners]>=4
                    if guard:
                        protected &= ~unavailable
                        value *= np.where(unavailable,.25,1)
                    else:
                        protected[:]=False
                        weight=.5 if policy=="sleep-lru-half" else .25
                        value=np.where(unavailable,weight,1)/(1+age)
                if ttl:
                    owners=owner[pool]
                    since=dormant_since[owners]
                    ready=np.isin(owners,list(event.ready))
                    held=(since>=0) & ((t-since<ttl) | ready)
                    value=real_last[pool]
                    protected[:]=False
                # Lease priority remains below the active true-reuse protection.
                order=np.lexsort((pool,real_last[pool],value,held,protected))
                if price and (audit is not None or feedback is not None):
                    selected = pool[order[excess:]]
                    original = pool[base_order[excess:]]
                    promoted = np.setdiff1d(selected, original, assume_unique=True)
                    displaced = np.setdiff1d(original, selected, assume_unique=True)
                    if len(promoted) and audit is not None:
                        audit(t, promoted, displaced, dormant_since[owner[promoted]]>=0,
                              dormant_since[owner[displaced]]>=0)
                    if len(promoted) and feedback is not None:
                        # Pair the two rank boundaries from the same pool.
                        up=selected[np.isin(selected,promoted)][::-1]
                        down=original[np.isin(original,displaced)]
                        feedback.remember(t,up,down,dormant_since[owner[up]]<0)
            if horizon is not None:
                distance=oracle_next[pool[order]]-t
                priority=np.where(distance<=horizon,-distance,-horizon-1)
                order=order[np.argsort(priority,kind="stable")]
            killed=pool[order[:excess]]
            resident[killed]=False
            discarded[killed]=True
            counters[11]+=len(killed)
        if observe_commit is not None:
            asleep=(dormant_since>=0) & ~np.isin(np.arange(len(sizes)),list(event.ready))
            observe_commit(event,np.concatenate(transfer_prefetch),np.concatenate(transfer_demand),
                           pool,real_last[pool],owner[pool],asleep,np.flatnonzero(resident))
    assert counters[0]==counters[1]+counters[2]+counters[4]
    names=("requests","start_hits","demand_loads","prefetch_loads","prefetch_used","repeated_loads",
           "reload_after_eviction","first4_requests","first4_h2d","first4_demand","after4_h2d","evictions")
    stats=dict(zip(names,map(int,counters),strict=True))
    if feedback is not None:
        stats.update(feedback.summary())
    return stats, float(np.quantile(p95,.95)), charge


def oracle_stream(ticks, sizes, issue, preserve):
    mappings = [np.full(n, -1, dtype=np.int32) for n in sizes]
    next_id = 0
    result = []
    for tick in ticks:
        for owner, prefix in tick.start:
            mappings[owner][prefix if preserve else 0:] = -1
        accessed = []
        for owner, _, d, p in tick.run:
            demands = np.union1d(d, p[:issue])
            mapping = mappings[owner]
            fresh = demands[mapping[demands] < 0]
            mapping[fresh] = np.arange(next_id, next_id+len(fresh), dtype=np.int32)
            next_id += len(fresh)
            accessed.append(mapping[demands])
        result.append(np.concatenate(accessed))
    return pack(result, [EMPTY]*len(result))


def work(task):
    (dataset, fold, group, sessions, layer, max_steps, dialogue,
     oracle_only, policies, gaps, horizons, active_limit, capacities, occupied_only) = task
    paired_dialogue = (bool(json.loads((dialogue/"capture-complete.json").read_text()).get("capture_lookahead"))
                       if dialogue else False)
    streams=[[record(r,layer,max_steps,dialogue,paired_dialogue) for r in rows]
             for _,rows in sessions]
    sizes=[max(x.prompt+len(x.frames) for x in calls) for calls in streams]
    rows=[]
    batch=min(len(sessions)-1,active_limit)
    # The table reports a gap in other decode steps, not a claimed tool wall time.
    issue=0 if dialogue and not paired_dialogue else 512
    for gap in gaps:
        ticks=list(schedule(streams,batch,gap))
        assert sum(len(x.run) for x in ticks)==sum(len(call.frames) for calls in streams for call in calls)
        assert sum(len(x.start) for x in ticks)==sum(map(len,streams))
        if occupied_only:
            ticks=list(occupied_window(ticks,streams))
            if not ticks:
                raise ValueError("No complete ticks before the first session exhausts its trace")
        actual=sum(len(x.run) for x in ticks)
        starts=sum(len(x.start) for x in ticks)
        common=dict(dataset=dataset,split=fold,group=group,layer=layer,gap_ticks=gap,
                    sessions=len(sessions),batch=batch,issue=issue,calls=starts,ticks=len(ticks),
                    request_steps=actual)
        if oracle_only:
            for keep in (False, True):
                packed=oracle_stream(ticks,sizes,issue,keep)
                for cap in capacities:
                    hits=run(ORACLE,cap*batch,packed)
                    rows.append(dict(common,capacity_per_active_request=cap,
                                     persistent_prefix=keep,total_h2d_rows=int(len(hits)-hits.sum())))
            continue
        for cap in capacities:
            for mode in policies:
                stats, tail, charge=replay(ticks,sizes,cap*batch,issue,mode,max_active=batch)
                rows.append(dict(common,capacity_per_active_request=cap,policy=mode,
                                 metadata_rows=charge,p95_demand_loads=tail,**stats))
            if horizons:
                for mode in ("lru", "guard4"):
                    for horizon in horizons:
                        stats,tail,charge=replay(ticks,sizes,cap*batch,issue,mode,horizon=horizon)
                        rows.append(dict(common,capacity_per_active_request=cap,
                                         policy=f"offline-{mode}-next{horizon}",metadata_rows=charge,
                                         p95_demand_loads=tail,**stats))
    return rows


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--agent",required=True,type=Path)
    p.add_argument("--dialogue",required=True,type=Path)
    p.add_argument("--out",required=True,type=Path)
    p.add_argument("--layers",nargs="+",default=(1,12,36),type=int)
    p.add_argument("--steps",default=24,type=int)
    p.add_argument("--workers",default=12,type=int)
    p.add_argument("--oracle-only",action="store_true")
    p.add_argument("--policies",nargs="+",choices=POLICIES,default=POLICIES)
    p.add_argument("--datasets",nargs="+",help="Replay only the named datasets")
    p.add_argument("--gaps",nargs="+",choices=("1","4","8","16","32","64","mixed","staggered"),
                   default=("4","32"))
    p.add_argument("--active-limit",type=int,default=4)
    p.add_argument("--occupied-only",action="store_true",
                   help="Stop evaluation before any session exhausts its recorded turns")
    p.add_argument("--capacities",nargs="+",type=int,default=(2048,4096))
    p.add_argument("--offline-horizons",nargs="+",type=int,choices=OFFLINE_HORIZONS,default=(),
                   help="Noncausal diagnostic: privilege true next use at most this many ticks away")
    cfg=p.parse_args()
    code_sha=digest(Path(__file__))
    commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip()
    gaps=tuple(int(gap) if gap.isdecimal() else gap for gap in cfg.gaps)
    if cfg.oracle_only and cfg.offline_horizons:
        p.error("--oracle-only and --offline-horizons are separate diagnostics")
    if cfg.active_limit<1 or min(cfg.capacities)<1:
        p.error("capacity and active request limit must be positive")
    tasks=[task+(cfg.oracle_only,cfg.policies,gaps,cfg.offline_horizons,
                cfg.active_limit,cfg.capacities,cfg.occupied_only)
           for task in cohort(cfg.agent,cfg.dialogue,cfg.layers,cfg.steps)
           if not cfg.datasets or task[0] in cfg.datasets]
    if not tasks or (cfg.datasets and {task[0] for task in tasks} != set(cfg.datasets)):
        p.error("--datasets includes an unavailable workload")
    cfg.out.mkdir(exist_ok=True,parents=True)
    global ORACLE
    if cfg.oracle_only:
        ORACLE=compile_belady(cfg.out)
    rows=[]
    with ProcessPoolExecutor(cfg.workers) as pool:
        for i,result in enumerate(pool.map(work,tasks),1):
            rows.extend(result)
            print(f"{i}/{len(tasks)}",flush=True)
    feedback_fields = next(([key for key in row if key.startswith("feedback_")]
                            for row in rows if "feedback_pairs" in row), [])
    for row in rows:
        for key in feedback_fields:
            row.setdefault(key, "")
    export(cfg.out/("turn-idle-oracle.csv" if cfg.oracle_only else "turn-idle-residency.csv"),rows)
    save(cfg.out/"manifest.json",dict(layers=cfg.layers,captured_step_cap=cfg.steps,
         seed=SEED,rows=len(rows),policies=cfg.policies,oracle_only=cfg.oracle_only,
         gaps=cfg.gaps,offline_horizons=cfg.offline_horizons,active_limit=cfg.active_limit,
         capacities=cfg.capacities,occupied_only=cfg.occupied_only,
         agent=str(cfg.agent.resolve()),dialogue=str(cfg.dialogue.resolve()),code_sha=code_sha,
         groups={f"{d}-{f}-{g}":[n for n,_ in rows] for d,f,g,rows,*_ in tasks},
         dataset_digest={n:digest(cfg.agent/"cohort-v2"/f"{n}-requests.jsonl") for n in ("swe","bfcl")},
         dialogue_digest=digest(cfg.dialogue/"selection.json"),
         commit=commit,
         contract="True per-call model access; artificial FIFO arrival with fixed decode-tick gaps; "
                  "same-session exact prompt-prefix identity; no speculative use affects true heat."))


if __name__=="__main__":
    main()
