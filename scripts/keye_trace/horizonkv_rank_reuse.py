"""Measure whether native indexer relevance still informs an admission choice."""

import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
import itertools
from pathlib import Path
import subprocess

import numpy as np

from analyze_horizonkv_predictive import load_chunk
from horizonkv_activation_cache import digest, export, save
from horizonkv_admission_gpu import compile_schedule
from horizonkv_layer_budget import COUNTERS, SEED, flattened, jobs

CAP = 4096
HISTORY = 4
LAYERS = (1, 12, 24, 47)
ORACLE = None
HORIZONS = (1, 4)


def load(row, layer):
    path = row["chunks"][layer]
    trace = load_chunk(path)
    assert trace["exact_main"] and trace["request_id"] == row["rid"]
    assert trace["target_layer_id"] == layer and not trace["prediction_uses_current_key"]
    assert len(trace["rows"]) == row["steps"]
    ranked, candidate_rows, candidate_scores = [], [], []
    for step, frame in enumerate(trace["rows"]):
        current = row["prompt_tokens"] + step
        assert frame["step"] == step and frame["context_len"] == current + 1
        truth = np.asarray(frame["exact_indices"], dtype=np.int32)
        truth = truth[(truth >= 0) & (truth < current)]
        assert len(np.unique(truth)) == len(truth)
        candidates = np.asarray(frame["candidates"][1:3072], dtype=np.int32)
        scores = np.asarray(frame["candidate_scores"][1:3072], dtype=np.float32)
        assert np.all((candidates >= 0) & (candidates < current))
        assert np.isfinite(scores).all()
        cutoff, error = frame["native_cutoff"], frame["score_max_abs"]
        covered = np.isin(candidates, truth, assume_unique=True)
        assert np.all(scores[covered] >= cutoff - error - 1e-6)
        assert np.all(scores[~covered] <= cutoff + error + 1e-6)
        ranked.append(truth)
        candidate_rows.append(candidates)
        candidate_scores.append(scores)
    return ranked, candidate_rows, candidate_scores


def residents(universe, ranked, prefetched):
    exact = [np.sort(x) for x in ranked]
    steps = len(exact)
    flattened_input = (*flattened(exact), *flattened(prefetched))
    output = (np.empty(0, dtype=np.int32), np.full((steps, CAP), -1, dtype=np.int32),
              np.full((steps, CAP), -1, dtype=np.int32),
              np.zeros(len(COUNTERS), dtype=np.int64), np.zeros(steps, dtype=np.int64))
    ret = ORACLE(universe, steps, *(arr.ctypes.data for arr in flattened_input),
                 CAP, 0, 4, 0, *(arr.ctypes.data for arr in output))
    if ret:
        raise ValueError(f"Guard replay returned {ret}")
    return output[1], output[2]


def replay(task):
    split, length, row, layer = task
    ranked, candidates, relevance = load(row, layer)
    universe = row["prompt_tokens"] + row["steps"]
    start, end = residents(universe, ranked, candidates)
    counts = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    previous = np.zeros(universe, dtype=np.int32)
    recent = np.full(universe, -1, dtype=np.int32)
    for t, (exact, candidate, scores, committed) in enumerate(zip(ranked, candidates, relevance, end, strict=True)):
        if t >= HISTORY:
            before = start[t][start[t] >= 0]
            kept = committed[committed >= 0]
            # Source rank is native target-layer order. In the missed rows it
            # comes from target rescoring, not prediction rank.
            cand_missed = ~np.isin(candidate, exact, assume_unique=True)
            misses = candidate[cand_missed]
            misses = misses[np.argsort(-scores[cand_missed], kind="stable")]
            sets = (("selected", exact, np.ones(len(exact), dtype=bool)),
                    ("near-cutoff", misses, np.isin(misses, before, assume_unique=True)))
            for cohort, ids, mask in sets:
                if not len(ids):
                    continue
                ordinal = 4 * np.arange(len(ids)) // len(ids)
                streak = previous[ids]
                age = np.where(recent[ids] >= 0, np.minimum(t-recent[ids], HISTORY+1), HISTORY+2)
                pending = np.isin(ids, kept, assume_unique=True)
                # Stratify by both recency and frequency at the decision, and
                # gather held vs discarded separately for diagnosis.
                key = (((streak * (HISTORY+3) + age) * 4 + ordinal) * 2
                       + pending.astype(np.int32))
                dense = 2 * 4 * (HISTORY+3) * (HISTORY+1)
                eligible = np.bincount(key[mask], minlength=dense)
                active_cells = np.flatnonzero(eligible)
                for h in HORIZONS:
                    if t + h >= len(ranked):
                        continue
                    future = np.unique(np.concatenate(ranked[t+1:t+h+1]))
                    reuse = np.isin(ids, future, assume_unique=True)
                    reused = np.bincount(key[mask & reuse], minlength=dense)
                    for cell in active_cells:
                        w, held = divmod(int(cell), 2)
                        w, quartile = divmod(w, 4)
                        count, last = divmod(w, HISTORY+3)
                        counts[cohort, h, count, last, quartile, held] += [eligible[cell], reused[cell]]
        if t >= HISTORY:
            previous[ranked[t - HISTORY]] -= 1
        previous[exact] += 1
        recent[exact] = t
    return [
        dict(unit=row["rid"], split=split, length=length, layer=layer, cohort=cohort, horizon=h,
             past_four_count=w, last_use_age=age, score_quartile=q + 1, kept=held,
             eligible=int(n), reused=int(r))
        for (cohort, h, w, age, q, held), (n, r) in sorted(counts.items())
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--workers", type=int, default=10)
    args = parser.parse_args()
    source, out = args.source.resolve(), args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    global ORACLE
    ORACLE = compile_schedule(out)
    groups = [(split, length, records[0], layer)
              for _, split, length, _, records, start, _ in jobs(source, (1,), False)
              if start == 0 for layer in LAYERS]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(itertools.chain.from_iterable(pool.map(replay, groups, chunksize=1)))
    export(out / "rank-reuse.csv", rows)
    save(out / "manifest.json", dict(
        source=str(source), code_sha=digest(Path(__file__)), count=len(rows), seed=SEED,
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        trace_sha=digest(source / "events/manifest.jsonl"), layers=LAYERS,
        horizons=HORIZONS, cap=CAP, history=HISTORY,
        cohort="selected = native Top-k, near-cutoff = previously resident but currently outside Top-k "
               "with a target score from reranking original predicted prefix",
        recency="5 = 5+ observed steps, 6 = not yet observed"))


if __name__ == "__main__":
    main()
