"""Summarize Call retention and verify full-Call archive coverage."""

import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np


SEED = 20261201
RESAMPLES = 4000
START_COLS = ("evicted_rows", "victims_reused", "victim_accesses", "eligible_residents",
              "all_residents_reused", "resident_accesses", "no_trim_demand_loads",
              "cold_demand_loads", "trim_demand_loads")


def read_rows(path):
    with gzip.open(path, "rt", newline="") as f:
        yield from csv.DictReader(f)


def write_rows(path, header, rows):
    with path.open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)


def cohorts(row):
    yield row["dataset"], "all"
    if row["split"] in ("holdout", "heldout", "test"):
        yield row["dataset"], "holdout"


def summarize_startup(root):
    by_session = defaultdict(lambda: np.zeros(len(START_COLS) + 1, dtype=np.int64))
    views = {"0", "1", "12", "24", "47"}
    for row in read_rows(root / "startup_by_call_layer.csv.gz"):
        values = np.array([int(row[x] or 0) for x in START_COLS] + [1], dtype=np.int64)
        for dataset, split in cohorts(row):
            key = dataset, split, row["capacity"], row["horizon"]
            for layer in ("all", row["layer"]):
                by_session[*key, layer, row["policy"], row["session"]] += values
    grouped = defaultdict(dict)
    for key, value in by_session.items():
        grouped[key[:-1]][key[-1]] = value
    totals = []
    paired = []
    for key, sessions in sorted(grouped.items()):
        names = sorted(sessions)
        values = np.stack([sessions[name] for name in names])
        totals.append((*key, len(names), *values.sum(axis=0)))
        if key[-2] not in views and key[-2] != "all":
            continue
        indices = np.random.default_rng(SEED).integers(len(names), size=(RESAMPLES, len(names)))
        for comparator in ("hit_first_lru", "recent_lfu16"):
            if key[-1] == comparator:
                continue
            base_sessions = grouped[(*key[:-1], comparator)]
            baseline = np.stack([base_sessions[name] for name in names])
            metrics = {"victim_reused_pp": (values[:, 1] - baseline[:, 1], baseline[:, 0])}
            if key[3] != "full":
                metrics["startup_h2d_reduction_pct"] = (baseline[:, 8] - values[:, 8], baseline[:, 8])
            for metric, (delta, denom) in metrics.items():
                pooled = denom[indices].sum(axis=1)
                if not pooled.size or pooled.min() <= 0:
                    raise ValueError(f"No supported startup denominator for {key}")
                draws = 100 * delta[indices].sum(axis=1) / pooled
                limit = np.quantile(draws, [.025, .975])
                direction = -1 if metric == "victim_reused_pp" else 1
                local = direction * delta / denom
                win, tie = int((local > 0).sum()), int((local == 0).sum())
                worst = int(np.argmin(local))
                paired.append((*key, comparator, metric, len(names), int(delta.sum()), int(denom.sum()),
                               100 * delta.sum() / denom.sum(), *limit, win, tie, names[worst],
                               100 * direction * local[worst]))
    key_cols = ("dataset", "cohort", "capacity", "horizon", "layer", "policy")
    write_rows(root / "startup_summary.csv", (*key_cols, "sessions", *START_COLS, "transition_layer_frames"), totals)
    write_rows(root / "startup_paired.csv", (*key_cols, "baseline", "metric", "sessions", "delta", "denominator", "estimate",
               "ci_low", "ci_high", "wins", "ties", "worst_session", "worst_estimate"), paired)


def summarize_patterns(root):
    grouped = defaultdict(lambda: np.zeros(2, dtype=np.int64))
    for row in read_rows(root / "reactivation_by_session_layer.csv.gz"):
        values = [int(row["activated"]), int(row["eligible"])]
        for key in cohorts(row):
            base = *key, row["horizon"], row["pool"], row["pattern"]
            grouped[*base, "all", "all"] += values
            grouped[*base, "all", row["role"]] += values
            grouped[*base, row["layer"], "all"] += values
    write_rows(root / "reactivation_summary.csv", ("dataset", "cohort", "horizon", "pool", "pattern",
               "layer", "role", "activated", "eligible"), ((*k, *v) for k, v in sorted(grouped.items())))


def summarize_migration(root):
    columns = ("previous_hot", "current_hot", "persistent_hot", "hot_became_cold",
               "cold_became_hot", "new_hot_outside_shared_prompt")
    grouped = defaultdict(lambda: np.zeros(len(columns) + 1, dtype=np.int64))
    for row in read_rows(root / "hotspot_migration.csv.gz"):
        values = [int(row[col]) for col in columns] + [1]
        for key in cohorts(row):
            grouped[*key, "all"] += values
            grouped[*key, row["layer"]] += values
    write_rows(root / "hotspot_summary.csv", ("dataset", "cohort", "layer", *columns,
               "transition_layer_frames"), ((*k, *v) for k, v in sorted(grouped.items())))


def audit_exact(root):
    totals = defaultdict(lambda: defaultdict(int))
    masks = root / "identity-masks"
    masks.mkdir(exist_ok=True)
    for path in sorted((root / "exact").glob("*.npz")):
        desc = json.loads(path.with_suffix(".json").read_text())
        with np.load(path, allow_pickle=False) as raw:
            ids = raw["token_ids"]
            version = raw["identity_first_call"]
            prompt = raw["prompt_length"]
            decode = raw["decode_steps"]
            ps = raw["prompt_shared"]
            fs = raw["materialized_shared"]
            history = raw["eligible_steps"]
            activation = raw["counts"]
            rate = raw["rate"]
            all_mask = ids >= 0
            position = np.arange(ids.shape[1])[None, :]
            shared_mask = position < fs[:, None]
            prompt_shared = position < ps[:, None]
            generated = position >= prompt[:, None]
            fresh = version == np.arange(len(ids))[:, None]
            assert np.array_equal((version >= 0), all_mask)
            assert np.array_equal(all_mask & ~shared_mask, fresh)
            assert np.array_equal(all_mask.sum(axis=-1), prompt + decode)
            assert np.array_equal(version[1:][shared_mask[1:]], version[:-1][shared_mask[1:]])
            assert np.array_equal(ids[1:][shared_mask[1:]], ids[:-1][shared_mask[1:]])
            assert np.array_equal(np.isnan(rate).all(axis=0), history == 0)
            numerator = np.multiply(rate, history, where=history > 0, out=np.zeros_like(rate))
            assert np.allclose(numerator, activation, atol=2e-5, rtol=0)
            predecessor = np.concatenate((np.zeros((1, ids.shape[1]), dtype=bool), all_mask[:-1]))
            failed_prefix = predecessor & all_mask & ~generated & ~shared_mask
            equal_suffix = raw["suffix_equal_token_id"]
            assert not np.any(equal_suffix & ~failed_prefix)
            np.savez_compressed(masks / path.name, exists=all_mask, eligible=history > 0,
                prompt=all_mask & ~generated, generated=all_mask & generated,
                verified_previous_prompt=prompt_shared, verified_previous_generated=shared_mask & ~prompt_shared,
                invalid_aligned_suffix=failed_prefix, invalid_suffix_equal_token_id=equal_suffix,
                fresh_identity=fresh)
            tally = totals[desc["dataset"]]
            for field, value in dict(sessions=1, calls=len(ids), adjacencies=len(ids) - 1,
                    session_layers=len(raw["layer_ids"]), decode_steps=decode.sum(), prompt_sum=prompt.sum(),
                    total_true_history_activations=activation.sum(), initial_input_tokens=prompt[0],
                    prior_prompt_tokens=prompt[:-1].sum(), prior_full_prompt_carried=(ps[1:] == prompt[:-1]).sum(),
                    shared_prompt_tokens=ps.sum(), shared_materialized_tokens=fs.sum(),
                    add_generated_count=(fs - ps).sum(), add_generated_pairs=(fs > ps).sum(),
                    invalid_aligned_suffix=failed_prefix.sum(), suffix_equal_token_id=equal_suffix.sum(),
                    generated_positions=(all_mask & generated).sum(),
                    generated_history_exposure_per_layer=history[generated].sum(),
                    generated_history_activations=activation[:, generated].sum()).items():
                tally[field] += int(value)
    return {dataset: dict(fields) for dataset, fields in totals.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", required=True, type=Path)
    args = parser.parse_args()
    summary = audit_exact(args.root)
    summarize_startup(args.root)
    summarize_patterns(args.root)
    summarize_migration(args.root)
    (args.root / "audit.json").write_text(json.dumps({"datasets": summary, "bootstrap_seed": SEED,
        "bootstrap_resamples": RESAMPLES, "paired_bootstrap_unit": "complete session",
        "summary_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
