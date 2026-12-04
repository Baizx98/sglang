"""Measure per-layer prompt activation from a real physical Keye trace."""

import argparse
from collections import Counter, defaultdict, deque
import hashlib
import json
from pathlib import Path
import subprocess

import numpy as np

from horizonkv_activation_cache import digest, export, jsonl, labels, prefix_length, save
from horizonkv_live_physical_replay import decode_rows, key


LAGS = (1, 4, 16)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--probe", type=Path, required=True)
    p.add_argument("--frozen", type=Path, required=True)
    p.add_argument("--segments", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    cfg = p.parse_args()
    frozen = json.loads(cfg.frozen.read_text())
    archived = {row["rid"]: row for row in jsonl(cfg.segments)}
    rows, groups, codes, expected_steps = {}, {}, {}, {}
    for call in frozen["waves"][0]:
        row = archived[call["source_rid"]]
        raw = json.dumps(row["input_ids"], separators=(",", ":")).encode()
        assert hashlib.sha256(raw).hexdigest() == call["sha256"]
        n = call["prompt_tokens"]
        assert len(row["input_ids"]) == n
        steps = call["decode_steps"]
        row["steps"] = steps + 1
        memberships = np.full(n + steps, -1, dtype=np.int32)
        for tag, spans in labels(row).items():
            code = codes.setdefault(tag, len(codes))
            for span in spans:
                assert (memberships[span] == -1).all()
                memberships[span] = code
        assert (memberships >= 0).all()
        rid = call["rid"]
        groups[rid] = memberships
        rows[rid] = row
        expected_steps[rid] = steps
    kinds = {code: tag for tag, code in codes.items()}
    counts, overlap, turn_overlap = (defaultdict(Counter) for _ in range(3))
    pending = {}
    hist = defaultdict(lambda: deque(maxlen=max(LAGS)))
    previous_turn = {}
    per_turn = {}
    round_prefix = defaultdict(Counter)
    lower_layer = {}
    decoded = Counter()
    last_layer = -1
    frames = 0
    with cfg.probe.open() as source:
        for line in source:
            event = json.loads(line)
            kind = event["kind"]
            if kind not in ("physical_prefetch", "physical_batch"):
                continue
            layer = event["layer_id"]
            last_layer = max(last_layer, layer)
            positions = decode_rows(event, "positions")
            if kind == "physical_prefetch":
                assert layer not in pending
                pending[layer] = positions
                continue
            pred = pending.pop(layer) if layer in pending else None
            assert (pred is None) == (layer == 0)
            frames += 1
            for i, (rid, step) in enumerate(key(event)):
                assert decoded[layer, rid] == step
                decoded[layer, rid] += 1
                row = rows[rid]
                tags = groups[rid]
                context = event["context_tokens"][i]
                assert context == row["prompt_tokens"] + step + 1
                assert (positions[i] < context).all()
                true = np.unique(positions[i][(positions[i] >= 0) & (positions[i] < context - 1)])
                predicted = None if pred is None else np.unique(pred[i][pred[i] >= 0])
                if predicted is not None:
                    assert (predicted < context - 1).all()
                    assert len(predicted) == len(pred[i]) == 512
                opportunity = np.bincount(tags[:context - 1], minlength=len(codes))
                for name, indices in (("topk", true), ("topm-issued", predicted)):
                    if indices is None:
                        continue
                    site = counts[layer, row["turn"], name]
                    touched = np.bincount(tags[indices], minlength=len(codes))
                    site.update({("eligible", j): int(v) for j, v in enumerate(opportunity)})
                    site.update({("selected", j): int(v) for j, v in enumerate(touched)})
                if predicted is not None:
                    stats = overlap[layer, "same-step-issued-vs-truth"]
                    stats.update(numerator=len(np.intersect1d(true, predicted, assume_unique=True)),
                                 denominator=len(predicted))
                if layer:
                    previous_layer, previous_step, previous_true = lower_layer[rid]
                    assert (previous_layer, previous_step) == (layer - 1, step)
                    overlap[layer, "topk-previous-layer"].update(
                        numerator=len(np.intersect1d(true, previous_true, assume_unique=True)),
                        denominator=len(true))
                lower_layer[rid] = layer, step, true
                history = hist[layer, rid]
                for lag in LAGS:
                    if len(history) >= lag:
                        old_true, old_confirmed, old_nonissued = history[-lag]
                        overlap[layer, f"topk-step-lag-{lag}"].update(
                            numerator=len(np.intersect1d(true, old_true, assume_unique=True)),
                            denominator=len(true))
                        if old_confirmed is not None:
                            for name, sample in (("issued", old_confirmed), ("nonissued", old_nonissued)):
                                overlap[layer, f"consumed-{name}-reused-lag-{lag}"].update(
                                    numerator=len(np.intersect1d(true, sample, assume_unique=True)),
                                    denominator=len(sample))
                confirmed = nonissued = None
                if predicted is not None:
                    confirmed = np.intersect1d(true, predicted, assume_unique=True)
                    nonissued = np.setdiff1d(true, predicted, assume_unique=True)
                history.append((true, confirmed, nonissued))
                owner = int(rid.split("__")[1])
                owner_key = layer, owner
                if step == 0:
                    prior = previous_turn.get(owner_key)
                    if prior is not None:
                        n = prefix_length(rows[prior]["input_ids"], row["input_ids"])
                        shared = true[true < n]
                        old_mask = per_turn.pop((layer, prior))
                        reused = shared[old_mask[shared]]
                        overlap[layer, "first-step-prefix-from-prior-turn"].update(
                            numerator=len(reused), denominator=len(shared))
                        round_prefix[layer, row["turn"]].update(
                            prefix_positions=n, prior_selected=int(old_mask[:n].sum()),
                            current_selected=len(true), current_in_prefix=len(shared),
                            current_reused=len(reused))
                        eligible_by_kind = np.bincount(tags[shared], minlength=len(codes))
                        reused_by_kind = np.bincount(tags[reused], minlength=len(codes))
                        for j in np.flatnonzero(eligible_by_kind):
                            turn_overlap[layer, row["turn"], kinds[j][0], kinds[j][1]].update(
                                numerator=int(reused_by_kind[j]),
                                denominator=int(eligible_by_kind[j]))
                    previous_turn[owner_key] = rid
                    per_turn[layer, rid] = np.zeros(len(tags), dtype=bool)
                per_turn[layer, rid][true] = True

    assert not pending
    assert len(decoded) == (last_layer + 1) * len(rows)
    assert all(steps == expected_steps[rid] for (_, rid), steps in decoded.items())
    cfg.out.mkdir(parents=True, exist_ok=True)
    report = [dict(layer=layer, turn=turn, access=access, role=kinds[j][0],
                   segment_age=kinds[j][1], eligible=count["eligible",j],
                   selected=count["selected",j])
              for (layer, turn, access),count in sorted(counts.items())
              for j in kinds if count["eligible",j]]
    export(cfg.out/"activation.csv", report)
    export(cfg.out/"overlap.csv", [dict(layer=layer, comparison=kind,
        numerator=value["numerator"], denominator=value["denominator"])
        for (layer,kind),value in sorted(overlap.items())])
    export(cfg.out/"turn-overlap.csv", [
        dict(layer=layer, turn=turn, role=role, segment_age=age, **value)
        for (layer, turn, role, age), value in sorted(turn_overlap.items())
    ])
    export(cfg.out/"turn-prefix.csv", [
        dict(layer=layer, turn=turn, **value)
        for (layer, turn), value in sorted(round_prefix.items())
    ])
    save(cfg.out/"manifest.json", dict(layer_frames=frames, matched_inputs=len(rows),
        probe_digest=digest(cfg.probe), frozen_digest=digest(cfg.frozen),
        source_segments_digest=digest(cfg.segments), script_digest=digest(Path(__file__)),
        source_commit=subprocess.check_output(["git","rev-parse","HEAD"],text=True).strip(),
        overlap_contract="Logical token positions only; turn matches are restricted to the exact common token prefix."))


if __name__ == "__main__":
    main()
