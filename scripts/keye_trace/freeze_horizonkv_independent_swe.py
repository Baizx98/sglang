"""Freeze a consecutive SWE-bench cohort disjoint from the main arena study."""

import argparse
from collections import defaultdict
import json
from pathlib import Path

from capture_kv_row_workloads import hash_ids
from horizonkv_activation_cache import digest, jsonl, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--main-requests", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    cfg = parser.parse_args()

    previous = {r["session"] for r in jsonl(cfg.main_requests)}
    sessions = defaultdict(list)
    for row in jsonl(cfg.source):
        if row["split"] in ("development", "pilot"):
            sessions[row["session_id"]].append(row)
    assert len(sessions) == 6 and not previous.intersection(sessions)
    frozen = []
    for session, rows in sorted(sessions.items()):
        ordered = sorted(rows, key=lambda r: r["turn"])
        windows = []
        for start in range(len(ordered) - 3):
            window = ordered[start:start + 4]
            if (all(3072 <= row["prompt_tokens"] <= 22464 for row in window) and all(
                    b["turn"] == a["turn"] + 1 for a, b in zip(window, window[1:]))):
                windows.append(window)
        if not windows:
            raise ValueError(f"No four consecutive compatible calls in {session}")
        for row in windows[len(windows) // 2]:
            assert row["prompt_tokens"] == len(row["input_ids"])
            frozen.append(dict(
                dataset=row["dataset"], split="test", origin_split=row["split"], session=session,
                turn=row["turn"], source_rid=row["rid"], input_ids=row["input_ids"],
                input_sha256=hash_ids(row["input_ids"]), prompt_tokens=row["prompt_tokens"],
            ))
    assert len({r["input_sha256"] for r in frozen}) == 24
    cfg.out.mkdir(parents=True, exist_ok=True)
    path = cfg.out / "requests.jsonl"
    with path.open("x") as stream:
        for row in frozen:
            stream.write(json.dumps(row, separators=(",", ":")) + "\n")
    save(cfg.out / "selection.json", dict(
        source_digest=digest(cfg.source), main_requests_digest=digest(cfg.main_requests),
        requests_digest=digest(path), sessions=len(sessions), shared_sessions=0,
        rows=[{k: v for k, v in row.items() if k != "input_ids"} for row in frozen],
        method="Middle consecutive valid window from the original pilot and development sessions.",
    ))


if __name__ == "__main__":
    main()
