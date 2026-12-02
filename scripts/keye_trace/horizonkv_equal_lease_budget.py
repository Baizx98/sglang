"""Let instant caches use every whole row in the delayed policy's lower bound."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

from horizonkv_activation_cache import digest, export, save
from horizonkv_layer_budget import SEED, jobs, signals
from horizonkv_relevance_admission import reference
from horizonkv_victim_exchange import compile_tools
from summarize_horizonkv_retention import read, ROW_BYTES

BUDGET = {}


def worker(job):
    name, _, _, batch, records, start, stop = job
    rows = []
    for layer, universe, demand, hinted, _, _, _ in signals(records, start, stop):
        for comparison in BUDGET[name]:
            target = comparison["rows_per_layer"]
            options = (("guard-batch", "guard", True), ("guard", "guard", False),
                       ("lfu4", "lfu4", False), ("lru-hit", "hit-lru", False))
            result = {}
            for label, mode, delayed in options:
                _, result[label] = reference(universe, demand, hinted, target, mode, delayed)
            rows.append(dict(unit=name, layer=layer, cap=comparison["capacity_per_request"],
                             **result))
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--paired", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=20)
    cfg = parser.parse_args()
    source, out = cfg.source.resolve(), cfg.out.resolve()
    out.mkdir(exist_ok=True, parents=True)
    compile_tools(out)
    global BUDGET
    BUDGET = defaultdict(list)
    for r in read(cfg.paired):
        if r["split"] == "test":
            resident_rows = r["minimum_physical_bytes"] // ROW_BYTES - r["batch"] * 2048
            BUDGET[r["unit"]].append(r | dict(rows_per_layer=resident_rows // 48,
                                              rounding_rows=resident_rows % 48))
    assert len(BUDGET) == 6
    tasks = [job for job in jobs(source, (4,), False) if job[1] == "test"]
    counts = defaultdict(lambda: defaultdict(int))
    with ProcessPoolExecutor(max_workers=cfg.workers) as pool:
        for records in pool.map(worker, tasks):
            for r in records:
                result = counts[r["unit"], r["cap"]]
                result["layers"] += 1
                for mode in ("guard-batch", "guard", "lfu4", "lru-hit"):
                    result[mode] += r[mode]
    data = []
    for name, limits in BUDGET.items():
        for r in limits:
            exact = counts[name, r["capacity_per_request"]]
            assert exact["layers"] == 48
            actual_bytes = (48 * r["rows_per_layer"] + r["batch"] * 2048) * ROW_BYTES
            assert r["minimum_physical_bytes"] - actual_bytes == r["rounding_rows"] * ROW_BYTES
            data.append({k: r[k] for k in (
                "unit", "length", "batch", "capacity_per_request", "minimum_physical_bytes",
                "rows_per_layer", "rounding_rows", "batch_guard", "next_topm_ideal"
            )} | dict(actual_bytes=actual_bytes) | dict(exact))
    export(out / "equal-retention-budget.csv", data)
    save(out / "manifest.json", dict(
        source=str(source), paired_sha256=digest(cfg.paired), seed=SEED, issue=0,
        code_sha256=digest(Path(__file__)),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        contract="Demand staging allowance is unchanged. Round down by at most 47 physical rows."))
    print(out, flush=True)


if __name__ == "__main__":
    main()
