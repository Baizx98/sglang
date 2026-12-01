"""Give the eager baseline the same peak GPU budget with direct-placement DMA."""

import argparse
import csv
from itertools import product
from pathlib import Path

from allocate_horizonkv_layer_budget import Option, allocate, transfers
from horizonkv_activation_cache import digest, export, save
from horizonkv_layer_budget import CAPACITIES
from summarize_horizonkv_batch_admission import ELIGIBLE

LENGTH, BATCH, N_LAYER = 131072, 4, 48
UNIFORM = (2048, 4096, 8192)
ISSUES = (512, 2048)
ARENAS = (0, 1, 2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prior", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    data = {}
    for row in csv.DictReader(args.prior.open()):
        if int(row["length"]) != LENGTH or int(row["batch"]) != BATCH or row["policy"] not in ELIGIBLE:
            continue
        key = (row["split"], int(row["layer"]), int(row["issue"]),
               int(row["capacity_per_request"]), row["policy"])
        data[key] = {k: int(row[k]) for k in (
            "requests", "demand_loads", "prefetch_loads", "repeated_h2d")}
    caps = [c for c in CAPACITIES if c >= 2048]
    results, layer_results = [], []
    for issue, uniform in product(ISSUES, UNIFORM):
        def row(split, layer, cap, policy):
            return data[split, layer, issue, cap, policy]

        best = {(layer, c): min(ELIGIBLE, key=lambda p: transfers(row("calibration", layer, c, p)))
                for layer, c in product(range(N_LAYER), caps)}
        curves = [[Option(c, transfers(row("calibration", i, c, best[i, c]))) for c in caps]
                  for i in range(N_LAYER)]
        for arenas in ARENAS:
            budget = uniform * N_LAYER + arenas * issue
            allocation = (uniform,) * N_LAYER if not arenas else allocate(curves, budget)
            used = sum(allocation)
            assert used <= budget
            family = [best[i, c] for i, c in enumerate(allocation)]
            frame = dict(length=LENGTH, batch=BATCH, uniform_rows=uniform, issue=issue,
                         borrowed_arenas=arenas, available_pool_rows=budget,
                         used_pool_rows=used, bytes_per_row=2048)
            results_for_arms = [row("test", i, c, family[i]) for i, c in enumerate(allocation)]
            sums = {k: sum(r[k] for r in results_for_arms) for k in results_for_arms[0]}
            results.append(frame | sums)
            for layer, (cap, policy, stats) in enumerate(zip(allocation, family, results_for_arms, strict=True)):
                layer_results.append(frame | dict(layer=layer, capacity=cap, policy=policy) | stats)
    args.out.mkdir(parents=True, exist_ok=True)
    export(args.out / "eager-rebate.csv", results)
    export(args.out / "eager-rebate-by-layer.csv", layer_results)
    save(args.out / "rebate-manifest.json", dict(
        input_sha256=digest(args.prior), code_sha256=digest(Path(__file__)),
        contract="Eager may convert global P-row scratch arenas to layer-local persistent capacity. "
                 "Both arms still have common transient native-demand storage and use fixed replay inputs. "
                 "Each arena is B*P rows across all 48 layers, not per layer.",
        split="Victim policies and allocation optimized on calibration only and replayed on holdout"))


if __name__ == "__main__":
    main()
