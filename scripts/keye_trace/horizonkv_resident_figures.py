"""Render resident-only spatiotemporal reuse figures with the project theme."""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np


LAYERS = (1, 12, 24, 47)


def select(source, args):
    with source.open(newline="") as handle:
        rows = [r for r in csv.DictReader(handle)
                if r["dataset"] == args.dataset and r["split"] == args.split
                and int(r["length"]) == args.length and int(r["batch"]) == args.batch
                and int(r["capacity"]) == args.capacity and int(r["prefetch"]) == args.prefetch
                and r["phase"] == args.phase and int(r["horizon"]) == args.horizon]
    if not rows:
        raise ValueError("No figure data for the requested panel")
    return rows


def save(fig, root, name, mode):
    fig.savefig(root / f"{name}.pdf", backend="pgf" if mode == "pgf" else None)
    fig.savefig(root / f"{name}.png", dpi=300)
    plt.close(fig)


def draw_shapes(rows, root, config, mode, encoding, width):
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(width, 2.25), layout="constrained")
    panels = (
        ("run", "Consecutive activation (steps)", (0, 2, 4, 6, 8), ("0", "2", "4", "6", "8+")),
        ("cool", "Consecutive cooling (steps)", (0, 4, 8, 12, 16, 19),
         ("0", "4", "8", "12", "16+", "Never")),
    )
    for index, (ax, (kind, label, ticks, tick_labels)) in enumerate(zip(axes, panels, strict=True)):
        for li, layer in enumerate(LAYERS):
            name = f"Layer {layer}"
            config["series"][name] = {"index": li, "weight": "normal"}
            style = encoding(name, config)
            curve = sorted((int(r["x"]), int(r["reused"]) / int(r["eligible"]))
                           for r in rows if r["kind"] == kind and int(r["layer"]) == layer
                           and int(r["eligible"]) > 0)
            ordered = [(x, y) for x, y in curve if x < 17]
            if not ordered:
                continue
            xvals, yvals = zip(*ordered)
            ax.plot(xvals, yvals, color=style["line"], label=name, marker=style["marker"],
                    linestyle=style["linestyle"])
            never = [y for x, y in curve if x == 17]
            if never:
                ax.plot(19, never[0], color=style["line"], marker=style["marker"])
        ax.set(ylim=(0, 1), xlim=(-.4, ticks[-1] + .6),
               xlabel=f"({chr(97 + index)}) {label}", xticks=ticks, xticklabels=tick_labels)
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    axes[0].set_ylabel("Future reuse probability")
    axes[1].legend(loc="upper right", ncols=2, handlelength=1.45, columnspacing=.75)
    save(fig, root, "figure_a_resident_streak", mode)


def compact_count(n):
    if n < 1000:
        return str(n)
    if n < 10000:
        return f"{n / 1000:.1f}k"
    return f"{n / 1000:.0f}k"


def draw_joint(rows, root, palette, mode, width):
    fig, axes = plt.subplots(2, 2, sharex=True, sharey=True,
                             figsize=(width, 4), layout="constrained")
    cmap = palette["sequential_cmap"].copy().with_extremes(bad="#eeeeee")
    axis = None
    for i, ((layer, kind), ax) in enumerate(zip(
            ((12, "joint"), (47, "joint"), (12, "prev"), (47, "prev")), axes.flat, strict=True)):
        counts = np.zeros((5, 5), dtype=np.int64)
        hits = np.zeros((5, 5), dtype=np.int64)
        for row in rows:
            if row["kind"] == kind and int(row["layer"]) == layer:
                x, y = int(row["x"]), int(row["y"])
                counts[y, x] += int(row["eligible"])
                hits[y, x] += int(row["reused"])
        probability = np.divide(hits, counts, where=counts > 0, out=np.full((5, 5), np.nan))
        axis = ax.imshow(probability, cmap=cmap, vmin=0, vmax=1, origin="lower", aspect="auto")
        for y, x in zip(*np.nonzero(counts)):
            text_color = "#ffffff" if probability[y, x] >= .83 else "#333333"
            ax.text(x, y, compact_count(counts[y, x]), ha="center", va="center", color=text_color)
        timing = "same step" if kind == "joint" else "previous step"
        ax.set(xticks=range(5), yticks=range(5),
               xlabel=f"({chr(97 + i)}) Layer {layer}, {timing}")
    fig.supxlabel("True activations in target layer during past 4 steps")
    fig.supylabel("True activations in 4 completed prior layers")
    colorbar = fig.colorbar(axis, ax=list(axes.flat), ticks=(0, .25, .5, .75, 1), shrink=.91)
    colorbar.ax.yaxis.set_major_formatter(PercentFormatter(1))
    colorbar.set_label("Future reuse probability")
    save(fig, root, "figure_b_resident_step_layer", mode)


def sha(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--skill-dir", type=Path, required=True)
    parser.add_argument("--dataset", default="RULER")
    parser.add_argument("--split", default="test")
    parser.add_argument("--length", type=int, default=131072)
    parser.add_argument("--batch", type=int, default=4)
    parser.add_argument("--capacity", type=int, default=4096)
    parser.add_argument("--prefetch", type=int, default=512)
    parser.add_argument("--horizon", type=int, default=4)
    parser.add_argument("--phase", choices=("prefetch", "demand"), default="prefetch")
    args = parser.parse_args()

    sys.path.insert(0, str(args.skill_dir / "scripts"))
    from project import load
    from render import rc_settings
    from themes import encoding, theme

    rows = select(args.input, args)
    config = load(args.project)
    settings, notices, mode = rc_settings(config)
    width = config["paper"]["text_pt"] / 72.27
    args.out.mkdir(parents=True, exist_ok=True)
    with plt.rc_context(settings):
        draw_shapes(rows, args.out, config, mode, encoding, width)
        draw_joint(rows, args.out, theme(config["theme"]), mode, width)
    fields = {name: getattr(args, name) for name in ("dataset", "split", "length", "batch",
              "capacity", "prefetch", "horizon", "phase")}
    paths = (args.input, args.project, Path(__file__))
    source = dict(panel=fields, font_mode=mode, notes=notices,
                  hashes={str(p.resolve()): sha(p) for p in paths})
    (args.out / "provenance.json").write_text(json.dumps(source, indent=2) + "\n")


if __name__ == "__main__":
    main()
