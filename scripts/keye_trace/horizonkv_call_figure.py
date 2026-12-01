"""Render Figure C from exact Call archive, with binned inputs for every panel."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import MaxNLocator, PercentFormatter
import numpy as np


THEME = LinearSegmentedColormap.from_list(
    "mist-lavender-call", ["#F9FBFD", "#C8D4E9", "#9EAAD1", "#77679E", "#4D386D"])
THEME.set_bad("#E6E6E6")


def setup(project):
    paper = project["paper"]
    plt.rcParams.update({
        "font.family": paper["font_name"], "font.size": paper["tick_pt"], "pdf.fonttype": 42,
        "axes.labelsize": paper["label_pt"], "xtick.labelsize": paper["tick_pt"],
        "ytick.labelsize": paper["tick_pt"], "axes.linewidth": 0.65, "axes.edgecolor": "#40444C",
        "xtick.direction": "in", "ytick.direction": "in", "axes.grid": False,
        "savefig.dpi": project["figure"]["dpi"], "savefig.facecolor": "white",
    })


def summarize(exact, bin_width):
    exposure = exact["eligible_steps"]
    npos = exposure.shape[-1]
    left = np.arange(0, npos, bin_width)
    bin_ends = np.minimum(left + bin_width, npos)
    pool_size = np.add.reduceat(exposure > 0, left, axis=-1, dtype=np.uint16)
    exposures = np.add.reduceat(exposure, left, axis=-1, dtype=np.uint32)
    hits = np.add.reduceat(exact["counts"], left, axis=-1, dtype=np.uint32)
    assert hits.sum() == exact["counts"].sum() and exposures.sum() == exposure.sum()
    return dict(positions_with_exposure=pool_size, eligible_steps=exposures, counts=hits,
                layer_ids=exact["layer_ids"], left=left, right=bin_ends,
                prompt_length=exact["prompt_length"], prompt_shared=exact["prompt_shared"],
                materialized_shared=exact["materialized_shared"], decode_steps=exact["decode_steps"])


def heatmap(ax, panel, binned, layer_idx, kind, count_max):
    ncall = len(binned["decode_steps"])
    y = np.arange(ncall + 1) + 0.5
    x = np.append(binned["left"], binned["right"][-1])
    denominator = binned["positions_with_exposure" if kind == "count" else "eligible_steps"]
    numer = binned["counts"][layer_idx]
    value = np.divide(numer, denominator, out=np.full(numer.shape, np.nan, dtype=np.float32),
                      where=denominator > 0)
    limit = count_max if kind == "count" else 1
    im = ax.pcolormesh(x, y, value, cmap=THEME, vmin=0, vmax=limit, rasterized=True)
    call = np.arange(1, ncall + 1)
    # Separate boundaries preserve the meaning of aligned-prefix vs local suffix.
    ax.stairs(binned["prompt_length"], y, orientation="horizontal", baseline=None,
              color="#62516C", alpha=.75, linewidth=.65, zorder=3)
    if ncall > 1:
        ax.stairs(binned["materialized_shared"][1:], y[1:], orientation="horizontal", baseline=None,
                  color="#76504A", linewidth=.70, linestyle=(0, (2.8, 2.0)), zorder=4)
    ax.set_ylim(y[-1], y[0])
    ax.set_xlim(x[0], x[-1])
    ax.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True, min_n_ticks=2))
    ax.set_yticks(np.unique(np.rint(np.linspace(1, ncall, min(5, ncall))).astype(int)))
    ax.tick_params(length=2.5, width=.55)
    if panel:
        ax.text(.97, .96, panel, ha="right", va="top", transform=ax.transAxes,
                color="#28202F", bbox=dict(facecolor="white", edgecolor="none", alpha=.86, pad=1.5))
    return im


def page(binned, layers, width, count_max):
    nrows = len(layers)
    # Use the two-column paper width for panel and colorbar labels at 9/8 pt.
    fig = plt.figure(figsize=(width, 2.90 if nrows == 1 else 4.75))
    grid = fig.add_gridspec(nrows + 1, 2, height_ratios=[1] * nrows + [.11],
                            left=.082, right=.976, bottom=.19 if nrows == 1 else .125,
                            top=.96, wspace=.15, hspace=.27)
    for row, layer_idx in enumerate(layers):
        for col, kind in enumerate(("count", "rate")):
            ax = fig.add_subplot(grid[row, col])
            im = heatmap(ax, f"L{binned['layer_ids'][layer_idx]}" if col == 0 else "",
                         binned, layer_idx, kind, count_max)
            if col == 0:
                ax.set_ylabel("Call ID")
            else:
                ax.tick_params(labelleft=False)
            if row == nrows - 1:
                cax = fig.add_subplot(grid[-1, col])
                norm = PercentFormatter(1, decimals=0) if kind == "rate" else None
                ticks = np.linspace(0, 1, 5) if kind == "rate" else np.rint(np.linspace(0, count_max, 5))
                bar = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=ticks, format=norm)
                bar.set_label("Activation rate" if kind == "rate" else "Mean activations per token", labelpad=1)
                bar.ax.tick_params(length=2.5, width=.55)
            else:
                ax.tick_params(labelbottom=False)
    # All image panels use the same axis; the caption defines the vertical lines.
    pos_label_y = cax.get_position().y1 + .12 / fig.get_figheight()
    fig.text(.53, pos_label_y, "Token position", ha="center", va="center", fontsize=9)
    return fig


def render(job):
    path, root, profile, bin_width, count_max, example, write_pdf = job
    setup(profile)
    with np.load(path, allow_pickle=False) as raw:
        binned = summarize(raw, bin_width)
    np.savez_compressed(root / "figure-inputs" / path.name, **binned)
    paper_width = profile["paper"]["text_pt"] / 72.27
    if write_pdf:
        pdf = root / "figures" / f"{path.stem}.pdf"
        temporary = pdf.with_suffix(".tmp")
        with PdfPages(temporary) as document:
            for index in range(len(binned["layer_ids"])):
                fig = page(binned, [index], paper_width, count_max)
                document.savefig(fig)
                plt.close(fig)
        temporary.replace(pdf)
    if example:
        indices = [int(np.argwhere(binned["layer_ids"] == layer)[0, 0]) for layer in (1, 47)]
        fig = page(binned, indices, paper_width, count_max)
        for ext in ("pdf", "png"):
            fig.savefig(root / "figures" / f"figure-c-{path.stem}-l1-l47.{ext}")
        plt.close(fig)
    return path.stem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument("--bin-width", type=int, default=32)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--examples-only", action="store_true")
    parser.add_argument("--reuse-pdfs", action="store_true",
                        help="Retain session PDFs already rendered with the same inputs and style.")
    args = parser.parse_args()
    for sub in ("figure-inputs", "figures"):
        (args.root / sub).mkdir(parents=True, exist_ok=True)
    profile = json.loads(args.project.read_text())
    archives = sorted((args.root / "exact").glob("*.npz"))
    shapes = []
    count_max = 0
    for f in archives:
        with np.load(f, allow_pickle=False) as data:
            nsteps = data["decode_steps"]
            highest = int(nsteps.max())
            median = float(np.median(data["prompt_length"]))
        meta = json.loads(f.with_suffix(".json").read_text())
        shapes.append((meta["dataset"], len(nsteps), median, f.stem, meta["session"]))
        count_max = max(count_max, highest)
    examples = {}
    for ds in sorted({r[0] for r in shapes}):
        cohort = sorted(r for r in shapes if r[0] == ds)
        item = cohort[(len(cohort) - 1) // 2]
        examples[ds] = {"archive": item[-2], "session": item[-1], "calls": item[1],
                        "median_prompt_tokens": item[2]}
    items = {obj["archive"] for obj in examples.values()}
    jobs = [(path, args.root, profile, args.bin_width, count_max, path.stem in items,
             not args.examples_only and not (args.reuse_pdfs and
                (args.root / "figures" / f"{path.stem}.pdf").exists())) for path in archives]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, future in enumerate(as_completed([pool.submit(render, j) for j in jobs]), 1):
            print(f"{i}/{len(jobs)} Figure C {future.result()}", flush=True)
    (args.root / "figure-inputs" / "provenance.json").write_text(json.dumps({
        "bin_width_tokens": args.bin_width, "examples": examples, "figure_style": str(args.project),
        "figure_style_sha256": hashlib.sha256(args.project.read_bytes()).hexdigest(),
        "renderer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "matplotlib": matplotlib.__version__, "numpy": np.__version__,
        "call_labels_are_one_based": True, "counts_by_full_recorded_native_decode": True,
        "activity_count_panel": "sum native activation / number of available positions in bin",
        "activation_rate_panel": "sum native activation / sum eligible Decode steps in bin",
        "rate_limits": [0, 1], "count_limits": [0, count_max], "zero_exposure_mask": "#E6E6E6",
        "solid_line": "prompt length", "dashed_line": "exact shared prior materialized-token prefix",
    }, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
