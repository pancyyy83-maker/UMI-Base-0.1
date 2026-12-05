"""Render the round-one figure from finished run, language and structure score files."""

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator, PercentFormatter, ScalarFormatter
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
MODELS = {
    "gpt": ("GPT", "#2b6093", "o", "-"),
    "candidate": ("Content-write slots", "#b44c29", "D", "--"),
    "ablation": ("Position-write slots", "#167568", "^", "-."),
}
QUADRANTS = (
    ("familiar_name_familiar_syntax", "Familiar names\nFamiliar syntax"),
    ("new_name_familiar_syntax", "New names\nFamiliar syntax"),
    ("familiar_name_new_syntax", "Familiar names\nNew syntax"),
    ("new_name_new_syntax", "New names\nNew syntax"),
)
BLOCK = 16


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@dataclass
class PlotData:
    seeds: list
    validation_tokens: np.ndarray
    training_tokens: np.ndarray
    validation: dict
    training: dict
    test: dict
    quadrants: dict
    denominators: dict
    test_chapters: int


def numeric_matrix(rows, key):
    values = np.asarray(rows, dtype=float)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError(f"Missing or nonfinite observations for {key}")
    return values


def read_runs(root):
    settings = read_json(root / "configs/round1.json")
    seeds = settings["seeds"]
    if len(seeds) != 3 or len(set(seeds)) != 3:
        raise ValueError("Expected the three distinct registered training seeds")
    validation, training, test = {}, {}, {}
    quadrants = {metric: {} for metric in ("structure", "pair_both")}
    denominators = {metric: {} for metric in quadrants}
    val_grid, train_grid, chapter_count, common_budget = None, None, None, None
    for kind in MODELS:
        val_rows, train_rows, test_rows = [], [], []
        structural_rows = {metric: [] for metric in quadrants}
        for seed in seeds:
            held_out = []
            for budget, fraction in (("half", 0.5), ("full", 1.0)):
                tag = f"{kind}-{budget}-s{seed}"
                run = read_json(root / "Experiments/runs" / tag / "summary.json")
                evaluation = root / "Experiments/evaluation" / tag
                language = read_json(evaluation / "language.json")
                if (run["id"], run["kind"], run["seed"], run["fraction"]) != (tag, kind, seed, fraction):
                    raise ValueError(f"Mismatched training identity in {tag}")
                if language["run"] != tag or language["weights_sha256"] != run["weights_sha256"]:
                    raise ValueError(f"Language score uses different weights in {tag}")
                if common_budget is None:
                    common_budget = run["tokens"]
                    chapter_count = language["test_chapters"]
                if run["tokens"] != common_budget or language["test_chapters"] != chapter_count:
                    raise ValueError("Comparisons must use matched token counts and natural test chapters")
                held_out.append(language["natural_test"]["nll"])
                if budget == "half":
                    continue

                with (root / "Logs" / f"{tag}.jsonl").open(encoding="utf-8") as log:
                    steps = [json.loads(line) for line in log if line.strip()]
                length = run["steps"]
                if len(steps) != length or any(row["step"] != n for n, row in enumerate(steps, 1)):
                    raise ValueError(f"Incomplete loss history in {tag}")
                tokens = np.asarray([s["tokens_seen"] for s in steps], dtype=np.int64)
                if tokens[-1] != common_budget or np.any(np.diff(tokens, prepend=0) <= 0):
                    raise ValueError(f"Unexpected training-token history in {tag}")
                checkpoints = run["validation"]
                if not checkpoints or checkpoints[0]["step"] != 0 or checkpoints[-1]["step"] != length:
                    raise ValueError(f"Incomplete validation checkpoints in {tag}")
                check_steps = np.asarray([row["step"] for row in checkpoints], dtype=int)
                if np.any(np.diff(check_steps) <= 0):
                    raise ValueError(f"Nonmonotone validation steps in {tag}")
                val_tokens = np.r_[0, tokens][check_steps]
                loss = np.asarray([row["loss"] for row in steps], dtype=float)
                starts = np.arange(0, length, BLOCK)
                ends = np.minimum(starts + BLOCK, length)
                plot_tokens = tokens[ends - 1]
                if val_grid is None:
                    val_grid, train_grid = val_tokens, plot_tokens
                elif not np.array_equal(val_grid, val_tokens) or not np.array_equal(train_grid, plot_tokens):
                    raise ValueError(f"Unequal validation or training-block coordinates in {tag}")
                train_rows.append([np.mean(loss[lo:hi]) for lo, hi in zip(starts, ends)])
                val_rows.append([row["natural"]["nll"] for row in checkpoints])

                cells = read_json(evaluation / "summary.json")["by_quadrant"]
                if set(cells) != {key for key, _ in QUADRANTS}:
                    raise ValueError(f"Incomplete quadrant panel in {tag}")
                for metric in quadrants:
                    values = []
                    for key, _ in QUADRANTS:
                        entry = cells[key][metric]
                        count, correct, value = entry["total"], entry["correct"], entry["accuracy"]
                        if count <= 0 or not 0 <= correct <= count or abs(value - correct / count) > 1e-10:
                            raise ValueError(f"Invalid {metric} in {tag}, {key}")
                        if denominators[metric].setdefault(key, count) != count:
                            raise ValueError("Quadrant denominator changed between models or seeds")
                        values.append(value)
                    structural_rows[metric].append(values)
            test_rows.append(held_out)
        validation[kind] = numeric_matrix(val_rows, "natural validation NLL")
        training[kind] = numeric_matrix(train_rows, "mixed training NLL")
        test[kind] = numeric_matrix(test_rows, "natural test NLL")
        for metric in quadrants:
            quadrants[metric][kind] = numeric_matrix(structural_rows[metric], metric)
    return PlotData(seeds, val_grid, train_grid, validation, training, test,
                    quadrants, denominators, chapter_count)


def limits(tensors, minimum_pad):
    lo = min(float(v.min()) for v in tensors)
    hi = max(float(v.max()) for v in tensors)
    pad = max(minimum_pad, 0.1 * (hi - lo))
    return max(0.0, lo - pad), hi + pad


def heading(ax, letter, title, subtitle):
    ax.text(0, 1.165, f"{letter}   {title}", transform=ax.transAxes, fontweight="bold", fontsize=12.7)
    ax.text(0, 1.055, subtitle, transform=ax.transAxes, fontsize=9.3, color="#4e5961")


def draw_curve(ax, x, series):
    for name, (_, color, marker, style) in MODELS.items():
        vals = series[name]
        ax.fill_between(x, vals.min(axis=0), vals.max(axis=0), color=color, alpha=0.15, linewidth=0)
        ax.plot(x, vals.mean(axis=0), color=color, linestyle=style, linewidth=1.9,
                marker=marker, markersize=3.8, markerfacecolor="white", markeredgewidth=1.2)
    ax.set_xlabel("Training tokens seen (millions)")
    ax.set_ylabel("NLL (nats / token)")
    ax.xaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    ax.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))


def draw_point_range(ax, x, series, *, percent=False, connect=False):
    factor = 100.0 if percent else 1.0
    for index, (name, (_, color, marker, _)) in enumerate(MODELS.items()):
        vals = series[name] * factor
        avg = vals.mean(axis=0)
        spread = np.vstack((avg - vals.min(axis=0), vals.max(axis=0) - avg)).clip(min=0)
        positions = x + (index - 1) * (0.135 if percent else 0.055)
        ax.errorbar(positions, avg, yerr=spread, fmt=marker, color=color, linewidth=1.5,
                    elinewidth=1.5, capsize=3.3, markersize=5.8, markerfacecolor="white",
                    markeredgewidth=1.5, zorder=3, linestyle="-" if connect else "none")


def draw(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10.1,
        "axes.labelcolor": "#263542", "text.color": "#17232d", "axes.edgecolor": "#9ba5aa",
        "xtick.color": "#45515a", "ytick.color": "#45515a", "axes.spines.top": False,
        "axes.spines.right": False, "axes.linewidth": 0.65, "savefig.facecolor": "white",
    })
    fig = plt.figure(figsize=(14.8, 8.8), facecolor="white")
    grid = fig.add_gridspec(2, 1, left=.068, right=.977, bottom=.14, top=.787,
                            height_ratios=[1, 1], hspace=.95)
    upper = grid[0].subgridspec(1, 3, wspace=.35)
    lower = grid[1].subgridspec(1, 2, wspace=.23)
    axes = [fig.add_subplot(upper[i]) for i in range(3)] + [fig.add_subplot(lower[i]) for i in range(2)]
    for ax in axes:
        ax.set_axisbelow(True)
        ax.grid(axis="y", color="#dae0e4", linewidth=.7)
        ax.tick_params(length=3.5, width=.6, pad=4, labelsize=9.1)

    fig.text(.067, .958, "UMI-Base 0.1  /  Round 1", weight="bold", fontsize=19.5)
    fig.text(.067, .910, "Language modeling and structural generalization", fontsize=13.2)
    handles = [Line2D([0], [0], color=color, linestyle=style, marker=marker,
                      markerfacecolor="white", markeredgewidth=1.4, markersize=6, linewidth=1.8, label=label)
               for label, color, marker, style in MODELS.values()]
    fig.legend(handles=handles, loc="upper right", bbox_to_anchor=(.985, .975), ncol=3,
               columnspacing=1.5, handlelength=2.1, frameon=False, fontsize=10)
    fig.text(.976, .910, f"Mean of {len(data.seeds)} seeds. Bands and whiskers show the seed min–max.",
             ha="right", fontsize=9.9, color="#465460")

    val, train, held, structure, pairs = axes
    heading(val, "A", "Natural validation", "Full corpus · held-out book chapters")
    heading(train, "B", "Training loss", f"Natural + controlled text · full corpus · {BLOCK}-update means")
    heading(held, "C", "Natural test", f"{data.test_chapters} held-out book chapters · matched token budget")
    draw_curve(val, data.validation_tokens / 1e6, data.validation)
    draw_curve(train, data.training_tokens / 1e6, data.training)
    joint_ylim = limits([*data.validation.values(), *data.training.values()], 0.08)
    for ax in (val, train):
        ax.set_ylim(joint_ylim)
        ax.set_xlim(-.025 * data.validation_tokens[-1] / 1e6, 1.025 * data.validation_tokens[-1] / 1e6)

    draw_point_range(held, np.arange(2, dtype=float), data.test, connect=True)
    held.set_xlim(-.26, 1.26)
    held.set_xticks([0, 1], ["Half corpus", "Full corpus"])
    held.set_ylabel("NLL (nats / token)")
    held.set_xlabel("Available training records")
    held.set_ylim(limits(data.test.values(), .045))
    held.yaxis.set_major_locator(MaxNLocator(nbins=5, min_n_ticks=3))
    held.yaxis.set_major_formatter(ScalarFormatter(useOffset=False))

    highest = 100 * max(v.max() for panel in data.quadrants.values() for v in panel.values())
    bounds = [(5, 1), (10, 2), (15, 5), (20, 5), (30, 10), (50, 10), (75, 25), (100, 25)]
    top, spacing = next((ceiling, tick) for ceiling, tick in bounds if ceiling >= highest)
    for ax, metric, letter, title, unit in (
        (structure, "structure", "D", "Complete event structure", "worlds"),
        (pairs, "pair_both", "E", "Both counterfactual answers correct", "pairs"),
    ):
        denominators = [data.denominators[metric][q] for q, _ in QUADRANTS]
        labels = [label for _, label in QUADRANTS]
        if len(set(denominators)) == 1:
            detail = f"{denominators[0]} {unit} per quadrant"
        else:
            detail = f"denominators in {unit} below each quadrant"
            labels = [f"{label}\n(n={n})" for label, n in zip(labels, denominators)]
        heading(ax, letter, title, f"Full corpus · {detail}")
        draw_point_range(ax, np.arange(len(QUADRANTS), dtype=float), data.quadrants[metric], percent=True)
        ax.set_xlim(-.44, len(QUADRANTS) - .56)
        ax.set_ylim(-.033 * top, 1.033 * top)
        ax.set_yticks(np.arange(0, top + .5 * spacing, spacing))
        ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
        ax.set_xticks(np.arange(len(QUADRANTS)), labels)
        ax.set_ylabel("Accuracy")
    if all(np.all(v == 0) for v in data.quadrants["structure"].values()):
        structure.text(.045, .74, "No model recovered a complete structure in any quadrant at any seed.",
                       transform=structure.transAxes, fontsize=10.0, color="#465460")
    fig.text(.067, .042,
             f"Natural NLL is token-weighted within each seed. Accuracy panels share a 0–{top}% scale. "
             "A counterfactual pair is correct only when both answers match.",
             fontsize=9.6, color="#465460")
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    figure = draw(read_runs(args.project))
    output = args.output or args.project / "Reports/round1-results.png"
    output.parent.mkdir(exist_ok=True, parents=True)
    try:
        figure.savefig(output, format="png", dpi=185)
    finally:
        plt.close(figure)
    print(output)


if __name__ == "__main__":
    main()
