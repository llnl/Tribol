#!/usr/bin/env python3
# Copyright (c) Lawrence Livermore National Security, LLC and
# other Tribol Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (MIT)

"""Generate scaling plots from the parallel algebra benchmark CSV."""

import argparse
import csv
import math
import sys
from collections import defaultdict
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")  # Support plotting on compute nodes without a display.
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.ticker import EngFormatter, MaxNLocator, NullFormatter, ScalarFormatter
except ImportError as error:
    raise ImportError("Plotting requires Matplotlib. Install it with python3 -m pip install matplotlib.") from error


def series(rows, axis):
    """Group points with a common MPI rank count or problem size."""
    groups = defaultdict(list)
    for row in rows:
        key = int(row["ranks"]) if axis == "dofs" else float(row["base_scale"])
        groups[key].append(row)
    x_field = "primary_dofs" if axis == "dofs" else "ranks"
    for key, points in sorted(groups.items()):
        points.sort(key=lambda row: int(row[x_field]))
        x = [int(row[x_field]) for row in points]
        if axis == "dofs":
            label = f"{key} MPI rank{'s' if key != 1 else ''}"
        elif points[0]["scaling"] == "weak":
            label = f"{int(points[0]['primary_dofs']) / x[0]:,.0f} primary DOFs/rank"
        else:
            label = f"{int(points[0]['primary_dofs']):,} primary DOFs"
        yield label, x, points


def format_axis(ax, axis, rows):
    """Use actual global DOF counts or MPI rank counts on a logarithmic axis."""
    x_field = "primary_dofs" if axis == "dofs" else "ranks"
    ticks = sorted({int(row[x_field]) for row in rows})
    # Label measured sizes and limit the tick count to keep each panel readable.
    if len(ticks) > 6:
        ticks = [ticks[round(i * (len(ticks) - 1) / 5)] for i in range(6)]
    if axis == "dofs":
        ax.set_xscale("log")
        ax.set_xlabel("Global primary DOFs")
        ax.xaxis.set_major_formatter(EngFormatter(sep=""))
    else:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("MPI ranks")
        ax.xaxis.set_major_formatter(ScalarFormatter())
    ax.set_xticks(ticks)
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.grid(True, which="major", alpha=0.25)
    ax.set_axisbelow(True)


def errorbar(ax, x, values, lower, upper, color, style="-"):
    """Show the median and range of independent launch medians."""
    bounds = [[v - lo for v, lo in zip(values, lower)], [hi - v for v, hi in zip(values, upper)]]
    ax.errorbar(x, values, yerr=bounds, color=color, linestyle=style, marker="o", markersize=4, capsize=3)


def figure_title(row, name, axis):
    suite = row["suite"].capitalize()
    study = "Weak scaling" if row["scaling"] == "weak" else ("Strong scaling" if axis == "ranks" else "Size sweep")
    return f"{suite} · {name}\n{row['hardware']}  |  {row['memory_space']} memory  |  {study}"


def save_figure(fig, path):
    """Save a PNG without overwriting existing results."""
    try:
        with path.open("xb") as stream:
            fig.savefig(stream, format="png", dpi=160, bbox_inches="tight", facecolor="white")
    finally:
        plt.close(fig)


def plot_operation(rows, axis, directory):
    """Compare time, throughput and speedup for both implementations."""
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.2))
    handles = []
    for i, (label, x, points) in enumerate(series(rows, axis)):
        color = plt.get_cmap("tab10")(i % 10)
        handles.append(Line2D([], [], color=color, marker="o", label=label))
        dofs = [int(row["primary_dofs"]) for row in points]
        for name, style in (("explicit_us", "--"), ("expression_us", "-")):
            times = [float(row[name]) for row in points]
            low = [float(row[name + "_min"]) for row in points]
            high = [float(row[name + "_max"]) for row in points]
            errorbar(axes[0], x, [t / 1000 for t in times], [t / 1000 for t in low],
                     [t / 1000 for t in high], color, style)
            # DOFs per microsecond are numerically equal to millions of DOFs per second.
            errorbar(axes[1], x, [n / t for n, t in zip(dofs, times)], [n / t for n, t in zip(dofs, high)],
                     [n / t for n, t in zip(dofs, low)], color, style)
        errorbar(axes[2], x, [float(row["median_ratio"]) for row in points],
                 [float(row["min_ratio"]) for row in points], [float(row["max_ratio"]) for row in points], color)
    for ax, ylabel in zip(axes, ("Time per call (ms)", "Million primary DOFs/s", "Speedup (explicit / expression)")):
        format_axis(ax, axis, rows)
        ax.set_yscale("log")
        ax.set_ylabel(ylabel)
    axes[2].axhline(1.0, color="0.5", linestyle=":", linewidth=1)
    handles.extend([Line2D([], [], linestyle="--", color="0.25", label="Explicit"),
                    Line2D([], [], linestyle="-", color="0.25", label="Expression")])
    operation = rows[0]["operation"]
    fig.suptitle(figure_title(rows[0], operation.replace("_", " "), axis), fontsize=13)
    fig.legend(handles=handles, loc="lower center", ncol=min(4, len(handles)), frameon=False)
    fig.subplots_adjust(bottom=0.25, top=0.78, left=0.075, right=0.98, wspace=0.35)
    save_figure(fig, directory / f"{rows[0]['suite']}_{operation}_{axis}.png")


def plot_break_even(rows, axis, directory):
    """Estimate assembly amortization using separate assembly and cached application measurements."""
    suite_name = rows[0]["suite"]
    assembly_name, reuse_name = (("rap", "reuse_assembled") if suite_name == "uniform" else
                                 ("weighted_rap", "reuse_assembled_weighted_gram"))
    assembly_times = {(int(row["ranks"]), float(row["base_scale"])): float(row["expression_us"])
                      for row in rows if row["operation"] == assembly_name}
    reuse = [row for row in rows if row["operation"] == reuse_name and
             (int(row["ranks"]), float(row["base_scale"])) in assembly_times]
    if not reuse:
        return
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    finite_counts = []
    has_no_crossing = False
    groups = list(series(reuse, axis))
    for i, (label, x, points) in enumerate(groups):
        color = plt.get_cmap("tab10")(i % 10)
        applications = []
        for row in points:
            saved = float(row["expression_us"]) - float(row["explicit_us"])
            assembly = assembly_times[(int(row["ranks"]), float(row["base_scale"]))]
            applications.append(max(1, math.ceil(assembly / saved)) if saved > 0 else math.nan)
        ax.plot(x, applications, color=color, marker="o", label=label)
        no_crossing = [size for size, count in zip(x, applications) if math.isnan(count)]
        if no_crossing:
            # Stagger the crosses so different rank counts or sizes remain visible at the same x value.
            height = 0.94 - 0.12 * i / max(1, len(groups) - 1)
            ax.plot(no_crossing, [height] * len(no_crossing), transform=ax.get_xaxis_transform(),
                    color=color, marker="x", linestyle="none")
            has_no_crossing = True
        finite_counts.extend(count for count in applications if math.isfinite(count))
    format_axis(ax, axis, reuse)
    # Integer ticks are more useful for the common case of a small break-even count.
    if finite_counts:
        largest = max(finite_counts)
        if largest > 100:
            ax.set_yscale("log")
            ax.set_ylim(0.9, largest * 1.5)
        else:
            ax.set_ylim(0, largest * 1.2)
            ax.yaxis.set_major_locator(MaxNLocator(integer=True))
    ax.set_ylabel("Applications to break even")
    handles, labels = ax.get_legend_handles_labels()
    if has_no_crossing:
        handles.append(Line2D([], [], color="0.25", linestyle="none", marker="x"))
        labels.append("No finite break-even")
    if not finite_counts:
        ax.set_ylim(0, 1)
        ax.set_yticks([])
        ax.text(0.5, 0.45, "No finite break-even at any measured point", ha="center", transform=ax.transAxes)
    fig.suptitle(figure_title(rows[0], "assembly break-even", axis), fontsize=13)
    fig.legend(handles, labels, loc="lower center", ncol=min(3, len(handles)), frameon=False)
    fig.subplots_adjust(bottom=0.23, top=0.80, left=0.13, right=0.97)
    save_figure(fig, directory / f"{suite_name}_break_even_{axis}.png")


def write_plots(rows, directory, axis="auto"):
    """Write figures from one benchmark study. Accept parsed CSV rows or runner results."""
    if not rows:
        raise ValueError("No benchmark results to plot")
    if "primary_dofs" not in rows[0]:
        raise ValueError("CSV is missing the problem dimensions. Generate it with the current benchmark executable.")
    for field in ("hardware", "memory_space", "checkout", "threads", "scaling"):
        if len({row[field] for row in rows}) != 1:
            raise ValueError(f"Plot one benchmark study at a time (different values for {field})")
    if axis == "auto":
        rank_study = rows[0]["scaling"] == "weak" or len({float(row["base_scale"]) for row in rows}) == 1
        axis = "ranks" if rank_study and len({row["ranks"] for row in rows}) > 1 else "dofs"
    directory.mkdir(parents=True, exist_ok=True)
    operations = defaultdict(list)
    suites = defaultdict(list)
    for row in rows:
        operations[(row["suite"], row["operation"])].append(row)
        suites[row["suite"]].append(row)
    for points in operations.values():
        plot_operation(points, axis, directory)
    for points in suites.values():
        plot_break_even(points, axis, directory)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv_path", type=Path, help="CSV produced by run_benchmarks.py")
    parser.add_argument("--plot-dir", type=Path, required=True, help="Directory for PNG files")
    parser.add_argument("--plot-axis", choices=("auto", "dofs", "ranks"), default="auto")
    args = parser.parse_args()
    with args.csv_path.open(newline="") as stream:
        rows = list(csv.DictReader(stream))
    write_plots(rows, args.plot_dir, args.plot_axis)


if __name__ == "__main__":
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Plotting failed: {error}")
