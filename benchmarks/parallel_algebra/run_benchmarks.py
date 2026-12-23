#!/usr/bin/env python3
# Copyright (c) Lawrence Livermore National Security, LLC and
# other Tribol Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (MIT)

"""Run paired MPI benchmarks and write one CSV row per operation, problem size and rank count."""

import argparse
import csv
import datetime
import math
import os
import platform
import shlex
import subprocess
import sys
from pathlib import Path
from statistics import median


def capture(*command):
    """Return optional metadata when the relevant tool is installed."""
    try:
        return subprocess.check_output(command, cwd=Path(__file__).resolve().parent,
                                       stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def hardware(memory_space):
    """Identify local hardware. Use --label for a remote compute node."""
    if memory_space in ("device", "unified"):
        gpu = capture("nvidia-smi", "--query-gpu=name", "--format=csv,noheader")
        if gpu:
            return gpu.splitlines()[0]
        for line in capture("rocm-smi", "--showproductname").splitlines():
            if "card series" in line.lower() or "card model" in line.lower():
                return line.partition(":")[2].strip()
        return "unknown GPU"
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.exists():
        for line in cpuinfo.read_text(errors="ignore").splitlines():
            if line.startswith("model name"):
                return line.partition(":")[2].strip()
    return capture("sysctl", "-n", "machdep.cpu.brand_string") or platform.processor() or platform.machine()


def run_trials(args, ranks, scale, env):
    """Group launches by operation and reject partial or inconsistent output."""
    command = [*shlex.split(args.launcher), args.rank_flag, str(ranks), str(args.executable),
               "--suite", args.suite, "--memory-space", args.memory_space,
               "--batches", str(args.batches), "--scale", str(scale)]
    samples = {}
    for trial in range(args.trials):
        print(f"MPI ranks = {ranks}, scale = {scale:g}, trial {trial + 1}/{args.trials}", file=sys.stderr)
        output = subprocess.check_output(command, env=env, text=True)
        seen = set()
        reader = csv.DictReader(output.splitlines())
        if not {"primary_dofs", "secondary_dofs"}.issubset(reader.fieldnames or []):
            raise ValueError("Benchmark executable did not report problem dimensions. Rebuild the benchmark target.")
        for row in reader:
            key = (row["suite"], row["operation"])
            if key in seen or int(row["ranks"]) != ranks:
                raise ValueError(f"Duplicate operation or unexpected MPI rank count for {key}")
            seen.add(key)
            # Check that repeated launches measured the same global problem.
            previous = samples.setdefault(key, [])
            dimensions = (int(row["primary_dofs"]), int(row["secondary_dofs"]))
            if min(dimensions) < 1 or (previous and any(
                    row[k] != previous[0][k] for k in ("primary_dofs", "secondary_dofs", "reps"))):
                raise ValueError(f"Inconsistent problem dimensions or repetition count for {key}")
            previous.append(row)
        expected = {"uniform", "contact"} if args.suite == "all" else {args.suite}
        if {suite for suite, _ in seen} != expected or any(len(rows) != trial + 1 for rows in samples.values()):
            raise ValueError("Missing or inconsistent benchmark results across trials")
    for rows in samples.values():
        ratios = [float(row["median_ratio"]) for row in rows]
        times = {}
        for name in ("explicit_us", "expression_us"):
            values = [float(row[name]) for row in rows]
            if any(not math.isfinite(value) or value <= 0 for value in values):
                raise ValueError(f"Invalid {name} timing for {rows[0]['operation']}")
            times.update({name: median(values), name + "_min": min(values), name + "_max": max(values)})
        if any(not math.isfinite(ratio) or ratio <= 0 for ratio in ratios):
            raise ValueError(f"Invalid speedup for {rows[0]['operation']}")
        yield {
            **rows[0],
            **times,
            "median_ratio": median(ratios),
            "min_ratio": min(ratios),
            "max_ratio": max(ratios),
            "normalized_error": max(float(row["normalized_error"]) for row in rows),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    paths = parser.add_mutually_exclusive_group(required=True)
    paths.add_argument("--build-dir", type=Path, help="Configured CMake build directory")
    paths.add_argument("--executable", type=Path, help="Prebuilt parallel_algebra_benchmark")
    parser.add_argument("--build", action="store_true", help="Build the target in --build-dir first")
    parser.add_argument("--ranks", default="1,2", help="Comma-separated MPI rank counts")
    parser.add_argument("--trials", type=int, default=3, help="Launches per rank count")
    parser.add_argument("--memory-space", choices=("host", "device", "unified"), default="host")
    parser.add_argument("--suite", choices=("all", "uniform", "contact"), default="all")
    parser.add_argument("--batches", type=int, default=11, help="Paired batches per launch")
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--scale", type=float, help="Multiplier for global dimensions (default: 1.0)")
    sizes.add_argument("--scales", help="Comma-separated multipliers for global dimensions")
    parser.add_argument("--weak-scaling", action="store_true", help="Multiply each scale by the MPI rank count")
    parser.add_argument("--threads", type=int, default=1, help="OpenMP and BLAS threads per rank")
    parser.add_argument("--launcher", default="mpiexec", help="MPI launch command, e.g. 'srun' or 'flux run'")
    parser.add_argument("--rank-flag", default="-n", help="Launcher rank option, e.g. --rank-flag=-np")
    parser.add_argument("--label", help="Hardware description (defaults to local detection)")
    parser.add_argument("--output", type=Path, help="New CSV file (defaults to stdout)")
    parser.add_argument("--plot-dir", type=Path, help="Write PNG plots using Matplotlib")
    parser.add_argument("--plot-axis", choices=("auto", "dofs", "ranks"), default="auto",
                        help="Horizontal plot axis (default: DOFs for size sweeps, ranks for rank scaling)")
    args = parser.parse_args()
    try:
        counts = [int(item) for item in args.ranks.split(",")]
        scales = [float(item) for item in args.scales.split(",")] if args.scales is not None else [
            args.scale if args.scale is not None else 1.0]
    except ValueError:
        parser.error("--ranks and --scales require comma-separated rank counts and sizes")
    if min(counts) < 1 or len(set(counts)) != len(counts):
        parser.error("Rank counts must be distinct positive integers")
    if any(not math.isfinite(scale) or scale < 0.05 for scale in scales) or len(set(scales)) != len(scales):
        parser.error("Scales must be distinct finite values >= 0.05")
    if args.trials < 1 or args.threads < 1 or args.batches < 3:
        parser.error("Require positive trials and threads and at least 3 batches")
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists")
    if args.plot_dir:
        from plot_benchmarks import write_plots

    if args.build:
        if not args.build_dir:
            parser.error("--build requires --build-dir")
        subprocess.run(["cmake", "--build", str(args.build_dir), "--target", "parallel_algebra_benchmark"],
                       stdout=sys.stderr, check=True)
    if args.build_dir:
        args.executable = args.build_dir / "benchmarks" / "parallel_algebra_benchmark"
    args.executable = args.executable.resolve()
    if not args.executable.is_file():
        parser.error(f"Missing {args.executable}. Configure with -DTRIBOL_ENABLE_BENCHMARKS=ON and build the target.")

    revision = capture("git", "rev-parse", "--short", "HEAD") or "unknown"
    metadata = {
        "date": datetime.date.today().isoformat(),
        "checkout": revision + ("-dirty" if capture("git", "status", "--porcelain") else ""),
        "hardware": args.label or hardware(args.memory_space),
        "memory_space": args.memory_space,
        "launcher": args.launcher,
        "rank_flag": args.rank_flag,
        "threads": args.threads,
        "scaling": "weak" if args.weak_scaling else "fixed",
        "trials": args.trials,
        "batches": args.batches,
    }
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = str(args.threads)
    rows = []
    for base_scale in scales:
        for ranks in counts:
            scale = base_scale * ranks if args.weak_scaling else base_scale
            rows.extend({**metadata, "base_scale": base_scale, "scale": scale, **row}
                        for row in run_trials(args, ranks, scale, env))
    stream = args.output.open("x", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.9g}" if isinstance(value, float) else value for key, value in row.items()})
    finally:
        if args.output:
            stream.close()
    if args.plot_dir:
        write_plots(rows, args.plot_dir, args.plot_axis)


if __name__ == "__main__":
    try:
        main()
    except (OSError, ImportError, subprocess.CalledProcessError, KeyError, ValueError) as error:
        sys.exit(f"Benchmark failed: {error}")
