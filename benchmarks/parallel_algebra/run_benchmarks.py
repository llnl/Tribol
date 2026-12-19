#!/usr/bin/env python3
# Copyright (c) Lawrence Livermore National Security, LLC and
# other Tribol Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (MIT)

"""Run paired MPI benchmarks and write one CSV row per operation and rank count."""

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
    if memory_space == "device":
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


def run_trials(args, ranks, env):
    """Group launches by operation and reject partial or inconsistent output."""
    command = [*shlex.split(args.launcher), args.rank_flag, str(ranks), str(args.executable),
               "--suite", args.suite, "--memory-space", args.memory_space,
               "--batches", str(args.batches), "--scale", str(args.scale)]
    samples = {}
    for trial in range(args.trials):
        print(f"MPI ranks = {ranks}, trial {trial + 1}/{args.trials}", file=sys.stderr)
        output = subprocess.check_output(command, env=env, text=True)
        seen = set()
        for row in csv.DictReader(output.splitlines()):
            key = (row["suite"], row["operation"])
            if key in seen or int(row["ranks"]) != ranks:
                raise ValueError(f"Duplicate operation or unexpected MPI rank count for {key}")
            seen.add(key)
            samples.setdefault(key, []).append(row)
        expected = {"uniform", "contact"} if args.suite == "all" else {args.suite}
        if {suite for suite, _ in seen} != expected or any(len(rows) != trial + 1 for rows in samples.values()):
            raise ValueError("Missing or inconsistent benchmark results across trials")
    for rows in samples.values():
        ratios = [float(row["median_ratio"]) for row in rows]
        yield {
            **rows[0],
            "explicit_us": median(float(row["explicit_us"]) for row in rows),
            "expression_us": median(float(row["expression_us"]) for row in rows),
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
    parser.add_argument("--memory-space", choices=("host", "device"), default="host")
    parser.add_argument("--suite", choices=("all", "uniform", "contact"), default="all")
    parser.add_argument("--batches", type=int, default=11, help="Paired batches per launch")
    parser.add_argument("--scale", type=float, default=1.0, help="Multiplier for global dimensions")
    parser.add_argument("--threads", type=int, default=1, help="OpenMP and BLAS threads per rank")
    parser.add_argument("--launcher", default="mpiexec", help="MPI launch command, e.g. 'srun' or 'flux run'")
    parser.add_argument("--rank-flag", default="-n", help="Launcher rank option, e.g. --rank-flag=-np")
    parser.add_argument("--label", help="Hardware description (defaults to local detection)")
    parser.add_argument("--output", type=Path, help="New CSV file (defaults to stdout)")
    args = parser.parse_args()
    try:
        counts = [int(item) for item in args.ranks.split(",")]
    except ValueError:
        parser.error("--ranks requires comma-separated integers")
    if min(counts) < 1 or len(set(counts)) != len(counts):
        parser.error("Rank counts must be distinct positive integers")
    if args.trials < 1 or args.threads < 1 or args.batches < 3 or not math.isfinite(args.scale) or args.scale < 0.05:
        parser.error("Require positive trials and threads, at least 3 batches and a finite scale >= 0.05")
    if args.output and args.output.exists():
        parser.error(f"{args.output} already exists")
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
        "scale": args.scale,
        "trials": args.trials,
        "batches": args.batches,
    }
    env = os.environ.copy()
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        env[name] = str(args.threads)
    rows = [{**metadata, **row} for ranks in counts for row in run_trials(args, ranks, env)]
    stream = args.output.open("x", newline="") if args.output else sys.stdout
    try:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: f"{value:.9g}" if isinstance(value, float) else value for key, value in row.items()})
    finally:
        if args.output:
            stream.close()


if __name__ == "__main__":
    try:
        main()
    except (OSError, subprocess.CalledProcessError, KeyError, ValueError) as error:
        sys.exit(f"Benchmark failed: {error}")
