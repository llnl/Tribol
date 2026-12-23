# Parallel algebra benchmarks

These opt-in MPI benchmarks compare explicit operations with expressions built from `shared::ParVector` and
`shared::ParSparseMat`. They use synthetic matrices. A timing measures the two implementations in that row,
including any allocations and communication inside the timed calls.

## Run

Use an MPI-enabled Tribol build with MFEM and HYPRE. To enable the benchmark in an existing Release build and run a
short check from the repository root, use

```sh
cmake -S . -B build -DTRIBOL_ENABLE_BENCHMARKS=ON
python3 benchmarks/parallel_algebra/run_benchmarks.py --build-dir build --build \
  --ranks 1,2 --scale 0.05 --batches 3 --trials 1
```

The driver writes CSV to stdout and progress to stderr. For a full run at the default sizes, use a new output file.
The driver refuses to overwrite an existing file.

```sh
python3 benchmarks/parallel_algebra/run_benchmarks.py --build-dir build \
  --ranks 1,2,4 --output ../parallel-algebra.csv
```

- Use `--suite uniform` or `--suite contact` to run one workload. The default runs both.
- Use `--launcher "srun"` or `--launcher "flux run"` to change launchers. Set `--rank-flag=-np` if needed.
- Host benchmarks work with or without Umpire. Device runs require CUDA or HIP, GPU-enabled HYPRE and Umpire.
  Use `--memory-space device` with a conventional GPU HYPRE build or `--memory-space unified` with
  `HYPRE_ENABLE_UNIFIED_MEMORY=ON`. Configure the launcher to expose the intended GPU to each rank.
- The driver requests one OpenMP and BLAS thread per rank by default. Set `--threads` to change this.
  Use `--label` to specify compute hardware when running on different machines from the launch host.
- The executable reports its compiler, build configuration, MFEM and HYPRE versions. The driver records the checkout
  at launch. Rebuild after changing source so the executable matches that revision. Use `--executable` in place of
  `--build-dir` for a separately built executable.

## Scaling studies and plots

Use `--scales` to sweep global problem sizes. For example, the following command runs both suites with 3,000 through
60,000 primary DOFs on one and two MPI ranks. It writes the timing results and generates a PNG per operation with
time, throughput and speedup panels. Install Matplotlib in the Python environment used for plotting
(`python3 -m pip install matplotlib`). This dependency is optional for CSV-only runs.

```sh
python3 benchmarks/parallel_algebra/run_benchmarks.py --build-dir build --build \
  --ranks 1,2 --scales 0.05,0.1,0.25,0.5,1 \
  --output ../scaling.csv --plot-dir ../scaling-figures
```

The scales can also be run individually with `--scale`. A single scale and several rank counts constitute a strong
scaling study, with fixed global dimensions. To study weak scaling, pass `--weak-scaling`. Each input scale then
specifies the problem size per rank, and the driver multiplies it by the MPI rank count before launching C++.
For contact weak scaling, use even rank counts starting at two to keep the fraction of ranks owning contact rows
constant. For example, at scale 0.25, each rank owns 15,000 parent DOFs, and each of the active contact ranks owns
2,000 contact DOFs.

```sh
python3 benchmarks/parallel_algebra/run_benchmarks.py --build-dir build \
  --ranks 2,4,8 --scale 0.25 --weak-scaling --output ../weak.csv --plot-dir ../weak-figures
```

The figure horizontal axis defaults to global primary DOFs for problem-size sweeps and MPI ranks for strong and weak
scaling studies. Use `--plot-axis dofs` or `--plot-axis ranks` to select it explicitly. The time, throughput and
speedup panels use logarithmic axes.
The colors distinguish MPI rank counts on DOF plots and problem sizes on rank plots. The explicit timings use dashed
lines and expression timings use solid lines. Error bars span the minimum and maximum launch medians.

Throughput is the global primary DOF count divided by the time per call, expressed in millions of primary DOFs per
second. Primary DOFs refer to the fine-space DOFs in the uniform suite and parent displacement DOFs in the contact
suite. This metric describes the rate of processing a problem of a given size, even when an operation works on
contact or coarse DOFs. It does not measure FLOP/s or the exact number of entries visited.

The break-even plot estimates how many applications of the same operator justify assembling it. It divides the
measured expression-based RAP assembly time by the time saved per application with the preassembled matrix and
rounds up to an integer. If the matrix-free application is at least as fast as the assembled one, the plot uses an
× at the top of the panel to indicate that there is no finite break-even point. These estimates use the reported
median timings and exclude the memory cost of storing the matrix.

To regenerate the figures with another horizontal axis, use the saved CSV without repeating the MPI launches.

```sh
python3 benchmarks/parallel_algebra/plot_benchmarks.py ../scaling.csv \
  --plot-dir ../rank-figures --plot-axis ranks
```

## Workloads

At a fixed `--scale`, global indices determine all matrix entries, vector values and inactive rows. Changing the rank
count changes ownership and communication. The minimum scale is 0.05.

**Uniform** uses balanced periodic stencils. At scale 1.0, the square matrices have 60,000 rows and widths 8 and 6.
The rectangular matrices have 60,000 rows, 30,000 columns and widths 2 and 8. Comparisons include vector updates,
row and column scaling, matrix sums, row sums and products of the form `Pᵀ A P`.

**Contact** uses synthetic gap and area Jacobians `G` and `A`. At scale 1.0 each has 4,000 contact rows and 60,000
parent displacement columns. Each row couples two bands of nine displacement degrees of freedom separated by one
third of the global column count, rounded down. The first `max(1, floor(ranks / 2))` ranks own all contact rows.
All ranks share the parent displacement columns. Every fifth contact weight is zero.

- `penalty_chain_rule` assembles the pressure Jacobian `Dgg G + Dga A` and the Hessian contribution
  `Gᵀ Dgg G + Gᵀ Dga A + Aᵀ Dga G + Aᵀ Daa A`, where each `D` is diagonal. The explicit version builds sparse
  diagonals for the pressure Jacobian, including host copies, and computes the Hessian terms separately. The expression
  version reuses scaled matrices and the gap transpose. Both exclude second derivatives of gap and area.
- `assemble_and_apply_weighted_gram` builds `Gᵀ Dgg G` on each call and applies it to a vector. The comparison
  applies the factors in sequence. `reuse_assembled_weighted_gram` moves assembly outside the timer. The uniform
  suite makes the same distinction for `Pᵀ A P`. Reuse and assembly answer different performance questions.

## Read the CSV

Each launch checks agreement before timing. For vector results, the normalized error is
`norm(expr - ref) / max(1, norm(ref))` using the distributed L2 norm. For matrices, the check compares the actions on
one deterministic vector. This can miss differences that vanish on that vector. The two penalty outputs are checked
separately and the larger error is reported. A nonfinite error or an error of at least `1e-11` stops the run.

After three warmups per implementation, each launch alternates which implementation runs first in each of 11 paired
batches by default. Ranks synchronize before timing and wait for device work to finish before stopping the timer.
A batch reports the slowest rank's elapsed microseconds divided by the number of calls (`reps`).

- `explicit_us` and `expression_us` are medians over batches and then over launches, with three launches by default.
- `median_ratio` uses the paired ratio `explicit_us / expression_us` within each batch, then takes the median over
  batches and again over launches. Values above 1.0 favor the expression. The two time columns are summarized
  independently, so their quotient can differ from the reported ratio.
- `min_ratio` and `max_ratio` give the range of launch medians. The `explicit_us_min`, `explicit_us_max`,
  `expression_us_min` and `expression_us_max` columns give the corresponding ranges for the two timings.
- `primary_dofs` and `secondary_dofs` report the global fine and coarse DOF counts for uniform workloads or the
  parent and contact DOF counts for contact workloads. They come directly from the executable, including rounding.
- `base_scale` records the input scale. `scale` is the actual global multiplier passed to the executable, and
  `scaling` indicates whether the multiplier depends on the MPI rank count (`fixed` or `weak`).
- `normalized_error` is the largest error across launches.
