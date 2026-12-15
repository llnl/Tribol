# Formulation CFL review notes

Review of `feature/ebchin/formulation-cfl` against `bugfix/ebchin/par-sparse-mat-policy`. Work through the numbered
items in order; the native trace improvement and guarded MFEM vector paths in item 2 are implemented, but
default-selection work remains.
The existing timestep-vote, sparse-matrix, and one- and two-rank MFEM formulation tests passed after rebuilding on this
branch. Those tests do not establish the edge-case behavior discussed here.

## 1. Clarify what the penetration timestep votes represent (resolved)

**Locations:** [TimestepCriteria.hpp](../src/tribol/physics/timestep/TimestepCriteria.hpp),
[Parameters.hpp](../src/tribol/common/Parameters.hpp#L481).

Both penetration criteria use the actual gap to decide whether to vote. The current-gap criterion checks the present
gap; velocity projection checks the gap predicted over the incoming timestep. If either votes, it returns
`max_penetration / closing_speed`: a limit on *relative normal closing motion during the voted timestep*, not a bound
on *total penetration at the end of that timestep*. The incoming timestep is a projection horizon, not a cap on the
returned vote; the host decides what to do with that vote. The base branch deliberately used this zero-starting-gap
heuristic for a softer contact response.

**Resolution:** Clarify the trigger and returned vote in both criteria's Doxygen and in the selection flags. Keep the
numerical behavior and existing tests unchanged. A future requirement to bound total projected penetration would be
a separate change to the criterion, not a correction to its current contract.

- [x] Confirm the criterion and no-clamping interface; update the comments without changing the formula.

## 2. Make a corrected pair-local CFL bound the default (design in progress)

**Location:** [TimestepCriteria.hpp](../src/tribol/physics/timestep/TimestepCriteria.hpp#L118),
[pair vote](../src/tribol/physics/timestep/TimestepCriteria.hpp#L224).

**Direction:** Evaluate a corrected pair-local calculation as a possible default while reducing the cost of the current
nodal criterion. Keep assembled parent evaluation as a fallback for unsupported transfers and inverse masses. Do not
switch default flags until the chosen path supports every enabled configuration or has an explicit safe fallback.

The present effective mass treats every node on a face as moving together. A constrained node makes the whole face's
inverse mass zero, even if another node carries the contact force. A small overlap near one free node gives that node a
large basis value and can make the actual mass-scaled penalty mode faster than the rigid-face spring predicts. A pair
also does not act independently: several partially overlapping pairs can load the same node, and taking the smallest
individual timestep ignores their combined stiffness. The composed method additionally averages local normals; when
normals differ, a single averaged direction need not bound each quadrature contribution.

**Frozen-overlap bound with diagonal inverse mass:** For each active quadrature point, use the *force* basis values and
contact normal to form the signed gap row on its actual DOFs. Let its stiffness contribution be
`k_q * w_q * gap_row * gap_row^T`. The sum of `k_q * w_q * inverse_mass_i * gap_row_i^2` over the pair's points and
DOFs bounds that pair's largest mass-scaled penalty eigenvalue; a zero inverse mass simply removes that DOF. Accumulate
each pair bound on the DOFs touched by that pair and take the largest accumulated value. This accounts for pairs
sharing nodes without assembling a global contact matrix and does not shrink merely because the interface contains
many independent pairs. Avoid summing all pair bounds globally: that grows with interface size. Contributions on
shared MPI DOFs must be combined before taking the maximum. This bound assumes nonnegative stiffness and quadrature
weights and that the inverse masses and pair DOF indices refer to the same displacement space.

**Cheaper existing alternative:** Native-mesh `nodal_penalty_cfl` already accumulates mass-scaled absolute row-sum
bounds directly from basis values, including partially constrained nodes, shared DOFs, and damping. Its main extra
cost is on MFEM: the parent true-DOF path assembles a parallel sparse matrix. Compare the pair-bound proposal against
reusing this existing native path and developing a vector-only MFEM path before adopting another bound. Neither bound
is always tighter. With one rigid opponent and a linear edge whose two active basis values are `0.75` and `0.25`,
equal inverse masses give a pair trace of `0.625 * k * area` and an absolute row-sum bound of `0.75 * k * area`. The
assembled MFEM path takes the smaller of the row-sum bound and the *global* trace. That global trace grows with the
number of independent contact pairs; it is not the pair-local bound accumulated on touched DOFs. Relative costs,
especially GPU atomics and transfers, need measurement rather than assumptions.

**Native MPI reduction:** Native contact meshes do not provide global node IDs, so each rank's largest row sum and
trace cannot be merged by DOF. The default remains the sum of local maxima, which is safe but may scale with the
number of active ranks. When the host knows an upper bound on ranks sharing any one native contact DOF, it can call
`setNativeCflMaxRankSharing(cs_id, count)`. Tribol then multiplies the largest local bound by that count. A count of
one applies to rank-disjoint native nodes; it is unsafe when a contact node is actually shared across ranks. The
supplied count must not exceed the communicator size. MFEM parent true-DOF voting already combines contributions by
DOF and ignores this setting. Configured sharing limits must agree across the communicator; overflow or invalid sharing
makes the timestep calculation fail rather than emit no vote.

**MFEM vector-transfer proof obligation:** For the parent penalty matrix `T^T K T`, scattering local absolute row sums
through the residual vector transfer yields a valid upper bound if the forward displacement transfer `T` has
nonnegative entries and every row sums to at most one. Even then it need not equal the assembled matrix's row sum:
absolute values taken before assembly lose cancellations between pairs and through the transfer. Check the actual
Redecomp, submesh, parent true-DOF, LOR, and higher-order transfer operators and compare the proposed vector result
against assembled bounds. Signed entries require an absolute-transfer bound or a fallback. A vector-only path can
avoid building dense pair matrices when they are not otherwise needed. Transferring parent inverse masses to Redecomp
does not by itself justify computing a pair trace there: when several Redecomp DOFs contribute to one parent true DOF,
the true-DOF gap row includes cross terms. Derive any MFEM trace bound on the actual parent true DOFs before using it.

**MFEM transfer audit:** `SubmeshRedecompTransfer` uses `TransferByElements`, not `TransferByNodes`. With conforming
first-order H1 spaces and no LOR, its forward transfer copies parent/submesh element values to Redecomp elements;
the reverse dual transfer excludes ghost elements, keeps owner contributions at submesh shared DOFs, and scatters
to parent local DOFs. The checked submesh-to-parent map must have no signed DOF orientations. The conforming parent
`Dof_TrueDof_Matrix` contains only zero/one entries; applying its transpose sums true-DOF contributions without
introducing negative weights. Thus each Redecomp displacement row selects at most one parent true DOF and has
nonnegative entries with sum at most one. Nonconforming constraints (including signed quadratic interpolation),
signed submesh maps, LOR projection, higher-order spaces, operator-only inverse mass, and requested
Lanczos estimation keep the assembled fallback. `TransferByNodes` copies nodal values but is not used for this
response transfer. The audit does not justify enabling arbitrary transfer hierarchies just because their output looks
nonnegative for one mesh.

The CUDA selection now uses the same conforming linear H1 restriction, checks that submesh-to-parent DOFs are distinct,
and tests the current parent-to-Redecomp unit-field transfer for row sums at most one before taking the vector route.
Other configurations retain the assembled fallback.

**MFEM prototype:** Both composed and legacy Common Plane transfer absolute penalty pair-row sums through the vector
path and scale them by validated parent true-DOF inverse masses under that guard. Legacy rate and tangential damping
use a separate vector of absolute pair-row sums. Other configurations retain matrix assembly; the matrix path's
global trace or Lanczos estimate can give a less restrictive vote than the guarded vector path. The composed path
still builds dense pair matrices, while legacy reads pair entries directly. One- and two-rank tests compare penalty
and damping transferred rows against assembled parent rows for nonmatching meshes with shared DOFs, and check
legacy oblique-overlap CFL votes against the analytic vector bound and the Lanczos fallback. The current preparation
still creates and caches the matrix transfer even when the vote later uses vectors; avoiding that one-time cost needs
a separate lifecycle change because the sign-map guard relies on updated decomposition data. No criterion flags changed.

**Initial CPU timing:** An opt-in assembly-only benchmark on the debug build ran 200 repeats of a small nonmatching
edge contact case. Vector versus matrix assembly took about 1.2 versus 56 ms on one rank, and 1.6 versus 75 ms on two
ranks (maximum rank time). A larger 16-by-24 nonmatching-edge benchmark uses 32 geometrically overlapping pairs;
20 repeats took about 0.56 versus 16.5 ms on one rank and 0.58 versus 15.2 ms on two ranks (vector versus matrix,
maximum rank time). With 384 all-to-all pairs on the same meshes, the corresponding times were 5.0 versus 159 ms
and 5.2 versus 113 ms. These are single-run debug measurements. They exclude search, quadrature, pair-matrix
creation, mass validation, and the guard; even the geometrically filtered pairs use synthetic coefficients. They do
not establish an end-to-end speedup or GPU performance. Profile real sparse interfaces and backends before changing
defaults.

**Sparse-interface scaling check:** The opt-in debug assembly benchmark can vary its lower edge count with
`TRIBOL_CFL_BENCHMARK_LOWER_EDGES`; the upper patch has 1.5 times as many edges. Twenty assembly repetitions, with
only geometrically overlapping pairs, produced these single-run totals (milliseconds; maximum rank time):

| Overlapping pairs | 1-rank vector | 1-rank matrix | 2-rank vector | 2-rank matrix |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 0.62 | 17.4 | 0.66 | 15.0 |
| 128 | 2.16 | 56.0 | 2.35 | 44.7 |
| 256 | 4.06 | 116 | 4.41 | 82.5 |
| 512 | 8.36 | 249 | 8.73 | 159 |

Both assembly times grow roughly with pair count in this linear-edge, fixed-density setup; the vector path remains
faster for this **assembly substep**. These are not measurements of the contact search, CFL limit evaluation, or
Lanczos, and do not establish scaling on large 3D, nonconforming, or LOR workloads.

**CUDA assembly comparison:** An opt-in one-rank release benchmark on an NVIDIA RTX A1000 Laptop GPU (4 GB) compares
host and CUDA execution in the *same CUDA-enabled build*. It uses two synthetic, index-selected pairs per lower
linear edge; these pairs are not geometrically filtered. Pair lists and transfer matrices are prepared before timing;
the benchmark warms both paths and synchronizes CUDA before stopping each timer. Totals below cover 20 repeated
assembler constructions, pair accumulation, and transfers to parent true DOFs (milliseconds):

| Pairs | CPU vector | CUDA vector | CPU matrix | CUDA matrix |
| ---: | ---: | ---: | ---: | ---: |
| 32 | 2.46 | 4.89 | 10.4 | 92.5 |
| 128 | 2.30 | 5.14 | 31.0 | 129 |
| 256 | 2.46 | 6.08 | 60.6 | 153 |
| 512 | 3.88 | 5.52 | 117 | 221 |
| 1,024 | 4.80 | 5.42 | 236 | 340 |
| 2,048 | 7.18 | 6.20 | 504 | 602 |
| 4,096 | 13.8 | 8.54 | 1,037 | 1,055 |

The first four rows are medians of three process runs per backend; the larger rows are single runs. The CUDA vector
result stays on device, and its transferred rows bound assembled matrix rows in the benchmark's warmup check. CUDA
vector assembly is cheaper than CUDA matrix assembly here, but CPU vector assembly wins on small interfaces; CUDA
vector assembly overtakes the host path *within this CUDA-enabled build* at roughly 2,000 pairs. That crossover does
not hold against a separate CPU-only release build: at 4,096 pairs, three additional runs gave medians of 7.68 ms
for CPU-only vector assembly versus 8.98 ms for CUDA vector assembly; CPU-only matrix assembly took 595 ms versus
1,105 ms on CUDA. The CPU-only and CUDA-enabled builds use different MFEM/HYPRE dependencies, so neither comparison
isolates GPU kernel cost. `MfemMatrixAssembler::assemble()` copies GPU-packed pair blocks back to host before
transferring them; these are **current implementation** costs, not GPU-only kernel comparisons. At the time of this
assembly-only study, the guard still sent real GPU CFL votes through matrix assembly; the later guarded vector path
and full-vote tests are discussed below. Search, quadrature, CFL arithmetic, Lanczos, matrix-transfer setup, and
heavily contended GPU atomics are outside this assembly-only study.

To reproduce the CUDA assembly benchmark, run the disabled `MfemLargeCflAssemblyBenchmark` test with
`TRIBOL_CFL_BENCHMARK_GPU=1` and `TRIBOL_CFL_BENCHMARK_LOWER_EDGES=256`; omit the GPU setting and add
`TRIBOL_CFL_BENCHMARK_INDEX_PAIRS=1` for the matching CPU run.

**How to read the full-vote tables:** The backend (CPU or CUDA), calculation (bound or Lanczos), and assembly method
(vector or matrix) are separate choices. All columns below vote for `nodal_penalty_cfl` with *diagonal inverse mass*:

- **Vector bound:** Sum each pair matrix's absolute row entries directly into a vector and transfer that vector to
  parent true DOFs. It does not assemble a sparse contact matrix or run Lanczos. "Vector" refers to the data being
  assembled, not to a vector of per-pair timestep votes.
- **Matrix bound:** Assemble the sparse parent true-DOF contact matrix, then use the smaller of its mass-scaled
  maximum absolute row sum and global trace as an eigenvalue upper bound. "Matrix" refers to contact stiffness
  assembly, not to a different inverse-mass model.
- **Lanczos:** Assemble the *same* sparse contact matrix as the matrix-bound path, then iteratively estimate its
  largest mass-scaled eigenvalue rather than use the bound. It is not a separate timestep criterion.
- **Production versus historical prototype:** Eligible conforming CPU and CUDA configurations now select the guarded
  vector bound. The CUDA prototype in the earlier table temporarily removed the old device exclusion, so its timings
  do not include the current unit-field transfer check. The CPU matrix-bound measurements likewise temporarily forced
  the matrix route.

The preceding **assembly-only** table times synthetic pair accumulation and parent transfer, excluding contact
search, pair evaluation, and the timestep vote. The **full-vote** tables below time complete warmed `update()` calls
on actual contact geometry. These are different timing boundaries, so their numbers should not be compared as if
they measured the same operation.

**Full GPU CFL vote on contact geometry (RTX A1000 Laptop, 4 GB):** The opt-in
`MfemCommonPlaneTimestepBenchmark.DISABLED_full_cfl_vote_on_contact_geometry` test registers diagonal inverse mass,
selects only `nodal_penalty_cfl`, and calls `update()` on two penetrating, nonmatching, linear MFEM meshes. The 2D case
uses the composed Common Plane formulation; 3D uses legacy Common Plane because the composed formulation does not
support linear 3D coordinates. The table counts *refined search candidates*, not necessarily active quadrature
pairs. CUDA uses BVH search; the CPU uses grid search, so only the **two CUDA columns** compare the same search and
pair lists. Both paths return the same timestep in these cases. These **historical** vector timings temporarily lifted
the CUDA exclusion and predate the current unit-field guard. Medians of three independent process runs, five
warm-up-following `update()` calls per process, milliseconds per complete update:

| Dimension | Lower edge grid | CUDA candidates | CUDA matrix vote | CUDA vector vote | CUDA speedup | CPU vector vote |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D | 16 | 180 | 11.27 | 2.13 | 5.3× | 0.96 |
| 2D | 64 | 804 | 18.97 | 2.71 | 7.0× | 1.55 |
| 2D | 256 | 3,300 | 56.92 | 8.23 | 6.9× | 5.36 |
| 3D | 4×4 | 64 | 12.81 | 3.80 | 3.4× | 0.90 |
| 3D | 8×8 | 256 | 25.24 | 6.09 | 4.1× | 2.52 |
| 3D | 12×12 | 576 | 46.13 | 8.50 | 5.4× | 5.52 |
| 3D | 24×24 | 2,304 | 152.67 | 16.09 | 9.5× | not measured |
| 3D | 32×32 | 4,096 | 265.59 | 18.83 | 14.1× | not measured |

Yes, the CPU vector vote is faster in every row with a measured CPU result: for example, 1.55 versus 2.71 ms at
64 lower edges in 2D. The **CUDA speedup** column compares CUDA vector against CUDA matrix, not CUDA against CPU.
These interfaces are small enough that kernel launches, synchronization, sparse atomic accumulation, and MFEM/HYPRE
transfer overhead can outweigh GPU parallelism. The benchmark has not timed those stages separately, so it cannot
identify which dominates. CPU and CUDA also use different contact-search methods and candidate lists (and a
CPU-only build uses different MFEM/HYPRE dependencies); the last column is context, not a controlled CPU/GPU kernel
comparison. No CPU result was measured for the two largest 3D cases.

New guarded single-process CUDA runs passed repeated full votes at 64 and 256 2D edges and 8×8 and 32×32 3D faces.
Representative guarded times were 3.72, 8.65, 8.08, and 23.38 ms per update, respectively. These individual runs
are not directly comparable to the historical three-run medians; the guard adds a unit-field transfer each vote.

Each measured call includes search, pair evaluation and residual assembly, CFL accumulation, parent transfer,
inverse-mass scaling, and the timestep vote. CUDA is synchronized before reading the clock. Registration,
`updateMfemParallelDecomposition(1, true)` (about 4–14 ms on this machine), and the first warm-up update are **not**
included in the per-update numbers. The warm-up update also constructs any missing MFEM transfer data. No Lanczos
iteration runs with the registered diagonal inverse mass unless `TRIBOL_CFL_VOTE_LANCZOS` is set. Timings are one MPI
rank on one GPU; GPU and CPU search have different candidate counts, so the CPU column is context, not an isolated
backend comparison.

**Why the CUDA matrix bound costs more than the CUDA vector bound:** Both paths use the same pair geometry and
penalty coefficients. The vector route accumulates each pair's absolute row sums into one vector; legacy Common Plane
calculates those rows directly, while the composed formulation first forms local pair matrices. The matrix route
packs all four geometry-block combinations per pair. Its `MfemMatrixAssembler::assemble()` then copies GPU-packed
element IDs, offsets, and dense block values to host. The Redecomp matrix transfer communicates and sorts
row/column/value triplets, merges duplicate entries, and constructs CSR data on host. Subsequent HYPRE sparse-matrix
transfers/products and row reductions can use device memory in the CUDA-enabled build. Calling the entire matrix
route "CPU" or "GPU-only" would both be inaccurate. The extra pair
storage, transfers, sparse construction, and synchronization explain why it has more *kinds* of work than the vector
path, but the benchmark has not timed each stage separately: it cannot assign a measured fraction of the slowdown
to host copies versus sparse construction, HYPRE products, kernel launches, or GPU atomics. At 3D 32×32 faces the
full bound vote took 265.59 ms on CUDA with matrix assembly and 18.83 ms with the earlier guarded-vector prototype;
the corresponding CPU matrix vote took 271.51 ms. A stage-level profile is needed before claiming that moving just
one step to the GPU would close that gap.

**Diagonal-mass bound versus Lanczos, complete votes:** Both settings below use the *same diagonal inverse mass* and
enable `nodal_penalty_cfl` alone. `TRIBOL_CFL_VOTE_LANCZOS=1` sets `estimate_nodal_penalty_cfl = true`, forcing the
matrix path followed by a Lanczos estimate. These numbers predate the guarded CUDA vector path and the diagonal-mass
Lanczos fix: the CUDA production bound then selected matrix assembly. The CPU matrix-bound column temporarily disabled
the CPU vector guard. Each entry is the median of three independent one-rank CUDA-enabled release-build process runs,
with three timed warm-update votes per run (ms/update). The earlier bound timings used five warm updates, so small
run-to-run and timing-window differences are expected. The CUDA vector column is the historical **prototype**
measurement with the old device guard temporarily lifted, not a measurement of the final implementation.

| Contact | CPU vector bound | CPU matrix bound | CPU Lanczos | CUDA vector prototype | CUDA matrix bound | CUDA Lanczos | Bound dt → CPU Lanczos dt |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D, 16 edges | 0.96 | 4.89 | 5.52 | 2.13 | 11.27 | 25.21 | 5.66 → 6.21 |
| 2D, 64 edges | 1.55 | 32.29 | 35.90 | 2.71 | 18.97 | **unreliable** | 11.31 → 12.50 |
| 2D, 256 edges | 5.36 | 154.93 | 162.02 | 8.23 | 56.92 | **unreliable** | 22.63 → 23.36 |
| 3D, 8×8 faces | 2.52 | 15.05 | 15.51 | 6.09 | 25.24 | 36.56 | 11.31 → 13.60 |
| 3D, 12×12 faces | 5.52 | 32.80 | 39.78 | 8.50 | 46.13 | 65.36 | 16.97 → 20.17 |
| 3D, 24×24 faces | not measured | 149.27 | 172.05 | 16.09 | 152.67 | 225.51 | 33.94 → 40.05 |
| 3D, 32×32 faces | not measured | 271.51 | 316.11 | 18.83 | 265.59 | 343.46 | 45.25 → 53.33 |

**Historical correctness warning:** Before the diagonal-mass Lanczos fix, the 2D CUDA test passed with 16 edges but
failed repeated-vote consistency in all three runs at both 64 and 256 edges; some updates returned *smaller* timesteps
than the diagonal-mass upper-bound
vote on the same unchanged interface. In one temporary diagnostic at 64 edges, the assembled matrix's diagonal-mass
bound remained `0.03125` across updates while Lanczos returned estimates including `0.3518` and `0.4531`. Those
estimates cannot both describe the same matrix if the bound is valid. A further diagnostic run failed to converge.
Fixed-matrix CUDA actions and the first Lanczos run repeated exactly, but after restart the old contact-inner-product
basis developed huge components in the contact stiffness kernel. Its contact norm drifted away from one, eventually
producing eigenvalue estimates above the assembled diagonal-mass bound. With diagonal mass, Lanczos now operates on
the symmetric matrix `sqrt(M^-1) K sqrt(M^-1)` using a Euclidean-orthogonal basis. General inverse-mass operators
continue to use the contact inner product. The historical failed timings must not be used as valid CUDA Lanczos costs.

After the fix, repeated full-vote CUDA estimates passed at 16, 64, and 256 2D edges and at 8×8 3D faces. On this
GPU, 64-edge estimates took about 209 ms per update and 256-edge estimates about 506 ms per update; they still require
matrix assembly and are far costlier than the guarded vector bound (about 4 ms at 64 edges in a new run). The clustered
256-edge spectrum needed more restarts; diagonal-mass estimates now use a relative Ritz residual tolerance of `1e-4`
and allow up to 32 runs of 32 iterations. The estimate remains nonconservative by definition. The general inverse-mass
operator path retains its existing contact-inner-product method and `1e-6` tolerance; this diagonal fix alone does not
verify every general mass operator on CUDA. A repeated fixed CUDA test with an identity inverse-mass operator and a
contact stiffness kernel passes, but consistent-mass contact at larger scales remains to be checked separately.
CPU and CUDA post-fix estimates agree on these 2D interfaces: `12.3954` at 64 edges and `24.7874` at 256 edges.
The earlier CPU Lanczos timestep values in the historical table also predate the fix and should not be treated as
reference eigenvalues.

Reproduce the estimate with the same disabled benchmark command below plus `TRIBOL_CFL_VOTE_LANCZOS=1`; omit
`TRIBOL_CFL_VOTE_GPU` for the CPU comparison. Keep CPU and CUDA candidate counts separate: CPU grid search returns
more refined candidates than CUDA BVH for the 2D cases. Lanczos uses the assembled matrix on both backends; the
vector path computes a conservative bound and does not accelerate Lanczos.

Reproduce the guarded CUDA vector vote in the CUDA release build with, for example,
`TRIBOL_CFL_VOTE_GPU=1 TRIBOL_CFL_VOTE_EDGES=256 TRIBOL_CFL_VOTE_REPETITIONS=5
build-llvm19-cuda-enzyme-release/tests/tribol_mfem_common_plane_formulation_test
--gtest_also_run_disabled_tests
--gtest_filter=MfemCommonPlaneTimestepBenchmark.DISABLED_full_cfl_vote_on_contact_geometry`. Add
`TRIBOL_CFL_VOTE_3D=1` for the legacy 3D case. The selected path appears in the test output; set
`TRIBOL_CFL_VOTE_LANCZOS=1` to select matrix assembly and the optional eigenvalue estimate. Signed or nonconforming
transfers, LOR, and general inverse-mass operators still require matrix assembly. A vector bound can exceed assembled
row sums, so matching votes on these axis-aligned, uniform-mass interfaces do not establish equality in general.

**What the vector path actually computes:** Let `K_p` be each symmetric positive-semidefinite pair matrix on
Redecomp DOFs and `T` the transfer from parent true DOFs to Redecomp DOFs. Matrix assembly produces
`K = T^T (sum_p K_p) T` and bounds its largest mass-scaled eigenvalue by the smaller of its global trace and its
maximum absolute row sum. Vector assembly first forms `r = sum_p |K_p| 1` locally, then transfers `v = T^T r` and
takes `max_i inverse_mass_i * v_i`. It does **not** assemble the same row sums as the matrix path: absolute values
are taken *before*, not after, pair addition and transfer. If `T` is entrywise nonnegative and `T 1 <= 1`, then
`|K| 1 <= T^T (sum_p |K_p|) 1 = v` componentwise, so the vector vote safely bounds the same matrix. The assembled
global trace may tighten the matrix vote further. This proves conservatism under the transfer and mass assumptions,
**not equality**. Conforming linear non-LOR spaces and the nonnegative submesh-map guard exclude known signed
transfers. The current guard additionally checks that submesh-to-parent DOF mapping is injective (so GPU scatters
cannot alias), and applies the current parent-to-Redecomp transfer to a unit field to check `T 1 <= 1`.

Even with `T = I` and unit inverse mass, equality fails for two positive-semidefinite pair matrices:
`K_1 = [[1,-1],[-1,1]]` and `K_2 = [[1,1],[1,1]]`. Their assembled sum is `2I`, with largest row sum and eigenvalue
`2`; summing the absolute pair rows yields `4` in each row. A shared DOF can similarly receive opposite off-diagonal
contributions from different contact pairs. Equality requires that such contributions do not cancel, the transfer
preserves row sums, and the matrix's global trace does not give a tighter bound. The aligned uniform-mass benchmark
cases happen to return equal votes; they cannot prove equality in general.

The transfer conditions matter: for one true DOF and two local DOFs, take
`K = [[1,-1],[-1,1]]` and `T = [1,-0.5]^T`. The assembled parent stiffness is `T^T K T = 2.25`, while transferring
the local absolute row sums gives `T^T (|K| 1) = 1`. Using `1` as an eigenvalue bound would allow a timestep 50%
larger than the stability limit based on `2.25`. This signed-transfer example is *excluded* by the conforming,
non-LOR, nonnegative-map guard; it shows why the vector formula must not be used unconditionally. Similarly, even
nonnegative transfer weights require `T 1 <= 1`. Independently, a bound for the current frozen contact matrix does
not guarantee stability after contact geometry or the active pair set changes.

CUDA checks now compare vector rows against assembled rows on the same sparse pair list with rotated normal factors,
shared nodes, nonuniform/zero inverse mass, and one or two ranks. A repeated full CUDA vote also covers partial
overlaps on nonmatching interfaces. More checks for self-contact, signed transfers, and other element families remain
valuable; compare both bounds with exact eigenvalues of small matrices rather than demanding equal timesteps.

**Current guarded CUDA route:** Conforming linear H1 interpolation and true-DOF prolongation provide the nonnegative
coefficients needed for the bound. A unit-field transfer checks the combined row sums on each current decomposition;
an injectivity check excludes parent scatter aliasing. Unsupported transfers and general inverse-mass operators retain
matrix fallback. The vector-only path selects the guarded bound before preparing matrix transfer. Matrix-transfer
setup remains unallocated unless a matrix CFL fallback or Jacobian output needs it. None of these changes is implied
by a fast benchmark alone.

**Pair versus vector CFL, complete-update timing (current release build):** The opt-in full-vote benchmark now accepts
`TRIBOL_CFL_VOTE_CRITERION=pair|nodal|none`. These runs use the *same CUDA-enabled release binary* on an Intel
i7-12800H CPU and an NVIDIA RTX A1000 Laptop GPU, one MPI rank, `OMP_NUM_THREADS=1`, conforming linear MFEM meshes,
diagonal inverse mass, and penetrating nonmatching interfaces. The 2D case uses residual-only composed Common Plane;
3D uses legacy Common Plane. `nodal` selects the guarded vector bound on both backends; `pair` uses the independent
surface-element effective-mass vote; `none` leaves timestep criteria disabled while retaining the contact update.
Each entry is the median of three separate processes with 20 timed `update()` calls after one warm-up update,
synchronizing CUDA around the timing window. Times are milliseconds per *complete update*, not isolated CFL kernels;
search, residual assembly, and the vote all contribute. Setup and the first update are excluded.

| Geometry | Backend | Search pairs | None (ms) | Pair (ms) | Nodal vector (ms) | Pair dt | Nodal dt |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 2D, 64 edges | CPU | 2,422 | 0.695 | 0.892 | 1.246 | 19.5959 | 11.3137 |
| 2D, 64 edges | CUDA | 804 | 2.342 | 2.576 | 2.979 | 19.5959 | 11.3137 |
| 2D, 128 edges | CPU | 5,691 | 1.274 | 1.584 | 2.511 | 27.7128 | 16.0000 |
| 2D, 128 edges | CUDA | 1,636 | 3.430 | 3.812 | 4.748 | 27.7128 | 16.0000 |
| 2D, 256 edges | CPU | 12,008 | 2.699 | 3.199 | 4.509 | 39.1918 | 22.6274 |
| 2D, 256 edges | CUDA | 3,300 | 5.784 | 5.279 | 6.746 | 39.1918 | 22.6274 |
| 3D, 8×8 faces | CPU | 256 | 1.396 | 1.382 | 2.185 | 33.9411 | 11.3137 |
| 3D, 8×8 faces | CUDA | 256 | 4.283 | 4.329 | 6.391 | 33.9411 | 11.3137 |
| 3D, 24×24 faces | CPU | 2,304 | 22.240 | 22.644 | 26.607 | 101.823 | 33.9411 |
| 3D, 24×24 faces | CUDA | 2,304 | 10.738 | 10.734 | 12.112 | 101.823 | 33.9411 |

Pair voting takes about 1.1–1.6 times less total update time than the vector vote here. In 3D at 24×24 faces,
the 22.6 versus 26.6 ms CPU and 10.7 versus 12.1 ms CUDA totals show that search and contact work dominate
the vote difference. Do not subtract `none` from these medians as if the difference were a precise kernel time:
run-to-run noise even makes the 2D/256 CUDA pair total smaller than its baseline. CPU grid search and CUDA BVH
search also produce different candidate counts in 2D; compare *pair versus nodal within one backend*. Pair dt is
larger than nodal dt in every row, but the nodal row bound need not be tight: the discrepancy alone does not prove
instability. The independent pair calculation still lacks a conservative bound for partial overlaps with free nodes
or stiffness accumulated at shared nodes, so its speed is not grounds to use it as the default stability limit.

Reproduce a row using the disabled `MfemCommonPlaneTimestepBenchmark.DISABLED_full_cfl_vote_on_contact_geometry`
test in `build-llvm19-cuda-enzyme-release`, with `TRIBOL_CFL_VOTE_EDGES=256`,
`TRIBOL_CFL_VOTE_REPETITIONS=20`, and `TRIBOL_CFL_VOTE_CRITERION=pair`, `nodal`, or `none`.
Set `TRIBOL_CFL_VOTE_GPU=1` for CUDA or `TRIBOL_CFL_VOTE_3D=1` for 3D; omit either variable otherwise. Run each
configuration in a fresh process and compare medians. This contact benchmark did not produce an active CUDA
nodal vote at 384 or 512 2D edges, so its results should not be extrapolated beyond the measured 2D range.

**Matrix/Lanczos and consistent-mass follow-up:** The benchmark also accepts
`TRIBOL_CFL_VOTE_CRITERION=matrix` and `TRIBOL_CFL_VOTE_MASS=uniform|lumped|consistent`. For `lumped` and
`consistent`, it assembles the *same* unit-density vector consistent mass matrix on parent true DOFs before timing.
`lumped` uses the reciprocal of its row sums for the pair, vector, and matrix/diagonal-mass comparisons.
`consistent` registers an inverse-mass operator that applies unpreconditioned MFEM CG (`1e-12` relative tolerance,
200 iterations); the CFL path assembles the contact matrix and uses general-mass Lanczos. For this supported diagonal
mass, selecting the matrix path with `criterion=matrix` also enables Lanczos: the public CFL settings do not have a
separate switch for *assembled matrix plus diagonal-mass bound*. Thus the matrix columns include eigenvalue iteration,
not just matrix assembly. Consistent and lumped masses represent different operators, even though they come from the
same mass matrix; their returned timesteps and costs must not be interpreted as two implementations of the same vote.

Using the same one-rank CPU/CUDA binary and warm-update timing boundary as the preceding table, the following are
medians of three independent processes with five timed `update()` calls per process (ms/update). Mass-matrix assembly
and all other setup are excluded. `None`, `pair`, `vector`, and `matrix/diagonal` use the row-sum lumped inverse mass;
`matrix/consistent` uses the inverse of the original consistent mass matrix.

| Geometry | Backend | None | Pair | Vector | Matrix/diagonal Lanczos | Matrix/consistent Lanczos |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 2D, 64 edges | CPU | 0.80 | 0.94 | 1.53 | 56.78 | 204.30 |
| 2D, 64 edges | CUDA | 3.05 | 2.40 | 2.90 | 261.66 | 191.00 |
| 2D, 128 edges | CPU | 1.42 | 1.71 | 2.80 | 106.95 | 257.28 |
| 2D, 128 edges | CUDA | 3.60 | 3.86 | 4.33 | 303.64 | 198.24 |
| 2D, 256 edges | CPU | 2.70 | 3.54 | 5.18 | 212.81 | 337.78 |
| 2D, 256 edges | CUDA | 6.78 | 6.90 | 8.36 | 385.29 | 238.15 |
| 3D, 8×8 faces | CPU | 1.85 | 1.87 | 2.98 | 20.20 | 1,526.96 |
| 3D, 8×8 faces | CUDA | 4.90 | 5.17 | 7.27 | 46.38 | 1,393.60 |
| 3D, 24×24 faces | CPU | 22.65 | 22.50 | 26.67 | 178.07 | **no convergence** |
| 3D, 24×24 faces | CUDA | 14.47 | 14.06 | 15.94 | 228.98 | **no convergence** |

On these meshes the lumped vector vote gives `dt = 0.5` (the diagonal-mass Lanczos estimate agrees within a few parts
per million), while the consistent-mass estimate gives `dt = 0.353553` when it converges. The pair vote gives
`dt = 0.67082` in 2D and `dt = 0.882523` in 3D; pair voting **cannot** consume consistent mass directly. CUDA
diagonal-mass Lanczos is slower than consistent-mass Lanczos in the measured 2D rows, despite the cheaper mass action:
the two eigensolvers have different restart limits and convergence tests, so these totals must not be attributed solely
to the cost of a mass solve. The 3D/8×8 consistent case, conversely, spends about 1.4–1.5 seconds per update with
this CG-based inverse-mass operator. Results depend on the host's inverse-mass operator and solver tolerances.

General-mass Lanczos did **not** converge on 3D/16×16 or 3D/24×24 on either backend; no valid consistent-mass
timing or timestep is available there. One exploratory CUDA 2D/256 single-update run also failed to converge, although
subsequent repeats, including all three five-update timing runs, succeeded. A Lanczos eigenvalue is an *estimate*,
not a proven upper bound: with consistent mass typical in host codes, both convergence robustness and the desired
stability guarantee need attention before treating this path as the default CFL limit.

To reproduce a matched-mass row, run the disabled full-vote benchmark with `OMP_NUM_THREADS=1`,
`TRIBOL_CFL_VOTE_REPETITIONS=5`, and the desired `TRIBOL_CFL_VOTE_EDGES`. Use
`TRIBOL_CFL_VOTE_MASS=lumped` with `TRIBOL_CFL_VOTE_CRITERION=pair`, `nodal`, or `matrix`; use
`TRIBOL_CFL_VOTE_MASS=consistent TRIBOL_CFL_VOTE_CRITERION=matrix` for the inverse-operator case. Add
`TRIBOL_CFL_VOTE_GPU=1` and/or `TRIBOL_CFL_VOTE_3D=1` as appropriate.

Making *matrix assembly* numerically device-resident would instead require replacing host copies of packed pair
blocks and Redecomp's host MPI packing, triplet sort/merge, and CSR construction with device-aware transfer and
sparse assembly. Preserve parent-space restrictions and the HYPRE sparse products on the chosen device, account for
MPI communication/host control, and validate against the existing CPU matrix for every supported transfer. This is
a substantial redesign, not a CUDA switch; profile first. It would still construct and move much more data than a
vector bound, so even a device-resident matrix need not match vector performance.

**Matrix-free alternative:** The diagonal-mass vector bound already avoids assembling the parent stiffness matrix.
If signed or nonpartition-of-unity transfers must be supported, one could develop a different bound using
absolute *transfer* coefficients as well as absolute pair entries; the current vector formula is insufficient there.
For Lanczos or a general inverse-mass operator, a matrix-free action could transfer a trial vector from parent true
DOFs to Redecomp, apply each frozen pair's `K_p` locally, scatter the resulting forces back with the *transpose* of
the same transfer, and apply inverse mass. That could avoid host sparse assembly, but each Lanczos iteration would
repeat GPU gather/scatter and MPI work; cache or recompute frozen pair data consistently, preserve a symmetric
operator, and compare actions/eigenvalues with assembled matrices before drawing performance conclusions. Matrix-free
Lanczos remains an eigenvalue **estimate**, not an automatically conservative CFL upper bound. Neither this proposal
nor moving matrix assembly to the device addresses the observed 2D CUDA Lanczos inconsistency without diagnosis.

**Tiny overlaps:** Using the actual tiny overlap is a valid bound for the *current frozen* penalty matrix once basis
weights and shared nodes are accounted for. It does not bound the next step if the overlap grows or another pair
becomes active. If the default vote must cover evolving contact, use a justified upper bound on overlap measure and
the possible basis/normal state for each candidate pair, or a documented look-ahead scheme. A minimum overlap-area
floor alone is a safety heuristic, not a proof: overlap can grow beyond the floor. Decide whether the default promises
frozen-geometry stability or a bound over possible contact changes during the host step.

**Other configurations:** The current pair vote ignores rate and viscous damping; the native nodal row-sum path already
handles these terms. A default must use that path or otherwise bound damping rather than silently omit it. MFEM LOR
currently rejects the pair criterion because its overlap and inverse mass live on different mesh levels. A parent
true-DOF inverse mass operator also cannot be substituted for per-node diagonal masses. Either derive the bound on
parent true DOFs through the transfer, or keep the assembled path as an explicit fallback for these cases. The
optional Lanczos result is an estimate, not a guaranteed conservative bound.

**Tests:** Partly constrained and rigid surfaces; full versus tiny overlaps concentrated near a vertex; several pairs
sharing one node; varying quadrature normals; damping; serial and multi-rank shared DOFs; LOR and higher-order MFEM.
Compare against the largest eigenvalue of a small explicitly assembled reference problem and test the intended
overlap-growth policy separately.

- [ ] Define the default guarantee: current frozen geometry or possible contact changes during the host timestep.
- [x] Add the pair-local trace bound alongside native row sums; compare both with exact small-system eigenvalues.
- [x] Prototype a guarded vector-only MFEM transfer for the composed formulation and compare its rows with assembly.
- [x] Audit the guarded MFEM transfer and compare vector costs and row bounds with assembly on synthetic interfaces.
- [x] Compare CUDA and CPU assembly costs on synthetic sparse linear-edge interfaces without enabling GPU CFL voting.
- [x] Benchmark end-to-end costs and tightness on representative sparse contact interfaces and device backends.
- [ ] Implement the chosen basis-aware bound and combine contributions at shared DOFs.
- [ ] Decide how damping, MFEM LOR, and operator-only inverse mass are handled without an unsafe silent vote.
- [ ] Test partial-overlap and shared-node cases before changing the default flags and release notes.

## 3. Keep failed timestep calculations distinct from no vote (resolved)

**Locations:** [TimestepCalculator.hpp](../src/tribol/physics/timestep/TimestepCalculator.hpp#L358),
[CommonPlaneFormulation.hpp](../src/tribol/physics/CommonPlaneFormulation.hpp#L181),
[CouplingScheme.cpp](../src/tribol/mesh/CouplingScheme.cpp#L1055),
[tribol.cpp](../src/tribol/interface/tribol.cpp#L1055).

`TimestepCalculator::compute()` now returns +infinity for a valid no-vote and an empty optional on error. Common Plane
marks calculation failures in its formulation result; the legacy path carries failures via an optional vote. Both paths
make `apply()` return failure, so `update()` cannot accept an infinite timestep after a failed CFL calculation. Tests
exercise nonfatal SLIC errors and verify that no-vote still succeeds.

- [x] Distinguish valid no-vote from failure in both Common Plane paths.

## 4. Make the closing-speed check scale-aware (P2)

**Locations:** [TimestepCriteria.hpp](../src/tribol/physics/timestep/TimestepCriteria.hpp#L164),
[Math.hpp](../src/tribol/utils/Math.hpp#L29).

The code compares a velocity to `1e4 * epsilon`, which has no velocity units. Changing physical units can therefore
change whether a closing pair votes. Prefer a check whose threshold has a justified velocity scale, or check for
positive closing speed and handle an unrepresentable timestep explicitly. Remove the global constant if it no longer
has a use.

- [ ] Agree on the velocity policy and test equivalent cases in different units.

## Cross-cutting review and scope reduction

- **API contract:** Verify the default inverse-mass requirement, the removal of `setTimestepScale()`, and the new
  `+infinity` no-vote result against downstream callers. See [RELEASE-NOTES.md](../RELEASE-NOTES.md#L34).
- **MFEM and MPI:** Check ranks without contact, parent true-DOF matrix transfer (including LOR), and the documented
  difference between a conservative diagonal-mass bound and an optional Lanczos estimate. See
  [TimestepCalculator.cpp](../src/tribol/physics/timestep/TimestepCalculator.cpp#L428).
- **Unrelated edits:** Revert mechanical `component`-to-`d` loop renames that do not support CFL behavior; they add
  review noise and make the names less descriptive. See
  [QuadraticEdgeGeometry.hpp](../src/tribol/geom/QuadraticEdgeGeometry.hpp#L32),
  [BasisFunction.hpp](../src/tribol/integ/BasisFunction.hpp#L514), and
  [SubdividedPairQuadratureRuleGenerator.hpp](../src/tribol/integ/SubdividedPairQuadratureRuleGenerator.hpp#L244).
- **Transfer workaround:** Keep the parallel MFEM non-EA workaround separate and remove it only after the required
  upstream MFEM fix is in the TPL. See [MfemData.cpp](../src/tribol/mesh/MfemData.cpp#L67).
- **Performance:** Residual evaluation and timestep voting each generate quadrature for the same pair list. If
  profiling shows this matters, share pair-local integration data rather than repeating the search result's expensive
  quadrature work. See [CommonPlaneFormulation.hpp](../src/tribol/physics/CommonPlaneFormulation.hpp#L184) and
  [TimestepCalculator.hpp](../src/tribol/physics/timestep/TimestepCalculator.hpp#L423).

- [ ] Review the public timestep contract and downstream uses.
- [ ] Review MPI, LOR, GPU, and higher-order configurations.
- [ ] Decide which unrelated changes to remove or isolate.
