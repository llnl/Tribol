# Formulation CFL review notes

Review of `feature/ebchin/formulation-cfl` against `bugfix/ebchin/par-sparse-mat-policy`. Work through the numbered
items in order; the native trace improvement in item 2 is implemented, but its MFEM and default-selection work remains.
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

**Direction:** Keep the inexpensive pair calculation and make a corrected conservative limit the default. Retain the
assembled nodal limit as an opt-in, more expensive and potentially tighter calculation. Do not switch the default flags
until the pair path supports all configurations for which voting is enabled, or has an explicit safe fallback.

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

**MFEM vector-transfer proof obligation:** For the parent penalty matrix `T^T K T`, scattering local absolute row sums
through the residual vector transfer yields a valid upper bound if the forward displacement transfer `T` has
nonnegative entries and every row sums to at most one. Even then it need not equal the assembled matrix's row sum:
absolute values taken before assembly lose cancellations between pairs and through the transfer. Check the actual
Redecomp, submesh, parent true-DOF, LOR, and higher-order transfer operators and compare the proposed vector result
against assembled bounds. Signed entries require an absolute-transfer bound or a fallback. A vector-only path can
avoid building dense pair matrices when they are not otherwise needed. Transferring parent inverse masses to Redecomp
does not by itself justify computing a pair trace there: when several Redecomp DOFs contribute to one parent true DOF,
the true-DOF gap row includes cross terms. Derive any MFEM trace bound on the actual parent true DOFs before using it.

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
- [ ] Prove a guarded vector-only MFEM row-sum bound, then compare its cost and tightness with assembly.
- [ ] Implement the chosen basis-aware bound and combine contributions at shared DOFs.
- [ ] Decide how damping, MFEM LOR, and operator-only inverse mass are handled without an unsafe silent vote.
- [ ] Test partial-overlap and shared-node cases before changing the default flags and release notes.

## 3. Keep failed timestep calculations distinct from no vote (P1)

**Locations:** [TimestepCalculator.hpp](../src/tribol/physics/timestep/TimestepCalculator.hpp#L358),
[CommonPlaneFormulation.hpp](../src/tribol/physics/CommonPlaneFormulation.hpp#L181),
[CouplingScheme.cpp](../src/tribol/mesh/CouplingScheme.cpp#L1055),
[tribol.cpp](../src/tribol/interface/tribol.cpp#L1055).

`TimestepCalculator::compute()` returns an empty optional both when no criterion votes and after reporting a validation
or eigensolver error. The formulation passes that empty value through; `CouplingScheme::apply()` interprets it as an
infinite timestep and returns success. With a nonfatal SLIC error handler, `update()` can therefore report success
after a required CFL calculation failed. The legacy Common Plane path likewise returns infinity after some errors.

**Proposed follow-up:** Represent success-without-a-vote separately from failure, and carry failure through `apply()`
and `update()`. Add tests that install a nonfatal SLIC handler and check the return code, not only the error message.

- [ ] Choose a result/status representation and cover both Common Plane paths.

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
