# A local CFL estimate for Common Plane penalty contact

An explicit host can limit the timestep using the normal penalty stiffness and two scalars per surface element.
Tribol combines each active pair's contact frequency with the bulk frequencies **at that pair**. The host keeps
its global bulk limit. A high-frequency wave mode far from contact then limits the step only once.

## Host interface

Register frictionless Common Plane with kinematic penalty enforcement. Supply a
`ContactCflElement` for each face. CFL voting rejects rate penalties and tangential damping.

| Field | Meaning |
| --- | --- |
| `inverse_mass_per_area` | Trace coefficient $\tau$ in area per mass (length per mass in 2D). Zero for rigid sides. |
| `bulk_frequency_squared` | Adjacent volume element’s squared angular frequency $b$. Defaults to zero. |

For example, for a unit-density affine quadratic quadrilateral of unit thickness, the single-edge coefficient is
9.0. An adjacent element with an unscaled central-difference wave limit of 0.5 has $b=(2/0.5)^2=16$.
Use the order of the volume displacement space and the mass used by the host. For Lagrangian motion with a fixed
reference mass and changing surface area, use consistent measures. For example, on an affine element with constant
current density, $1/(\rho h)$ equals current face area divided by element mass.

```cpp
// Uniform example. For heterogeneous meshes, fill each boundary entry from its adjacent volume element.
std::vector<tribol::ContactCflElement> boundary( mesh.GetNBE(), { 9.0, 16.0 } );
tribol::registerMfemContactCfl( cs_id, boundary );
tribol::setTimestepCriteria( cs_id, { .current_gap = false, .velocity_projection = false, .contact_cfl = true } );
tribol::enableTimestepVote( cs_id, true );
tribol::updateMfemParallelDecomposition( contact_ranks );

tribol::RealT vote = global_bulk_limit;
if ( tribol::update( cycle, time, vote ) != 0 ) {
  throw std::runtime_error( "Contact update failed" );
}
const auto dt = safety_factor * std::min( global_bulk_limit, vote );
```

MFEM registration copies entries in local parent boundary element order. Initialize unused entries to zero.
Each low-order refined (LOR) child inherits its parent's values. Repeat registration and the decomposition
update when values change, even if the decomposition can be reused. Both fields travel together.

For native meshes call `registerContactCfl(mesh_id, field)` for each mesh in surface element connectivity order.
Keep the referenced storage accessible to the execution backend. Register again after replacing arrays, reordering
elements or registering the mesh again. Call the same functions on all participating ranks, including empty ranks.

Voting is off by default. Enabling it selects all three criteria unless configured otherwise. The example selects
only contact CFL. Current-gap and velocity-projection votes also require velocities and element thicknesses.
Use `setExplicitIntegratorStabilityFactor(cs_id, C)` to change the default central-difference coefficient of 2.

The incoming timestep is used for velocity projection. With voting enabled, `update()` returns the **uncapped**
minimum vote across schemes, which can exceed the incoming timestep. Open contact and two rigid sides give no
CFL vote. For direct formulation calls, set `ContactFormulationInputs::compute_time_step` and supply `dt`.
A successful calculation returns positive infinity if no criterion votes. Invalid active fields (negative or
nonfinite), incorrect field lengths and unrepresentable limits report an error. On failure discard the step.
With nonfatal logging, `update()` returns a nonzero error code and a failed formulation vote leaves `time_step`
empty with `time_step_failed` set.

## Why use a trace coefficient?

Freeze the current overlap geometry, activation, basis evaluations and normals. For displacement increment $u$,
the normal penalty matrix has quadratic form

$$
u^T K_c u = \int_{\Gamma_c} k_p [(u_1-u_2)\cdot n]^2 \,dA .
$$

Here $k_p$ is the effective stiffness per unit area used in the force calculation. For each adjacent element $e$,
choose a coefficient that bounds the surface displacement using its local consistent mass $M_e$,

$$
\int_{F_e}|u|^2\,dA \le \tau_e u_e^T M_e u_e .
$$

For a single face of an affine tensor-product element of order $p$ with constant density $\rho$, normal height
$h$ (volume divided by face area), and exact integration, use

$$
\tau_e = \frac{(p+1)^2}{\rho h}.
$$

This scales the reference face constant by the surface-to-volume Jacobian ratio. See
[Chan et al., Section 3.2, Table 2](https://arxiv.org/pdf/1507.02557#page=19).
For other elements the largest generalized eigenvalue of the surface mass matrix relative to the volume mass
matrix gives a coefficient. Express both on the same volume degrees of freedom, including any displacement
transfer to the contact surface. Reference element values can often be tabulated.

For positive coefficients, weighted Cauchy–Schwarz bounds the squared normal jump by
$(\tau_1+\tau_2)(|u_1|^2/\tau_1+|u_2|^2/\tau_2)$. A rigid side contributes zero displacement.
For each active pair Tribol therefore calculates

$$
s_{12}=\max(b_1,b_2)+ k_p(\tau_1+\tau_2),\qquad
\Delta t = \min\left(\Delta t_{\rm bulk},\frac{C}{\sqrt{\max_{12} s_{12}}}\right).
$$

To see why a maximum works, let $S$ bound all pair values and all bulk squared frequencies. On each side of
each pair the factor $k_p(\tau_1+\tau_2)$ is at most $S-b_e$. Sum the weighted jump bound over contact, then
apply the trace inequality once per element. This bounds contact energy by the sum of
$(S-b_e)u_e^T M_e u_e$. Adding the bulk contribution bounded by $b_e u_e^T M_e u_e$ gives the desired bound
relative to the assembled mass. Shared degrees of freedom are allowed. This argument requires compatible bulk
bounds and a trace inequality covering **all** contact contributions on each volume element.

Disjoint overlaps partitioning a face need no extra overlap fraction. A tiny overlap can make this estimate
conservative. For multiple loaded faces, repeated coverage or multiple schemes, supply coefficients covering
their combined surface measure. Using the single-face formula independently can underestimate the frequency.
Curvature, varying density, approximate mass inversion, contact quadrature and LOR transfer can also change the
coefficient. Check the discrete trace inequality for the actual operators before treating the estimate as a bound.

## Combining with a hydrodynamics timestep

Use the local wave contribution before safety factors. Apply any safety factor once. Keep advection, artificial
viscosity, contact damping and other restrictions consistent with the host integrator. The energy argument
assumes symmetric positive semidefinite bulk and contact contributions and a common mass. It does not establish
stability for a general hydrodynamic update, evolving activation, or rate-dependent forces.

If only a global bulk limit is available, set $b=0$ and disable the penetration criteria to obtain the
contact limit alone. For compatible undamped limits with the same $C$, combine them as

$$
\Delta t=(\Delta t_b^{-2}+\Delta t_c^{-2})^{-1/2}.
$$

Taking only the smaller separate limit can miss simultaneous restoring forces. Adding global squared frequencies
can instead overrestrict the step. For a global bulk limit of 1, local bulk limit of 2 and contact limit of 1.5,
the global combination gives 0.832. The local combination gives 1.2 at contact and preserves the global step of 1.

## Comparison with other estimates

A rigid-face spring estimate misses deformation modes and partially constrained faces. Absolute row sums with a
diagonal inverse mass can bound a lumped-mass calculation. Substituting lumped mass changes the frequencies for a
consistent-mass host. Lanczos on the assembled frozen penalty matrix with the actual inverse mass is a useful
reference, although it requires repeated mass solves and can underestimate the largest eigenvalue.

A small comparison with the experimental Lanczos implementation used two aligned quadratic rectangles of width 1,
height 1.01, unit density, effective penalty 4 and $C=2$. Direct quadratic integration gave 0.23688 for both
methods. LOR factors 2 and 8 gave Lanczos estimates of 0.29011 and 0.24274 respectively. The parent trace estimate
remained 0.23688. These results illustrate the effect of transfer on one patch. Validate against the coupled
spectrum for representative host meshes, especially partial contact, distortion and several loaded faces.
