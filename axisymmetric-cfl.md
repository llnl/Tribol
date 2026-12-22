# Contact CFL limits for axisymmetric Common Plane

**Current support.** Axisymmetric MFEM Common Plane accepts CFL data with an explicit integration convention.
`PhysicalSurface` coefficients include the revolved contact measure. `MeridionalSurface` coefficients instead use
line measure against axisymmetric mass, and Tribol applies the actual contact-point angular/radial factor. Untagged
Cartesian data is rejected for axisymmetric CFL. The calculation holds contact geometry fixed.

This proposal covers undamped, frictionless MFEM Common Plane with a kinematic penalty. Energy Mortar does not compute
timestep votes. Extending the estimate to Energy Mortar would require a separate analysis of the energy Hessian.

## Using penetration criteria today

For an [axisymmetric Common Plane scheme](src/tribol/interface/tribol.hpp), register nodal velocities and element
thicknesses on both meshes. Select the criteria on every rank before calling `update()`. CFL is selected by default.

```cpp
tribol::setTimestepCriteria(cs_id, {.current_gap = true, .velocity_projection = true, .contact_cfl = false});
tribol::enableTimestepVote(cs_id, true);
```

These criteria limit closing motion based on the gap, relative normal velocity, and meridional element thickness.
They can return infinity even when a stiff penalty imposes a finite stability limit. The host must still account for
bulk and contact stability.

## What determines the CFL vote

[ContactCflTimestepCriterion](src/tribol/physics/timestep/TimestepCriteria.hpp) estimates the undamped limit for an
active pair with the overlap geometry held fixed.

$$
\Delta t_{\mathrm{pair}} =
\frac{\beta}{\sqrt{k_n(C_1+C_2)+\max(\omega_{b,1}^2,\omega_{b,2}^2)}}.
$$

| Quantity | Meaning |
| --- | --- |
| $\beta$ | Explicit integrator stability factor, 2.0 for central difference |
| $k_n$ | Effective normal penalty per unit area per unit displacement used in the contact force |
| $C_i$ | Surface trace coefficient in area per mass, stored in `ContactCflElement::inverse_mass_per_area` |
| $\omega_{b,i}^2$ | Adjacent volume element's squared bulk frequency, stored in `bulk_frequency_squared` |

Each trace coefficient bounds how much the contact surface can move for a given mass quadratic form. The two
coefficients add because the penalty acts on relative normal displacement. Use zero for a rigid side. Two rigid sides
give no contact limit. For a local undamped bulk limit before safety factors, supply
$\omega_b^2=(\beta/\Delta t_{\mathrm{bulk}})^2$. The bulk calculation must include the axisymmetric hoop response.
A zero bulk frequency omits simultaneous bulk restoring forces from the pair estimate.

Tribol takes the minimum vote across pairs and ranks. After a successful update, the host takes the minimum of the
returned vote, the global bulk limit, and any other limits, then applies its safety factor once. The estimate freezes
the normals, overlap, and radial weights. It does not bound all coordinate derivatives of the contact residual.

## Computing an axisymmetric trace coefficient

For a volume element $e$, let $v$ contain its free displacement degrees of freedom and let $M_e$ be its contribution
to the mass used for time integration. A sufficient coefficient satisfies

$$
\sum_{q\in Q_e} w_q\,\lVert T_{e,q}v\rVert^2 \le C_e\,v^T M_e v
\qquad \text{for every } v.
$$

Here $Q_e$ includes the contact quadrature contributions supported by the element. The map $T_{e,q}$ evaluates its
displacement at the paired point on its own surface. Bounding the full displacement also bounds its component along
the unit contact normal. Use the same interpolation, constraints, and mesh transfers as the force calculation.

The physical weight is $w_q=\theta r_q w_q^{\mathrm{line}}$, where the line weight includes the overlap length
scaling. [Common Plane](src/tribol/geom/CommonPlaneEdgeMapping.hpp) uses the midpoint of the paired physical points,
so $r_q=(r_{1,q}+r_{2,q})/2$. Native quadratic subdivision retains the weight from the paired linear chords while
evaluating the displacement basis on the quadratic edges. At finite penetration, the shared radius can exceed the
radius on one side. A bound computed solely from that side's own revolved face can therefore be too small.

For a consistent mass with density $\rho$ and volume interpolation $N$, the matrices are

$$
B_e=\sum_{q\in Q_e} w_q T_{e,q}^T T_{e,q},
\qquad
M_e=\int_{\Omega_e}\rho\,\theta r\,N^T N\,dA.
$$

Use density, radius, and meridional area from the same configuration as the host mass calculation. For example,
a reference mass uses reference radius even though the contact weights use current radius. If the integrator uses
lumped mass, use that diagonal mass in the bound. Eliminate constrained degrees of freedom consistently and check
that mass is positive definite on the remaining space before solving

$$
B_e v=\lambda M_e v, \qquad C_e=\lambda_{\max}.
$$

The angular extent $\theta$ cancels when mass and surface weights use the same normalization. Changing from per-radian
to full-revolution quantities should leave the timestep unchanged. The radius generally varies over the volume and
cannot be canceled. **Do not multiply the penalty or the resulting frequency by another factor of $\theta r$.**

## Worked example for an annular element

Consider a rectangular bilinear element spanning $h\le r\le 2h$ with constant density, exact integration, consistent
mass, and contact over the entire outer face at $r=2h$. Assume zero gap and no displacement constraints. The axial
basis contributes the same mass factor on the surface and in the volume, so only the radial calculation remains.

With $x=(r-h)/h$ and radial basis $[1-x,x]$, the radial matrices per radian are

$$
M_r=\frac{\rho h^2}{12}
\begin{bmatrix}5&3\\3&7\end{bmatrix},
\qquad
B_r=2h\begin{bmatrix}0&0\\0&1\end{bmatrix}.
$$

The only nonzero generalized eigenvalue is $2h(M_r^{-1})_{22}=60/(13\rho h)$, using one-based matrix indices.
The Cartesian linear-element estimate is $4/(\rho h)$. Against a rigid side with bulk frequencies omitted, the
Cartesian timestep exceeds the axisymmetric limit by a factor of $\sqrt{15/13}$, approximately **7.4%**.
This example gives a regression value for these assumptions. Different mass lumping or constraints change the result.

## Implemented estimate and possible extension

The initial implementation preserves the two scalars per boundary element and the existing update sequence. It adds
`ContactCflDataSettings` to registration and retains each generated point's measure factor through native subdivision.
For meridional coefficients, the pair formula uses `k_n * angular_measure * r_q` in its contact contribution. This
converts the trace measure; it does not change the penalty used for force integration or rescale the bulk contribution.

```cpp
tribol::registerMfemContactCfl(
    cs_id, boundary,
    {tribol::ContactCflTraceMeasure::MeridionalSurface, {true, tribol::RadialComponent::Y, 1.0}});
```

Each active positive-weight point votes, including at zero gap. Failed quadrature and negative/nonfinite weights
invalidate the vote collectively. Empty rules and zero weights impose no contact CFL limit.

The host can retain an area/mass-style engineering estimate with a small normal-direction reference mass correction.
Using mass quadrature entries `m_q`, a degree-p Legendre basis `phi` in the reference coordinate normal to a face, and
endpoint evaluation `t_f`, form `A_e = sum_q m_q phi_q phi_q^T`. Multiply each participating face-length contribution by
`max(1, m_e * t_f^T A_e^{-1} t_f / (p+1)^2)`. This captures radial mass weighting in affine annuli without a full element
spectral solve. General curved geometry and nonseparable mass retain the approximation of the area/mass shortcut;
this initial estimate is not a certified bound for arbitrary configurations or transfers.

The following stronger construction remains a possible extension rather than a requirement of the initial estimate.

1. **Compute a conservative bound in the host.** The host knows the volume basis, mass, and constraints.
   Registration precedes contact search, so a precomputed coefficient must cover all admissible overlaps and paired
   radii until the next registration. Include combined contributions from multiple loaded faces, repeated coverage,
   and low-order refined (LOR) children. Refresh the bound when motion invalidates it. If the host cannot bound those
   contributions in advance, compute the surface matrix after pair generation and combine contributions belonging to
   the same volume element across ranks before calculating the coefficient.
2. **Reuse the existing transfer of two scalars per boundary element.** Supply
   [ContactCflElement](src/tribol/common/Parameters.hpp) entries in local parent boundary order through
   [registerMfemContactCfl()](src/tribol/interface/mfem_tribol.hpp) before `updateMfemParallelDecomposition()`.
   [UpdateContactCfl()](src/tribol/mesh/MfemData.cpp) copies the parent values to LOR children. Record which measure
   and radial direction the host bound covers. Require compatible data when the integration settings change.
3. **Validate before voting.** The current implementation requires compatible registered data in
   [validateAxisymmetricIntegration()](src/tribol/physics/ContactFormulationFactory.cpp) and validates direct
   [TimestepCalculator](src/tribol/physics/timestep/TimestepCalculator.hpp) calls. It cannot infer a trace coefficient
   from the quadrature weight alone.
4. **Distinguish invalid quadrature from zero contact area.** A valid empty rule or zero-weight point imposes no
   contact CFL limit. An active point with positive weight votes even at zero gap. Reject failed rules and negative
   or nonfinite weights before accepting a vote, including when a later point is invalid. Propagate failure across
   ranks and return a nonzero status from `update()` so the caller discards the vote.

## Verification for a stronger spectral bound

- Recover the annular coefficient above and compare a small assembled frozen-geometry system against its largest
  generalized eigenfrequency. Check that the estimated timestep does not exceed the corresponding stability limit.
- Repeat with per-radian and full-revolution normalization and both coordinate orderings. Expect the same timestep.
- Test finite radial penetration with unequal paired radii. Include an edge touching the axis, a zero-area overlap,
  an open pair, and an active zero-gap pair.
- Exercise constant and element penalties, nonmatching meshes, LOR, and native quadratic subdivision. Include a
  parent element with several loaded children to expose underestimated combined contributions.
- Change the registered data while reusing the decomposition. Verify that stale Cartesian data and invalid weights
  fail collectively, including with a rank that owns no contact pairs.
- Run the [calculator tests](src/tests/tribol_timestep_calculator.cpp) on each enabled backend and the
  [MFEM formulation tests](src/tests/tribol_mfem_common_plane_formulation.cpp) on one and multiple MPI ranks.
