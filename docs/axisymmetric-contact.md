# Axisymmetric contact integration

Axisymmetric integration is an optional measure for contact in a two-dimensional meridional plane. It is supported
by MFEM ContactFormulation-based Common Plane, including LOR and native quadratic subdivision, and by both nodal and
quadrature-point Energy Mortar. Cartesian line integration remains the default. Legacy Common Plane and other contact
methods do not support this option.

`setAxisymmetricIntegration(cs_id, options)` accepts an `AxisymmetricIntegrationOptions` struct (`enabled`,
`radial_component`, `angular_measure`) and changes the measure from `ds` to `angular_measure * r * ds`. Select radial
component 0 for `(r, z)` coordinates or 1 for `(z, r)`. The symmetry axis must be at zero in that coordinate. The
default angular measure is a full revolution, `2*pi`; use `1.0` for quantities per radian, or another positive finite
angular extent for a sector. The caller's bulk mass, forces, and energies must use the same angular normalization.
Spherical measures are not supplied by this option.

For a registered MFEM Common Plane scheme with constant penalties:

```cpp
tribol::setMfemUseCommonPlaneFormulation(cs_id, true, false); // Residual only.
tribol::setAxisymmetricIntegration(cs_id, {.enabled = true, .radial_component = 1, .angular_measure = 1.0});
tribol::updateMfemParallelDecomposition();
tribol::update(cycle, time, dt);
auto residual = tribol::getMfemContactResidual(cs_id);
```

The same measure supports Common Plane element penalty. Register reference coordinates and material modulus as for
Cartesian element penalty; its thickness remains a meridional length and its penalty remains pressure per displacement.
For Energy Mortar, select the desired enforcement location and register its usual penalty or multiplier data before
setting the measure. Its existing Enzyme requirement is unchanged.

## Integration and derivatives

Search, gaps, normals, and degrees of freedom remain in the meridional plane. Common Plane evaluates the current radius
at the midpoint of the two paired physical points on geometry1 and geometry2, which traces a shared line parallel to the
common line inside the convex hull of both edges. Native quadratic Common Plane uses the linear subelement chord
midpoint consistent with each subelement's physical line measure. Energy Mortar uses the current radius on geometry1,
whose edge supplies its integration measure. These radii can differ at finite penetration.

The radius is calculated inside pair evaluation, so coordinate derivatives include changes in radius. Energy Mortar
differentiates the weighted energy; its residual includes the contribution from changing the integration measure.
Nodal weighted gap and tributary area use the same measure, preserving normalized gap units and contact pressure units.
Choose sufficient quadrature order for the additional radius factor; exactness is still limited by geometry and the
contact integrand.

Edges may touch the axis and edges entirely on it have zero integration measure. Finite negative radii emit a SLIC
warning without clamping or reflection; nonfinite radii produce `QuadratureStatus::InvalidGeometry`. Quadratic edges
are checked over their entire parametric interval, including interior radial minima. Integration-surface endpoints and
quadrature points are checked too.

Changing the measure releases the formulation and its cached results; the next `update()` rebuilds it. Set identical
configuration on every rank. Cross-setting compatibility (method, 2D MFEM mesh, and timestep criteria) is validated in
`init()` and `update()`, so configuration setters may be called in any order.

## Timestep voting

Axisymmetric contact CFL voting is not supported. A valid CFL estimate requires a trace bound for the revolved surface
measure against the corresponding axisymmetric mass; multiplying quadrature weights does not establish that bound.
Enabling CFL voting with this measure reports an error rather than producing a Cartesian estimate.

Common Plane penetration criteria remain available (Energy Mortar does not compute timestep votes). Select criteria
with `contact_cfl=false` before calling `update()`, for example:

```cpp
tribol::setTimestepCriteria(cs_id, {.current_gap = true, .velocity_projection = true, .contact_cfl = false});
tribol::enableTimestepVote(cs_id, true);
```

Register the velocities and element thicknesses required by those criteria. The default criterion selection includes
CFL, so it must be changed explicitly for axisymmetric voting.
