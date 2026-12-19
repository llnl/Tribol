# Axisymmetric contact integration

Axisymmetric integration is an optional measure for contact in a two-dimensional meridional plane. It is supported
by MFEM ContactFormulation-based Common Plane, including LOR and native quadratic subdivision, and by both nodal and
quadrature-point Energy Mortar. Cartesian line integration remains the default. Legacy Common Plane and other contact
methods do not support this option.

`setAxisymmetricIntegration(cs_id, enabled, radial_component, angular_measure)` changes the measure from `ds` to
`angular_measure * r * ds`. Select radial component 0 for `(r, z)` coordinates or 1 for `(z, r)`. The symmetry axis must
be at zero in that coordinate. The default angular measure is a full revolution, `2*pi`; use `1.0` for quantities per
radian, or another positive finite angular extent for a sector. The caller's bulk mass, forces, and energies must use
the same angular normalization. Spherical measures are not supplied by this option.

For a registered MFEM Common Plane scheme with constant penalties:

```cpp
tribol::setMfemUseCommonPlaneFormulation(cs_id, true, false); // Residual only.
tribol::setAxisymmetricIntegration(cs_id, true, 1, 1.0);     // (z, r), per radian.
tribol::updateMfemParallelDecomposition();
tribol::update(cycle, time, dt);
auto residual = tribol::getMfemContactResidual(cs_id);
```

The same measure supports Common Plane element penalty. Register reference coordinates and material modulus as for
Cartesian element penalty; its thickness remains a meridional length and its penalty remains pressure per displacement.
For Energy Mortar, select the desired enforcement location and register its usual penalty or multiplier data before
setting the measure. Its existing Enzyme requirement is unchanged.

## Integration and derivatives

Search, gaps, normals, and degrees of freedom remain in the meridional plane. Common Plane uses the current radius on
the common integration line, shared by both surfaces. Native quadratic Common Plane uses the same subelement common
line that supplies its physical line measure. Energy Mortar uses the current radius on geometry1, whose edge supplies
its integration measure. These radii can differ at finite penetration.

The radius is calculated inside pair evaluation, so coordinate derivatives include changes in radius. Energy Mortar
differentiates the weighted energy; its residual includes the contribution from changing the integration measure.
Nodal weighted gap and tributary area use the same measure, preserving normalized gap units and contact pressure units.
Choose sufficient quadrature order for the additional radius factor; exactness is still limited by geometry and the
contact integrand.

Edges may touch the axis and edges entirely on it have zero integration measure. Negative or nonfinite radii produce
`QuadratureStatus::InvalidGeometry`; no reflection or clamping is applied. Quadratic edges are checked over their entire
parametric interval, including interior radial minima. Invalid integration-surface radii are rejected too, including
Energy Mortar's smoothed interval if it extends below zero radius.

Changing the measure releases the formulation and its cached results; the next `update()` rebuilds it. Set identical
configuration on every rank. Disable axisymmetric integration before switching Common Plane to the legacy implementation.

## Timestep voting

Axisymmetric contact CFL voting is not supported. A valid CFL estimate requires a trace bound for the revolved surface
measure against the corresponding axisymmetric mass; multiplying quadrature weights does not establish that bound.
Enabling CFL voting with this measure reports an error rather than producing a Cartesian estimate.

Penetration criteria remain available. Before enabling voting, select criteria with `contact_cfl=false`, for example:

```cpp
tribol::setTimestepCriteria(cs_id, {.current_gap = true, .velocity_projection = true, .contact_cfl = false});
tribol::enableTimestepVote(cs_id, true);
```

Register the velocities and element thicknesses required by those criteria. The default criterion selection includes
CFL, so it must be changed explicitly for axisymmetric voting.
