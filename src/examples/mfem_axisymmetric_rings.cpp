// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file mfem_axisymmetric_rings.cpp
 * @brief Compute the radial contact force and contact CFL vote for two concentric rings with a small interference.
 *
 * The meridional coordinates are (z, r). Revolving each rectangle about r = 0 gives a ring with a cylindrical
 * contact surface. The two rings have different numbers of elements along their common axial length.
 * Run with `mpirun -np 2 examples/mfem_axisymmetric_rings_ex` from the build directory.
 */

#include <cmath>
#include <iostream>
#include <limits>
#include <vector>

#include "axom/slic/core/SimpleLogger.hpp"
#include "mfem.hpp"
#include "shared/mesh/MeshBuilder.hpp"
#include "tribol/interface/mfem_tribol.hpp"
#include "tribol/interface/tribol.hpp"

namespace {

/** @brief Compare two ways of supplying the same trace bound at a fixed contact radius.
 * @param rank MPI rank in MPI_COMM_WORLD.
 * @return True if both updates succeed and give the expected radial force and timestep vote.
 */
bool checkRings( int rank )
{
  using namespace tribol;
  constexpr IndexT cs_id = 0;
  constexpr int inner_surface = 3;
  constexpr int outer_surface = 5;
  constexpr RealT bore_radius = 1.0;
  constexpr RealT thickness = 1.0;
  constexpr RealT interference = 0.01;
  constexpr RealT inner_contact_radius = bore_radius + thickness;
  constexpr RealT outer_contact_radius = inner_contact_radius - interference;
  constexpr RealT paired_radius = 0.5 * ( inner_contact_radius + outer_contact_radius );

  // SquareMesh numbers the bottom and top edges 1 and 3. Give the outer ring distinct radial boundaries so
  // attribute 3 selects only the outer wall of the inner ring and attribute 5 selects the bore of the outer ring.
  mfem::ParMesh mesh = shared::ParMeshBuilder(
      MPI_COMM_WORLD,
      shared::MeshBuilder::Unify(
          { shared::MeshBuilder::SquareMesh( 2, 1 ).scale( { 1.0, thickness } ).translate( { 0.0, bore_radius } ),
            shared::MeshBuilder::SquareMesh( 3, 1 )
                .scale( { 1.0, thickness } )
                .translate( { 0.0, outer_contact_radius } )
                .updateBdrAttrib( 1, outer_surface )
                .updateBdrAttrib( 3, 6 )
                .updateAttrib( 1, 2 ) } ) );
  mfem::H1_FECollection linear( 1, 2 );
  mfem::ParFiniteElementSpace space( &mesh, &linear, 2 );
  mfem::ParGridFunction coordinates( &space );
  mesh.GetNodes( coordinates );

  constexpr RealT mesh_penalty = 200.0;
  registerMfemCouplingScheme( cs_id, 0, 1, mesh, coordinates, { inner_surface }, { outer_surface }, SURFACE_TO_SURFACE,
                              NO_CASE, COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID );
  setMfemKinematicConstantPenalty( cs_id, mesh_penalty, mesh_penalty );
  setMfemUseCommonPlaneFormulation( cs_id, true, false );  // Calculate the residual without a Jacobian.

  // Use the same full revolution for contact and mass. CFL alone needs neither velocities nor element thickness fields.
  const AxisymmetricIntegrationOptions measure{ true, RadialComponent::Y,
                                                AxisymmetricIntegrationOptions::full_revolution };
  setAxisymmetricIntegration( cs_id, measure );
  setTimestepCriteria( cs_id, { .current_gap = false, .velocity_projection = false, .contact_cfl = true } );
  enableTimestepVote( cs_id, true );

  // For linear rectangular elements with exact mass integration, the Cartesian trace bound is 4/(density*thickness).
  // The axisymmetric mass weights the volume by angle*r. Replacing r by the smallest radius in each ring gives a
  // lower bound on its mass quadratic form and hence an upper bound on its meridional trace coefficient.
  constexpr RealT density = 1.0;
  const RealT trace = 4.0 / ( density * thickness * measure.angular_measure );
  const RealT inner_trace = trace / bore_radius;
  const RealT outer_trace = trace / outer_contact_radius;
  const RealT radial_factor = measure.angular_measure * paired_radius;

  // Select the outer ring's radial true DOFs once so shared nodes contribute only once to the force sum.
  mfem::Array<int> boundary_marker( mesh.bdr_attributes.Max() );
  boundary_marker = 0;
  boundary_marker[outer_surface - 1] = 1;
  mfem::Array<int> radial_dofs;
  space.GetEssentialTrueDofs( boundary_marker, radial_dofs, 1 );

  bool passed = true;
  for ( const auto trace_measure :
        { ContactCflTraceMeasure::MeridionalSurface, ContactCflTraceMeasure::PhysicalSurface } ) {
    // Here the paired radius is constant. Include angle*r in PhysicalSurface data only, since Tribol applies it
    // at each quadrature point for MeridionalSurface data. Zero bulk frequency requests a contact-only estimate.
    const bool meridional = trace_measure == ContactCflTraceMeasure::MeridionalSurface;
    const RealT scale = meridional ? 1.0 : radial_factor;
    std::vector<ContactCflElement> boundary( mesh.GetNBE(), { 0.0, 0.0 } );
    for ( int i = 0; i < mesh.GetNBE(); ++i ) {
      const int attribute = mesh.GetBdrAttribute( i );
      if ( attribute == inner_surface ) {
        boundary[i].inverse_mass_per_area = scale * inner_trace;
      } else if ( attribute == outer_surface ) {
        boundary[i].inverse_mass_per_area = scale * outer_trace;
      }
    }
    registerMfemContactCfl( cs_id, boundary, { trace_measure, measure } );
    updateMfemParallelDecomposition();
    RealT dt = 1.0;
    if ( update( 0, 0.0, dt ) != 0 ) {
      passed = false;
      break;
    }

    // Physical force is the negative residual. Sum outward radial components over the outer ring's bore.
    const auto residual = getMfemContactResidual( cs_id );
    const auto* entries = residual.HostRead();
    double force = 0.0;
    for ( const int dof : radial_dofs ) {
      force -= entries[dof];
    }
    MPI_Allreduce( MPI_IN_PLACE, &force, 1, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
    if ( rank == 0 ) {
      std::cout << ( meridional ? "MeridionalSurface" : "PhysicalSurface" ) << "  radial force = " << force
                << "  contact CFL vote = " << dt << '\n';
    }

    // Equal penalties in series give half the mesh penalty. The cylinder has unit axial length, and the default
    // central difference stability factor is 2. Both trace conventions must reproduce these values.
    const RealT penalty = 0.5 * mesh_penalty;
    const RealT expected_force = penalty * interference * radial_factor;
    const RealT expected_dt = 2.0 / std::sqrt( penalty * radial_factor * ( inner_trace + outer_trace ) );
    const RealT tolerance = std::sqrt( std::numeric_limits<RealT>::epsilon() );
    passed = passed && std::abs( force - expected_force ) <= tolerance * expected_force &&
             std::abs( dt - expected_dt ) <= tolerance * expected_dt;
  }
  finalize();
  return passed;
}

}  // namespace

/** @brief Run the two-ring contact calculation on all MPI ranks.
 * @param argc Number of command-line arguments.
 * @param argv Command-line arguments passed to MPI.
 * @return Zero on success or one if the contact calculation or either comparison fails.
 */
int main( int argc, char** argv )
{
  MPI_Init( &argc, &argv );
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  axom::slic::SimpleLogger logger;
  axom::slic::setIsRoot( rank == 0 );
  const bool passed = checkRings( rank );
  MPI_Finalize();
  return passed ? 0 : 1;
}
