// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Verify public Common Plane formulation configuration and assembly with MFEM meshes.
 *
 * Tests cover formulation selection and rebuilding, residual and Jacobian modes, quadrature and penalty settings,
 * quadratic 2D meshes evaluated without low-order refinement (and restoring LOR when disabled), and MPI ranks without
 * contact elements. CFL tests check active pairs, local bulk frequencies and transfer of parent data to linear,
 * LOR and native quadratic contact meshes under Cartesian and axisymmetric integration. Two concentric rings check
 * that physical and meridional trace coefficients give the same radial force and CFL vote.
 * Element-penalty cases check reference thickness, modulus sampling across subdivision modes and agreement
 * with the legacy response. Pair-level quadrature and derivatives are tested separately.
 */
#include <algorithm>
#include <cmath>
#include <initializer_list>
#include <vector>
#include <limits>
#include "gtest/gtest.h"
#include "SlicErrorTest.hpp"
#include "ExecutionTest.hpp"
#include "axom/slic/core/SimpleLogger.hpp"
#include "mfem.hpp"
#include "shared/mesh/MeshBuilder.hpp"
#include "tribol/interface/tribol.hpp"
#include "tribol/interface/mfem_tribol.hpp"
#include "tribol/mesh/CouplingScheme.hpp"
#include "tribol/physics/CommonPlaneFormulation.hpp"
#include "tribol/enforcement/PenaltyStiffness.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/integ/QuadratureRuleGeneratorFactory.hpp"
#include "tribol/search/CoarseSearchFactory.hpp"
#include "tribol/search/ProjectedEdgeSearch.hpp"

namespace {
using namespace tribol;

constexpr int one_point_polynomial_order = EdgeQuadratureRuleGenerator<1>::polynomial_order;
constexpr int two_point_polynomial_order = EdgeQuadratureRuleGenerator<2>::polynomial_order;
constexpr int three_point_polynomial_order = EdgeQuadratureRuleGenerator<3>::polynomial_order;

#ifdef TRIBOL_USE_ENZYME
/**
 * @brief Check whether a factory result contains the requested Common Plane Gauss rule.
 * @tparam NumPoints Number of Gauss points in the expected concrete formulation.
 * @param formulation Factory-created formulation.
 * @return True when the concrete formulation contains the expected rule generator.
 */
template <int NumPoints>
bool usesCommonPlaneRule( const ContactFormulation* formulation )
{
  using RuleGenerator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<NumPoints>>;
  using Expected =
      CommonPlaneFormulation<ExecutionMode::Sequential, RuleGenerator, CommonPlaneGap, ResidualAndJacobian>;
  return dynamic_cast<const Expected*>( formulation ) != nullptr;
}
#endif

/** @brief Register contact between boundaries divided into two and three edges for each supported rule. */
class MfemCommonPlaneTest : public testing::TestWithParam<int> {
 protected:
  static constexpr IndexT coupling_scheme_id = 0;

  /** @brief Create two bodies whose opposing boundaries use two and three edges and overlap by 0.01. */
  void SetUp() override
  {
    constexpr int lower_boundary_edge_count = 2;
    constexpr int upper_boundary_edge_count = 3;
    constexpr int vertical_element_count = 1;
    constexpr int upper_contact_boundary_attribute = 5;
    constexpr int upper_noncontact_boundary_attribute = 6;
    constexpr int upper_body_attribute = 2;
    // The lower unit square has two elements across its top contact boundary. The upper unit square has three elements
    // across its bottom boundary and starts at y=0.99, so it penetrates the lower body's top at y=1.0 by 0.01. Renaming
    // the upper boundary and volume attributes keeps its contact edge, noncontact top edge, and body distinct after the
    // two meshes are unified.
    parent_mesh_ = std::make_unique<mfem::ParMesh>( static_cast<const mfem::ParMesh&>( shared::ParMeshBuilder(
        MPI_COMM_WORLD, shared::MeshBuilder::Unify(
                            { shared::MeshBuilder::SquareMesh( lower_boundary_edge_count, vertical_element_count ),
                              shared::MeshBuilder::SquareMesh( upper_boundary_edge_count, vertical_element_count )
                                  .translate( { 0.0, 0.99 } )
                                  .updateBdrAttrib( 1, upper_contact_boundary_attribute )
                                  .updateBdrAttrib( 3, upper_noncontact_boundary_attribute )
                                  .updateAttrib( 1, upper_body_attribute ) } ) ) ) );
    constexpr int spatial_dim = 2;
    constexpr int linear_order = 1;
    coordinate_collection_ = std::make_unique<mfem::H1_FECollection>( linear_order, spatial_dim );
    coordinate_space_ = std::make_unique<mfem::ParFiniteElementSpace>( parent_mesh_.get(), coordinate_collection_.get(),
                                                                       spatial_dim, mfem::Ordering::byVDIM );
    coordinates_ = std::make_unique<mfem::ParGridFunction>( coordinate_space_.get() );
    parent_mesh_->GetNodes( *coordinates_ );
    registerScheme( ExecutionMode::Sequential );
  }
  /** @brief Register the two-body contact configuration and fixed penalties. @param execution_mode Requested backend.
   */
  void registerScheme( ExecutionMode execution_mode )
  {
    constexpr IndexT lower_mesh_id = 0;
    constexpr IndexT upper_mesh_id = 1;
    constexpr int lower_contact_boundary_attribute = 3;
    constexpr int upper_contact_boundary_attribute = 5;
    registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, *parent_mesh_, *coordinates_,
                                { lower_contact_boundary_attribute }, { upper_contact_boundary_attribute },
                                SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID,
                                execution_mode );
    constexpr RealT lower_mesh_penalty = 2.0;
    constexpr RealT upper_mesh_penalty = 6.0;
    setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );
  }
  /** @brief Release coupling data before destroying the parent mesh and coordinate field it references. */
  void TearDown() override { finalize(); }
  /** @brief Enable the formulation and select the requested reference degree.
   * @param compute_jacobian Whether to calculate df_dx as well as the residual. */
  void enableCommonPlaneFormulation( bool compute_jacobian = true )
  {
    setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, compute_jacobian );
    setQuadratureOrder( coupling_scheme_id, GetParam() );
  }
  /** @brief Request only the CFL criterion so the test needs no velocity or element thickness.
   * @param boundary Trace and bulk data indexed by local parent boundary element.
   * @param convention Trace measure and integration options used for the boundary data.
   */
  void enableContactCfl( const std::vector<ContactCflElement>& boundary, ContactCflDataConvention convention = {} )
  {
    registerMfemContactCfl( coupling_scheme_id, { boundary.data(), boundary.size() }, convention );
    setTimestepCriteria( coupling_scheme_id, { .current_gap = false, .velocity_projection = false } );
    enableTimestepVote( coupling_scheme_id, true );
  }
  /** @brief Refresh geometry on one contact rank and compute the current residual. */
  void redecomposeAndUpdate()
  {
    constexpr int contact_rank_count = 1;
    updateMfemParallelDecomposition( contact_rank_count, true );
    RealT dt = 1.0;
    ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  }
  /** @brief Return the registered coupling scheme. @return Scheme zero, valid for this fixture's lifetime. */
  CouplingScheme& couplingScheme() { return CouplingSchemeManager::getInstance().at( coupling_scheme_id ); }
  /** @brief Calculate a distributed vector norm. @param v Distributed true-DOF vector. @return Global Euclidean norm.
   */
  RealT parallelL2Norm( const mfem::Vector& v ) { return std::sqrt( mfem::InnerProduct( MPI_COMM_WORLD, v, v ) ); }
  /** @brief Mark the upper body's finite-element nodes. @return One at upper-body nodes and zero elsewhere. */
  mfem::Array<int> upperBodyNodes() const
  {
    constexpr int upper_body_attribute = 2;
    mfem::Array<int> upper_nodes( coordinate_space_->GetNDofs() );
    upper_nodes = 0;
    for ( int element = 0; element < parent_mesh_->GetNE(); ++element ) {
      if ( parent_mesh_->GetAttribute( element ) != upper_body_attribute ) {
        continue;
      }
      mfem::Array<int> nodes;
      coordinate_space_->GetElementDofs( element, nodes );
      for ( const auto node : nodes ) {
        upper_nodes[node] = 1;
      }
    }
    return upper_nodes;
  }
  std::unique_ptr<mfem::ParMesh> parent_mesh_;  ///< Parent mesh referenced by the registered coupling scheme.
  std::unique_ptr<mfem::H1_FECollection> coordinate_collection_;   ///< Linear coordinate basis.
  std::unique_ptr<mfem::ParFiniteElementSpace> coordinate_space_;  ///< Vector coordinate FE space on the parent mesh.
  std::unique_ptr<mfem::ParGridFunction> coordinates_;             ///< Current coordinates on the parent mesh.
};

// Unequal face coefficients on nonmatching surfaces must use the larger adjacent bulk frequency only once.
// Refresh the data without forcing a new decomposition and check both force calculations.
TEST_P( MfemCommonPlaneTest, combines_bulk_and_contact_frequencies_on_active_pairs )
{
  enableCommonPlaneFormulation( false );
  std::vector<ContactCflElement> boundary( parent_mesh_->GetNBE() );
  for ( int i = 0; i < parent_mesh_->GetNBE(); ++i ) {
    boundary[i] =
        parent_mesh_->GetBdrAttribute( i ) == 3 ? ContactCflElement{ 4.0, 9.0 } : ContactCflElement{ 2.0, 16.0 };
  }
  enableContactCfl( boundary );
  updateMfemParallelDecomposition( 1, true );
  RealT dt = 1.0;
  ASSERT_EQ( update( 0, 0.0, dt ), 0 );
  constexpr RealT penalty = 1.5;
  EXPECT_NEAR( dt, 2.0 / std::sqrt( 16.0 + penalty * ( 4.0 + 2.0 ) ), 1.0e-12 );
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
  dt = 0.1;
  ASSERT_EQ( update( 1, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, 0.4, 1.0e-12 );

  for ( auto& value : boundary ) {
    value = { 4.0 };
  }
  registerMfemContactCfl( coupling_scheme_id, { boundary.data(), boundary.size() } );
  setExplicitIntegratorStabilityFactor( coupling_scheme_id, 1.0 );
  updateMfemParallelDecomposition( 1 );
  dt = 1.0;
  ASSERT_EQ( update( 2, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, 1.0 / std::sqrt( penalty * 8.0 ), 1.0e-12 );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  updateMfemParallelDecomposition( 1, true );
  dt = 1.0;
  ASSERT_EQ( update( 3, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, 1.0 / std::sqrt( penalty * 8.0 ), 1.0e-12 );
  enableTimestepVote( coupling_scheme_id, false );
  dt = 1.0;
  ASSERT_EQ( update( 4, 0.0, dt ), 0 );
  EXPECT_EQ( dt, 1.0 );
}

#ifdef TRIBOL_USE_ENZYME
// Jacobian evaluation returns the same activation as residual evaluation, including at zero gap.
TEST_P( MfemCommonPlaneTest, cfl_with_jacobian_at_zero_gap )
{
  enableCommonPlaneFormulation();
  const auto upper = upperBodyNodes();
  for ( int i = 0; i < upper.Size(); ++i ) {
    if ( upper[i] ) {
      ( *coordinates_ )[coordinate_space_->DofToVDof( i, 1 )] += 0.01;
    }
  }
  std::vector<ContactCflElement> boundary( parent_mesh_->GetNBE(), { 4.0 } );
  enableContactCfl( boundary );
  updateMfemParallelDecomposition( 1, true );
  RealT dt = 1.0;
  ASSERT_EQ( update( 0, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, 2.0 / std::sqrt( 1.5 * 8.0 ), 1.0e-12 );
  EXPECT_TRUE( couplingScheme().getContactFormulationResult().df_dx );
}
#endif

// Moving the upper body away must clear the previous CFL vote even if the search still finds nearby pairs.
TEST_P( MfemCommonPlaneTest, opening_clears_contact_cfl )
{
  enableCommonPlaneFormulation( false );
  std::vector<ContactCflElement> boundary( parent_mesh_->GetNBE(), { 4.0 } );
  enableContactCfl( boundary );
  redecomposeAndUpdate();
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
  const auto upper = upperBodyNodes();
  for ( int i = 0; i < upper.Size(); ++i ) {
    if ( upper[i] ) {
      ( *coordinates_ )[coordinate_space_->DofToVDof( i, 1 )] += 0.1;
    }
  }
  redecomposeAndUpdate();
  EXPECT_TRUE( std::isinf( couplingScheme().getContactFormulationResult().time_step.value_or( 0.0 ) ) );
}

// A unit-density quadratic parent of unit thickness has trace coefficient nine on either side.
// Subdividing each edge must preserve the parent estimate regardless of the number of contact intervals.
TEST_P( MfemCommonPlaneTest, quadratic_parent_cfl_survives_subdivision )
{
  finalize();
  constexpr int order = 2;
  parent_mesh_->SetCurvature( order );
  coordinates_.reset();
  coordinate_space_.reset();
  coordinate_collection_ = std::make_unique<mfem::H1_FECollection>( order, 2 );
  coordinate_space_ =
      std::make_unique<mfem::ParFiniteElementSpace>( parent_mesh_.get(), coordinate_collection_.get(), 2 );
  coordinates_ = std::make_unique<mfem::ParGridFunction>( coordinate_space_.get() );
  parent_mesh_->GetNodes( *coordinates_ );
  registerScheme( ExecutionMode::Sequential );
  enableCommonPlaneFormulation( false );
  constexpr RealT trace = ( order + 1.0 ) * ( order + 1.0 );
  std::vector<ContactCflElement> boundary( parent_mesh_->GetNBE(), { trace } );
  enableContactCfl( boundary );
  // Compare LOR transfer with quadrature subdivision on the quadratic parent edges.
  for ( bool use_subdivision : { false, true } ) {
    if ( use_subdivision ) {
      enableQuadratureSubdivision( coupling_scheme_id, true );
    }
    updateMfemParallelDecomposition( 1, true );
    RealT dt = 1.0;
    ASSERT_EQ( update( 0, 0.0, dt ), 0 );
    EXPECT_NEAR( dt, 2.0 / std::sqrt( 1.5 * 2.0 * trace ), 1.0e-12 );
  }
}

// The composed calculation builds pair geometry directly and must not allocate legacy face or method data.
TEST_P( MfemCommonPlaneTest, update_does_not_allocate_legacy_geometry )
{
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  EXPECT_EQ( couplingScheme().getMethodData(), nullptr );
  EXPECT_EQ( couplingScheme().getNumTotalNodes(), couplingScheme().getMesh1().numberOfNodes() );
  for ( auto* mesh : { &couplingScheme().getMesh1(), &couplingScheme().getMesh2() } ) {
    EXPECT_TRUE( mesh->getView().getElementAreas().empty() );
    EXPECT_TRUE( mesh->getView().getElementCentroids().empty() );
    EXPECT_TRUE( mesh->getView().getElementNormals().empty() );
  }
}

// Residual-only assembly must preserve nonmatching nodal loads and MPI transfers without Jacobian resources.
TEST_P( MfemCommonPlaneTest, residual_only_matches_legacy_without_matrix_transfers )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  redecomposeAndUpdate();
  mfem::Vector legacy_local_residual( coordinate_space_->GetVSize() );
  legacy_local_residual = 0.0;
  getMfemResponse( coupling_scheme_id, legacy_local_residual );
  mfem::Vector legacy_true_residual( coordinate_space_->GetTrueVSize() );
  coordinate_space_->GetProlongationMatrix()->MultTranspose( legacy_local_residual, legacy_true_residual );

  enableCommonPlaneFormulation( false );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  redecomposeAndUpdate();
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().residual );
  EXPECT_FALSE( couplingScheme().getContactFormulationResult().df_dx );
  EXPECT_FALSE( getMfemDfDx( coupling_scheme_id ) );
  auto residual_difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  EXPECT_GT( parallelL2Norm( residual_difference ), 0.0 );
  residual_difference += legacy_true_residual;
  EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );

  setMfemKinematicPenaltyScale( coupling_scheme_id, 2.0, 2.0 );
  redecomposeAndUpdate();
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  auto scaled_residual_difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  scaled_residual_difference.Add( 2.0, legacy_true_residual );
  EXPECT_LT( parallelL2Norm( scaled_residual_difference ), residual_tolerance );
}

// Required getters must diagnose invalid requests even when this rank is excluded from root logging.
TEST_P( MfemCommonPlaneTest, invalid_getters_on_nonroot )
{
  const bool was_root = axom::slic::isRoot();
  axom::slic::setIsRoot( false );
  EXPECT_SLIC_ERROR( getMfemContactResidual( coupling_scheme_id + 1 ) );
  EXPECT_SLIC_ERROR( getMfemContactMultiplier( coupling_scheme_id + 1 ) );
  EXPECT_SLIC_ERROR( getMfemContactMultiplier( coupling_scheme_id ) );
  axom::slic::setIsRoot( was_root );
}

// The fixture places the lower square's top boundary at y = 1.0 and the upper square's bottom boundary at y = 0.99
// across x in [0, 1] (penetration 0.01, series penalty 2*6/(2+6) = 1.5, uniform pressure 0.015). Verify constant-r
// scaling in (z, r), full-revolution 2*pi scaling, disk integration in (r, z), MPI rank invariance, and Cartesian
// restoration when disabled.
TEST_P( MfemCommonPlaneTest, axisymmetric_registration_rebuilds_and_preserves_force_normalization )
{
  constexpr auto radial_component_x = RadialComponent::X;  // (r, z) coordinates: x is radius, y is axial.
  constexpr auto radial_component_y = RadialComponent::Y;  // (z, r) coordinates: y is radius, x is axial.
  constexpr int y_component = 1;
  constexpr RealT per_radian = 1.0;
  // Midpoint radius of the two parallel horizontal contact boundaries: 0.5 * (1.0 + 0.99) = 0.995.
  constexpr RealT interface_midpoint_radius = 0.995;
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  const auto cartesian_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();

  // With r = y (constant along the interface), per-radian axisymmetric residuals equal 0.995 * cartesian_residual.
  setAxisymmetricIntegration(
      coupling_scheme_id, { .enabled = true, .radial_component = radial_component_y, .angular_measure = per_radian } );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  redecomposeAndUpdate();
  auto difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  difference.Add( -interface_midpoint_radius, cartesian_residual );
  EXPECT_LT( parallelL2Norm( difference ), 1.0e-11 );

  // Default angular_measure is full_revolution (2*pi), scaling the residual by 2*pi * 0.995.
  setAxisymmetricIntegration( coupling_scheme_id, { .enabled = true, .radial_component = radial_component_y } );
  redecomposeAndUpdate();
  difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  difference.Add( -interface_midpoint_radius * AxisymmetricIntegrationOptions::full_revolution, cartesian_residual );
  EXPECT_LT( parallelL2Norm( difference ), 1.0e-11 );

  // With r = x (per radian), the horizontal interface x in [0, 1] sweeps a disk of area integral_0^1 r dr = 0.5.
  // Uniform pressure p = 1.5 * 0.01 = 0.015 gives net axial residual 0.015 * 0.5 = 0.0075 on the lower body.
  setAxisymmetricIntegration(
      coupling_scheme_id, { .enabled = true, .radial_component = radial_component_x, .angular_measure = per_radian } );
  redecomposeAndUpdate();
  mfem::ParGridFunction lower_indicator( coordinate_space_.get() );
  lower_indicator = 0.0;
  // Tell MFEM the CPU loop writes the indicator so the GPU true-DOF restriction reads the updated values.
  auto* lower_indicator_values = lower_indicator.HostReadWrite();
  const auto upper_nodes = upperBodyNodes();
  for ( int node = 0; node < upper_nodes.Size(); ++node ) {
    if ( !upper_nodes[node] ) {
      lower_indicator_values[coordinate_space_->DofToVDof( node, y_component )] = 1.0;
    }
  }
  mfem::Vector lower_true;
  lower_indicator.GetTrueDofs( lower_true );
  const auto annular_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  int rank = 0;
  MPI_Comm_rank( parent_mesh_->GetComm(), &rank );
  if ( rank != 0 ) {
    EXPECT_EQ( couplingScheme().getMesh1().numberOfElements(), 0 );
    EXPECT_EQ( couplingScheme().getMesh2().numberOfElements(), 0 );
  }
  EXPECT_NEAR( mfem::InnerProduct( parent_mesh_->GetComm(), lower_true, annular_residual ), 0.0075, 1.0e-11 );

  // Distribute the contact solve across all ranks and verify identical residuals compared with single-rank contact.
  int rank_count = 1;
  MPI_Comm_size( parent_mesh_->GetComm(), &rank_count );
  updateMfemParallelDecomposition( rank_count, true );
  RealT dt = 1.0;
  ASSERT_EQ( update( 0, 0.0, dt ), 0 );
  difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  difference -= annular_residual;
  EXPECT_LT( parallelL2Norm( difference ), 1.0e-11 );

  // Disabling axisymmetric integration must restore the original Cartesian residual.
  setAxisymmetricIntegration( coupling_scheme_id, { .enabled = false } );
  redecomposeAndUpdate();
  difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  difference -= cartesian_residual;
  EXPECT_LT( parallelL2Norm( difference ), 1.0e-11 );
}

// Exercise axisymmetric element penalty with both LOR and native quadratic subdivision across every compiled execution
// backend, and verify penetration timestep voting (infinite at zero velocity, finite and matching Cartesian under a
// closing velocity).
TEST_P( MfemCommonPlaneTest, axisymmetric_element_penalty_supports_lor_and_native_quadratic )
{
  constexpr int quadratic_order = 2;
  constexpr int spatial_dim = 2;
  constexpr auto radial_component_y =
      RadialComponent::Y;  // (z, r) coordinates: constant interface midpoint radius 0.995.
  constexpr RealT per_radian = 1.0;
  constexpr RealT interface_midpoint_radius = 0.995;
  constexpr RealT bulk_modulus = 4.0;
  constexpr RealT closing_y_velocity = -1.0;
  finalize();
  parent_mesh_->SetCurvature( quadratic_order );
  coordinates_.reset();
  coordinate_space_.reset();
  coordinate_collection_ = std::make_unique<mfem::H1_FECollection>( quadratic_order, spatial_dim );
  coordinate_space_ =
      std::make_unique<mfem::ParFiniteElementSpace>( parent_mesh_.get(), coordinate_collection_.get(), spatial_dim );
  coordinates_ = std::make_unique<mfem::ParGridFunction>( coordinate_space_.get() );
  parent_mesh_->GetNodes( *coordinates_ );
  mfem::ParGridFunction reference( *coordinates_ );
  mfem::ParGridFunction velocity( coordinate_space_.get() );
  velocity = 0.0;
  mfem::ConstantCoefficient modulus( bulk_modulus );
  for ( const auto mode : { ExecutionMode::Sequential
#ifdef TRIBOL_USE_OPENMP
                            ,
                            ExecutionMode::OpenMP
#endif
#ifdef TRIBOL_USE_CUDA
                            ,
                            ExecutionMode::Cuda
#endif
#ifdef TRIBOL_USE_HIP
                            ,
                            ExecutionMode::Hip
#endif
        } ) {
    SCOPED_TRACE( static_cast<int>( mode ) );
    finalize();
    registerScheme( mode );
    registerMfemReferenceCoords( coupling_scheme_id, reference );
    registerMfemVelocity( coupling_scheme_id, velocity );
    setMfemKinematicElementPenalty( coupling_scheme_id, modulus );
    enableCommonPlaneFormulation( false );
    for ( const bool native : { false, true } ) {
      SCOPED_TRACE( native );
      enableQuadratureSubdivision( coupling_scheme_id, native );
      setAxisymmetricIntegration( coupling_scheme_id, { .enabled = false } );
      redecomposeAndUpdate();
      const auto cartesian = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
      setAxisymmetricIntegration(
          coupling_scheme_id,
          { .enabled = true, .radial_component = radial_component_y, .angular_measure = per_radian } );
      setTimestepCriteria( coupling_scheme_id,
                           { .current_gap = true, .velocity_projection = true, .contact_cfl = false } );
      enableTimestepVote( coupling_scheme_id, true );
      redecomposeAndUpdate();
      // Element penalty depends only on reference meridional thickness and modulus, so per-radian axisymmetric
      // residuals scale Cartesian by the constant interface midpoint radius 0.995.
      auto difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
      difference.Add( -interface_midpoint_radius, cartesian );
      EXPECT_LT( parallelL2Norm( difference ), 1.0e-10 );
      ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
      EXPECT_TRUE( std::isinf( *couplingScheme().getContactFormulationResult().time_step ) );
      // Give the upper body a downward closing velocity so velocity-projection voting returns a finite timestep.
      const auto upper_nodes = upperBodyNodes();
      for ( int node = 0; node < upper_nodes.Size(); ++node ) {
        velocity[coordinate_space_->DofToVDof( node, 0 )] = 0.0;
        velocity[coordinate_space_->DofToVDof( node, 1 )] = upper_nodes[node] ? closing_y_velocity : 0.0;
      }
      redecomposeAndUpdate();
      ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
      const RealT axisymmetric_dt = *couplingScheme().getContactFormulationResult().time_step;
      EXPECT_GT( axisymmetric_dt, 0.0 );
      EXPECT_TRUE( std::isfinite( axisymmetric_dt ) );
      // Penetration timestep criteria are purely geometric/kinematic and must match Cartesian voting.
      setAxisymmetricIntegration( coupling_scheme_id, { .enabled = false } );
      redecomposeAndUpdate();
      ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
      EXPECT_NEAR( axisymmetric_dt, *couplingScheme().getContactFormulationResult().time_step, 1.0e-12 );
      velocity = 0.0;
      enableTimestepVote( coupling_scheme_id, false );
    }
  }
}

// Verify that valid axisymmetric options can be set in any order relative to formulation and timestep-criteria
// setters, invalid option values fail immediately without mutating state, and unsupported combinations fail both
// init() and update() (including when SLIC aborts are disabled).
TEST_P( MfemCommonPlaneTest, axisymmetric_configuration_allows_any_setter_order_and_validates_on_init )
{
  constexpr auto radial_component_y = RadialComponent::Y;
  constexpr auto invalid_radial_component = static_cast<RadialComponent>( 2 );
  constexpr RealT per_radian = 1.0;

  // Setters accept valid axisymmetric options before opting into the Common Plane formulation.
  setAxisymmetricIntegration(
      coupling_scheme_id, { .enabled = true, .radial_component = radial_component_y, .angular_measure = per_radian } );
  EXPECT_TRUE( couplingScheme().getParameters().axisymmetric_integration.enabled );
  // Legacy Common Plane still rejects axisymmetric integration during init().
  EXPECT_SLIC_ERROR( EXPECT_FALSE( couplingScheme().init() ) );

  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  const auto original_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  const auto original_measure = couplingScheme().getParameters().axisymmetric_integration;

  // Invalid measure options themselves are rejected immediately without modifying the scheme or cached outputs.
  EXPECT_SLIC_ERROR( setAxisymmetricIntegration(
      coupling_scheme_id,
      { .enabled = true, .radial_component = invalid_radial_component, .angular_measure = per_radian } ) );
  EXPECT_SLIC_ERROR( setAxisymmetricIntegration(
      coupling_scheme_id, { .enabled = true, .radial_component = radial_component_y, .angular_measure = 0.0 } ) );
  EXPECT_SLIC_ERROR(
      setAxisymmetricIntegration( coupling_scheme_id, { .enabled = true,
                                                        .radial_component = radial_component_y,
                                                        .angular_measure = std::numeric_limits<RealT>::infinity() } ) );
  EXPECT_TRUE( couplingScheme().getParameters().axisymmetric_integration == original_measure );
  EXPECT_TRUE( couplingScheme().hasContactFormulation() );
  auto difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  difference -= original_residual;
  EXPECT_EQ( parallelL2Norm( difference ), 0.0 );

  // Without registered CFL data the default criteria must fail at init() and update(). Disabling all criteria
  // allows the same scheme to return an infinite vote.
  enableTimestepVote( coupling_scheme_id, true );
  EXPECT_SLIC_ERROR( EXPECT_FALSE( couplingScheme().init() ) );
  {
    const bool abort_on_error = axom::slic::isAbortOnErrorsEnabled();
    axom::slic::disableAbortOnError();
    RealT dt = 1.0;
    EXPECT_NE( update( 0, 0.0, dt ), 0 );
    axom::slic::setAbortOnError( abort_on_error );
  }
  setTimestepCriteria( coupling_scheme_id,
                       { .current_gap = false, .velocity_projection = false, .contact_cfl = false } );
  redecomposeAndUpdate();
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
  EXPECT_TRUE( std::isinf( *couplingScheme().getContactFormulationResult().time_step ) );

  // Switching back to legacy Common Plane while axisymmetric integration is still enabled fails init() and update().
  enableTimestepVote( coupling_scheme_id, false );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  EXPECT_SLIC_ERROR( EXPECT_FALSE( couplingScheme().init() ) );
  {
    const bool abort_on_error = axom::slic::isAbortOnErrorsEnabled();
    axom::slic::disableAbortOnError();
    RealT dt = 1.0;
    EXPECT_NE( update( 0, 0.0, dt ), 0 );
    axom::slic::setAbortOnError( abort_on_error );
  }
}

// Shift the two unit squares away from the axis and interpret (x, y) as (z, r). The resulting rings contact at
// radii 2 and 1.99 over a unit axial length. Both trace conventions must include the paired radius exactly once.
TEST_P( MfemCommonPlaneTest, concentric_rings_agree_for_both_cfl_trace_measures )
{
  constexpr int radial_component = 1;
  constexpr RealT bore_radius = 1.0;
  constexpr RealT interference = 0.01;
  constexpr RealT outer_ring_bore = 2.0 - interference;
  constexpr RealT paired_radius = 0.5 * ( 2.0 + outer_ring_bore );

  // Sum the outward radial force on the outer ring using true DOFs so shared nodes contribute only once.
  mfem::ParGridFunction outer_indicator( coordinate_space_.get() );
  outer_indicator = 0.0;
  auto* indicator = outer_indicator.HostReadWrite();
  auto* coords = coordinates_->HostReadWrite();
  const auto outer_nodes = upperBodyNodes();
  for ( int node = 0; node < outer_nodes.Size(); ++node ) {
    const int radial_dof = coordinate_space_->DofToVDof( node, radial_component );
    coords[radial_dof] += bore_radius;
    if ( outer_nodes[node] ) {
      indicator[radial_dof] = 1.0;
    }
  }
  mfem::Vector outer_true;
  outer_indicator.GetTrueDofs( outer_true );

  constexpr RealT mesh_penalty = 200.0;
  setMfemKinematicConstantPenalty( coupling_scheme_id, mesh_penalty, mesh_penalty );
  enableCommonPlaneFormulation( false );
  const AxisymmetricIntegrationOptions measure{ true, RadialComponent::Y,
                                                AxisymmetricIntegrationOptions::full_revolution };
  setAxisymmetricIntegration( coupling_scheme_id, measure );

  // With unit density and thickness the linear Cartesian trace bound is 4. Bound the axisymmetric mass from
  // below using each ring's minimum radius, then convert the edge measure at the common integration radius.
  const RealT inner_trace = 4.0 / ( measure.angular_measure * bore_radius );
  const RealT outer_trace = 4.0 / ( measure.angular_measure * outer_ring_bore );
  const RealT radial_factor = measure.angular_measure * paired_radius;
  const RealT penalty = 0.5 * mesh_penalty;  // Equal penalties in series.
  const RealT expected_force = penalty * interference * radial_factor;
  const RealT expected_dt = 2.0 / std::sqrt( penalty * radial_factor * ( inner_trace + outer_trace ) );

  for ( const auto trace_measure :
        { ContactCflTraceMeasure::MeridionalSurface, ContactCflTraceMeasure::PhysicalSurface } ) {
    const bool physical = trace_measure == ContactCflTraceMeasure::PhysicalSurface;
    SCOPED_TRACE( physical ? "PhysicalSurface" : "MeridionalSurface" );
    const RealT scale = physical ? radial_factor : 1.0;
    std::vector<ContactCflElement> boundary( parent_mesh_->GetNBE(), { 0.0, 0.0 } );
    for ( int b = 0; b < parent_mesh_->GetNBE(); ++b ) {
      const int attribute = parent_mesh_->GetBdrAttribute( b );
      if ( attribute == 3 ) {
        boundary[b] = { scale * inner_trace, 0.0 };
      } else if ( attribute == 5 ) {
        boundary[b] = { scale * outer_trace, 0.0 };
      }
    }
    enableContactCfl( boundary, { trace_measure, measure } );
    updateMfemParallelDecomposition();
    RealT dt = 1.0;
    ASSERT_EQ( update( 0, 0.0, dt ), 0 );
    const auto residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
    const RealT force = -mfem::InnerProduct( parent_mesh_->GetComm(), outer_true, residual );
    EXPECT_NEAR( force, expected_force, 1.0e-11 );
    EXPECT_NEAR( dt, expected_dt, 1.0e-12 );
  }
}

// The fixture's contact boundaries span x in [0, 1] at y = 1 and 0.99. Taking y as radius gives the constant shared
// radius 0.995 and penetration 0.01. The two penalties, 2 and 6, combine in series to give 2*6/(2+6) = 1.5.
// Meridional coefficients 1/angle and 2/angle give contact frequency squared 1.5*angle*0.995*(3/angle), while the
// larger bulk frequency squared is 16. The expected vote is therefore dt = 2/sqrt(16 + 1.5*0.995*3), independent
// of angular normalization. Keep these supplied coefficients fixed across geometry modes to check their transfer.
// Exercise linear contact, quadratic LOR, and native quadratic subdivision with one contact rank and with all ranks.
// Other ranks have empty contact meshes in the one-rank solve, while the parent volume mesh remains distributed.
// Changing the integration convention afterward without registering new CFL data must make update fail.
TEST_P( MfemCommonPlaneTest, axisymmetric_cfl_transfers_data_and_rejects_stale_measures )
{
  for ( const int order : { 1, 2 } ) {
    if ( order == 2 ) {
      // Re-register after changing the parent coordinate space so quadratic LOR and native contact share that space.
      finalize();
      parent_mesh_->SetCurvature( order );
      coordinates_.reset();
      coordinate_space_.reset();
      coordinate_collection_ = std::make_unique<mfem::H1_FECollection>( order, 2 );
      coordinate_space_ =
          std::make_unique<mfem::ParFiniteElementSpace>( parent_mesh_.get(), coordinate_collection_.get(), 2 );
      coordinates_ = std::make_unique<mfem::ParGridFunction>( coordinate_space_.get() );
      parent_mesh_->GetNodes( *coordinates_ );
      registerScheme( ExecutionMode::Sequential );
    }
    enableCommonPlaneFormulation( false );
    for ( const bool native : { false, true } ) {
      if ( order == 1 && native ) {
        continue;
      }
      if ( order == 2 ) {
        enableQuadratureSubdivision( coupling_scheme_id, native );
      }
      for ( const RealT angle : { 1.0, AxisymmetricIntegrationOptions::full_revolution } ) {
        setAxisymmetricIntegration( coupling_scheme_id, { true, RadialComponent::Y, angle } );
        // Supply values in parent boundary order; both contact representations must inherit the same parent data.
        std::vector<ContactCflElement> boundary( parent_mesh_->GetNBE(), { 0.0, 0.0 } );
        for ( int b = 0; b < parent_mesh_->GetNBE(); ++b ) {
          const int attribute = parent_mesh_->GetBdrAttribute( b );
          if ( attribute == 3 ) {
            boundary[b] = { 1.0 / angle, 1.0 };
          } else if ( attribute == 5 ) {
            boundary[b] = { 2.0 / angle, 16.0 };
          }
        }
        const ContactCflDataConvention data_convention{ ContactCflTraceMeasure::MeridionalSurface,
                                                        { true, RadialComponent::Y, angle } };
        enableContactCfl( boundary, data_convention );
        // Concentrating contact on one rank and then distributing it must leave the global timestep unchanged.
        for ( const int contact_ranks : { 1, [&]() {
                                           int ranks;
                                           MPI_Comm_size( parent_mesh_->GetComm(), &ranks );
                                           return ranks;
                                         }() } ) {
          updateMfemParallelDecomposition( contact_ranks, true );
          RealT dt = 1.0;
          ASSERT_EQ( update( 0, 0.0, dt ), 0 );
          EXPECT_NEAR( dt, 2.0 / std::sqrt( 16.0 + 1.5 * 3.0 * 0.995 ), 1.0e-11 );
        }
      }
    }
    enableTimestepVote( coupling_scheme_id, false );
  }
  // The retained data uses the last y-radius/full-revolution convention; this change requires fresh registration.
  enableTimestepVote( coupling_scheme_id, true );
  setAxisymmetricIntegration( coupling_scheme_id, { true, RadialComponent::X, 1.0 } );
  const bool abort_on_error = axom::slic::isAbortOnErrorsEnabled();
  axom::slic::disableAbortOnError();
  RealT dt = 1.0;
  EXPECT_NE( update( 0, 0.0, dt ), 0 );
  axom::slic::setAbortOnError( abort_on_error );
}

// Changing evaluation mode must rebuild the formulation and release matrix data; unavailable Enzyme must be rejected
// before changing an active residual-only formulation or clearing its outputs.
TEST_P( MfemCommonPlaneTest, changes_jacobian_mode_without_changing_residuals )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  const auto current_residual = getMfemContactResidual( coupling_scheme_id );
  const auto residual_only = current_residual.cloneTo( current_residual.memorySpace() );
#ifdef TRIBOL_USE_ENZYME
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true );
  EXPECT_TRUE( couplingScheme().hasMfemJacobianData() );
  redecomposeAndUpdate();
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().df_dx );
  const auto jacobian_mode_residual_difference = getMfemContactResidual( coupling_scheme_id ) - residual_only;
  EXPECT_LT( jacobian_mode_residual_difference.globalNormL2(), residual_tolerance );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
#else
  auto* residual_only_formulation = couplingScheme().getContactFormulation();
  EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true ) );
  EXPECT_EQ( couplingScheme().getContactFormulation(), residual_only_formulation );
  EXPECT_FALSE( couplingScheme().getParameters().common_plane_compute_jacobian );
#endif
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  redecomposeAndUpdate();
  EXPECT_FALSE( couplingScheme().getContactFormulationResult().df_dx );
  const auto restored_residual_difference = getMfemContactResidual( coupling_scheme_id ) - residual_only;
  EXPECT_LT( restored_residual_difference.globalNormL2(), residual_tolerance );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
}

// Open contact must return an allocated zero residual with no matrix, including ranks without surface elements.
TEST_P( MfemCommonPlaneTest, residual_only_returns_zero_for_open_contact )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  const auto upper_nodes = upperBodyNodes();
  for ( int node = 0; node < upper_nodes.Size(); ++node ) {
    if ( upper_nodes[node] ) {
      ( *coordinates_ )[coordinate_space_->DofToVDof( node, 1 )] += 0.1;
    }
  }
  redecomposeAndUpdate();
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().residual );
  EXPECT_FALSE( couplingScheme().getContactFormulationResult().df_dx );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  EXPECT_LT( getMfemContactResidual( coupling_scheme_id ).globalNormL2(), residual_tolerance );
}

#ifdef TRIBOL_USE_ENZYME
// Uniform penetration produces constant pressure. Assembly on the two-edge and three-edge boundaries must match the
// corresponding MFEM boundary loads without requiring a registered pressure or gap field.
TEST_P( MfemCommonPlaneTest, matches_analytic_boundary_loads_for_uniform_penetration )
{
  constexpr int spatial_dim = 2;
  constexpr int lower_contact_boundary_attribute = 3;
  constexpr int upper_contact_boundary_attribute = 5;
  constexpr RealT residual_tolerance = 1.0e-11;
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  EXPECT_EQ( couplingScheme().getMfemSubmeshData(), nullptr );
  ASSERT_TRUE( couplingScheme().hasMfemJacobianData() );
  EXPECT_EQ( couplingScheme().getMfemJacobianData()->ParentPath().final_fes, coordinate_space_.get() );
  for ( auto* mesh : { &couplingScheme().getMesh1(), &couplingScheme().getMesh2() } ) {
    EXPECT_FALSE( mesh->getNodalFields().m_is_node_gap_set );
    EXPECT_FALSE( mesh->getNodalFields().m_is_node_pressure_set );
  }
  const auto assembled_residual = getMfemContactResidual( coupling_scheme_id );
  mfem::Vector lower_boundary_traction( spatial_dim ), upper_boundary_traction( spatial_dim );
  lower_boundary_traction = 0.0;
  upper_boundary_traction = 0.0;
  constexpr RealT pressure = 0.015;  // Series stiffness 1.5 times uniform penetration 0.01.
  lower_boundary_traction[1] = pressure;
  upper_boundary_traction[1] = -pressure;
  mfem::VectorConstantCoefficient lower_traction_coefficient( lower_boundary_traction );
  mfem::VectorConstantCoefficient upper_traction_coefficient( upper_boundary_traction );
  mfem::Array<int> lower_boundary_marker( parent_mesh_->bdr_attributes.Max() );
  mfem::Array<int> upper_boundary_marker( parent_mesh_->bdr_attributes.Max() );
  lower_boundary_marker = 0;
  upper_boundary_marker = 0;
  lower_boundary_marker[lower_contact_boundary_attribute - 1] = 1;
  upper_boundary_marker[upper_contact_boundary_attribute - 1] = 1;
  mfem::ParLinearForm analytic_boundary_loads( coordinate_space_.get() );
  analytic_boundary_loads.AddBoundaryIntegrator( new mfem::VectorBoundaryLFIntegrator( lower_traction_coefficient ),
                                                 lower_boundary_marker );
  analytic_boundary_loads.AddBoundaryIntegrator( new mfem::VectorBoundaryLFIntegrator( upper_traction_coefficient ),
                                                 upper_boundary_marker );
  analytic_boundary_loads.Assemble();
  std::unique_ptr<mfem::HypreParVector> analytic_true_residual( analytic_boundary_loads.ParallelAssemble() );
  mfem::Vector residual_difference( assembled_residual.copyLocal() );
  residual_difference -= *analytic_true_residual;
  EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );
  int rank = 0;
  int rank_count = 0;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &rank_count );
  constexpr int two_rank_run = 2;
  constexpr int rank_without_contact_elements = 1;
  if ( rank_count == two_rank_run && rank == rank_without_contact_elements ) {
    EXPECT_EQ( couplingScheme().getMesh1().numberOfElements() + couplingScheme().getMesh2().numberOfElements(), 0 );
  }
  EXPECT_FALSE( couplingScheme().getContactFormulationResult().energy.has_value() );
  EXPECT_SLIC_ERROR( couplingScheme().getContactFormulation()->computeNodalGaps(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView() ) );
}

// A copied Jacobian must give the same action after the formulation and its cached matrix are destroyed.
TEST_P( MfemCommonPlaneTest, jacobian_getters_preserve_cached_result )
{
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto jacobian = getMfemDfDx( coupling_scheme_id );
  ASSERT_TRUE( jacobian );
  auto owned = jacobian->copyToMfem();
  mfem::Vector displacement_direction( jacobian->localWidth() );
  mfem::Vector first_jacobian_action( jacobian->localHeight() );
  mfem::Vector second_jacobian_action( jacobian->localHeight() );
  for ( int dof = 0; dof < displacement_direction.Size(); ++dof ) {
    displacement_direction[dof] = 1.0 + 0.1 * dof;
  }
  ( *jacobian * shared::localEntries( displacement_direction ) ).evalTo( first_jacobian_action );
  couplingScheme().setContactFormulation( nullptr );
  ( shared::ConstParSparseMatView( *owned ) * shared::localEntries( displacement_direction ) )
      .evalTo( second_jacobian_action );
  second_jacobian_action -= first_jacobian_action;
  // MFEM can apply the exported Jacobian on a different backend, which can round the row sums differently.
  constexpr RealT relative_action_tolerance = 1.0e-13;
  const RealT reference_norm = parallelL2Norm( first_jacobian_action );
  ASSERT_GT( reference_norm, 0.0 );
  EXPECT_LE( parallelL2Norm( second_jacobian_action ), relative_action_tolerance * reference_norm );
}

// Arithmetic averaging must scale residuals and Jacobians on each host backend for each Gauss count.
TEST_P( MfemCommonPlaneTest, accepts_average_penalty_stiffness )
{
  constexpr RealT lower_mesh_penalty = 2.0;
  constexpr RealT upper_mesh_penalty = 6.0;
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto series_penalty_residual = getMfemContactResidual( coupling_scheme_id );
  const auto series_penalty_jacobian = getMfemDfDx( coupling_scheme_id );
  ASSERT_TRUE( series_penalty_jacobian );
  mfem::Vector displacement_direction( series_penalty_jacobian->localWidth() );
  mfem::Vector series_penalty_jacobian_action( series_penalty_jacobian->localHeight() );
  for ( int dof = 0; dof < displacement_direction.Size(); ++dof ) {
    displacement_direction[dof] = 1.0 + 0.1 * dof;
  }
  ( *series_penalty_jacobian * shared::localEntries( displacement_direction ) )
      .evalTo( series_penalty_jacobian_action );
  for ( const auto execution_mode : { ExecutionMode::Sequential
#ifdef TRIBOL_USE_OPENMP
                                      ,
                                      ExecutionMode::OpenMP
#endif
        } ) {
    SCOPED_TRACE( static_cast<int>( execution_mode ) );
    auto average_penalty_formulation = dispatchExecutionMode( execution_mode, [&]<ExecutionMode Exec>() {
      return createWithQuadratureRuleGenerator(
          GetParam(), CommonPlaneEdgeMapping{}, [&]( auto rule_generator ) -> std::unique_ptr<ContactFormulation> {
            auto coarse_search =
                createCoarseSearch( couplingScheme().spatialDim(), couplingScheme().getBinningMethod(), execution_mode,
                                    couplingScheme().getEffectiveBinningProximityScale(), 0.0 );
            auto projected_edge_search = std::make_unique<ProjectedEdgeSearch>( execution_mode, false );
            return std::make_unique<
                CommonPlaneFormulation<Exec, decltype( rule_generator ), CommonPlaneGap, ResidualAndJacobian>>(
                std::move( rule_generator ),
                AveragePenaltyStiffness{}.computeEffectiveStiffness( lower_mesh_penalty, upper_mesh_penalty ),
                CommonPlaneGap{},
                ResidualAndJacobian{ *couplingScheme().getMfemMeshData(), *couplingScheme().getMfemJacobianData() },
                PairListBuilder{ std::move( coarse_search ), std::move( projected_edge_search ) } );
          } );
    } );
    auto average_penalty_result = average_penalty_formulation->computeNodalResiduals(
        couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
    ASSERT_TRUE( average_penalty_result.residual );
    ASSERT_TRUE( average_penalty_result.df_dx );
    EXPECT_FALSE( average_penalty_result.energy.has_value() );
    // The configured stiffnesses 2 and 6 have arithmetic mean 4 and series stiffness 1.5.
    constexpr RealT stiffness_ratio = 4.0 / 1.5;
    *average_penalty_result.residual -= stiffness_ratio * series_penalty_residual;
    EXPECT_LT( average_penalty_result.residual->globalNormL2(), residual_tolerance );
    mfem::Vector average_penalty_jacobian_action( average_penalty_result.df_dx->localHeight() );
    ( *average_penalty_result.df_dx * shared::localEntries( displacement_direction ) )
        .evalTo( average_penalty_jacobian_action );
    average_penalty_jacobian_action.Add( -stiffness_ratio, series_penalty_jacobian_action );
    EXPECT_LT( parallelL2Norm( average_penalty_jacobian_action ), residual_tolerance );
  }
}

// Each direct call returns its own residual and matrix without changing earlier results or the coupling-scheme cache.
TEST_P( MfemCommonPlaneTest, returns_owned_outputs_without_retaining_results )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation();
  constexpr int contact_rank_count = 1;
  updateMfemParallelDecomposition( contact_rank_count, true );
  ASSERT_TRUE( couplingScheme().init() );
  const auto& formulation = *couplingScheme().getContactFormulation();
  auto retained_result = formulation.computeNodalResiduals( couplingScheme().getMesh1().getView(),
                                                            couplingScheme().getMesh2().getView(), {} );
  ASSERT_TRUE( retained_result.residual );
  ASSERT_TRUE( retained_result.df_dx );
  EXPECT_FALSE( retained_result.energy.has_value() );
  EXPECT_FALSE( retained_result.time_step.has_value() );
  EXPECT_FALSE( retained_result.gap );
  EXPECT_FALSE( retained_result.pressure );
  EXPECT_FALSE( retained_result.weighted_gap_jacobian );
  EXPECT_FALSE( retained_result.df_dp );
  EXPECT_FALSE( couplingScheme().getContactFormulationResult().residual );
  const shared::ParVector retained_residual_copy( *retained_result.residual );
  ASSERT_GT( retained_residual_copy.globalNormL2(), 0.0 );

  auto subsequent_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  auto subsequent_residual_difference = *subsequent_result.residual;
  subsequent_residual_difference -= retained_residual_copy;
  EXPECT_LT( subsequent_residual_difference.globalNormL2(), residual_tolerance );
  couplingScheme().setContactFormulation( nullptr );
  auto retained_residual_difference = *retained_result.residual;
  retained_residual_difference -= retained_residual_copy;
  EXPECT_EQ( retained_residual_difference.globalNormL2(), 0.0 );
  mfem::Vector displacement_direction( retained_result.df_dx->localWidth() );
  mfem::Vector retained_jacobian_action( retained_result.df_dx->localHeight() );
  displacement_direction = 1.0;
  ( *retained_result.df_dx * shared::localEntries( displacement_direction ) ).evalTo( retained_jacobian_action );
  EXPECT_TRUE( std::isfinite( parallelL2Norm( retained_jacobian_action ) ) );
}

// A formulation keeps its stiffness when registered constants and mesh scales change outside the MFEM setters.
TEST_P( MfemCommonPlaneTest, keeps_penalty_fixed_until_formulation_is_rebuilt )
{
  constexpr IndexT lower_mesh_id = 0;
  constexpr IndexT upper_mesh_id = 1;
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto current_residual = getMfemContactResidual( coupling_scheme_id );
  const auto baseline_residual = current_residual.cloneTo( current_residual.memorySpace() );
  auto& mfem_mesh_data = *couplingScheme().getMfemMeshData();
  mfem_mesh_data.SetMesh1KinematicConstantPenalty( 4.0 );
  mfem_mesh_data.SetMesh2KinematicConstantPenalty( 12.0 );
  mfem_mesh_data.SetMesh1KinematicPenaltyScale( 2.0 );
  mfem_mesh_data.SetMesh2KinematicPenaltyScale( 2.0 );
  setPenaltyScale( lower_mesh_id, 2.0 );
  setPenaltyScale( upper_mesh_id, 2.0 );
  auto retained_penalty_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  *retained_penalty_result.residual -= baseline_residual;
  EXPECT_LT( retained_penalty_result.residual->globalNormL2(), residual_tolerance );

  couplingScheme().invalidateContactFormulation();
  ASSERT_TRUE( couplingScheme().init() );
  auto rebuilt_penalty_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  *rebuilt_penalty_result.residual -= 4.0 * baseline_residual;
  EXPECT_LT( rebuilt_penalty_result.residual->globalNormL2(), residual_tolerance );
}

// Constants and scales set through the MFEM interface rebuild the formulation without changing the decomposition.
TEST_P( MfemCommonPlaneTest, uses_changed_constants_without_decomposition_refresh )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto current_residual = getMfemContactResidual( coupling_scheme_id );
  const auto baseline_residual = current_residual.cloneTo( current_residual.memorySpace() );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 4.0, 12.0 );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  ASSERT_TRUE( couplingScheme().init() );
  auto changed_constants = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  *changed_constants.residual -= 2.0 * baseline_residual;
  EXPECT_LT( changed_constants.residual->globalNormL2(), residual_tolerance );
  setMfemKinematicPenaltyScale( coupling_scheme_id, 2.0, 2.0 );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  ASSERT_TRUE( couplingScheme().init() );
  auto changed_constants_and_scales_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  // Doubling both constants and both scales multiplies the effective series stiffness by four.
  *changed_constants_and_scales_result.residual -= 4.0 * baseline_residual;
  EXPECT_LT( changed_constants_and_scales_result.residual->globalNormL2(), residual_tolerance );
  RealT dt = 1.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  const auto updated_residual_difference = getMfemContactResidual( coupling_scheme_id ) - 4.0 * baseline_residual;
  EXPECT_LT( updated_residual_difference.globalNormL2(), residual_tolerance );
}

// Rejected constants must not clear the active formulation's registered constants or scales.
TEST_P( MfemCommonPlaneTest, rejects_invalid_constants_without_changing_scheme )
{
  constexpr RealT lower_mesh_penalty = 2.0;
  constexpr RealT upper_mesh_penalty = 6.0;
  enableCommonPlaneFormulation( false );
  setMfemKinematicPenaltyScale( coupling_scheme_id, 2.0, 3.0 );
  ASSERT_TRUE( couplingScheme().init() );
  auto* formulation = couplingScheme().getContactFormulation();
  const auto& mfem_mesh_data = *couplingScheme().getMfemMeshData();
  const RealT registered_lower_penalty = *mfem_mesh_data.GetMesh1KinematicConstantPenalty();
  const RealT registered_upper_penalty = *mfem_mesh_data.GetMesh2KinematicConstantPenalty();
  const RealT registered_lower_scale = *mfem_mesh_data.GetMesh1KinematicPenaltyScale();
  const RealT registered_upper_scale = *mfem_mesh_data.GetMesh2KinematicPenaltyScale();
  const auto check_unchanged = [&] {
    EXPECT_EQ( couplingScheme().getContactFormulation(), formulation );
    EXPECT_EQ( *mfem_mesh_data.GetMesh1KinematicConstantPenalty(), registered_lower_penalty );
    EXPECT_EQ( *mfem_mesh_data.GetMesh2KinematicConstantPenalty(), registered_upper_penalty );
    EXPECT_EQ( *mfem_mesh_data.GetMesh1KinematicPenaltyScale(), registered_lower_scale );
    EXPECT_EQ( *mfem_mesh_data.GetMesh2KinematicPenaltyScale(), registered_upper_scale );
  };
  for ( const RealT invalid :
        { -1.0, 0.0, std::numeric_limits<RealT>::infinity(), std::numeric_limits<RealT>::quiet_NaN() } ) {
    SCOPED_TRACE( invalid );
    EXPECT_SLIC_ERROR( setMfemKinematicConstantPenalty( coupling_scheme_id, invalid, upper_mesh_penalty ) );
    check_unchanged();
    EXPECT_SLIC_ERROR( setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, invalid ) );
    check_unchanged();
  }
  const RealT largest_penalty = std::numeric_limits<RealT>::max();
  EXPECT_SLIC_ERROR( setMfemKinematicConstantPenalty( coupling_scheme_id, largest_penalty, largest_penalty ) );
  check_unchanged();
}

// Unequal scales configured before decomposition must multiply each constant before combining springs in series.
TEST_P( MfemCommonPlaneTest, constructs_with_scales_before_decomposition )
{
  constexpr RealT lower_mesh_penalty = 2.0;
  constexpr RealT upper_mesh_penalty = 6.0;
  constexpr RealT residual_tolerance = 1.0e-11;
  setMfemKinematicPenaltyScale( coupling_scheme_id, 2.0, 3.0 );
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto scaled_penalty_residual =
      getMfemContactResidual( coupling_scheme_id ).cloneTo( shared::MemorySpace::Host );
  // Resetting constants clears registered scales even while the decomposed meshes still contain earlier scales.
  setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  ASSERT_TRUE( couplingScheme().init() );
  auto unscaled_penalty_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  // Scaled constants 4 and 18 give stiffness 36/11; unscaled constants 2 and 6 give stiffness 1.5.
  *unscaled_penalty_result.residual -= 11.0 / 24.0 * scaled_penalty_residual;
  EXPECT_LT( unscaled_penalty_result.residual->globalNormL2(), residual_tolerance );
}

// Each scaled mesh penalty must be positive and finite before a new formulation can be constructed.
TEST_P( MfemCommonPlaneTest, rejects_invalid_scales_at_construction )
{
  enableCommonPlaneFormulation();
  EXPECT_SLIC_ERROR( setMfemKinematicPenaltyScale( coupling_scheme_id, 0.0, 1.0 ) );
  EXPECT_SLIC_ERROR( setMfemKinematicPenaltyScale( coupling_scheme_id, 1.0, -1.0 ) );
  EXPECT_SLIC_ERROR( setMfemKinematicPenaltyScale( coupling_scheme_id, std::numeric_limits<RealT>::infinity(), 1.0 ) );
  setMfemKinematicPenaltyScale( coupling_scheme_id, 1.0, 1.0 );
  redecomposeAndUpdate();
}

// The factory must instantiate the exact Gauss rule requested by each supported representative polynomial order.
TEST_P( MfemCommonPlaneTest, factory_selects_configured_rule_generator )
{
  enableCommonPlaneFormulation();
  ASSERT_TRUE( couplingScheme().init() );
  const auto* formulation = couplingScheme().getContactFormulation();
  ASSERT_NE( formulation, nullptr );
  switch ( GetParam() ) {
    case one_point_polynomial_order:
      EXPECT_TRUE( usesCommonPlaneRule<1>( formulation ) );
      break;
    case two_point_polynomial_order:
      EXPECT_TRUE( usesCommonPlaneRule<2>( formulation ) );
      break;
    case three_point_polynomial_order:
      EXPECT_TRUE( usesCommonPlaneRule<3>( formulation ) );
      break;
    default:
      FAIL() << "Unexpected quadrature order " << GetParam();
  }
}

// Crossing nonmatching surfaces match legacy centroid pressure with one point. Higher-order rules integrate varying
// pressure on the same penetrating interval and must produce a different nodal load distribution.
TEST_P( MfemCommonPlaneTest, uses_configured_pressure_rule_for_interpenetrating_overlap )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  const auto upper_nodes = upperBodyNodes();
  for ( int node = 0; node < upper_nodes.Size(); ++node ) {
    if ( upper_nodes[node] ) {
      const RealT x = ( *coordinates_ )[coordinate_space_->DofToVDof( node, 0 )];
      // The upper boundary crosses y=1.0 at x=0.55, inside a nonmatching element pair whose full midpoint is open.
      ( *coordinates_ )[coordinate_space_->DofToVDof( node, 1 )] += 0.04 * ( x - 0.3 );
    }
  }
  redecomposeAndUpdate();
  mfem::Vector legacy_local_residual( coordinate_space_->GetVSize() );
  legacy_local_residual = 0.0;
  getMfemResponse( coupling_scheme_id, legacy_local_residual );
  mfem::Vector legacy_true_residual( coordinate_space_->GetTrueVSize() );
  coordinate_space_->GetProlongationMatrix()->MultTranspose( legacy_local_residual, legacy_true_residual );
  ASSERT_GT( parallelL2Norm( legacy_true_residual ), 0.0 );
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  auto residual_difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  residual_difference += legacy_true_residual;
  if ( GetParam() == one_point_polynomial_order ) {
    EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );
  } else {
    EXPECT_GT( parallelL2Norm( residual_difference ), residual_tolerance );
  }
}

// Element-penalty Jacobians differentiate through pair maps and MPI transfers while holding reference thickness fixed.
TEST_P( MfemCommonPlaneTest, assembled_jacobian_matches_finite_difference )
{
  constexpr int spatial_dim = 2;
  // Shift only the upper body so projection endpoints do not coincide. Rotating either edge under perturbation
  // then tests normal and overlap derivatives without switching which endpoints limit the overlap.
  const auto upper_nodes = upperBodyNodes();
  for ( int node = 0; node < upper_nodes.Size(); ++node ) {
    if ( upper_nodes[node] ) {
      ( *coordinates_ )[coordinate_space_->DofToVDof( node, 0 )] += 0.13;
    }
  }
  mfem::ParGridFunction reference_coordinates( *coordinates_ );
  registerMfemReferenceCoords( coupling_scheme_id, reference_coordinates );
  mfem::FunctionCoefficient modulus( []( const mfem::Vector& x ) { return 4.0 + x[0]; } );
  setMfemKinematicElementPenalty( coupling_scheme_id, modulus );
  enableCommonPlaneFormulation();
  const mfem::ParGridFunction base_coordinates( *coordinates_ );
  for ( const bool axisymmetric : { false, true } ) {
    SCOPED_TRACE( axisymmetric );
    *coordinates_ = base_coordinates;
    setAxisymmetricIntegration(
        coupling_scheme_id,
        { .enabled = axisymmetric, .radial_component = RadialComponent::Y, .angular_measure = 1.0 } );
    redecomposeAndUpdate();
    auto assembled_jacobian = getMfemDfDx( coupling_scheme_id );
    ASSERT_TRUE( assembled_jacobian );
    const mfem::ParGridFunction original_coordinates( *coordinates_ );
    mfem::VectorFunctionCoefficient coordinate_direction_coefficient( spatial_dim,
                                                                      []( const mfem::Vector& x, mfem::Vector& v ) {
                                                                        v.SetSize( spatial_dim );
                                                                        v[0] = 0.03 * x[0] + 0.01 * x[1];
                                                                        v[1] = 0.02 * x[0] - 0.04 * x[1];
                                                                      } );
    mfem::ParGridFunction coordinate_direction( coordinate_space_.get() );
    coordinate_direction.ProjectCoefficient( coordinate_direction_coefficient );
    mfem::Vector coordinate_true_direction;
    coordinate_direction.GetTrueDofs( coordinate_true_direction );
    mfem::Vector jacobian_action( coordinate_true_direction.Size() );
    ( *assembled_jacobian * shared::localEntries( coordinate_true_direction ) ).evalTo( jacobian_action );
    constexpr RealT finite_difference_step = 1.0e-6;
    constexpr RealT finite_difference_tolerance = 1.0e-7;
    *coordinates_ = original_coordinates;
    coordinates_->Add( finite_difference_step, coordinate_direction );
    redecomposeAndUpdate();
    const auto increased_coordinate_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
    *coordinates_ = original_coordinates;
    coordinates_->Add( -finite_difference_step, coordinate_direction );
    redecomposeAndUpdate();
    auto finite_difference_error = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
    finite_difference_error.Neg();
    finite_difference_error += increased_coordinate_residual;
    finite_difference_error /= 2.0 * finite_difference_step;
    finite_difference_error -= jacobian_action;
    EXPECT_LT( parallelL2Norm( finite_difference_error ),
               finite_difference_tolerance * ( 1.0 + parallelL2Norm( jacobian_action ) ) );
    *coordinates_ = original_coordinates;
  }
}

// Enabling after legacy evaluation, changing penalties, rebuilding, and disabling must preserve transfers and signs.
TEST_P( MfemCommonPlaneTest, rebuilds_and_restores_legacy_response )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  redecomposeAndUpdate();
  couplingScheme().setFixedBinning( true );  // Re-enabling legacy contact must discard a previously cached pair list.

  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto baseline_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  setMfemKinematicConstantPenalty( coupling_scheme_id, 4.0, 12.0 );
  redecomposeAndUpdate();
  auto doubled_penalty_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  auto doubled_penalty_residual_difference = doubled_penalty_residual;
  doubled_penalty_residual_difference.Add( -2.0, baseline_residual );
  EXPECT_LT( parallelL2Norm( doubled_penalty_residual_difference ), residual_tolerance );
  EXPECT_SLIC_ERROR( setEnforcementLocation( coupling_scheme_id, EnforcementLocation::Nodal ) );
  setMfemLORFactor( coupling_scheme_id, 2 );
  EXPECT_EQ( couplingScheme().getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_TRUE( couplingScheme().getParameters().use_common_plane_formulation );
  EXPECT_EQ( couplingScheme().getParameters().enforcement_location, EnforcementLocation::QuadraturePoint );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  EXPECT_FALSE( couplingScheme().hasFixedBinning() );
  EXPECT_FALSE( couplingScheme().isBinned() );
  redecomposeAndUpdate();
  mfem::Vector legacy_local_residual( coordinate_space_->GetVSize() );
  legacy_local_residual = 0.0;
  getMfemResponse( coupling_scheme_id, legacy_local_residual );
  mfem::Vector legacy_true_residual( coordinate_space_->GetTrueVSize() );
  coordinate_space_->GetProlongationMatrix()->MultTranspose( legacy_local_residual, legacy_true_residual );
  doubled_penalty_residual += legacy_true_residual;
  EXPECT_LT( parallelL2Norm( doubled_penalty_residual ), residual_tolerance );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true );
  redecomposeAndUpdate();
  EXPECT_GT( getMfemContactResidual( coupling_scheme_id ).globalNormL2(), 0.0 );
}

#endif  // TRIBOL_USE_ENZYME

// Factory-selected execution modes must preserve residuals, and evaluator selection must control matrix availability.
TEST_P( MfemCommonPlaneTest, execution_modes_preserve_residuals_and_jacobian_selection )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  mfem::Vector sequential_residual;
  for ( const auto execution_mode : { ExecutionMode::Sequential
#ifdef TRIBOL_USE_OPENMP
                                      ,
                                      ExecutionMode::OpenMP
#endif
        } ) {
    SCOPED_TRACE( static_cast<int>( execution_mode ) );
    finalize();
    registerScheme( execution_mode );
    enableCommonPlaneFormulation( false );
    redecomposeAndUpdate();
    ASSERT_TRUE( couplingScheme().hasContactFormulation() );
    EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
    EXPECT_FALSE( couplingScheme().getContactFormulationResult().df_dx );
    auto residual_difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
    if ( execution_mode == ExecutionMode::Sequential ) {
      sequential_residual.SetSize( residual_difference.Size() );
      sequential_residual = residual_difference;
    }
    residual_difference -= sequential_residual;
    EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );
#ifdef TRIBOL_USE_ENZYME
    enableCommonPlaneFormulation();
    redecomposeAndUpdate();
    ASSERT_TRUE( couplingScheme().getContactFormulationResult().df_dx );
    residual_difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
    residual_difference -= sequential_residual;
    EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );
#endif
  }
}

// A rejected switch must keep the active formulation, its Jacobian setting, and its transfer data unchanged.
TEST_P( MfemCommonPlaneTest, rejected_switch_keeps_active_formulation )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  const auto retained_residual = getMfemContactResidual( coupling_scheme_id ).cloneTo( shared::MemorySpace::Host );
  const auto* retained_formulation = couplingScheme().getContactFormulation();
  ASSERT_NE( retained_formulation, nullptr );

  // An unsupported rate penalty makes any new selection invalid, including a switch to Jacobian calculation.
  auto& penalty = couplingScheme().getEnforcementOptions().penalty_options;
  penalty.rate_calc_set = true;
  penalty.rate_calculation = RATE_CONSTANT;
  EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, true ) );
  EXPECT_TRUE( couplingScheme().getParameters().use_common_plane_formulation );
  EXPECT_FALSE( couplingScheme().getParameters().common_plane_compute_jacobian );
  EXPECT_EQ( couplingScheme().getContactFormulation(), retained_formulation );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );

  // Restoring the configuration must reuse the retained formulation and reproduce the earlier residual.
  penalty.rate_calc_set = false;
  redecomposeAndUpdate();
  EXPECT_EQ( couplingScheme().getContactFormulation(), retained_formulation );
  const auto restored_residual_difference = getMfemContactResidual( coupling_scheme_id ) - retained_residual;
  EXPECT_LT( restored_residual_difference.globalNormL2(), residual_tolerance );
}

// Nonmatching boundaries with varying modulus exercise element IDs on both sides. A reference mesh twice as tall as
// the current mesh distinguishes reference thickness from thickness calculated when setting the penalty.
TEST_P( MfemCommonPlaneTest, matches_legacy_element_penalty_and_refreshes_reference_thickness )
{
  mfem::FunctionCoefficient modulus( []( const mfem::Vector& x ) { return 4.0 + 3.0 * x[0]; } );
  setMfemKinematicElementPenalty( coupling_scheme_id, modulus );
  EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false ) );
  EXPECT_FALSE( couplingScheme().getParameters().use_common_plane_formulation );

  constexpr RealT reference_height_scale = 2.0;
  mfem::ParGridFunction reference_coords( *coordinates_ );
  mfem::ParGridFunction replacement_coords( *coordinates_ );
  for ( int node = 0; node < coordinate_space_->GetNDofs(); ++node ) {
    const auto y = coordinate_space_->DofToVDof( node, 1 );
    reference_coords[y] *= reference_height_scale;
    replacement_coords[y] = reference_height_scale * reference_coords[y];
  }
  registerMfemReferenceCoords( coupling_scheme_id, reference_coords );
  enableCommonPlaneFormulation( false );
  constexpr RealT lower_scale = 2.0;
  constexpr RealT upper_scale = 3.0;
  setMfemKinematicPenaltyScale( coupling_scheme_id, lower_scale, upper_scale );
  EXPECT_SLIC_ERROR( setMfemKinematicPenaltyScale( coupling_scheme_id, 0.0, upper_scale ) );
  redecomposeAndUpdate();
  const auto reference_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  ASSERT_GT( parallelL2Norm( reference_residual ), 0.0 );
  const auto lower_thickness = couplingScheme().getMesh1().getView().getElementData().m_thickness;
  for ( IndexT i = 0; i < lower_thickness.size(); ++i ) {
    EXPECT_DOUBLE_EQ( lower_thickness[i], reference_height_scale );
  }

  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  redecomposeAndUpdate();
  mfem::Vector local_force( coordinate_space_->GetVSize() );
  // getMfemResponse adds contact forces to the existing local vector.
  local_force = 0.0;
  getMfemResponse( coupling_scheme_id, local_force );
  mfem::Vector true_force( coordinate_space_->GetTrueVSize() );
  coordinate_space_->GetProlongationMatrix()->MultTranspose( local_force, true_force );
  true_force += reference_residual;
  constexpr RealT tolerance = 1.0e-11;
  EXPECT_LT( parallelL2Norm( true_force ), tolerance );

  enableCommonPlaneFormulation( false );
  registerMfemReferenceCoords( coupling_scheme_id, replacement_coords );
  redecomposeAndUpdate();
  auto difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  difference.Add( -1.0 / reference_height_scale, reference_residual );
  EXPECT_LT( parallelL2Norm( difference ), tolerance );

  mfem::ConstantCoefficient invalid_modulus( std::numeric_limits<RealT>::quiet_NaN() );
  updateMfemMaterialModulus( coupling_scheme_id, invalid_modulus );
  updateMfemParallelDecomposition( 1, true );
  RealT dt = 1.0;
  EXPECT_SLIC_ERROR( update( 0, 0.0, dt ) );
}

// Rejected configuration must leave the legacy selection and its resources intact.
TEST_P( MfemCommonPlaneTest, rejects_unsupported_settings_before_selection )
{
  constexpr RealT lower_mesh_penalty = 2.0;
  constexpr RealT upper_mesh_penalty = 6.0;
  const auto check_selection_rejected = [&]() {
    EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false ) );
    EXPECT_FALSE( couplingScheme().getParameters().use_common_plane_formulation );
    EXPECT_FALSE( couplingScheme().hasContactFormulation() );
    EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  };
  constexpr IndexT unregistered_coupling_scheme_id = 1;
  EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( unregistered_coupling_scheme_id, true, false ) );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 0.0, upper_mesh_penalty );
  check_selection_rejected();
  setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );
  couplingScheme().getParameters().enforcement_location = EnforcementLocation::Nodal;
  check_selection_rejected();
  couplingScheme().getParameters().enforcement_location = EnforcementLocation::QuadraturePoint;
  auto& penalty = couplingScheme().getEnforcementOptions().penalty_options;
  penalty.kinematic_calculation = KINEMATIC_ELEMENT;
  // Selecting the element mode without registering modulus and thickness must fail even with reference coordinates.
  registerMfemReferenceCoords( coupling_scheme_id, *coordinates_ );
  check_selection_rejected();
  penalty.kinematic_calculation = KINEMATIC_CONSTANT;
  penalty.rate_calc_set = true;
  penalty.rate_calculation = RATE_CONSTANT;
  check_selection_rejected();
  penalty.rate_calc_set = false;
  setResidualGap( coupling_scheme_id, 0.1 );
  check_selection_rejected();
  setResidualGap( coupling_scheme_id, 0.0 );
  constexpr int unsupported_quadrature_order = 3;
  EXPECT_SLIC_ERROR( setQuadratureOrder( coupling_scheme_id, unsupported_quadrature_order ) );
  EXPECT_SLIC_ERROR( enableQuadratureSubdivision( coupling_scheme_id, true, default_num_quadrature_subdivisions ) );
  enableCommonPlaneFormulation( false );
  EXPECT_SLIC_ERROR( enableQuadratureSubdivision( coupling_scheme_id, true, default_num_quadrature_subdivisions ) );
  for ( int order = minimum_supported_quadrature_order; order <= maximum_supported_quadrature_order; ++order ) {
    setQuadratureOrder( coupling_scheme_id, order );
    EXPECT_FALSE( couplingScheme().hasContactFormulation() );
    EXPECT_EQ( couplingScheme().getParameters().quadrature_order, order );
    ASSERT_TRUE( couplingScheme().init() );
    EXPECT_TRUE( couplingScheme().hasContactFormulation() );
  }
  EXPECT_SLIC_ERROR( setQuadratureOrder( coupling_scheme_id, maximum_supported_quadrature_order + 1 ) );
  EXPECT_EQ( couplingScheme().getParameters().quadrature_order, maximum_supported_quadrature_order );
}
// The opt-in setter must reject unsupported contact models, enforcement, and tied cases before constructing resources.
TEST( CommonPlaneSelection, rejects_unsupported_methods_models_and_cases )
{
  struct Configuration {
    ContactMethod method;           ///< Contact method selected during registration.
    ContactModel model;             ///< Traction model selected during registration.
    EnforcementMethod enforcement;  ///< Constraint enforcement selected during registration.
    ContactCase contact_case;       ///< Pair interaction case.
  };
  const Configuration unsupported_configurations[] = { { COMMON_PLANE, VISCOUS_TANGENTIAL, PENALTY, NO_CASE },
                                                       { COMMON_PLANE, FRICTIONLESS, LAGRANGE_MULTIPLIER, NO_CASE },
                                                       { COMMON_PLANE, FRICTIONLESS, PENALTY, TIED_NORMAL },
                                                       { COMMON_PLANE, FRICTIONLESS, PENALTY, TIED_FULL },
                                                       { SINGLE_MORTAR, FRICTIONLESS, PENALTY, NO_CASE } };
  for ( const auto configuration : unsupported_configurations ) {
    constexpr int horizontal_element_count = 1;
    constexpr int vertical_element_count = 1;
    // A single unit-square element supplies distinct bottom and top boundaries. Contact geometry is intentionally
    // unimportant because each configuration must be rejected before formulation resources are constructed.
    mfem::ParMesh parent_mesh = shared::ParMeshBuilder(
        MPI_COMM_WORLD, shared::MeshBuilder::SquareMesh( horizontal_element_count, vertical_element_count ) );
    constexpr int spatial_dim = 2;
    constexpr int linear_order = 1;
    mfem::H1_FECollection coordinate_collection( linear_order, spatial_dim );
    mfem::ParFiniteElementSpace coordinate_space( &parent_mesh, &coordinate_collection, spatial_dim );
    mfem::ParGridFunction coordinates( &coordinate_space );
    parent_mesh.GetNodes( coordinates );
    constexpr IndexT coupling_scheme_id = 0;
    constexpr IndexT lower_mesh_id = 0;
    constexpr IndexT upper_mesh_id = 1;
    constexpr int mesh_boundary_attribute_1 = 1;
    constexpr int mesh_boundary_attribute_2 = 3;
    registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parent_mesh, coordinates,
                                { mesh_boundary_attribute_1 }, { mesh_boundary_attribute_2 }, SURFACE_TO_SURFACE,
                                configuration.contact_case, configuration.method, configuration.model,
                                configuration.enforcement, BINNING_GRID, ExecutionMode::Sequential );
    constexpr RealT lower_mesh_penalty = 2.0;
    constexpr RealT upper_mesh_penalty = 6.0;
    setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );
    EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false ) );
    const auto& coupling_scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
    EXPECT_FALSE( coupling_scheme.hasContactFormulation() );
    EXPECT_FALSE( coupling_scheme.hasMfemJacobianData() );
    finalize();
  }
}

// Curved 2D coordinate spaces without LOR subdivision and three-dimensional parent meshes are rejected before
// selection.
TEST( CommonPlaneSelection, rejects_higher_order_without_lor_and_three_dimensional_geometry )
{
  constexpr int spatial_dim = 2;
  constexpr int three_dimensional = 3;
  for ( const int geometry_dim : { spatial_dim, three_dimensional } ) {
    constexpr int linear_order = 1;
    constexpr int quadratic_order = 2;
    const int coordinate_order = geometry_dim == spatial_dim ? quadratic_order : linear_order;
    constexpr int horizontal_element_count = 1;
    constexpr int vertical_element_count = 1;
    mfem::ParMesh parent_mesh = shared::ParMeshBuilder(
        MPI_COMM_WORLD, geometry_dim == spatial_dim
                            ? shared::MeshBuilder::SquareMesh( horizontal_element_count, vertical_element_count )
                            : shared::MeshBuilder::CubeMesh( 1, 1, 1 ) );
    mfem::H1_FECollection coordinate_collection( coordinate_order, geometry_dim );
    mfem::ParFiniteElementSpace coordinate_space( &parent_mesh, &coordinate_collection, geometry_dim );
    mfem::ParGridFunction coordinates( &coordinate_space );
    parent_mesh.GetNodes( coordinates );
    constexpr IndexT coupling_scheme_id = 0;
    constexpr IndexT lower_mesh_id = 0;
    constexpr IndexT upper_mesh_id = 1;
    constexpr int mesh_boundary_attribute_1 = 1;
    constexpr int mesh_boundary_attribute_2 = 3;
    registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parent_mesh, coordinates,
                                { mesh_boundary_attribute_1 }, { mesh_boundary_attribute_2 }, SURFACE_TO_SURFACE,
                                NO_CASE, COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID, ExecutionMode::Sequential );
    constexpr RealT lower_mesh_penalty = 2.0;
    constexpr RealT upper_mesh_penalty = 6.0;
    setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );
    auto& coupling_scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
    if ( geometry_dim == spatial_dim ) {
      // Disable LOR transfer on the quadratic 2D mesh so Common Plane sees an unrefined higher-order surface.
      coupling_scheme.setMfemMeshData( std::make_unique<MfemMeshData>(
          lower_mesh_id, upper_mesh_id, parent_mesh, coordinates, std::set<int>{ mesh_boundary_attribute_1 },
          std::set<int>{ mesh_boundary_attribute_2 }, ExecutionMode::Sequential, MemorySpace::Host, false ) );
    }
    EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false ) );
    EXPECT_FALSE( coupling_scheme.hasContactFormulation() );
    EXPECT_FALSE( coupling_scheme.hasMfemJacobianData() );
    finalize();
  }
}

// Higher-order 2D coordinates transferred through an LOR mesh match legacy one-point residuals and finite-difference
// checks of the residual Jacobian on parent-mesh displacement true DOFs.
TEST( CommonPlaneSelection, evaluates_residuals_and_jacobians_with_lor_subdivision )
{
  constexpr int lower_boundary_edge_count = 2;
  constexpr int upper_boundary_edge_count = 3;
  constexpr int vertical_element_count = 1;
  constexpr int upper_contact_boundary_attribute = 5;
  constexpr int upper_noncontact_boundary_attribute = 6;
  constexpr int upper_body_attribute = 2;
  // The lower body's top boundary has two edges. The upper body's bottom boundary has three edges, starts 0.01 below
  // the lower top boundary, and is shifted right by 0.13 so projection endpoints do not coincide under perturbations.
  mfem::ParMesh parent_mesh = shared::ParMeshBuilder(
      MPI_COMM_WORLD, shared::MeshBuilder::Unify(
                          { shared::MeshBuilder::SquareMesh( lower_boundary_edge_count, vertical_element_count ),
                            shared::MeshBuilder::SquareMesh( upper_boundary_edge_count, vertical_element_count )
                                .translate( { 0.13, 0.99 } )
                                .updateBdrAttrib( 1, upper_contact_boundary_attribute )
                                .updateBdrAttrib( 3, upper_noncontact_boundary_attribute )
                                .updateAttrib( 1, upper_body_attribute ) } ) );
  constexpr int spatial_dim = 2;
  constexpr int quadratic_order = 2;
  parent_mesh.SetCurvature( quadratic_order, /*discont=*/false, /*space_dim=*/spatial_dim, mfem::Ordering::byVDIM );
  auto* parent_mesh_nodes = dynamic_cast<mfem::ParGridFunction*>( parent_mesh.GetNodes() );
  ASSERT_NE( parent_mesh_nodes, nullptr );
  auto& coordinate_space = *parent_mesh_nodes->ParFESpace();
  mfem::ParGridFunction coordinates( &coordinate_space );
  coordinates = *parent_mesh_nodes;

  constexpr IndexT coupling_scheme_id = 0;
  constexpr IndexT lower_mesh_id = 0;
  constexpr IndexT upper_mesh_id = 1;
  constexpr int lower_contact_boundary_attribute = 3;
  registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parent_mesh, coordinates,
                              { lower_contact_boundary_attribute }, { upper_contact_boundary_attribute },
                              SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID,
                              ExecutionMode::Sequential );
  constexpr RealT lower_mesh_penalty = 2.0;
  constexpr RealT upper_mesh_penalty = 6.0;
  setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );

  const auto& coupling_scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
  ASSERT_NE( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), quadratic_order );
  EXPECT_TRUE( coupling_scheme.getMfemMeshData()->IsLORFieldTransferEnabled() );

  const auto parallelL2Norm = []( const mfem::Vector& v ) {
    return std::sqrt( mfem::InnerProduct( MPI_COMM_WORLD, v, v ) );
  };
  const auto redecomposeAndUpdate = [&]() {
    constexpr int contact_rank_count = 1;
    updateMfemParallelDecomposition( contact_rank_count, true );
    RealT dt = 1.0;
    ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  };

  redecomposeAndUpdate();
  mfem::Vector legacy_local_residual( coordinate_space.GetVSize() );
  legacy_local_residual = 0.0;
  getMfemResponse( coupling_scheme_id, legacy_local_residual );
  mfem::Vector legacy_true_residual( coordinate_space.GetTrueVSize() );
  coordinate_space.GetProlongationMatrix()->MultTranspose( legacy_local_residual, legacy_true_residual );
  ASSERT_GT( parallelL2Norm( legacy_true_residual ), 0.0 );

  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  EXPECT_NE( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), quadratic_order );
  EXPECT_TRUE( coupling_scheme.getMfemMeshData()->IsLORFieldTransferEnabled() );
  setQuadratureOrder( coupling_scheme_id, one_point_polynomial_order );
  redecomposeAndUpdate();
  EXPECT_FALSE( getMfemDfDx( coupling_scheme_id ) );
  auto residual_difference = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  residual_difference += legacy_true_residual;
  constexpr RealT residual_tolerance = 1.0e-11;
  EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );

#ifdef TRIBOL_USE_ENZYME
  // Enable the Jacobian, then override the LOR factor while the formulation is active and verify the residual Jacobian
  // on parent-mesh displacement true DOFs via finite differences.
  constexpr int overridden_lor_factor = 3;
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, true );
  setMfemLORFactor( coupling_scheme_id, overridden_lor_factor );
  EXPECT_FALSE( coupling_scheme.hasContactFormulation() );
  EXPECT_TRUE( coupling_scheme.hasMfemJacobianData() );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), overridden_lor_factor );
  redecomposeAndUpdate();
  auto assembled_jacobian = getMfemDfDx( coupling_scheme_id );
  ASSERT_TRUE( assembled_jacobian );

  const mfem::ParGridFunction original_coordinates( coordinates );
  // Perturb the x and y coordinates with an affine displacement field so the finite-difference residual change can be
  // compared with the assembled Jacobian applied to the same displacement.
  mfem::VectorFunctionCoefficient coordinate_direction_coefficient( spatial_dim,
                                                                    []( const mfem::Vector& x, mfem::Vector& v ) {
                                                                      v.SetSize( spatial_dim );
                                                                      v[0] = 0.03 * x[0] + 0.01 * x[1];
                                                                      v[1] = 0.02 * x[0] - 0.04 * x[1];
                                                                    } );
  mfem::ParGridFunction coordinate_direction( &coordinate_space );
  coordinate_direction.ProjectCoefficient( coordinate_direction_coefficient );
  mfem::Vector coordinate_true_direction;
  coordinate_direction.GetTrueDofs( coordinate_true_direction );
  mfem::Vector jacobian_action( coordinate_true_direction.Size() );
  ( *assembled_jacobian * shared::localEntries( coordinate_true_direction ) ).evalTo( jacobian_action );
  ASSERT_GT( parallelL2Norm( jacobian_action ), 0.0 );
  const RealT jacobian_action_norm = parallelL2Norm( jacobian_action );

  constexpr RealT finite_difference_step = 1.0e-6;
  constexpr RealT finite_difference_tolerance = 1.0e-7;
  coordinates = original_coordinates;
  coordinates.Add( finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  const auto increased_coordinate_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  coordinates = original_coordinates;
  coordinates.Add( -finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  auto finite_difference_error = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  finite_difference_error.Neg();
  finite_difference_error += increased_coordinate_residual;
  finite_difference_error /= 2.0 * finite_difference_step;
  finite_difference_error -= jacobian_action;
  EXPECT_LT( parallelL2Norm( finite_difference_error ), finite_difference_tolerance * ( 1.0 + jacobian_action_norm ) );
#endif

  finalize();
}

// Opting into quadrature subdivision on a quadratic 2D mesh disables LOR, evaluates direct quadratic residuals and
// finite-difference-verified Jacobians on parent-mesh true DOFs, and restores LOR when disabled.
TEST( CommonPlaneSelection, evaluates_quadratic_residuals_and_jacobians_with_subdivision )
{
  constexpr int lower_boundary_edge_count = 2;
  constexpr int upper_boundary_edge_count = 3;
  constexpr int vertical_element_count = 1;
  constexpr int upper_contact_boundary_attribute = 5;
  constexpr int upper_noncontact_boundary_attribute = 6;
  constexpr int upper_body_attribute = 2;
  // Two quadratic unit-square bodies: lower has 2 contact edges on y=1.0, upper has 3 contact edges on y=0.99 shifted
  // right by 0.13 so overlap endpoints do not coincide under coordinate perturbations.
  mfem::ParMesh parent_mesh = shared::ParMeshBuilder(
      MPI_COMM_WORLD, shared::MeshBuilder::Unify(
                          { shared::MeshBuilder::SquareMesh( lower_boundary_edge_count, vertical_element_count ),
                            shared::MeshBuilder::SquareMesh( upper_boundary_edge_count, vertical_element_count )
                                .translate( { 0.13, 0.99 } )
                                .updateBdrAttrib( 1, upper_contact_boundary_attribute )
                                .updateBdrAttrib( 3, upper_noncontact_boundary_attribute )
                                .updateAttrib( 1, upper_body_attribute ) } ) );
  constexpr int spatial_dim = 2;
  constexpr int quadratic_order = 2;
  parent_mesh.SetCurvature( quadratic_order, /*discont=*/false, /*space_dim=*/spatial_dim, mfem::Ordering::byVDIM );
  auto* parent_mesh_nodes = dynamic_cast<mfem::ParGridFunction*>( parent_mesh.GetNodes() );
  ASSERT_NE( parent_mesh_nodes, nullptr );
  auto& coordinate_space = *parent_mesh_nodes->ParFESpace();
  mfem::ParGridFunction coordinates( &coordinate_space );
  coordinates = *parent_mesh_nodes;

  constexpr IndexT coupling_scheme_id = 0;
  constexpr IndexT lower_mesh_id = 0;
  constexpr IndexT upper_mesh_id = 1;
  constexpr int lower_contact_boundary_attribute = 3;
  registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parent_mesh, coordinates,
                              { lower_contact_boundary_attribute }, { upper_contact_boundary_attribute },
                              SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID,
                              ExecutionMode::Sequential );
  constexpr RealT lower_mesh_penalty = 2.0;
  constexpr RealT upper_mesh_penalty = 6.0;
  setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );

  auto& coupling_scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
  // Subdivision requires opted-in Common Plane; calls before selection must fail without disabling LOR.
  EXPECT_SLIC_ERROR( enableQuadratureSubdivision( coupling_scheme_id, true, default_num_quadrature_subdivisions ) );
  ASSERT_NE( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), quadratic_order );
  EXPECT_TRUE( coupling_scheme.getMfemMeshData()->IsLORFieldTransferEnabled() );

  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  enableQuadratureSubdivision( coupling_scheme_id, true, min_num_quadrature_subdivisions );
  EXPECT_TRUE( coupling_scheme.getParameters().use_quadrature_subdivision );
  EXPECT_EQ( coupling_scheme.getParameters().num_quadrature_subdivisions, min_num_quadrature_subdivisions );
  enableQuadratureSubdivision( coupling_scheme_id, true, max_num_quadrature_subdivisions );
  EXPECT_EQ( coupling_scheme.getParameters().num_quadrature_subdivisions, max_num_quadrature_subdivisions );
  EXPECT_SLIC_ERROR( enableQuadratureSubdivision( coupling_scheme_id, true, min_num_quadrature_subdivisions - 1 ) );
  EXPECT_SLIC_ERROR( enableQuadratureSubdivision( coupling_scheme_id, true, max_num_quadrature_subdivisions + 1 ) );
  enableQuadratureSubdivision( coupling_scheme_id, true, default_num_quadrature_subdivisions );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), 0 );
  EXPECT_FALSE( coupling_scheme.getMfemMeshData()->IsLORFieldTransferEnabled() );

  const auto redecomposeAndUpdate = [&]() {
    constexpr int contact_rank_count = 1;
    updateMfemParallelDecomposition( contact_rank_count, true );
    RealT dt = 1.0;
    ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  };

  setQuadratureOrder( coupling_scheme_id, one_point_polynomial_order );
  redecomposeAndUpdate();
  EXPECT_FALSE( getMfemDfDx( coupling_scheme_id ) );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetFaceOrder(), QUADRATIC_LAGRANGE );
  EXPECT_GT( getMfemContactResidual( coupling_scheme_id ).globalNormL2(), 0.0 );

#ifdef TRIBOL_USE_ENZYME
  const auto parallelL2Norm = []( const mfem::Vector& v ) {
    return std::sqrt( mfem::InnerProduct( MPI_COMM_WORLD, v, v ) );
  };
  // Enable the Jacobian, then change pair-local subdivision and verify the residual Jacobian on parent-mesh
  // displacement true DOFs via finite differences.
  constexpr int overridden_num_subdivisions = 3;
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, true );
  enableQuadratureSubdivision( coupling_scheme_id, true, overridden_num_subdivisions );
  EXPECT_FALSE( coupling_scheme.hasContactFormulation() );
  EXPECT_TRUE( coupling_scheme.hasMfemJacobianData() );
  EXPECT_EQ( coupling_scheme.getParameters().num_quadrature_subdivisions, overridden_num_subdivisions );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  redecomposeAndUpdate();
  auto assembled_jacobian = getMfemDfDx( coupling_scheme_id );
  ASSERT_TRUE( assembled_jacobian );

  const mfem::ParGridFunction original_coordinates( coordinates );
  mfem::VectorFunctionCoefficient coordinate_direction_coefficient( spatial_dim,
                                                                    []( const mfem::Vector& x, mfem::Vector& v ) {
                                                                      v.SetSize( spatial_dim );
                                                                      v[0] = 0.03 * x[0] + 0.01 * x[1];
                                                                      v[1] = 0.02 * x[0] - 0.04 * x[1];
                                                                    } );
  mfem::ParGridFunction coordinate_direction( &coordinate_space );
  coordinate_direction.ProjectCoefficient( coordinate_direction_coefficient );
  mfem::Vector coordinate_true_direction;
  coordinate_direction.GetTrueDofs( coordinate_true_direction );
  mfem::Vector jacobian_action( coordinate_true_direction.Size() );
  ( *assembled_jacobian * shared::localEntries( coordinate_true_direction ) ).evalTo( jacobian_action );
  ASSERT_GT( parallelL2Norm( jacobian_action ), 0.0 );
  const RealT jacobian_action_norm = parallelL2Norm( jacobian_action );

  constexpr RealT finite_difference_step = 1.0e-6;
  constexpr RealT finite_difference_tolerance = 1.0e-7;
  coordinates = original_coordinates;
  coordinates.Add( finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  const auto increased_coordinate_residual = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  coordinates = original_coordinates;
  coordinates.Add( -finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  auto finite_difference_error = getMfemContactResidual( coupling_scheme_id ).copyToMfem();
  finite_difference_error.Neg();
  finite_difference_error += increased_coordinate_residual;
  finite_difference_error /= 2.0 * finite_difference_step;
  finite_difference_error -= jacobian_action;
  EXPECT_LT( parallelL2Norm( finite_difference_error ), finite_difference_tolerance * ( 1.0 + jacobian_action_norm ) );
#endif

  // Disabling quadrature subdivision restores LOR while keeping Common Plane active.
  enableQuadratureSubdivision( coupling_scheme_id, false );
  EXPECT_FALSE( coupling_scheme.getParameters().use_quadrature_subdivision );
  EXPECT_NE( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), quadratic_order );
  EXPECT_TRUE( coupling_scheme.getMfemMeshData()->IsLORFieldTransferEnabled() );

  // Re-enabling subdivision and then disabling Common Plane must also reset subdivision and restore LOR.
  enableQuadratureSubdivision( coupling_scheme_id, true, default_num_quadrature_subdivisions );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  EXPECT_FALSE( coupling_scheme.getParameters().use_quadrature_subdivision );
  EXPECT_NE( coupling_scheme.getMfemMeshData()->GetLORMesh(), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetLORFactor(), quadratic_order );
  EXPECT_TRUE( coupling_scheme.getMfemMeshData()->IsLORFieldTransferEnabled() );

  finalize();
}

/** @brief Build two unit-width quadrilaterals with aligned opposing contact edges.
 * @param penetration Positive normal overlap between the contact edges.
 * @return Mesh with the lower body and its contact edge assigned attribute 1 and the upper body and edge attribute 2.
 */
mfem::Mesh makeFlatTimestepContactPatch( RealT penetration )
{
  constexpr int spatial_dim = 2;
  const RealT lower_edge_y = 1.0 + 0.5 * penetration;
  const RealT upper_edge_y = 1.0 - 0.5 * penetration;
  mfem::Mesh serial_mesh( spatial_dim, 8, 2, 2 );
  serial_mesh.AddVertex( 0.0, 0.0 );
  serial_mesh.AddVertex( 1.0, 0.0 );
  serial_mesh.AddVertex( 1.0, lower_edge_y );
  serial_mesh.AddVertex( 0.0, lower_edge_y );
  serial_mesh.AddVertex( 0.0, upper_edge_y );
  serial_mesh.AddVertex( 1.0, upper_edge_y );
  serial_mesh.AddVertex( 1.0, 2.0 );
  serial_mesh.AddVertex( 0.0, 2.0 );
  const int lower_quad[4] = { 0, 1, 2, 3 };
  const int upper_quad[4] = { 4, 5, 6, 7 };
  serial_mesh.AddQuad( lower_quad, 1 );
  serial_mesh.AddQuad( upper_quad, 2 );
  const int lower_edge[2] = { 3, 2 };
  const int upper_edge[2] = { 4, 5 };
  serial_mesh.AddBdrSegment( lower_edge, 1 );
  serial_mesh.AddBdrSegment( upper_edge, 2 );
  serial_mesh.FinalizeQuadMesh( 1, 0, true );
  return serial_mesh;
}

/// Isolate the penalty and local bulk contributions from both penetration criteria.
constexpr TimestepCriteria contact_cfl_only{ .current_gap = false, .velocity_projection = false, .contact_cfl = true };
/// Request voting with all criteria disabled to check the no-vote result.
constexpr TimestepCriteria no_timestep_criteria{
    .current_gap = false, .velocity_projection = false, .contact_cfl = false };

// Both paths report missing fields. With fields, the CFL vote can exceed the incoming timestep and a
// tighter velocity projection wins when both criteria are enabled.
TEST( MfemCommonPlaneTimestepTest, takes_minimum_of_enabled_criteria )
{
  constexpr IndexT coupling_scheme_id = 0;
  constexpr int lower_mesh_id = 0;
  constexpr int upper_mesh_id = 1;
  constexpr int lower_contact_attribute = 1;
  constexpr int upper_contact_attribute = 2;
  constexpr int spatial_dim = 2;
  constexpr int linear_order = 1;

  auto serial_mesh = makeFlatTimestepContactPatch( 0.02 );
  mfem::ParMesh parallel_mesh( MPI_COMM_WORLD, serial_mesh );
  mfem::H1_FECollection fe_collection( linear_order, spatial_dim );
  mfem::ParFiniteElementSpace coord_space( &parallel_mesh, &fe_collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &coord_space );
  parallel_mesh.GetNodes( coords );

  // Approaching velocities: lower block (attribute 1) +vy = 10.0, upper block (attribute 2) -vy = -10.0.
  mfem::ParGridFunction velocity( &coord_space );
  mfem::Vector lower_vel( { 0.0, 10.0 } );
  mfem::Vector upper_vel( { 0.0, -10.0 } );
  mfem::VectorConstantCoefficient lower_vel_coeff( lower_vel );
  mfem::VectorConstantCoefficient upper_vel_coeff( upper_vel );
  mfem::PWVectorCoefficient vel_coeff( spatial_dim );
  vel_coeff.UpdateCoefficient( 1, lower_vel_coeff );
  vel_coeff.UpdateCoefficient( 2, upper_vel_coeff );
  velocity.ProjectCoefficient( vel_coeff );

  registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parallel_mesh, coords,
                              { lower_contact_attribute }, { upper_contact_attribute }, SURFACE_TO_SURFACE, NO_CASE,
                              COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID, ExecutionMode::Sequential );
  // Series penalty = 8 * 8 / (8 + 8) = 4.0.
  setMfemKinematicConstantPenalty( coupling_scheme_id, 8.0, 8.0 );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  setQuadratureOrder( coupling_scheme_id, 1 );  // Single midpoint quadrature point (phi = 0.5 on both endpoints).

  enableTimestepVote( coupling_scheme_id, true );
  setTimestepCriteria( coupling_scheme_id, contact_cfl_only );
  updateMfemParallelDecomposition( 1, true );
  RealT dt = 10.0;
  EXPECT_SLIC_ERROR( update( coupling_scheme_id, 0.0, dt ) );
  const bool abort_on_error = axom::slic::isAbortOnErrorsEnabled();
  axom::slic::disableAbortOnError();
  RealT failed_formulation_dt = 10.0;
  EXPECT_NE( update( coupling_scheme_id, 0.0, failed_formulation_dt ), 0 );
  axom::slic::setAbortOnError( abort_on_error );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  updateMfemParallelDecomposition( 1, true );
  EXPECT_SLIC_ERROR( update( coupling_scheme_id, 0.0, dt ) );
  axom::slic::disableAbortOnError();
  RealT failed_legacy_dt = 10.0;
  EXPECT_NE( update( coupling_scheme_id, 0.0, failed_legacy_dt ), 0 );
  axom::slic::setAbortOnError( abort_on_error );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );

  std::vector<ContactCflElement> boundary( parallel_mesh.GetNBE(), { 0.125 } );
  registerMfemContactCfl( coupling_scheme_id, { boundary.data(), boundary.size() } );
  setExplicitIntegratorStabilityFactor( coupling_scheme_id, 2.0 );
  updateMfemParallelDecomposition( 1, true );
  dt = 0.5;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  // Each side contributes 0.125 to the trace. The effective penalty of 4 gives unit frequency.
  EXPECT_NEAR( dt, 2.0, 1.0e-10 );

  // Direct ContactFormulation calls control timestep calculation per call via
  // ContactFormulationInputs::compute_time_step.
  {
    auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
    const auto* formulation = scheme.getContactFormulation();
    ASSERT_NE( formulation, nullptr );
    const auto skipped_result =
        formulation->computeNodalResiduals( scheme.getMesh1().getView(), scheme.getMesh2().getView(), {} );
    ASSERT_TRUE( skipped_result.residual );
    EXPECT_FALSE( skipped_result.time_step.has_value() );

    ContactFormulationInputs requested_inputs;
    requested_inputs.compute_time_step = true;
    requested_inputs.dt = 0.5;
    const auto requested_result = formulation->computeNodalResiduals( scheme.getMesh1().getView(),
                                                                      scheme.getMesh2().getView(), requested_inputs );
    ASSERT_TRUE( requested_result.time_step.has_value() );
    EXPECT_NEAR( *requested_result.time_step, 2.0, 1.0e-10 );
  }

  // When voting is enabled but no criteria are active, dt must be set to +infinity.
  setTimestepCriteria( coupling_scheme_id, no_timestep_criteria );
  dt = 1.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  EXPECT_TRUE( std::isinf( dt ) );

  registerMfemVelocity( coupling_scheme_id, velocity );
  setTimestepPenFrac( coupling_scheme_id, 0.3 );
  setTimestepCriteria( coupling_scheme_id, TimestepCriteria{} );
  updateMfemParallelDecomposition( 1, true );
  dt = 10.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  // Element thickness is ~1.01 on both blocks; relative closing speed is 20.0 -> dt_vel = 0.3 * 1.01 / 20.0 = 0.01515.
  EXPECT_NEAR( dt, 0.3 * 1.01 / 20.0, 1.0e-3 );

  // Verify disabling timestep voting leaves dt unchanged and rejects direct compute_time_step requests.
  enableTimestepVote( coupling_scheme_id, false );
  dt = 10.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  EXPECT_EQ( dt, 10.0 );
  {
    auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
    ContactFormulationInputs requested_inputs;
    requested_inputs.compute_time_step = true;
    EXPECT_SLIC_ERROR( scheme.getContactFormulation()->computeNodalResiduals(
        scheme.getMesh1().getView(), scheme.getMesh2().getView(), requested_inputs ) );
  }

  finalize();
}

/** @brief Check element penalties on LOR and quadratic edges on each execution backend. */
class MfemCommonPlaneLorCflTest : public testing::TestWithParam<ExecutionMode> {};

// The two LOR centroids and the single quadratic centroid sample different moduli. Both sampled fields must survive
// destruction of the coefficient, and the quadratic sample must determine the contact CFL vote.
TEST_P( MfemCommonPlaneLorCflTest, retains_element_modulus_across_subdivision )
{
  constexpr IndexT scheme_id = 0;
  constexpr RealT penetration = 0.02;
  constexpr RealT trace_coefficient = 4.0;
  constexpr RealT stability_factor = 2.0;
  constexpr RealT lower_scale = 2.0;
  constexpr RealT upper_scale = 3.0;
  constexpr int quadratic_order = 2;
  constexpr int spatial_dim = 2;
  auto serial_mesh = makeFlatTimestepContactPatch( penetration );
  mfem::ParMesh parent_mesh( MPI_COMM_WORLD, serial_mesh );
  parent_mesh.SetCurvature( quadratic_order );
  mfem::H1_FECollection collection( quadratic_order, spatial_dim );
  mfem::ParFiniteElementSpace space( &parent_mesh, &collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &space );
  parent_mesh.GetNodes( coords );
  const mfem::ParGridFunction reference_coords( coords );

  registerMfemCouplingScheme( scheme_id, 0, 1, parent_mesh, coords, { 1 }, { 2 }, SURFACE_TO_SURFACE, NO_CASE,
                              COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID, GetParam() );
  registerMfemReferenceCoords( scheme_id, reference_coords );
  {
    mfem::FunctionCoefficient modulus( []( const mfem::Vector& x ) { return 4.0 + 2.0 * x[0]; } );
    setMfemKinematicElementPenalty( scheme_id, modulus );
  }
  setMfemUseCommonPlaneFormulation( scheme_id, true, false );
  setMfemKinematicPenaltyScale( scheme_id, lower_scale, upper_scale );
  const auto& scheme = CouplingSchemeManager::getInstance().at( scheme_id );
  auto& mesh_data = *scheme.getMfemMeshData();
  RealT dt = 10.0;
  const auto update_contact = [&]() {
    updateMfemParallelDecomposition( 1, true );
    dt = 10.0;
    ASSERT_EQ( update( 0, 0.0, dt ), 0 );
  };
  const auto check_modulus_samples = [&]( std::initializer_list<RealT> expected ) {
    for ( const auto* mesh : { &scheme.getMesh1(), &scheme.getMesh2() } ) {
      const auto samples = mesh->getElementData().m_mat_mod;
      ArrayT<RealT, 1, MemorySpace::Host> host_samples( samples );
      int count = static_cast<int>( host_samples.size() );
      MPI_Allreduce( MPI_IN_PLACE, &count, 1, MPI_INT, MPI_SUM, MPI_COMM_WORLD );
      EXPECT_EQ( count, expected.size() );
      if ( !host_samples.empty() ) {
        ASSERT_EQ( host_samples.size(), expected.size() );
        std::sort( host_samples.begin(), host_samples.end() );
        auto sample = host_samples.begin();
        for ( RealT value : expected ) {
          EXPECT_NEAR( *sample++, value, 1.0e-12 );
        }
      }
    }
  };

  update_contact();
  check_modulus_samples( { 4.5, 5.5 } );
  enableQuadratureSubdivision( scheme_id, true );
  const std::vector<ContactCflElement> boundary( parent_mesh.GetNBE(), { trace_coefficient } );
  registerMfemContactCfl( scheme_id, { boundary.data(), boundary.size() } );
  enableTimestepVote( scheme_id, true );
  setTimestepCriteria( scheme_id, contact_cfl_only );
  setExplicitIntegratorStabilityFactor( scheme_id, stability_factor );
  update_contact();
  constexpr RealT quadratic_modulus = 5.0;
  check_modulus_samples( { quadratic_modulus } );
  // Both sides have the same thickness and contribute the same trace coefficient.
  constexpr RealT thickness = 1.0 + 0.5 * penetration;
  const auto expected_vote = [&]( RealT modulus ) {
    const RealT stiffness = modulus / ( thickness * ( 1.0 / lower_scale + 1.0 / upper_scale ) );
    return stability_factor / std::sqrt( stiffness * ( 2.0 * trace_coefficient ) );
  };
  EXPECT_NEAR( dt, expected_vote( quadratic_modulus ), 1.0e-10 );

  // After restoring LOR, the stiffer of the two aligned pairs must control the vote.
  enableQuadratureSubdivision( scheme_id, false );
  update_contact();
  check_modulus_samples( { 4.5, 5.5 } );
  EXPECT_NEAR( dt, expected_vote( 5.5 ), 1.0e-10 );
  enableTimestepVote( scheme_id, false );

  constexpr int new_lor_factor = 3;
  setMfemLORFactor( scheme_id, new_lor_factor );
  EXPECT_FALSE( mesh_data.HasMaterialModulus() );
  {
    mfem::ConstantCoefficient modulus( quadratic_modulus );
    updateMfemMaterialModulus( scheme_id, modulus );
  }
  update_contact();
  check_modulus_samples( { quadratic_modulus, quadratic_modulus, quadratic_modulus } );
  finalize();
}

INSTANTIATE_TEST_SUITE_P( execution_modes, MfemCommonPlaneLorCflTest, tribol::detail::enabledExecutionModes() );

INSTANTIATE_TEST_SUITE_P( quadrature, MfemCommonPlaneTest,
                          testing::Values( one_point_polynomial_order, two_point_polynomial_order,
                                           three_point_polynomial_order ) );
}  // namespace

/** @brief Run MFEM integration tests with MPI and SLIC initialized. @param argc Argument count. @param argv Arguments.
 * @return Test status. */
int main( int argc, char** argv )
{
  MPI_Init( &argc, &argv );
  testing::InitGoogleTest( &argc, argv );
  axom::slic::SimpleLogger logger;
#if defined( TRIBOL_USE_CUDA ) && defined( MFEM_USE_CUDA )
  mfem::Device device( "cuda" );
#elif defined( TRIBOL_USE_HIP ) && defined( MFEM_USE_HIP )
  mfem::Device device( "hip" );
#endif
  const int test_status = RUN_ALL_TESTS();
  MPI_Finalize();
  return test_status;
}
