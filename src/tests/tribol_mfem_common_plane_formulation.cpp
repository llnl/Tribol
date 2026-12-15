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
 * contact elements. Timestep tests compare bounds on parent true DOFs for the formulation and legacy penalty force
 * laws, including LOR transfer and legacy damping. Pair-level quadrature and derivatives are tested separately.
 */
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <string>
#ifdef TRIBOL_USE_CUDA
#include <cuda_runtime.h>
#endif
#include "gtest/gtest.h"
#include "SlicErrorTest.hpp"
#include "ExecutionTest.hpp"
#include "axom/slic/core/SimpleLogger.hpp"
#include "mfem.hpp"
#include "shared/math/ParSparseMat.hpp"
#include "shared/mesh/MeshBuilder.hpp"
#include "tribol/interface/tribol.hpp"
#include "tribol/interface/mfem_tribol.hpp"
#include "tribol/mesh/CouplingScheme.hpp"
#include "tribol/physics/CommonPlaneFormulation.hpp"
#include "tribol/physics/timestep/TimestepCalculator.hpp"
#include "tribol/enforcement/PenaltyStiffness.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/integ/QuadratureRuleGeneratorFactory.hpp"
#include "tribol/search/CoarseSearchFactory.hpp"
#include "tribol/search/PairListBuilder.hpp"
#include "tribol/search/ProjectedEdgeSearch.hpp"

namespace {
using namespace tribol;

constexpr int one_point_polynomial_order = EdgeQuadratureRuleGenerator<1>::polynomial_order;
constexpr int two_point_polynomial_order = EdgeQuadratureRuleGenerator<2>::polynomial_order;
constexpr int three_point_polynomial_order = EdgeQuadratureRuleGenerator<3>::polynomial_order;

/**
 * @brief Compute elementwise reciprocals using MFEM's configured execution backend.
 * @param values Input values.
 * @param reciprocals Output reciprocals with the same size as values.
 */
void setVectorReciprocals( const mfem::Vector& values, mfem::Vector& reciprocals )
{
  const auto* input_values = values.Read();
  auto* output_values = reciprocals.Write();
  mfem::forall( reciprocals.Size(),
                [=] MFEM_HOST_DEVICE( int entry ) { output_values[entry] = 1.0 / input_values[entry]; } );
}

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
  ASSERT_NE( couplingScheme().getContactFormulationResult().residual, nullptr );
  EXPECT_EQ( couplingScheme().getContactFormulationResult().df_dx, nullptr );
  EXPECT_EQ( getMfemDfDx( coupling_scheme_id ), nullptr );
  auto residual_difference = getMfemContactResidual( coupling_scheme_id );
  EXPECT_GT( parallelL2Norm( residual_difference ), 0.0 );
  residual_difference += legacy_true_residual;
  EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );

  setMfemKinematicPenaltyScale( coupling_scheme_id, 2.0, 2.0 );
  redecomposeAndUpdate();
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  auto scaled_residual_difference = getMfemContactResidual( coupling_scheme_id );
  scaled_residual_difference.Add( 2.0, legacy_true_residual );
  EXPECT_LT( parallelL2Norm( scaled_residual_difference ), residual_tolerance );
}

TEST_P( MfemCommonPlaneTest, vector_cfl_does_not_prepare_matrix_transfer_until_fallback )
{
  mfem::ParGridFunction inverse_mass( coordinate_space_.get() );
  inverse_mass = 1.0;
  registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  TimestepCriteria criteria;
  criteria.current_gap = false;
  criteria.velocity_projection = false;
  setTimestepCriteria( coupling_scheme_id, criteria );
  enableTimestepVote( coupling_scheme_id, true );
  enableCommonPlaneFormulation( false );

  redecomposeAndUpdate();
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );

#ifdef TRIBOL_USE_ENZYME
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true );
  redecomposeAndUpdate();
  EXPECT_TRUE( couplingScheme().hasMfemJacobianData() );
  ASSERT_NE( couplingScheme().getContactFormulationResult().df_dx, nullptr );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
#endif

  criteria.estimate_nodal_penalty_cfl = true;
  setTimestepCriteria( coupling_scheme_id, criteria );
  redecomposeAndUpdate();
  EXPECT_TRUE( couplingScheme().hasMfemJacobianData() );
  ASSERT_TRUE( couplingScheme().getContactFormulationResult().time_step.has_value() );
}

TEST_P( MfemCommonPlaneTest, inverse_mass_operator_reselects_matrix_cfl_without_redecomposition )
{
  mfem::ParGridFunction inverse_mass( coordinate_space_.get() );
  inverse_mass = 1.0;
  registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  TimestepCriteria criteria;
  criteria.current_gap = false;
  criteria.velocity_projection = false;
  setTimestepCriteria( coupling_scheme_id, criteria );
  enableTimestepVote( coupling_scheme_id, true );
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  ASSERT_FALSE( couplingScheme().hasMfemJacobianData() );

  mfem::IdentityOperator inverse_mass_operator( coordinate_space_->GetTrueVSize() );
  registerMfemInverseMassOperator( coupling_scheme_id, inverse_mass_operator );
  RealT dt = 1.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  EXPECT_TRUE( couplingScheme().hasMfemJacobianData() );
  EXPECT_TRUE( std::isfinite( dt ) );
  EXPECT_GT( dt, 0.0 );
}

// Changing evaluation mode must rebuild the formulation and release matrix data; unavailable Enzyme must be rejected
// before changing an active residual-only formulation or clearing its outputs.
TEST_P( MfemCommonPlaneTest, changes_jacobian_mode_without_changing_residuals )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation( false );
  redecomposeAndUpdate();
  const auto residual_only = getMfemContactResidual( coupling_scheme_id );
#ifdef TRIBOL_USE_ENZYME
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true );
  EXPECT_TRUE( couplingScheme().hasMfemJacobianData() );
  redecomposeAndUpdate();
  ASSERT_NE( couplingScheme().getContactFormulationResult().df_dx, nullptr );
  auto jacobian_mode_residual_difference = getMfemContactResidual( coupling_scheme_id );
  jacobian_mode_residual_difference -= residual_only;
  EXPECT_LT( parallelL2Norm( jacobian_mode_residual_difference ), residual_tolerance );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
#else
  auto* residual_only_formulation = couplingScheme().getContactFormulation();
  EXPECT_SLIC_ERROR( setMfemUseCommonPlaneFormulation( coupling_scheme_id, true ) );
  EXPECT_EQ( couplingScheme().getContactFormulation(), residual_only_formulation );
  EXPECT_FALSE( couplingScheme().getParameters().common_plane_compute_jacobian );
#endif
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  redecomposeAndUpdate();
  EXPECT_EQ( couplingScheme().getContactFormulationResult().df_dx, nullptr );
  auto restored_residual_difference = getMfemContactResidual( coupling_scheme_id );
  restored_residual_difference -= residual_only;
  EXPECT_LT( parallelL2Norm( restored_residual_difference ), residual_tolerance );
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
  ASSERT_NE( couplingScheme().getContactFormulationResult().residual, nullptr );
  EXPECT_EQ( couplingScheme().getContactFormulationResult().df_dx, nullptr );
  EXPECT_FALSE( couplingScheme().hasMfemJacobianData() );
  EXPECT_LT( parallelL2Norm( getMfemContactResidual( coupling_scheme_id ) ), residual_tolerance );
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
  auto residual_difference = assembled_residual;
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

// Jacobian getters return independent copies, so repeated calls must not consume the cached result.
TEST_P( MfemCommonPlaneTest, jacobian_getters_preserve_cached_result )
{
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto first_jacobian_copy = getMfemDfDx( coupling_scheme_id );
  const auto second_jacobian_copy = getMfemDfDx( coupling_scheme_id );
  ASSERT_NE( first_jacobian_copy, nullptr );
  ASSERT_NE( second_jacobian_copy, nullptr );
  ASSERT_NE( couplingScheme().getContactFormulationResult().df_dx, nullptr );
  EXPECT_NE( first_jacobian_copy.get(), second_jacobian_copy.get() );
  EXPECT_NE( first_jacobian_copy.get(), couplingScheme().getContactFormulationResult().df_dx.get() );
  mfem::Vector displacement_direction( first_jacobian_copy->Width() );
  mfem::Vector first_jacobian_action( first_jacobian_copy->Height() );
  mfem::Vector second_jacobian_action( second_jacobian_copy->Height() );
  for ( int dof = 0; dof < displacement_direction.Size(); ++dof ) {
    displacement_direction[dof] = 1.0 + 0.1 * dof;
  }
  shared::ConstParSparseMatView( *first_jacobian_copy ).mult( displacement_direction, first_jacobian_action );
  shared::ConstParSparseMatView( *second_jacobian_copy ).mult( displacement_direction, second_jacobian_action );
  second_jacobian_action -= first_jacobian_action;
  EXPECT_EQ( parallelL2Norm( second_jacobian_action ), 0.0 );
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
  mfem::Vector displacement_direction( series_penalty_jacobian->Width() );
  mfem::Vector series_penalty_jacobian_action( series_penalty_jacobian->Height() );
  for ( int dof = 0; dof < displacement_direction.Size(); ++dof ) {
    displacement_direction[dof] = 1.0 + 0.1 * dof;
  }
  shared::ConstParSparseMatView( *series_penalty_jacobian )
      .mult( displacement_direction, series_penalty_jacobian_action );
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
    ASSERT_NE( average_penalty_result.residual, nullptr );
    ASSERT_NE( average_penalty_result.df_dx, nullptr );
    EXPECT_FALSE( average_penalty_result.energy.has_value() );
    // The configured stiffnesses 2 and 6 have arithmetic mean 4 and series stiffness 1.5.
    constexpr RealT stiffness_ratio = 4.0 / 1.5;
    average_penalty_result.residual->Add( -stiffness_ratio, series_penalty_residual );
    EXPECT_LT( parallelL2Norm( *average_penalty_result.residual ), residual_tolerance );
    mfem::Vector average_penalty_jacobian_action( average_penalty_result.df_dx->Height() );
    shared::ConstParSparseMatView( *average_penalty_result.df_dx )
        .mult( displacement_direction, average_penalty_jacobian_action );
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
  ASSERT_NE( retained_result.residual, nullptr );
  ASSERT_NE( retained_result.df_dx, nullptr );
  EXPECT_FALSE( retained_result.energy.has_value() );
  EXPECT_FALSE( retained_result.time_step.has_value() );
  EXPECT_EQ( retained_result.gap, nullptr );
  EXPECT_EQ( retained_result.pressure, nullptr );
  EXPECT_EQ( retained_result.weighted_gap_jacobian, nullptr );
  EXPECT_EQ( retained_result.df_dp, nullptr );
  EXPECT_EQ( couplingScheme().getContactFormulationResult().residual, nullptr );
  const mfem::HypreParVector retained_residual_copy( *retained_result.residual );
  ASSERT_GT( parallelL2Norm( retained_residual_copy ), 0.0 );

  auto subsequent_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  auto subsequent_residual_difference = *subsequent_result.residual;
  subsequent_residual_difference -= retained_residual_copy;
  EXPECT_LT( parallelL2Norm( subsequent_residual_difference ), residual_tolerance );
  couplingScheme().setContactFormulation( nullptr );
  auto retained_residual_difference = *retained_result.residual;
  retained_residual_difference -= retained_residual_copy;
  EXPECT_EQ( parallelL2Norm( retained_residual_difference ), 0.0 );
  mfem::Vector displacement_direction( retained_result.df_dx->Width() );
  mfem::Vector retained_jacobian_action( retained_result.df_dx->Height() );
  displacement_direction = 1.0;
  shared::ConstParSparseMatView( *retained_result.df_dx ).mult( displacement_direction, retained_jacobian_action );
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
  const auto baseline_residual = getMfemContactResidual( coupling_scheme_id );
  auto& mfem_mesh_data = *couplingScheme().getMfemMeshData();
  mfem_mesh_data.SetMesh1KinematicConstantPenalty( 4.0 );
  mfem_mesh_data.SetMesh2KinematicConstantPenalty( 12.0 );
  mfem_mesh_data.SetMesh1KinematicPenaltyScale( 2.0 );
  mfem_mesh_data.SetMesh2KinematicPenaltyScale( 2.0 );
  setPenaltyScale( lower_mesh_id, 2.0 );
  setPenaltyScale( upper_mesh_id, 2.0 );
  auto retained_penalty_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  retained_penalty_result.residual->Add( -1.0, baseline_residual );
  EXPECT_LT( parallelL2Norm( *retained_penalty_result.residual ), residual_tolerance );

  couplingScheme().invalidateContactFormulation();
  ASSERT_TRUE( couplingScheme().init() );
  auto rebuilt_penalty_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  rebuilt_penalty_result.residual->Add( -4.0, baseline_residual );
  EXPECT_LT( parallelL2Norm( *rebuilt_penalty_result.residual ), residual_tolerance );
}

// Constants and scales set through the MFEM interface rebuild the formulation without changing the decomposition.
TEST_P( MfemCommonPlaneTest, uses_changed_constants_without_decomposition_refresh )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto baseline_residual = getMfemContactResidual( coupling_scheme_id );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 4.0, 12.0 );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  ASSERT_TRUE( couplingScheme().init() );
  auto changed_constants = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  changed_constants.residual->Add( -2.0, baseline_residual );
  EXPECT_LT( parallelL2Norm( *changed_constants.residual ), residual_tolerance );
  setMfemKinematicPenaltyScale( coupling_scheme_id, 2.0, 2.0 );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  ASSERT_TRUE( couplingScheme().init() );
  auto changed_constants_and_scales_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  // Doubling both constants and both scales multiplies the effective series stiffness by four.
  changed_constants_and_scales_result.residual->Add( -4.0, baseline_residual );
  EXPECT_LT( parallelL2Norm( *changed_constants_and_scales_result.residual ), residual_tolerance );
  RealT dt = 1.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  auto updated_residual_difference = getMfemContactResidual( coupling_scheme_id );
  updated_residual_difference.Add( -4.0, baseline_residual );
  EXPECT_LT( parallelL2Norm( updated_residual_difference ), residual_tolerance );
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
  const auto scaled_penalty_residual = getMfemContactResidual( coupling_scheme_id );
  // Resetting constants clears registered scales even while the decomposed meshes still contain earlier scales.
  setMfemKinematicConstantPenalty( coupling_scheme_id, lower_mesh_penalty, upper_mesh_penalty );
  EXPECT_FALSE( couplingScheme().hasContactFormulation() );
  ASSERT_TRUE( couplingScheme().init() );
  auto unscaled_penalty_result = couplingScheme().getContactFormulation()->computeNodalResiduals(
      couplingScheme().getMesh1().getView(), couplingScheme().getMesh2().getView(), {} );
  // Scaled constants 4 and 18 give stiffness 36/11; unscaled constants 2 and 6 give stiffness 1.5.
  unscaled_penalty_result.residual->Add( -11.0 / 24.0, scaled_penalty_residual );
  EXPECT_LT( parallelL2Norm( *unscaled_penalty_result.residual ), residual_tolerance );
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
  auto residual_difference = getMfemContactResidual( coupling_scheme_id );
  residual_difference += legacy_true_residual;
  if ( GetParam() == one_point_polynomial_order ) {
    EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );
  } else {
    EXPECT_GT( parallelL2Norm( residual_difference ), residual_tolerance );
  }
}

// Residual Jacobians on parent-mesh displacement true DOFs differentiate through pair maps and MPI transfers.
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
  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  auto assembled_jacobian = getMfemDfDx( coupling_scheme_id );
  ASSERT_NE( assembled_jacobian, nullptr );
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
  shared::ConstParSparseMatView( *assembled_jacobian ).mult( coordinate_true_direction, jacobian_action );
  constexpr RealT finite_difference_step = 1.0e-6;
  constexpr RealT finite_difference_tolerance = 1.0e-7;
  *coordinates_ = original_coordinates;
  coordinates_->Add( finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  const auto increased_coordinate_residual = getMfemContactResidual( coupling_scheme_id );
  *coordinates_ = original_coordinates;
  coordinates_->Add( -finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  auto finite_difference_error = getMfemContactResidual( coupling_scheme_id );
  finite_difference_error.Neg();
  finite_difference_error += increased_coordinate_residual;
  finite_difference_error /= 2.0 * finite_difference_step;
  finite_difference_error -= jacobian_action;
  EXPECT_LT( parallelL2Norm( finite_difference_error ),
             finite_difference_tolerance * ( 1.0 + parallelL2Norm( jacobian_action ) ) );
  *coordinates_ = original_coordinates;
}

// Enabling after legacy evaluation, changing penalties, rebuilding, and disabling must preserve transfers and signs.
TEST_P( MfemCommonPlaneTest, rebuilds_and_restores_legacy_response )
{
  constexpr RealT residual_tolerance = 1.0e-11;
  redecomposeAndUpdate();
  couplingScheme().setFixedBinning( true );  // Re-enabling legacy contact must discard a previously cached pair list.

  enableCommonPlaneFormulation();
  redecomposeAndUpdate();
  const auto baseline_residual = getMfemContactResidual( coupling_scheme_id );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 4.0, 12.0 );
  redecomposeAndUpdate();
  auto doubled_penalty_residual = getMfemContactResidual( coupling_scheme_id );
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
  EXPECT_GT( parallelL2Norm( getMfemContactResidual( coupling_scheme_id ) ), 0.0 );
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
    EXPECT_EQ( couplingScheme().getContactFormulationResult().df_dx, nullptr );
    auto residual_difference = getMfemContactResidual( coupling_scheme_id );
    if ( execution_mode == ExecutionMode::Sequential ) {
      sequential_residual.SetSize( residual_difference.Size() );
      sequential_residual = residual_difference;
    }
    residual_difference -= sequential_residual;
    EXPECT_LT( parallelL2Norm( residual_difference ), residual_tolerance );
#ifdef TRIBOL_USE_ENZYME
    enableCommonPlaneFormulation();
    redecomposeAndUpdate();
    ASSERT_NE( couplingScheme().getContactFormulationResult().df_dx, nullptr );
    residual_difference = getMfemContactResidual( coupling_scheme_id );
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
  const auto retained_residual = getMfemContactResidual( coupling_scheme_id );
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
  auto restored_residual_difference = getMfemContactResidual( coupling_scheme_id );
  restored_residual_difference -= retained_residual;
  EXPECT_LT( parallelL2Norm( restored_residual_difference ), residual_tolerance );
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
  EXPECT_EQ( getMfemDfDx( coupling_scheme_id ), nullptr );
  auto residual_difference = getMfemContactResidual( coupling_scheme_id );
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
  ASSERT_NE( assembled_jacobian, nullptr );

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
  shared::ConstParSparseMatView( *assembled_jacobian ).mult( coordinate_true_direction, jacobian_action );
  ASSERT_GT( parallelL2Norm( jacobian_action ), 0.0 );
  const RealT jacobian_action_norm = parallelL2Norm( jacobian_action );

  constexpr RealT finite_difference_step = 1.0e-6;
  constexpr RealT finite_difference_tolerance = 1.0e-7;
  coordinates = original_coordinates;
  coordinates.Add( finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  const auto increased_coordinate_residual = getMfemContactResidual( coupling_scheme_id );
  coordinates = original_coordinates;
  coordinates.Add( -finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  auto finite_difference_error = getMfemContactResidual( coupling_scheme_id );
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

  const auto parallelL2Norm = []( const mfem::Vector& v ) {
    return std::sqrt( mfem::InnerProduct( MPI_COMM_WORLD, v, v ) );
  };
  const auto redecomposeAndUpdate = [&]() {
    constexpr int contact_rank_count = 1;
    updateMfemParallelDecomposition( contact_rank_count, true );
    RealT dt = 1.0;
    ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  };

  setQuadratureOrder( coupling_scheme_id, one_point_polynomial_order );
  redecomposeAndUpdate();
  EXPECT_EQ( getMfemDfDx( coupling_scheme_id ), nullptr );
  EXPECT_EQ( coupling_scheme.getMfemMeshData()->GetFaceOrder(), QUADRATIC_LAGRANGE );
  EXPECT_GT( parallelL2Norm( getMfemContactResidual( coupling_scheme_id ) ), 0.0 );

#ifdef TRIBOL_USE_ENZYME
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
  ASSERT_NE( assembled_jacobian, nullptr );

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
  shared::ConstParSparseMatView( *assembled_jacobian ).mult( coordinate_true_direction, jacobian_action );
  ASSERT_GT( parallelL2Norm( jacobian_action ), 0.0 );
  const RealT jacobian_action_norm = parallelL2Norm( jacobian_action );

  constexpr RealT finite_difference_step = 1.0e-6;
  constexpr RealT finite_difference_tolerance = 1.0e-7;
  coordinates = original_coordinates;
  coordinates.Add( finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  const auto increased_coordinate_residual = getMfemContactResidual( coupling_scheme_id );
  coordinates = original_coordinates;
  coordinates.Add( -finite_difference_step, coordinate_direction );
  redecomposeAndUpdate();
  auto finite_difference_error = getMfemContactResidual( coupling_scheme_id );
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

constexpr TimestepCriteria nodal_cfl_only{ .current_gap = false, .velocity_projection = false };
constexpr TimestepCriteria pair_cfl_only{
    .current_gap = false, .velocity_projection = false, .nodal_penalty_cfl = false, .pair_spring_mass_cfl = true };
constexpr TimestepCriteria no_timestep_criteria{
    .current_gap = false, .velocity_projection = false, .nodal_penalty_cfl = false };

TEST( MfemCommonPlaneTimestepBenchmark, DISABLED_full_cfl_vote_on_contact_geometry )
{
  int mpi_size = 0;
  MPI_Comm_size( MPI_COMM_WORLD, &mpi_size );
  ASSERT_EQ( mpi_size, 1 );

  constexpr IndexT coupling_scheme_id = 0;
  constexpr int lower_mesh_id = 0;
  constexpr int upper_mesh_id = 1;
  constexpr int linear_order = 1;
  constexpr int vertical_element_count = 1;
  constexpr int upper_body_attribute = 2;
  constexpr RealT initial_penetration = 0.01;
  constexpr RealT inverse_mass_value = 0.25;
  constexpr RealT penalty_stiffness = 8.0;
  constexpr int default_edge_count = 32;
  constexpr int default_repetitions = 6;
  const int edge_count =
      std::getenv( "TRIBOL_CFL_VOTE_EDGES" ) ? std::stoi( std::getenv( "TRIBOL_CFL_VOTE_EDGES" ) ) : default_edge_count;
  const int repetitions = std::getenv( "TRIBOL_CFL_VOTE_REPETITIONS" )
                              ? std::stoi( std::getenv( "TRIBOL_CFL_VOTE_REPETITIONS" ) )
                              : default_repetitions;
  ASSERT_GT( edge_count, 0 );
  ASSERT_GT( repetitions, 0 );
  const bool three_dimensional = std::getenv( "TRIBOL_CFL_VOTE_3D" ) != nullptr;
  const bool estimate_with_lanczos = std::getenv( "TRIBOL_CFL_VOTE_LANCZOS" ) != nullptr;
  const std::string criterion =
      std::getenv( "TRIBOL_CFL_VOTE_CRITERION" ) ? std::getenv( "TRIBOL_CFL_VOTE_CRITERION" ) : "nodal";
  const std::string mass = std::getenv( "TRIBOL_CFL_VOTE_MASS" ) ? std::getenv( "TRIBOL_CFL_VOTE_MASS" ) : "uniform";
  ASSERT_TRUE( criterion == "nodal" || criterion == "pair" || criterion == "matrix" || criterion == "none" );
  ASSERT_TRUE( mass == "uniform" || mass == "lumped" || mass == "consistent" );
  ASSERT_FALSE( estimate_with_lanczos && criterion != "nodal" );
  ASSERT_FALSE( mass == "consistent" && ( criterion == "pair" || criterion == "nodal" ) );
  const int spatial_dim = three_dimensional ? 3 : 2;
  const int upper_edge_count = edge_count + edge_count / 2;
  const int lower_contact_attribute = three_dimensional ? 6 : 3;
  const int upper_contact_attribute = three_dimensional ? 7 : 5;
  const ExecutionMode execution_mode =
#ifdef TRIBOL_USE_CUDA
      std::getenv( "TRIBOL_CFL_VOTE_GPU" ) ? ExecutionMode::Cuda : ExecutionMode::Sequential;
#else
      ExecutionMode::Sequential;
#endif

  auto serial_mesh =
      three_dimensional
          ? shared::MeshBuilder::Unify(
                { shared::MeshBuilder::CubeMesh( edge_count, edge_count, vertical_element_count ),
                  shared::MeshBuilder::CubeMesh( upper_edge_count, upper_edge_count, vertical_element_count )
                      .translate( { 0.0, 0.0, 1.0 - initial_penetration } )
                      .updateAttrib( 1, upper_body_attribute )
                      .updateBdrAttrib( 1, upper_contact_attribute )
                      .updateBdrAttrib( 6, upper_contact_attribute + 1 ) } )
          : shared::MeshBuilder::Unify( { shared::MeshBuilder::SquareMesh( edge_count, vertical_element_count ),
                                          shared::MeshBuilder::SquareMesh( upper_edge_count, vertical_element_count )
                                              .translate( { 0.0, 1.0 - initial_penetration } )
                                              .updateAttrib( 1, upper_body_attribute )
                                              .updateBdrAttrib( 1, upper_contact_attribute )
                                              .updateBdrAttrib( 3, upper_contact_attribute + 1 ) } );
  mfem::ParMesh parent_mesh = shared::ParMeshBuilder( MPI_COMM_WORLD, std::move( serial_mesh ) );
  mfem::H1_FECollection collection( linear_order, spatial_dim );
  mfem::ParFiniteElementSpace space( &parent_mesh, &collection, spatial_dim, mfem::Ordering::byVDIM );
  mfem::ParGridFunction coordinates( &space );
  parent_mesh.GetNodes( coordinates );
  mfem::ParGridFunction inverse_mass( &space );
  inverse_mass = inverse_mass_value;
  std::unique_ptr<mfem::HypreParMatrix> consistent_mass;
  std::unique_ptr<mfem::CGSolver> mass_solver;
  if ( mass != "uniform" ) {
    mfem::ParBilinearForm mass_form( &space );
    mfem::ConstantCoefficient unit_density( 1.0 );
    mass_form.AddDomainIntegrator( new mfem::VectorMassIntegrator( unit_density ) );
    mass_form.Assemble();
    mass_form.Finalize();
    consistent_mass.reset( mass_form.ParallelAssemble() );
    if ( mass == "consistent" ) {
      mass_solver = std::make_unique<mfem::CGSolver>( MPI_COMM_WORLD );
      mass_solver->SetOperator( *consistent_mass );
      constexpr RealT mass_solver_relative_tolerance = 1.0e-12;
      constexpr int mass_solver_max_iterations = 200;
      mass_solver->SetRelTol( mass_solver_relative_tolerance );
      mass_solver->SetAbsTol( 0.0 );
      mass_solver->SetMaxIter( mass_solver_max_iterations );
      mass_solver->SetPrintLevel( 0 );
      mass_solver->iterative_mode = false;
    } else {
      mfem::Vector unit_true_dofs( space.GetTrueVSize() );
      unit_true_dofs = 1.0;
      mfem::Vector lumped_mass( space.GetTrueVSize() );
      consistent_mass->Mult( unit_true_dofs, lumped_mass );
      mfem::Vector lumped_inverse_mass( space.GetTrueVSize() );
      setVectorReciprocals( lumped_mass, lumped_inverse_mass );
      inverse_mass.SetFromTrueDofs( lumped_inverse_mass );
    }
  }

  registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parent_mesh, coordinates,
                              { lower_contact_attribute }, { upper_contact_attribute }, SURFACE_TO_SURFACE, NO_CASE,
                              COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID, execution_mode );
  setMfemKinematicConstantPenalty( coupling_scheme_id, penalty_stiffness, penalty_stiffness );
  if ( !three_dimensional ) {
    setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
    setQuadratureOrder( coupling_scheme_id, two_point_polynomial_order );
  }
  if ( mass_solver ) {
    registerMfemInverseMassOperator( coupling_scheme_id, *mass_solver );
  } else {
    registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  }
  enableTimestepVote( coupling_scheme_id, true );
  auto criteria = criterion == "pair" ? pair_cfl_only : criterion == "none" ? no_timestep_criteria : nodal_cfl_only;
  criteria.estimate_nodal_penalty_cfl = estimate_with_lanczos || criterion == "matrix";
  setTimestepCriteria( coupling_scheme_id, criteria );

  const auto synchronize = [&]() {
#ifdef TRIBOL_USE_CUDA
    if ( execution_mode == ExecutionMode::Cuda ) {
      EXPECT_EQ( cudaDeviceSynchronize(), cudaSuccess );
    }
#endif
    MPI_Barrier( MPI_COMM_WORLD );
  };
  synchronize();
  const auto setup_start = std::chrono::steady_clock::now();
  updateMfemParallelDecomposition( 1, true );
  synchronize();
  const auto setup_end = std::chrono::steady_clock::now();

  auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
  const bool vector_path =
      criterion == "nodal" &&
      detail::canUseParentVectorCfl( *scheme.getMfemMeshData(), estimate_with_lanczos, execution_mode );
  if ( estimate_with_lanczos ) {
    ASSERT_FALSE( vector_path );
  }
  RealT voted_dt = 1.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, voted_dt ), 0 );
  synchronize();
  if ( criterion != "none" ) {
    ASSERT_TRUE( std::isfinite( voted_dt ) );
    ASSERT_GT( voted_dt, 0.0 );
  }
  IndexT num_pairs = scheme.getInterfacePairs().size();
  if ( !three_dimensional ) {
    PairListBuilder pair_builder{
        createCoarseSearch( spatial_dim, scheme.getBinningMethod(), execution_mode,
                            scheme.getEffectiveBinningProximityScale(), scheme.getParameters().residual_gap ),
        std::make_unique<ProjectedEdgeSearch>( execution_mode, scheme.getContactCase() == AUTO ) };
    num_pairs = pair_builder.build( scheme.getMesh1().getView(), scheme.getMesh2().getView() ).size();
  }
  ASSERT_GT( num_pairs, 0 );

  synchronize();
  const auto vote_start = std::chrono::steady_clock::now();
  for ( int repetition = 0; repetition < repetitions; ++repetition ) {
    RealT next_dt = 1.0;
    ASSERT_EQ( update( coupling_scheme_id, 0.0, next_dt ), 0 );
    if ( criterion != "none" ) {
      EXPECT_NEAR( next_dt, voted_dt, voted_dt * 1.0e-10 );
    }
  }
  synchronize();
  const auto vote_end = std::chrono::steady_clock::now();

  const auto setup_ms = std::chrono::duration<double, std::milli>( setup_end - setup_start ).count();
  const auto vote_ms = std::chrono::duration<double, std::milli>( vote_end - vote_start ).count() / repetitions;
  const char* backend = "cpu";
#ifdef TRIBOL_USE_CUDA
  if ( execution_mode == ExecutionMode::Cuda ) {
    backend = "cuda";
  }
#endif
  const char* path = criterion == "pair" ? "pair" : criterion == "none" ? "none" : vector_path ? "vector" : "matrix";
  std::cout << "full_cfl_vote backend=" << backend << " criterion=" << criterion << " path=" << path << " mass=" << mass
            << " dim=" << spatial_dim << " edges=" << edge_count << " pairs=" << num_pairs
            << " estimate=" << ( criteria.estimate_nodal_penalty_cfl || mass_solver ? "lanczos" : "bound" )
            << " setup_ms=" << setup_ms << " update_ms=" << vote_ms << " dt=" << voted_dt << std::endl;
  finalize();
}

// CommonPlaneFormulation computes allowable timesteps for nodal penalty CFL, pair spring-mass CFL, velocity projection,
// and combined criteria, and reports a SLIC error when an enabled criterion is missing its required fields.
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

  // Uniform inverse diagonal mass = 0.25 on both blocks (sqrt(inv_m) = 0.5).
  mfem::ParGridFunction inv_mass( &coord_space );
  inv_mass = 0.25;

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

  // Enabling nodal_penalty_cfl without registering inverse mass must report a SLIC error.
  enableTimestepVote( coupling_scheme_id, true );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  updateMfemParallelDecomposition( 1, true );
  RealT dt = 10.0;
  EXPECT_SLIC_ERROR( update( coupling_scheme_id, 0.0, dt ) );
  const bool abort_on_error = axom::slic::isAbortOnErrorsEnabled();
  axom::slic::disableAbortOnError();
  RealT failed_formulation_dt = 10.0;
  EXPECT_NE( update( coupling_scheme_id, 0.0, failed_formulation_dt ), 0 );
  axom::slic::setAbortOnError( abort_on_error );
  setTimestepCriteria( coupling_scheme_id, pair_cfl_only );
  EXPECT_SLIC_ERROR( update( coupling_scheme_id, 0.0, dt ) );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  updateMfemParallelDecomposition( 1, true );
  EXPECT_SLIC_ERROR( update( coupling_scheme_id, 0.0, dt ) );
  axom::slic::disableAbortOnError();
  RealT failed_legacy_dt = 10.0;
  EXPECT_NE( update( coupling_scheme_id, 0.0, failed_legacy_dt ), 0 );
  axom::slic::setAbortOnError( abort_on_error );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );

  // Register inverse mass and verify exact analytical nodal penalty CFL timestep (returned unclamped even when dt_in <
  // dt_vote).
  registerMfemInverseMass( coupling_scheme_id, inv_mass );
  setExplicitIntegratorStabilityFactor( coupling_scheme_id, 2.0 );
  updateMfemParallelDecomposition( 1, true );
  EXPECT_TRUE(
      detail::canUseParentVectorCfl( *CouplingSchemeManager::getInstance().at( coupling_scheme_id ).getMfemMeshData(),
                                     nodal_cfl_only.estimate_nodal_penalty_cfl, ExecutionMode::Sequential ) );
  dt = 0.5;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  // Single midpoint quadrature on 2-node edges: w = 1.0, k_pen = 4.0, phi = 0.5 at all 4 nodes, sqrt(inv_m) = 0.5.
  // normal_abs_sum = 4 * (0.5 * 0.5) = 1.0. Each y-DOF row sum = (1.0 * 4.0) * (0.5 * 0.5) * 1.0 = 1.0.
  // dt_cfl = 2.0 / sqrt(1.0) = 2.0.
  EXPECT_NEAR( dt, 2.0, 1.0e-10 );

  // Direct ContactFormulation calls control timestep calculation per call via
  // ContactFormulationInputs::compute_time_step.
  {
    auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
    const auto* formulation = scheme.getContactFormulation();
    ASSERT_NE( formulation, nullptr );
    const auto skipped_result =
        formulation->computeNodalResiduals( scheme.getMesh1().getView(), scheme.getMesh2().getView(), {} );
    ASSERT_NE( skipped_result.residual, nullptr );
    EXPECT_FALSE( skipped_result.time_step.has_value() );

    ContactFormulationInputs requested_inputs;
    requested_inputs.compute_time_step = true;
    requested_inputs.dt = 0.5;
    const auto requested_result = formulation->computeNodalResiduals( scheme.getMesh1().getView(),
                                                                      scheme.getMesh2().getView(), requested_inputs );
    ASSERT_TRUE( requested_result.time_step.has_value() );
    EXPECT_NEAR( *requested_result.time_step, 2.0, 1.0e-10 );
  }

  // Switch to pair_spring_mass_cfl only: each 2-node edge has total mass = 2 * (1/0.25) = 8.0 -> inv_m = 0.125.
  // penalty_eigenvalue = 4.0 * 1.0 * (0.125 + 0.125) = 1.0 -> dt = 2.0 / sqrt(1.0) = 2.0.
  setTimestepCriteria( coupling_scheme_id, pair_cfl_only );
  dt = 0.5;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, 2.0, 1.0e-10 );

  // When voting is enabled but no criteria are active, dt must be set to +infinity.
  setTimestepCriteria( coupling_scheme_id, no_timestep_criteria );
  dt = 1.0;
  ASSERT_EQ( update( coupling_scheme_id, 0.0, dt ), 0 );
  EXPECT_TRUE( std::isinf( dt ) );

  // Register velocity and enable current_gap + velocity_projection + nodal_penalty_cfl; velocity projection (dt ~
  // 0.015) is tighter than nodal penalty CFL (dt = 2.0) and must govern.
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

/** @brief Run the LOR CFL case on parent true DOFs on each execution mode. */
class MfemCommonPlaneLorCflTest : public testing::TestWithParam<ExecutionMode> {};

// Eight LOR elements per quadratic edge expose the difference between the LOR and parent CFL bounds. Unequal masses
// exercise local and remote columns of the parent penalty matrix when the two bodies are on different MPI ranks.
TEST_P( MfemCommonPlaneLorCflTest, computes_penalty_cfl_on_parent_true_dofs )
{
  constexpr IndexT coupling_scheme_id = 0;
  constexpr int lower_mesh_id = 0;
  constexpr int upper_mesh_id = 1;
  constexpr int lower_attribute = 1;
  constexpr int upper_attribute = 2;
  constexpr int spatial_dim = 2;
  constexpr int quadratic_order = 2;
  constexpr int lor_factor = 8;
  constexpr RealT stability_factor = 2.0;
  constexpr RealT lower_inverse_mass = 1.0;
  constexpr RealT upper_inverse_mass = 0.25;

  auto serial_mesh = makeFlatTimestepContactPatch( 2.0e-6 );
  mfem::ParMesh parallel_mesh( MPI_COMM_WORLD, serial_mesh );
  parallel_mesh.SetCurvature( quadratic_order );
  mfem::H1_FECollection fe_collection( quadratic_order, spatial_dim );
  mfem::ParFiniteElementSpace coord_space( &parallel_mesh, &fe_collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &coord_space );
  parallel_mesh.GetNodes( coords );
  mfem::ParGridFunction velocity( &coord_space );
  velocity = 0.0;
  auto nodal_and_projection = nodal_cfl_only;
  nodal_and_projection.velocity_projection = true;

  mfem::ParGridFunction inverse_mass( &coord_space );
  mfem::VectorConstantCoefficient lower_mass( mfem::Vector( { 0.0, lower_inverse_mass } ) );
  mfem::VectorConstantCoefficient upper_mass( mfem::Vector( { 0.0, upper_inverse_mass } ) );
  mfem::PWVectorCoefficient inverse_mass_coefficient( spatial_dim );
  inverse_mass_coefficient.UpdateCoefficient( lower_attribute, lower_mass );
  inverse_mass_coefficient.UpdateCoefficient( upper_attribute, upper_mass );
  inverse_mass.ProjectCoefficient( inverse_mass_coefficient );

  registerMfemCouplingScheme( coupling_scheme_id, lower_mesh_id, upper_mesh_id, parallel_mesh, coords,
                              { lower_attribute }, { upper_attribute }, SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE,
                              FRICTIONLESS, PENALTY, BINNING_GRID, GetParam() );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 8.0, 8.0 );
  setMfemLORFactor( coupling_scheme_id, lor_factor );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  setQuadratureOrder( coupling_scheme_id, three_point_polynomial_order );
  registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  registerMfemVelocity( coupling_scheme_id, velocity );
  registerMfemReferenceCoords( coupling_scheme_id, coords );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  setExplicitIntegratorStabilityFactor( coupling_scheme_id, stability_factor );
  updateMfemParallelDecomposition( 1, true );
  EXPECT_FALSE(
      detail::canUseParentVectorCfl( *CouplingSchemeManager::getInstance().at( coupling_scheme_id ).getMfemMeshData(),
                                     nodal_cfl_only.estimate_nodal_penalty_cfl, GetParam() ) );

  // Enable voting after decomposition to exercise construction of the matrix transfer in residual-only mode.
  enableTimestepVote( coupling_scheme_id, true );
  RealT dt = 10.0;
  ASSERT_EQ( update( 0, 0.0, dt ), 0 );

  // A bound assembled directly on the eight LOR intervals would miss the larger frequency of the quadratic
  // displacement modes. On the parent space, the midpoint basis value 1.0 acts across almost the entire edge.
  EXPECT_GT( dt, 0.0 );
  EXPECT_LT( dt, stability_factor );
  const auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
  EXPECT_EQ( scheme.getContactFormulationResult().df_dx, nullptr );

  // Match the legacy single-point centroid rule on each LOR interval with one-point quadrature.
  setQuadratureOrder( coupling_scheme_id, one_point_polynomial_order );
  RealT one_point_lor_dt = 10.0;
  ASSERT_EQ( update( 0, 0.0, one_point_lor_dt ), 0 );

  // pair_spring_mass_cfl is rejected on LOR meshes for both CommonPlaneFormulation and legacy COMMON_PLANE.
  setTimestepCriteria( coupling_scheme_id, pair_cfl_only );
  dt = 10.0;
  EXPECT_SLIC_ERROR( update( 0, 0.0, dt ) );

  // The legacy single-point rule matches the one-point formulation eigenvalue on the aligned LOR intervals.
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  updateMfemParallelDecomposition( 1, true );
  dt = 10.0;
  EXPECT_SLIC_ERROR( update( 1, 0.0, dt ) );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  dt = 10.0;
  ASSERT_EQ( update( 1, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, one_point_lor_dt, 1.0e-8 );

  // Register thickness on the LOR path before switching to subdivision. Stationary surfaces keep the
  // velocity-projection criterion from contributing a competing vote.
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  setTimestepCriteria( coupling_scheme_id, nodal_and_projection );
  setQuadratureOrder( coupling_scheme_id, three_point_polynomial_order );
  updateMfemParallelDecomposition( 1 );
  enableQuadratureSubdivision( coupling_scheme_id, true );
  updateMfemParallelDecomposition( 1 );
  dt = 10.0;
  ASSERT_EQ( update( 2, 0.0, dt ), 0 );

  // The quadratic boundary mass matrix on [0, 1] has diagonal (4, 16, 4) / 30 and a maximum absolute
  // row sum of 20 / 30. Include the series penalty and both surfaces when comparing the two bounds.
  constexpr RealT series_penalty = 4.0;
  constexpr RealT trace = series_penalty * ( lower_inverse_mass + upper_inverse_mass ) * 24.0 / 30.0;
  constexpr RealT max_row_sum = series_penalty * lower_inverse_mass * 2.0 * 20.0 / 30.0;
  EXPECT_NEAR( dt, stability_factor / std::sqrt( std::min( trace, max_row_sum ) ), 1.0e-8 );
  EXPECT_TRUE( scheme.hasMfemJacobianData() );

  // With LOR bypassed by native quadratic subdivision, pair_spring_mass_cfl uses the 3-node quadratic edges directly.
  setTimestepCriteria( coupling_scheme_id, pair_cfl_only );
  dt = 10.0;
  ASSERT_EQ( update( 2, 0.0, dt ), 0 );
  constexpr RealT native_pair_inv_mass = lower_inverse_mass / 3.0 + upper_inverse_mass / 3.0;
  constexpr RealT native_pair_bound = 4.0 * 1.0 * native_pair_inv_mass;
  EXPECT_NEAR( dt, stability_factor / std::sqrt( native_pair_bound ), 1.0e-10 );
  // Switch back to LOR with the thickness field and check the original one-point limit again.
  enableQuadratureSubdivision( coupling_scheme_id, false );
  setQuadratureOrder( coupling_scheme_id, one_point_polynomial_order );
  setTimestepCriteria( coupling_scheme_id, nodal_and_projection );
  updateMfemParallelDecomposition( 1 );
  dt = 10.0;
  ASSERT_EQ( update( 3, 0.0, dt ), 0 );
  EXPECT_NEAR( dt, one_point_lor_dt, 1.0e-8 );

  // With every parent DOF fixed, the mass-normalized operator is zero and the CFL criterion gives no finite vote.
  inverse_mass = 0.0;
  registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  updateMfemParallelDecomposition( 1 );
  dt = 10.0;
  ASSERT_EQ( update( 3, 0.0, dt ), 0 );
  EXPECT_TRUE( std::isinf( dt ) ) << "Timestep vote was " << dt;

  finalize();
}

// Rotate a partial-overlap patch so both displacement components contribute to the normal penalty matrix. The
// overlap length is one half, so normal rate penalty and tangential damping must use different integration scaling.
TEST( MfemCommonPlaneTimestepTest, matches_legacy_force_and_damped_cfl_for_oblique_partial_overlap )
{
  constexpr IndexT coupling_scheme_id = 0;
  constexpr int lower_attribute = 1;
  constexpr int upper_attribute = 2;
  constexpr int spatial_dim = 2;
  constexpr RealT penetration = 0.02;
  constexpr RealT overlap_length = 0.5;
  constexpr RealT upper_offset = 0.1;
  constexpr RealT tangent_x = 0.8;
  constexpr RealT tangent_y = 0.6;
  constexpr RealT penalty = 4.0;
  constexpr RealT stability_factor = 2.0;

  auto serial_mesh = makeFlatTimestepContactPatch( penetration );
  constexpr int num_vertices_per_body = 4;
  for ( int vertex = 0; vertex < serial_mesh.GetNV(); ++vertex ) {
    auto* coords = serial_mesh.GetVertex( vertex );
    const RealT x = vertex < num_vertices_per_body ? coords[0] : upper_offset + overlap_length * coords[0];
    const RealT y = coords[1];
    coords[0] = tangent_x * x - tangent_y * y;
    coords[1] = tangent_y * x + tangent_x * y;
  }
  mfem::ParMesh parallel_mesh( MPI_COMM_WORLD, serial_mesh );
  mfem::H1_FECollection fe_collection( 1, spatial_dim );
  mfem::ParFiniteElementSpace coord_space( &parallel_mesh, &fe_collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &coord_space );
  parallel_mesh.GetNodes( coords );
  mfem::ParGridFunction inverse_mass( &coord_space );
  inverse_mass = 1.0;
  mfem::ParGridFunction velocity( &coord_space );
  const mfem::Vector normal( { -tangent_y, tangent_x } );
  mfem::VectorConstantCoefficient normal_field( normal );
  mfem::VectorConstantCoefficient zero_field( mfem::Vector( { 0.0, 0.0 } ) );
  mfem::PWVectorCoefficient upper_normal_field( spatial_dim );
  upper_normal_field.UpdateCoefficient( lower_attribute, zero_field );
  upper_normal_field.UpdateCoefficient( upper_attribute, normal_field );
  mfem::ParGridFunction upper_normal( &coord_space );
  upper_normal.ProjectCoefficient( upper_normal_field );
  velocity = upper_normal;
  velocity *= -1.0;

  registerMfemCouplingScheme( coupling_scheme_id, 0, 1, parallel_mesh, coords, { lower_attribute }, { upper_attribute },
                              SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE, VISCOUS_TANGENTIAL, PENALTY, BINNING_GRID,
                              ExecutionMode::Sequential );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 2.0 * penalty, 2.0 * penalty );
  setMfemViscousDampingCoeff( coupling_scheme_id, 0.0, 0.0 );
  registerMfemVelocity( coupling_scheme_id, velocity );
  registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  enableTimestepVote( coupling_scheme_id, true );

  const auto run_contact = [&]() {
    updateMfemParallelDecomposition( 1, true );
    RealT dt = 10.0;
    EXPECT_EQ( update( 0, 0.0, dt ), 0 );
    return dt;
  };
  const auto read_force = [&]() {
    mfem::Vector force( coord_space.GetVSize() );
    force = 0.0;
    getMfemResponse( coupling_scheme_id, force );
    return force;
  };

  auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );

  // The single contact plane has two active basis values on each side. Rotation raises the vector row bound
  // above the rank-1 eigenvalue because absolute coordinate components cannot cancel.
  const RealT max_basis = 1.0 - ( upper_offset + 0.5 * overlap_length );
  const RealT min_basis = 1.0 - max_basis;
  const RealT basis_norm_sq = max_basis * max_basis + min_basis * min_basis + 0.5;
  const RealT penalty_eigenvalue = overlap_length * penalty * basis_norm_sq;
  const RealT penalty_row_bound = overlap_length * penalty * 2.0 * max_basis *
                                  std::max( std::abs( normal[0] ), std::abs( normal[1] ) ) *
                                  ( std::abs( normal[0] ) + std::abs( normal[1] ) );
  EXPECT_GT( penalty_row_bound, penalty_eigenvalue );
  EXPECT_NEAR( run_contact(), stability_factor / std::sqrt( penalty_row_bound ), 1.0e-8 );
  EXPECT_TRUE( detail::canUseParentVectorCfl( *scheme.getMfemMeshData(), false, ExecutionMode::Sequential ) );
  EXPECT_FALSE( scheme.hasMfemJacobianData() );

  // A uniform normal shift of the upper body changes only the gap. Compare the resulting force change with the
  // normal penalty matrix action along that displacement.
  const auto initial_force = read_force();
  constexpr RealT displacement = 1.0e-4;
  coords.Add( displacement, upper_normal );
  run_contact();
  auto force_error = read_force();
  force_error.Add( -( 1.0 - displacement / penetration ), initial_force );
  EXPECT_LT( std::sqrt( mfem::InnerProduct( MPI_COMM_WORLD, force_error, force_error ) ), 1.0e-10 );

  // Matching the weighted normal rate and tangential coefficients makes the velocity projection the identity.
  // The tangential force is scaled by the coefficient alone, while the normal rate force also uses overlap length.
  constexpr RealT damping_coefficient = 1.0;
  setMfemRateConstantPenalty( coupling_scheme_id, damping_coefficient / overlap_length,
                              damping_coefficient / overlap_length );
  setMfemViscousDampingCoeff( coupling_scheme_id, damping_coefficient, damping_coefficient );
  // The damping matrix has two equal nonzero eigenvalues. Its maximum absolute row sum uses the largest
  // basis value and the sum of absolute signed basis values across both geometries.
  const RealT damping_row_sum = 2.0 * damping_coefficient * max_basis;
  const RealT half_damping_bound = 0.5 * damping_row_sum;
  EXPECT_NEAR( run_contact(),
               stability_factor /
                   ( std::sqrt( penalty_row_bound + half_damping_bound * half_damping_bound ) + half_damping_bound ),
               1.0e-8 );

  auto estimated_criteria = nodal_cfl_only;
  estimated_criteria.estimate_nodal_penalty_cfl = true;
  setTimestepCriteria( coupling_scheme_id, estimated_criteria );
  EXPECT_FALSE( detail::canUseParentVectorCfl( *scheme.getMfemMeshData(), true, ExecutionMode::Sequential ) );
  const RealT half_estimated_damping = 0.5 * damping_coefficient * basis_norm_sq;
  EXPECT_NEAR( run_contact(),
               stability_factor / ( std::sqrt( penalty_eigenvalue + half_estimated_damping * half_estimated_damping ) +
                                    half_estimated_damping ),
               1.0e-8 );
  EXPECT_TRUE( scheme.hasMfemJacobianData() );
  finalize();
}

// Two unit quadrilateral faces exercise the legacy parent matrix assembly with three displacement components.
TEST( MfemCommonPlaneTimestepTest, computes_legacy_nodal_cfl_for_quadrilateral_faces )
{
  constexpr IndexT coupling_scheme_id = 0;
  constexpr int lower_contact_attribute = 6;
  constexpr int upper_contact_attribute = 7;
  constexpr int spatial_dim = 3;
  constexpr RealT penalty = 8.0;
  auto mesh_builder = shared::MeshBuilder::Unify(
      { shared::MeshBuilder::CubeMesh( 1, 1, 1 ), shared::MeshBuilder::CubeMesh( 1, 1, 1 )
                                                      .translate( { 0.0, 0.0, 0.99 } )
                                                      .updateBdrAttrib( 1, upper_contact_attribute )
                                                      .updateBdrAttrib( lower_contact_attribute, 8 ) } );
  mfem::ParMesh parallel_mesh = shared::ParMeshBuilder( MPI_COMM_WORLD, std::move( mesh_builder ) );
  mfem::H1_FECollection fe_collection( 1, spatial_dim );
  mfem::ParFiniteElementSpace coord_space( &parallel_mesh, &fe_collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &coord_space );
  parallel_mesh.GetNodes( coords );
  mfem::ParGridFunction inverse_mass( &coord_space );
  inverse_mass = 1.0;

  registerMfemCouplingScheme( coupling_scheme_id, 0, 1, parallel_mesh, coords, { lower_contact_attribute },
                              { upper_contact_attribute }, SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE, FRICTIONLESS,
                              PENALTY, BINNING_GRID, ExecutionMode::Sequential );
  setMfemKinematicConstantPenalty( coupling_scheme_id, penalty, penalty );
  registerMfemInverseMass( coupling_scheme_id, inverse_mass );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  enableTimestepVote( coupling_scheme_id, true );
  updateMfemParallelDecomposition( 1, true );

  RealT dt = 10.0;
  ASSERT_EQ( update( 0, 0.0, dt ), 0 );
  // Each centroid basis value is 0.25, and the absolute values of the signed gap weights sum to 2.0.
  const RealT penalty_eigenvalue = ( 0.5 * penalty ) * 0.25 * 2.0;
  EXPECT_NEAR( dt, 2.0 / std::sqrt( penalty_eigenvalue ), 1.0e-10 );
  finalize();
}

// On this patch the consistent mass gives a higher contact frequency than the lumped mass. Compare the
// resulting timestep with the frequency found using the analytic contact matrix.
TEST( MfemCommonPlaneTimestepTest, computes_cfl_with_consistent_mass )
{
  constexpr IndexT coupling_scheme_id = 0;
  constexpr int lower_attribute = 1;
  constexpr int upper_attribute = 2;
  constexpr int spatial_dim = 2;
  constexpr int linear_order = 1;
  constexpr RealT stability_factor = 2.0;

  auto serial_mesh = makeFlatTimestepContactPatch( 0.02 );
  mfem::ParMesh parallel_mesh( MPI_COMM_WORLD, serial_mesh );
  mfem::H1_FECollection fe_collection( linear_order, spatial_dim );
  mfem::ParFiniteElementSpace coord_space( &parallel_mesh, &fe_collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &coord_space );
  parallel_mesh.GetNodes( coords );

  // Assemble the parent consistent mass matrix M_c and its row-sum lumped diagonal M_L on the unit-density patch.
  mfem::ParBilinearForm mass_form( &coord_space );
  mfem::ConstantCoefficient unit_density( 1.0 );
  mass_form.AddDomainIntegrator( new mfem::VectorMassIntegrator( unit_density ) );
  mass_form.Assemble();
  mass_form.Finalize();
  std::unique_ptr<mfem::HypreParMatrix> consistent_mass( mass_form.ParallelAssemble() );

  mfem::Vector ones( coord_space.GetTrueVSize() );
  ones = 1.0;
  mfem::Vector lumped_mass_true( coord_space.GetTrueVSize() );
  consistent_mass->Mult( ones, lumped_mass_true );
  mfem::Vector lumped_inv_mass_true( coord_space.GetTrueVSize() );
  setVectorReciprocals( lumped_mass_true, lumped_inv_mass_true );
  mfem::ParGridFunction lumped_inv_mass( &coord_space );
  lumped_inv_mass.SetFromTrueDofs( lumped_inv_mass_true );

  // Use CG to apply the inverse of the consistent mass matrix.
  mfem::CGSolver mass_solver( MPI_COMM_WORLD );
  mass_solver.SetOperator( *consistent_mass );
  mass_solver.SetRelTol( 1.0e-12 );
  mass_solver.SetAbsTol( 0.0 );
  mass_solver.SetMaxIter( 200 );
  mass_solver.SetPrintLevel( 0 );
  mass_solver.iterative_mode = false;

  registerMfemCouplingScheme( coupling_scheme_id, 0, 1, parallel_mesh, coords, { lower_attribute }, { upper_attribute },
                              SURFACE_TO_SURFACE, NO_CASE, COMMON_PLANE, FRICTIONLESS, PENALTY, BINNING_GRID,
                              ExecutionMode::Sequential );
  setMfemKinematicConstantPenalty( coupling_scheme_id, 8.0, 8.0 );  // Series penalty = 4.0.
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );
  setQuadratureOrder( coupling_scheme_id, three_point_polynomial_order );
  setExplicitIntegratorStabilityFactor( coupling_scheme_id, stability_factor );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  enableTimestepVote( coupling_scheme_id, true );

  // Compute the lumped-mass CFL limit first for comparison.
  registerMfemInverseMass( coupling_scheme_id, lumped_inv_mass );
  updateMfemParallelDecomposition( 1, true );
  RealT lumped_dt = 10.0;
  ASSERT_EQ( update( 0, 0.0, lumped_dt ), 0 );

  // Switch to the consistent mass operator; consistent mass has higher contact frequencies (smaller dt) than M_L.
  registerMfemInverseMassOperator( coupling_scheme_id, mass_solver );
  auto& scheme = CouplingSchemeManager::getInstance().at( coupling_scheme_id );
  EXPECT_FALSE( scheme.getMesh1().hasInverseMass() );
  EXPECT_FALSE( scheme.getMesh2().hasInverseMass() );
  RealT operator_dt = 10.0;
  // The pair criterion requires a diagonal field. It must report that field as missing before a mesh refresh.
  setTimestepCriteria( coupling_scheme_id, pair_cfl_only );
  EXPECT_SLIC_ERROR( update( 1, 0.0, operator_dt ) );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );
  ASSERT_TRUE( scheme.init() );
  const auto* formulation = scheme.getContactFormulation();
  ASSERT_NE( formulation, nullptr );

  ContactFormulationInputs timestep_inputs;
  timestep_inputs.compute_time_step = true;
  const auto consistent_mass_result =
      formulation->computeNodalResiduals( scheme.getMesh1().getView(), scheme.getMesh2().getView(), timestep_inputs );
  ASSERT_TRUE( consistent_mass_result.time_step.has_value() );
  EXPECT_LT( *consistent_mass_result.time_step, lumped_dt );

  // Cross-check the Lanczos eigenvalue against MFEM's built-in PowerMethod (no LAPACK required) using the exact
  // analytic contact penalty matrix K for the aligned unit-width linear edges on parent true DOFs.
  {
    mfem::Vector coords_true;
    coords.GetTrueDofs( coords_true );
    const auto* coords_true_data = coords_true.HostRead();
    const int num_true_nodes = coord_space.GetTrueVSize() / spatial_dim;
    int contact_ydof[4]{ -1, -1, -1, -1 };  // lower-left, lower-right, upper-left, upper-right
    for ( int node = 0; node < num_true_nodes; ++node ) {
      const RealT x = coords_true_data[node];
      const RealT y = coords_true_data[num_true_nodes + node];
      const int ydof = num_true_nodes + node;
      if ( std::abs( y - 1.01 ) < 1.0e-6 ) {
        contact_ydof[std::abs( x ) < 1.0e-6 ? 0 : 1] = ydof;
      } else if ( std::abs( y - 0.99 ) < 1.0e-6 ) {
        contact_ydof[std::abs( x ) < 1.0e-6 ? 2 : 3] = ydof;
      }
    }

    struct AnalyticFlatPenaltyOperator final : public mfem::Operator {
      int ydofs[4];
      RealT penalty;
      AnalyticFlatPenaltyOperator( int size, const int ( &contact_ydofs )[4], RealT series_penalty )
          : mfem::Operator( size, size ),
            ydofs{ contact_ydofs[0], contact_ydofs[1], contact_ydofs[2], contact_ydofs[3] },
            penalty( series_penalty )
      {
      }
      void Mult( const mfem::Vector& x, mfem::Vector& y ) const override
      {
        const auto* x_data = x.HostRead();
        RealT u[4]{ 0.0, 0.0, 0.0, 0.0 };
        for ( int s = 0; s < 4; ++s ) {
          if ( ydofs[s] >= 0 ) {
            u[s] = x_data[ydofs[s]];
          }
        }
        MPI_Allreduce( MPI_IN_PLACE, u, 4, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD );
        const RealT d0 = u[0] - u[2];
        const RealT d1 = u[1] - u[3];
        const RealT f[4]{ ( penalty / 6.0 ) * ( 2.0 * d0 + d1 ), ( penalty / 6.0 ) * ( d0 + 2.0 * d1 ),
                          -( penalty / 6.0 ) * ( 2.0 * d0 + d1 ), -( penalty / 6.0 ) * ( d0 + 2.0 * d1 ) };
        auto* y_data = y.HostWrite();
        std::fill_n( y_data, y.Size(), 0.0 );
        for ( int s = 0; s < 4; ++s ) {
          if ( ydofs[s] >= 0 ) {
            y_data[ydofs[s]] = f[s];
          }
        }
      }
    };

    AnalyticFlatPenaltyOperator analytic_penalty_op( coord_space.GetTrueVSize(), contact_ydof, 4.0 );
    mfem::ProductOperator power_op( &mass_solver, &analytic_penalty_op, false, false );
    mfem::PowerMethod power_method( MPI_COMM_WORLD );
    mfem::Vector power_vec( coord_space.GetTrueVSize() );
    const RealT power_lambda = power_method.EstimateLargestEigenvalue( power_op, power_vec, 200, 1.0e-10, 12345 );
    EXPECT_NEAR( *consistent_mass_result.time_step, stability_factor / std::sqrt( power_lambda ), 1.0e-6 );
  }

  // Legacy MFEM COMMON_PLANE also supports registerMfemInverseMassOperator and matches one-point formulation dt.
  setQuadratureOrder( coupling_scheme_id, one_point_polynomial_order );
  RealT one_point_consistent_dt = 10.0;
  ASSERT_EQ( update( 1, 0.0, one_point_consistent_dt ), 0 );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, false );
  updateMfemParallelDecomposition( 1, true );
  RealT legacy_consistent_dt = 10.0;
  ASSERT_EQ( update( 2, 0.0, legacy_consistent_dt ), 0 );
  EXPECT_NEAR( legacy_consistent_dt, one_point_consistent_dt, 1.0e-8 );
  setMfemUseCommonPlaneFormulation( coupling_scheme_id, true, false );

  // Enabling pair_spring_mass_cfl when only an inverse mass operator is registered reports a SLIC error.
  setTimestepCriteria( coupling_scheme_id, pair_cfl_only );
  updateMfemParallelDecomposition( 1, true );
  RealT pair_dt = 10.0;
  EXPECT_SLIC_ERROR( update( 3, 0.0, pair_dt ) );
  setTimestepCriteria( coupling_scheme_id, nodal_cfl_only );

  // Mismatched operator dimensions and negative-definite operators report a SLIC error.
  struct InvalidMassOperator final : public mfem::Operator {
    RealT scale;
    InvalidMassOperator( int size, RealT factor ) : mfem::Operator( size, size ), scale( factor ) {}
    void Mult( const mfem::Vector& x, mfem::Vector& y ) const override { y.Set( scale, x ); }
  };
  InvalidMassOperator wrong_size_op( coord_space.GetTrueVSize() + 1, 1.0 );
  registerMfemInverseMassOperator( coupling_scheme_id, wrong_size_op );
  RealT invalid_dt = 10.0;
  EXPECT_SLIC_ERROR( update( 4, 0.0, invalid_dt ) );

  InvalidMassOperator negative_op( coord_space.GetTrueVSize(), -1.0 );
  registerMfemInverseMassOperator( coupling_scheme_id, negative_op );
  EXPECT_SLIC_ERROR( update( 4, 0.0, invalid_dt ) );

  // Open contact has a zero penalty matrix and produces no timestep vote.
  registerMfemInverseMassOperator( coupling_scheme_id, mass_solver );
  for ( int elem = 0; elem < parallel_mesh.GetNE(); ++elem ) {
    if ( parallel_mesh.GetAttribute( elem ) != upper_attribute ) {
      continue;
    }
    mfem::Array<int> dofs;
    coord_space.GetElementDofs( elem, dofs );
    for ( const int dof : dofs ) {
      coords[coord_space.DofToVDof( dof, 1 )] += 0.1;
    }
  }
  updateMfemParallelDecomposition( 1, true );
  ASSERT_TRUE( scheme.init() );
  const auto open_result = scheme.getContactFormulation()->computeNodalResiduals(
      scheme.getMesh1().getView(), scheme.getMesh2().getView(), timestep_inputs );
  ASSERT_TRUE( open_result.time_step.has_value() );
  EXPECT_TRUE( std::isinf( *open_result.time_step ) );
  RealT open_dt = 10.0;
  ASSERT_EQ( update( 5, 0.0, open_dt ), 0 );
  EXPECT_TRUE( std::isinf( open_dt ) );

  finalize();
}

// Separate diagonal modes give an exact largest eigenvalue. Their small scale tests relative convergence.
// Rank zero owns all parent true DOFs, so other ranks participate without local entries.
TEST( MfemCommonPlaneTimestepTest, finds_largest_mode_with_small_eigenvalues_and_empty_ranks )
{
  auto serial_mesh = makeFlatTimestepContactPatch( 0.02 );
  const int partition[]{ 0, 0 };
  mfem::ParMesh parent_mesh( MPI_COMM_WORLD, serial_mesh, partition );
  mfem::H1_FECollection collection( 1, 2 );
  mfem::ParFiniteElementSpace space( &parent_mesh, &collection, 2, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &space );
  parent_mesh.GetNodes( coords );
  MfemMeshData mesh_data( 0, 1, parent_mesh, coords, { 1 }, { 2 }, ExecutionMode::Sequential, MemorySpace::Host );

  mfem::ParGridFunction diagonal_inverse_mass( &space );
  diagonal_inverse_mass = 1.0;
  mesh_data.SetParentInverseMass( diagonal_inverse_mass );
  const int local_size = space.GetTrueVSize();
  const bool owns_dofs = local_size > 0;
  mfem::Vector diagonal( local_size );
  diagonal = 0.0;
  constexpr RealT small_eigenvalue = 1.0e-8;
  constexpr RealT largest_eigenvalue = 4.0e-8;
  if ( owns_dofs ) {
    diagonal[0] = small_eigenvalue;
    diagonal[1] = largest_eigenvalue;
  }
  const auto matrix = shared::ParSparseMat::diagonalMatrix( MemorySpace::Host, MPI_COMM_WORLD, space.GlobalTrueVSize(),
                                                            space.GetTrueDofOffsets(), diagonal );
  const auto bound = tribol::detail::computeParentCflEigenvalue( matrix, mesh_data, false );
  ASSERT_TRUE( bound.has_value() );
  EXPECT_NEAR( *bound, largest_eigenvalue, 1.0e-15 );

  // The identity operator isolates the two contact modes while exercising the operator API used for consistent mass.
  mfem::IdentityOperator inverse_mass( local_size );
  mesh_data.SetParentInverseMassOperator( inverse_mass );
  const auto estimate = tribol::detail::computeParentCflEigenvalue( matrix, mesh_data, false );
  ASSERT_TRUE( estimate.has_value() );
  EXPECT_NEAR( *estimate, largest_eigenvalue, 1.0e-15 );
}

// An 8-by-8 square mesh supplies enough true DOFs for a diagonal matrix with many closely spaced eigenvalues.
// The exact largest eigenvalue is known, and the estimate requires a restart on the same matrix.
TEST( MfemCommonPlaneTimestepTest, converges_after_restarting_lanczos )
{
  constexpr int num_elements_per_axis = 8;
  constexpr int spatial_dim = 2;
  auto serial_mesh =
      mfem::Mesh::MakeCartesian2D( num_elements_per_axis, num_elements_per_axis, mfem::Element::QUADRILATERAL );
  mfem::ParMesh parent_mesh( MPI_COMM_WORLD, serial_mesh );
  mfem::H1_FECollection collection( 1, spatial_dim );
  mfem::ParFiniteElementSpace space( &parent_mesh, &collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &space );
  parent_mesh.GetNodes( coords );

  // Count inverse mass applications to confirm that the estimate needs more than one Lanczos run.
  struct CountingIdentity final : public mfem::Operator {
    mutable int num_applications = 0;
    explicit CountingIdentity( int size ) : mfem::Operator( size ) {}
    void Mult( const mfem::Vector& x, mfem::Vector& y ) const override
    {
      ++num_applications;
      y = x;
    }
  };
  const int local_size = space.GetTrueVSize();
  CountingIdentity inverse_mass( local_size );
  MfemMeshData mesh_data( 0, 1, parent_mesh, coords, { 1 }, { 3 }, ExecutionMode::Sequential, MemorySpace::Host );
  mesh_data.SetParentInverseMassOperator( inverse_mass );

  constexpr RealT smallest_eigenvalue = 1.0;
  constexpr RealT largest_eigenvalue = 3.0;
  const auto num_global_dofs = space.GlobalTrueVSize();
  const auto first_global_dof = space.GetMyTDofOffset();
  const RealT eigenvalue_spacing = ( largest_eigenvalue - smallest_eigenvalue ) / ( num_global_dofs - 1 );
  mfem::Vector diagonal( local_size );
  for ( int dof = 0; dof < local_size; ++dof ) {
    diagonal[dof] = smallest_eigenvalue + eigenvalue_spacing * ( first_global_dof + dof );
  }
  const auto matrix = shared::ParSparseMat::diagonalMatrix( MemorySpace::Host, MPI_COMM_WORLD, num_global_dofs,
                                                            space.GetTrueDofOffsets(), diagonal );
  const auto estimate = tribol::detail::computeParentCflEigenvalue( matrix, mesh_data, false );
  ASSERT_TRUE( estimate.has_value() );
  EXPECT_NEAR( *estimate, largest_eigenvalue, 1.0e-8 );
  constexpr int max_iterations_per_run = 32;
  EXPECT_GT( inverse_mass.num_applications, max_iterations_per_run );
}

#ifdef TRIBOL_USE_CUDA
TEST( MfemCommonPlaneTimestepTest, repeats_diagonal_mass_lanczos_on_fixed_cuda_matrix )
{
  constexpr int num_elements_per_axis = 8;
  constexpr int spatial_dim = 2;
  auto serial_mesh =
      mfem::Mesh::MakeCartesian2D( num_elements_per_axis, num_elements_per_axis, mfem::Element::QUADRILATERAL );
  mfem::ParMesh parent_mesh( MPI_COMM_WORLD, serial_mesh );
  mfem::H1_FECollection collection( 1, spatial_dim );
  mfem::ParFiniteElementSpace space( &parent_mesh, &collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &space );
  parent_mesh.GetNodes( coords );
  mfem::ParGridFunction inverse_mass( &space );
  const int local_size = space.GetTrueVSize();
  const auto first_global_dof = space.GetMyTDofOffset();
  const auto num_global_dofs = space.GlobalTrueVSize();
  mfem::Vector diagonal( local_size );
  mfem::Vector inverse_mass_true( local_size );
  constexpr RealT smallest_eigenvalue = 1.0;
  constexpr RealT largest_eigenvalue = 3.0;
  const RealT spacing = ( largest_eigenvalue - smallest_eigenvalue ) / ( num_global_dofs - 1 );
  for ( int dof = 0; dof < local_size; ++dof ) {
    const int global_dof = first_global_dof + dof;
    const RealT inverse_mass_value = global_dof % 7 == 0 ? 0.0 : 0.25 + ( global_dof % 3 ) * 0.25;
    inverse_mass_true[dof] = inverse_mass_value;
    diagonal[dof] =
        inverse_mass_value > 0.0 ? ( smallest_eigenvalue + spacing * global_dof ) / inverse_mass_value : 0.0;
  }
  inverse_mass.SetFromTrueDofs( inverse_mass_true );
  MfemMeshData mesh_data( 0, 1, parent_mesh, coords, { 1 }, { 3 }, ExecutionMode::Cuda, MemorySpace::Device );
  mesh_data.SetParentInverseMass( inverse_mass );
  const auto matrix = shared::ParSparseMat::diagonalMatrix( MemorySpace::Device, MPI_COMM_WORLD, num_global_dofs,
                                                            space.GetTrueDofOffsets(), diagonal );
  constexpr int repetitions = 3;
  for ( int repetition = 0; repetition < repetitions; ++repetition ) {
    const auto estimate = detail::computeParentCflEigenvalue( matrix, mesh_data, true );
    ASSERT_TRUE( estimate.has_value() );
    EXPECT_LE( *estimate, largest_eigenvalue + 1.0e-8 );
    EXPECT_GE( *estimate, largest_eigenvalue - 2.0 * spacing - 1.0e-8 );
  }
}

TEST( MfemCommonPlaneTimestepTest, repeats_operator_mass_lanczos_with_cuda_contact_kernel )
{
  constexpr int num_elements_per_axis = 8;
  constexpr int spatial_dim = 2;
  auto serial_mesh =
      mfem::Mesh::MakeCartesian2D( num_elements_per_axis, num_elements_per_axis, mfem::Element::QUADRILATERAL );
  mfem::ParMesh parent_mesh( MPI_COMM_WORLD, serial_mesh );
  mfem::H1_FECollection collection( 1, spatial_dim );
  mfem::ParFiniteElementSpace space( &parent_mesh, &collection, spatial_dim, mfem::Ordering::byNODES );
  mfem::ParGridFunction coords( &space );
  parent_mesh.GetNodes( coords );
  const int local_size = space.GetTrueVSize();
  struct IdentityMass final : mfem::Operator {
    explicit IdentityMass( int size ) : mfem::Operator( size ) {}
    void Mult( const mfem::Vector& input, mfem::Vector& output ) const override { output = input; }
  };
  IdentityMass inverse_mass( local_size );
  MfemMeshData mesh_data( 0, 1, parent_mesh, coords, { 1 }, { 3 }, ExecutionMode::Cuda, MemorySpace::Device );
  mesh_data.SetParentInverseMassOperator( inverse_mass );

  constexpr RealT smallest_eigenvalue = 1.0;
  constexpr RealT largest_eigenvalue = 3.0;
  const auto num_global_dofs = space.GlobalTrueVSize();
  const auto first_global_dof = space.GetMyTDofOffset();
  const RealT spacing = ( largest_eigenvalue - smallest_eigenvalue ) / ( num_global_dofs - 1 );
  mfem::Vector diagonal( local_size );
  for ( int dof = 0; dof < local_size; ++dof ) {
    const int global_dof = first_global_dof + dof;
    diagonal[dof] = global_dof % 7 == 0 ? 0.0 : smallest_eigenvalue + spacing * global_dof;
  }
  const auto matrix = shared::ParSparseMat::diagonalMatrix( MemorySpace::Device, MPI_COMM_WORLD, num_global_dofs,
                                                            space.GetTrueDofOffsets(), diagonal );
  constexpr int repetitions = 3;
  for ( int repetition = 0; repetition < repetitions; ++repetition ) {
    const auto estimate = detail::computeParentCflEigenvalue( matrix, mesh_data, true );
    ASSERT_TRUE( estimate.has_value() );
    EXPECT_LE( *estimate, largest_eigenvalue + 1.0e-8 );
    EXPECT_GE( *estimate, largest_eigenvalue - 2.0 * spacing - 1.0e-8 );
  }
}
#endif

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
