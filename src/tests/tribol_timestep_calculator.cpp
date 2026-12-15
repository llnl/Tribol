// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Check individual timestep criteria, criterion selection, and diagnostics for missing fields.
 *
 * Portable tests check pair quadrature, minimum timestep reduction, and the accumulation of penalty and damping
 * row sums and penalty traces on every enabled execution backend.
 */

#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "axom/slic.hpp"
#include "ExecutionTest.hpp"
#include "SlicErrorTest.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/common/Reductions.hpp"
#include "tribol/integ/EdgeQuadratureRuleGenerator.hpp"
#include "tribol/physics/CommonPlaneFormulation.hpp"
#include "tribol/physics/timestep/TimestepCalculator.hpp"

namespace {

using tribol::ArrayT;
using tribol::ArrayViewT;
using tribol::CurrentGapTimestepCriterion;
using tribol::ExecutionMode;
using tribol::IndexT;
using tribol::MemorySpace;
using tribol::NodalPenaltyCflTimestepCriterion;
using tribol::PairSpringMassCflTimestepCriterion;
using tribol::RealT;
using tribol::ReduceMin;
using tribol::TimestepCalculator;
using tribol::TimestepCriteria;
using tribol::TimestepNodalPenaltyPointData;
using tribol::TimestepPairSpringMassData;
using tribol::TimestepPointData;
using tribol::TimestepSettings;
using tribol::VelocityProjectionTimestepCriterion;

// Helper creating two opposing horizontal surfaces in 2D with configurable gap, velocity, and thickness.
TimestepPointData makeOpposing2DPoint( RealT y1, RealT y2, RealT vy1, RealT vy2, RealT thickness1, RealT thickness2,
                                       bool penalty_active )
{
  TimestepPointData p;
  p.point1[0] = 0.5;
  p.point1[1] = y1;
  p.point2[0] = 0.5;
  p.point2[1] = y2;
  p.velocity1[1] = vy1;
  p.velocity2[1] = vy2;
  // Geometry1 outward normal is +y; geometry2 outward normal is -y; contact_normal = unit(n2 - n1) = -y.
  p.contact_normal[1] = -1.0;
  p.thickness1 = thickness1;
  p.thickness2 = thickness2;
  p.penalty_active = penalty_active;
  return p;
}

// CurrentGapTimestepCriterion triggers only when in contact, approaching (relative closing speed > 0), and current
// penetration exceeds penetration_fraction * min(thickness1, thickness2).
TEST( TimestepCalculatorTest, current_gap_criterion_triggers_on_large_approaching_gap )
{
  TimestepSettings settings;
  settings.penetration_fraction = 0.3;

  // Penetration = -(point1 - point2) . contact_normal = 1.1 - 1.0 = 0.1 > 0.3 * 0.25 = 0.075.
  // Relative closing speed = -(vy1 - vy2) * (-1) = 2.0 - (-1.0) = 3.0.
  const auto approaching_large = makeOpposing2DPoint( 1.1, 1.0, 2.0, -1.0, 0.25, 0.25, true );
  const RealT dt = CurrentGapTimestepCriterion::evaluate( approaching_large, settings );
  EXPECT_NEAR( dt, 0.3 * 0.25 / 3.0, 1.0e-12 );

  // Rigid-body translation (equal velocities -> zero relative closing speed) produces no vote.
  const auto rigid_translation = makeOpposing2DPoint( 1.1, 1.0, 5.0, 5.0, 0.25, 0.25, true );
  EXPECT_TRUE( std::isinf( CurrentGapTimestepCriterion::evaluate( rigid_translation, settings ) ) );

  // Separating velocities produce no vote even when the current gap exceeds max_penetration.
  const auto separating_large = makeOpposing2DPoint( 1.1, 1.0, -2.0, 1.0, 0.25, 0.25, true );
  EXPECT_TRUE( std::isinf( CurrentGapTimestepCriterion::evaluate( separating_large, settings ) ) );

  // Small gap below max_penetration produces no vote.
  const auto small_gap = makeOpposing2DPoint( 1.02, 1.0, 2.0, -1.0, 0.25, 0.25, true );
  EXPECT_TRUE( std::isinf( CurrentGapTimestepCriterion::evaluate( small_gap, settings ) ) );

  // Not in contact produces no vote.
  const auto not_in_contact = makeOpposing2DPoint( 1.1, 1.0, 2.0, -1.0, 0.25, 0.25, false );
  EXPECT_TRUE( std::isinf( CurrentGapTimestepCriterion::evaluate( not_in_contact, settings ) ) );
}

// VelocityProjectionTimestepCriterion triggers when projected interpenetration over current_dt exceeds max_penetration.
TEST( TimestepCalculatorTest, velocity_projection_criterion_uses_current_dt )
{
  TimestepSettings settings;
  settings.penetration_fraction = 0.3;

  // Separated by 0.1, approaching with vy1 = 5.0, vy2 = -5.0 -> relative closing speed = 10.0,
  // projected overlap over dt = 1.0 is 9.9 > 0.075.
  const auto fast_approach = makeOpposing2DPoint( 0.9, 1.0, 5.0, -5.0, 0.25, 0.25, false );
  const RealT dt = VelocityProjectionTimestepCriterion::evaluate( fast_approach, settings, 1.0 );
  EXPECT_NEAR( dt, 0.3 * 0.25 / 10.0, 1.0e-12 );

  // With a much smaller current_dt = 0.005, projected gap remains open so no vote is emitted.
  EXPECT_TRUE( std::isinf( VelocityProjectionTimestepCriterion::evaluate( fast_approach, settings, 0.005 ) ) );

  // Without a positive current_dt, velocity projection does not vote.
  EXPECT_TRUE( std::isinf( VelocityProjectionTimestepCriterion::evaluate( fast_approach, settings, 0.0 ) ) );
}

// PairSpringMassCflTimestepCriterion matches C_stab / sqrt(k_pen * A * (inv_m1 + inv_m2)), including rigid faces.
TEST( TimestepCalculatorTest, pair_spring_mass_cfl_matches_analytical_formula )
{
  TimestepSettings settings;
  settings.explicit_integrator_stability_factor = 2.0;

  // Asymmetric deformable faces: m1 = 4.0 (inv_m1 = 0.25), m2 = 12.0 (inv_m2 = 1/12), k_pen = 3.0, A = 2.0.
  TimestepPairSpringMassData pair;
  pair.inverse_mass1 = 0.25;
  pair.inverse_mass2 = 1.0 / 12.0;
  pair.penalty_stiffness = 3.0;
  pair.overlap_measure = 2.0;
  pair.penalty_active = true;

  // inv_m1 + inv_m2 = 1/3, k_pen * A * (1/3) = 2.0, dt = 2.0 / sqrt(2.0) = sqrt(2.0).
  EXPECT_NEAR( PairSpringMassCflTimestepCriterion::evaluate( pair, settings ), std::sqrt( 2.0 ), 1.0e-12 );

  // Rigid-on-deformable (inverse_mass2 = 0.0) reduces to C_stab / sqrt(k_pen * A * inv_m1).
  pair.inverse_mass2 = 0.0;
  EXPECT_NEAR( PairSpringMassCflTimestepCriterion::evaluate( pair, settings ), 2.0 / std::sqrt( 3.0 * 2.0 * 0.25 ),
               1.0e-12 );

  // Rigid-on-rigid produces no CFL vote.
  pair.inverse_mass1 = 0.0;
  EXPECT_TRUE( std::isinf( PairSpringMassCflTimestepCriterion::evaluate( pair, settings ) ) );

  // Non-contacting pair produces no CFL vote.
  pair.inverse_mass1 = 0.25;
  pair.penalty_active = false;
  EXPECT_TRUE( std::isinf( PairSpringMassCflTimestepCriterion::evaluate( pair, settings ) ) );
}

class TimestepCalculatorExecutionTest : public tribol::detail::ExecutionTest {};

}  // namespace

namespace test_detail {

/**
 * @brief Accumulate each integration point on the requested backend.
 * @tparam Exec Execution mode with access to every view.
 * @param points Input points.
 * @param penalty_sums Per-DOF penalty row sums initialized to zero.
 * @param penalty_trace_sums Per-DOF penalty trace bounds initialized to zero.
 * @param damping_sums Per-DOF damping row sums initialized to zero.
 * @param invalid_data Single error flag initialized to zero.
 */
template <ExecutionMode Exec>
void accumulateCflPoints( ArrayViewT<const TimestepNodalPenaltyPointData> points, ArrayViewT<RealT> penalty_sums,
                          ArrayViewT<RealT> penalty_trace_sums, ArrayViewT<RealT> damping_sums,
                          ArrayViewT<int> invalid_data )
{
  tribol::forAllExec<Exec>( points.size(), [=] TRIBOL_HOST_DEVICE( IndexT point_index ) {
    NodalPenaltyCflTimestepCriterion::accumulatePoint( points[point_index], penalty_sums, penalty_trace_sums,
                                                       damping_sums, invalid_data );
  } );
}

}  // namespace test_detail

namespace {

// NodalPenaltyCflTimestepCriterion matches analytical stiffness/damping bounds with multi-point accumulation, signed
// higher-order basis values, and constrained (zero inverse mass) DOFs.
TEST_P( TimestepCalculatorExecutionTest, accumulates_penalty_and_damping_at_shared_dofs )
{
  TimestepSettings settings;
  settings.explicit_integrator_stability_factor = 1.8;

  // 2D normal = (0, -1), signed basis on surface 0: { 0.75, -0.25 }, on surface 1: { 0.5, 0.5 }.
  // Surface 0 node 0 has inv_my = 4.0 (sqrt = 2.0), node 1 has inv_my = 0.0 (constrained DOF).
  // Surface 1 node 0 has inv_my = 1.0 (sqrt = 1.0), node 1 has inv_my = 1.0 (sqrt = 1.0).
  TimestepNodalPenaltyPointData pt;
  pt.integration_weight = 0.5;
  pt.penalty_stiffness = 10.0;
  pt.normal_rate_penalty = 2.0;
  pt.tangential_viscous_coeff = 2.0;
  pt.contact_normal[0] = 0.0;
  pt.contact_normal[1] = -1.0;
  pt.spatial_dim = 2;
  pt.size_basis[0] = 2;
  pt.size_basis[1] = 2;
  pt.basis_values[0][0] = 0.75;
  pt.basis_values[0][1] = -0.25;
  pt.basis_values[1][0] = 0.5;
  pt.basis_values[1][1] = 0.5;
  pt.inverse_mass[0][0][0] = 4.0;
  pt.inverse_mass[0][0][1] = 4.0;
  pt.inverse_mass[0][1][0] = 0.0;
  pt.inverse_mass[0][1][1] = 0.0;
  pt.inverse_mass[1][0][0] = 1.0;
  pt.inverse_mass[1][0][1] = 1.0;
  pt.inverse_mass[1][1][0] = 1.0;
  pt.inverse_mass[1][1][1] = 1.0;
  // Each node has consecutive x and y displacement DOFs. Both quadrature points contribute to the same DOFs.
  constexpr IndexT size_dofs = 8;
  for ( int surface = 0; surface < 2; ++surface ) {
    for ( int basis_index = 0; basis_index < 2; ++basis_index ) {
      for ( int d = 0; d < 2; ++d ) {
        pt.dof_indices[surface][basis_index][d] = ( surface * 2 + basis_index ) * 2 + d;
      }
    }
  }
  constexpr IndexT size_flag = 1;
  const auto points = copyToExecutionSpace<TimestepNodalPenaltyPointData>( { pt, pt } );
  ArrayT<RealT> device_penalty_sums( size_dofs, size_dofs, allocatorId() );
  ArrayT<RealT> device_penalty_trace_sums( size_dofs, size_dofs, allocatorId() );
  ArrayT<RealT> device_damping_sums( size_dofs, size_dofs, allocatorId() );
  ArrayT<int> device_invalid_data( size_flag, size_flag, allocatorId() );
  device_penalty_sums.fill( 0.0 );
  device_penalty_trace_sums.fill( 0.0 );
  device_damping_sums.fill( 0.0 );
  device_invalid_data.fill( 0 );
  tribol::dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
    test_detail::accumulateCflPoints<Exec>( points.view(), device_penalty_sums.view(), device_penalty_trace_sums.view(),
                                            device_damping_sums.view(), device_invalid_data.view() );
  } );
  const ArrayT<RealT, 1, MemorySpace::Host> penalty_sums( device_penalty_sums );
  const ArrayT<RealT, 1, MemorySpace::Host> penalty_trace_sums( device_penalty_trace_sums );
  const ArrayT<RealT, 1, MemorySpace::Host> damping_sums( device_damping_sums );
  const ArrayT<int, 1, MemorySpace::Host> invalid_data( device_invalid_data );
  EXPECT_EQ( invalid_data[0], 0 );
  EXPECT_EQ( penalty_sums[3], 0.0 );  // Constrained y displacement on the second node of geometry1.
  EXPECT_EQ( penalty_trace_sums[3], 0.0 );

  // normal_abs_sum = |0.75|*1*2 + |-0.25|*1*0 + |0.5|*1*1 + |0.5|*1*1 = 1.5 + 0 + 0.5 + 0.5 = 2.5.
  // The first node of geometry1 has the largest mass-scaled basis value. Its penalty row is 37.5.
  // Its y DOF gets normal damping, while its x DOF gets tangential damping without the overlap weight.
  EXPECT_NEAR( damping_sums[1], 7.5, 1.0e-12 );
  EXPECT_NEAR( damping_sums[0], 2.0 * 2.0 * 1.5 * 2.5, 1.0e-12 );
  const RealT penalty_bound = *std::max_element( penalty_sums.begin(), penalty_sums.end() );
  const RealT penalty_trace_bound = *std::max_element( penalty_trace_sums.begin(), penalty_trace_sums.end() );
  const RealT damping_bound = *std::max_element( damping_sums.begin(), damping_sums.end() );
  EXPECT_NEAR( penalty_bound, 37.5, 1.0e-12 );
  EXPECT_NEAR( penalty_trace_bound, 27.5, 1.0e-12 );
  EXPECT_NEAR( damping_bound, 15.0, 1.0e-12 );

  const RealT dt_cfl = NodalPenaltyCflTimestepCriterion::timestepFromEigenvalues(
      std::min( penalty_bound, penalty_trace_bound ), damping_bound, settings );
  const RealT expected_omega = std::sqrt( 27.5 + 0.25 * 15.0 * 15.0 ) + 0.5 * 15.0;
  EXPECT_NEAR( dt_cfl, 1.8 / expected_omega, 1.0e-12 );
}

TEST_P( TimestepCalculatorExecutionTest, pair_trace_is_exact_for_partial_overlap_with_rotated_normal )
{
  TimestepNodalPenaltyPointData point;
  point.integration_weight = 0.01;
  point.penalty_stiffness = 100.0;
  point.contact_normal[0] = 0.6;
  point.contact_normal[1] = 0.8;
  point.spatial_dim = 2;
  point.size_basis[0] = 2;
  point.size_basis[1] = 1;
  point.basis_values[0][0] = 0.75;
  point.basis_values[0][1] = 0.25;
  point.basis_values[1][0] = 1.0;
  for ( int basis_index = 0; basis_index < 2; ++basis_index ) {
    for ( int component = 0; component < 2; ++component ) {
      point.inverse_mass[0][basis_index][component] = 1.0;
      point.dof_indices[0][basis_index][component] = 2 * basis_index + component;
    }
  }
  point.dof_indices[1][0][0] = 4;
  point.dof_indices[1][0][1] = 5;

  const auto points = copyToExecutionSpace<TimestepNodalPenaltyPointData>( { point } );
  ArrayT<RealT> device_penalty_sums( 6, 6, allocatorId() );
  ArrayT<RealT> device_penalty_trace_sums( 6, 6, allocatorId() );
  ArrayT<int> device_invalid_data( { 0 }, allocatorId() );
  device_penalty_sums.fill( 0.0 );
  device_penalty_trace_sums.fill( 0.0 );
  tribol::dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
    test_detail::accumulateCflPoints<Exec>( points.view(), device_penalty_sums.view(), device_penalty_trace_sums.view(),
                                            {}, device_invalid_data.view() );
  } );
  const ArrayT<RealT, 1, MemorySpace::Host> penalty_sums( device_penalty_sums );
  const ArrayT<RealT, 1, MemorySpace::Host> penalty_trace_sums( device_penalty_trace_sums );
  const ArrayT<int, 1, MemorySpace::Host> invalid_data( device_invalid_data );
  EXPECT_EQ( invalid_data[0], 0 );
  EXPECT_NEAR( *std::max_element( penalty_trace_sums.begin(), penalty_trace_sums.end() ), 0.625, 1.0e-12 );
  EXPECT_NEAR( *std::max_element( penalty_sums.begin(), penalty_sums.end() ), 0.84, 1.0e-12 );
}

TEST_P( TimestepCalculatorExecutionTest, row_sum_can_be_tighter_when_pairs_share_one_dof )
{
  TimestepNodalPenaltyPointData point;
  point.integration_weight = 1.0;
  point.penalty_stiffness = 1.0;
  point.contact_normal[0] = 1.0;
  point.spatial_dim = 2;
  point.size_basis[0] = 2;
  point.size_basis[1] = 1;
  point.basis_values[0][0] = 0.75;
  point.basis_values[0][1] = 0.25;
  point.basis_values[1][0] = 1.0;
  point.inverse_mass[0][0][0] = 1.0;
  point.inverse_mass[0][1][0] = 1.0;
  point.dof_indices[0][0][0] = 0;
  point.dof_indices[0][1][0] = 1;
  auto other_point = point;
  other_point.dof_indices[0][0][0] = 2;

  const auto points = copyToExecutionSpace<TimestepNodalPenaltyPointData>( { point, other_point } );
  ArrayT<RealT> device_penalty_sums( 3, 3, allocatorId() );
  ArrayT<RealT> device_penalty_trace_sums( 3, 3, allocatorId() );
  ArrayT<int> device_invalid_data( { 0 }, allocatorId() );
  device_penalty_sums.fill( 0.0 );
  device_penalty_trace_sums.fill( 0.0 );
  tribol::dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
    test_detail::accumulateCflPoints<Exec>( points.view(), device_penalty_sums.view(), device_penalty_trace_sums.view(),
                                            {}, device_invalid_data.view() );
  } );
  const ArrayT<RealT, 1, MemorySpace::Host> penalty_sums( device_penalty_sums );
  const ArrayT<RealT, 1, MemorySpace::Host> penalty_trace_sums( device_penalty_trace_sums );
  const ArrayT<int, 1, MemorySpace::Host> invalid_data( device_invalid_data );
  EXPECT_EQ( invalid_data[0], 0 );
  EXPECT_NEAR( *std::max_element( penalty_sums.begin(), penalty_sums.end() ), 0.75, 1.0e-12 );
  EXPECT_NEAR( *std::max_element( penalty_trace_sums.begin(), penalty_trace_sums.end() ), 1.25, 1.0e-12 );
  const RealT largest_eigenvalue = 0.6875;
  EXPECT_GE( *std::max_element( penalty_sums.begin(), penalty_sums.end() ), largest_eigenvalue );
}

// TimestepCalculator respects runtime TimestepCriteria boolean toggles independently.
TEST( TimestepCalculatorTest, runtime_criteria_toggles_control_active_checks )
{
  const auto point = makeOpposing2DPoint( 1.1, 1.0, 2.0, -1.0, 0.25, 0.25, true );
  TimestepPairSpringMassData pair;
  pair.inverse_mass1 = 0.25;
  pair.inverse_mass2 = 0.25;
  pair.penalty_stiffness = 100.0;
  pair.overlap_measure = 1.0;
  pair.penalty_active = true;

  TimestepSettings settings;
  settings.penetration_fraction = 0.3;
  settings.explicit_integrator_stability_factor = 2.0;

  // All disabled -> no votes.
  settings.active_criteria = { false, false, false, false };
  {
    TimestepCalculator calc( settings );
    EXPECT_FALSE( calc.anyEnabled() );
    EXPECT_TRUE( std::isinf( calc.evaluatePenetrationCriteria( point, 1.0 ) ) );
    EXPECT_TRUE( std::isinf( calc.evaluatePairSpringMassCfl( pair ) ) );
    EXPECT_TRUE( std::isinf( calc.finalizeNodalPenaltyCfl( 100.0, 0.0 ) ) );
  }

  // Only pair_spring_mass_cfl enabled -> point check inactive, pair CFL active.
  settings.active_criteria = { false, false, false, true };
  {
    TimestepCalculator calc( settings );
    EXPECT_TRUE( std::isinf( calc.evaluatePenetrationCriteria( point, 1.0 ) ) );
    EXPECT_NEAR( calc.evaluatePairSpringMassCfl( pair ), 2.0 / std::sqrt( 50.0 ), 1.0e-12 );
  }

  // Only current_gap enabled -> point check active, pair CFL inactive.
  settings.active_criteria = { true, false, false, false };
  {
    TimestepCalculator calc( settings );
    EXPECT_NEAR( calc.evaluatePenetrationCriteria( point, 1.0 ), 0.3 * 0.25 / 3.0, 1.0e-12 );
    EXPECT_TRUE( std::isinf( calc.evaluatePairSpringMassCfl( pair ) ) );
  }
}

// The formulation must report a missing parent transfer even when this rank has no candidate pairs.
TEST( TimestepCalculatorTest, enabled_nodal_cfl_requires_parent_data )
{
  using namespace tribol;
  using RuleGenerator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<1>>;
  using Basis = BasisFunction<EDGE, LINEAR_LAGRANGE>;
  const PairTractionIntegral<RuleGenerator, CommonPlanePenaltyTraction<>, Basis> integral( RuleGenerator{}, { 1.0 } );
  MeshData mesh( 0, 0, 0, nullptr, EDGE, LINEAR_LAGRANGE, nullptr, nullptr, nullptr, MemorySpace::Host );
  const ArrayT<InterfacePair> pairs;
  TimestepSettings settings;
  settings.active_criteria = { false, false, true, false };
  EXPECT_SLIC_ERROR( TimestepCalculator( settings )
                         .compute<ExecutionMode::Sequential>( pairs, mesh.getView(), mesh.getView(), integral ) );
  settings.active_criteria.nodal_penalty_cfl = false;
  const auto no_vote = TimestepCalculator( settings )
                           .compute<ExecutionMode::Sequential>( pairs, mesh.getView(), mesh.getView(), integral );
  ASSERT_TRUE( no_vote.has_value() );
  EXPECT_TRUE( std::isinf( *no_vote ) );
}

// pair_spring_mass_cfl must report a SLIC error on LOR meshes even when a rank has no candidate pairs.
TEST( TimestepCalculatorTest, pair_spring_mass_cfl_rejects_lor_mesh )
{
  using namespace tribol;
  using RuleGenerator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<1>>;
  using Basis = BasisFunction<EDGE, LINEAR_LAGRANGE>;
  const PairTractionIntegral<RuleGenerator, CommonPlanePenaltyTraction<>, Basis> integral( RuleGenerator{}, { 1.0 } );
  MeshData mesh( 0, 0, 0, nullptr, EDGE, LINEAR_LAGRANGE, nullptr, nullptr, nullptr, MemorySpace::Host );
  const ArrayT<InterfacePair> pairs;
  TimestepSettings settings;
  settings.active_criteria = { false, false, false, true };
  settings.uses_lor_mesh = true;
  EXPECT_SLIC_ERROR( TimestepCalculator( settings )
                         .compute<ExecutionMode::Sequential>( pairs, mesh.getView(), mesh.getView(), integral ) );
  settings.uses_lor_mesh = false;
  const auto no_vote = TimestepCalculator( settings )
                           .compute<ExecutionMode::Sequential>( pairs, mesh.getView(), mesh.getView(), integral );
  ASSERT_TRUE( no_vote.has_value() );
  EXPECT_TRUE( std::isinf( *no_vote ) );
}

}  // namespace

namespace test_detail {

template <ExecutionMode Exec>
RealT reducePairSpringMassCfl( const ArrayViewT<const RealT>& inv_masses_view, const TimestepCalculator& calculator )
{
  ReduceMin<Exec, RealT> min_reducer( axom::numeric_limits<RealT>::infinity() );
  tribol::forAllExec<Exec>( inv_masses_view.size(), [=] TRIBOL_HOST_DEVICE( IndexT i ) {
    TimestepPairSpringMassData pair;
    pair.inverse_mass1 = inv_masses_view[i];
    pair.inverse_mass2 = inv_masses_view[i];
    pair.penalty_stiffness = 2.0;
    pair.overlap_measure = 1.0;
    pair.penalty_active = true;
    const RealT dt = calculator.evaluatePairSpringMassCfl( pair );
    if ( std::isfinite( dt ) ) {
      min_reducer.min( dt );
    }
  } );
  return min_reducer.get();
}

}  // namespace test_detail

namespace {

// Portable execution test verifying ReduceMin and TimestepCalculator inside forAllExec<Exec> on every enabled backend.
TEST_P( TimestepCalculatorExecutionTest, reduces_pair_cfl_across_execution_backends )
{
  const auto inv_masses = copyToExecutionSpace<RealT>( { 0.25, 1.0, 4.0, 0.5 } );
  const auto inv_masses_view = inv_masses.view();

  TimestepSettings settings;
  settings.active_criteria = { false, false, false, true };
  settings.explicit_integrator_stability_factor = 2.0;
  const TimestepCalculator calculator( settings );

  const RealT min_dt = tribol::dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
    return test_detail::reducePairSpringMassCfl<Exec>( inv_masses_view, calculator );
  } );

  // Largest inv_mass = 4.0 -> stiffness_bound = 2.0 * 1.0 * 8.0 = 16.0 -> dt = 2.0 / 4.0 = 0.5.
  EXPECT_NEAR( min_dt, 0.5, 1.0e-12 );
}

// The lower edge points left and the upper edges point right, so their outward normals oppose each other.
// The edge at y=0.9 penetrates the lower edge at y=1.0. The separated edge has lighter nodes and would give
// a smaller timestep if its quadrature points were treated as active.
TEST_P( TimestepCalculatorExecutionTest, votes_only_for_the_overlapping_edge )
{
  using namespace tribol;
  using RuleGenerator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<1>>;
  using Basis = BasisFunction<EDGE, LINEAR_LAGRANGE>;
  const PairTractionIntegral<RuleGenerator, CommonPlanePenaltyTraction<>, Basis> integral( RuleGenerator{}, { 4.0 } );
  const auto connectivity1 = copyToExecutionSpace<IndexT>( { 1, 0 } );
  const auto connectivity2 = copyToExecutionSpace<IndexT>( { 0, 1, 2, 3 } );
  const auto x1 = copyToExecutionSpace<RealT>( { 0.0, 1.0 } );
  const auto y1 = copyToExecutionSpace<RealT>( { 1.0, 1.0 } );
  const auto x2 = copyToExecutionSpace<RealT>( { 0.0, 1.0, 0.0, 1.0 } );
  const auto y2 = copyToExecutionSpace<RealT>( { 0.9, 0.9, 1.1, 1.1 } );
  const auto mass1 = copyToExecutionSpace<RealT>( { 0.25, 0.25 } );
  const auto mass2 = copyToExecutionSpace<RealT>( { 0.25, 0.25, 1.0, 1.0 } );
  MeshData mesh1( 0, 1, 2, connectivity1.data(), EDGE, LINEAR_LAGRANGE, x1.data(), y1.data(), nullptr, memorySpace() );
  MeshData mesh2( 1, 2, 4, connectivity2.data(), EDGE, LINEAR_LAGRANGE, x2.data(), y2.data(), nullptr, memorySpace() );
  mesh1.setInverseMass( mass1.data(), mass1.data(), nullptr );
  mesh2.setInverseMass( mass2.data(), mass2.data(), nullptr );
  const auto pairs = copyToExecutionSpace<InterfacePair>( { { 0, 0 }, { 0, 1 } } );
  TimestepSettings settings;
  settings.active_criteria = {
      .current_gap = false, .velocity_projection = false, .nodal_penalty_cfl = false, .pair_spring_mass_cfl = true };
  const TimestepCalculator calculator( settings );
  const auto result = dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
    return calculator.compute<Exec>( pairs, mesh1.getView(), mesh2.getView(), integral );
  } );
  // Each active edge has effective inverse mass 0.125. The unit overlap and penalty 4.0 give frequency 1.0.
  ASSERT_TRUE( result.has_value() );
  EXPECT_NEAR( *result, 2.0, 1.0e-12 );
}

INSTANTIATE_TEST_SUITE_P( execution_modes, TimestepCalculatorExecutionTest, tribol::detail::enabledExecutionModes() );

}  // namespace

int main( int argc, char* argv[] )
{
  ::testing::InitGoogleTest( &argc, argv );
  axom::slic::SimpleLogger logger;
  return RUN_ALL_TESTS();
}
