// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Check individual timestep criteria, criterion selection, and diagnostics for missing fields.
 *
 * Portable tests check active overlap, local bulk frequencies and the minimum vote on each enabled backend.
 */

#include <cmath>
#include <limits>

#include <gtest/gtest.h>

#include "axom/slic.hpp"
#include "ExecutionTest.hpp"
#include "SlicErrorTest.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/integ/EdgeQuadratureRuleGenerator.hpp"
#include "tribol/physics/CommonPlaneFormulation.hpp"
#include "tribol/physics/timestep/TimestepCalculator.hpp"

namespace {

using tribol::CurrentGapTimestepCriterion;
using tribol::ExecutionMode;
using tribol::IndexT;
using tribol::RealT;
using tribol::TimestepCalculator;
using tribol::TimestepPointData;
using tribol::TimestepSettings;
using tribol::VelocityProjectionTimestepCriterion;

/**
 * @brief Construct opposing horizontal edges with the contact normal along negative y.
 * @param y1 Height of the lower body's edge.
 * @param y2 Height of the upper body's edge.
 * @param vy1 Vertical velocity on mesh1.
 * @param vy2 Vertical velocity on mesh2.
 * @param thickness1 Thickness of the adjacent volume element on mesh1.
 * @param thickness2 Thickness of the adjacent volume element on mesh2.
 * @param penalty_active Whether the normal penalty acts at this point.
 * @return Point data with signed gap y2 - y1 and closing speed vy1 - vy2.
 */
TimestepPointData makeOpposing2DPoint( RealT y1, RealT y2, RealT vy1, RealT vy2, RealT thickness1, RealT thickness2,
                                       bool penalty_active )
{
  TimestepPointData point;
  point.point1[0] = 0.5;
  point.point1[1] = y1;
  point.point2[0] = 0.5;
  point.point2[1] = y2;
  point.velocity1[1] = vy1;
  point.velocity2[1] = vy2;
  point.contact_normal[1] = -1.0;
  point.thickness1 = thickness1;
  point.thickness2 = thickness2;
  point.penalty_active = penalty_active;
  return point;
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

// Turning off both penetration criteria must suppress the vote even for a rapidly closing pair.
TEST( TimestepCalculatorTest, runtime_criteria_toggles_control_active_checks )
{
  const auto point = makeOpposing2DPoint( 1.1, 1.0, 2.0, -1.0, 0.25, 0.25, true );
  TimestepSettings settings;
  settings.active_criteria = { .current_gap = false, .velocity_projection = false, .contact_cfl = false };
  EXPECT_FALSE( TimestepCalculator( settings ).anyEnabled() );
  settings.active_criteria.contact_cfl = true;
  EXPECT_TRUE( TimestepCalculator( settings ).anyEnabled() );
  EXPECT_TRUE( std::isinf( TimestepCalculator( settings ).evaluatePenetrationCriteria( point, 1.0 ) ) );
  settings.active_criteria.current_gap = true;
  EXPECT_NEAR( TimestepCalculator( settings ).evaluatePenetrationCriteria( point, 1.0 ), 0.3 * 0.25 / 3.0, 1.0e-12 );
}

// A rigid side contributes no inverse mass. Two rigid sides impose no timestep restriction.
TEST( TimestepCalculatorTest, contact_cfl_rigid_and_invalid_inputs )
{
  using tribol::ContactCflTimestepCriterion;
  TimestepSettings settings;
  settings.explicit_integrator_stability_factor = 1.0;
  EXPECT_DOUBLE_EQ( ContactCflTimestepCriterion::evaluate( { 0.0 }, { 4.0, 1.0 }, 2.0, settings ), 1.0 / 3.0 );
  EXPECT_TRUE( std::isinf( ContactCflTimestepCriterion::evaluate( { 0.0 }, { 0.0 }, 2.0, settings ) ) );
  EXPECT_EQ( ContactCflTimestepCriterion::evaluate( { -1.0 }, { 4.0 }, 2.0, settings ), 0.0 );
  EXPECT_EQ(
      ContactCflTimestepCriterion::evaluate( { 1.0 }, { 4.0, std::numeric_limits<RealT>::quiet_NaN() }, 2.0, settings ),
      0.0 );
}

/** @brief Run pair voting with fields allocated for each enabled execution mode. */
class TimestepCalculatorExecutionTest : public tribol::detail::ExecutionTest {};

// Only the first two edges penetrate. Their largest bulk and penalty contributions occur on different pairs.
// The third edge has a larger bulk frequency but must not vote while open.
TEST_P( TimestepCalculatorExecutionTest, combines_frequencies_only_on_active_pairs )
{
  using namespace tribol;
  using RuleGenerator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<1>>;
  using Basis = BasisFunction<EDGE, LINEAR_LAGRANGE>;
  const PairTractionIntegral<RuleGenerator, CommonPlanePenaltyTraction<>, Basis> integral( RuleGenerator{}, { 4.0 } );
  const auto connectivity1 = copyToExecutionSpace<IndexT>( { 1, 0 } );
  const auto connectivity2 = copyToExecutionSpace<IndexT>( { 0, 1, 2, 3, 4, 5 } );
  const auto x1 = copyToExecutionSpace<RealT>( { 0.0, 1.0 } );
  const auto y1 = copyToExecutionSpace<RealT>( { 1.0, 1.0 } );
  const auto x2 = copyToExecutionSpace<RealT>( { 0.0, 0.5, 0.5, 1.0, 0.0, 1.0 } );
  const auto y2 = copyToExecutionSpace<RealT>( { 0.9, 0.9, 0.9, 0.9, 1.1, 1.1 } );
  const auto cfl1 = copyToExecutionSpace<ContactCflElement>( { { 1.0, 1.0 } } );
  const auto cfl2 = copyToExecutionSpace<ContactCflElement>( { { 2.0, 16.0 }, { 4.0, 1.0 }, { 1.0, 36.0 } } );
  MeshData mesh1( 0, 1, 2, connectivity1.data(), EDGE, LINEAR_LAGRANGE, x1.data(), y1.data(), nullptr, memorySpace() );
  MeshData mesh2( 1, 3, 6, connectivity2.data(), EDGE, LINEAR_LAGRANGE, x2.data(), y2.data(), nullptr, memorySpace() );
  const auto pairs = copyToExecutionSpace<InterfacePair>( { { 0, 0 }, { 0, 1 }, { 0, 2 } } );
  TimestepSettings settings;
  settings.active_criteria = { .current_gap = false, .velocity_projection = false, .contact_cfl = true };
  const TimestepCalculator calculator( settings );
  // One entry cannot cover the three elements on mesh2, even though only two are active.
  mesh1.setContactCfl( cfl1.view() );
  mesh2.setContactCfl( cfl1.view() );
  EXPECT_SLIC_ERROR( calculator.validateRequiredFields( mesh1.getView(), mesh2.getView() ) );
  mesh2.setContactCfl( cfl2.view() );
  const auto result = dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
    return calculator.compute<Exec>( pairs, mesh1.getView(), mesh2.getView(), integral );
  } );
  ASSERT_TRUE( result.has_value() );
  EXPECT_NEAR( *result, 2.0 / std::sqrt( 16.0 + 4.0 * 3.0 ), 1.0e-12 );
}

// Meridional trace coefficients use axisymmetric mass; the current paired radius supplies their surface measure.
// Scaling both mass and contact integration by angular extent must cancel, including at active zero gap.
TEST_P( TimestepCalculatorExecutionTest, axisymmetric_cfl_uses_paired_radius_and_cancels_angular_normalization )
{
  using namespace tribol;
  using Generator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<3>,
                                                AxisymmetricIntegrationMeasure>;
  using Integral = PairTractionIntegral<Generator, CommonPlanePenaltyTraction<>, BasisFunction<EDGE, LINEAR_LAGRANGE>>;
  const auto connectivity1 = copyToExecutionSpace<IndexT>( { 0, 1 } );
  const auto connectivity2 = copyToExecutionSpace<IndexT>( { 1, 0 } );
  const auto pairs = copyToExecutionSpace<InterfacePair>( { { 0, 0 } } );
  TimestepSettings settings;
  settings.active_criteria = { false, false, true };
  constexpr RealT penalty = 4.0;
  constexpr RealT bulk_frequency_squared = 16.0;
  for ( const auto radial_component : { RadialComponent::X, RadialComponent::Y } ) {
    for ( const RealT upper_radius : { 1.0, 1.2 } ) {
      for ( const RealT angle : { 1.0, AxisymmetricIntegrationOptions::full_revolution } ) {
        SCOPED_TRACE( static_cast<int>( radial_component ) );
        SCOPED_TRACE( upper_radius );
        SCOPED_TRACE( angle );
        const bool radius_is_y = radial_component == RadialComponent::Y;
        const auto x1 = copyToExecutionSpace<RealT>( radius_is_y ? std::initializer_list<RealT>{ 0.0, 2.0 }
                                                                 : std::initializer_list<RealT>{ 1.0, 1.0 } );
        const auto y1 = copyToExecutionSpace<RealT>( radius_is_y ? std::initializer_list<RealT>{ 1.0, 1.0 }
                                                                 : std::initializer_list<RealT>{ 0.0, -2.0 } );
        const auto x2 =
            copyToExecutionSpace<RealT>( radius_is_y ? std::initializer_list<RealT>{ 0.0, 2.0 }
                                                     : std::initializer_list<RealT>{ upper_radius, upper_radius } );
        const auto y2 =
            copyToExecutionSpace<RealT>( radius_is_y ? std::initializer_list<RealT>{ upper_radius, upper_radius }
                                                     : std::initializer_list<RealT>{ 0.0, -2.0 } );
        MeshData mesh1( 0, 1, 2, connectivity1.data(), EDGE, LINEAR_LAGRANGE, x1.data(), y1.data(), nullptr,
                        memorySpace() );
        MeshData mesh2( 1, 1, 2, connectivity2.data(), EDGE, LINEAR_LAGRANGE, x2.data(), y2.data(), nullptr,
                        memorySpace() );
        const auto cfl1 = copyToExecutionSpace<ContactCflElement>( { { 1.0 / angle, 1.0 } } );
        const auto cfl2 = copyToExecutionSpace<ContactCflElement>( { { 2.0 / angle, bulk_frequency_squared } } );
        const ContactCflDataSettings data_settings{ ContactCflTraceMeasure::MeridionalSurface,
                                                    { true, radial_component, angle } };
        mesh1.setContactCfl( cfl1.view(), data_settings );
        mesh2.setContactCfl( cfl2.view(), data_settings );
        const Integral integral(
            Generator{ CommonPlaneEdgeMapping{}, AxisymmetricIntegrationMeasure{ radial_component, angle } },
            { penalty } );
        const auto vote = dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
          return TimestepCalculator( settings ).compute<Exec>( pairs, mesh1.getView(), mesh2.getView(), integral );
        } );
        ASSERT_TRUE( vote.has_value() );
        const RealT paired_radius = 0.5 * ( 1.0 + upper_radius );
        EXPECT_NEAR( *vote, 2.0 / std::sqrt( bulk_frequency_squared + penalty * paired_radius * 3.0 ), 1.0e-12 );
      }
    }
  }
}

// The largest radius is at the last Gauss point. A first-point CFL shortcut would miss the limiting vote.
TEST_P( TimestepCalculatorExecutionTest, axisymmetric_cfl_checks_every_point_and_rejects_stale_cartesian_data )
{
  using namespace tribol;
  using Generator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<3>,
                                                AxisymmetricIntegrationMeasure>;
  const auto connectivity1 = copyToExecutionSpace<IndexT>( { 0, 1 } );
  const auto connectivity2 = copyToExecutionSpace<IndexT>( { 1, 0 } );
  const auto x = copyToExecutionSpace<RealT>( { 1.0, 3.0 } );
  const auto y1 = copyToExecutionSpace<RealT>( { 0.0, 0.0 } );
  const auto y2 = copyToExecutionSpace<RealT>( { 0.1, 0.1 } );
  MeshData mesh1( 0, 1, 2, connectivity1.data(), EDGE, LINEAR_LAGRANGE, x.data(), y1.data(), nullptr, memorySpace() );
  MeshData mesh2( 1, 1, 2, connectivity2.data(), EDGE, LINEAR_LAGRANGE, x.data(), y2.data(), nullptr, memorySpace() );
  const auto cfl = copyToExecutionSpace<ContactCflElement>( { { 1.0, 0.0 } } );
  const auto pairs = copyToExecutionSpace<InterfacePair>( { { 0, 0 } } );
  const PairTractionIntegral<Generator, CommonPlanePenaltyTraction<>, BasisFunction<EDGE, LINEAR_LAGRANGE>> integral(
      Generator{ CommonPlaneEdgeMapping{}, AxisymmetricIntegrationMeasure{ RadialComponent::X, 1.0 } }, { 4.0 } );
  TimestepSettings settings;
  settings.active_criteria = { false, false, true };
  const auto compute_vote = [&]() {
    return dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
      return TimestepCalculator( settings ).compute<Exec>( pairs, mesh1.getView(), mesh2.getView(), integral );
    } );
  };
  mesh1.setContactCfl( cfl.view() );
  mesh2.setContactCfl( cfl.view() );
  EXPECT_SLIC_ERROR( EXPECT_FALSE( compute_vote().has_value() ) );
  ContactCflDataSettings data_settings{ ContactCflTraceMeasure::MeridionalSurface, { true, RadialComponent::X, 1.0 } };
  mesh1.setContactCfl( cfl.view(), data_settings );
  mesh2.setContactCfl( cfl.view(), data_settings );
  const auto vote = compute_vote();
  ASSERT_TRUE( vote.has_value() );
  const RealT largest_gauss_radius = 2.0 + std::sqrt( 3.0 / 5.0 );
  EXPECT_NEAR( *vote, 2.0 / std::sqrt( 8.0 * largest_gauss_radius ), 1.0e-12 );
  data_settings.integration_measure.radial_component = RadialComponent::Y;
  mesh1.setContactCfl( cfl.view(), data_settings );
  mesh2.setContactCfl( cfl.view(), data_settings );
  EXPECT_SLIC_ERROR( EXPECT_FALSE( compute_vote().has_value() ) );
}

/** @brief Supply failed geometry, zero area, or an invalid later weight to test CFL failure handling. */
struct CflRuleWithInvalidWeight
    : tribol::PairQuadratureRuleGenerator<tribol::CommonPlaneEdgeMapping, tribol::EdgeQuadratureRuleGenerator<3>> {
  tribol::RealT last_weight = 0.0;  ///< Value replacing the last physical quadrature weight.
  bool invalid_geometry = false;    ///< Report failed geometry instead of a completed rule.
  bool zero_area = false;           ///< Zero every physical weight without failing generation.

  /** @brief Return a rule modified for the failure scenario.
   * @param geometry1 First current edge. @param geometry2 Second current edge. @return Modified quadrature rule. */
  TRIBOL_HOST_DEVICE Rule generate( const Geometry1& geometry1, const Geometry2& geometry2 ) const
  {
    auto rule = PairQuadratureRuleGenerator::generate( geometry1, geometry2 );
    if ( invalid_geometry ) {
      rule.metadata = { tribol::QuadratureStatus::InvalidGeometry, 0 };
    } else if ( zero_area ) {
      for ( tribol::IndexT q = 0; q < rule.metadata.num_required_points; ++q ) {
        rule.weights[q] = 0.0;
      }
    } else {
      rule.weights[rule.metadata.num_required_points - 1] = last_weight;
    }
    return rule;
  }
};

// Failed generation and a negative/nonfinite later weight must invalidate the vote. Valid zero area imposes no limit.
TEST_P( TimestepCalculatorExecutionTest, rejects_failed_rules_and_invalid_later_weights_but_accepts_zero_area )
{
  using namespace tribol;
  const auto connectivity1 = copyToExecutionSpace<IndexT>( { 0, 1 } );
  const auto connectivity2 = copyToExecutionSpace<IndexT>( { 1, 0 } );
  const auto x = copyToExecutionSpace<RealT>( { 0.0, 2.0 } );
  const auto y1 = copyToExecutionSpace<RealT>( { 1.0, 1.0 } );
  const auto y2 = copyToExecutionSpace<RealT>( { 1.1, 1.1 } );
  MeshData mesh1( 0, 1, 2, connectivity1.data(), EDGE, LINEAR_LAGRANGE, x.data(), y1.data(), nullptr, memorySpace() );
  MeshData mesh2( 1, 1, 2, connectivity2.data(), EDGE, LINEAR_LAGRANGE, x.data(), y2.data(), nullptr, memorySpace() );
  const auto cfl = copyToExecutionSpace<ContactCflElement>( { { 1.0, 0.0 } } );
  mesh1.setContactCfl( cfl.view() );
  mesh2.setContactCfl( cfl.view() );
  const auto pairs = copyToExecutionSpace<InterfacePair>( { { 0, 0 } } );
  TimestepSettings settings;
  settings.active_criteria = { false, false, true };
  const auto compute_vote = [&]( CflRuleWithInvalidWeight generator ) {
    const PairTractionIntegral<CflRuleWithInvalidWeight, CommonPlanePenaltyTraction<>,
                               BasisFunction<EDGE, LINEAR_LAGRANGE>>
        integral( generator, { 4.0 } );
    return dispatchExecutionMode( GetParam(), [&]<ExecutionMode Exec>() {
      return TimestepCalculator( settings ).compute<Exec>( pairs, mesh1.getView(), mesh2.getView(), integral );
    } );
  };
  for ( const RealT invalid :
        { -1.0, std::numeric_limits<RealT>::infinity(), std::numeric_limits<RealT>::quiet_NaN() } ) {
    CflRuleWithInvalidWeight generator;
    generator.last_weight = invalid;
    EXPECT_SLIC_ERROR( EXPECT_FALSE( compute_vote( generator ).has_value() ) );
  }
  CflRuleWithInvalidWeight generator;
  generator.invalid_geometry = true;
  EXPECT_SLIC_ERROR( EXPECT_FALSE( compute_vote( generator ).has_value() ) );
  generator.invalid_geometry = false;
  generator.zero_area = true;
  const auto vote = compute_vote( generator );
  ASSERT_TRUE( vote.has_value() );
  EXPECT_TRUE( std::isinf( *vote ) );
}

INSTANTIATE_TEST_SUITE_P( execution_modes, TimestepCalculatorExecutionTest, tribol::detail::enabledExecutionModes() );

}  // namespace

/**
 * @brief Initialize SLIC for tests that check field registration errors.
 * @param argc Argument count.
 * @param argv Command-line arguments.
 * @return Google Test exit status.
 */
int main( int argc, char* argv[] )
{
  ::testing::InitGoogleTest( &argc, argv );
  axom::slic::SimpleLogger logger;
  return RUN_ALL_TESTS();
}
