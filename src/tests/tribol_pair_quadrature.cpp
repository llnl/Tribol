// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Tests reference-interval quadrature and its mapping to edge pairs on every enabled backend: polynomial
 * accuracy, interval selection, bounded writes, invalid geometry, and owned edge geometry. Mapping tests check supplied
 * integration-surface points and physical weight scaling. If point generation fails, the tests verify the pair
 * generator reports the failure without mapping incomplete points.
 * Compile-time checks accept compatible mappings and generators and reject mismatched interfaces. Factory tests check
 * order selection.
 */

#include <limits>
#include <stdexcept>
#include <utility>
#include "gtest/gtest.h"
#include "SlicErrorTest.hpp"
#include "axom/slic/core/SimpleLogger.hpp"
#include "ExecutionTest.hpp"
#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/integ/EdgeQuadratureRuleGenerator.hpp"
#include "tribol/integ/PairQuadratureRuleGenerator.hpp"
#include "tribol/geom/SmoothedProjectedEdgeMapping.hpp"
#include "tribol/geom/CommonPlaneEdgeMapping.hpp"
#include "tribol/geom/QuadraticEdgeGeometry.hpp"
#include "tribol/integ/QuadratureRuleGeneratorFactory.hpp"
#include "tribol/integ/SubdividedPairQuadratureRuleGenerator.hpp"
#include "tribol/geom/CommonPlaneQuadraticEdgeProjection.hpp"

namespace {
using namespace tribol;
constexpr RealT tolerance = 1.0e-12;  ///< Absolute tolerance for coordinates, weights, and polynomial integrals.

using ProjectedEdgePairGenerator =
    PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<2>>;

/** @brief Hide paired generation while retaining the associated geometry and rule types. */
struct PairGeneratorWithoutPairGeneration : ProjectedEdgePairGenerator {
  void generate() const;
};

static_assert( PairRuleGenerator<ProjectedEdgePairGenerator> );
static_assert( !PairRuleGenerator<PairGeneratorWithoutPairGeneration> );

using LinearCommonPlaneRule = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<1>>;
using QuadraticCommonPlaneRule = SubdividedPairQuadratureRuleGenerator<QuadraticEdgeGeometry, LinearCommonPlaneRule,
                                                                       max_num_quadrature_subdivisions>;
static_assert( PairRuleGenerator<QuadraticCommonPlaneRule> );
static_assert( SubelementPointProjection<CommonPlaneQuadraticEdgeProjection, QuadraticEdgeGeometry> );
static_assert( SubelementPointProjection<AffineSubelementMapping, QuadraticEdgeGeometry> );
static_assert( QuadraticCommonPlaneRule::max_num_points ==
               max_num_quadrature_subdivisions * max_num_quadrature_subdivisions );

/**
 * @brief Stub inner rule generator that emits one fixed asymmetric point (or a configured failure) for every usable
 * linear subelement pair.
 *
 * Used to test SubdividedPairQuadratureRuleGenerator behavior that CommonPlaneEdgeMapping cannot isolate on its own:
 * forwarding non-Success inner statuses, visiting all N*N subelement pairs with asymmetric coordinates and unscaled
 * sentinel weights, and verifying degenerate subelements are skipped without calling the inner generator.
 */
struct FixedSubelementPairRuleGenerator {
  using IntegrationMeasure = CartesianIntegrationMeasure;  ///< Euclidean subelement measure.
  using Geometry1 = LinearEdgeGeometry;                    ///< First subelement chord geometry.
  using Geometry2 = LinearEdgeGeometry;                    ///< Second subelement chord geometry.
  static constexpr int max_num_points = 1;                 ///< One point emitted for each subelement pair.
  static constexpr int polynomial_order = 0;               ///< Fixed rule has no polynomial exactness claim.
  using Rule = PairQuadratureRule<1, 1, max_num_points>;   ///< Local subelement-pair rule.

  QuadratureStatus status = QuadratureStatus::Success;  ///< Configured result for failure-forwarding tests.
  IndexT required_points = max_num_points;              ///< Point count reported with the configured status.
  CartesianIntegrationMeasure measure_{};               ///< Owned Cartesian measure.

  /** @brief Return the owned Cartesian measure. */
  TRIBOL_HOST_DEVICE const CartesianIntegrationMeasure& integrationMeasure() const { return measure_; }

  /**
   * @brief Generate one asymmetric subelement coordinate and a recognizable physical weight.
   * @param geometry1 First subelement geometry, unused after the wrapper validates its chord.
   * @param geometry2 Second subelement geometry, unused after the wrapper validates its chord.
   * @return Configured status or one initialized subelement-pair point.
   */
  TRIBOL_HOST_DEVICE Rule generate( const Geometry1& TRIBOL_UNUSED_PARAM( geometry1 ),
                                    const Geometry2& TRIBOL_UNUSED_PARAM( geometry2 ) ) const
  {
    Rule rule{};
    rule.metadata = { status, required_points };
    if ( status == QuadratureStatus::Success ) {
      rule.geom1_parametric_coords( 0, 0 ) = -0.5;
      rule.geom2_parametric_coords( 0, 0 ) = 0.5;
      rule.weights[0] = 7.0;
    }
    return rule;
  }
};

using FixedSubdividedRule =
    SubdividedPairQuadratureRuleGenerator<QuadraticEdgeGeometry, FixedSubelementPairRuleGenerator,
                                          max_num_quadrature_subdivisions>;
static_assert( PairRuleGenerator<FixedSubdividedRule> );
static_assert( FixedSubdividedRule::polynomial_order == FixedSubelementPairRuleGenerator::polynomial_order );

// QuadraticEdgeGeometry must interpolate endpoint and midpoint positions and return the local tangent and outward
// unit normal at the midpoint.
TEST( QuadraticEdgeGeometry, evaluates_position_tangent_and_normal )
{
  // Parabolic arc on x in [-1, 1] with endpoints on y=0 and midpoint raised to (0, 0.5), giving a horizontal tangent
  // (1, 0) and downward outward normal (0, -1) at xi=0.
  const MdArray<RealT, 3, 2> coords{ MdArray<RealT, 2>{ -1.0, 0.0 }, MdArray<RealT, 2>{ 1.0, 0.0 },
                                     MdArray<RealT, 2>{ 0.0, 0.5 } };
  const QuadraticEdgeGeometry geometry( coords.view() );
  const MdArray<RealT, 1> first_endpoint_coordinate{ -1.0 };
  const MdArray<RealT, 1> midpoint_coordinate{ 0.0 };
  const MdArray<RealT, 1> second_endpoint_coordinate{ 1.0 };
  const auto first_endpoint = geometry.position( first_endpoint_coordinate.view() );
  const auto midpoint = geometry.position( midpoint_coordinate.view() );
  const auto second_endpoint = geometry.position( second_endpoint_coordinate.view() );
  const auto tangent = geometry.tangent( midpoint_coordinate.view() );
  const auto unit_normal = geometry.unitNormal( midpoint_coordinate.view() );
  ASSERT_TRUE( unit_normal.valid );
  const auto& normal = unit_normal.normal;
  EXPECT_NEAR( first_endpoint[0], coords( 0, 0 ), tolerance );
  EXPECT_NEAR( first_endpoint[1], coords( 0, 1 ), tolerance );
  EXPECT_NEAR( midpoint[0], 0.0, tolerance );
  EXPECT_NEAR( midpoint[1], 0.5, tolerance );
  EXPECT_NEAR( second_endpoint[0], coords( 1, 0 ), tolerance );
  EXPECT_NEAR( second_endpoint[1], coords( 1, 1 ), tolerance );
  EXPECT_NEAR( tangent[0], 1.0, tolerance );
  EXPECT_NEAR( tangent[1], 0.0, tolerance );
  EXPECT_NEAR( normal[0], 0.0, tolerance );
  EXPECT_NEAR( normal[1], -1.0, tolerance );
}

// QuadraticEdgeGeometry::monomialCoefficients must reproduce the nodal interpolation at every parametric coordinate.
TEST( QuadraticEdgeGeometry, monomial_coefficients_reproduce_position )
{
  // Asymmetric curved edge so every coefficient component is nonzero.
  const MdArray<RealT, 3, 2> coords{ MdArray<RealT, 2>{ -1.0, 0.2 }, MdArray<RealT, 2>{ 1.5, -0.1 },
                                     MdArray<RealT, 2>{ 0.3, 0.4 } };
  const QuadraticEdgeGeometry geometry( coords.view() );
  const auto coefficients = geometry.monomialCoefficients();
  for ( const RealT xi : { -1.0, -0.3, 0.0, 0.6, 1.0 } ) {
    SCOPED_TRACE( xi );
    const MdArray<RealT, 1> parametric_coords{ xi };
    const auto position = geometry.position( parametric_coords.view() );
    for ( IndexT component = 0; component < QuadraticEdgeGeometry::spatial_dim; ++component ) {
      EXPECT_NEAR( coefficients.constant[component] + xi * coefficients.linear[component] +
                       xi * xi * coefficients.quadratic[component],
                   position[component], tolerance );
    }
  }
}

// QuadraticEdgeGeometry::unitNormal must fail when the local tangent has zero length or nonfinite coordinates.
TEST( QuadraticEdgeGeometry, rejects_zero_and_nonfinite_tangents )
{
  // Coincident endpoints at (0, 0) with midpoint (1, 0) produce a zero tangent at xi=0; an infinite endpoint produces
  // a nonfinite tangent.
  const MdArray<RealT, 3, 2> zero_tangent_coords{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 0.0, 0.0 },
                                                  MdArray<RealT, 2>{ 1.0, 0.0 } };
  const MdArray<RealT, 3, 2> nonfinite_tangent_coords{ MdArray<RealT, 2>{ 0.0, 0.0 },
                                                       MdArray<RealT, 2>{ std::numeric_limits<RealT>::infinity(), 0.0 },
                                                       MdArray<RealT, 2>{ 1.0, 0.0 } };
  const MdArray<RealT, 1> midpoint_coordinate{ 0.0 };
  EXPECT_FALSE( QuadraticEdgeGeometry( zero_tangent_coords.view() ).unitNormal( midpoint_coordinate.view() ).valid );
  EXPECT_FALSE(
      QuadraticEdgeGeometry( nonfinite_tangent_coords.view() ).unitNormal( midpoint_coordinate.view() ).valid );
}

// SubdividedPairQuadratureRuleGenerator must visit every subelement-chord pair across supported subdivision counts,
// map asymmetric subelement coordinates back to element [-1, 1] space, and keep inner physical weights unchanged.
TEST( SubdividedPairQuadrature, evaluates_every_subelement_pair_and_preserves_inner_weights )
{
  // Two curved, oppositely directed quadratic edges on x in [-1, 1] with bowed midpoints at (0, 0.2) and (0, 0.3) so
  // every subdivided subelement chord is nondegenerate.
  const MdArray<RealT, 3, 2> coords1{ MdArray<RealT, 2>{ -1.0, 0.0 }, MdArray<RealT, 2>{ 1.0, 0.0 },
                                      MdArray<RealT, 2>{ 0.0, 0.2 } };
  const MdArray<RealT, 3, 2> coords2{ MdArray<RealT, 2>{ 1.0, 0.1 }, MdArray<RealT, 2>{ -1.0, 0.1 },
                                      MdArray<RealT, 2>{ 0.0, 0.3 } };
  const QuadraticEdgeGeometry geometry1( coords1.view() );
  const QuadraticEdgeGeometry geometry2( coords2.view() );
  for ( const int num_subdivisions :
        { min_num_quadrature_subdivisions, default_num_quadrature_subdivisions, max_num_quadrature_subdivisions } ) {
    const auto rule = FixedSubdividedRule{ num_subdivisions }.generate( geometry1, geometry2 );
    const IndexT expected_num_points = num_subdivisions * num_subdivisions;
    ASSERT_EQ( rule.metadata.status, QuadratureStatus::Success );
    ASSERT_EQ( rule.metadata.num_required_points, expected_num_points );
    for ( int subelement1 = 0; subelement1 < num_subdivisions; ++subelement1 ) {
      for ( int subelement2 = 0; subelement2 < num_subdivisions; ++subelement2 ) {
        const IndexT point = subelement1 * num_subdivisions + subelement2;
        const RealT expected_coordinate1 = -1.0 + ( 2.0 * static_cast<RealT>( subelement1 ) + 0.5 ) / num_subdivisions;
        const RealT expected_coordinate2 = -1.0 + ( 2.0 * static_cast<RealT>( subelement2 ) + 1.5 ) / num_subdivisions;
        EXPECT_NEAR( rule.geom1_parametric_coords( point, 0 ), expected_coordinate1, tolerance );
        EXPECT_NEAR( rule.geom2_parametric_coords( point, 0 ), expected_coordinate2, tolerance );
        EXPECT_EQ( rule.weights[point], 7.0 );
      }
    }
  }
}

// A non-Success status and required point count from the inner linear rule generator must be forwarded directly.
TEST( SubdividedPairQuadrature, forwards_inner_failure_status_and_required_count )
{
  // Two valid, oppositely directed horizontal quadratic edges on x in [-1, 1] at y=0.0 and y=0.1 so subelement chords
  // pass validation and reach the inner rule generator.
  const MdArray<RealT, 3, 2> coords1{ MdArray<RealT, 2>{ -1.0, 0.0 }, MdArray<RealT, 2>{ 1.0, 0.0 },
                                      MdArray<RealT, 2>{ 0.0, 0.0 } };
  const MdArray<RealT, 3, 2> coords2{ MdArray<RealT, 2>{ 1.0, 0.1 }, MdArray<RealT, 2>{ -1.0, 0.1 },
                                      MdArray<RealT, 2>{ 0.0, 0.1 } };
  constexpr IndexT inner_required_points = 4;
  const auto rule = FixedSubdividedRule{ default_num_quadrature_subdivisions,
                                         FixedSubelementPairRuleGenerator{ QuadratureStatus::InsufficientCapacity,
                                                                           inner_required_points } }
                        .generate( QuadraticEdgeGeometry( coords1.view() ), QuadraticEdgeGeometry( coords2.view() ) );
  EXPECT_EQ( rule.metadata.status, QuadratureStatus::InsufficientCapacity );
  EXPECT_EQ( rule.metadata.num_required_points, inner_required_points );
}

// When every subdivided subelement chord on both edges is degenerate, rule generation must return Success with zero
// points.
TEST( SubdividedPairQuadrature, returns_successful_empty_rule_when_all_subelements_are_unusable )
{
  // Collapsed quadratic edges with all three nodes at the origin so every subelement chord has zero length.
  const MdArray<RealT, 3, 2> collapsed_coords{};
  const auto rule = FixedSubdividedRule{ default_num_quadrature_subdivisions }.generate(
      QuadraticEdgeGeometry( collapsed_coords.view() ), QuadraticEdgeGeometry( collapsed_coords.view() ) );
  EXPECT_EQ( rule.metadata.status, QuadratureStatus::Success );
  EXPECT_EQ( rule.metadata.num_required_points, 0 );
}

// Subdivided common-plane quadrature must map linear subelement points back to matching physical locations on both
// quadratic surface elements and sum weights to the full overlap length.
TEST( SubdividedPairQuadrature, maps_linear_subelement_rules_back_to_quadratic_elements )
{
  // Two straight, oppositely directed quadratic edges spanning x in [-1, 1] at y=0.0 and y=-0.1 (overlap length 2.0).
  const MdArray<RealT, 3, 2> coords1{ MdArray<RealT, 2>{ -1.0, 0.0 }, MdArray<RealT, 2>{ 1.0, 0.0 },
                                      MdArray<RealT, 2>{ 0.0, 0.0 } };
  const MdArray<RealT, 3, 2> coords2{ MdArray<RealT, 2>{ 1.0, -0.1 }, MdArray<RealT, 2>{ -1.0, -0.1 },
                                      MdArray<RealT, 2>{ 0.0, -0.1 } };
  const QuadraticEdgeGeometry geometry1( coords1.view() );
  const QuadraticEdgeGeometry geometry2( coords2.view() );
  const auto rule = QuadraticCommonPlaneRule{ default_num_quadrature_subdivisions }.generate( geometry1, geometry2 );

  ASSERT_EQ( rule.metadata.status, QuadratureStatus::Success );
  ASSERT_EQ( rule.metadata.num_required_points, default_num_quadrature_subdivisions );
  RealT total_weight = 0.0;
  for ( IndexT point = 0; point < rule.metadata.num_required_points; ++point ) {
    const MdArray<RealT, 1> element_coordinate1{ rule.geom1_parametric_coords( point, 0 ) };
    const MdArray<RealT, 1> element_coordinate2{ rule.geom2_parametric_coords( point, 0 ) };
    EXPECT_NEAR( geometry1.position( element_coordinate1.view() )[0],
                 geometry2.position( element_coordinate2.view() )[0], tolerance );
    total_weight += rule.weights[point];
  }
  EXPECT_NEAR( total_weight, 2.0, tolerance );
}

// A degenerate subelement on one edge must be skipped without discarding valid overlap on the remaining subelements.
TEST( SubdividedPairQuadrature, skips_degenerate_subelements_and_keeps_remaining_overlap )
{
  // Geometry1's first endpoint and midpoint coincide, so its first subelement is unusable. The second subelement still
  // spans the complete physical interval and must be paired with both valid subelements from geometry2.
  const MdArray<RealT, 3, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 2.0, 0.0 },
                                      MdArray<RealT, 2>{ 0.0, 0.0 } };
  const MdArray<RealT, 3, 2> coords2{ MdArray<RealT, 2>{ 2.0, -0.1 }, MdArray<RealT, 2>{ 0.0, -0.1 },
                                      MdArray<RealT, 2>{ 1.0, -0.1 } };
  const auto rule = QuadraticCommonPlaneRule{ default_num_quadrature_subdivisions }.generate(
      QuadraticEdgeGeometry( coords1.view() ), QuadraticEdgeGeometry( coords2.view() ) );

  ASSERT_EQ( rule.metadata.status, QuadratureStatus::Success );
  ASSERT_EQ( rule.metadata.num_required_points, default_num_quadrature_subdivisions );
  for ( IndexT point = 0; point < rule.metadata.num_required_points; ++point ) {
    EXPECT_GE( rule.geom1_parametric_coords( point, 0 ), 0.0 );
  }
}

// Closed-form projection must pair points on the curved edges along the subelement pair's common-plane normal, keeping
// the linear rule's weights and storing that normal with every point. The affine mapping evaluates curved points whose
// separation is not along that normal.
TEST( SubdividedPairQuadrature, projects_paired_points_onto_curved_edges_along_common_normal )
{
  using LinearRule = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<3>>;
  using AffineRule = SubdividedPairQuadratureRuleGenerator<QuadraticEdgeGeometry, LinearRule,
                                                           max_num_quadrature_subdivisions, AffineSubelementMapping>;
  using ProjectedRule =
      SubdividedPairQuadratureRuleGenerator<QuadraticEdgeGeometry, LinearRule, max_num_quadrature_subdivisions,
                                            CommonPlaneQuadraticEdgeProjection>;
  // Edge1 bulges upward toward edge2, which is tilted and bulges downward, so the curved edges interpenetrate. One
  // subdivision makes each edge's chord the only subelement, so the test can compute the common-plane normal directly.
  const MdArray<RealT, 3, 2> coords1{ MdArray<RealT, 2>{ 1.0, 0.0 }, MdArray<RealT, 2>{ -1.0, 0.0 },
                                      MdArray<RealT, 2>{ 0.05, 0.12 } };
  const MdArray<RealT, 3, 2> coords2{ MdArray<RealT, 2>{ -0.9, 0.1 }, MdArray<RealT, 2>{ 0.9, 0.0 },
                                      MdArray<RealT, 2>{ 0.1, -0.02 } };
  constexpr int num_subdivisions = 1;
  const QuadraticEdgeGeometry geometry1( coords1.view() );
  const QuadraticEdgeGeometry geometry2( coords2.view() );
  const MdArray<RealT, 2, 2> chord1{ MdArray<RealT, 2>{ coords1( 0, 0 ), coords1( 0, 1 ) },
                                     MdArray<RealT, 2>{ coords1( 1, 0 ), coords1( 1, 1 ) } };
  const MdArray<RealT, 2, 2> chord2{ MdArray<RealT, 2>{ coords2( 0, 0 ), coords2( 0, 1 ) },
                                     MdArray<RealT, 2>{ coords2( 1, 0 ), coords2( 1, 1 ) } };
  const auto normal = CommonPlaneEdgeMapping::computeCommonPlaneLine( LinearEdgeGeometry( chord1.view() ),
                                                                      LinearEdgeGeometry( chord2.view() ) )
                          .normal;

  const auto projected = ProjectedRule{ num_subdivisions }.generate( geometry1, geometry2 );
  const auto affine = AffineRule{ num_subdivisions }.generate( geometry1, geometry2 );
  ASSERT_EQ( projected.metadata.status, QuadratureStatus::Success );
  ASSERT_EQ( affine.metadata.status, QuadratureStatus::Success );
  ASSERT_EQ( projected.metadata.num_required_points, affine.metadata.num_required_points );
  ASSERT_GT( projected.metadata.num_required_points, 0 );

  // Component of the vector between the two paired quadrature points perpendicular to the common-plane normal.
  // Zero means the two curved-edge points lie on the same line along the common-plane normal.
  const auto tangentialSeparation = [&]( const auto& rule, IndexT point ) {
    const MdArray<RealT, 1> parametric_coords1{ rule.geom1_parametric_coords( point, 0 ) };
    const MdArray<RealT, 1> parametric_coords2{ rule.geom2_parametric_coords( point, 0 ) };
    const QuadraticEdgeGeometry::Vector separation( geometry2.position( parametric_coords2.view() ),
                                                    geometry1.position( parametric_coords1.view() ) );
    return separation[0] * normal[1] - separation[1] * normal[0];
  };
  RealT max_affine_tangential_separation = 0.0;
  for ( IndexT point = 0; point < projected.metadata.num_required_points; ++point ) {
    SCOPED_TRACE( point );
    EXPECT_NEAR( tangentialSeparation( projected, point ), 0.0, tolerance );
    EXPECT_NEAR( projected.weights[point], affine.weights[point], tolerance );
    for ( IndexT component = 0; component < LinearEdgeGeometry::spatial_dim; ++component ) {
      EXPECT_NEAR( projected.integration_surface_normals( point, component ), normal[component], tolerance );
      EXPECT_NEAR( affine.integration_surface_normals( point, component ), normal[component], tolerance );
    }
    max_affine_tangential_separation =
        std::max( max_affine_tangential_separation, std::abs( tangentialSeparation( affine, point ) ) );
  }
  // The edge curvature offsets affine points by a few percent of the edge length; any visible offset shows the check
  // above can detect a misaligned pairing.
  constexpr RealT minimum_detectable_offset = 1.0e-3;
  EXPECT_GT( max_affine_tangential_separation, minimum_detectable_offset );
}

/** @brief Run local rule calculations in memory accessible to the selected backend. */
class EdgeQuadratureTest : public tribol::detail::ExecutionTest {
 public:
  // NVCC requires functions containing extended device lambdas to have public access.
  /**
   * @brief Check a Gauss-Legendre rule against exact monomial integrals on [-1, 1].
   * @tparam NumPoints Number of Gauss points.
   */
  template <int NumPoints>
  void checkPolynomialIntegrals()
  {
    using Generator = EdgeQuadratureRuleGenerator<NumPoints>;
    constexpr int num_degrees = Generator::polynomial_order + 1;
    ArrayT<RealT> integrals( num_degrees, num_degrees, allocatorId() );
    ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
    const auto output = integrals.view();
    const auto status = results.view();
    // Approximate the integral of xi^degree from -1 to 1 through degree 2*NumPoints-1, the highest degree this rule
    // must integrate exactly.
    forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
      const auto rule = Generator{}.generate();
      status[0] = rule.metadata;
      const auto points = rule.getView();
      for ( int degree = 0; degree < num_degrees; ++degree ) {
        output[degree] = 0.0;
        for ( int q = 0; q < NumPoints; ++q ) {
          RealT monomial = 1.0;
          for ( int power = 0; power < degree; ++power ) monomial *= points.coords( q, 0 );
          output[degree] += monomial * points.weights[q];
        }
      }
    } );
    const ArrayT<RealT, 1, MemorySpace::Host> values( integrals );
    const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> statuses( results );
    ASSERT_EQ( statuses[0].status, QuadratureStatus::Success );
    ASSERT_EQ( statuses[0].num_required_points, NumPoints );
    // Compare against an independent analytical result: [xi^(degree+1)/(degree+1)] evaluated at -1 and 1 is zero for
    // odd degrees and 2/(degree+1) for even degrees. This result depends only on degree, not on the generated points or
    // weights; use the absolute error tolerance defined above (1e-12).
    for ( int degree = 0; degree < num_degrees; ++degree ) {
      EXPECT_NEAR( values[degree], ( degree % 2 == 0 ? 2.0 / ( degree + 1 ) : 0.0 ), tolerance );
    }
  }

  /**
   * @brief Check quadrature intervals from different edge2 positions against a fixed edge1.
   * @tparam NumPoints Number of Gauss points.
   */
  template <int NumPoints>
  void checkIntervals()
  {
    struct IntervalCase {
      const char* label;     ///< Description shown in assertion failures for this interval case.
      RealT edge2_right;     ///< First edge2 endpoint, for a edge2 with reversed orientation.
      RealT edge2_left;      ///< Second edge2 endpoint.
      RealT smoothing;       ///< Edge1-length fraction used to smooth interval endpoints.
      RealT expected_lower;  ///< Expected edge1 parent lower bound.
      RealT expected_upper;  ///< Expected edge1 parent upper bound.
    };
    // Edge1 remains fixed at x=[0,4]. Each case changes edge2's x span and lists its endpoints right-to-left to give
    // the opposite edge orientation.
    const IntervalCase test_cases[] = {
        { "Full overlap without smoothing", 4.0, 0.0, 0.0, -1.0, 1.0 },
        { "Interior overlap without smoothing", 3.0, 1.0, 0.0, -0.5, 0.5 },
        { "Partial overlap extending past the right endpoint with smoothing", 4.4, 2.0, 0.1, 0.0, 1.0 },
        { "Full overlap with smoothed endpoints", 4.0, 0.0, 0.1, -0.95, 0.95 },
        { "Disjoint intervals with a right-end smoothing contribution", 4.6, 4.2, 0.1, 0.9875, 1.0 },
        { "Disjoint intervals beyond smoothing support", 8.0, 6.0, 0.1, 1.0, 1.0 } };
    for ( const auto& test_case : test_cases ) {
      SCOPED_TRACE( testing::Message() << test_case.label << ", Gauss points=" << NumPoints );
      const RealT edge2_right = test_case.edge2_right;
      const RealT edge2_left = test_case.edge2_left;
      const RealT smoothing = test_case.smoothing;
      // Each row stores data for one quadrature point. Columns are:
      // 0: edge1 parent coordinate; 1-2: edge1 physical (x,y); 3: physical integration weight;
      // 4: edge2 parent coordinate; 5-6: edge2 physical (x,y).
      ArrayT<RealT, 2> quadrature_point_data( axom::StackArray<axom::IndexType, 2>{ NumPoints, 7 }, allocatorId() );
      // One result for the entire generated rule: its status and required point count, rather than per-point data.
      ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
      // The kernel writes through these views; host copies below make the data available for assertions.
      const auto quadrature_point_data_view = quadrature_point_data.view();
      const auto results_view = results.view();
      forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
        const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
        const MdArray<RealT, 2, 2> edge2{ MdArray<RealT, 2>{ edge2_right, 0.2 }, MdArray<RealT, 2>{ edge2_left, 0.2 } };
        const PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<NumPoints>>
            generator{ SmoothedProjectedEdgeMapping{ smoothing } };
        const auto rule = generator.generate( LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ) );
        results_view[0] = rule.metadata;
        const auto points = rule.getView();
        for ( IndexT q = 0; q < rule.metadata.num_required_points; ++q ) {
          const auto physical1 =
              LinearEdgeGeometry( edge1.view() ).position( { &points.geom1_parametric_coords( q, 0 ), 1 } );
          const auto physical2 =
              LinearEdgeGeometry( edge2.view() ).position( { &points.geom2_parametric_coords( q, 0 ), 1 } );
          quadrature_point_data_view( q, 0 ) = points.geom1_parametric_coords( q, 0 );
          quadrature_point_data_view( q, 1 ) = physical1[0];
          quadrature_point_data_view( q, 2 ) = physical1[1];
          quadrature_point_data_view( q, 3 ) = points.weights[q];
          quadrature_point_data_view( q, 4 ) = points.geom2_parametric_coords( q, 0 );
          quadrature_point_data_view( q, 5 ) = physical2[0];
          quadrature_point_data_view( q, 6 ) = physical2[1];
        }
      } );
      const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
      const ArrayT<RealT, 2, MemorySpace::Host> host_quadrature_point_data( quadrature_point_data );
      // Every case, including zero overlap, must produce a valid rule.
      ASSERT_EQ( host_results[0].status, QuadratureStatus::Success );
      const bool empty = test_case.expected_lower == test_case.expected_upper;
      // Empty intervals emit no points; nonempty intervals use the selected Gauss point count.
      ASSERT_EQ( host_results[0].num_required_points, empty ? 0 : NumPoints );
      RealT measure = 0.0;
      for ( IndexT q = 0; q < host_results[0].num_required_points; ++q ) {
        // No point may fall below the expected edge1 parent interval.
        EXPECT_GE( host_quadrature_point_data( q, 0 ), test_case.expected_lower );
        // No point may fall above the expected edge1 parent interval.
        EXPECT_LE( host_quadrature_point_data( q, 0 ), test_case.expected_upper );
        // Mapping [-1,1] onto edge1's x=[0,4] gives x=2*(1+xi).
        EXPECT_NEAR( host_quadrature_point_data( q, 1 ), 2.0 * ( 1.0 + host_quadrature_point_data( q, 0 ) ),
                     tolerance );
        // All mapped edge1 points lie on its horizontal edge at y=0.
        EXPECT_EQ( host_quadrature_point_data( q, 2 ), 0.0 );
        // Inverting edge2's right-to-left x mapping must recover its reported parent coordinate.
        EXPECT_NEAR( host_quadrature_point_data( q, 4 ),
                     2.0 * ( host_quadrature_point_data( q, 1 ) - test_case.edge2_right ) /
                             ( test_case.edge2_left - test_case.edge2_right ) -
                         1.0,
                     tolerance );
        // Normal projection between these parallel edges preserves the physical x coordinate.
        EXPECT_NEAR( host_quadrature_point_data( q, 5 ), host_quadrature_point_data( q, 1 ), tolerance );
        // All mapped edge2 points lie on its horizontal edge at y=0.2.
        EXPECT_NEAR( host_quadrature_point_data( q, 6 ), 0.2, tolerance );
        measure += host_quadrature_point_data( q, 3 );
      }
      // Integrating 1 must give the physical interval length: parent interval width times edge1's Jacobian of 2.
      EXPECT_NEAR( measure, 2.0 * ( test_case.expected_upper - test_case.expected_lower ), tolerance );
    }
  }

  /** @brief Check that nonfinite edge lengths fail without writing mapped quadrature points. */
  template <typename Mapping>
  void checkNonfiniteEdgeLengthsWithoutWritingPoints()
  {
    ArrayT<QuadratureMetadata> results( 2, 2, allocatorId() );
    ArrayT<RealT> stored_values( 3, 3, allocatorId() );
    const auto status = results.view();
    const auto stored = stored_values.view();
    // A failed mapping returns a value-initialized rule.
    constexpr RealT unwritten = 0.0;
    for ( const RealT invalid : { std::numeric_limits<RealT>::quiet_NaN(), std::numeric_limits<RealT>::infinity(),
                                  -std::numeric_limits<RealT>::infinity() } ) {
      for ( IndexT geometry_index = 0; geometry_index < 2; ++geometry_index ) {
        SCOPED_TRACE( testing::Message() << "invalid coordinate=" << invalid << ", geometry=" << geometry_index );
        forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
          MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 2.0, 0.0 } };
          MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 2.0, 0.1 }, MdArray<RealT, 2>{ 0.0, 0.1 } };
          if ( geometry_index == 0 ) {
            coords1( 1, 0 ) = invalid;
          } else {
            coords2( 1, 0 ) = invalid;
          }
          const LinearEdgeGeometry geometry1( coords1.view() ), geometry2( coords2.view() );
          const PairQuadratureRuleGenerator<Mapping, EdgeQuadratureRuleGenerator<1>> generator{};
          status[0] = generator.generate( geometry1, geometry2 ).metadata;
          const auto reference = EdgeQuadratureRuleGenerator<1>{}.generate();
          const auto mapped = Mapping{}.template mapToElements<1>( geometry1, geometry2, reference.getView() );
          status[1] = mapped.metadata;
          stored[0] = mapped.geom1_parametric_coords( 0, 0 );
          stored[1] = mapped.geom2_parametric_coords( 0, 0 );
          stored[2] = mapped.weights[0];
        } );
        const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
        const ArrayT<RealT, 1, MemorySpace::Host> host_values( stored_values );
        for ( const auto result : host_results ) {
          EXPECT_EQ( result.status, QuadratureStatus::InvalidGeometry );
          EXPECT_EQ( result.num_required_points, 0 );
        }
        for ( const auto value : host_values ) {
          EXPECT_EQ( value, unwritten );
        }
      }
    }
  }
};

// LinearEdgeGeometry owns an endpoint snapshot used for interpolation, projection, normals, length, and Jacobian.
// At finite radial penetration, Common Plane and Energy Mortar evaluate radius on different integration surfaces:
// Common Plane uses the midpoint of paired points (r = 2.1), while Energy Mortar uses geometry1 (r = 2.0).
TEST_P( EdgeQuadratureTest, axisymmetric_weights_use_the_physical_integration_surface )
{
  constexpr auto radial_component_y = RadialComponent::Y;  // (z, r) coordinates: component 1 is radius r.
  constexpr RealT per_radian = 1.0;
  constexpr RealT no_smoothing = 0.0;
  constexpr IndexT num_quadrature_points = 2;
  ArrayT<MdArray<RealT, 2>> results( 1, 1, allocatorId() );
  const auto result_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Two parallel axial edges of length L = 2 spanning z in [0, 2], with edge1 at r = 2.0 and edge2 at r = 2.2
    // (0.2 radial interpenetration).
    const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 2.0 }, MdArray<RealT, 2>{ 2.0, 2.0 } };
    const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 2.0, 2.2 }, MdArray<RealT, 2>{ 0.0, 2.2 } };
    const LinearEdgeGeometry edge1( coords1.view() ), edge2( coords2.view() );
    const AxisymmetricIntegrationMeasure measure{ radial_component_y, per_radian };
    const auto common = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                                    AxisymmetricIntegrationMeasure>{ CommonPlaneEdgeMapping{}, measure }
                            .generate( edge1, edge2 );
    const auto mortar =
        PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                    AxisymmetricIntegrationMeasure>{ SmoothedProjectedEdgeMapping{ no_smoothing },
                                                                     measure }
            .generate( edge1, edge2 );
    for ( IndexT point = 0; point < num_quadrature_points; ++point ) {
      result_view[0][0] += common.weights[point];
      result_view[0][1] += mortar.weights[point];
    }
  } );
  const ArrayT<MdArray<RealT, 2>, 1, MemorySpace::Host> host_results( results );
  // Common Plane integrates r_mid = 0.5 * (2.0 + 2.2) = 2.1 over z in [0, 2]: integral_0^2 2.1 dz = 4.2.
  EXPECT_NEAR( host_results[0][0], 4.2, tolerance );
  // Energy Mortar integrates r1 = 2.0 over z in [0, 2]: integral_0^2 2.0 dz = 4.0.
  EXPECT_NEAR( host_results[0][1], 4.0, tolerance );
}

// Inclined nonmatching edges near the axis must stay at nonnegative radius even when the average of their full-edge
// midpoints shifts the common-plane line into negative radius.
TEST( AxisymmetricQuadrature, common_plane_uses_paired_midpoint_radius_for_inclined_edges_near_axis )
{
  constexpr auto radial_component_x = RadialComponent::X;  // (r, z) coordinates: component 0 is radius r.
  constexpr RealT per_radian = 1.0;
  constexpr IndexT num_quadrature_points = 2;
  // Long inclined edge1 from (0, 0) to (2, 4) meets short horizontal edge2 from (1, 0.1) to (0, 0.1) near the axis.
  // The average of full-edge midpoints is (0.75, 1.05), so projecting the near-axis overlap onto CommonPlaneLine would
  // land at r < 0; evaluating radius at the midpoint of paired points keeps both weights strictly positive.
  const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 2.0, 4.0 } };
  const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 1.0, 0.1 }, MdArray<RealT, 2>{ 0.0, 0.1 } };
  using Generator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                                AxisymmetricIntegrationMeasure>;
  const auto rule =
      Generator{ CommonPlaneEdgeMapping{}, AxisymmetricIntegrationMeasure{ radial_component_x, per_radian } }.generate(
          LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ) );
  ASSERT_EQ( rule.metadata.status, QuadratureStatus::Success );
  EXPECT_EQ( rule.metadata.warning, QuadratureWarning::None );
  ASSERT_EQ( rule.metadata.num_required_points, num_quadrature_points );
  EXPECT_GT( rule.weights[0], 0.0 );
  EXPECT_GT( rule.weights[1], 0.0 );
}

// Warn on the full curved geometry even when every FE node and every sampled subelement vertex has positive radius.
TEST( AxisymmetricQuadrature, warns_on_negative_radius_between_quadratic_nodes )
{
  constexpr auto radial_component_x = RadialComponent::X;  // (r, z) coordinates: component 0 is radius r.
  constexpr RealT per_radian = 1.0;
  constexpr int num_subdivisions = 1;
  const AxisymmetricIntegrationMeasure measure{ radial_component_x, per_radian };
  // Node order is endpoint (xi = -1), endpoint (xi = 1), midpoint (xi = 0). The parabola r(xi) = (xi - 0.3)^2 - 0.01
  // has positive radii at all three nodes (1.68, 0.48, 0.08) and an interior minimum r(0.3) = -0.01.
  const MdArray<RealT, 3, 2> coords1{ MdArray<RealT, 2>{ 1.68, -1.0 }, MdArray<RealT, 2>{ 0.48, 1.0 },
                                      MdArray<RealT, 2>{ 0.08, 0.0 } };
  const MdArray<RealT, 3, 2> coords2{ MdArray<RealT, 2>{ 2.0, 1.0 }, MdArray<RealT, 2>{ 2.0, -1.0 },
                                      MdArray<RealT, 2>{ 2.0, 0.0 } };
  using LinearGenerator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                                      AxisymmetricIntegrationMeasure>;
  using Generator =
      SubdividedPairQuadratureRuleGenerator<QuadraticEdgeGeometry, LinearGenerator, max_num_quadrature_subdivisions>;
  const auto rule = Generator{ num_subdivisions, LinearGenerator{ CommonPlaneEdgeMapping{}, measure } }.generate(
      QuadraticEdgeGeometry( coords1.view() ), QuadraticEdgeGeometry( coords2.view() ) );
  EXPECT_EQ( rule.metadata.status, QuadratureStatus::Success );
  EXPECT_EQ( rule.metadata.warning, QuadratureWarning::NegativeRadius );
  EXPECT_GT( rule.metadata.num_required_points, 0 );
}

// Check boundary behavior at r = 0 (zero measure, no warning), r < 0 (Success with NegativeRadius warning), and invalid
// measure settings rejected at construction.
TEST( AxisymmetricQuadrature, warns_on_negative_radii_and_allows_zero_measure_on_the_axis )
{
  constexpr auto radial_component_y = RadialComponent::Y;  // (z, r) coordinates: component 1 is radius r.
  constexpr int y_component = 1;
  constexpr auto invalid_radial_component = static_cast<RadialComponent>( 2 );
  constexpr RealT per_radian = 1.0;
  constexpr IndexT num_quadrature_points = 2;
  using Generator = PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                                AxisymmetricIntegrationMeasure>;
  // Coincident axial edges lying directly on the symmetry axis r = 0 over z in [0, 2].
  const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 2.0, 0.0 } };
  const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 2.0, 0.0 }, MdArray<RealT, 2>{ 0.0, 0.0 } };
  const auto zero =
      Generator{ CommonPlaneEdgeMapping{}, AxisymmetricIntegrationMeasure{ radial_component_y, per_radian } }.generate(
          LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ) );
  ASSERT_EQ( zero.metadata.status, QuadratureStatus::Success );
  EXPECT_EQ( zero.metadata.warning, QuadratureWarning::None );
  ASSERT_EQ( zero.metadata.num_required_points, num_quadrature_points );
  // An edge lying entirely on r = 0 sweeps zero surface area.
  EXPECT_EQ( zero.weights[0] + zero.weights[1], 0.0 );

  // Moving one endpoint below the axis must still succeed and record NegativeRadius without aborting SLIC.
  auto negative_coords = coords1;
  negative_coords( 0, y_component ) = -0.01;
  const auto negative =
      Generator{ CommonPlaneEdgeMapping{}, AxisymmetricIntegrationMeasure{ radial_component_y, per_radian } }.generate(
          LinearEdgeGeometry( negative_coords.view() ), LinearEdgeGeometry( coords2.view() ) );
  EXPECT_EQ( negative.metadata.status, QuadratureStatus::Success );
  EXPECT_EQ( negative.metadata.warning, QuadratureWarning::NegativeRadius );
  EXPECT_EQ( negative.metadata.num_required_points, num_quadrature_points );
  Array1D<QuadratureMetadata> metadata( 1, 1 );
  metadata[0] = negative.metadata;
  EXPECT_NO_THROW( checkPairQuadratureMetadata<ExecutionMode::Sequential>( metadata ) );

  // Invalid measure settings are rejected at construction so every constructed measure maintains its invariant.
  EXPECT_SLIC_ERROR( AxisymmetricIntegrationMeasure( invalid_radial_component, per_radian ) );
  EXPECT_SLIC_ERROR( AxisymmetricIntegrationMeasure( radial_component_y, 0.0 ) );
  EXPECT_SLIC_ERROR( AxisymmetricIntegrationMeasure( radial_component_y, std::numeric_limits<RealT>::infinity() ) );
}

TEST_P( EdgeQuadratureTest, owns_coordinate_snapshot )
{
  enum Result
  {
    MidpointX,
    MidpointY,
    ProjectedParent,
    ExtrapolatedParent,
    NormalX,
    NormalY,
    Length,
    Jacobian,
    NumResults
  };
  ArrayT<RealT> records( NumResults, NumResults, allocatorId() );
  const auto output = records.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    MdArray<RealT, 2, 2> coords{ MdArray<RealT, 2>{ 1.0, 2.0 }, MdArray<RealT, 2>{ 4.0, 6.0 } };
    const LinearEdgeGeometry edge( coords.view() );
    // Changing the input array must leave the edge's stored vertices, edge vector, and squared length unchanged.
    coords( 0, 0 ) = -5.0;
    coords( 1, 1 ) = 8.0;
    const MdArray<RealT, 1> midpoint_coords{ 0.0 };
    const MdArray<RealT, 1> extrapolated_coords{ 1.5 };
    const auto midpoint = edge.position( midpoint_coords.view() );
    const auto normal = edge.normal();
    output[MidpointX] = midpoint[0];
    output[MidpointY] = midpoint[1];
    // Offset the original midpoint by one unit normal; its orthogonal projection still has parent coordinate zero.
    output[ProjectedParent] = edge.parametricCoordinate( LinearEdgeGeometry::Point{ 3.3, 3.4 } );
    output[ExtrapolatedParent] = edge.parametricCoordinate( edge.position( extrapolated_coords.view() ) );
    output[NormalX] = normal[0];
    output[NormalY] = normal[1];
    output[Length] = edge.length();
    output[Jacobian] = edge.jacobian();
  } );
  const ArrayT<RealT, 1, MemorySpace::Host> values( records );
  EXPECT_NEAR( values[MidpointX], 2.5, tolerance );
  EXPECT_NEAR( values[MidpointY], 4.0, tolerance );
  EXPECT_NEAR( values[ProjectedParent], 0.0, tolerance );
  EXPECT_NEAR( values[ExtrapolatedParent], 1.5, tolerance );
  EXPECT_NEAR( values[NormalX], 0.8, tolerance );
  EXPECT_NEAR( values[NormalY], -0.6, tolerance );
  EXPECT_NEAR( values[Length], 5.0, tolerance );
  EXPECT_NEAR( values[Jacobian], 2.5, tolerance );
}

// Verify that each Gauss-Legendre rule exactly integrates its supported polynomial degrees.
TEST_P( EdgeQuadratureTest, integrates_supported_polynomial_degrees )
{
  checkPolynomialIntegrals<1>();
  checkPolynomialIntegrals<2>();
  checkPolynomialIntegrals<3>();
}

// Overlap and smoothing select the integration interval. A disjoint pair has no overlap between edge1's interval and
// edge2's projected interval; it has a valid zero-point rule when the separation is beyond the smoothing support.
TEST_P( EdgeQuadratureTest, selects_first_edge_interval_from_projection )
{
  checkIntervals<1>();
  checkIntervals<2>();
  checkIntervals<3>();
}

// Energy Mortar defines its edge1 integration interval by projecting edge2's endpoints along edge2's normal. Tilted
// edges make that formulation-specific direction observable because using edge1's normal gives different bounds.
TEST_P( EdgeQuadratureTest, projects_oblique_edges_to_parent_bounds )
{
  ArrayT<RealT> bounds( 2, 2, allocatorId() );
  const auto output = bounds.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Edge1 is the steeper integration edge, directed up-right from (1,2) to (4,6).
    const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 1.0, 2.0 }, MdArray<RealT, 2>{ 4.0, 6.0 } };
    // Edge2 crosses edge1, running down-left from (4,5) to (2,4); its normal points along (-1,2).
    const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 4.0, 5.0 }, MdArray<RealT, 2>{ 2.0, 4.0 } };
    const auto interval = SmoothedProjectedEdgeMapping{ 0.0 }.makeIntegrationSurface(
        LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ) );
    output[0] = interval.bounds[0];
    output[1] = interval.bounds[1];
  } );
  const ArrayT<RealT, 1, MemorySpace::Host> values( bounds );
  // Projection along (-1,2) meets edge1 at fractions 0.4 and 0.9, giving parent coordinates -0.2 and 0.8.
  EXPECT_NEAR( values[0], -0.2, tolerance );
  EXPECT_NEAR( values[1], 0.8, tolerance );
}

// The edges are perpendicular. The lines through edge2's endpoints along its normal are parallel to edge1's line
// and never intersect it.
// Orthogonal projection is the fallback; both endpoints map to the same edge1 point, giving a zero-point rule.
TEST_P( EdgeQuadratureTest, keeps_endpoint_fallback_for_parallel_projection_lines )
{
  ArrayT<RealT> bounds( 2, 2, allocatorId() );
  ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
  const auto output = bounds.view();
  const auto status = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // The edges are perpendicular: edge1 is vertical at x=0 and edge2 is horizontal at y=1. They cross at (0,1).
    // Projection along edge2's vertical normal follows x=2 and x=-2: distinct lines parallel to edge1 at x=0.
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 0.0, 4.0 } };
    const MdArray<RealT, 2, 2> edge2{ MdArray<RealT, 2>{ 2.0, 1.0 }, MdArray<RealT, 2>{ -2.0, 1.0 } };
    const SmoothedProjectedEdgeMapping mapping{ 0.0 };
    const auto interval =
        mapping.makeIntegrationSurface( LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ) );
    output[0] = interval.bounds[0];
    output[1] = interval.bounds[1];
    const PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<3>> rule_generator{
        mapping };
    status[0] =
        rule_generator.generate( LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ) ).metadata;
  } );
  const ArrayT<RealT, 1, MemorySpace::Host> host_bounds( bounds );
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_result( results );
  // Orthogonal fallback maps both edge2 endpoints to (0,1), one quarter along edge1: parent coordinate -0.5.
  EXPECT_NEAR( host_bounds[0], -0.5, tolerance );
  EXPECT_NEAR( host_bounds[1], -0.5, tolerance );
  EXPECT_EQ( host_result[0].status, QuadratureStatus::Success );
  EXPECT_EQ( host_result[0].num_required_points, 0 );
}

// Nonfinite lengths on either edge must fail both rule generation and direct mapping without writing mapped points.
TEST_P( EdgeQuadratureTest, rejects_nonfinite_edge_lengths_without_writing_points )
{
  checkNonfiniteEdgeLengthsWithoutWritingPoints<SmoothedProjectedEdgeMapping>();
  checkNonfiniteEdgeLengthsWithoutWritingPoints<CommonPlaneEdgeMapping>();
}

// Reference-point generation must skip edges whose normals point in the same general direction.
TEST_P( EdgeQuadratureTest, integration_surface_generation_skips_edges_with_same_facing_normals )
{
  constexpr int num_points = 3;
  // Edge1 runs left-to-right at y=0. Edge2 also runs left-to-right, either parallel to edge1 or tilted upward.
  // Their x intervals overlap, but their normals point in the same general direction in both cases.
  for ( const RealT rise : { 0.0, 0.5 } ) {
    SCOPED_TRACE( testing::Message() << "edge2 endpoint rise=" << rise );
    // Store the operation's status and point count in memory accessible to the selected execution backend.
    ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
    const auto results_view = results.view();
    forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
      const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
      const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 0.0, 0.2 }, MdArray<RealT, 2>{ 4.0, 0.2 + rise } };
      results_view[0] = EdgeQuadratureRuleGenerator<num_points>{}
                            .generate( SmoothedProjectedEdgeMapping{}.makeIntegrationSurface(
                                LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ) ) )
                            .metadata;
    } );
    // Copy the result to the host so assertions also work when the calculation ran on a GPU.
    const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
    // Skipping a same-facing pair is a valid outcome, not a geometry error.
    EXPECT_EQ( host_results[0].status, QuadratureStatus::Success );
    // No integration-surface quadrature points should be generated for this pair.
    EXPECT_EQ( host_results[0].num_required_points, 0 );
  }
}

// Same-facing edges must be skipped before the mapping compares the required point count with its capacity, both when
// mapping a supplied rule and during direct generation.
TEST_P( EdgeQuadratureTest, skips_same_facing_edges_before_checking_capacity )
{
  constexpr int num_points = 3;
  // A capacity smaller than the supplied rule would report insufficient capacity if the pair were not skipped first.
  constexpr int small_capacity = 1;
  constexpr int num_operations = 2;
  // Test both parallel and tilted edges above edge1, with both edges ordered left-to-right.
  for ( const RealT rise : { 0.0, 0.5 } ) {
    SCOPED_TRACE( testing::Message() << "edge2 endpoint rise=" << rise );
    ArrayT<QuadratureMetadata> results( num_operations, num_operations, allocatorId() );
    const auto results_view = results.view();
    forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
      const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
      const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 0.0, 0.2 }, MdArray<RealT, 2>{ 4.0, 0.2 + rise } };
      const LinearEdgeGeometry geometry1( coords1.view() ), geometry2( coords2.view() );
      const auto integration_surface_rule = EdgeQuadratureRuleGenerator<num_points>{}.generate();
      results_view[0] = SmoothedProjectedEdgeMapping{}
                            .mapToElements<small_capacity>( geometry1, geometry2, integration_surface_rule.getView() )
                            .metadata;
      const PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<num_points>>
          rule_generator{};
      results_view[1] = rule_generator.generate( geometry1, geometry2 ).metadata;
    } );
    // Read back the operation results, including when generation ran on a GPU.
    const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
    for ( const auto result : host_results ) {
      // A skipped pair needs no points, so the small capacity must not cause an insufficient-capacity error.
      EXPECT_EQ( result.status, QuadratureStatus::Success );
      EXPECT_EQ( result.num_required_points, 0 );
    }
  }
}

// Mapping existing integration-surface quadrature must also skip edges whose current normals point in the same general
// direction.
TEST_P( EdgeQuadratureTest, integration_surface_mapping_skips_edges_with_same_facing_normals )
{
  constexpr int num_points = 3;
  // Test both parallel and tilted edges above edge1, with both edges ordered left-to-right.
  for ( const RealT rise : { 0.0, 0.5 } ) {
    SCOPED_TRACE( testing::Message() << "edge2 endpoint rise=" << rise );
    ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
    const auto results_view = results.view();
    forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
      const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
      const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 0.0, 0.2 }, MdArray<RealT, 2>{ 4.0, 0.2 + rise } };
      // Start with three quadrature points on [-1,1], generated independently of the two edges.
      const auto integration_surface_rule = EdgeQuadratureRuleGenerator<num_points>{}.generate();
      results_view[0] =
          SmoothedProjectedEdgeMapping{}
              .mapToElements<num_points>( LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ),
                                          integration_surface_rule.getView() )
              .metadata;
    } );
    // Copy the result to the host for assertions on every execution backend.
    const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
    // Rejecting this pair's orientation is a valid outcome even though quadrature points already exist.
    EXPECT_EQ( host_results[0].status, QuadratureStatus::Success );
    // None of the existing integration-surface quadrature points should become paired quadrature points.
    EXPECT_EQ( host_results[0].num_required_points, 0 );
  }
}

// A zero-length edge must be rejected whether it is the first or second input.
TEST_P( EdgeQuadratureTest, rejects_collapsed_edges )
{
  constexpr int num_points = 3;
  // Make two generate() calls: case 0 replaces edge1 with collapsed_edge while keeping edge2 valid; case 1 keeps
  // edge1 valid and replaces edge2 with collapsed_edge. Store their status and point count in results[0] and
  // results[1]. num_cases sizes this results array; it is the number of input cases, not the number of quadrature
  // points.
  constexpr int num_cases = 2;
  ArrayT<QuadratureMetadata> results( num_cases, num_cases, allocatorId() );
  const auto results_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    const PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<num_points>>
        generator{};
    // Start with parallel edges spanning x=[0,4], separated by 0.2, with opposing normals.
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } },
        edge2{ MdArray<RealT, 2>{ 4.0, 0.2 }, MdArray<RealT, 2>{ 0.0, 0.2 } };
    // Coincident endpoints define a zero-length edge.
    const MdArray<RealT, 2, 2> collapsed_edge{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 0.0, 0.0 } };
    results_view[0] =
        generator.generate( LinearEdgeGeometry( collapsed_edge.view() ), LinearEdgeGeometry( edge2.view() ) ).metadata;
    results_view[1] =
        generator.generate( LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( collapsed_edge.view() ) ).metadata;
  } );
  // Read the results on the host, including when generation ran on a GPU.
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
  for ( const int invalid_case : { 0, 1 } ) {
    SCOPED_TRACE( invalid_case == 0 ? "collapsed edge1" : "collapsed edge2" );
    EXPECT_EQ( host_results[invalid_case].status, QuadratureStatus::InvalidGeometry );
    // Invalid geometry must not request any quadrature points.
    EXPECT_EQ( host_results[invalid_case].num_required_points, 0 );
  }
}

// A valid pair requiring three points must report insufficient capacity, with the full required count, when the mapped
// rule has room for only one point.
TEST_P( EdgeQuadratureTest, reports_insufficient_capacity_with_full_required_count )
{
  constexpr int num_points = 3;
  constexpr int output_capacity = 1;
  // Store the status and required point count for this mapping call.
  ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
  const auto results_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // The valid pair consists of parallel edges spanning x=[0,4], separated by 0.2, with opposing normals.
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } },
        edge2{ MdArray<RealT, 2>{ 4.0, 0.2 }, MdArray<RealT, 2>{ 0.0, 0.2 } };
    const auto integration_surface_rule = EdgeQuadratureRuleGenerator<num_points>{}.generate();
    results_view[0] =
        SmoothedProjectedEdgeMapping{}
            .mapToElements<output_capacity>( LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ),
                                             integration_surface_rule.getView() )
            .metadata;
  } );
  // Copy the operation results to the host, including when generation ran on a GPU.
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
  // The geometry is valid, but room for one point is insufficient for the supplied three-point rule.
  EXPECT_EQ( host_results[0].status, QuadratureStatus::InsufficientCapacity );
  // Report the full required count so the caller knows how much capacity is needed.
  EXPECT_EQ( host_results[0].num_required_points, num_points );
}

// Refined search and quadrature generation use the same minimum input-edge length. This test checks that element
// validity rule (it does not apply a minimum length to the projected overlap).
TEST_P( EdgeQuadratureTest, applies_same_minimum_length_to_both_edges )
{
  constexpr RealT minimum_length = 1.0e-14;
  constexpr int num_points = 1;
  constexpr int num_operations = 2;
  struct LengthCase {
    const char* label;   ///< Description shown in assertion failures for this pair of edge lengths.
    RealT edge1_length;  ///< Length of the first edge.
    RealT edge2_length;  ///< Length of the second edge.
    bool valid;          ///< Whether both lengths meet the accepted minimum.
  };
  const LengthCase test_cases[] = {
      { "Edge1 shorter than the minimum", 0.5 * minimum_length, 1.0, false },
      { "Edge2 shorter than the minimum", 1.0, 0.5 * minimum_length, false },
      { "Both edges exactly at the minimum", minimum_length, minimum_length, true },
      { "Only edge1 exactly at the minimum", minimum_length, 1.0, true },
      { "Only edge2 exactly at the minimum", 1.0, minimum_length, true },
      { "Both edges longer than the minimum", 2.0 * minimum_length, 2.0 * minimum_length, true } };
  for ( const auto& test_case : test_cases ) {
    SCOPED_TRACE( testing::Message() << test_case.label << ", edge1 length=" << test_case.edge1_length
                                     << ", edge2 length=" << test_case.edge2_length );
    // Check each pair of lengths with two operations: [0] generate a complete rule, [1] map existing
    // integration-surface quadrature points. Each results entry stores that operation's status and required point
    // count.
    ArrayT<QuadratureMetadata> results( num_operations, num_operations, allocatorId() );
    const auto results_view = results.view();
    const RealT edge1_length = test_case.edge1_length;
    const RealT edge2_length = test_case.edge2_length;
    forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
      // Both edges extend rightward from x=0 and are separated vertically by 0.2. Edge2's endpoint order is reversed
      // so their normals oppose. Their lengths vary independently, but their projected intervals always overlap.
      const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ edge1_length, 0.0 } };
      const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ edge2_length, 0.2 }, MdArray<RealT, 2>{ 0.0, 0.2 } };
      // Disable endpoint smoothing to isolate the length check from smoothing effects on the overlap interval.
      const PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<num_points>>
          rule_generator{ SmoothedProjectedEdgeMapping{ 0.0 } };
      // This path chooses the overlap interval and generates its quadrature points.
      results_view[0] =
          rule_generator.generate( LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ) )
              .metadata;
      // This path starts with one quadrature point on [-1,1] and maps it without choosing an overlap interval again.
      const auto integration_surface_rule = EdgeQuadratureRuleGenerator<num_points>{}.generate();
      results_view[1] =
          SmoothedProjectedEdgeMapping{}
              .mapToElements<num_points>( LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ),
                                          integration_surface_rule.getView() )
              .metadata;
    } );
    // Read both results on the host, including when the calculations ran on a GPU.
    const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
    for ( int operation = 0; operation < num_operations; ++operation ) {
      SCOPED_TRACE( operation == 0 ? "full point generation"
                                   : "mapping existing integration-surface quadrature points" );
      const auto& result = host_results[operation];
      // Both operations must reject either edge below the minimum, while accepting lengths exactly at the minimum.
      EXPECT_EQ( result.status, test_case.valid ? QuadratureStatus::Success : QuadratureStatus::InvalidGeometry );
      // Valid pairs produce the selected one-point rule; invalid geometry produces no points.
      EXPECT_EQ( result.num_required_points, test_case.valid ? num_points : 0 );
    }
  }
}

// PairQuadratureRuleGenerator can remap an existing integration-surface rule after the element coordinates change. This
// is used, for example, in EnergyMortar's fixed-quadrature derivative path. Verify that SmoothedProjectedEdgeMapping
// preserves the supplied edge1 parent coordinates and recomputes the physical weights from the current edge1 length. It
// does not select a new overlap interval when mapping an existing rule.
TEST_P( EdgeQuadratureTest, remaps_integration_surface_rule_after_first_edge_doubles_in_length )
{
  constexpr int num_points = 3;
  constexpr int num_measurements = 2;
  // Allocate two values to compare the first quadrature point before and after doubling the first edge's length:
  // slot 0: change in normalized edge coordinate; slot 1: new physical weight / original physical weight.
  ArrayT<RealT> records( num_measurements, num_measurements, allocatorId() );
  const auto records_view = records.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Use [-1,1] in both calls. Although the second edge covers less of the lengthened first edge,
    // mapToElements() only maps supplied points; it does not select a new integration
    // interval.
    const EdgeQuadratureInterval full_integration_interval{ MdArray<RealT, 2>{ -1.0, 1.0 }, true };
    const auto integration_surface_rule =
        EdgeQuadratureRuleGenerator<num_points>{}.generate( full_integration_interval );
    // The first edge element lies at y=0 and doubles in length from 4 to 8. The second stays at y=0.2, ordered
    // right-to-left. Each array supplies the two endpoints of one edge element.
    const MdArray<RealT, 2, 2> original_edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
    const MdArray<RealT, 2, 2> lengthened_edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 8.0, 0.0 } };
    const MdArray<RealT, 2, 2> edge2{ MdArray<RealT, 2>{ 4.0, 0.2 }, MdArray<RealT, 2>{ 0.0, 0.2 } };
    const auto original_quadrature = SmoothedProjectedEdgeMapping{}.mapToElements<num_points>(
        LinearEdgeGeometry( original_edge1.view() ), LinearEdgeGeometry( edge2.view() ),
        integration_surface_rule.getView() );
    const auto stretched_quadrature = SmoothedProjectedEdgeMapping{}.mapToElements<num_points>(
        LinearEdgeGeometry( lengthened_edge1.view() ), LinearEdgeGeometry( edge2.view() ),
        integration_surface_rule.getView() );
    records_view[0] =
        stretched_quadrature.geom1_parametric_coords( 0, 0 ) - original_quadrature.geom1_parametric_coords( 0, 0 );
    records_view[1] = stretched_quadrature.weights[0] / original_quadrature.weights[0];
  } );
  // Read the measurements on the host, including when the mapping ran on a GPU.
  const ArrayT<RealT, 1, MemorySpace::Host> host_records( records );
  // Reusing the integration-surface quadrature must preserve its edge1 parent coordinate exactly.
  EXPECT_EQ( host_records[0], 0.0 );
  // Physical weight = integration-surface weight * (first edge length / 2), so doubling the length doubles the weight.
  EXPECT_NEAR( host_records[1], 2.0, tolerance );
}

// SmoothedProjectedEdgeMapping expresses its integration surface in edge1 parent coordinates. For each supplied point,
// it keeps the edge1 coordinate and projects its physical position along edge2's normal to find the corresponding edge2
// coordinate. Tilting edge2 makes the projection direction observable.
TEST_P( EdgeQuadratureTest, maps_integration_surface_rule_to_both_tilted_edges )
{
  constexpr int num_points = 3;
  constexpr int num_columns = 4;
  // One records row per point. Columns: 0: edge1 physical x; 1-2: edge2 physical (x,y); 3: edge2 parent coordinate.
  ArrayT<RealT, 2> records( axom::StackArray<axom::IndexType, 2>{ num_points, num_columns }, allocatorId() );
  // The operation's status and point count are stored separately from the per-point coordinates.
  ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
  const auto records_view = records.view();
  const auto results_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Edge1 runs rightward along x=[0,4], y=0. Edge2 runs down-left from (3,2) to (1,0), on the line y=x-1.
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
    const MdArray<RealT, 2, 2> edge2{ MdArray<RealT, 2>{ 3.0, 2.0 }, MdArray<RealT, 2>{ 1.0, 0.0 } };
    // Supply points on the full edge1 reference interval [-1,1] to test mapping without computing overlap bounds.
    const auto integration_surface_rule = EdgeQuadratureRuleGenerator<num_points>{}.generate();
    const auto mapped_quadrature = SmoothedProjectedEdgeMapping{}.mapToElements<num_points>(
        LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ), integration_surface_rule.getView() );
    results_view[0] = mapped_quadrature.metadata;
    const auto points = mapped_quadrature.getView();
    for ( int q = 0; q < mapped_quadrature.metadata.num_required_points; ++q ) {
      const auto physical1 =
          LinearEdgeGeometry( edge1.view() ).position( { &points.geom1_parametric_coords( q, 0 ), 1 } );
      const auto physical2 =
          LinearEdgeGeometry( edge2.view() ).position( { &points.geom2_parametric_coords( q, 0 ), 1 } );
      records_view( q, 0 ) = physical1[0];
      records_view( q, 1 ) = physical2[0];
      records_view( q, 2 ) = physical2[1];
      records_view( q, 3 ) = points.geom2_parametric_coords( q, 0 );
    }
  } );
  // Copy coordinates and operation results to the host for assertions on every execution backend.
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
  const ArrayT<RealT, 2, MemorySpace::Host> host_records( records );
  // This pair has valid geometry and opposing normals, so mapping must succeed.
  ASSERT_EQ( host_results[0].status, QuadratureStatus::Success );
  // All three supplied quadrature points must be mapped.
  ASSERT_EQ( host_results[0].num_required_points, num_points );
  for ( int q = 0; q < num_points; ++q ) {
    SCOPED_TRACE( testing::Message() << "quadrature point=" << q );
    const RealT edge1_x = host_records( q, 0 );
    // Projection of (x,0) along edge2's normal (-1,1) intersects y=x-1 at ((x+1)/2,(x-1)/2).
    EXPECT_NEAR( host_records( q, 1 ), 0.5 * ( edge1_x + 1.0 ), tolerance );
    // The projected point's y coordinate comes from the same analytical line intersection.
    EXPECT_NEAR( host_records( q, 2 ), 0.5 * ( edge1_x - 1.0 ), tolerance );
    // Edge2's x coordinate is 2-xi2. Substituting (x+1)/2 gives its parent coordinate xi2=1.5-x/2.
    EXPECT_NEAR( host_records( q, 3 ), 1.5 - 0.5 * edge1_x, tolerance );
  }
}

// Reference weights are scaled by the Jacobian of the chosen integration surface. This mapping integrates on the
// first edge, so projecting evaluation points onto the second edge must not change that scaling.
TEST_P( EdgeQuadratureTest, uses_first_edge_length_for_physical_weights )
{
  constexpr int num_points = 3;
  constexpr int num_columns = 3;
  // One records row per point. Columns: 0: edge1 physical x; 1: projected edge2 physical x; 2: physical weight.
  ArrayT<RealT, 2> records( axom::StackArray<axom::IndexType, 2>{ num_points, num_columns }, allocatorId() );
  ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
  const auto records_view = records.view();
  const auto results_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Edge1 is horizontal with length 4. Edge2 runs from (3,2) to (1,0), with length sqrt(8) and line y=x-1.
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
    const MdArray<RealT, 2, 2> edge2{ MdArray<RealT, 2>{ 3.0, 2.0 }, MdArray<RealT, 2>{ 1.0, 0.0 } };
    // Integrate over all of edge1, using supplied integration-surface quadrature rather than selecting an overlap
    // interval.
    const auto integration_surface_rule = EdgeQuadratureRuleGenerator<num_points>{}.generate();
    const auto mapped_quadrature = SmoothedProjectedEdgeMapping{}.mapToElements<num_points>(
        LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ), integration_surface_rule.getView() );
    results_view[0] = mapped_quadrature.metadata;
    const auto points = mapped_quadrature.getView();
    for ( int q = 0; q < mapped_quadrature.metadata.num_required_points; ++q ) {
      const auto physical1 =
          LinearEdgeGeometry( edge1.view() ).position( { &points.geom1_parametric_coords( q, 0 ), 1 } );
      const auto physical2 =
          LinearEdgeGeometry( edge2.view() ).position( { &points.geom2_parametric_coords( q, 0 ), 1 } );
      records_view( q, 0 ) = physical1[0];
      records_view( q, 1 ) = physical2[0];
      records_view( q, 2 ) = points.weights[q];
    }
  } );
  // Read per-point data and the generation result on the host, including for GPU execution.
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
  const ArrayT<RealT, 2, MemorySpace::Host> host_records( records );
  // Only consume the point data if mapping succeeded.
  ASSERT_EQ( host_results[0].status, QuadratureStatus::Success );
  // The integration uses all three supplied Gauss points.
  ASSERT_EQ( host_results[0].num_required_points, num_points );
  RealT integrated_length = 0.0;
  RealT integrated_field_product = 0.0;
  for ( int q = 0; q < num_points; ++q ) {
    const RealT edge1_x = host_records( q, 0 );
    const RealT edge2_x = host_records( q, 1 );
    const RealT physical_weight = host_records( q, 2 );
    integrated_length += physical_weight;
    integrated_field_product += edge1_x * edge2_x * physical_weight;
  }
  // The integral of 1 over edge1 must equal its known length, 4, independently of edge2's length.
  EXPECT_NEAR( integrated_length, 4.0, tolerance );
  // On edge2, projection gives x2=(x1+1)/2. Thus the product of the two x fields integrates as
  // integral_0^4 x*(x+1)/2 dx = [x^3/6+x^2/4]_0^4 = 44/3, an analytical reference independent of quadrature weights.
  EXPECT_NEAR( integrated_field_product, 44.0 / 3.0, tolerance );
}

// Reuse edge1's integration-surface quadrature points after moving edge2. Mapping must update the normalized [-1,1]
// coordinates that locate the projected points on edge2, even though the rule and edge1 have not changed.
TEST_P( EdgeQuadratureTest, remaps_integration_surface_rule_after_second_edge_moves )
{
  constexpr int num_points = 1;
  constexpr int num_measurements = 3;
  // records[0]: change in edge1 parent coordinate; [1]: change in edge2 parent coordinate; [2]: change in physical
  // weight.
  ArrayT<RealT> records( num_measurements, num_measurements, allocatorId() );
  const auto records_view = records.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Edge1 stays at x=[0,4], y=0. Edge2 stays horizontal at y=0.2 but moves one unit right, from x=[0,4] to [1,5].
    // Edge2 is ordered right-to-left so its normal opposes edge1's normal.
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
    const MdArray<RealT, 2, 2> original_edge2{ MdArray<RealT, 2>{ 4.0, 0.2 }, MdArray<RealT, 2>{ 0.0, 0.2 } };
    const MdArray<RealT, 2, 2> translated_edge2{ MdArray<RealT, 2>{ 5.0, 0.2 }, MdArray<RealT, 2>{ 1.0, 0.2 } };
    // Select the integration interval once, before edge2 moves, and reuse those points and weights in both calls.
    const auto integration_surface_rule =
        EdgeQuadratureRuleGenerator<num_points>{}.generate( SmoothedProjectedEdgeMapping{}.makeIntegrationSurface(
            LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( original_edge2.view() ) ) );
    const auto original_quadrature = SmoothedProjectedEdgeMapping{}.mapToElements<num_points>(
        LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( original_edge2.view() ),
        integration_surface_rule.getView() );
    const auto translated_quadrature = SmoothedProjectedEdgeMapping{}.mapToElements<num_points>(
        LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( translated_edge2.view() ),
        integration_surface_rule.getView() );
    records_view[0] =
        translated_quadrature.geom1_parametric_coords( 0, 0 ) - original_quadrature.geom1_parametric_coords( 0, 0 );
    records_view[1] =
        translated_quadrature.geom2_parametric_coords( 0, 0 ) - original_quadrature.geom2_parametric_coords( 0, 0 );
    records_view[2] = translated_quadrature.weights[0] - original_quadrature.weights[0];
  } );
  // Read the before/after differences on the host for assertions on every execution backend.
  const ArrayT<RealT, 1, MemorySpace::Host> host_records( records );
  // Edge1 and its supplied integration-surface quadrature point did not move, so its parent coordinate must not change.
  EXPECT_EQ( host_records[0], 0.0 );
  // Edge2's reversed orientation gives an increase of 2*(translation/length)=2*(1/4)=0.5 in its parent coordinate.
  EXPECT_NEAR( host_records[1], 0.5, tolerance );
  // Physical weights depend on the unchanged integration-surface weights and edge1 length, so moving edge2 must not
  // change them.
  EXPECT_EQ( host_records[2], 0.0 );
}

/**
 * @brief Test-only mapping that stores physical x coordinates and weights for integration with respect to dx.
 *
 * Inputs are horizontal straight edges with edge1 ordered left-to-right and edge2 ordered right-to-left. The
 * integration interval is the overlap of their physical x ranges. Each integration point maps to a point on each edge
 * at the same x. This tests that PairQuadratureRuleGenerator can use integration coordinates other than an element's
 * [-1,1] parent coordinate.
 */
struct ParallelEdgeMapping {
  using Geometry1 = LinearEdgeGeometry;  ///< First straight-edge geometry.
  using Geometry2 = LinearEdgeGeometry;  ///< Second straight-edge geometry.

  /**
   * @brief Find the common physical-x interval of the two horizontal edges.
   * @param edge1 Left-to-right first edge.
   * @param edge2 Right-to-left second edge.
   * @return Common interval in physical x; nonincreasing bounds give zero measure.
   */
  TRIBOL_HOST_DEVICE EdgeQuadratureInterval makeIntegrationSurface( const LinearEdgeGeometry& edge1,
                                                                    const LinearEdgeGeometry& edge2 ) const
  {
    // The overlap starts at the larger left endpoint and ends at the smaller right endpoint.
    const MdArray<RealT, 1> endpoint_coords{ 1.0 };
    const RealT left = edge1.origin()[0] > edge2.position( endpoint_coords.view() )[0]
                           ? edge1.origin()[0]
                           : edge2.position( endpoint_coords.view() )[0];
    const RealT right = edge1.position( endpoint_coords.view() )[0] < edge2.origin()[0]
                            ? edge1.position( endpoint_coords.view() )[0]
                            : edge2.origin()[0];
    return { MdArray<RealT, 2>{ left, right }, true };
  }

  /**
   * @brief Map physical-x integration points onto each horizontal edge.
   * @param edge1 First edge endpoints.
   * @param edge2 Second edge endpoints.
   * @tparam Capacity Point capacity of the returned rule.
   * @param integration_surface_rule Points and weights expressed in physical x.
   * @return Normalized [-1,1] coordinates on both elements and physical weights with Success and the initialized count,
   * or InsufficientCapacity with the full count and no initialized points.
   */
  template <IndexT Capacity>
  TRIBOL_HOST_DEVICE PairQuadratureRule<1, 1, Capacity> mapToElements(
      const LinearEdgeGeometry& edge1, const LinearEdgeGeometry& edge2,
      IntegrationSurfaceRuleView<1> integration_surface_rule ) const
  {
    PairQuadratureRule<1, 1, Capacity> paired_points{};
    const IndexT num_points = integration_surface_rule.numberOfPoints();
    // Check capacity before writing any coordinate or weight.
    if ( Capacity < num_points ) {
      paired_points.metadata = { QuadratureStatus::InsufficientCapacity, num_points };
      return paired_points;
    }
    for ( IndexT q = 0; q < num_points; ++q ) {
      // The integration-surface coordinate is physical x. Setting y=0 locates the same x on each horizontal edge
      // because parametricCoordinate() projects the point orthogonally onto the edge's line.
      const RealT x = integration_surface_rule.coords( q, 0 );
      const LinearEdgeGeometry::Point point{ x, 0.0 };
      paired_points.geom1_parametric_coords( q, 0 ) = edge1.parametricCoordinate( point );
      paired_points.geom2_parametric_coords( q, 0 ) = edge2.parametricCoordinate( point );
      // The supplied rule's weights already integrate over physical x; no edge-length factor is needed.
      paired_points.weights[q] = integration_surface_rule.weights[q];
    }
    paired_points.metadata = { QuadratureStatus::Success, num_points };
    return paired_points;
  }
};

/** @brief Test-only generator that deliberately reports insufficient capacity instead of generating points. */
struct UndersizedEdgeQuadratureRuleGenerator : EdgeQuadratureRuleGenerator<1> {
  static constexpr IndexT num_required_points = max_num_points + 1;  ///< Complete rule exceeds capacity by one point.

  /**
   * @brief Report the storage needed without exposing incomplete points.
   * @param interval Integration bounds; this test generator reports insufficient capacity for every interval.
   * @return Unpopulated integration-surface rule with InsufficientCapacity and the full required count.
   */
  TRIBOL_HOST_DEVICE IntegrationSurfaceRule generate( [[maybe_unused]] EdgeQuadratureInterval interval ) const
  {
    IntegrationSurfaceRule output{};
    output.metadata = { QuadratureStatus::InsufficientCapacity, num_required_points };
    return output;
  }
};

/** @brief Test-only generator accepting an integer instead of the mapping's integration surface. */
struct IncompatibleSurfaceRuleGenerator : EdgeQuadratureRuleGenerator<1> {
  /**
   * @brief Declare generation for an incompatible integration-surface type.
   * @param surface Integer that cannot accept an EdgeQuadratureInterval.
   * @return Declared integration-surface rule type.
   */
  IntegrationSurfaceRule generate( int surface ) const;
};

/** @brief Test-only generator returning status without the points and weights declared by its rule type. */
struct IncompatibleResultRuleGenerator : EdgeQuadratureRuleGenerator<1> {
  /**
   * @brief Declare generation with an incompatible return type.
   * @param surface Integration interval accepted by the generator.
   * @return Declared status-only result type.
   */
  QuadratureMetadata generate( EdgeQuadratureInterval surface ) const;
};

/** @brief Test-only mapping accepting two integration coordinates per point instead of the generator's one. */
struct IncompatibleRuleMapping : SmoothedProjectedEdgeMapping {
  /**
   * @brief Declare element mapping for an incompatible integration-surface rule view.
   * @param geometry1 Geometry1 type.
   * @param geometry2 Geometry2 type.
   * @tparam Capacity Point capacity of the returned rule.
   * @param rule Integration-surface view requiring two coordinates per point.
   * @return Declared paired rule type.
   */
  template <IndexT Capacity>
  PairQuadratureRule<1, 1, Capacity> mapToElements( const Geometry1& geometry1, const Geometry2& geometry2,
                                                    IntegrationSurfaceRuleView<2> rule ) const;
};

/** @brief Test-only generator declaring zero points of storage, which cannot back the fixed-size output arrays. */
struct ZeroPointRuleGenerator : EdgeQuadratureRuleGenerator<1> {
  static constexpr int max_num_points = 0;  ///< Invalid maximum for fixed-size quadrature storage.
};

/**
 * @brief Check whether PairQuadratureRuleGenerator accepts the supplied template arguments.
 * @tparam Mapping Candidate element-pair mapping.
 * @tparam Generator Candidate integration-surface rule generator.
 * @tparam Measure Candidate integration measure.
 */
template <typename Mapping, typename Generator, typename Measure = CartesianIntegrationMeasure>
concept CanFormPairQuadratureRuleGenerator =
    requires { typename PairQuadratureRuleGenerator<Mapping, Generator, Measure>; };

// Both the projected-edge mapping and the mapping using physical x coordinates satisfy the geometry requirements.
static_assert( ElementPairMapping<SmoothedProjectedEdgeMapping> );
static_assert( ElementPairMapping<ParallelEdgeMapping> );
// A type without element geometry or integration-surface construction must fail the mapping requirement.
static_assert( !ElementPairMapping<int> );
static_assert( !CanFormPairQuadratureRuleGenerator<int, EdgeQuadratureRuleGenerator<1>> );
// Accept existing generators, including one whose generation deliberately reports insufficient capacity.
static_assert( CanFormPairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<1>> );
static_assert( CanFormPairQuadratureRuleGenerator<ParallelEdgeMapping, EdgeQuadratureRuleGenerator<3>> );
static_assert(
    CanFormPairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, UndersizedEdgeQuadratureRuleGenerator> );
// Axisymmetric measure requires a mapping that supplies physical integration-surface positions.
static_assert( CanFormPairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                                  AxisymmetricIntegrationMeasure> );
static_assert( CanFormPairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, EdgeQuadratureRuleGenerator<2>,
                                                  AxisymmetricIntegrationMeasure> );
// Measure defaults to CartesianIntegrationMeasure when omitted.
static_assert( std::same_as<
               PairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<2>>::IntegrationMeasure,
               CartesianIntegrationMeasure> );
static_assert( !CanFormPairQuadratureRuleGenerator<ParallelEdgeMapping, EdgeQuadratureRuleGenerator<1>,
                                                   AxisymmetricIntegrationMeasure> );
static_assert( !CanFormPairQuadratureRuleGenerator<CommonPlaneEdgeMapping, EdgeQuadratureRuleGenerator<1>, int> );
// Reject a generator with the wrong surface input and a mapping with the wrong rule-view dimension.
static_assert( !CanFormPairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, IncompatibleSurfaceRuleGenerator> );
static_assert( !CanFormPairQuadratureRuleGenerator<IncompatibleRuleMapping, EdgeQuadratureRuleGenerator<1>> );
// A generator must return its declared rule type so the caller can read both generation status and quadrature data.
static_assert( !CanFormPairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, IncompatibleResultRuleGenerator> );
// Reject unusable output extents before instantiating fixed-size quadrature arrays.
static_assert( !CanFormPairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, ZeroPointRuleGenerator> );

// PairQuadratureRuleGenerator must pass through a failure from the integration-surface rule generator, including the
// required count, without mapping incomplete points.
TEST_P( EdgeQuadratureTest, preserves_integration_surface_generator_failure_and_required_count )
{
  // Store the status and required count returned by the pair generator.
  ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
  const auto results_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Valid, parallel edges span x=[0,1] with opposing normals; geometry should not cause the failure.
    const MdArray<RealT, 2, 2> coords1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 1.0, 0.0 } };
    const MdArray<RealT, 2, 2> coords2{ MdArray<RealT, 2>{ 1.0, 0.2 }, MdArray<RealT, 2>{ 0.0, 0.2 } };
    // The test-only integration-surface generator has room for one point but always reports that it needs two; it
    // produces no points.
    const PairQuadratureRuleGenerator<SmoothedProjectedEdgeMapping, UndersizedEdgeQuadratureRuleGenerator>
        rule_generator{};
    results_view[0] =
        rule_generator.generate( LinearEdgeGeometry( coords1.view() ), LinearEdgeGeometry( coords2.view() ) ).metadata;
  } );
  // Read the operation result on the host for assertions on every execution backend.
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
  // The pair generator must preserve the integration-surface generator's failure status.
  EXPECT_EQ( host_results[0].status, QuadratureStatus::InsufficientCapacity );
  // It must also preserve the integration-surface generator's requested count of two points.
  EXPECT_EQ( host_results[0].num_required_points, UndersizedEdgeQuadratureRuleGenerator::num_required_points );
}

// PairQuadratureRuleGenerator must not assume that integration-surface coordinates are normalized element coordinates.
// This test-only mapping defines its integration interval, points, and weights in physical x.
TEST_P( EdgeQuadratureTest, composes_with_a_different_integration_mapping )
{
  constexpr int num_points = 1;
  constexpr int num_measurements = 3;
  // records[0]: edge1 parent coordinate; [1]: edge2 parent coordinate; [2]: physical integration weight.
  ArrayT<RealT> records( num_measurements, num_measurements, allocatorId() );
  ArrayT<QuadratureMetadata> results( 1, 1, allocatorId() );
  const auto records_view = records.view();
  const auto results_view = results.view();
  forAllExec( GetParam(), 1, [=] TRIBOL_HOST_DEVICE( IndexT ) {
    // Edge1 spans x=[0,4] at y=0. Edge2 spans x=[1,3] at y=0.2, ordered right-to-left. Their x overlap is [1,3].
    const MdArray<RealT, 2, 2> edge1{ MdArray<RealT, 2>{ 0.0, 0.0 }, MdArray<RealT, 2>{ 4.0, 0.0 } };
    const MdArray<RealT, 2, 2> edge2{ MdArray<RealT, 2>{ 3.0, 0.2 }, MdArray<RealT, 2>{ 1.0, 0.2 } };
    // ParallelEdgeMapping supplies physical bounds [1,3]; the one-point Gauss rule places its point at x=2.
    const PairQuadratureRuleGenerator<ParallelEdgeMapping, EdgeQuadratureRuleGenerator<num_points>> generator{};
    const auto generated_quadrature =
        generator.generate( LinearEdgeGeometry( edge1.view() ), LinearEdgeGeometry( edge2.view() ) );
    results_view[0] = generated_quadrature.metadata;
    const auto points = generated_quadrature.getView();
    if ( generated_quadrature.metadata.status == QuadratureStatus::Success &&
         generated_quadrature.metadata.num_required_points == num_points ) {
      records_view[0] = points.geom1_parametric_coords( 0, 0 );
      records_view[1] = points.geom2_parametric_coords( 0, 0 );
      records_view[2] = points.weights[0];
    }
  } );
  // Read the generated point and operation result on the host, including when generation ran on a GPU.
  const ArrayT<QuadratureMetadata, 1, MemorySpace::Host> host_results( results );
  const ArrayT<RealT, 1, MemorySpace::Host> host_records( records );
  // The alternative mapping must compose successfully with the existing Gauss rule.
  ASSERT_EQ( host_results[0].status, QuadratureStatus::Success );
  // The nonempty interval must produce the selected one-point rule.
  ASSERT_EQ( host_results[0].num_required_points, num_points );
  // Physical x=2 is the midpoint of edge1's [0,4] interval, hence edge1 parent coordinate zero.
  EXPECT_NEAR( host_records[0], 0.0, tolerance );
  // Physical x=2 is also the midpoint of edge2's reversed [3,1] interval, hence edge2 parent coordinate zero.
  EXPECT_NEAR( host_records[1], 0.0, tolerance );
  // The integral of 1 over physical x=[1,3] is 2; no extra edge1 or edge2 Jacobian may rescale that weight.
  EXPECT_NEAR( host_records[2], 2.0, tolerance );
}

INSTANTIATE_TEST_SUITE_P( execution, EdgeQuadratureTest, tribol::detail::enabledExecutionModes() );

// Requesting a polynomial degree must select the smallest Gauss rule that integrates all polynomials of that degree.
TEST( QuadratureRuleGeneratorFactory, selects_generator_by_polynomial_order )
{
  int num_creations = 0;
  const SmoothedProjectedEdgeMapping mapping{};
  // The factory passes its selected pair rule generator to this callback. Returning its point count identifies its type
  // without generating any quadrature points; the counter checks how often the callback is invoked.
  const auto identify_selected_rule_generator = [&]( auto rule_generator ) {
    ++num_creations;
    return decltype( rule_generator )::max_num_points;
  };
  // Each case is {requested polynomial degree, expected point count}. N-point Gauss rules are exact through 2*N-1,
  // so degrees 0-1 need one point, 2-3 need two, and 4-5 need three.
  const std::pair<int, int> test_cases[] = { { 0, 1 }, { 1, 1 }, { 2, 2 }, { 3, 2 }, { 4, 3 }, { 5, 3 } };
  for ( const auto& [requested_order, num_expected_points] : test_cases ) {
    SCOPED_TRACE( testing::Message() << "requested polynomial degree=" << requested_order );
    const int num_previous_creations = num_creations;
    const auto num_selected_points = createWithQuadratureRuleGenerator(
        requested_order, mapping, CartesianIntegrationMeasure{}, identify_selected_rule_generator );
    // Compare the selected type's point count with the independently specified degree-to-point table above.
    EXPECT_EQ( num_selected_points, num_expected_points );
    // One valid request must invoke the creation callback exactly once.
    EXPECT_EQ( num_creations, num_previous_creations + 1 );
    // The 3-argument overload must default to CartesianIntegrationMeasure and select the same rule.
    EXPECT_EQ( createWithQuadratureRuleGenerator( requested_order, mapping, identify_selected_rule_generator ),
               num_expected_points );
    EXPECT_EQ( num_creations, num_previous_creations + 2 );
  }
}

// Unsupported degrees must be rejected before the factory asks the caller to create a rule generator.
TEST( QuadratureRuleGeneratorFactory, rejects_unsupported_orders_without_creating_a_generator )
{
  int num_creations = 0;
  const SmoothedProjectedEdgeMapping mapping{};
  const auto identify_selected_rule_generator = [&]( auto rule_generator ) {
    ++num_creations;
    return decltype( rule_generator )::max_num_points;
  };
  // The registered rules support degrees 0 through 5. Check one request below and one above that range.
  for ( const int requested_order : { -1, 6 } ) {
    SCOPED_TRACE( testing::Message() << "unsupported polynomial degree=" << requested_order );
    const int num_previous_creations = num_creations;
    // Invalid requests must report an argument error instead of silently selecting another degree.
    EXPECT_SLIC_ERROR(
        createWithQuadratureRuleGenerator( requested_order, mapping, identify_selected_rule_generator ) );
    // Rejection must happen before any creation callback runs.
    EXPECT_EQ( num_creations, num_previous_creations );
  }
}

}  // namespace

/**
 * @brief Initialize logging and run portable quadrature tests.
 *
 * @param [in,out] argc Command-line argument count; Google Test may consume arguments.
 * @param [in,out] argv Command-line argument strings.
 * @return Google Test exit status.
 */
int main( int argc, char** argv )
{
  ::testing::InitGoogleTest( &argc, argv );
  axom::slic::SimpleLogger logger;
  return RUN_ALL_TESTS();
}
