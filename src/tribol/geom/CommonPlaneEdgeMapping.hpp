// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Map quadrature on the common line between two directed straight edges.
 */
#ifndef SRC_TRIBOL_GEOM_COMMONPLANEEDGEMAPPING_HPP_
#define SRC_TRIBOL_GEOM_COMMONPLANEEDGEMAPPING_HPP_

#include "tribol/geom/LinearEdgeGeometry.hpp"
#include "tribol/integ/AxisymmetricIntegrationMeasure.hpp"
#include "tribol/integ/QuadratureCommon.hpp"

namespace tribol {

/**
 * @brief Project two edges' contact interval onto a common line and map points back along its normal.
 *
 * Integration coordinates measure physical distance along a unit tangent. Reference weights therefore already
 * include the physical line measure. No element Jacobian is applied during reverse mapping. Axisymmetric integration
 * additionally scales each weight by angular extent and current radius on the common line; weights on the axis are
 * zero.
 */
struct CommonPlaneEdgeMapping {
  using Geometry1 = LinearEdgeGeometry;               ///< First directed edge.
  using Geometry2 = LinearEdgeGeometry;               ///< Second directed edge.
  using Point = LinearEdgeGeometry::Point;            ///< Physical point.
  using Vector = LinearEdgeGeometry::Vector;          ///< Physical displacement or unit direction.
  using IntegrationSurface = EdgeQuadratureInterval;  ///< Physical tangent-coordinate interval.

  /** @brief Geometry of the common line, local to the current element pair. */
  struct CommonPlaneLine {
    Point origin;    ///< Average of the two edge midpoints.
    Vector normal;   ///< Unit direction of normal2 minus normal1.
    Vector tangent;  ///< Unit direction along the integration line.
  };

  AxisymmetricIntegrationMeasure integration_measure{};  ///< Optional radius and angular scaling of physical weights.

  /** @brief Check an entire edge against the configured radial domain.
   * @tparam Geometry Linear or quadratic meridional edge geometry.
   * @param geometry Current edge geometry.
   * @return Whether its radius is valid, or true when Cartesian integration is selected. */
  template <typename Geometry>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE bool validGeometry( const Geometry& geometry ) const
  {
    return integration_measure.validGeometry( geometry );
  }

  /**
   * @brief Compute the common line used for projection and contact tractions.
   * @param edge1 First current edge.
   * @param edge2 Second current edge.
   * @pre Both edges are nondegenerate and have opposing normals.
   * @return Owning origin and unit directions; no geometry is retained.
   */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE static CommonPlaneLine computeCommonPlaneLine( const Geometry1& edge1,
                                                                                         const Geometry2& edge2 )
  {
    auto normal = edge2.normal() - edge1.normal();
    normal /= std::sqrt( normal.dot( normal ) );
    const MdArray<RealT, 1> midpoint_coords{ 0.0 };
    return { Point::lerp( edge1.position( midpoint_coords.view() ), edge2.position( midpoint_coords.view() ), 0.5 ),
             normal, Vector{ normal[1], -normal[0] } };
  }

  /**
   * @brief Intersect the two edges' projections and keep the interpenetrating interval for crossing edges.
   * @param edge1 First current edge.
   * @param edge2 Second current edge.
   * @return Physical tangent bounds; invalid edges return valid=false and zero bounds. Nonopposing normals and
   * disjoint or touching intervals return valid collapsed bounds and contribute no points. Noncrossing edges retain
   * their full projected overlap, allowing the pressure law to apply a prescribed residual gap.
   */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE IntegrationSurface makeIntegrationSurface( const Geometry1& edge1,
                                                                                     const Geometry2& edge2 ) const
  {
    if ( !validEdges( edge1, edge2 ) || !validGeometry( edge1 ) || !validGeometry( edge2 ) ) {
      return { MdArray<RealT, 2>{ 0.0, 0.0 }, false };
    }
    if ( !opposingNormals( edge1, edge2 ) ) {
      return { MdArray<RealT, 2>{ 0.0, 0.0 }, true };
    }
    const auto line = computeCommonPlaneLine( edge1, edge2 );
    const MdArray<RealT, 1> endpoint_coords{ 1.0 };
    // Project vertices from each edge onto the common plane in terms of the common plane origin and unit tangent
    const RealT a0 = Vector( line.origin, edge1.origin() ).dot( line.tangent );
    const RealT a1 = Vector( line.origin, edge1.position( endpoint_coords.view() ) ).dot( line.tangent );
    const RealT b0 = Vector( line.origin, edge2.origin() ).dot( line.tangent );
    const RealT b1 = Vector( line.origin, edge2.position( endpoint_coords.view() ) ).dot( line.tangent );
    // With opposing normals, the tangent follows edge1 and opposes edge2, so a0 < a1 and b1 < b0.
    RealT lower = a0 > b1 ? a0 : b1;
    RealT upper = a1 < b0 ? a1 : b0;
    if ( upper <= lower ) {
      return { MdArray<RealT, 2>{ lower, lower }, true };
    }

    // The gap is affine along straight edges. Opposite endpoint signs locate an intersection inside both edges.
    // Clip at the geometric zero gap before applying any residual-gap offset in the pressure calculation.
    // 1. Project lower and upper points back to geom1 and geom2
    const MdArray<RealT, 2> geom1_parametric_bounds{ 2.0 * ( lower - a0 ) / ( a1 - a0 ) - 1.0,
                                                     2.0 * ( upper - a0 ) / ( a1 - a0 ) - 1.0 };
    const MdArray<RealT, 2> geom2_parametric_bounds{ 2.0 * ( lower - b0 ) / ( b1 - b0 ) - 1.0,
                                                     2.0 * ( upper - b0 ) / ( b1 - b0 ) - 1.0 };
    const auto point1_lower = edge1.position( { &geom1_parametric_bounds[0], 1 } );
    const auto point2_lower = edge2.position( { &geom2_parametric_bounds[0], 1 } );
    const auto point1_upper = edge1.position( { &geom1_parametric_bounds[1], 1 } );
    const auto point2_upper = edge2.position( { &geom2_parametric_bounds[1], 1 } );
    // 2. Compute gap at the lower and upper points
    const RealT lower_gap = Vector( point2_lower, point1_lower ).dot( line.normal );
    const RealT upper_gap = Vector( point2_upper, point1_upper ).dot( line.normal );
    // 3. If the gap sign changes, compute the intersection and update upper/lower as appropriate
    if ( lower_gap < 0.0 && upper_gap > 0.0 ) {
      upper = lower + ( upper - lower ) * lower_gap / ( lower_gap - upper_gap );
    } else if ( lower_gap > 0.0 && upper_gap < 0.0 ) {
      lower = lower + ( upper - lower ) * lower_gap / ( lower_gap - upper_gap );
    }
    if ( integration_measure.enabled &&
         ( !integration_measure.validRadius( integration_measure.radius( line.origin + lower * line.tangent ) ) ||
           !integration_measure.validRadius( integration_measure.radius( line.origin + upper * line.tangent ) ) ) ) {
      return { MdArray<RealT, 2>{ 0.0, 0.0 }, false };
    }
    return { MdArray<RealT, 2>{ lower, upper }, true };
  }

  /**
   * @brief Project common-line quadrature points onto both edges.
   *
   * The common line is parameterized by physical distance along its unit tangent. The input weights therefore already
   * include the physical line measure, so this mapping copies them without applying either edge's Jacobian.
   * @tparam Capacity Point capacity of the returned rule.
   * @param edge1 First current edge.
   * @param edge2 Second current edge.
   * @param reference Physical tangent coordinates and line weights.
   * @return Parametric coordinates, physical line weights, and the common-line normal at every point, with Success and
   * the initialized count; nonopposing normals give zero points. InvalidGeometry returns zero points, and
   * InsufficientCapacity reports the full required count. Either failure returns no initialized points.
   */
  template <IndexT Capacity>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE PairQuadratureRule<1, 1, Capacity> mapToElements(
      const Geometry1& edge1, const Geometry2& edge2, IntegrationSurfaceRuleView<1> reference ) const
  {
    PairQuadratureRule<1, 1, Capacity> output{};
    if ( !validEdges( edge1, edge2 ) || !validGeometry( edge1 ) || !validGeometry( edge2 ) ) {
      output.metadata = { QuadratureStatus::InvalidGeometry, 0 };
      return output;
    }
    if ( !opposingNormals( edge1, edge2 ) ) {
      output.metadata = { QuadratureStatus::Success, 0 };
      return output;
    }
    const auto num_points = reference.numberOfPoints();
    if ( Capacity < num_points ) {
      output.metadata = { QuadratureStatus::InsufficientCapacity, num_points };
      return output;
    }
    if ( num_points == 0 ) {
      output.metadata = { QuadratureStatus::Success, 0 };
      return output;
    }
    const auto line = computeCommonPlaneLine( edge1, edge2 );
    if ( integration_measure.enabled ) {
      // Reject the complete rule before writing paired coordinates or physical weights.
      for ( IndexT q = 0; q < num_points; ++q ) {
        const auto point = line.origin + reference.coords( q, 0 ) * line.tangent;
        if ( !integration_measure.validRadius( integration_measure.radius( point ) ) ) {
          output.metadata = { QuadratureStatus::InvalidGeometry, 0 };
          return output;
        }
      }
    }
    const RealT determinant1 = Vector::cross_product( edge1.direction(), line.normal )[2];
    const RealT determinant2 = Vector::cross_product( edge2.direction(), line.normal )[2];
    for ( IndexT q = 0; q < num_points; ++q ) {
      const auto point = line.origin + reference.coords( q, 0 ) * line.tangent;
      output.geom1_parametric_coords( q, 0 ) =
          2.0 * Vector::cross_product( Vector( edge1.origin(), point ), line.normal )[2] / determinant1 - 1.0;
      output.geom2_parametric_coords( q, 0 ) =
          2.0 * Vector::cross_product( Vector( edge2.origin(), point ), line.normal )[2] / determinant2 - 1.0;
      const RealT radius = integration_measure.enabled ? integration_measure.radius( point ) : 0.0;
      output.weights[q] = reference.weights[q] * integration_measure.factor( radius );
      for ( IndexT component = 0; component < LinearEdgeGeometry::spatial_dim; ++component ) {
        output.integration_surface_normals( q, component ) = line.normal[component];
      }
    }
    output.metadata = { QuadratureStatus::Success, num_points };
    return output;
  }

 private:
  static constexpr RealT minimum_edge_length_ =
      1.0e-14;  ///< Shortest accepted edge, matching projected-edge quadrature.

  /**
   * @brief Check lengths before any unit normal is calculated.
   * @param edge1 First current edge.
   * @param edge2 Second current edge.
   * @return Whether both squared lengths are finite and at least the squared minimum length.
   */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE static bool validEdges( const Geometry1& edge1, const Geometry2& edge2 )
  {
    const RealT minimum_squared = minimum_edge_length_ * minimum_edge_length_;
    return std::isfinite( edge1.squaredLength() ) && std::isfinite( edge2.squaredLength() ) &&
           edge1.squaredLength() >= minimum_squared && edge2.squaredLength() >= minimum_squared;
  }

  /**
   * @brief Check opposing orientation without normalizing either edge.
   * @param edge1 First current edge.
   * @param edge2 Second current edge.
   * @return True when the edge normals have a negative dot product.
   */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE static bool opposingNormals( const Geometry1& edge1, const Geometry2& edge2 )
  {
    return edge1.direction().dot( edge2.direction() ) < 0.0;
  }
};

}  // namespace tribol
#endif
