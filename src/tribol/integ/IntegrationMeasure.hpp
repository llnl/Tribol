// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Integration-measure concept and Cartesian and axisymmetric measure implementations.
 */
#ifndef SRC_TRIBOL_INTEG_INTEGRATIONMEASURE_HPP_
#define SRC_TRIBOL_INTEG_INTEGRATIONMEASURE_HPP_

#include <cassert>
#include <cmath>
#include <concepts>
#include <numbers>

#include "axom/slic/interface/slic.hpp"
#include "axom/slic/interface/slic_macros.hpp"
#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/Enzyme.hpp"
#include "tribol/common/MdArray.hpp"
#include "tribol/common/Parameters.hpp"
#include "tribol/integ/QuadratureCommon.hpp"

namespace tribol {

/** @brief Outcome of validating an element geometry against an integration measure. */
struct MeasureCheckResult {
  bool valid = true;  ///< False when a coordinate or measure scaling value is nonfinite.
  QuadratureWarning warning = QuadratureWarning::None;  ///< Nonfatal warning recorded for valid geometry.
};

/**
 * @brief Requires a coordinate-system integration measure that can validate an element geometry and compute the scalar
 * weight multiplier m(x) at a physical integration point.
 * @tparam Measure Integration measure type.
 * @tparam Geometry Surface element geometry type providing Point and position().
 */
template <typename Measure, typename Geometry>
concept CompatibleIntegrationMeasure =
    requires( const Measure& measure, const Geometry& geometry, const typename Geometry::Point& point ) {
      { measure.checkGeometry( geometry ) } -> std::same_as<MeasureCheckResult>;
      { measure.factor( point ) } -> std::same_as<RealT>;
    };

/**
 * @brief Euclidean integration measure with unit scaling factor m(x) = 1.
 *
 * Applies no position-dependent scaling or domain restrictions. Used for 2D unit-depth Cartesian contact and all 3D
 * surface contact.
 */
struct CartesianIntegrationMeasure {
  /** @brief Validate an entire surface element geometry. @tparam Geometry Surface element geometry type.
   * @return Always `{true, QuadratureWarning::None}`. */
  template <typename Geometry>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr MeasureCheckResult checkGeometry(
      const Geometry& TRIBOL_UNUSED_PARAM( geometry ) ) const
  {
    return {};
  }

  /** @brief Return the unit measure factor. @tparam Point Physical point type. @return 1.0. */
  template <typename Point>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr RealT factor( const Point& TRIBOL_UNUSED_PARAM( point ) ) const
  {
    return 1.0;
  }

  /** @brief Record unit measure factors while leaving Euclidean quadrature weights unchanged.
   * @tparam Rule Pair quadrature rule type.
   * @tparam Mapping Element-pair mapping type.
   * @tparam Geometry1 First element geometry type.
   * @tparam Geometry2 Second element geometry type.
   * @param rule Generated pair quadrature rule receiving unit measure factors.
   * @param mapping Element-pair mapping, unused because the factor is constant.
   * @param geometry1 First element geometry, unused.
   * @param geometry2 Second element geometry, unused. */
  template <typename Rule, typename Mapping, typename Geometry1, typename Geometry2>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr void applyMeasure(
      Rule& rule, const Mapping& TRIBOL_UNUSED_PARAM( mapping ), const Geometry1& TRIBOL_UNUSED_PARAM( geometry1 ),
      const Geometry2& TRIBOL_UNUSED_PARAM( geometry2 ) ) const
  {
    for ( IndexT q = 0; q < rule.metadata.num_required_points; ++q ) {
      rule.measure_factors[q] = 1.0;
    }
  }

  /** @brief Compare two Cartesian measures. @return Always true. */
  TRIBOL_DEFAULT_HOST_DEVICE constexpr bool operator==( const CartesianIntegrationMeasure& ) const = default;
};

/**
 * @brief Surface-of-revolution integration measure m(x) = angular_measure * r(x) in a two-dimensional meridional plane.
 *
 * Current spatial coordinates supply radius; the symmetry axis is at zero in radial_component. Use angular_measure
 * equal to 1 for per-radian quantities or full_revolution for a full 2*pi revolution. Bulk mass and residuals must use
 * the same angular normalization. Settings are validated at construction so every constructed instance is valid.
 * Nonfinite radii or scaling return `valid = false`; finite negative radii return `valid = true` with
 * `QuadratureWarning::NegativeRadius` without clamping or reflection.
 */
class AxisymmetricIntegrationMeasure {
 public:
  static constexpr RealT full_revolution = 2.0 * std::numbers::pi_v<RealT>;  ///< Angular extent of a full revolution.

  /** @brief Construct a validated axisymmetric integration measure.
   * @param radial_component Coordinate component supplying radius (`RadialComponent::X` or `RadialComponent::Y`).
   * @param angular_measure Positive finite angular extent, in radians.
   * @note Reports a SLIC error on the host (or asserts on device) if radial_component is invalid or angular_measure is
   * nonpositive or nonfinite. */
  TRIBOL_HOST_DEVICE explicit AxisymmetricIntegrationMeasure( RadialComponent radial_component = RadialComponent::X,
                                                              RealT angular_measure = full_revolution )
      : radial_component_( radial_component ), angular_measure_( angular_measure )
  {
#if !defined( __CUDA_ARCH__ ) && !defined( __HIP_DEVICE_COMPILE__ )
    SLIC_ERROR_IF(
        !AxisymmetricIntegrationOptions::isValidSettings( radial_component_, angular_measure_ ),
        "AxisymmetricIntegrationMeasure requires RadialComponent::X or Y and a positive finite angular measure." );
#else
    assert( AxisymmetricIntegrationOptions::isValidSettings( radial_component_, angular_measure_ ) );
#endif
  }

  /** @brief Return the coordinate component supplying radius. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RadialComponent radialComponent() const { return radial_component_; }

  /** @brief Return the positive finite angular extent in radians. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT angularMeasure() const { return angular_measure_; }

  /** @brief Check radius over an entire linear or quadratic edge, including an interior quadratic minimum.
   * @tparam Geometry Two-dimensional edge geometry providing position() and optionally monomialCoefficients().
   * @param geometry Current meridional edge geometry.
   * @return `valid = false` for nonfinite coordinates/scaling; otherwise `valid = true` with
   * `QuadratureWarning::NegativeRadius` if any point on the edge lies at finite negative radius. */
  template <typename Geometry>
    requires( Geometry::spatial_dim == 2 )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE MeasureCheckResult checkGeometry( const Geometry& geometry ) const
  {
    const MdArray<RealT, 1> lower{ -1.0 };
    const MdArray<RealT, 1> upper{ 1.0 };
    auto result = combineChecks( checkRadius( radius( geometry.position( lower.view() ) ) ),
                                 checkRadius( radius( geometry.position( upper.view() ) ) ) );
    if ( !result.valid ) {
      return result;
    }
    if constexpr ( requires { geometry.monomialCoefficients(); } ) {
      const auto coefficients = geometry.monomialCoefficients();
      const RealT linear = radius( coefficients.linear );
      const RealT quadratic = radius( coefficients.quadratic );
      const RealT constant = radius( coefficients.constant );
      if ( !std::isfinite( linear ) || !std::isfinite( quadratic ) ) {
        return { false, QuadratureWarning::None };
      }
      result = combineChecks( result, checkRadius( constant ) );
      if ( !result.valid ) {
        return result;
      }
      // A convex quadratic can dip below the axis between nonnegative finite-element nodes.
      if ( quadratic > 0.0 && std::abs( linear ) < 2.0 * quadratic ) {
        const MdArray<RealT, 1> minimum{ -0.5 * linear / quadratic };
        result = combineChecks( result, checkRadius( radius( geometry.position( minimum.view() ) ) ) );
      }
    }
    return result;
  }

  /** @brief Compute the revolved measure factor angular_measure * r at a current integration point.
   * @tparam Point Two-dimensional physical point type.
   * @param point Current point on the integration surface.
   * @return angular_measure multiplied by the radial coordinate of point. */
  template <typename Point>
    requires( Point::DIMENSION == 2 )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT factor( const Point& point ) const
  {
    return angular_measure_ * radius( point );
  }

  /** @brief Record `angular_measure * r(x)` at each paired integration-surface point and multiply its weight by it.
   * @tparam Rule Pair quadrature rule type.
   * @tparam Mapping Element-pair mapping providing integrationSurfacePoint().
   * @tparam Geometry1 First two-dimensional element geometry type.
   * @tparam Geometry2 Second two-dimensional element geometry type.
   * @param rule Generated pair quadrature rule receiving measure factors and scaled weights.
   * @param mapping Element-pair mapping used to locate each physical integration point.
   * @param geometry1 First current element geometry.
   * @param geometry2 Second current element geometry. */
  template <typename Rule, typename Mapping, typename Geometry1, typename Geometry2>
    requires( Geometry1::spatial_dim == 2 && Geometry2::spatial_dim == 2 &&
              requires( const Mapping& mapping, const Geometry1& geometry1, const Geometry2& geometry2,
                        MdSpan<const RealT, Geometry1::parametric_dim> parametric_coords1,
                        MdSpan<const RealT, Geometry2::parametric_dim> parametric_coords2 ) {
                {
                  mapping.integrationSurfacePoint( geometry1, geometry2, parametric_coords1, parametric_coords2 )
                } -> std::same_as<typename Geometry1::Point>;
              } )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE void applyMeasure( Rule& rule, const Mapping& mapping,
                                                             const Geometry1& geometry1,
                                                             const Geometry2& geometry2 ) const
  {
    applyMeasureFrom<0>( rule, mapping, geometry1, geometry2 );
  }

  /** @brief Compare fixed axisymmetric measure settings. @param other Settings to compare with this measure.
   * @return Whether all settings match. */
  TRIBOL_HOST_DEVICE bool operator==( const AxisymmetricIntegrationMeasure& other ) const
  {
    return radial_component_ == other.radial_component_ && angular_measure_ == other.angular_measure_;
  }

 private:
  /** @brief Record measure factors and scale weights using compile-time point indices.
   * Enzyme can allocate heap storage for intermediate values when differentiating a loop with a runtime point count.
   * Expanding the fixed-capacity rule at compile time avoids that loop while skipping uninitialized points.
   * @tparam PointIndex First quadrature point to scale.
   * @tparam Rule Pair quadrature rule type.
   * @tparam Mapping Element-pair mapping type.
   * @tparam Geometry1 First element geometry type.
   * @tparam Geometry2 Second element geometry type.
   * @param rule Generated pair quadrature rule receiving measure factors and scaled weights.
   * @param mapping Element-pair mapping used to locate each physical integration point.
   * @param geometry1 First current element geometry.
   * @param geometry2 Second current element geometry. */
  template <IndexT PointIndex, typename Rule, typename Mapping, typename Geometry1, typename Geometry2>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE void applyMeasureFrom( Rule& rule, const Mapping& mapping,
                                                                 const Geometry1& geometry1,
                                                                 const Geometry2& geometry2 ) const
  {
    if constexpr ( PointIndex < decltype( rule.weights )::size() ) {
      if ( PointIndex >= rule.metadata.num_required_points ) {
        return;
      }
      const MdSpan<const RealT, Geometry1::parametric_dim> parametric_coords1{
          &rule.geom1_parametric_coords( PointIndex, 0 ), Geometry1::parametric_dim };
      const MdSpan<const RealT, Geometry2::parametric_dim> parametric_coords2{
          &rule.geom2_parametric_coords( PointIndex, 0 ), Geometry2::parametric_dim };
      const auto point =
          mapping.integrationSurfacePoint( geometry1, geometry2, parametric_coords1, parametric_coords2 );
      rule.measure_factors[PointIndex] = factor( point );
      rule.weights[PointIndex] *= rule.measure_factors[PointIndex];
      applyMeasureFrom<PointIndex + 1>( rule, mapping, geometry1, geometry2 );
    }
  }

  /** @brief Check one finite radius value and its angular scaling. @param r Radial coordinate. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE MeasureCheckResult checkRadius( RealT r ) const
  {
    if ( !std::isfinite( r ) || !std::isfinite( angular_measure_ * r ) ) {
      return { false, QuadratureWarning::None };
    }
    return { true, r < 0.0 ? QuadratureWarning::NegativeRadius : QuadratureWarning::None };
  }

  /** @brief Combine two geometry check results, keeping any failure or higher-severity warning. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE static MeasureCheckResult combineChecks( MeasureCheckResult a,
                                                                                   MeasureCheckResult b )
  {
    return { a.valid && b.valid, detail::maxQuadratureWarning( a.warning, b.warning ) };
  }

  /** @brief Return the radial coordinate of a 2D point or geometry coefficient.
   * @tparam Point Two-component spatial point or vector.
   * @param point Current point or geometry coefficient in the meridional plane.
   * @return `point[0]` for `RadialComponent::X` or `point[1]` for `RadialComponent::Y`.
   * @note Uses constant indices (`0` and `1`) instead of `point[static_cast<int>(radial_component_)]` so compilers can
   * keep the 2D point in registers rather than spilling it to stack memory, which also keeps Enzyme differentiation
   * simple. */
  template <typename Point>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT radius( const Point& point ) const
  {
    return radial_component_ == RadialComponent::X ? point[0] : point[1];
  }

  RadialComponent radial_component_;  ///< Radius component of the two-dimensional current spatial coordinates.
  RealT angular_measure_;             ///< Positive finite angular extent, in radians.
};

}  // namespace tribol

#endif  // SRC_TRIBOL_INTEG_INTEGRATIONMEASURE_HPP_
