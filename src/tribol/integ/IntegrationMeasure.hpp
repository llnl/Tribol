// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Integration-measure concepts and Cartesian and axisymmetric measure implementations.
 */
#ifndef SRC_TRIBOL_INTEG_INTEGRATIONMEASURE_HPP_
#define SRC_TRIBOL_INTEG_INTEGRATIONMEASURE_HPP_

#include <cmath>
#include <concepts>
#include <numbers>

#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/Enzyme.hpp"
#include "tribol/common/MdArray.hpp"
#include "tribol/integ/QuadratureCommon.hpp"

namespace tribol {

/** @brief Validation outcome for one integration-measure domain check. */
struct MeasureCheckResult {
  QuadratureWarning warning{ QuadratureWarning::None };  ///< Nonfatal domain warning, such as a finite negative radius.
  bool valid{ true };  ///< False for invalid measure configuration or nonfinite coordinates.

  /** @brief Construct a measure check result.
   * @param valid_in False for invalid measure configuration or nonfinite coordinates.
   * @param warning_in Nonfatal domain warning. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr MeasureCheckResult(
      bool valid_in = true, QuadratureWarning warning_in = QuadratureWarning::None )
      : warning( warning_in ), valid( valid_in )
  {
  }
};

/**
 * @brief Requires a coordinate-system integration measure that can validate and scale a physical point.
 * @tparam Measure Integration measure type.
 * @tparam Point Physical point type on the integration surface.
 */
template <typename Measure, typename Point>
concept IntegrationMeasureForPoint = requires( const Measure& measure, const Point& point ) {
  { Measure::depends_on_position } -> std::convertible_to<bool>;
  { measure.isValid() } -> std::same_as<bool>;
  { measure.checkPoint( point ) } -> std::same_as<MeasureCheckResult>;
  { measure.factor( point ) } -> std::same_as<RealT>;
};

/**
 * @brief Requires an integration measure that can validate an entire surface element geometry and its physical points.
 * @tparam Measure Integration measure type.
 * @tparam Geometry Surface element geometry type providing Point and position().
 */
template <typename Measure, typename Geometry>
concept IntegrationMeasureForGeometry = IntegrationMeasureForPoint<Measure, typename Geometry::Point> &&
                                        requires( const Measure& measure, const Geometry& geometry ) {
                                          { measure.checkGeometry( geometry ) } -> std::same_as<MeasureCheckResult>;
                                        };

/**
 * @brief Euclidean integration measure with unit scaling factor m(x) = 1.
 *
 * Applies no position-dependent scaling or domain restrictions. Used for 2D unit-depth Cartesian contact and all 3D
 * surface contact.
 */
struct CartesianIntegrationMeasure {
  static constexpr bool depends_on_position = false;  ///< Weight factor is constant unity, independent of position.

  /** @brief Check configuration validity. @return Always true. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr bool isValid() const { return true; }

  /** @brief Validate a physical point on the integration surface. @tparam Point Physical point type.
   * @return Always valid with no warning. */
  template <typename Point>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr MeasureCheckResult checkPoint(
      const Point& TRIBOL_UNUSED_PARAM( point ) ) const
  {
    return {};
  }

  /** @brief Validate an entire surface element geometry. @tparam Geometry Surface element geometry type.
   * @return Always valid with no warning. */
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

  /** @brief Compare two Cartesian measures. @return Always true. */
  TRIBOL_HOST_DEVICE constexpr bool operator==( const CartesianIntegrationMeasure& ) const = default;
};

/**
 * @brief Surface-of-revolution integration measure m(x) = angular_measure * r(x) in a two-dimensional meridional plane.
 *
 * Current spatial coordinates supply radius; the symmetry axis is at zero in radial_component. Use angular_measure
 * equal to 1 for per-radian quantities or full_revolution for a full 2*pi revolution. Bulk mass and residuals must use
 * the same angular normalization. Invalid settings or nonfinite radii fail validation; finite negative radii succeed
 * with QuadratureWarning::NegativeRadius without clamping or reflection.
 */
struct AxisymmetricIntegrationMeasure {
  static constexpr bool depends_on_position = true;  ///< Weight factor depends on current integration-surface radius.
  static constexpr RealT full_revolution = 2.0 * std::numbers::pi_v<RealT>;  ///< Angular extent of a full revolution.

  int radial_component = 0;  ///< Radius component of the two-dimensional current spatial coordinates (0 or 1).
  RealT angular_measure = full_revolution;  ///< Positive finite angular extent, in radians.

  /** @brief Check configuration without accessing geometry. @return Whether radial_component and angular_measure are
   * valid. */
  TRIBOL_HOST_DEVICE bool isValid() const
  {
    return ( radial_component == 0 || radial_component == 1 ) && std::isfinite( angular_measure ) &&
           angular_measure > 0.0;
  }

  /** @brief Check one current integration point. @tparam Point Two-dimensional physical point type.
   * @param point Current point on the integration surface.
   * @return Invalid for bad configuration or nonfinite radius/scaling; valid with NegativeRadius warning when r < 0. */
  template <typename Point>
    requires( Point::DIMENSION == 2 )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE MeasureCheckResult checkPoint( const Point& point ) const
  {
    if ( !isValid() ) {
      return { false, QuadratureWarning::None };
    }
    const RealT r = radius( point );
    if ( !std::isfinite( r ) || !std::isfinite( angular_measure * r ) ) {
      return { false, QuadratureWarning::None };
    }
    if ( r < 0.0 ) {
      return { true, QuadratureWarning::NegativeRadius };
    }
    return {};
  }

  /** @brief Check radius over an entire linear or quadratic edge, including an interior quadratic minimum.
   * @tparam Geometry Two-dimensional edge geometry providing position() and optionally monomialCoefficients().
   * @param geometry Current meridional edge geometry.
   * @return Invalid for bad configuration or nonfinite coordinates; valid with NegativeRadius warning if any point on
   * the edge lies at negative radius. */
  template <typename Geometry>
    requires( Geometry::spatial_dim == 2 )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE MeasureCheckResult checkGeometry( const Geometry& geometry ) const
  {
    if ( !isValid() ) {
      return { false, QuadratureWarning::None };
    }
    const MdArray<RealT, 1> lower{ -1.0 };
    const MdArray<RealT, 1> upper{ 1.0 };
    const auto lower_check = checkPoint( geometry.position( lower.view() ) );
    const auto upper_check = checkPoint( geometry.position( upper.view() ) );
    if ( !lower_check.valid || !upper_check.valid ) {
      return { false, QuadratureWarning::None };
    }
    QuadratureWarning warning =
        ( lower_check.warning != QuadratureWarning::None || upper_check.warning != QuadratureWarning::None )
            ? QuadratureWarning::NegativeRadius
            : QuadratureWarning::None;
    if constexpr ( requires { geometry.monomialCoefficients(); } ) {
      const auto coefficients = geometry.monomialCoefficients();
      const RealT linear = radius( coefficients.linear );
      const RealT quadratic = radius( coefficients.quadratic );
      const RealT constant = radius( coefficients.constant );
      if ( !std::isfinite( linear ) || !std::isfinite( quadratic ) || !std::isfinite( constant ) ||
           !std::isfinite( angular_measure * constant ) ) {
        return { false, QuadratureWarning::None };
      }
      if ( constant < 0.0 ) {
        warning = QuadratureWarning::NegativeRadius;
      }
      // A convex quadratic can dip below the axis between nonnegative finite-element nodes.
      if ( quadratic > 0.0 && std::abs( linear ) < 2.0 * quadratic ) {
        const MdArray<RealT, 1> minimum{ -0.5 * linear / quadratic };
        const auto min_check = checkPoint( geometry.position( minimum.view() ) );
        if ( !min_check.valid ) {
          return { false, QuadratureWarning::None };
        }
        if ( min_check.warning != QuadratureWarning::None ) {
          warning = QuadratureWarning::NegativeRadius;
        }
      }
    }
    return { true, warning };
  }

  /** @brief Compute the revolved measure factor angular_measure * r at a current integration point.
   * @tparam Point Two-dimensional physical point type.
   * @param point Current point on the integration surface.
   * @return angular_measure multiplied by the radial coordinate of point. */
  template <typename Point>
    requires( Point::DIMENSION == 2 )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT factor( const Point& point ) const
  {
    return angular_measure * radius( point );
  }

  /** @brief Compare fixed axisymmetric measure settings. @param other Settings to compare with this measure.
   * @return Whether all settings match. */
  TRIBOL_HOST_DEVICE bool operator==( const AxisymmetricIntegrationMeasure& other ) const
  {
    return radial_component == other.radial_component && angular_measure == other.angular_measure;
  }

 private:
  /** @brief Read radius using fixed component offsets suitable for coordinate differentiation.
   * @tparam Point Two-component spatial point or vector.
   * @param point Current point or geometry coefficient in the meridional plane.
   * @return Component 0 or 1 selected by the configured radial direction. */
  template <typename Point>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT radius( const Point& point ) const
  {
    return radial_component == 0 ? point[0] : point[1];
  }
};

}  // namespace tribol

#endif  // SRC_TRIBOL_INTEG_INTEGRATIONMEASURE_HPP_
