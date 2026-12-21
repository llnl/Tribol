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

/** @brief Validation outcome for an integration-measure geometry check, ordered by severity. */
enum class MeasureCheckStatus
{
  Valid,           ///< Geometry lies inside the measure's valid domain.
  NegativeRadius,  ///< Geometry contains a finite negative radius; usable with a host warning.
  Invalid          ///< Nonfinite coordinate or scaling value.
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
      { Measure::depends_on_position } -> std::convertible_to<bool>;
      { measure.checkGeometry( geometry ) } -> std::same_as<MeasureCheckStatus>;
      { measure.factor( point ) } -> std::same_as<RealT>;
    };

/**
 * @brief Euclidean integration measure with unit scaling factor m(x) = 1.
 *
 * Applies no position-dependent scaling or domain restrictions. Used for 2D unit-depth Cartesian contact and all 3D
 * surface contact.
 */
struct CartesianIntegrationMeasure {
  static constexpr bool depends_on_position = false;  ///< Weight factor is constant unity, independent of position.

  /** @brief Validate an entire surface element geometry. @tparam Geometry Surface element geometry type.
   * @return Always MeasureCheckStatus::Valid. */
  template <typename Geometry>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE constexpr MeasureCheckStatus checkGeometry(
      const Geometry& TRIBOL_UNUSED_PARAM( geometry ) ) const
  {
    return MeasureCheckStatus::Valid;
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
 * the same angular normalization. Settings are validated at construction so every constructed instance is valid.
 * Nonfinite radii or scaling return MeasureCheckStatus::Invalid; finite negative radii return
 * MeasureCheckStatus::NegativeRadius without clamping or reflection.
 */
class AxisymmetricIntegrationMeasure {
 public:
  static constexpr bool depends_on_position = true;  ///< Weight factor depends on current integration-surface radius.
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
   * @return Invalid for nonfinite coordinates/scaling; NegativeRadius if any point on the edge lies at finite negative
   * radius; otherwise Valid. */
  template <typename Geometry>
    requires( Geometry::spatial_dim == 2 )
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE MeasureCheckStatus checkGeometry( const Geometry& geometry ) const
  {
    const MdArray<RealT, 1> lower{ -1.0 };
    const MdArray<RealT, 1> upper{ 1.0 };
    auto status = maxStatus( checkRadius( radius( geometry.position( lower.view() ) ) ),
                             checkRadius( radius( geometry.position( upper.view() ) ) ) );
    if ( status == MeasureCheckStatus::Invalid ) {
      return status;
    }
    if constexpr ( requires { geometry.monomialCoefficients(); } ) {
      const auto coefficients = geometry.monomialCoefficients();
      const RealT linear = radius( coefficients.linear );
      const RealT quadratic = radius( coefficients.quadratic );
      const RealT constant = radius( coefficients.constant );
      if ( !std::isfinite( linear ) || !std::isfinite( quadratic ) ) {
        return MeasureCheckStatus::Invalid;
      }
      status = maxStatus( status, checkRadius( constant ) );
      if ( status == MeasureCheckStatus::Invalid ) {
        return status;
      }
      // A convex quadratic can dip below the axis between nonnegative finite-element nodes.
      if ( quadratic > 0.0 && std::abs( linear ) < 2.0 * quadratic ) {
        const MdArray<RealT, 1> minimum{ -0.5 * linear / quadratic };
        status = maxStatus( status, checkRadius( radius( geometry.position( minimum.view() ) ) ) );
      }
    }
    return status;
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

  /** @brief Compare fixed axisymmetric measure settings. @param other Settings to compare with this measure.
   * @return Whether all settings match. */
  TRIBOL_HOST_DEVICE bool operator==( const AxisymmetricIntegrationMeasure& other ) const
  {
    return radial_component_ == other.radial_component_ && angular_measure_ == other.angular_measure_;
  }

 private:
  /** @brief Check one finite radius value and its angular scaling. @param r Radial coordinate. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE MeasureCheckStatus checkRadius( RealT r ) const
  {
    if ( !std::isfinite( r ) || !std::isfinite( angular_measure_ * r ) ) {
      return MeasureCheckStatus::Invalid;
    }
    return r < 0.0 ? MeasureCheckStatus::NegativeRadius : MeasureCheckStatus::Valid;
  }

  /** @brief Combine two check outcomes by severity. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE static MeasureCheckStatus maxStatus( MeasureCheckStatus a,
                                                                               MeasureCheckStatus b )
  {
    return static_cast<int>( a ) >= static_cast<int>( b ) ? a : b;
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
