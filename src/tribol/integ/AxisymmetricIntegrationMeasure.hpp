// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Optional surface-of-revolution measure for contact in a two-dimensional meridional plane.
 */
#ifndef SRC_TRIBOL_INTEG_AXISYMMETRICINTEGRATIONMEASURE_HPP_
#define SRC_TRIBOL_INTEG_AXISYMMETRICINTEGRATIONMEASURE_HPP_

#include <cmath>
#include <numbers>

#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/Enzyme.hpp"
#include "tribol/common/MdArray.hpp"

namespace tribol {

/** @brief Multiply meridional line measure by radius and the represented angular extent.
 *
 * Current spatial coordinates supply radius; the symmetry axis is at zero in radial_component. The default disabled
 * measure preserves Cartesian line integration. An enabled measure uses angular_measure * r * ds, with angular_measure
 * equal to 1 for per-radian quantities or full_revolution for a full surface of revolution. Bulk mass and residuals
 * must use the same normalization. Negative radii are invalid geometry; they are never clamped or reflected.
 */
struct AxisymmetricIntegrationMeasure {
  static constexpr RealT full_revolution = 2.0 * std::numbers::pi_v<RealT>;  ///< Angular extent of a full revolution.
  bool enabled = false;      ///< Whether to replace Cartesian line measure with revolved surface measure.
  int radial_component = 0;  ///< Radius component of the two-dimensional current spatial coordinates.
  RealT angular_measure = full_revolution;  ///< Positive finite angular extent, in radians.

  /** @brief Check enabled configuration without accessing geometry. @return Whether the settings are supported. */
  TRIBOL_HOST_DEVICE bool isValid() const
  {
    return !enabled || ( ( radial_component == 0 || radial_component == 1 ) && std::isfinite( angular_measure ) &&
                         angular_measure > 0.0 );
  }

  /** @brief Read radius using fixed component offsets suitable for coordinate differentiation.
   * @tparam Point Two-component spatial point or vector.
   * @param point Current point or geometry coefficient in the meridional plane.
   * @return Component 0 or 1 selected by the configured radial direction. */
  template <typename Point>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT radius( const Point& point ) const
  {
    return radial_component == 0 ? point[0] : point[1];
  }

  /** @brief Check one current integration radius. @param radius Radius on the integration surface.
   * @return Whether the enabled measure has a finite nonnegative radius and finite angular scaling. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE bool validRadius( RealT radius ) const
  {
    return !enabled || ( std::isfinite( radius ) && radius >= 0.0 && std::isfinite( angular_measure * radius ) );
  }

  /** @brief Scale line measure at a valid current radius. @param radius Radius on the integration surface.
   * @return One when disabled, otherwise angular_measure times radius. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE RealT factor( RealT radius ) const
  {
    return enabled ? angular_measure * radius : 1.0;
  }

  /** @brief Check radius over an entire linear or quadratic edge, including an interior quadratic minimum.
   * @tparam Geometry Edge geometry providing position() and optionally monomialCoefficients().
   * @param geometry Current meridional edge geometry.
   * @return Whether the entire edge lies at finite nonnegative radius under a valid configuration. */
  template <typename Geometry>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE bool validGeometry( const Geometry& geometry ) const
  {
    if ( !enabled ) {
      return true;
    }
    if ( !isValid() ) {
      return false;
    }
    const MdArray<RealT, 1> lower{ -1.0 };
    const MdArray<RealT, 1> upper{ 1.0 };
    if ( !validRadius( radius( geometry.position( lower.view() ) ) ) ||
         !validRadius( radius( geometry.position( upper.view() ) ) ) ) {
      return false;
    }
    if constexpr ( requires { geometry.monomialCoefficients(); } ) {
      const auto coefficients = geometry.monomialCoefficients();
      const RealT linear = radius( coefficients.linear );
      const RealT quadratic = radius( coefficients.quadratic );
      if ( !std::isfinite( linear ) || !std::isfinite( quadratic ) ||
           !validRadius( radius( coefficients.constant ) ) ) {
        return false;
      }
      // A convex quadratic can dip below the axis between nonnegative finite-element nodes.
      if ( quadratic > 0.0 && std::abs( linear ) < 2.0 * quadratic ) {
        const MdArray<RealT, 1> minimum{ -0.5 * linear / quadratic };
        return validRadius( radius( geometry.position( minimum.view() ) ) );
      }
    }
    return true;
  }

  /** @brief Compare fixed integration settings. @param other Settings to compare with this measure.
   * @return Whether all settings match. */
  TRIBOL_HOST_DEVICE bool operator==( const AxisymmetricIntegrationMeasure& other ) const
  {
    return enabled == other.enabled && radial_component == other.radial_component &&
           angular_measure == other.angular_measure;
  }
};

}  // namespace tribol

#endif  // SRC_TRIBOL_INTEG_AXISYMMETRICINTEGRATIONMEASURE_HPP_
