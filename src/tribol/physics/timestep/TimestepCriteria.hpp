// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Data structures, field validation helpers, and pure-math timestep criteria for contact methods.
 */
#ifndef SRC_TRIBOL_PHYSICS_TIMESTEP_TIMESTEPCRITERIA_HPP_
#define SRC_TRIBOL_PHYSICS_TIMESTEP_TIMESTEPCRITERIA_HPP_

#include <cmath>

#include "axom/core/NumericLimits.hpp"
#include "axom/core/utilities/Utilities.hpp"
#include "axom/primal/geometry/Point.hpp"
#include "axom/primal/geometry/Vector.hpp"
#include "tribol/common/ArrayTypes.hpp"
#include "tribol/common/Atomics.hpp"
#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/Parameters.hpp"
#include "tribol/mesh/MeshData.hpp"
#include "tribol/utils/Math.hpp"

namespace tribol {

/**
 * @brief Configuration passed by value into timestep criteria on host or device.
 */
struct TimestepSettings {
  TimestepCriteria active_criteria{};                 ///< Active timestep criteria selected at runtime.
  RealT penetration_fraction{ 0.3 };                  ///< Max allowable interpenetration fraction of element thickness.
  RealT explicit_integrator_stability_factor{ 2.0 };  ///< Explicit integrator stability factor (2.0 for central diff).
  CommT communicator{ TRIBOL_COMM_WORLD };            ///< Communicator used for collective timestep reductions.
  bool use_mpi{ false };                              ///< True to perform MPI_Allreduce across communicator.
};

/**
 * @brief Point-level geometric and kinematic inputs for penetration-fraction timestep criteria.
 *
 * 2D callers leave the z-component of points, velocities, and contact_normal at 0.0.
 */
struct TimestepPointData {
  axom::primal::Point<RealT, 3> point1{};           ///< Physical point on geometry1.
  axom::primal::Point<RealT, 3> point2{};           ///< Physical point on geometry2.
  axom::primal::Vector<RealT, 3> velocity1{};       ///< Interpolated velocity at point1.
  axom::primal::Vector<RealT, 3> velocity2{};       ///< Interpolated velocity at point2.
  axom::primal::Vector<RealT, 3> contact_normal{};  ///< Unit normal for which (point1 - point2) dot normal is the gap.
  RealT thickness1{ 0.0 };                          ///< Volume element thickness associated with geometry1.
  RealT thickness2{ 0.0 };                          ///< Volume element thickness associated with geometry2.
  bool penalty_active{ false };                     ///< True if the penalty constraint is active, including zero gap.
};

/**
 * @brief Vote when current penetration exceeds penetration_fraction * min(thickness1, thickness2).
 *
 * The vote limits additional relative normal closing motion during one timestep to the allowed penetration. It does
 * not subtract the penetration already present or require the next gap to be within the threshold.
 */
struct CurrentGapTimestepCriterion {
  /**
   * @brief Evaluate the current-gap penetration criterion at one point using relative velocity along contact_normal.
   * @param point Geometric and kinematic state at the evaluation point.
   * @param settings Timestep settings supplying penetration_fraction.
   * @return Timestep allowing up to the permitted relative normal closing motion, or +infinity if there is no vote.
   */
  TRIBOL_HOST_DEVICE static RealT evaluate( const TimestepPointData& point, const TimestepSettings& settings )
  {
    const RealT inf = axom::numeric_limits<RealT>::infinity();
    if ( !point.penalty_active ) {
      return inf;
    }

    const RealT closing_speed = -( point.velocity1 - point.velocity2 ).dot( point.contact_normal );
    if ( closing_speed <= zero_div_tol ) {
      return inf;
    }

    const RealT gap = axom::primal::Vector<RealT, 3>( point.point2, point.point1 ).dot( point.contact_normal );
    const RealT max_penetration =
        settings.penetration_fraction * axom::utilities::min( point.thickness1, point.thickness2 );
    if ( -gap <= max_penetration ) {
      return inf;
    }

    const RealT dt = max_penetration / closing_speed;
    return dt > 0.0 ? dt : inf;
  }
};

/**
 * @brief Vote when the incoming timestep projects the actual gap beyond the permitted penetration.
 *
 * The incoming timestep selects whether to vote. The vote limits relative normal closing motion during one timestep
 * to penetration_fraction * min(thickness1, thickness2); it does not subtract the current gap or cap the vote at the
 * incoming timestep. The returned vote therefore does not necessarily keep the projected gap within the threshold.
 */
struct VelocityProjectionTimestepCriterion {
  /**
   * @brief Evaluate the velocity-projection criterion at one point using relative velocity along contact_normal.
   * @param point Geometric and kinematic state at the evaluation point.
   * @param settings Timestep settings supplying penetration_fraction.
   * @param current_dt Incoming simulation timestep used to test the projected gap (<= 0 disables this criterion).
   * @return Timestep allowing up to the permitted relative normal closing motion, or +infinity if there is no vote.
   */
  TRIBOL_HOST_DEVICE static RealT evaluate( const TimestepPointData& point, const TimestepSettings& settings,
                                            RealT current_dt )
  {
    const RealT inf = axom::numeric_limits<RealT>::infinity();
    if ( current_dt <= 0.0 ) {
      return inf;
    }

    const RealT closing_speed = -( point.velocity1 - point.velocity2 ).dot( point.contact_normal );
    if ( closing_speed <= zero_div_tol ) {
      return inf;
    }

    const RealT gap = axom::primal::Vector<RealT, 3>( point.point2, point.point1 ).dot( point.contact_normal );
    const RealT projected_gap = gap - current_dt * closing_speed;
    const RealT max_penetration =
        settings.penetration_fraction * axom::utilities::min( point.thickness1, point.thickness2 );
    if ( -projected_gap <= max_penetration ) {
      return inf;
    }

    const RealT dt = max_penetration / closing_speed;
    return dt > 0.0 ? dt : inf;
  }
};

/** @brief Estimate the undamped timestep on one active pair with frozen overlap geometry. */
struct ContactCflTimestepCriterion {
  /** @brief Combine squared frequencies locally before reducing the timestep across the interface.
   * @param a Trace coefficient and adjacent bulk frequency squared on mesh1.
   * @param b Corresponding data on mesh2.
   * @param penalty Effective normal penalty per unit area used for the contact force.
   * @param settings Supplies the explicit integrator stability coefficient.
   * @return Positive timestep, infinity for two rigid sides, or zero on invalid data or arithmetic failure.
   */
  TRIBOL_HOST_DEVICE static RealT evaluate( ContactCflElement a, ContactCflElement b, RealT penalty,
                                            const TimestepSettings& settings )
  {
    if ( !( penalty > 0.0 && std::isfinite( penalty ) && a.inverse_mass_per_area >= 0.0 &&
            b.inverse_mass_per_area >= 0.0 && a.bulk_frequency_squared >= 0.0 && b.bulk_frequency_squared >= 0.0 &&
            std::isfinite( a.bulk_frequency_squared ) && std::isfinite( b.bulk_frequency_squared ) ) ) {
      return 0.0;
    }
    const RealT trace = a.inverse_mass_per_area + b.inverse_mass_per_area;
    if ( trace == 0.0 ) {
      return axom::numeric_limits<RealT>::infinity();
    }
    const RealT contact = penalty * trace;
    const RealT combined = contact + axom::utilities::max( a.bulk_frequency_squared, b.bulk_frequency_squared );
    const RealT dt = settings.explicit_integrator_stability_factor / std::sqrt( combined );
    return contact > 0.0 && dt > 0.0 && std::isfinite( dt ) ? dt : 0.0;
  }
};

}  // namespace tribol

#endif  // SRC_TRIBOL_PHYSICS_TIMESTEP_TIMESTEPCRITERIA_HPP_
