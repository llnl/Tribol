// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/** @file @brief Combine local bulk and normal penalty frequencies on active Common Plane pairs. */
#ifndef SRC_TRIBOL_PHYSICS_CONTACTCFL_HPP_
#define SRC_TRIBOL_PHYSICS_CONTACTCFL_HPP_

#include "tribol/common/Parameters.hpp"
#include "tribol/common/ArrayTypes.hpp"
#include "tribol/common/Atomics.hpp"
#include "axom/core/NumericLimits.hpp"
#include <cmath>

namespace tribol::detail {

/** @brief Non-owning views used only during force evaluation. An empty maximum disables voting. */
struct ContactCflVote {
  ArrayViewT<const ContactCflElement> mesh1;  ///< Data in mesh1 surface element order.
  ArrayViewT<const ContactCflElement> mesh2;  ///< Data in mesh2 surface element order.
  ArrayViewT<RealT> maximum;  ///< Largest squared frequency on this rank, or infinity for invalid active data.

  /** @brief Include this pair once, regardless of how many quadrature points are active.
   * @param i Surface element on mesh1.
   * @param j Surface element on mesh2.
   * @param penalty Effective normal stiffness per unit area used for the force.
   */
  TRIBOL_HOST_DEVICE void add( IndexT i, IndexT j, RealT penalty ) const
  {
    if ( maximum.empty() ) {
      return;
    }
    if ( i >= mesh1.size() || j >= mesh2.size() ) {
      tribol::atomicMax( &maximum[0], axom::numeric_limits<RealT>::infinity() );
      return;
    }
    const auto a = mesh1[i];
    const auto b = mesh2[j];
    const RealT contact = penalty * ( a.inverse_mass_per_area + b.inverse_mass_per_area );
    const RealT combined = contact + axom::utilities::max( a.bulk_frequency_squared, b.bulk_frequency_squared );
    if ( !( penalty > 0.0 && a.inverse_mass_per_area >= 0.0 && b.inverse_mass_per_area >= 0.0 &&
            a.bulk_frequency_squared >= 0.0 && b.bulk_frequency_squared >= 0.0 && std::isfinite( combined ) ) ) {
      tribol::atomicMax( &maximum[0], axom::numeric_limits<RealT>::infinity() );
    } else if ( contact > 0.0 ) {
      tribol::atomicMax( &maximum[0], combined );
    }
  }
};

}  // namespace tribol::detail
#endif
