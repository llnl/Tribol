// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Polynomial-order selection and construction of configured quadrature rule generators.
 */

#ifndef SRC_TRIBOL_INTEG_QUADRATURERULEGENERATORFACTORY_HPP_
#define SRC_TRIBOL_INTEG_QUADRATURERULEGENERATORFACTORY_HPP_

#include <utility>

#include "tribol/integ/EdgeQuadratureRuleGenerator.hpp"
#include "axom/slic/interface/slic.hpp"
#include "axom/slic/interface/slic_macros.hpp"
#include "tribol/integ/PairQuadratureRuleGenerator.hpp"

namespace tribol {

inline constexpr int minimum_supported_quadrature_order = 0;  ///< Smallest accepted polynomial order.
inline constexpr int maximum_supported_quadrature_order =
    EdgeQuadratureRuleGenerator<3>::polynomial_order;  ///< Largest order supported by the available edge rules.

/**
 * @brief Create a pair quadrature rule generator with the rule generator selected by polynomial order.
 * @note Reports a SLIC error if the order is negative or unsupported by the available rules. Execution continues past
 * the error only when SLIC aborts are disabled; the nearest available rule is then used.
 * @tparam Mapping Forward and reverse mapping retained by the pair rule generator.
 * @tparam Measure Integration measure retained by the pair rule generator.
 * @tparam Create Callable accepting the composed pair rule generator by value.
 * @param order Requested nonnegative polynomial degree.
 * @param mapping Mapping object copied into the pair rule generator and used to construct the integration surface and
 * map its points to both elements.
 * @param measure Integration measure copied into the pair rule generator.
 * @param create Callback invoked once with the selected pair rule generator; no quadrature points are generated here.
 * @return Callback result.
 */
template <typename Mapping, typename Measure, typename Create>
decltype( auto ) createWithQuadratureRuleGenerator( int order, const Mapping& mapping, const Measure& measure,
                                                    Create&& create )
{
  using OnePointRuleGenerator = PairQuadratureRuleGenerator<Mapping, EdgeQuadratureRuleGenerator<1>, Measure>;
  using TwoPointRuleGenerator = PairQuadratureRuleGenerator<Mapping, EdgeQuadratureRuleGenerator<2>, Measure>;
  using ThreePointRuleGenerator = PairQuadratureRuleGenerator<Mapping, EdgeQuadratureRuleGenerator<3>, Measure>;

  // Execution continues past an unsupported-order error only when SLIC aborts are disabled; the nearest rule is used.
  SLIC_ERROR_IF( order < minimum_supported_quadrature_order, "Quadrature order must be nonnegative." );
  if ( order <= OnePointRuleGenerator::polynomial_order ) {
    return std::forward<Create>( create )( OnePointRuleGenerator{ mapping, measure } );
  }
  if ( order <= TwoPointRuleGenerator::polynomial_order ) {
    return std::forward<Create>( create )( TwoPointRuleGenerator{ mapping, measure } );
  }
  SLIC_ERROR_IF( order > maximum_supported_quadrature_order,
                 "Requested quadrature order exceeds the supported quadrature rules." );
  return std::forward<Create>( create )( ThreePointRuleGenerator{ mapping, measure } );
}

/**
 * @brief Create a Cartesian pair quadrature rule generator with the rule generator selected by polynomial order.
 * @tparam Mapping Forward and reverse mapping retained by the pair rule generator.
 * @tparam Create Callable accepting the composed pair rule generator by value.
 * @param order Requested nonnegative polynomial degree.
 * @param mapping Mapping object copied into the pair rule generator.
 * @param create Callback invoked once with the selected Cartesian pair rule generator.
 * @return Callback result.
 */
template <typename Mapping, typename Create>
decltype( auto ) createWithQuadratureRuleGenerator( int order, const Mapping& mapping, Create&& create )
{
  return createWithQuadratureRuleGenerator( order, mapping, CartesianIntegrationMeasure{},
                                            std::forward<Create>( create ) );
}

}  // namespace tribol

#endif
