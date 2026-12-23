// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TRIBOL_PHYSICS_CONTACTFORMULATIONFACTORY_HPP_
#define SRC_TRIBOL_PHYSICS_CONTACTFORMULATIONFACTORY_HPP_

#include "tribol/physics/ContactFormulation.hpp"
#include "tribol/common/Parameters.hpp"
#include <memory>

namespace tribol {

// Forward declaration
class CouplingScheme;

/**
 * @brief Factory function to create a ContactFormulation based on the CouplingScheme settings.
 *
 * @param cs Pointer to the CouplingScheme
 * @return The created formulation, or nullptr if no formulation applies or a configuration error occurs.
 * @note Reports a SLIC error if a supplied formulation setting or effective penalty is invalid.
 */
std::unique_ptr<ContactFormulation> createContactFormulation( CouplingScheme* cs );

namespace detail {
/** @brief Validate a proposed integration measure and the scheme's supported geometry and timestep criteria.
 * @param cs Registered coupling scheme; no configuration is changed.
 * @param options Proposed axisymmetric integration options.
 * @return True for Cartesian integration or a supported axisymmetric configuration.
 * @note With axisymmetric integration enabled, reports a SLIC error and returns false for invalid settings,
 * unsupported methods or meshes, or a request for contact CFL without compatible registered data. */
bool validateAxisymmetricIntegration( CouplingScheme& cs, const AxisymmetricIntegrationOptions& options );

/**
 * @brief Validate the supported Common Plane formulation configuration before selecting or rebuilding it.
 * @param cs Registered coupling scheme; no configuration is changed.
 * @param compute_jacobian Whether the requested formulation will calculate df_dx.
 * @return True when the configuration is supported.
 * @note Reports a SLIC error and returns false if the method, geometry, penalty, or execution configuration is
 * unsupported, Redecomp is unavailable, or Jacobian calculation was requested without Enzyme.
 */
bool validateCommonPlaneFormulation( CouplingScheme& cs, bool compute_jacobian );
}  // namespace detail

}  // namespace tribol

#endif /* SRC_TRIBOL_PHYSICS_CONTACTFORMULATIONFACTORY_HPP_ */
