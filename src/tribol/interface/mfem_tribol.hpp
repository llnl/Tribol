// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TRIBOL_INTERFACE_MFEM_TRIBOL_HPP_
#define SRC_TRIBOL_INTERFACE_MFEM_TRIBOL_HPP_

#include "tribol/config.hpp"

#ifdef BUILD_REDECOMP

#include "mfem.hpp"
#include <span>

#include "shared/common/ExecModel.hpp"
#include "tribol/common/Parameters.hpp"
#include "tribol/common/ExecModel.hpp"

namespace tribol {

/**
 * @brief Define and register a coupling scheme over an MFEM mesh
 *
 * This function is designed to enable simple registration of a contact coupling scheme over a parallel MFEM mesh.
 * Contact surfaces are defined via a list of one or more boundary attributes, which is used to construct a single
 * contact surface mfem::ParSubMesh (a boundary submesh extracted from the volume mesh). Calling this function stores
 * the data needed to create a coupling scheme; however, the coupling scheme is not created until
 * updateMfemParallelDecomposition() is called. The meshes used in the Tribol coupling scheme are created after the
 * parallel domains are rebalanced (using the redecomp library) through the call to updateMfemParallelDecomposition().
 *
 * If the registered mesh contains a higher-order Nodes grid function, then a low-order refined (LOR) mesh is created
 * (if needed) to use Tribol's linear contact methodologies. LOR support is currently limited to methods that do not
 * require Jacobian calculations, and is still experimental. The low-order refinement factor equals the order of the
 * Nodes grid function, but can be overridden using setMfemLowOrderRefinedFactor().
 *
 * Mortar methods implemented through ContactFormulation use the first mesh as the non-mortar integration surface
 * and the second as the mortar projection surface. Legacy SINGLE_MORTAR uses the opposite surface order.
 * @note Registering COMMON_PLANE selects the legacy implementation by default. Call
 * setMfemUseCommonPlaneFormulation() with enabled=true before update() to use CommonPlaneFormulation.
 *
 * @param [in] cs_id Index to use for the coupling scheme
 * @param [in] mesh_id_1 The first ID of the contact surface mesh
 * @param [in] mesh_id_2 The second ID of the contact surface mesh
 * @param [in] mesh MFEM volume mesh
 * @param [in] current_coords Coordinates associated with the MFEM volume mesh
 * @param [in] b_attributes_1 Boundary attributes defining the first mesh
 * @param [in] b_attributes_2 Boundary attributes defining the second mesh
 * @param [in] contact_mode
 * @param [in] contact_case
 * @param [in] contact_method
 * @param [in] contact_model
 * @param [in] enforcement_method
 * @param [in] binning_method
 * @param [in] exec_mode Execution mode for the coupling scheme (Sequential by default)
 *
 * Quadrature-point ENERGY_MORTAR uses parent-only Jacobian transfer. Nodal enforcement also creates a scalar submesh
 * space and transfer operators for nodal assembly. Setters that change formulation construction invalidate the current
 * formulation, and the next update() rebuilds it from the completed configuration. Nodal LM callers can prepare and
 * access the multiplier input before that first update().
 */
void registerMfemCouplingScheme( IndexT cs_id, int mesh_id_1, int mesh_id_2, const mfem::ParMesh& mesh,
                                 const mfem::ParGridFunction& current_coords, std::set<int> b_attributes_1,
                                 std::set<int> b_attributes_2, ContactMode contact_mode, ContactCase contact_case,
                                 ContactMethod contact_method, ContactModel contact_model,
                                 EnforcementMethod enforcement_method,
                                 BinningMethod binning_method = DEFAULT_BINNING_METHOD,
                                 ExecutionMode exec_mode = ExecutionMode::Sequential );

/**
 * @brief Enable the ContactFormulation-based common plane formulation.
 * @param cs_id MFEM COMMON_PLANE coupling scheme with constant or element penalty already configured.
 * @param enabled True selects the new formulation; false restores the legacy response path.
 * @param compute_jacobian Whether to calculate df_dx. Defaults to true to preserve residual-and-Jacobian evaluation.
 * False calculates residuals without Enzyme, Jacobian buffers, or matrix transfers. Ignored when enabled is false.
 * @note Reports a SLIC error, leaving the selection unchanged, if the method, geometry, penalty, or execution settings
 * are unsupported, or if Jacobian calculation was requested without Enzyme support.
 * @note Legacy Common Plane does not support axisymmetric integration; disable axisymmetric integration with
 * setAxisymmetricIntegration() before calling init() or update().
 *
 * Supports 2D MFEM frictionless penalty contact on linear coordinates, higher-order coordinates with LOR subdivision,
 * or quadratic coordinates with pair-local quadrature subdivision enabled via enableQuadratureSubdivision().
 * Element penalty requires reference coordinates registered through registerMfemReferenceCoords(). Thickness is
 * measured in the reference configuration and held fixed along with the modulus and scales during coordinate
 * differentiation. Call updateMfemParallelDecomposition() before update() to transfer the reference thickness to the
 * contact meshes. Use getMfemContactResidual() and, when requested, getMfemDfDx() after update(), rather than
 * getMfemResponse(). The returned vector is a contact residual; its negative is the physical force returned by legacy
 * Common Plane. Nodal gaps and energy output are unsupported.
 */
void setMfemUseCommonPlaneFormulation( IndexT cs_id, bool enabled, bool compute_jacobian = true );

/**
 * @brief Sets factor of refinement in low-order refined (LOR) representation of
 * the contact mesh
 *
 * This method sets the low-order mesh refinement factor for coupling schemes
 * registered with MFEM meshes.  Low-order refinement enables representation of
 * higher-order contact surfaces and field quantities on a refined, low-order
 * mesh.  A low-order refinement factor of e.g. 2 results in twice the number of
 * elements on the LOR mesh in each dimension.  By default, the low-order
 * refinement factor equals the order of the mesh, such that the number of
 * degrees of freedom remain constant in the higher-order mesh and the LOR mesh.
 * This method allows the LOR mesh to be further refined, if desired.
 *
 * Transfer of field quantities between higher-order and LOR representations is
 * mass preserving and is accomplished through L2 minimization.  Given a
 * higher-order MFEM mesh, low-order refinement enables linear mesh contact
 * methodologies to be applied on higher-order meshes.
 *
 * @pre Coupling scheme cs_id must be registered using
 * registerMfemCouplingScheme()
 *
 * @param [in] cs_id The ID of the coupling scheme
 * @param [in] lor_factor The refinement factor of the LOR mesh
 * @note If changing the refinement factor after registration of element material modulus, update the modulus
 * on the new LOR mesh before calling updateMfemParallelDecomposition().
 */
void setMfemLORFactor( IndexT cs_id, int lor_factor );

/**
 * @brief Sets the displacement threshold for triggering a new parallel decomposition
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 *
 * @param [in] cs_id The ID of the coupling scheme
 * @param [in] val Threshold value
 */
void setMfemRedecompTriggerDisplacement( IndexT cs_id, RealT val );

/**
 * @brief Clears existing penalty data and sets kinematic constant penalty
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param mesh1_penalty Penalty parameter for the first contact surface mesh
 * @param mesh2_penalty Penalty parameter for the second contact surface mesh
 *
 * For penalty Energy Mortar, the next update() constructs the formulation with the arithmetic mean of these constants.
 * For the opt-in Common Plane formulation, the next update() uses these constants as springs in series. Existing
 * penalty scales are cleared; call setMfemKinematicPenaltyScale() after this setter to apply scales to the new
 * constants. Multiple configuration setters before update() cause one formulation construction. Call
 * updateMfemParallelDecomposition() with current coordinates before calculating contact.
 * @note Reports a SLIC error, leaving the existing penalty data and formulation unchanged, if a composed
 * formulation's mesh or effective penalty is nonpositive or nonfinite.
 */
void setMfemKinematicConstantPenalty( IndexT cs_id, RealT mesh1_penalty, RealT mesh2_penalty );

/**
 * @brief Clears existing penalty data and sets kinematic element penalty
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 *
 * @note modulus_coefficient attributes correspond to the boundary attributes of the parent mesh
 *
 * @note For quadratic coordinates, Tribol samples the coefficient on the boundary submesh and the configured LOR mesh
 * during this call. The samples let enableQuadratureSubdivision() switch between those meshes. After changing the LOR
 * refinement factor, call updateMfemMaterialModulus() to sample modulus on the new LOR mesh.
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param modulus_coefficient MFEM coefficient defining bulk modulus over the parent-linked boundary submesh
 */
void setMfemKinematicElementPenalty( IndexT cs_id, mfem::Coefficient& modulus_coefficient );

/**
 * @brief Adds constant gap rate penalty to the existing kinematic penalty
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Kinematic penalty must be initialized through setMfemKinematicConstantPenalty() or
 * setMfemKinematicElementPenalty()
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param mesh1_penalty Penalty parameter for the first contact surface mesh
 * @param mesh2_penalty Penalty parameter for the second contact surface mesh
 */
void setMfemRateConstantPenalty( IndexT cs_id, RealT mesh1_penalty, RealT mesh2_penalty );

/**
 * @brief Adds gap rate penalty as a scaling of the existing kinematic penalty
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Kinematic penalty must be initialized through setMfemKinematicConstantPenalty() or
 * setMfemKinematicElementPenalty()
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param mesh1_ratio Scaling coefficient of the kinematic penalty for the first contact surface mesh
 * @param mesh2_ratio Scaling coefficient of the kinematic penalty for the second contact surface mesh
 */
void setMfemRatePercentPenalty( IndexT cs_id, RealT mesh1_ratio, RealT mesh2_ratio );

/**
 * @brief Sets per-mesh scale factors for the computed kinematic penalty
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Kinematic penalty must be initialized through setMfemKinematicConstantPenalty() or
 * setMfemKinematicElementPenalty()
 *
 * @note The scaling is applied to the kinematic penalty used in rate percent penalty enforcement.
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param mesh1_scale Scaling coefficient of the kinematic penalty for the first contact surface mesh
 * @param mesh2_scale Scaling coefficient of the kinematic penalty for the second contact surface mesh
 *
 * This setter stores both scales on the coupling scheme. If CommonPlaneFormulation is enabled, it invalidates the
 * current formulation. Constant penalties are scaled when rebuilding the formulation. For element penalty, call
 * updateMfemParallelDecomposition() before update() to apply the new scales to the registered element fields.
 * ENERGY_MORTAR does not use these scales.
 * @note Reports a SLIC error, leaving the existing scales unchanged, if a Common Plane scaled mesh penalty is
 * nonpositive or nonfinite.
 */
void setMfemKinematicPenaltyScale( IndexT cs_id, RealT mesh1_scale, RealT mesh2_scale );

/**
 * @brief Adds a tangential viscous damping coefficient to each mesh
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param mesh1_coeff Tangential viscous damping coefficient for the first contact surface mesh
 * @param mesh2_coeff Tangential viscous damping coefficient for the second contact surface mesh
 */
void setMfemViscousDampingCoeff( IndexT cs_id, RealT mesh1_coeff, RealT mesh2_coeff );

/**
 * @brief Computes element thickness for the volume elements associated with the contact surface mesh.
 *
 * Element thickness is calculated at the origin of the isoparametric volume element in the direction given by the
 * normal at the center of the associated isoparametric surface element.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Kinematic element penalty must be initialized through setMfemKinematicElementPenalty()
 *
 * @note Element thickness is automatically set when setMfemKinematicElementPenalty() is called. Call this method to
 * update element thicknesses.
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 */
void updateMfemElemThickness( IndexT cs_id );

/**
 * @brief Sets the bulk modulus for the volume elements associated with the contact surface mesh.
 *
 * @note For attribute-based coefficients, the attributes are based on the parent element's boundary attributes.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Kinematic element penalty must be initialized through setMfemKinematicElementPenalty()
 *
 * @param cs_id The ID of the coupling scheme with the MFEM mesh
 * @param modulus_coefficient Coefficient field projected onto the domain
 *
 * @note Refreshes the samples used by setMfemKinematicElementPenalty(), including both modes of quadratic contact.
 * Call updateMfemParallelDecomposition() before update() to transfer the new samples.
 */
void updateMfemMaterialModulus( IndexT cs_id, mfem::Coefficient& modulus_coefficient );

/**
 * @brief Registers a velocity field on a MFEM mesh-defined coupling scheme
 *
 * @pre Coupling scheme cs_id must be registered using
 * registerMfemCouplingScheme()
 *
 * @param [in] cs_id The ID of the coupling scheme with the MFEM mesh
 * @param [in] v MFEM velocity ParGridFunction defined over the parent mesh
 */
void registerMfemVelocity( IndexT cs_id, const mfem::ParGridFunction& v );

/**
 * @brief Copy contact CFL fields on all ranks before updateMfemParallelDecomposition().
 * @param cs_id Registered MFEM Common Plane penalty scheme.
 * @param boundary One host entry per local parent boundary element in MFEM order. Only contact entries are used.
 * See ContactCflElement for units and the relation to the local bulk timestep.
 * LOR children inherit their parent values. Repeat registration and decomposition update when values change.
 * @param convention Use the same trace measure and integration options on every rank, including ranks with no
 * contact elements. Redistribution transfers coefficients between ranks and uses the receiving rank's convention.
 * The default describes Cartesian contact. For axisymmetric contact, setAxisymmetricIntegration() must precede
 * registration. Pass the same options here. MeridionalSurface uses length per axisymmetric mass, so Tribol multiplies
 * the contact frequency squared by the angular extent and paired radius. PhysicalSurface already includes both.
 * @note If any rank supplies the wrong boundary count or integration options that conflict with its scheme, Tribol
 * reports a SLIC error and keeps the previous registration. Register new data after changing the integration measure.
 *
 * The example in `src/examples/mfem_axisymmetric_rings.cpp` calculates the same contact CFL vote for two concentric
 * rings using both trace measures. It requests only the contact CFL criterion and omits the bulk frequency.
 */
void registerMfemContactCfl( IndexT cs_id, std::span<const ContactCflElement> boundary,
                             ContactCflDataConvention convention = {} );

/**
 * @brief Registers a reference coord field on a MFEM mesh-defined coupling scheme
 *
 * @pre Coupling scheme cs_id must be registered using
 * registerMfemCouplingScheme()
 *
 * @param [in] cs_id The ID of the coupling scheme with the MFEM mesh
 * @param [in] reference_coords MFEM reference coord ParGridFunction defined over the parent mesh
 * @note Replacing the reference field on an enabled Common Plane element-penalty formulation recomputes thickness.
 * Call updateMfemParallelDecomposition() before update() to transfer the recomputed thickness.
 */
void registerMfemReferenceCoords( IndexT cs_id, const mfem::ParGridFunction& reference_coords );

/**
 * @brief Returns the response (RHS) vector to a given mfem::Vector
 *
 * @note This is stored as a dual vector, meaning the shared DOFs must be summed over all ranks to obtain their value.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Redecomp mesh must be created and up to date by calling updateMfemParallelDecomposition()
 * @pre Tribol data must be up to date for current geometry by calling update()
 *
 * @param [in] cs_id The ID of the coupling scheme with the MFEM mesh
 * @param [out] r mfem::Vector of the response (RHS) vector (properly sized, pre-allocated, and initialized)
 */
void getMfemResponse( IndexT cs_id, mfem::Vector& r );

/**
 * @brief Return the assembled contact residual on parent true DOFs
 *
 * @note Values on shared DOFs are already consistent across ranks. For the Common Plane formulation, the negative of
 * this residual is the physical force returned by the legacy getMfemResponse() path.
 * @note The returned deep copy uses the formulation result's native HYPRE policy.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Redecomp mesh must be created and up to date by calling updateMfemParallelDecomposition()
 * @pre Tribol data must be up to date for current geometry by calling update()
 *
 * @param [in] cs_id The ID of the coupling scheme with the MFEM mesh
 * @return mfem::HypreParVector True-dof contact residual vector (returned by value) on the parent mesh
 */
mfem::HypreParVector getMfemContactResidual( IndexT cs_id );

/**
 * @brief Return an independent contact residual copy in a requested HYPRE policy.
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @param destination_memory_space Memory space for the returned vector's numerical data.
 * @return Caller-owned true-dof contact residual.
 */
mfem::HypreParVector getMfemContactResidual( IndexT cs_id, shared::MemorySpace destination_memory_space );

/**
 * @brief Get assembled contact contributions for the Jacobian matrix
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Redecomp mesh must be created and up to date by calling updateMfemParallelDecomposition()
 * @pre Tribol data must be up to date for current geometry by calling update()
 *
 * This method requires registration of an mfem::ParMesh with the coupling scheme. The Jacobian contributions are split
 * into a 2x2 block structure. The first row (or column) block is associated with the coordinate grid function degrees
 * of freedom and the second row (or column) block is associated with the Lagrange multiplier (pressure) degrees of
 * freedom. Here, f is the residual function in f(x) = 0, u is displacement, g is gap, and p is pressure:
 *
 *   df/du | df/dp
 *  ---------------
 *   dg/du | dg/dp
 *
 * Note, for contact methods with Lagrange multiplier constraint enforcement, Tribol will have contact contribution
 * placeholders for nodes on both contact surfaces. For instance, in a mortar method, both mortar and nonmortar nodes
 * will have placeholders in the contact contribution data structures. If, however, SINGLE_MORTAR is used as the
 * ContactMethod, the gap/pressure degrees of freedom are ONLY on the nonmortar surface. As a result, Tribol will return
 * Jacobian blocks that have empty rows of dg/du and empty columns of df/dp and ones on the diagonal of the dg/dp block
 * for all mortar node placeholders.
 *
 * For coupling schemes with a ContactFormulation, the blocks are deep copies of the latest result, which the coupling
 * scheme keeps; this call does not affect getMfemDfDx(), getMfemDfDp(), or getMfemWeightedGapJacobian().
 *
 * @param cs_id Coupling scheme id with a registered MFEM mesh
 * @return Jacobian contributions as an mfem::BlockOperator
 */
std::unique_ptr<mfem::BlockOperator> getMfemBlockJacobian( IndexT cs_id );

/**
 * @brief Get the derivative of the residual with respect to displacement
 *
 * Returns a deep copy of the latest result; the coupling scheme keeps its copy, so repeated calls and calls to the
 * other Jacobian getters return the same values. The copy uses the result's native HYPRE policy. Returns null if it
 * was not calculated.
 *
 * @param cs_id Coupling scheme id with a registered MFEM mesh
 * @return Unique pointer to MFEM HypreParMatrix
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemDfDx( IndexT cs_id );

/**
 * @brief Return an independent residual-displacement Jacobian copy in a requested HYPRE policy.
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @param destination_memory_space Memory space for the returned matrix's numerical data.
 * @return Caller-owned matrix, or null when the result was not calculated.
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemDfDx( IndexT cs_id, shared::MemorySpace destination_memory_space );

/**
 * @brief Get the derivative of the residual with respect to pressure
 *
 * Returns a deep copy of the latest result; the coupling scheme keeps its copy, so repeated calls and calls to the
 * other Jacobian getters return the same values. The copy uses the result's native HYPRE policy. Returns null if it
 * was not calculated.
 *
 * @param cs_id Coupling scheme id with a registered MFEM mesh
 * @return Unique pointer to MFEM HypreParMatrix
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemDfDp( IndexT cs_id );

/**
 * @brief Return an independent residual-pressure Jacobian copy in a requested HYPRE policy.
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @param destination_memory_space Memory space for the returned matrix's numerical data.
 * @return Caller-owned matrix, or null when the result was not calculated.
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemDfDp( IndexT cs_id, shared::MemorySpace destination_memory_space );

/**
 * @brief Get the weighted-gap coordinate Jacobian
 *
 * Penalty enforcement zeros opening rows; this is not the derivative of the normalized gap output. Returns a deep copy
 * of the latest result; the coupling scheme keeps its copy, so repeated calls and calls to the other Jacobian getters
 * return the same values. The copy uses the result's native HYPRE policy. Returns null if it was not calculated.
 *
 * @param cs_id Coupling scheme id with a registered MFEM mesh
 * @return Unique pointer to MFEM HypreParMatrix
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemWeightedGapJacobian( IndexT cs_id );

/**
 * @brief Return an independent weighted-gap Jacobian copy in a requested HYPRE policy.
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @param destination_memory_space Memory space for the returned matrix's numerical data.
 * @return Caller-owned matrix, or null when the result was not calculated.
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemWeightedGapJacobian( IndexT cs_id,
                                                                  shared::MemorySpace destination_memory_space );

/**
 * @brief Return the derivative of nodal penalty pressure with respect to current parent-mesh coordinates.
 *
 * Open and zero-area pressure rows are zero. Returns null when the formulation did not compute nodal penalty pressure.
 * The returned matrix is an independent copy; the coupling scheme retains its result.
 *
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @return Caller-owned pressure-coordinate Jacobian, or null if unavailable.
 */
std::unique_ptr<mfem::HypreParMatrix> getMfemContactPressureJacobian( IndexT cs_id );

/**
 * @brief Returns a legacy-method gap vector to a given mfem::Vector
 *
 * @note Reports a SLIC error if the scheme uses ContactFormulation; use getMfemContactGap() instead.
 *
 * @note This is stored as an MFEM dual vector, meaning the shared DOFs expect to be summed over all ranks to obtain
 * their value.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Redecomp mesh must be created and up to date by calling updateMfemParallelDecomposition()
 * @pre Response vector must be up to date for current geometry by calling update()
 *
 * @param [in] cs_id Coupling scheme id with a registered MFEM mesh
 * @param [out] g Nodal gap values (values do not have to be pre-allocated) on the parent-linked boundary submesh
 */
void getMfemGap( IndexT cs_id, mfem::Vector& g );

/**
 * @brief Returns the true-dof contact gap vector
 *
 * @note Values on shared DOFs are already consistent across ranks. Nodal Energy Mortar returns normalized gaps for
 * penalty enforcement and weighted gaps for LM enforcement. Quadrature-point methods have no nodal gap output.
 * @note Reports a SLIC error if the latest calculation did not provide nodal gaps.
 * @note The returned deep copy uses the formulation result's native HYPRE policy.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 * @pre Redecomp mesh must be created and up to date by calling updateMfemParallelDecomposition()
 * @pre Tribol data must be up to date for current geometry by calling update()
 *
 * @param [in] cs_id The ID of the coupling scheme with the MFEM mesh
 * @return mfem::HypreParVector True-dof contact gap vector (returned by value) on the parent-linked boundary submesh
 */
mfem::HypreParVector getMfemContactGap( IndexT cs_id );

/**
 * @brief Return an independent contact-gap copy in a requested HYPRE policy.
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @param destination_memory_space Memory space for the returned vector's numerical data.
 * @return Caller-owned true-dof contact gap.
 */
mfem::HypreParVector getMfemContactGap( IndexT cs_id, shared::MemorySpace destination_memory_space );

/**
 * @brief Returns reference to nodal pressure vector on the submesh surface
 *
 * @pre Coupling scheme cs_id must be registered using
 * registerMfemCouplingScheme()
 *
 * @param cs_id Coupling scheme id with a registered MFEM mesh
 * @return mfem::ParGridFunction& Nodal pressure vector defined on the
 * parent-linked boundary submesh
 */
mfem::ParGridFunction& getMfemPressure( IndexT cs_id );

/**
 * @brief Returns a reference to the true-dof contact pressure vector
 *
 * For nodal penalty enforcement, returns the pressure in the latest coupling-scheme result. For LM enforcement, the
 * first access prepares and returns the caller-supplied multiplier input for the next update(). Formulations retain
 * neither this input nor computed pressure. Quadrature-point methods have no nodal pressure.
 *
 * @note Reports a SLIC error if no nodal pressure output or multiplier input is available.
 *
 * @pre Coupling scheme cs_id must be registered using registerMfemCouplingScheme()
 *
 * @param [in] cs_id The ID of the coupling scheme with the MFEM mesh
 * @return mfem::HypreParVector& Reference to the true-dof pressure vector defined on the parent-linked boundary submesh
 */
mfem::HypreParVector& getMfemContactPressure( IndexT cs_id );

/**
 * @brief Return an independent contact-pressure copy in a requested HYPRE policy.
 * @param cs_id Coupling scheme id with a registered MFEM mesh.
 * @param destination_memory_space Memory space for the returned vector's numerical data.
 * @return Caller-owned true-dof contact pressure or multiplier input.
 */
mfem::HypreParVector getMfemContactPressure( IndexT cs_id, shared::MemorySpace destination_memory_space );

/**
 * @brief Updates mesh parallel decomposition and related grid functions/Jacobian when coordinates are updated
 *
 * @param n_ranks Number of ranks in the parallel decomposition; automatically determine when set to 0 (default)
 * @param force_new_redecomp If true, construct a new RedecompMesh even if displacement threshold is not met (default =
 * false)
 *
 * @pre Coupling schemes must be registered using registerMfemCouplingScheme()
 */
void updateMfemParallelDecomposition( int n_ranks = 0, bool force_new_redecomp = false );

/**
 * @brief Create VisIt output of the parallel repartitioned RedecompMesh
 *
 * @pre Coupling schemes must be registered using registerMfemCouplingScheme()
 * @pre Redecomp mesh must be created and up to date by calling updateMfemParallelDecomposition()
 *
 * @param output_id Unique identifier in the saved file name (usually cycle number)
 */
void saveRedecompMesh( int output_id );

} /* namespace tribol */

#endif /* BUILD_REDECOMP */

#endif /* SRC_TRIBOL_INTERFACE_MFEM_TRIBOL_HPP_ */
