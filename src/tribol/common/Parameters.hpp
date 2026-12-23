// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TRIBOL_COMMON_PARAMETERS_HPP_
#define SRC_TRIBOL_COMMON_PARAMETERS_HPP_

// Standard includes
#include <cmath>
#include <numbers>

// Shared includes
#include "tribol/common/BasicTypes.hpp"

namespace tribol {

// Internal Helper Method for Enums
namespace {

//------------------------------------------------------------------------------
inline bool in_range( int target, int N )
{
  // NOTE: assumes indexing starts from 0
  return ( ( target >= 0 ) && ( target < N ) );
}

}  // end anonymous namespace

constexpr int ANY_MESH = -1;

inline constexpr int min_num_quadrature_subdivisions = 1;      ///< Smallest accepted number of uniform subelements.
inline constexpr int max_num_quadrature_subdivisions = 4;      ///< Fixed-capacity bound on uniform subelements.
inline constexpr int default_num_quadrature_subdivisions = 2;  ///< Default for quadratic edge geometry.

/*!
 * \brief Enumerates the logging level options
 */
enum class LoggingLevel
{
  Undefined,  ///< Undefined
  Debug,      ///< Debug and higher
  Info,       ///< Info and higher
  Warning,    ///< Warning and higher
  Error,      ///< Errors only
  NumLoggingLevels = Error
};

/*!
 * \brief Enumerates the interface element types
 */
enum InterfaceElementType
{
  UNDEFINED_ELEMENT,  ///< Undefined
  EDGE,               ///< 1D edge
  TRIANGLE,           ///< 2D triangle
  QUAD,               ///< 2D quadrilateral
  TET,                ///< 3D tetrahedron (volume methods and test mesh class)
  HEX,                ///< 3D hexahedron (volume methods and test mesh class)
  NUM_CONTACT_ELEMENTS = HEX
};

/*!
 * \brief Enumerates the visualization options
 */
enum VisType
{
  UNDEFINED_VIS,                ///< Undefined
  VIS_NONE,                     ///< No visualization output
  VIS_MESH,                     ///< Print registered mesh(es)
  VIS_FACES,                    ///< Print active interface-faces (method specific)
  VIS_OVERLAPS,                 ///< Print interface face-face overlaps
  VIS_MESH_AND_OVERLAPS,        ///< Print registered mesh(es) and interface overlaps
  VIS_FACES_AND_OVERLAPS,       ///< Print active interface-faces and face-face overlaps
  VIS_MESH_FACES_AND_OVERLAPS,  ///< Print registered mesh(es), active faces, and overlaps
  NUM_VIS_TYPES = VIS_MESH_FACES_AND_OVERLAPS
};

/*!
 * \brief Enumerates the contact modes that specify paired topologies in an interaction
 *
 *
 * The contact mode enumerates the two-sided pairing of mesh entities
 * (element topologies) in an interaction. These may be combinations
 * of surface and volume interactions.
 */
enum ContactMode
{
  SURFACE_TO_SURFACE,             ///< surface-to-surface interaction
  SURFACE_TO_SURFACE_CONFORMING,  ///< conforming surface-to-surface interaction
  SURFACE_TO_VOLUME,              ///< surface-to-volume interaction
  VOLUME_TO_VOLUME,               ///< volume-to-volume interaction
  NUM_CONTACT_MODES
};

/*!
 * \brief Enumerates the available contact cases
 *
 * The contact case enumerates specializations, or Tribol use-cases that require
 * special algorithmic considerations beyond standard Lagrangian contact. Note,
 * the use of auto-contact cannot be used with the tied contact variants. This
 * may be a limitation down the road, but for now, the very use case of TIED_*
 * implies that a host-code knows what two surfaces are tied in a given interaction,
 * and is able to explicitly specify these when registering the meshes, coupling schemes,
 * and/or boundary attributes.
 */
enum ContactCase
{
  NO_CASE,      ///< No case specified for chosen mode and/or method
  AUTO,         ///< Auto contact
  TIED_NORMAL,  ///< Tied in the surface normal direction
  TIED_FULL,    ///< Tied in the surface normal and tangential directions
  NO_SLIDING,   ///< User may specify no sliding, simplifying search update
  NUM_CONTACT_CASES
};

/*!
 * \brief Enumerates the available contact method options.
 *
 * The contact method is the numerical method used to discretize the
 * contact surface in order to integrate the weak form contact integrals.
 */
enum ContactMethod  // all mortar methods go first
{
  SINGLE_MORTAR,   ///< Single mortar per Puso 2003
  ALIGNED_MORTAR,  ///< Aligned mortar to be used with ContactCase = NO_SLIDING
  MORTAR_WEIGHTS,  ///< Method that only returns mortar weights per single mortar method
  ENERGY_MORTAR,   ///< Energy-based mortar method
  COMMON_PLANE,    ///< Common plane method, currently with single integration point
  NUM_CONTACT_METHODS
};

/*!
 * \brief Enumerates the available contact model options.
 *
 * The contact model enumerates interface constitutive modeling options.
 * These may be paired exclusively with certain contact cases and methods
 * depending on appropriate physics and/or available implementations.
 */
enum ContactModel
{
  NO_CONTACT,                      ///< No contact
  FRICTIONLESS,                    ///< Frictionless, normal contact only
  VISCOUS_TANGENTIAL,              ///< Velocity based tangential damping (viscous) term added to contact force
  FRICTION_COULOMB,                ///< Coulomb friction model, not supported
  ADHESION_SEPARATION_SCALAR_LAW,  ///< Scalar pressure law for the separation of adhered surfaces (Used with tied
                                   /// contact)
  NULL_MODEL,                      ///< Null model, for use with ContactMethod = MORTAR_WEIGHTS
  NUM_CONTACT_MODELS
};

/*!
 * \brief Enumerates the available enforcement method options.
 *
 * The enforcement method is the method used to enforce the contact
 * constraints paired with a given contact numerical method.
 */
enum EnforcementMethod
{
  PENALTY,              ///< Penalty enforcement method for gap only
  LAGRANGE_MULTIPLIER,  ///< Lagrange multiplier with system output
  NULL_ENFORCEMENT,     ///< Null enforcement, for use with ContactMethod = MORTAR_WEIGHTS
  NUM_ENFORCEMENT_METHODS
};

/*!
 * \brief Enumerates where contact constraints are enforced
 */
enum class EnforcementLocation
{
  Nodal,           ///< Enforce contact using assembled nodal gaps
  QuadraturePoint  ///< Enforce contact independently at quadrature points
};

/*!
 * \brief Enumerates the available spatial binning methods
 */
enum BinningMethod
{
  BINNING_GRID,               ///< Uses a spatial index to compute the pairs
  BINNING_CARTESIAN_PRODUCT,  ///< Generates all element pairs between the meshes
  BINNING_BVH,                ///< Uses a bounding volume hierarchy tree to compute the pairs
  NUM_BINNING_METHODS,
  DEFAULT_BINNING_METHOD = BINNING_GRID
};

/*!
 * \brief Enumerates the available penalty enforcement options
 */
enum PenaltyConstraintType
{
  KINEMATIC,
  KINEMATIC_AND_RATE,
  NUM_PENALTY_OPTIONS
};

/*!
 * \brief Enumerates the available kinematic penalty stiffness calculation options
 */
enum KinematicPenaltyCalculation
{
  KINEMATIC_CONSTANT,  ///< Constant penalty stiffness applied to all contacting face-pairs
  KINEMATIC_ELEMENT,   ///< Element-wise penalty stiffness calculation
  NUM_KINEMATIC_PENALTY_CALCULATION
};

/*!
 * \brief Enumerates the available rate penalty stiffness calculation options
 */
enum RatePenaltyCalculation
{
  NO_RATE_PENALTY,
  RATE_CONSTANT,  ///< Constant rate penalty stiffness
  RATE_PERCENT,   ///< Rate penalty stiffness as a percentage of the kinematic penalty stiffness
  NUM_RATE_PENALTY_CALCULATION
};

/*!
 * \brief Enumerates supported real element fields
 */
enum RealElementFields
{
  UNDEFINED_REAL_ELEMENT_FIELD,
  KINEMATIC_CONSTANT_STIFFNESS,  ///< Constant kinematic penalty stiffness
  RATE_CONSTANT_STIFFNESS,       ///< Constant rate penalty stiffness
  RATE_PERCENT_STIFFNESS,        ///< Percent rate penalty stiffness
  BULK_MODULUS,                  ///< Element bulk modulus
  YOUNGS_MODULUS,                ///< Element Young's modulus
  VISCOUS_DAMPING_COEFF,         ///< Element/material viscous damping coefficient for tangential damping
  ELEMENT_THICKNESS,             ///< Element thickness in contact normal direction
  NUM_REAL_ELEMENT_FIELDS = ELEMENT_THICKNESS
};

/*!
 * \brief Enumerates supported integer element fields
 */
enum IntElementFields
{
  UNDEFINED_INT_ELEMENT_FIELD
};

/*!
 * \brief Enumerates supported integer nodal fields
 */
enum IntNodalFields
{
  UNDEFINED_INT_NODAL_FIELD
};

/*!
 * \brief Enumerates the available integration rules over convex polygons
 */
enum PolyInteg
{
  SINGLE_POINT,     ///< Single point integration at centroid of polygon
  FULL_TRI_DECOMP,  ///< Full integration using triangular decomposition
  NUM_INTEG_RULES
};

/*!
 * \brief Enumerates the available integration methods
 */
enum IntegMethod
{
  TWB,             ///< Taylor-Wingate-Bos integration on low order triangles
  TRIBOL_INV_ISO,  ///< Inverse isoparametric mapping of integration points to parent space
  MFEM,            ///< MFEM integration rule and integration methods
  NUM_INTEG_METHODS
};

/*!
 * \brief Enumerates the finite element spaces of the Jacobian contributions
 */
enum class BlockSpace
{
  MORTAR,               ///< The coordinate space on the mortar contact surface
  NONMORTAR,            ///< The coordinate space on the nonmortar contact surface
  LAGRANGE_MULTIPLIER,  ///< The Lagrange multiplier space
  NUM_BLOCK_SPACES
};

/*!
 * \brief Enumerates the available implicit evaluations modes
 */
enum class ImplicitEvalMode
{
  MORTAR_JACOBIAN,           ///< Contact Jacobian evaluation only
  MORTAR_RESIDUAL,           ///< Contact residual evaluation only
  MORTAR_RESIDUAL_JACOBIAN,  ///< Contact residual AND Jacobian evaluation
  MORTAR_GAP,                ///< Contact gap evaluation only
  MORTAR_WEIGHTS_EVAL        ///< Mortar weight evaluation only
};

/*!
 * \brief Enumerates the available sparse output modes
 */
enum class SparseMode
{
  MFEM_INDEX_SET,     ///< initialize mfem sparse matrix with I, J, and data
  MFEM_LINKED_LIST,   ///< initialize mfem sparse matrix with flexible, linked list option
  MFEM_ELEMENT_DENSE  ///< Stores element Jacobian contributions in an ArrayT of mfem::DenseMatrixs
};

/*!
 * \brief Enumerates the order and type of the finite element face
 */
enum FaceOrderType
{
  LINEAR_LAGRANGE,        ///< Linear Lagrange (default)
  QUADRATIC_LAGRANGE,     ///< Quadratic 3-node edge or 9-node quadrilateral
  QUADRATIC_SERENDIPITY,  ///< Quadratic 8-node serendipity face
  CUBIC_LAGRANGE,         ///< Cubic Lagrange face
  NUM_ORDERS_TYPES,
  UNDEFINED_ORDER_TYPE = NUM_ORDERS_TYPES
};

/*!
 * \brief Enumerates physical or parent basis evaluation
 */
enum BasisEvalType
{
  UNDEFINED_BASIS_EVAL_TYPE,
  PARENT,    ///< Evaluate basis in parent space
  PHYSICAL,  ///< Evaluate basis in physical space
  NUM_BASIS_EVAL_TYPES = PHYSICAL
};

/*!
 * \brief Enumerates face-pair computational geometry errors
 */
enum FaceGeomException
{
  NO_FACE_GEOM_EXCEPTION,             ///< No face geometry error indicating an overlap intersection
  NO_OVERLAP,                         ///< Indicates that no actual overlap exists, but does not indicate an error
  FACE_ORIENTATION,                   ///< Face vertices not ordered consistent with outward unit normal
  INVALID_FACE_INPUT,                 ///< Invalid input
  DEGENERATE_OVERLAP,                 ///< Issues with overlap calculation resulting in degenerate overlap
  EXCEEDS_AUTO_CONTACT_LENGTH_SCALE,  ///< Gap exceeds auto contact length scale
  FACE_VERTEX_INDEX_EXCEEDS_OVERLAP_VERTICES,  ///< Very specific debug indexing error where face vertex count exceeds
                                               ///  overlap vertex count in cg routine
  NUM_FACE_GEOM_EXCEPTIONS
};

/*!
 * \brief Enumerates ContactMode errors
 */
enum ModeError
{
  INVALID_MODE,
  NO_MODE_IMPLEMENTATION,
  NO_MODE_ERROR,
  NUM_MODE_ERRORS
};

/*!
 * \brief Enumerates ContactCase errors
 */
enum CaseError
{
  INVALID_CASE,
  NO_CASE_IMPLEMENTATION,
  INVALID_CASE_DATA,
  NO_CASE_ERROR,
  NUM_CASE_ERRORS
};

/*!
 * \brief Enumerates ContactMethod errors
 */
enum MethodError
{
  INVALID_ELEMENT_TYPE,
  INVALID_METHOD,
  NO_METHOD_IMPLEMENTATION,
  DIFFERENT_FACE_TYPES,
  SAME_MESH_IDS,
  SAME_MESH_IDS_INVALID_DIM,
  INVALID_DIM,
  NULL_NODAL_RESPONSE,
  NULL_REFERENCE_COORDS,
  NO_METHOD_ERROR,
  NUM_METHOD_ERRORS
};

/*!
 * \brief Enumerates ContactModel Errors
 */
enum ModelError
{
  INVALID_MODEL,
  NO_MODEL_IMPLEMENTATION,
  NO_MODEL_IMPLEMENTATION_FOR_REGISTERED_METHOD,
  NO_MODEL_ERROR,
  NUM_MODEL_ERRORS
};

/*!
 * \brief Enumerates ContactEnforcement Errors
 */
enum EnforcementError
{
  INVALID_ENFORCEMENT,
  INVALID_ENFORCEMENT_FOR_REGISTERED_METHOD,
  INVALID_ENFORCEMENT_OPTION,
  OPTIONS_NOT_SET,
  NO_ENFORCEMENT_IMPLEMENTATION,
  NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_METHOD,
  NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_OPTION,
  NO_ENFORCEMENT_ERROR,
  NUM_ENFORCEMENT_ERRORS
};

/*!
 * \brief Enumerates enforcement data errors
 */
enum EnforcementDataErrors
{
  ERROR_IN_REGISTERED_ENFORCEMENT_DATA,
  NO_ENFORCEMENT_DATA_ERROR,
  NUM_ENFORCEMENT_DATA_ERRORS
};

/*!
 * \brief Enumerates ContactCase info
 */
enum CaseInfo
{
  SPECIFYING_NO_SLIDING_WITH_REGISTERED_MODE,
  SPECIFYING_NO_SLIDING_WITH_REGISTERED_METHOD,
  SPECIFYING_NONE_WITH_REGISTERED_METHOD,
  NO_CASE_INFO,
  NUM_CASE_INFO
};

/*!
 * \brief Enumerates EnforcementMethod info
 */
enum EnforcementInfo
{
  SPECIFYING_NULL_ENFORCEMENT_WITH_REGISTERED_METHOD,
  NO_ENFORCEMENT_INFO,
  NUM_ENFORCEMENT_INFO
};

/*!
 * \brief Struct to hold Lagrange multiplier enforcement and implicit evaluation options
 */
struct LagrangeMultiplierImplicitOptions {
 public:
  bool enforcement_option_set{ false };  ///< True if the enforcement option was explicitly set.

  ImplicitEvalMode eval_mode;  ///< Implicit evaluation mode for residual, Jacobian, and gaps.
  SparseMode sparse_mode;      ///< Mode for assembling sparse matrix contributions.
};

/*!
 * \brief Struct to hold penalty enforcement options
 */
struct PenaltyEnforcementOptions {
 public:
  PenaltyConstraintType constraint_type;              ///< Penalty constraint type.
  KinematicPenaltyCalculation kinematic_calculation;  ///< Kinematic penalty calculation mode.
  RatePenaltyCalculation rate_calculation;            ///< Rate penalty calculation mode.

  bool constraint_type_set{ false };  ///< True if constraint_type was explicitly set.
  bool kinematic_calc_set{ false };   ///< True if kinematic_calculation was explicitly set.
  bool rate_calc_set{ false };        ///< True if rate_calculation was explicitly set.

  RealT tiny_length{ 1.e-12 };   ///< Retained for compatibility; Common Plane uses the measured element thickness.
  RealT tiny_penalty{ 1.e-12 };  ///< Small penalty to avoid division by zero.
};

/*!
 * \brief Struct wrapping constraint enforcement options
 */
struct EnforcementOptions {
 public:
  PenaltyEnforcementOptions penalty_options;              ///< Penalty enforcement options.
  LagrangeMultiplierImplicitOptions lm_implicit_options;  ///< Lagrange multiplier implicit options.
};

/** @brief Host data for one surface element and its adjacent volume element.
 *
 * @anchor contact_cfl_trace_coefficient
 * @par Definition of the trace coefficient
 * The host supplies the trace coefficient @f$C_e@f$ in inverse_mass_per_area. Let @f$v@f$ contain displacement degrees
 * of freedom in the volume element adjacent to the surface element, and let @f$M_e@f$ be its contribution
 * to the mass matrix used for time integration. The map @f$T_e@f$ evaluates this displacement on the contact boundary
 * using the host's displacement interpolation and constraints. The coefficient is intended to satisfy
 * @f[
 * \int_{\Gamma_e} \lVert T_e v \rVert^2\,d\mu \le C_e\,v^{\mathsf{T}}M_e v
 * \qquad\text{for every }v.
 * @f]
 * Here @f$\Gamma_e@f$ includes all surface elements loading the same volume element. Count repeated coverage each
 * time it contributes to the contact force. The left side integrates squared boundary displacement. The right side
 * weights the same displacement field by the volume mass.
 *
 * @par Surface measure and axisymmetric normalization
 * ContactCflDataConvention specifies the measure @f$d\mu@f$. PhysicalSurface uses the measure of the contact surface:
 * area in 3D, line length for Cartesian 2D, or @f$\theta r\,ds@f$ for axisymmetric contact. MeridionalSurface uses
 * the contact edge length @f$ds@f$ in the 2D axisymmetric cross-section. In both axisymmetric conventions, @f$M_e@f$
 * already includes the host's axisymmetric volume mass. The angular extent @f$\theta@f$ is angular_measure; it is
 * @f$2\pi@f$ for a full revolution or 1 for per-radian quantities. Mass and contact forces must use the same angular
 * normalization. MeridionalSurface coefficients have units of length per mass; axisymmetric PhysicalSurface
 * coefficients have units of area per mass.
 *
 * For Common Plane, a PhysicalSurface bound must cover the radius at the midpoint of the paired points on the
 * integration surface. At finite penetration this radius can exceed the radius on one surface element. Using only
 * that element's radius can then underestimate its contribution. Recompute the bound if the current geometry
 * exceeds its range of validity.
 *
 * @par Use in the contact CFL vote
 * Each active quadrature point @f$q@f$ with positive physical integration weight can limit the timestep, including
 * at zero gap. For a positive sum of trace coefficients, the calculator uses the effective normal penalty stiffness
 * @f$k_n@f$ from the contact force law to compute
 * @f[
 * \omega_c^2 = k_n s_q(C_1+C_2),\qquad
 * \Delta t = \frac{\beta}{\sqrt{\omega_c^2+\max(\omega_{b,1}^2,\omega_{b,2}^2)}}.
 * @f]
 * For PhysicalSurface, @f$s_q=1@f$ because the coefficient already includes the contact surface measure. For
 * MeridionalSurface, @f$s_q=\theta r_q@f$ converts the edge measure to the revolved surface measure. The radius
 * @f$r_q@f$ is taken at the same integration-surface point used for the contact force. The value @f$\beta@f$ is the
 * explicit integrator stability factor, and @f$\omega_{b,i}^2@f$ is bulk_frequency_squared for side @f$i@f$. Larger
 * coefficients give a larger contact frequency and a smaller timestep. The calculation holds contact geometry fixed;
 * an approximate host coefficient produces an approximate CFL estimate.
 *
 * The smallest point vote determines the contact CFL limit. Zero-weight points and pairs with two rigid sides
 * impose no limit. If no point limits the timestep, the contact CFL vote is positive infinity.
 *
 * For one Cartesian surface element of an affine tensor-product volume element with constant density and exact
 * integration, use (p + 1)^2 / (density * height), where p is the volume basis order. The height is the area divided
 * by edge length in 2D or the volume divided by face area in 3D.
 * Set the trace coefficient to zero for a rigid side. For a local bulk timestep before safety factors, supply
 * bulk_frequency_squared = (stability_factor / local_bulk_timestep)^2. Zero omits the bulk contribution.
 */
struct ContactCflElement {
  RealT inverse_mass_per_area;         ///< Trace coefficient; its surface measure is specified at registration.
  RealT bulk_frequency_squared = 0.0;  ///< Local undamped bulk angular frequency squared, before safety factors.
};

/**
 * @brief Selects which allowable-timestep criteria are active during timestep voting.
 */
struct TimestepCriteria {
  /** @brief Limit further closing motion when penetration already exceeds the allowed fraction of thickness. */
  bool current_gap = true;
  /** @brief Limit closing motion if the projected penetration exceeds the allowed fraction of thickness. */
  bool velocity_projection = true;
  bool contact_cfl = true;  ///< Combine normal penalty and adjacent bulk frequencies on active pairs.

  /** @brief Return true if at least one timestep criterion is enabled. */
  TRIBOL_HOST_DEVICE constexpr bool anyEnabled() const { return current_gap || velocity_projection || contact_cfl; }

  /** @brief Return true if any enabled criterion reads nodal velocities. */
  TRIBOL_HOST_DEVICE constexpr bool requiresVelocity() const { return current_gap || velocity_projection; }

  /** @brief Return true if any enabled criterion reads element thicknesses. */
  TRIBOL_HOST_DEVICE constexpr bool requiresElementThickness() const { return current_gap || velocity_projection; }

  /** @brief Compare the enabled criteria. @param other Selection to compare with this one. */
  TRIBOL_HOST_DEVICE constexpr bool operator==( const TimestepCriteria& other ) const
  {
    return current_gap == other.current_gap && velocity_projection == other.velocity_projection &&
           contact_cfl == other.contact_cfl;
  }
};

/** @brief Selects which coordinate supplies radius in a two-dimensional meridional plane. */
enum class RadialComponent
{
  X = 0,  ///< First coordinate: (r, z).
  Y = 1   ///< Second coordinate: (z, r).
};

/**
 * @brief Selects optional surface-of-revolution integration in a two-dimensional meridional plane.
 *
 * Replaces the Cartesian line measure `ds` with `angular_measure * r * ds`, where `r` is the current coordinate in
 * `radial_component` (`RadialComponent::X` for `(r, z)` or `RadialComponent::Y` for `(z, r)`) and the symmetry axis
 * lies at zero in that component. The default `angular_measure` is a full revolution (`2*pi`); use `1.0` for per-radian
 * quantities or any positive finite angle for a sector. Bulk mass, forces, and energies in the host code must use the
 * same angular normalization. Spherical measures are not provided by this option.
 */
struct AxisymmetricIntegrationOptions {
  static constexpr RealT full_revolution = 2.0 * std::numbers::pi_v<RealT>;  ///< Angular extent of a full revolution.
  bool enabled = false;  ///< Whether to replace Cartesian line measure with revolved surface measure.
  RadialComponent radial_component =
      RadialComponent::X;                   ///< Radius component of the two-dimensional current spatial coordinates.
  RealT angular_measure = full_revolution;  ///< Positive finite angular extent, in radians.

  /** @brief Check whether radial_component and angular_measure define a valid axisymmetric measure.
   * @param radial_component Coordinate component supplying radius.
   * @param angular_measure Angular extent in radians.
   * @return True when radial_component is X or Y and angular_measure is positive and finite. */
  TRIBOL_HOST_DEVICE static bool isValidSettings( RadialComponent radial_component, RealT angular_measure )
  {
    return ( radial_component == RadialComponent::X || radial_component == RadialComponent::Y ) &&
           std::isfinite( angular_measure ) && angular_measure > 0.0;
  }

  /** @brief Check whether radial_component and angular_measure are valid when enabled. */
  TRIBOL_HOST_DEVICE bool isValid() const { return !enabled || isValidSettings( radial_component, angular_measure ); }

  /** @brief Compare all axisymmetric integration options. @param other Options to compare with this one. */
  TRIBOL_HOST_DEVICE bool operator==( const AxisymmetricIntegrationOptions& other ) const
  {
    return enabled == other.enabled && radial_component == other.radial_component &&
           angular_measure == other.angular_measure;
  }
};

/** @example mfem_axisymmetric_rings.cpp
 * Two concentric rings in axisymmetric Common Plane contact. The example compares the radial force and contact CFL
 * vote for equivalent meridional and physical trace coefficients. See ContactCflElement for the coefficient definition.
 */

/** @brief Surface measure already included in a registered contact trace coefficient. */
enum class ContactCflTraceMeasure
{
  PhysicalSurface,   ///< Coefficient already includes the contact integration measure.
  MeridionalSurface  ///< Coefficient includes line measure; apply the quadrature point's revolved measure factor.
};

/** @brief Integration convention for contact CFL data, shared by all elements of a registered mesh.
 *
 * PhysicalSurface data includes the contact integration measure in the registered coefficient. The calculator uses
 * it with the penalty stiffness directly. For axisymmetric MeridionalSurface data, the coefficient uses contact edge
 * length and axisymmetric volume mass, so the calculator also applies angular_measure * r at the contact point.
 * Mass and contact forces must use the same angular normalization. See ContactCflElement for the definition and CFL
 * formula. This estimate holds contact geometry fixed. The @ref mfem_axisymmetric_rings.cpp "two-ring example"
 * shows how to register equivalent coefficients with both trace measures.
 */
struct ContactCflDataConvention {
  ContactCflTraceMeasure trace_measure = ContactCflTraceMeasure::PhysicalSurface;  ///< Registered trace measure.
  AxisymmetricIntegrationOptions integration_measure{};  ///< Contact measure covered by the registered data.

  /** @brief Check the registered measure convention and integration settings. @return True for supported settings. */
  TRIBOL_HOST_DEVICE bool isValid() const
  {
    return ( trace_measure == ContactCflTraceMeasure::PhysicalSurface ||
             trace_measure == ContactCflTraceMeasure::MeridionalSurface ) &&
           integration_measure.isValid();
  }

  /** @brief Check compatibility with current contact integration settings.
   * @param measure Current contact integration measure. @return Whether enabled measure settings match. */
  TRIBOL_HOST_DEVICE bool matches( const AxisymmetricIntegrationOptions& measure ) const
  {
    return integration_measure.enabled == measure.enabled && ( !measure.enabled || integration_measure == measure );
  }

  /** @brief Compare registered conventions. @param other Settings to compare. @return Whether conventions match. */
  TRIBOL_HOST_DEVICE bool operator==( const ContactCflDataConvention& other ) const
  {
    return trace_measure == other.trace_measure && matches( other.integration_measure );
  }
};

/*!
 * \brief Coupling scheme parameters struct
 */
struct Parameters {
  RealT binning_proximity_scale =
      4.0;  ///< Element length multiplier for coarse binning and proximity detection inclusion.
  RealT overlap_area_frac = 1.0e-8;  ///< Ratio of overlap area to largest face area for contact inclusion.
  RealT gap_tol_ratio = 1.0e-12;     ///< Ratio for determining tolerance for active contact gaps.
  // RealT gap_tied_tol = 0.1;          ///< Ratio for determining max separation tied contact can support
  RealT len_collapse_ratio = 1.0e-8;  ///< Ratio of face length providing topology collapse length tolerance.
  RealT projection_ratio = 1.0e-10;   ///< Ratio for defining nonzero projections.
  RealT auto_contact_pen_frac =
      0.95;  ///< Max allowable interpenetration as percent of element thickness for contact candidacy.
  RealT timestep_pen_frac = 3.0e-1;  ///< Allowed penetration as a fraction of element thickness for timestep voting.
  /// Dimensionless explicit-integrator stability factor for CFL limits (2.0 for central difference).
  RealT explicit_integrator_stability_factor = 2.0;
  TimestepCriteria timestep_criteria{};  ///< Active timestep criteria when enable_timestep_vote is true.

  int vis_cycle_incr = 100;           ///< Frequency for visualizations dumps
  VisType vis_type = VIS_NONE;        ///< Type of interface physics visualization output
  bool enable_timestep_vote = false;  ///< True if host-code desires the timestep vote to be calculated and returned

  bool auto_interpen_check = false;  ///< True if the auto-contact interpenetration check is used for full-overlap pairs

  RealT auto_contact_len_scale_factor;  ///< Scale factor applied to element thickness for auto contact length scale

  // Interpenetration check for auto-contact. If true, this will check a full-overlap
  // face-pair configuration in the computational geoemtry routines to preclude
  // auto-contact of opposite sides of thin structures/plates. If the full-overlap
  // interpenetration kinematic gap is more than the smallest thickness of the
  // constituent face elements, then we don't consider the face-pair a contact candidate.
  // Note, auto-contact will require registration of element thicknesses.
  bool auto_contact_check = false;  ///< True if auto-contact checks should be enabled

  EnforcementLocation enforcement_location =
      EnforcementLocation::QuadraturePoint;   ///< Defaults to quadrature-point enforcement
  bool use_common_plane_formulation = false;  ///< Opt in to composed MFEM Common Plane assembly.
  bool common_plane_compute_jacobian = true;  ///< Whether the Common Plane formulation calculates df_dx.
  /// Requested polynomial degree to integrate exactly.
  /// The default (5) corresponds to a three-point Gauss-Legendre rule in 1D.
  int quadrature_order = 5;
  AxisymmetricIntegrationOptions axisymmetric_integration{};  ///< Optional meridional surface-of-revolution measure.
  bool use_quadrature_subdivision =
      false;  ///< Use pair-local quadrature subdivision instead of LOR on quadratic edges.
  int num_quadrature_subdivisions = default_num_quadrature_subdivisions;  ///< Uniform subelements per quadratic edge.
  RealT residual_gap = 0.0;  ///< Nonnegative gap constraint; positive values enforce separation.
};

}  // namespace tribol

#endif /* SRC_TRIBOL_COMMON_PARAMETERS_HPP_ */
