// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/physics/NodalEnergyMortar.hpp"
#include "tribol/physics/QuadraturePointEnergyMortar.hpp"
#include "tribol/physics/ContactFormulationFactory.hpp"
#include "tribol/mesh/CouplingScheme.hpp"
#include "tribol/common/Parameters.hpp"
#include "tribol/search/CoarseSearchFactory.hpp"
#include "tribol/search/ProjectedEdgeSearch.hpp"
#include "tribol/integ/IntegrationMeasure.hpp"
#include "tribol/integ/QuadratureRuleGeneratorFactory.hpp"
#include "tribol/integ/SubdividedPairQuadratureRuleGenerator.hpp"
#include "tribol/geom/CommonPlaneQuadraticEdgeProjection.hpp"
#include "tribol/geom/QuadraticEdgeGeometry.hpp"
#include "tribol/geom/SmoothedProjectedEdgeMapping.hpp"

#include <utility>
#include "axom/slic/interface/slic.hpp"
#include "axom/slic/interface/slic_macros.hpp"
#include "tribol/geom/OffsetGap.hpp"
#include "tribol/physics/CommonPlaneFormulation.hpp"
#include "tribol/enforcement/PairPenalty.hpp"
#include "tribol/enforcement/PenaltyStiffness.hpp"

namespace tribol {

#ifdef BUILD_REDECOMP
namespace {
template <ExecutionMode Exec>
std::unique_ptr<ContactFormulation> createCommonPlane( CouplingScheme* cs );
#ifdef TRIBOL_USE_ENZYME
template <ExecutionMode Exec>
std::unique_ptr<ContactFormulation> createEnergyMortar( CouplingScheme* cs );
#endif
}  // namespace
#endif

std::unique_ptr<ContactFormulation> createContactFormulation( CouplingScheme* cs )
{
  if ( !cs ) {
    SLIC_ERROR_ROOT( "User must register coupling scheme prior to calling createContactFormulation" );
    return nullptr;
  }

  if ( !detail::validateAxisymmetricIntegration( *cs, cs->getParameters().axisymmetric_integration ) ) {
    return nullptr;
  }

  if ( cs->getContactMethod() == COMMON_PLANE && cs->getParameters().use_common_plane_formulation ) {
    if ( !detail::validateCommonPlaneFormulation( *cs, cs->getParameters().common_plane_compute_jacobian ) ) {
      return nullptr;
    }
#ifdef BUILD_REDECOMP
    return dispatchExecutionMode( cs->getExecutionMode(),
                                  [&]<ExecutionMode Exec>() { return createCommonPlane<Exec>( cs ); } );
#endif
  }

  if ( cs->getContactMethod() == ENERGY_MORTAR ) {
#if defined( TRIBOL_USE_ENZYME ) && defined( BUILD_REDECOMP )
    return dispatchExecutionMode( cs->getExecutionMode(),
                                  [&]<ExecutionMode Exec>() { return createEnergyMortar<Exec>( cs ); } );
#else
    SLIC_ERROR_ROOT( "ENERGY_MORTAR requires Enzyme and redecomp to be built." );
    return nullptr;
#endif
  }

  return nullptr;
}

namespace detail {
bool validateAxisymmetricIntegration( CouplingScheme& cs, const AxisymmetricIntegrationOptions& options )
{
  if ( !options.enabled ) {
    return true;
  }
  if ( !options.isValid() ) {
    SLIC_ERROR_ROOT(
        "Axisymmetric integration requires radial component 0 or 1 and a positive finite angular measure." );
    return false;
  }
#ifdef BUILD_REDECOMP
  if ( !cs.usesContactFormulation() || !cs.hasMfemData() ) {
    SLIC_ERROR_ROOT( "Axisymmetric integration requires MFEM Energy Mortar or opted-in Common Plane contact." );
    return false;
  }
  const auto& space = *cs.getMfemMeshData()->GetParentCoords().ParFESpace();
  if ( space.GetParMesh()->Dimension() != 2 || space.GetParMesh()->SpaceDimension() != 2 || space.GetVDim() != 2 ) {
    SLIC_ERROR_ROOT( "Axisymmetric integration requires two-dimensional meridional coordinates and mesh." );
    return false;
  }
  if ( cs.getParameters().enable_timestep_vote && cs.getParameters().timestep_criteria.contact_cfl ) {
    const auto& data = *cs.getMfemMeshData();
    if ( !data.HasContactCfl() || !data.GetContactCflConvention().isValid() ||
         !data.GetContactCflConvention().matches( options ) ) {
      SLIC_ERROR_ROOT( "Axisymmetric contact CFL requires registered data with compatible integration settings." );
      return false;
    }
  }
  return true;
#else
  (void)cs;
  SLIC_ERROR_ROOT( "Axisymmetric integration requires Redecomp." );
  return false;
#endif
}

bool validateCommonPlaneFormulation( CouplingScheme& cs, bool compute_jacobian )
{
#ifndef TRIBOL_USE_ENZYME
  if ( compute_jacobian ) {
    SLIC_ERROR_ROOT( "Common Plane Jacobian calculation requires Enzyme." );
    return false;
  }
#else
  (void)compute_jacobian;
#endif
#ifdef BUILD_REDECOMP
  const auto& options = cs.getEnforcementOptions().penalty_options;
  const bool element_penalty = options.kinematic_calc_set && options.kinematic_calculation == KINEMATIC_ELEMENT;
  if ( cs.getContactMethod() != COMMON_PLANE || !cs.hasMfemData() || cs.getContactModel() != FRICTIONLESS ||
       cs.getEnforcementMethod() != PENALTY ||
       cs.getParameters().enforcement_location != EnforcementLocation::QuadraturePoint ||
       cs.getContactCase() == TIED_NORMAL || cs.getContactCase() == TIED_FULL || !options.kinematic_calc_set ||
       ( options.kinematic_calculation != KINEMATIC_CONSTANT && !element_penalty ) || !options.constraint_type_set ||
       options.constraint_type != KINEMATIC ||
       ( options.rate_calc_set && options.rate_calculation != NO_RATE_PENALTY ) ) {
    SLIC_ERROR_ROOT( "Common Plane requires MFEM frictionless common-plane kinematic penalty at quadrature points." );
    return false;
  }
  const auto& data = *cs.getMfemMeshData();
  const int order = data.GetParentCoords().ParFESpace()->FEColl()->GetOrder();
  const bool uses_quadratic_subdivision = order == 2 && cs.getParameters().use_quadrature_subdivision;
  if ( data.GetParentCoords().ParFESpace()->GetParMesh()->SpaceDimension() != 2 ||
       data.GetParentCoords().ParFESpace()->GetVDim() != 2 || order < 1 ||
       ( order > 1 && !uses_quadratic_subdivision && data.GetLORMesh() == nullptr ) ) {
    SLIC_ERROR_ROOT(
        "Common Plane supports only 2D linear, LOR-subdivided higher-order, or subdivided quadratic "
        "coordinates." );
    return false;
  }
  if ( element_penalty ) {
    if ( !data.HasReferenceCoords() ) {
      SLIC_ERROR_ROOT( "Common Plane element penalty requires registerMfemReferenceCoords()." );
      return false;
    }
    if ( !data.HasElemThickness() || !data.HasMaterialModulus() ) {
      SLIC_ERROR_ROOT(
          "Common Plane element penalty requires thickness and material modulus on the active mesh. "
          "Call setMfemKinematicElementPenalty() to initialize them or updateMfemMaterialModulus() "
          "after changing the LOR refinement factor." );
      return false;
    }
  } else {
    const auto* penalty1 = data.GetMesh1KinematicConstantPenalty();
    const auto* penalty2 = data.GetMesh2KinematicConstantPenalty();
    if ( !penalty1 || !penalty2 || !isValidPenaltyStiffness( *penalty1 ) || !isValidPenaltyStiffness( *penalty2 ) ) {
      SLIC_ERROR_ROOT( "Common Plane requires positive finite mesh penalties." );
      return false;
    }
  }
  if ( cs.getParameters().residual_gap != 0.0 ||
       cs.getParameters().quadrature_order < minimum_supported_quadrature_order ||
       cs.getParameters().quadrature_order > maximum_supported_quadrature_order ||
       cs.getParameters().num_quadrature_subdivisions < min_num_quadrature_subdivisions ||
       cs.getParameters().num_quadrature_subdivisions > max_num_quadrature_subdivisions ) {
    SLIC_ERROR_ROOT( "Common Plane requires zero residual gap, quadrature order "
                     << minimum_supported_quadrature_order << "-" << maximum_supported_quadrature_order
                     << ", and num_quadrature_subdivisions " << min_num_quadrature_subdivisions << "-"
                     << max_num_quadrature_subdivisions << "." );
    return false;
  }
  return true;
#else
  (void)cs;
  SLIC_ERROR_ROOT( "Common Plane requires Redecomp." );
  return false;
#endif
}
}  // namespace detail

#ifdef BUILD_REDECOMP
namespace {
/** @brief Dispatch a 2D formulation factory callback with Cartesian or Axisymmetric integration measure.
 * @tparam Create Callable accepting the concrete integration measure by const reference.
 * @param options Axisymmetric integration options from the coupling scheme.
 * @param create Callback invoked once with CartesianIntegrationMeasure or AxisymmetricIntegrationMeasure.
 * @return Callback result. */
template <typename Create>
decltype( auto ) dispatchIntegrationMeasure( const AxisymmetricIntegrationOptions& options, Create&& create )
{
  if ( options.enabled ) {
    return std::forward<Create>( create )(
        AxisymmetricIntegrationMeasure{ options.radial_component, options.angular_measure } );
  }
  return std::forward<Create>( create )( CartesianIntegrationMeasure{} );
}

/** @brief Construct the coarse and refined searches from the coupling scheme's current settings.
 * @tparam Exec Execution mode for both searches.
 * @param cs Coupling scheme supplying spatial dimension, binning settings, gap offset, and contact case.
 * @return Pair-list builder owning both searches. */
template <ExecutionMode Exec>
PairListBuilder makePairListBuilder( CouplingScheme& cs )
{
  return { createCoarseSearch( cs.spatialDim(), cs.getBinningMethod(), Exec, cs.getEffectiveBinningProximityScale(),
                               cs.getParameters().residual_gap ),
           std::make_unique<ProjectedEdgeSearch>( Exec, cs.getContactCase() == AUTO ) };
}

/**
 * @brief Construct Common Plane after geometry, quadrature, and residual basis selection.
 * @tparam Exec Concrete execution mode for search, evaluation, and assembly.
 * @tparam ResidualBasis Basis used to distribute traction to both element residuals.
 * @tparam PairRuleGenerator Configured quadrature generator for the selected geometry.
 * @tparam PenaltyCalculation Configured calculation supplying pair stiffnesses.
 * @param cs Validated scheme owning MFEM transfer data and search settings.
 * @param rule_generator Quadrature generator retained by the formulation.
 * @param penalty Configured penalty calculation retained by the formulation.
 * @return Formulation configured for residual-only or residual-and-Jacobian output.
 */
template <ExecutionMode Exec, typename ResidualBasis, typename PairRuleGenerator, typename PenaltyCalculation>
std::unique_ptr<ContactFormulation> createCommonPlaneForRuleGenerator( CouplingScheme* cs,
                                                                       PairRuleGenerator rule_generator,
                                                                       PenaltyCalculation penalty )
{
  auto pair_builder = makePairListBuilder<Exec>( *cs );
  std::optional<TimestepSettings> timestep_settings;
  if ( cs->getParameters().enable_timestep_vote ) {
    timestep_settings = detail::makeTimestepSettings( *cs );
  }
  if ( cs->getParameters().common_plane_compute_jacobian ) {
#ifdef TRIBOL_USE_ENZYME
    return std::make_unique<CommonPlaneFormulation<Exec, PairRuleGenerator, CommonPlaneGap, ResidualAndJacobian,
                                                   ResidualBasis, PenaltyCalculation>>(
        std::move( rule_generator ), std::move( penalty ), CommonPlaneGap{},
        ResidualAndJacobian{ *cs->getMfemMeshData(), *cs->getMfemJacobianData() }, std::move( pair_builder ),
        timestep_settings );
#else
    SLIC_ERROR_ROOT( "Common Plane Jacobian calculation requires Enzyme." );
    return nullptr;
#endif
  }
  return std::make_unique<
      CommonPlaneFormulation<Exec, PairRuleGenerator, CommonPlaneGap, ResidualOnly, ResidualBasis, PenaltyCalculation>>(
      std::move( rule_generator ), std::move( penalty ), CommonPlaneGap{}, ResidualOnly{ *cs->getMfemMeshData() },
      std::move( pair_builder ), timestep_settings );
}

/**
 * @brief Build Common Plane with the requested residual evaluation and current search settings.
 * @tparam Exec Concrete execution mode for the searches and evaluator kernels.
 * @param cs Validated scheme owning displacement and Jacobian-transfer data.
 * @return Formulation owning its searches and reference-rule configuration.
 */
template <ExecutionMode Exec>
std::unique_ptr<ContactFormulation> createCommonPlane( CouplingScheme* cs )
{
  if ( cs->getParameters().common_plane_compute_jacobian && !cs->hasMfemJacobianData() ) {
    SLIC_ERROR_ROOT( "Common Plane requires parent Jacobian transfer data." );
    return nullptr;
  }
  const auto& data = *cs->getMfemMeshData();
  const auto& parent_space = *data.GetParentCoords().ParFESpace();
  const int coordinate_order = parent_space.FEColl()->GetOrder();
  const bool uses_quadratic_subdivision = coordinate_order == 2 && cs->getParameters().use_quadrature_subdivision;
  const auto make_formulation = [&]( auto penalty ) {
    return dispatchIntegrationMeasure( cs->getParameters().axisymmetric_integration, [&]( const auto& measure ) {
      return createWithQuadratureRuleGenerator(
          cs->getParameters().quadrature_order, CommonPlaneEdgeMapping{}, measure,
          [&]( auto linear_rule_generator ) -> std::unique_ptr<ContactFormulation> {
            if ( !uses_quadratic_subdivision ) {
              return createCommonPlaneForRuleGenerator<Exec, BasisFunction<EDGE, LINEAR_LAGRANGE>>(
                  cs, std::move( linear_rule_generator ), penalty );
            }
            // Pair points on the quadratic edges themselves so each pair is separated along its stored common-plane
            // normal; the traction along that normal then conserves angular momentum.
            using SubdividedRuleGenerator =
                SubdividedPairQuadratureRuleGenerator<QuadraticEdgeGeometry, decltype( linear_rule_generator ),
                                                      max_num_quadrature_subdivisions,
                                                      CommonPlaneQuadraticEdgeProjection>;
            return createCommonPlaneForRuleGenerator<Exec, BasisFunction<EDGE, QUADRATIC_LAGRANGE>>(
                cs,
                SubdividedRuleGenerator{ cs->getParameters().num_quadrature_subdivisions,
                                         std::move( linear_rule_generator ) },
                penalty );
          } );
    } );
  };
  if ( cs->getEnforcementOptions().penalty_options.kinematic_calculation == KINEMATIC_ELEMENT ) {
    return make_formulation( SeriesElementPairPenalty{ parent_space.GetComm() } );
  }
  const auto* scale1 = data.GetMesh1KinematicPenaltyScale();
  const auto* scale2 = data.GetMesh2KinematicPenaltyScale();
  return make_formulation( ConstantPairPenalty::fromMeshStiffnesses(
      *data.GetMesh1KinematicConstantPenalty(), *data.GetMesh2KinematicConstantPenalty(), SeriesPenaltyStiffness{},
      scale1 ? *scale1 : 1.0, scale2 ? *scale2 : 1.0 ) );
}

#ifdef TRIBOL_USE_ENZYME
template <ExecutionMode Exec, typename PairRuleGenerator>
std::unique_ptr<ContactFormulation> createEnergyMortarForRuleGenerator( CouplingScheme* cs,
                                                                        PairRuleGenerator rule_generator )
{
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(), "ENERGY_MORTAR requires MFEM mesh data." );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemJacobianData(), "ENERGY_MORTAR requires MFEM Jacobian data." );

  const auto residual_gap = cs->getParameters().residual_gap;
  const bool use_penalty = cs->getEnforcementMethod() == PENALTY;
  const auto& data = *cs->getMfemMeshData();
  const RealT penalty = use_penalty
                            ? detail::checkedPenaltyStiffness( AveragePenaltyStiffness{}.computeEffectiveStiffness(
                                  detail::checkedPenaltyStiffness( *data.GetMesh1KinematicConstantPenalty() ),
                                  detail::checkedPenaltyStiffness( *data.GetMesh2KinematicConstantPenalty() ) ) )
                            : 0.0;
  auto pair_builder = makePairListBuilder<Exec>( *cs );
  if ( cs->getParameters().enforcement_location == EnforcementLocation::QuadraturePoint ) {
    return std::make_unique<QuadraturePointEnergyMortar<Exec, PairRuleGenerator, OffsetGap<OpposingNormalGap>>>(
        data, *cs->getMfemJacobianData(), std::move( rule_generator ), penalty,
        OffsetGap{ OpposingNormalGap{}, residual_gap }, std::move( pair_builder ) );
  }
  SLIC_ERROR_ROOT_IF( !cs->hasMfemSubmeshData(), "Nodal Energy Mortar requires pressure/gap data." );
  if ( use_penalty ) {
    return std::make_unique<
        NodalEnergyMortar<Exec, PairRuleGenerator, OffsetGap<OpposingNormalGap>, NodalPenaltyEnforcement>>(
        data, *cs->getMfemSubmeshData(), *cs->getMfemJacobianData(), std::move( rule_generator ),
        OffsetGap{ OpposingNormalGap{}, residual_gap }, NodalPenaltyEnforcement{ penalty }, std::move( pair_builder ) );
  }
  return std::make_unique<
      NodalEnergyMortar<Exec, PairRuleGenerator, OffsetGap<OpposingNormalGap>, NodalLagrangeMultiplierEnforcement>>(
      data, *cs->getMfemSubmeshData(), *cs->getMfemJacobianData(), std::move( rule_generator ),
      OffsetGap{ OpposingNormalGap{}, residual_gap }, NodalLagrangeMultiplierEnforcement{}, std::move( pair_builder ) );
}

template <ExecutionMode Exec>
std::unique_ptr<ContactFormulation> createEnergyMortar( CouplingScheme* cs )
{
  if ( !cs->hasMfemData() ) {
    SLIC_ERROR_ROOT( "ENERGY_MORTAR requires MFEM mesh data." );
    return nullptr;
  }
  if ( cs->getEnforcementMethod() == PENALTY ) {
    const auto& options = cs->getEnforcementOptions().penalty_options;
    const auto& data = *cs->getMfemMeshData();
    if ( !options.kinematic_calc_set || !data.GetMesh1KinematicConstantPenalty() ||
         !data.GetMesh2KinematicConstantPenalty() ) {
      return nullptr;
    }
    if ( options.kinematic_calculation != KINEMATIC_CONSTANT ) {
      SLIC_ERROR_ROOT( "Energy Mortar requires constant penalty stiffness." );
      return nullptr;
    }
  } else if ( cs->getEnforcementMethod() != LAGRANGE_MULTIPLIER ||
              cs->getParameters().enforcement_location != EnforcementLocation::Nodal ) {
    SLIC_ERROR_ROOT( "Energy Mortar requires penalty enforcement or nodal Lagrange multipliers." );
    return nullptr;
  }
  return dispatchIntegrationMeasure( cs->getParameters().axisymmetric_integration, [&]( const auto& measure ) {
    return createWithQuadratureRuleGenerator(
        cs->getParameters().quadrature_order, SmoothedProjectedEdgeMapping{}, measure,
        [&]( auto rule_generator ) -> std::unique_ptr<ContactFormulation> {
          return createEnergyMortarForRuleGenerator<Exec>( cs, std::move( rule_generator ) );
        } );
  } );
}

#endif  // TRIBOL_USE_ENZYME
}  // namespace
#endif  // BUILD_REDECOMP

}  // namespace tribol
