// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Opt-in composed Common Plane contact formulation, separate from the legacy response path.
 */
#ifndef SRC_TRIBOL_PHYSICS_COMMONPLANEFORMULATION_HPP_
#define SRC_TRIBOL_PHYSICS_COMMONPLANEFORMULATION_HPP_

#include <optional>
#include <utility>

#include "tribol/config.hpp"
#include "tribol/enforcement/PairPenalty.hpp"
#include "tribol/geom/CommonPlaneGap.hpp"
#include "tribol/integ/BasisFunction.hpp"
#include "tribol/assembly/AssemblePairs.hpp"
#include "tribol/physics/integrals/PairIntegrals.hpp"
#include "tribol/physics/ContactFormulation.hpp"
#include "tribol/physics/timestep/TimestepCalculator.hpp"
#include "tribol/search/PairListBuilder.hpp"

namespace tribol {

/**
 * @brief Constant-penalty Common Plane traction along the generated rule's integration-surface normal, with activation
 * determined by the configured gap.
 *
 * The rule generator pairs the two element points along the integration-surface normal n and stores n with the point.
 * When the pair is separated exactly along n, as with linear edges or quadratic edges projected by
 * CommonPlaneQuadraticEdgeProjection, the traction is parallel to the separation of its application points and the
 * integrated residual has no net moment.
 * @tparam GapDefinition Geometric or offset common-plane gap.
 */
template <typename GapDefinition = CommonPlaneGap>
struct CommonPlanePenaltyTraction {
  RealT penalty;        ///< Fixed penalty stiffness per unit overlap measure.
  GapDefinition gap{};  ///< Owned gap configuration.

  /** @brief Empty tag carrying the pair's element geometry types without storing geometry data. */
  template <typename Geometry1, typename Geometry2>
  struct PairGeometryData {};

  /**
   * @brief Prepare an empty geometry tag for the current pair.
   * @tparam Geometry1 First surface-element geometry type.
   * @tparam Geometry2 Second surface-element geometry type.
   * @param geometry1 First current surface-element geometry, unused.
   * @param geometry2 Second current surface-element geometry, unused.
   * @return Empty pair geometry tag.
   */
  template <typename Geometry1, typename Geometry2>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE PairGeometryData<Geometry1, Geometry2> computePairGeometryData(
      const Geometry1& TRIBOL_UNUSED_PARAM( geometry1 ), const Geometry2& TRIBOL_UNUSED_PARAM( geometry2 ) ) const
  {
    return {};
  }

  /**
   * @brief Compute penalty traction along the integration-surface normal; zero gap retains the compressive-side
   * derivative.
   * @tparam Geometry1 First surface-element geometry type.
   * @tparam Geometry2 Second surface-element geometry type.
   * @param point1 Physical point on geometry1.
   * @param point2 Physical point on geometry2.
   * @param parametric_coords1 Element parametric coordinate on geometry1, unused.
   * @param parametric_coords2 Element parametric coordinate on geometry2, unused.
   * @param normal Unit integration-surface normal along which the rule paired the two points.
   * @param pair_geometry_data Empty pair geometry tag, unused.
   * @return Active compressive traction penalty * gap * normal; separated points return inactive.
   */
  template <typename Geometry1, typename Geometry2>
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE QuadraturePointValue<MdArray<RealT, Geometry1::spatial_dim>>
  computeTractionAtQuadraturePoint(
      const typename Geometry1::Point& point1, const typename Geometry2::Point& point2,
      MdSpan<const RealT, Geometry1::parametric_dim> TRIBOL_UNUSED_PARAM( parametric_coords1 ),
      MdSpan<const RealT, Geometry2::parametric_dim> TRIBOL_UNUSED_PARAM( parametric_coords2 ),
      const typename Geometry1::Vector& normal,
      const PairGeometryData<Geometry1, Geometry2>& TRIBOL_UNUSED_PARAM( pair_geometry_data ) ) const
  {
    static_assert( Geometry1::spatial_dim == Geometry2::spatial_dim );
    const RealT point_gap = gap.computeGap( point1, point2, normal );
    if ( point_gap > 0.0 ) {
      return {};
    }
    QuadraturePointValue<MdArray<RealT, Geometry1::spatial_dim>> result;
    result.active = true;
    const RealT pressure = penalty * point_gap;
    for ( IndexT d = 0; d < Geometry1::spatial_dim; ++d ) {
      result.value[d] = pressure * normal[d];
    }
    return result;
  }

  /**
   * @brief Compute the contact normal, contact activation, and penalty stiffness at one quadrature point for
   * TimestepCalculator::compute().
   *
   * A separated point has valid geometry and an inactive penalty constraint. Its relative velocity can still limit
   * the timestep if the projected gap would exceed the allowed penetration.
   *
   * @tparam Geometry1 First surface-element geometry type.
   * @tparam Geometry2 Second surface-element geometry type.
   * @param point1 Physical point on geometry1.
   * @param point2 Physical point on geometry2.
   * @param parametric_coords1 Element parametric coordinate on geometry1, unused.
   * @param parametric_coords2 Element parametric coordinate on geometry2, unused.
   * @param normal Unit integration-surface normal along which the rule paired the two points.
   * @param pair_geometry_data Empty pair geometry tag, unused.
   * @return Contact normal, contact activation, and penalty stiffness per unit overlap measure.
   */
  template <typename Geometry1, typename Geometry2>
  TRIBOL_HOST_DEVICE QuadraturePointTimestepData computeTimestepDataAtQuadraturePoint(
      const typename Geometry1::Point& point1, const typename Geometry2::Point& point2,
      MdSpan<const RealT, Geometry1::parametric_dim> TRIBOL_UNUSED_PARAM( parametric_coords1 ),
      MdSpan<const RealT, Geometry2::parametric_dim> TRIBOL_UNUSED_PARAM( parametric_coords2 ),
      const typename Geometry1::Vector& normal,
      const PairGeometryData<Geometry1, Geometry2>& TRIBOL_UNUSED_PARAM( pair_geometry_data ) ) const
  {
    static_assert( Geometry1::spatial_dim == Geometry2::spatial_dim );
    QuadraturePointTimestepData timestep_data;
    const RealT point_gap = gap.computeGap( point1, point2, normal );
    timestep_data.valid = true;
    timestep_data.penalty_active = point_gap <= 0.0;
    timestep_data.penalty_stiffness = penalty;
    for ( IndexT d = 0; d < Geometry1::spatial_dim; ++d ) {
      timestep_data.contact_normal[d] = normal[d];
    }
    return timestep_data;
  }
};

#ifdef BUILD_REDECOMP

namespace detail {

/**
 * @brief Make a Common Plane traction integral using the prepared stiffness for each pair.
 *
 * NVCC requires factory types captured by extended device lambdas to be accessible outside their enclosing class.
 * @tparam PairRuleGenerator Generates the physical quadrature for the current geometries.
 * @tparam GapDefinition Gap definition used for traction and timestep voting.
 * @tparam ResidualBasis Finite-element basis used to weight traction on both elements.
 * @tparam StiffnessView Device-accessible reader indexed by position in the pair list.
 */
template <typename PairRuleGenerator, typename GapDefinition, typename ResidualBasis, typename StiffnessView>
struct CommonPlanePairIntegralFactory {
  /// Traction integral used for residual and timestep evaluation.
  using PairIntegral =
      PairTractionIntegral<PairRuleGenerator, CommonPlanePenaltyTraction<GapDefinition>, ResidualBasis>;

  PairRuleGenerator rule_generator;  ///< Generates the physical quadrature for the current geometries.
  GapDefinition gap;                 ///< Gap definition used for traction and timestep voting.
  StiffnessView stiffness;           ///< Prepared stiffnesses used by residual and timestep evaluation.

  /**
   * @brief Construct the integral for one element pair.
   * @param pair_index Index in the refined pair list.
   * @return Integral using the prepared stiffness for this pair.
   */
  TRIBOL_HOST_DEVICE PairIntegral operator()( IndexT pair_index ) const
  {
    return { rule_generator, { stiffness[pair_index], gap } };
  }
};

}  // namespace detail

/**
 * @brief Common Plane pair search followed by the configured residual evaluation and assembly.
 *
 * Uses PairTractionIntegral with CommonPlanePenaltyTraction and the configured residual basis on both edges.
 * @tparam Exec Concrete execution mode for search, evaluation, and assembly kernels.
 * @tparam PairRuleGenerator Generates quadrature points, physical weights, and integration-surface normals for the
 * current edge pair.
 * @tparam GapDefinition Geometric or offset common-plane gap.
 * @tparam ResidualOutputs Either ResidualOnly or ResidualAndJacobian in assembly/AssemblePairs.hpp
 * @tparam ResidualBasis Finite-element basis used to weight traction on both edges.
 * @tparam PenaltyCalculation Provides prepare<Exec>(pairs, mesh1, mesh2). A successful result owns any stiffness
 * storage and provides a device-accessible view indexed by position in the pair list.
 */
template <ExecutionMode Exec, typename PairRuleGenerator, typename GapDefinition, typename ResidualOutputs,
          typename ResidualBasis = BasisFunction<EDGE, LINEAR_LAGRANGE>,
          typename PenaltyCalculation = ConstantPairPenalty>
class CommonPlaneFormulation final : public ContactFormulation {
 public:
  /**
   * @brief Store the quadrature and traction configuration, residual output mode, pair search, and timestep settings.
   * @param rule_generator Configured pair quadrature generator, retained by value.
   * @param penalty Calculation that supplies the fixed stiffness for each pair.
   * @param gap Configured common-plane gap, retained by value.
   * @param residual_outputs Configured residual output mode (ResidualOnly or ResidualAndJacobian), retained by value.
   * @param pair_builder Owned pair search composition.
   * @param timestep_settings Optional timestep voting settings (std::nullopt disables timestep voting).
   */
  CommonPlaneFormulation( PairRuleGenerator rule_generator, PenaltyCalculation penalty, GapDefinition gap,
                          ResidualOutputs residual_outputs, PairListBuilder pair_builder,
                          std::optional<TimestepSettings> timestep_settings = std::nullopt )
      : rule_generator_( std::move( rule_generator ) ),
        gap_( std::move( gap ) ),
        penalty_( std::move( penalty ) ),
        residual_outputs_( std::move( residual_outputs ) ),
        pair_builder_( std::move( pair_builder ) ),
        timestep_settings_( timestep_settings )
  {
  }

  /**
   * @brief Compute the Common Plane residual outputs for the configured ResidualOutputs mode, plus an allowable
   * timestep when requested.
   * @param mesh1 Current first mesh.
   * @param mesh2 Current second mesh.
   * @param inputs Per-call timestep request and optional incoming simulation timestep for velocity-projection voting.
   * @return Owned residual outputs and, when requested, the minimum timestep vote. Positive infinity means no
   * criterion limited the timestep. On voting failure time_step is empty and time_step_failed is true.
   * Invalid penalty data leaves all outputs empty.
   */
  ContactFormulationResult computeNodalResiduals( MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                                  const ContactFormulationInputs& inputs ) const override
  {
    const auto pairs = pair_builder_.build( mesh1, mesh2 );
    const auto prepared_penalty = penalty_.template prepare<Exec>( pairs, mesh1, mesh2 );
    if ( !prepared_penalty ) {
      return {};
    }
    const auto stiffness = prepared_penalty->view();
    const detail::CommonPlanePairIntegralFactory<PairRuleGenerator, GapDefinition, ResidualBasis, decltype( stiffness )>
        make_pair_integral{ rule_generator_, gap_, stiffness };
    auto result = residual_outputs_.template computeResidual<Exec>( pairs, mesh1, mesh2, make_pair_integral );
    if ( inputs.compute_time_step ) {
      if ( !timestep_settings_.has_value() ) {
        SLIC_ERROR(
            "CommonPlaneFormulation::computeNodalResiduals(): compute_time_step requires timestep settings. "
            "Enable timestep voting via enableTimestepVote() before constructing the formulation." );
        result.time_step_failed = true;
      } else {
        result.time_step = TimestepCalculator( *timestep_settings_ )
                               .template compute<Exec>( pairs, mesh1, mesh2, make_pair_integral, inputs.dt );
        result.time_step_failed = !result.time_step.has_value();
      }
    }
    return result;
  }

 private:
  const PairRuleGenerator rule_generator_;  ///< Supplies quadrature points and weights for pair integration.
  const GapDefinition gap_;                 ///< Supplies the gap definition for traction and timestep voting.
  const PenaltyCalculation penalty_;        ///< Supplies a stiffness for each pair.
  const ResidualOutputs residual_outputs_;  ///< Owns the selected assembly behavior -- residual or residual + jacobian
  PairListBuilder pair_builder_;            ///< Owned search composition.
  std::optional<TimestepSettings> timestep_settings_;  ///< Present when allowable timestep voting is enabled.
};
#endif

}  // namespace tribol

#endif  // SRC_TRIBOL_PHYSICS_COMMONPLANEFORMULATION_HPP_
