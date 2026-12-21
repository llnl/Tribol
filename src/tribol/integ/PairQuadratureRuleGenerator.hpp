// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Compose an element-pair integration mapping with an integration-surface quadrature rule generator.
 */
#ifndef SRC_TRIBOL_INTEG_PAIRQUADRATURERULEGENERATOR_HPP_
#define SRC_TRIBOL_INTEG_PAIRQUADRATURERULEGENERATOR_HPP_

#include <concepts>
#include <type_traits>

#include "tribol/integ/IntegrationMeasure.hpp"
#include "tribol/integ/QuadratureCommon.hpp"

namespace tribol {

/**
 * @brief Requires element geometry types and integration-surface construction for a pair of elements.
 *
 * Geometry types must be constructible from their coordinate views and provide positive compile-time parametric
 * dimensions. Geometry validity remains a runtime responsibility.
 * @tparam Mapping Type supplying the element geometries and constructing the integration surface.
 */
template <typename Mapping>
concept ElementPairMapping = requires(
    const Mapping& mapping, typename Mapping::Geometry1::Coords coords1, typename Mapping::Geometry2::Coords coords2,
    const typename Mapping::Geometry1& geometry1, const typename Mapping::Geometry2& geometry2 ) {
  typename std::integral_constant<int, Mapping::Geometry1::parametric_dim>;
  typename std::integral_constant<int, Mapping::Geometry2::parametric_dim>;
  requires( Mapping::Geometry1::parametric_dim > 0 && Mapping::Geometry2::parametric_dim > 0 );
  { typename Mapping::Geometry1( coords1 ) } -> std::same_as<typename Mapping::Geometry1>;
  { typename Mapping::Geometry2( coords2 ) } -> std::same_as<typename Mapping::Geometry2>;
  mapping.makeIntegrationSurface( geometry1, geometry2 );
};

/**
 * @brief Requires a mapping and generator that can exchange integration-surface rules and paired element coordinates.
 *
 * The generator accepts the mapping's integration surface. The mapping accepts the generated rule's read-only view
 * and returns a pair rule, with the generator's point capacity, holding paired element coordinates, physical weights,
 * and integration-surface normals. These requirements check types and expressions; coordinate conventions, weight
 * scaling, and host/device execution must be verified separately.
 * @tparam Mapping Type constructing the integration surface and mapping its quadrature points to both elements.
 * @tparam Generator Type generating integration-surface points, weights, and generation status.
 */
template <typename Mapping, typename Generator>
concept CompatibleQuadratureMappingAndGenerator =
    ElementPairMapping<Mapping> &&
    requires {
      typename Generator::IntegrationSurfaceRule;
      typename std::integral_constant<int, Generator::coordinate_dim>;
      typename std::integral_constant<int, Generator::max_num_points>;
      typename std::integral_constant<int, Generator::polynomial_order>;
      requires( Generator::coordinate_dim == 1 || Generator::coordinate_dim == 2 );
      requires( Generator::max_num_points > 0 );
    } &&
    requires( const Generator& generator, const Mapping& mapping, const typename Mapping::Geometry1& geometry1,
              const typename Mapping::Geometry2& geometry2,
              const typename Generator::IntegrationSurfaceRule& integration_surface_rule,
              IntegrationSurfaceRuleView<Generator::coordinate_dim> integration_surface_rule_view ) {
      {
        generator.generate( mapping.makeIntegrationSurface( geometry1, geometry2 ) )
      } -> std::same_as<typename Generator::IntegrationSurfaceRule>;
      { integration_surface_rule.getView() } -> std::same_as<IntegrationSurfaceRuleView<Generator::coordinate_dim>>;
      QuadratureMetadata{ integration_surface_rule.metadata.status,
                          integration_surface_rule.metadata.num_required_points };
      {
        mapping.template mapToElements<Generator::max_num_points>( geometry1, geometry2, integration_surface_rule_view )
      } -> std::same_as<PairQuadratureRule<Mapping::Geometry1::parametric_dim, Mapping::Geometry2::parametric_dim,
                                           Generator::max_num_points>>;
    };

/**
 * @brief Requires a measure compatible with both element geometries and, when position-dependent, a mapping that
 * supplies physical points on its integration surface.
 * @tparam Mapping Element-pair mapping type.
 * @tparam Generator Integration-surface rule generator type.
 * @tparam Measure Integration measure type.
 */
template <typename Mapping, typename Generator, typename Measure>
concept CompatibleQuadratureMeasure =
    IntegrationMeasureForGeometry<Measure, typename Mapping::Geometry1> &&
    IntegrationMeasureForGeometry<Measure, typename Mapping::Geometry2> &&
    ( !Measure::depends_on_position ||
      requires( const Mapping& mapping, const typename Mapping::Geometry1& geometry1,
                const typename Mapping::Geometry2& geometry2, MdSpan<const RealT, Generator::coordinate_dim> coord ) {
        {
          mapping.makeIntegrationSurfaceGeometry( geometry1, geometry2 ).position( coord )
        } -> std::same_as<typename Mapping::Geometry1::Point>;
      } );

/**
 * @brief Generate quadrature points in each element's parametric coordinates and physical weights, without retaining
 * geometry or point data.
 *
 * Mapping defines element geometry types constructible from Coords views and the integration surface passed to
 * IntegrationSurfaceRuleGenerator. It constructs the contact integration surface from the element geometries, maps
 * generated integration points back to both elements, and calculates each point's Euclidean surface weight. Measure
 * validates the geometries and integration surface and scales each Euclidean weight by the coordinate-system measure
 * factor. Each call constructs element geometry objects from the supplied coordinates and discards them before
 * returning. For linear edges, these objects copy the endpoints and cache the edge vector and squared length for
 * reuse by the mapping.
 * @tparam Mapping Integration-surface construction and mapping to both elements.
 * @tparam IntegrationSurfaceRuleGenerator Generates points and weights in the mapping's integration-surface
 * coordinates.
 * @tparam Measure Integration measure converting Euclidean surface weights to physical contact weights.
 */
template <ElementPairMapping Mapping, typename IntegrationSurfaceRuleGenerator, typename Measure>
  requires CompatibleQuadratureMappingAndGenerator<Mapping, IntegrationSurfaceRuleGenerator> &&
           CompatibleQuadratureMeasure<Mapping, IntegrationSurfaceRuleGenerator, Measure>
class PairQuadratureRuleGenerator {
 public:
  using BaseRuleGenerator = IntegrationSurfaceRuleGenerator;  ///< Integration-surface quadrature generator.
  using IntegrationMeasure = Measure;                         ///< Coordinate-system integration measure.
  using Geometry1 = typename Mapping::Geometry1;              ///< Geometry type of the first element.
  using Geometry2 = typename Mapping::Geometry2;              ///< Geometry type of the second element.
  /// Maximum number of points in a successfully generated rule.
  static constexpr int max_num_points = IntegrationSurfaceRuleGenerator::max_num_points;
  /// Maximum polynomial degree integrated exactly in integration-surface coordinates.
  static constexpr int polynomial_order = IntegrationSurfaceRuleGenerator::polynomial_order;

  /** @brief Use a default mapping, integration measure, and integration-surface rule generator. */
  TRIBOL_DEFAULT_HOST_DEVICE PairQuadratureRuleGenerator() = default;
  /**
   * @brief Copy the mapping, integration measure, and integration-surface rule generator.
   * @param mapping Forward and reverse mapping configuration.
   * @param measure Integration measure configuration.
   * @param integration_surface_rule_generator Integration-surface generator copied into this pair rule generator.
   */
  TRIBOL_HOST_DEVICE explicit PairQuadratureRuleGenerator(
      Mapping mapping, Measure measure = {}, IntegrationSurfaceRuleGenerator integration_surface_rule_generator = {} )
      : mapping_( mapping ),
        measure_( measure ),
        integration_surface_rule_generator_( integration_surface_rule_generator )
  {
  }

  /** @brief Quadrature points and weights expressed in the integration surface's coordinates. */
  using IntegrationSurfaceRule = typename IntegrationSurfaceRuleGenerator::IntegrationSurfaceRule;
  /** @brief Generated pair quadrature rule containing parametric coordinates, physical weights, and generation status.
   */
  using Rule = PairQuadratureRule<Geometry1::parametric_dim, Geometry2::parametric_dim, max_num_points>;

  /** @brief Return the owned integration measure configuration. */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE const Measure& integrationMeasure() const { return measure_; }

  /**
   * @brief Generate paired quadrature for already prepared element geometry.
   * @param geometry1 First current element geometry.
   * @param geometry2 Second current element geometry.
   * @return Paired quadrature with generation status, nonfatal warnings, and full count; failed output must not be
   * consumed.
   */
  TRIBOL_HOST_DEVICE TRIBOL_ENZYME_INLINE Rule generate( const Geometry1& geometry1, const Geometry2& geometry2 ) const
  {
    QuadratureWarning warning = QuadratureWarning::None;
    if constexpr ( Measure::depends_on_position ) {
      const auto geom1_check = measure_.checkGeometry( geometry1 );
      const auto geom2_check = measure_.checkGeometry( geometry2 );
      if ( !geom1_check.valid || !geom2_check.valid ) {
        Rule invalid{};
        invalid.metadata = { QuadratureStatus::InvalidGeometry, 0 };
        return invalid;
      }
      if ( geom1_check.warning != QuadratureWarning::None || geom2_check.warning != QuadratureWarning::None ) {
        warning = QuadratureWarning::NegativeRadius;
      }
    }
    const auto integration_surface = mapping_.makeIntegrationSurface( geometry1, geometry2 );
    const auto integration_surface_rule = integration_surface_rule_generator_.generate( integration_surface );
    if ( integration_surface_rule.metadata.status != QuadratureStatus::Success ) {
      Rule output{};
      // Assign fields explicitly so Enzyme can identify their integer types.
      output.metadata = { integration_surface_rule.metadata.status,
                          integration_surface_rule.metadata.num_required_points };
      return output;
    }
    auto output =
        mapping_.template mapToElements<max_num_points>( geometry1, geometry2, integration_surface_rule.getView() );
    if ( output.metadata.status != QuadratureStatus::Success ) {
      return output;
    }
    if constexpr ( Measure::depends_on_position ) {
      if ( output.metadata.num_required_points > 0 ) {
        const auto surface_geometry = mapping_.makeIntegrationSurfaceGeometry( geometry1, geometry2 );
        if constexpr ( std::same_as<std::remove_cvref_t<decltype( integration_surface )>, EdgeQuadratureInterval> ) {
          const MdArray<RealT, 1> lower{ integration_surface.bounds[0] };
          const MdArray<RealT, 1> upper{ integration_surface.bounds[1] };
          const auto lower_check = measure_.checkPoint( surface_geometry.position( lower.view() ) );
          const auto upper_check = measure_.checkPoint( surface_geometry.position( upper.view() ) );
          if ( !lower_check.valid || !upper_check.valid ) {
            Rule invalid{};
            invalid.metadata = { QuadratureStatus::InvalidGeometry, 0 };
            return invalid;
          }
          if ( lower_check.warning != QuadratureWarning::None || upper_check.warning != QuadratureWarning::None ) {
            warning = QuadratureWarning::NegativeRadius;
          }
        }
        for ( IndexT q = 0; q < output.metadata.num_required_points; ++q ) {
          const MdSpan<const RealT, IntegrationSurfaceRuleGenerator::coordinate_dim> coord{
              &integration_surface_rule.coords( q, 0 ), IntegrationSurfaceRuleGenerator::coordinate_dim };
          const auto point = surface_geometry.position( coord );
          const auto point_check = measure_.checkPoint( point );
          if ( !point_check.valid ) {
            Rule invalid{};
            invalid.metadata = { QuadratureStatus::InvalidGeometry, 0 };
            return invalid;
          }
          if ( point_check.warning != QuadratureWarning::None ) {
            warning = QuadratureWarning::NegativeRadius;
          }
          output.weights[q] *= measure_.factor( point );
        }
      }
      output.metadata.warning = warning;
    }
    return output;
  }

 private:
  Mapping mapping_{};  ///< Owned mapping configuration; no generated surfaces or coordinate views are retained.
  Measure measure_{};  ///< Owned integration measure configuration.
  IntegrationSurfaceRuleGenerator
      integration_surface_rule_generator_{};  ///< Owned generator; no generated points or weights are retained.
};

/**
 * @brief Requires associated element geometries, an integration measure, and local generation of a paired quadrature
 * rule.
 *
 * Geometry and rule interfaces are checked where their data is consumed. This requirement checks the generator's C++
 * interface; host/device execution and differentiation must be verified separately.
 * @tparam Generator Type generating a local quadrature rule for two prepared element geometries.
 */
template <typename Generator>
concept PairRuleGenerator =
    IntegrationMeasureForGeometry<typename Generator::IntegrationMeasure, typename Generator::Geometry1> &&
    IntegrationMeasureForGeometry<typename Generator::IntegrationMeasure, typename Generator::Geometry2> &&
    requires( const Generator& generator, const typename Generator::Geometry1& geometry1,
              const typename Generator::Geometry2& geometry2 ) {
      typename Generator::Rule;
      { generator.integrationMeasure() } -> std::same_as<const typename Generator::IntegrationMeasure&>;
      { generator.generate( geometry1, geometry2 ) } -> std::same_as<typename Generator::Rule>;
    };

}  // namespace tribol
#endif
