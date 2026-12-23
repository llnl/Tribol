// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Parallel timestep calculator for contact formulations built on PairTractionIntegral.
 */
#ifndef SRC_TRIBOL_PHYSICS_TIMESTEP_TIMESTEPCALCULATOR_HPP_
#define SRC_TRIBOL_PHYSICS_TIMESTEP_TIMESTEPCALCULATOR_HPP_

#include <algorithm>
#include <cmath>
#include <limits>
#include <optional>

#include "axom/slic/interface/slic_macros.hpp"
#include "tribol/assembly/PairFunctionData.hpp"
#include "tribol/common/ArrayTypes.hpp"
#include "tribol/common/BasicTypes.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/common/Reductions.hpp"
#include "tribol/mesh/InterfacePairs.hpp"
#include "tribol/mesh/MeshData.hpp"
#include "tribol/physics/integrals/PairIntegrals.hpp"
#include "tribol/physics/timestep/TimestepCriteria.hpp"

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

namespace tribol {

class CouplingScheme;

namespace detail {

/**
 * @brief Populate TimestepSettings from a CouplingScheme's parameters and MPI communicator.
 * @param scheme Coupling scheme supplying timestep criteria, parameters, and communicator.
 * @return Populated TimestepSettings.
 */
TimestepSettings makeTimestepSettings( CouplingScheme& scheme );

}  // namespace detail

/**
 * @brief Contact normal, contact activation, and penalty stiffness at one quadrature point for timestep voting.
 */
struct QuadraturePointTimestepData {
  bool valid{ false };                              ///< True when local normals and orientation are usable.
  bool penalty_active{ false };                     ///< True when the point is actively in contact.
  axom::primal::Vector<RealT, 3> contact_normal{};  ///< Unit normal for which (point1 - point2) dot normal is the gap.
  RealT penalty_stiffness{ 0.0 };                   ///< Normal penalty stiffness per unit overlap measure.
};

/**
 * @brief Find the smallest allowable timestep from the enabled criteria.
 */
class TimestepCalculator {
 public:
  /**
   * @brief Construct a calculator with the given runtime timestep settings.
   * @param settings Criterion toggles and parameters.
   */
  TRIBOL_HOST_DEVICE explicit TimestepCalculator( const TimestepSettings& settings ) : settings_( settings ) {}

  /** @brief Return the stored timestep settings. */
  TRIBOL_HOST_DEVICE const TimestepSettings& settings() const { return settings_; }

  /** @brief Return true if any timestep criterion is enabled. */
  TRIBOL_HOST_DEVICE bool anyEnabled() const { return settings_.active_criteria.anyEnabled(); }

  /**
   * @brief Evaluate active point-level penetration criteria (current_gap and/or velocity_projection).
   * @param point Geometric and kinematic state at one contact point.
   * @param current_dt Incoming simulation timestep for velocity projection (<= 0 disables velocity projection).
   * @return Smallest allowable timestep from active point criteria, or +infinity if none vote.
   */
  TRIBOL_HOST_DEVICE RealT evaluatePenetrationCriteria( const TimestepPointData& point, RealT current_dt = 0.0 ) const
  {
    RealT dt = axom::numeric_limits<RealT>::infinity();
    if ( settings_.active_criteria.current_gap ) {
      dt = axom::utilities::min( dt, CurrentGapTimestepCriterion::evaluate( point, settings_ ) );
    }
    if ( settings_.active_criteria.velocity_projection ) {
      dt = axom::utilities::min( dt, VelocityProjectionTimestepCriterion::evaluate( point, settings_, current_dt ) );
    }
    return dt;
  }

  /**
   * @brief Collectively validate that all fields required by active criteria are registered on non-empty meshes.
   * @param mesh1 First surface mesh view.
   * @param mesh2 Second surface mesh view.
   * @return True if all required fields are present; false after reporting a SLIC_ERROR for invalid or missing fields.
   */
  bool validateRequiredFields( const MeshData::Viewer& mesh1, const MeshData::Viewer& mesh2 ) const
  {
    const bool has_elements = mesh1.numberOfElements() > 0 && mesh2.numberOfElements() > 0;
    const auto factor = settings_.explicit_integrator_stability_factor;
    const bool cfl = settings_.active_criteria.contact_cfl;
    // Agree on missing fields before any rank starts the pair loop or enters the minimum reduction.
    int errors[]{ has_elements && isMissingVelocity( mesh1, mesh2 ),
                  has_elements && isMissingElementThickness( mesh1, mesh2 ),
                  cfl && ( mesh1.contactCfl().size() != mesh1.numberOfElements() ||
                           mesh2.contactCfl().size() != mesh2.numberOfElements() ),
                  cfl && !( factor > 0.0 && std::isfinite( factor ) ),
                  cfl && ( !mesh1.contactCflConvention().isValid() || !mesh2.contactCflConvention().isValid() ||
                           !( mesh1.contactCflConvention() == mesh2.contactCflConvention() ) ) };
#ifdef TRIBOL_USE_MPI
    if ( settings_.use_mpi ) {
      MPI_Allreduce( MPI_IN_PLACE, errors, 5, MPI_INT, MPI_MAX, settings_.communicator );
    }
#endif
    if ( errors[0] || errors[1] ) {
      SLIC_ERROR( "Penetration voting requires nodal velocities and element thicknesses on both meshes." );
      return false;
    }
    if ( errors[2] || errors[3] ) {
      SLIC_ERROR(
          "contact_cfl requires a positive finite stability factor and one entry per surface element. "
          "Use registerContactCfl() or registerMfemContactCfl(), or disable contact_cfl via setTimestepCriteria()." );
      return false;
    }
    if ( errors[4] ) {
      SLIC_ERROR( "Contact CFL data must use compatible integration conventions on both meshes." );
      return false;
    }
    return true;
  }

  /** @brief Reduce votes from all ranks, including those without active pairs.
   * @param dt Local minimum, with zero indicating calculation failure and max() indicating no vote.
   * @return Global minimum, infinity if no criterion voted, or an empty optional on failure.
   */
  std::optional<RealT> globalVote( RealT dt ) const
  {
#ifdef TRIBOL_USE_MPI
    if ( settings_.use_mpi ) {
      // A zero from any failed pair takes precedence over every positive vote and the no-vote sentinel.
      MPI_Allreduce( MPI_IN_PLACE, &dt, 1, sizeof( RealT ) == sizeof( double ) ? MPI_DOUBLE : MPI_FLOAT, MPI_MIN,
                     settings_.communicator );
    }
#endif
    if ( dt == std::numeric_limits<RealT>::max() ) {
      return std::numeric_limits<RealT>::infinity();
    }
    if ( !( dt > 0.0 && std::isfinite( dt ) ) ) {
      SLIC_ERROR(
          "Invalid contact timestep. Check that the CFL convention matches the integration settings, quadrature "
          "succeeded with finite nonnegative weights, and the trace coefficients, bulk frequencies and penalty "
          "stiffness are valid." );
      return std::nullopt;
    }
    return dt;
  }

  /**
   * @brief Compute the allowable timestep for a normal kinematic penalty formulation built on PairTractionIntegral.
   *
   * Evaluates the quadrature rule from each pair's integral, queries
   * TractionFunction::computeTimestepDataAtQuadraturePoint() for local normals, contact activation, and penalty
   * stiffness, and runs all active criteria in TimestepSettings.
   *
   * @tparam Exec Concrete execution mode for pair evaluation.
   * @tparam Factory Supplies a pair traction integral with a traction function that provides
   * computeTimestepDataAtQuadraturePoint().
   * @param pairs Refined candidate pairs in execution-accessible memory.
   * @param mesh1 First surface mesh view.
   * @param mesh2 Second surface mesh view.
   * @param make_pair_integral Device-callable factory supplying a complete integral for each pair index.
   * @param current_dt Optional incoming simulation timestep used by velocity-projection voting.
   * @return Global allowable timestep (+infinity when no criterion votes), or std::nullopt on error.
   */
  template <ExecutionMode Exec, PairFunctionFactory Factory>
    requires requires( const detail::FactoryPairFunction<Factory>& integral ) {
      typename detail::FactoryPairFunction<Factory>::Geometry1Basis;
      typename detail::FactoryPairFunction<Factory>::Geometry2Basis;
      integral.ruleGenerator();
      integral.tractionFunction();
    }
  std::optional<RealT> compute( const ArrayT<InterfacePair>& pairs, const MeshData::Viewer& mesh1,
                                const MeshData::Viewer& mesh2, Factory make_pair_integral,
                                std::optional<RealT> current_dt = std::nullopt ) const
  {
    if ( !settings_.active_criteria.anyEnabled() ) {
      return std::numeric_limits<RealT>::infinity();
    }

    if ( !validateRequiredFields( mesh1, mesh2 ) ) {
      return std::nullopt;
    }
    using PairIntegral = detail::FactoryPairFunction<Factory>;
    using Geometry1 = typename PairIntegral::Geometry1;
    using Geometry2 = typename PairIntegral::Geometry2;
    using Basis1 = typename PairIntegral::Geometry1Basis;
    using Basis2 = typename PairIntegral::Geometry2Basis;
    using Coords1 = typename Geometry1::Coords;
    using Coords2 = typename Geometry2::Coords;
    constexpr int spatial_dim = Geometry1::spatial_dim;
    constexpr IndexT size_geom1_basis = Basis1::size_basis;
    constexpr IndexT size_geom2_basis = Basis2::size_basis;
    static_assert( Geometry1::spatial_dim == Geometry2::spatial_dim );

    const IndexT num_pairs = pairs.size();
    const RealT projection_dt = ( current_dt.has_value() && *current_dt > 0.0 ) ? *current_dt : 0.0;

    // RAJA's minimum reduction starts each worker at the largest finite value, including workers with no vote.
    constexpr RealT no_timestep_vote = std::numeric_limits<RealT>::max();
    ReduceMin<Exec, RealT> min_dt( no_timestep_vote );

    const auto pairs_view = pairs.view();
    const TimestepCalculator calculator( settings_ );
    const TimestepCriteria criteria = settings_.active_criteria;

    forAllExec<Exec>( num_pairs, [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
      const InterfacePair pair = pairs_view[pair_index];
      const IndexT element1 = pair.element_id1_;
      const IndexT element2 = pair.element_id2_;

      const auto coords1 = mesh1.template getFaceCoords<Coords1>( element1 );
      const auto coords2 = mesh2.template getFaceCoords<Coords2>( element2 );
      const Geometry1 geometry1( coords1.view() );
      const Geometry2 geometry2( coords2.view() );

      const auto& integral = make_pair_integral( pair_index );
      const auto rule = integral.ruleGenerator().generate( geometry1, geometry2 );
      if ( criteria.contact_cfl ) {
        const auto& data_convention = mesh1.contactCflConvention();
        const auto& measure = integral.ruleGenerator().integrationMeasure();
        bool compatible;
        if constexpr ( requires {
                         measure.radialComponent();
                         measure.angularMeasure();
                       } ) {
          compatible = data_convention.integration_measure.enabled &&
                       data_convention.integration_measure.radial_component == measure.radialComponent() &&
                       data_convention.integration_measure.angular_measure == measure.angularMeasure();
        } else {
          compatible = !data_convention.integration_measure.enabled;
        }
        if ( !compatible || rule.metadata.status != QuadratureStatus::Success ) {
          min_dt.min( 0.0 );
          return;
        }
        // A negative or nonfinite weight invalidates the whole CFL estimate, even at an inactive point.
        for ( IndexT q = 0; q < rule.metadata.num_required_points; ++q ) {
          if ( !( rule.weights[q] >= 0.0 && std::isfinite( rule.weights[q] ) ) ||
               ( data_convention.trace_measure == ContactCflTraceMeasure::MeridionalSurface &&
                 !( rule.measure_factors[q] >= 0.0 && std::isfinite( rule.measure_factors[q] ) ) ) ) {
            min_dt.min( 0.0 );
            return;
          }
        }
      }
      if ( rule.metadata.status != QuadratureStatus::Success || rule.metadata.num_required_points == 0 ) {
        return;
      }

      const auto& traction_function = integral.tractionFunction();
      const auto pair_geometry_data = traction_function.computePairGeometryData( geometry1, geometry2 );

      MdArray<RealT, size_geom1_basis, spatial_dim> nodal_velocity1{};
      MdArray<RealT, size_geom2_basis, spatial_dim> nodal_velocity2{};
      RealT thickness1 = 0.0;
      RealT thickness2 = 0.0;
      if ( criteria.requiresVelocity() ) {
        mesh1.getFaceVelocities( element1, nodal_velocity1.data() );
        mesh2.getFaceVelocities( element2, nodal_velocity2.data() );
        thickness1 = mesh1.getElementData().m_thickness[element1];
        thickness2 = mesh2.getElementData().m_thickness[element2];
      }

      for ( IndexT point_index = 0; point_index < rule.metadata.num_required_points; ++point_index ) {
        const auto point = detail::readPairedQuadraturePoint( geometry1, geometry2, rule, point_index );
        const auto point_contact = traction_function.computeTimestepDataAtQuadraturePoint(
            point.point1, point.point2, point.parametric_coords1, point.parametric_coords2, point.normal,
            pair_geometry_data );
        if ( !point_contact.valid ) {
          continue;
        }

        if ( criteria.requiresVelocity() ) {
          const auto basis_values1 = detail::evaluateQuadraturePointBasis<Basis1>( point.parametric_coords1 );
          const auto basis_values2 = detail::evaluateQuadraturePointBasis<Basis2>( point.parametric_coords2 );
          TimestepPointData point_data;
          point_data.contact_normal = point_contact.contact_normal;
          for ( int d = 0; d < spatial_dim; ++d ) {
            point_data.point1[d] = point.point1[d];
            point_data.point2[d] = point.point2[d];
            RealT velocity1_d = 0.0;
            for ( IndexT basis_index = 0; basis_index < size_geom1_basis; ++basis_index ) {
              velocity1_d += basis_values1[basis_index] * nodal_velocity1( basis_index, d );
            }
            RealT velocity2_d = 0.0;
            for ( IndexT basis_index = 0; basis_index < size_geom2_basis; ++basis_index ) {
              velocity2_d += basis_values2[basis_index] * nodal_velocity2( basis_index, d );
            }
            point_data.velocity1[d] = velocity1_d;
            point_data.velocity2[d] = velocity2_d;
          }
          point_data.thickness1 = thickness1;
          point_data.thickness2 = thickness2;
          point_data.penalty_active = point_contact.penalty_active;

          const RealT dt_point = calculator.evaluatePenetrationCriteria( point_data, projection_dt );
          if ( std::isfinite( dt_point ) && dt_point > 0.0 ) {
            min_dt.min( dt_point );
          }
        }

        if ( criteria.contact_cfl && point_contact.penalty_active && rule.weights[point_index] > 0.0 ) {
          // Meridional trace data is measured against axisymmetric mass; convert its contact contribution using the
          // same radial factor as force integration. Physical-surface trace data already includes that measure.
          const RealT measure_factor =
              mesh1.contactCflConvention().trace_measure == ContactCflTraceMeasure::MeridionalSurface
                  ? rule.measure_factors[point_index]
                  : 1.0;
          min_dt.min( ContactCflTimestepCriterion::evaluate( mesh1.contactCfl()[element1], mesh2.contactCfl()[element2],
                                                             point_contact.penalty_stiffness * measure_factor,
                                                             calculator.settings() ) );
        }
      }
    } );
    return globalVote( min_dt.get() );
  }

  /**
   * @brief Compute a timestep vote using the same traction integral for every pair.
   * @tparam Exec Concrete execution mode for pair evaluation.
   * @tparam RuleGenerator Pair quadrature rule generator.
   * @tparam TractionFunction Point traction function providing timestep data.
   * @tparam Basis1 Residual basis on geometry1.
   * @tparam Basis2 Residual basis on geometry2.
   * @param pairs Refined candidate pairs in execution-accessible memory.
   * @param mesh1 First surface mesh view.
   * @param mesh2 Second surface mesh view.
   * @param pair_integral Fixed traction integral.
   * @param current_dt Optional incoming simulation timestep used by velocity-projection voting.
   * @return Minimum timestep, positive infinity if no criterion votes, or std::nullopt on failure.
   */
  template <ExecutionMode Exec, PairRuleGenerator RuleGenerator, PairTractionFunction<RuleGenerator> TractionFunction,
            FiniteElementBasis Basis1, FiniteElementBasis Basis2>
  std::optional<RealT> compute(
      const ArrayT<InterfacePair>& pairs, const MeshData::Viewer& mesh1, const MeshData::Viewer& mesh2,
      const PairTractionIntegral<RuleGenerator, TractionFunction, Basis1, Basis2>& pair_integral,
      std::optional<RealT> current_dt = std::nullopt ) const
  {
    return compute<Exec>( pairs, mesh1, mesh2, detail::FixedPairFunctionFactory{ pair_integral }, current_dt );
  }

 private:
  /**
   * @brief Check whether enabled criteria require nodal velocities that are missing on either mesh.
   * @param mesh1 First surface mesh view.
   * @param mesh2 Second surface mesh view.
   * @return True when nodal velocities are required and missing on mesh1 or mesh2.
   */
  bool isMissingVelocity( const MeshData::Viewer& mesh1, const MeshData::Viewer& mesh2 ) const
  {
    return settings_.active_criteria.requiresVelocity() && ( !mesh1.hasVelocity() || !mesh2.hasVelocity() );
  }

  /**
   * @brief Check whether enabled criteria require element thicknesses that are missing on either mesh.
   * @param mesh1 First surface mesh view.
   * @param mesh2 Second surface mesh view.
   * @return True when element thicknesses are required and missing on mesh1 or mesh2.
   */
  bool isMissingElementThickness( const MeshData::Viewer& mesh1, const MeshData::Viewer& mesh2 ) const
  {
    return settings_.active_criteria.requiresElementThickness() &&
           ( !mesh1.getElementData().m_is_element_thickness_set || !mesh2.getElementData().m_is_element_thickness_set );
  }

  TimestepSettings settings_{};  ///< Configured timestep settings and active criterion flags.
};

}  // namespace tribol

#endif  // SRC_TRIBOL_PHYSICS_TIMESTEP_TIMESTEPCALCULATOR_HPP_
