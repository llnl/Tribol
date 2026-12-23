// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Nodal Energy Mortar integrals, penalty and Lagrange multiplier enforcement, and contact formulations.
 */
#ifndef SRC_TRIBOL_PHYSICS_NODALENERGYMORTAR_HPP_
#define SRC_TRIBOL_PHYSICS_NODALENERGYMORTAR_HPP_

#include "tribol/config.hpp"
#include "axom/slic/interface/slic.hpp"
#include "axom/slic/interface/slic_macros.hpp"
#include "tribol/enforcement/PenaltyEnergy.hpp"
#include "tribol/geom/OpposingNormalGap.hpp"
#include "tribol/physics/integrals/PairIntegrals.hpp"
#include "tribol/integ/BasisFunction.hpp"

#if defined( TRIBOL_USE_ENZYME ) && defined( BUILD_REDECOMP )
#include "tribol/assembly/AssemblePairs.hpp"
#include "tribol/physics/ContactFormulation.hpp"
#include "tribol/search/PairListBuilder.hpp"
#include <optional>
#include <utility>
#include "tribol/enforcement/PenaltyStiffness.hpp"
#endif

namespace tribol {

#if defined( TRIBOL_USE_ENZYME ) && defined( BUILD_REDECOMP )

namespace detail {
/** @brief Energy Mortar's assembled weighted gaps and tributary areas, before activation. */
struct EnergyMortarNodalQuantities {
  AssembledField weighted_gap;    ///< Weighted gaps and their coordinate Jacobian.
  AssembledField tributary_area;  ///< Tributary areas and their coordinate Jacobian.
};

/**
 * @brief Evaluate and assemble weighted gaps, tributary areas, and their coordinate Jacobians.
 * @tparam PairFunction Pair function returning weighted gaps followed by areas.
 * @tparam Exec Concrete execution mode for evaluation and numerical assembly.
 * @param pairs Current accepted pair list.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param pair_function Fixed pair-function configuration.
 * @param mesh_data Current displacement transfer data.
 * @param submesh_data Scalar field transfer data.
 * @param jacobian_data Parent and scalar-field Jacobian transfer data.
 * @return Unmodified weighted gaps, areas, and their coordinate Jacobians, including allocated zeros for empty pairs.
 * @note Reports a SLIC error if geometry or assembly dimensions are invalid.
 * @note Reports a SLIC error if quadrature capacity or the assembly index range is exceeded.
 */
template <ExecutionMode Exec, typename PairFunction>
EnergyMortarNodalQuantities evaluateAndAssembleNodalQuantities( const ArrayT<InterfacePair>& pairs,
                                                                MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                                                const PairFunction& pair_function,
                                                                const MfemMeshData& mesh_data,
                                                                const MfemSubmeshData& submesh_data,
                                                                const MfemJacobianData& jacobian_data )
{
  using PairNodalGap = typename PairFunction::PairNodalGap;
  constexpr IndexT num_nodes = PairFunction::num_nodes;
  constexpr IndexT size_coords = PairFunction::size_coords;
  static_assert( PairFunction::size_values == 2 * num_nodes );
  auto buffer = evaluatePairValuesAndJacobians<Exec>( pairs, mesh1, mesh2, pair_function );
  const auto contributions_view = buffer.view();
  checkPairQuadratureMetadata<Exec>( buffer.quadratureMetadata() );
  constexpr IndexT num_fields = PairNodalGap::num_fields;
  auto fields = detail::assembleNodalValuesAndJacobians<Exec, num_fields, num_nodes, size_coords>(
      pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data,
      [=] TRIBOL_HOST_DEVICE( IndexT pair, IndexT field, IndexT node ) {
        const auto integral_field = static_cast<typename PairNodalGap::Field>( field );
        return contributions_view.value( pair, PairNodalGap::valueIndex( integral_field, node ) );
      },
      [=] TRIBOL_HOST_DEVICE( IndexT pair, IndexT field, IndexT node, IndexT coordinate ) {
        const auto integral_field = static_cast<typename PairNodalGap::Field>( field );
        return contributions_view.jacobian( pair, PairNodalGap::valueIndex( integral_field, node ), coordinate );
      } );
  return { std::move( fields[0] ), std::move( fields[1] ) };
}

/**
 * @brief Assemble the coordinate Hessian of fixed nodal weights contracted with pair gap and area integrals.
 * @tparam PairFunction Pair function returning weighted gaps followed by areas.
 * @tparam Exec Concrete execution mode for evaluation and numerical assembly.
 * @param pairs Current accepted pair list.
 * @param mesh1 Current first mesh, whose scalar finite-element nodes carry the weights.
 * @param mesh2 Current second mesh.
 * @param pair_function Fixed pair-function configuration.
 * @param mesh_data Current displacement transfer data.
 * @param submesh_data Transfers scalar true-DOF weights to the nodes used for pair evaluation.
 * @param jacobian_data Current Jacobian transfer data.
 * @param gap_weights True-DOF weights for the weighted gap.
 * @param area_weights True-DOF weights for tributary area, or std::nullopt for zero area weights.
 * @return Coordinate Hessian assembled on parent true DOFs.
 * @note Reports a SLIC error if geometry or assembly dimensions are invalid.
 * @note Reports a SLIC error if pair buffers or matrix storage exceed the supported index range.
 */
template <ExecutionMode Exec, typename PairFunction>
shared::ParSparseMat assembleWeightedNodalHessian(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2,
    const PairFunction& pair_function, const MfemMeshData& mesh_data, const MfemSubmeshData& submesh_data,
    const MfemJacobianData& jacobian_data, const shared::ConstParVectorView& gap_weights,
    std::optional<shared::ConstParVectorView> area_weights = std::nullopt )
{
  using PairNodalGap = typename PairFunction::PairNodalGap;
  constexpr IndexT num_nodes = PairFunction::num_nodes;
  static_assert( PairFunction::size_values == 2 * num_nodes );
  const auto gap_field = submesh_data.TransferTrueDofsToRedecomp( gap_weights );
  const auto area_field =
      area_weights ? submesh_data.TransferTrueDofsToRedecomp( *area_weights ) : mfem::GridFunction{};
  const bool use_device = isOnDevice( Exec );
  const Array1DView<const RealT> gap( gap_field.Read( use_device ), gap_field.Size() );
  const Array1DView<const RealT> area( area_field.Read( use_device ), area_field.Size() );

  const IndexT num_pairs = pairs.size();
  const auto pairs_view = pairs.view();
  const auto connectivity = mesh1.getConnectivity();
  auto hessians = evaluatePairWeightedJacobiansAndHessians<Exec>(
      pairs, mesh1, mesh2, pair_function, [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
        MdArray<RealT, PairFunction::size_values> weights{};
        const auto nodes = connectivity( pairs_view[pair_index].element_id1_ );
        for ( IndexT node = 0; node < num_nodes; ++node ) {
          weights[PairNodalGap::weightedGapIndex( node )] = gap[nodes[node]];
          if ( area.size() > 0 ) {
            weights[PairNodalGap::tributaryAreaIndex( node )] = area[nodes[node]];
          }
        }
        return weights;
      } );
  const auto hessian_view = hessians.view();
  auto assembler = detail::makeResidualJacobianAssembler( mesh_data, jacobian_data, mesh1, mesh2, num_pairs,
                                                          pairs.getAllocatorID() );
  assembler.addPairs<Exec, PairFunction::size_coords / 2, PairFunction::size_coords / 2, 4>(
      pairs, [=] TRIBOL_HOST_DEVICE( IndexT pair, IndexT row, IndexT column ) {
        return hessian_view.hessian( pair, row, column );
      } );
  return assembler.assemble();
}

}  // namespace detail

/** @brief Penalty enforcement applied after nodal Energy Mortar gap and area assembly. */
struct NodalPenaltyEnforcement {
  /**
   * @brief Store a validated penalty stiffness.
   * @param penalty_value Positive, finite penalty stiffness.
   * @note Reports a SLIC error if the stiffness is nonpositive or nonfinite.
   */
  explicit NodalPenaltyEnforcement( RealT penalty_value ) : penalty( detail::checkedPenaltyStiffness( penalty_value ) )
  {
  }

  /**
   * @brief Accept inputs because penalty enforcement does not require caller-supplied fields.
   * @param inputs Unused caller-supplied fields.
   * @param submesh_data Unused scalar transfer data.
   * @return Always true.
   */
  bool hasValidInputs( [[maybe_unused]] const ContactFormulationInputs& inputs,
                       [[maybe_unused]] const MfemSubmeshData& submesh_data ) const
  {
    return true;
  }

  /**
   * @brief Convert assembled nodal quantities to normalized compressive gaps.
   * @param quantities Assembled weighted gaps and areas, consumed for the result.
   * @return Owned gap and weighted-gap Jacobian; other outputs are absent.
   */
  ContactFormulationResult computeGaps( detail::EnergyMortarNodalQuantities& quantities ) const;

  /**
   * @brief Apply penalty enforcement and calculate residuals and derivatives.
   * @tparam Exec Concrete execution mode for evaluation and assembly kernels.
   * @tparam PairFunction Pair function returning weighted-gap integrals followed by tributary areas.
   * @param pairs Accepted element pairs; not retained.
   * @param mesh1 Current first mesh.
   * @param mesh2 Current second mesh.
   * @param mesh_data Displacement transfer data used for assembly.
   * @param submesh_data Pressure and gap transfer data used for assembly.
   * @param jacobian_data Parent and scalar-field Jacobian transfer data used for assembly.
   * @param pair_function Configured nodal-integral pair function.
   * @param quantities Assembled weighted gaps and areas, consumed for the result.
   * @param inputs Unused caller-supplied fields.
   * @return Owned gaps, pressure, pressure Jacobian, energy, residual, weighted-gap Jacobian, and df_dx; df_dp is
   * absent.
   */
  template <ExecutionMode Exec, PairFunctionType PairFunction>
  ContactFormulationResult computeResidual( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                            MeshData::Viewer mesh2, const MfemMeshData& mesh_data,
                                            const MfemSubmeshData& submesh_data, const MfemJacobianData& jacobian_data,
                                            const PairFunction& pair_function,
                                            detail::EnergyMortarNodalQuantities& quantities,
                                            [[maybe_unused]] const ContactFormulationInputs& inputs ) const
  {
    const auto algebra_memory_space = jacobian_data.memorySpace();
    // Pair evaluation can run on a GPU even when HYPRE assembles the true-DOF vectors on the host.
    constexpr auto nodal_exec = shared::hypreExecutionMode( Exec );
    constexpr auto space = shared::hypreMemorySpaceForExecution( Exec );
    static_assert( shared::isAccessible( space, nodal_exec ) );
    const auto& gap_values = quantities.weighted_gap.values;
    const auto& area_values = quantities.tributary_area.values;
    const auto gap_entries = gap_values.template read<space>();
    const auto area_entries = area_values.template read<space>();
    int invalid =
        algebra_memory_space != space || !gap_entries || !area_entries || !gap_values.compatible( area_values );
    MPI_Allreduce( MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, gap_values.comm() );
    if ( invalid ) {
      SLIC_ERROR( "Nodal penalty vectors must have compatible layouts and memory spaces." );
      return {};
    }

    auto gap_weights = gap_values.makeCompatibleVector();
    auto area_weights = gap_values.makeCompatibleVector();
    auto d2energy_dweighted_gap2 = gap_values.makeCompatibleVector();
    auto d2energy_dweighted_gap_dtributary_area = gap_values.makeCompatibleVector();
    auto d2energy_dtributary_area2 = gap_values.makeCompatibleVector();
    const auto gw = gap_weights.template write<space>();
    const auto aw = area_weights.template write<space>();
    const auto gg = d2energy_dweighted_gap2.template write<space>();
    const auto ga = d2energy_dweighted_gap_dtributary_area.template write<space>();
    const auto aa = d2energy_dtributary_area2.template write<space>();
    invalid = !gw || !aw || !gg || !ga || !aa;
    MPI_Allreduce( MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, gap_values.comm() );
    if ( invalid ) {
      SLIC_ERROR( "Unable to access nodal penalty output vectors." );
      return {};
    }
    const auto weighted_gap = *gap_entries;
    const auto area = *area_entries;
    auto gap_weight = *gw;
    auto area_weight = *aw;
    auto gap_gap = *gg;
    auto gap_area = *ga;
    auto area_area = *aa;
    const RealT penalty_stiffness = penalty;
    const RealT energy = GlobalScalarAssembler::sum<nodal_exec>(
        weighted_gap.size(),
        [=] TRIBOL_HOST_DEVICE( IndexT node ) {
          const auto partials =
              EnergyMortarNodalPenaltyPartials::evaluate( weighted_gap[node], area[node], penalty_stiffness );
          gap_weight[node] = partials.denergy_dweighted_gap;
          area_weight[node] = partials.denergy_dtributary_area;
          gap_gap[node] = partials.d2energy_dweighted_gap2;
          gap_area[node] = partials.d2energy_dweighted_gap_dtributary_area;
          area_area[node] = partials.d2energy_dtributary_area2;
          return partials.energy;
        },
        gap_weights.comm() );
    auto& weighted_gap_jacobian = quantities.weighted_gap.jacobian;
    auto& tributary_area_jacobian = quantities.tributary_area.jacobian;
    auto assembled_residual =
        transpose( weighted_gap_jacobian ) * gap_weights + transpose( tributary_area_jacobian ) * area_weights;

    auto jacobian = detail::assembleWeightedNodalHessian<Exec>(
        pairs, mesh1, mesh2, pair_function, mesh_data, submesh_data, jacobian_data, gap_weights, area_weights );

    // Each pressure row depends on both the weighted gap and the tributary area at that node.
    shared::ParSparseMat pressure_jacobian = diag( d2energy_dweighted_gap2 ) * weighted_gap_jacobian;
    {
      const auto gap_transpose = weighted_gap_jacobian.transpose();
      jacobian += gap_transpose * pressure_jacobian;
      const shared::ParSparseMat area_term = diag( d2energy_dweighted_gap_dtributary_area ) * tributary_area_jacobian;
      const auto mixed = gap_transpose * area_term;
      jacobian += mixed;
      jacobian += mixed.transpose();
      pressure_jacobian += area_term;
    }
    jacobian += transpose( tributary_area_jacobian ) * diag( d2energy_dtributary_area2 ) * tributary_area_jacobian;

    auto result = computeGaps( quantities );
    result.energy = energy;
    result.residual = std::move( assembled_residual );
    result.df_dx = std::move( jacobian );
    result.pressure = std::move( gap_weights );
    result.pressure_jacobian = std::move( pressure_jacobian );
    return result;
  }

  RealT penalty;  ///< Fixed positive, finite penalty stiffness.
};

/** @brief Lagrange multiplier enforcement applied after nodal Energy Mortar gap and area assembly. */
struct NodalLagrangeMultiplierEnforcement {
  /**
   * @brief Check that caller-supplied multiplier values match the dual true DOFs.
   * @param inputs Caller-supplied fields containing required multiplier values.
   * @param submesh_data Scalar transfer data defining the dual true DOFs.
   * @return True when multiplier values are present with the required size.
   * @note Reports a SLIC error when the multiplier is absent or has the wrong size.
   */
  bool hasValidInputs( const ContactFormulationInputs& inputs, const MfemSubmeshData& submesh_data ) const
  {
    if ( !inputs.multiplier ) {
      SLIC_ERROR( "Lagrange multiplier Energy Mortar requires LM values in ContactFormulationInputs." );
      return false;
    }
    if ( inputs.multiplier->size() != submesh_data.GetSubmeshFESpace().GetTrueVSize() ) {
      SLIC_ERROR( "LM values must match dual true DOFs." );
      return false;
    }
    return true;
  }

  /**
   * @brief Convert assembled nodal quantities to signed weighted gaps.
   * @param quantities Assembled weighted gaps and areas, consumed for the result.
   * @return Owned gap and weighted-gap Jacobian; other outputs are absent.
   */
  ContactFormulationResult computeGaps( detail::EnergyMortarNodalQuantities& quantities ) const;

  /**
   * @brief Apply Lagrange multiplier enforcement and calculate residuals and derivatives.
   * @tparam Exec Concrete execution mode for evaluation and assembly kernels.
   * @tparam PairFunction Pair function returning weighted-gap integrals followed by tributary areas.
   * @param pairs Accepted element pairs; not retained.
   * @param mesh1 Current first mesh.
   * @param mesh2 Current second mesh.
   * @param mesh_data Displacement transfer data used for assembly.
   * @param submesh_data Pressure and gap transfer data used for assembly.
   * @param jacobian_data Parent and scalar-field Jacobian transfer data used for assembly.
   * @param pair_function Configured nodal-integral pair function.
   * @param quantities Assembled weighted gaps and areas, consumed for the result.
   * @param inputs Caller-supplied fields containing validated multiplier values.
   * @return Owned gaps, pressure, energy, residual, weighted-gap Jacobian, df_dx, and df_dp.
   */
  template <ExecutionMode Exec, PairFunctionType PairFunction>
  ContactFormulationResult computeResidual( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                            MeshData::Viewer mesh2, const MfemMeshData& mesh_data,
                                            const MfemSubmeshData& submesh_data, const MfemJacobianData& jacobian_data,
                                            const PairFunction& pair_function,
                                            detail::EnergyMortarNodalQuantities& quantities,
                                            const ContactFormulationInputs& inputs ) const
  {
    const auto algebra_memory_space = jacobian_data.memorySpace();
    auto pressure = inputs.multiplier->cloneTo( algebra_memory_space );
    const RealT energy = pressure.dot( quantities.weighted_gap.values );
    auto& weighted_gap_jacobian = quantities.weighted_gap.jacobian;
    shared::ParVector assembled_residual = transpose( weighted_gap_jacobian ) * pressure;
    auto jacobian = detail::assembleWeightedNodalHessian<Exec>( pairs, mesh1, mesh2, pair_function, mesh_data,
                                                                submesh_data, jacobian_data, pressure );
    auto df_dp = weighted_gap_jacobian.transpose();

    auto result = computeGaps( quantities );
    result.energy = energy;
    result.residual = std::move( assembled_residual );
    result.df_dx = std::move( jacobian );
    result.df_dp = std::move( df_dp );
    result.pressure = std::move( pressure );
    return result;
  }
};

/**
 * @brief Nodal Energy Mortar with enforcement selected by a policy object.
 *
 * Uses PairNodalGapIntegral with a linear Lagrange basis on geometry1, then applies enforcement after weighted gaps and
 * tributary areas are assembled.
 * @tparam Exec Concrete execution mode for search, evaluation, and assembly kernels.
 * @tparam PairRuleGenerator Generates quadrature points and physical weights for the current edge pair.
 * @tparam GapDefinition Geometric or offset alignment-corrected gap.
 * @tparam Enforcement Converts assembled nodal quantities to gaps, residuals, and derivatives.
 */
template <ExecutionMode Exec, typename PairRuleGenerator, typename GapDefinition, typename Enforcement>
class NodalEnergyMortar final : public ContactFormulation {
 public:
  /**
   * @brief Construct the nodal gap integral, own the enforcement and search, and reference required transfer data.
   * @param mesh_data Displacement transfer data; must outlive this formulation.
   * @param submesh_data Pressure and gap transfer data; must outlive this formulation.
   * @param jacobian_data Parent and scalar-field Jacobian transfer data; must outlive this formulation.
   * @param rule_generator Configured pair quadrature generator, retained by value.
   * @param gap Configured alignment-corrected gap, retained by value.
   * @param enforcement Configured nodal enforcement, retained by value.
   * @param pair_builder Owned pair search.
   */
  NodalEnergyMortar( const MfemMeshData& mesh_data, const MfemSubmeshData& submesh_data,
                     const MfemJacobianData& jacobian_data, PairRuleGenerator rule_generator, GapDefinition gap,
                     Enforcement enforcement, PairListBuilder pair_builder )
      : mesh_data_( mesh_data ),
        submesh_data_( submesh_data ),
        jacobian_data_( jacobian_data ),
        pair_integral_( std::move( rule_generator ), std::move( gap ) ),
        enforcement_( std::move( enforcement ) ),
        pair_builder_( std::move( pair_builder ) )
  {
  }

  /**
   * @brief Calculate nodal gaps and their coordinate Jacobian using the selected enforcement.
   * @param mesh1 Current first mesh.
   * @param mesh2 Current second mesh.
   * @return Owned gap and weighted-gap Jacobian; other outputs are absent.
   */
  ContactFormulationResult computeNodalGaps( MeshData::Viewer mesh1, MeshData::Viewer mesh2 ) const override
  {
    const auto pairs = pair_builder_.build( mesh1, mesh2 );
    auto quantities = detail::evaluateAndAssembleNodalQuantities<Exec>( pairs, mesh1, mesh2, pair_integral_, mesh_data_,
                                                                        submesh_data_, jacobian_data_ );
    return enforcement_.computeGaps( quantities );
  }

  /**
   * @brief Calculate nodal energy, gaps, pressure, residual, and derivatives using the selected enforcement.
   * @param mesh1 Current first mesh.
   * @param mesh2 Current second mesh.
   * @param inputs Caller-supplied fields required by the selected enforcement.
   * @return Owned formulation outputs selected by the enforcement.
   */
  ContactFormulationResult computeNodalResiduals( MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                                  const ContactFormulationInputs& inputs ) const override
  {
    if ( !enforcement_.hasValidInputs( inputs, submesh_data_ ) ) {
      return {};
    }
    const auto pairs = pair_builder_.build( mesh1, mesh2 );
    auto quantities = detail::evaluateAndAssembleNodalQuantities<Exec>( pairs, mesh1, mesh2, pair_integral_, mesh_data_,
                                                                        submesh_data_, jacobian_data_ );
    return enforcement_.template computeResidual<Exec>( pairs, mesh1, mesh2, mesh_data_, submesh_data_, jacobian_data_,
                                                        pair_integral_, quantities, inputs );
  }

 private:
  const MfemMeshData& mesh_data_;          ///< Displacement transfer data referenced for this formulation's lifetime.
  const MfemSubmeshData& submesh_data_;    ///< Scalar transfer data referenced for this formulation's lifetime.
  const MfemJacobianData& jacobian_data_;  ///< Matrix transfer data referenced for this formulation's lifetime.
  const PairNodalGapIntegral<PairRuleGenerator, GapDefinition, BasisFunction<EDGE, LINEAR_LAGRANGE>>
      pair_integral_;              ///< Integrates weighted gaps and tributary areas before contact enforcement.
  const Enforcement enforcement_;  ///< Owns enforcement-specific validation and output assembly.
  PairListBuilder pair_builder_;   ///< Owned pair search.
};

#endif

}  // namespace tribol
#endif  // SRC_TRIBOL_PHYSICS_NODALENERGYMORTAR_HPP_
