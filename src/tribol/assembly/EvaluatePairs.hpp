// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Evaluate pair functions f and return buffers of their values, coordinate Jacobians, and Hessians.
 *
 * Pair functions accept two coordinate views and construct any needed geometry inside evaluate(). Both coordinate
 * arrays are active inputs for differentiation. Jacobian columns and Hessian rows/columns follow geometry1
 * node, then value-index order, followed by geometry2 order.
 */
#ifndef SRC_TRIBOL_ASSEMBLY_EVALUATEPAIRS_HPP_
#define SRC_TRIBOL_ASSEMBLY_EVALUATEPAIRS_HPP_

#include <utility>

#include "tribol/assembly/EnzymePairDerivative.hpp"
#include "tribol/assembly/PairBuffers.hpp"
#include "tribol/assembly/PairFunctionData.hpp"
#include "tribol/common/ArrayTypes.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/integ/QuadratureCommon.hpp"
#include "tribol/mesh/InterfacePairs.hpp"
#include "tribol/mesh/MeshData.hpp"

namespace tribol {
/**
 * @brief Evaluate each pair's values and quadrature state without calculating derivatives.
 *
 * Each pair is evaluated once. This kernel requires no derivative provider or Enzyme support. Failed or inactive
 * evaluations store zero values; callers must check quadrature before assembly.
 * For example, Common Plane explicit contact could obtain a PairValueBuffer from evaluatePairValues(), check its
 * quadratureMetadata(), and assemble its active values as a nodal residual.
 * @tparam Exec Concrete execution mode for pair evaluation.
 * @tparam Factory Supplies a pair function evaluating two rank-two node-by-spatial-dimension coordinate views.
 * @param pairs Supplied element pairs in execution-accessible memory.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param make_pair_function Device-callable factory supplying a configured function for each pair index.
 * @return Owned values and quadrature results in pairs.getAllocatorID(), with one slot per pair.
 * Empty input returns zero slots. Evaluation finishes before returning; the arrays remain valid after pairs and
 * the input meshes are destroyed. Quadrature failures are recorded for the caller to check.
 */
template <ExecutionMode Exec, PairFunctionFactory Factory>
  requires( detail::FactoryPairFunction<Factory>::Coords1::rank() == 2 &&
            detail::FactoryPairFunction<Factory>::Coords2::rank() == 2 )
PairValueBuffer<detail::FactoryPairFunction<Factory>::size_values> evaluatePairValues(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2, Factory make_pair_function )
{
  using PairFunction = detail::FactoryPairFunction<Factory>;
  PairValueBuffer<PairFunction::size_values> all_pair_values( pairs.size(), pairs.getAllocatorID() );
  const auto all_pair_values_view = all_pair_values.view();
  const auto pairs_view = pairs.view();
  forAllExec<Exec>( pairs.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
    const auto pair = pairs_view[pair_index];
    const auto coords1 = mesh1.getFaceCoords<typename PairFunction::Coords1>( pair.element_id1_ );
    const auto coords2 = mesh2.getFaceCoords<typename PairFunction::Coords2>( pair.element_id2_ );
    const auto& pair_function = make_pair_function( pair_index );
    const auto pair_values_struct = pair_function.evaluate( coords1.view(), coords2.view() );
    all_pair_values_view.quadrature_metadata[pair_index] = pair_values_struct.quadrature_metadata;
    const bool active = pair_values_struct.quadrature_metadata.status == QuadratureStatus::Success &&
                        pair_values_struct.has_active_points;
    const auto pair_values = pair_values_struct.values();
    for ( IndexT value_index{ 0 }; value_index < PairFunction::size_values; ++value_index ) {
      all_pair_values_view.setValue( pair_index, value_index, active ? pair_values[value_index] : 0.0 );
    }
  } );
  return all_pair_values;
}

/**
 * @brief Evaluate the same pair function on every pair.
 * @tparam Exec Concrete execution mode for pair evaluation.
 * @tparam PairFunction Function evaluating two rank-two node-by-spatial-dimension coordinate views.
 * @param pairs Supplied element pairs in execution-accessible memory.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param pair_function Fixed pair function.
 * @return Owned values and quadrature results in pair order.
 */
template <ExecutionMode Exec, PairFunctionType PairFunction>
  requires( PairFunction::Coords1::rank() == 2 && PairFunction::Coords2::rank() == 2 )
PairValueBuffer<PairFunction::size_values> evaluatePairValues( const ArrayT<InterfacePair>& pairs,
                                                               MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                                               PairFunction pair_function )
{
  return evaluatePairValues<Exec>( pairs, mesh1, mesh2,
                                   detail::FixedPairFunctionFactory{ std::move( pair_function ) } );
}

#ifdef TRIBOL_USE_ENZYME
/**
 * @brief Evaluate each pair's values and coordinate Jacobian and return their buffers.
 *
 * For the input function f(x), write every value f_i and every Jacobian entry J_ij = df_i/dx_j. This applies equally
 * to scalar and vector functions. The values already include any quadrature weights used by f. The caller must check
 * the recorded quadrature results before using these outputs. Failed or inactive evaluations store zero values
 * and Jacobians.
 *
 * For example, suppose function is a configured PairTractionIntegral of type PairFunction, pairs is an
 * accepted pair list, and mesh1 and mesh2 are current mesh views. A caller could evaluate its local nodal residuals and
 * their Jacobians:
 * @code
 * auto results = evaluatePairValuesAndJacobians<Exec>( pairs, mesh1, mesh2, pair_function );
 * checkPairQuadratureMetadata<Exec>( results.quadratureMetadata() );
 * @endcode
 * After the check succeeds, the caller could assemble the values into a residual and the Jacobians into df_dx.
 * This kernel stores each pair's contribution separately, including when pairs share nodes.
 *
 * @tparam Exec Concrete execution mode for pair evaluation.
 * @tparam Factory Supplies a pair function whose evaluate() result provides the fixed-size vector f(x) and quadrature
 * state.
 * @param pairs Current pair list in execution-accessible memory.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param make_pair_function Device-callable factory supplying a function before coordinate differentiation.
 * @return Owned values, Jacobians, and quadrature results in pairs.getAllocatorID(). Empty input
 * returns zero slots. Evaluation finishes before returning; the arrays remain valid after pairs and the input meshes
 * are destroyed. Quadrature failures are recorded for the caller to check.
 */
template <ExecutionMode Exec, PairFunctionFactory Factory>
  requires( detail::FactoryPairFunction<Factory>::Coords1::rank() == 2 &&
            detail::FactoryPairFunction<Factory>::Coords2::rank() == 2 )
PairValueJacobianBuffer<detail::FactoryPairFunction<Factory>::size_values,
                        detail::FactoryPairFunction<Factory>::size_coords>
evaluatePairValuesAndJacobians( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                Factory make_pair_function )
{
  using PairFunction = detail::FactoryPairFunction<Factory>;
  PairValueJacobianBuffer<PairFunction::size_values, PairFunction::size_coords> all_pair_values(
      pairs.size(), pairs.getAllocatorID() );
  const auto all_pair_values_view = all_pair_values.view();
  const auto pairs_view = pairs.view();
  forAllExec<Exec>( pairs.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
    const auto pair = pairs_view[pair_index];
    const auto coords1 = mesh1.getFaceCoords<typename PairFunction::Coords1>( pair.element_id1_ );
    const auto coords2 = mesh2.getFaceCoords<typename PairFunction::Coords2>( pair.element_id2_ );
    const auto& pair_function = make_pair_function( pair_index );
    const auto pair_values_struct =
        EnzymePairDerivative<PairFunction>::valuesAndJacobian( coords1.view(), coords2.view(), pair_function );
    all_pair_values_view.quadrature_metadata[pair_index] = pair_values_struct.pair_value.quadrature_metadata;
    const auto pair_values = pair_values_struct.pair_value.values();
    for ( IndexT value_index{ 0 }; value_index < PairFunction::size_values; ++value_index ) {
      all_pair_values_view.setValue( pair_index, value_index, pair_values[value_index] );
      for ( IndexT coordinate{ 0 }; coordinate < PairFunction::size_coords; ++coordinate ) {
        all_pair_values_view.setJacobian( pair_index, value_index, coordinate,
                                          pair_values_struct.derivatives.jacobian( value_index, coordinate ) );
      }
    }
  } );
  return all_pair_values;
}

/**
 * @brief Evaluate values and coordinate Jacobians using the same function for every pair.
 * @tparam Exec Concrete execution mode for pair evaluation.
 * @tparam PairFunction Function evaluating two rank-two node-by-spatial-dimension coordinate views.
 * @param pairs Supplied element pairs in execution-accessible memory.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param pair_function Fixed pair function.
 * @return Owned values, Jacobians, and quadrature results in pair order.
 */
template <ExecutionMode Exec, PairFunctionType PairFunction>
  requires( PairFunction::Coords1::rank() == 2 && PairFunction::Coords2::rank() == 2 )
PairValueJacobianBuffer<PairFunction::size_values, PairFunction::size_coords> evaluatePairValuesAndJacobians(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2, PairFunction pair_function )
{
  return evaluatePairValuesAndJacobians<Exec>( pairs, mesh1, mesh2,
                                               detail::FixedPairFunctionFactory{ std::move( pair_function ) } );
}

/**
 * @brief Evaluate weighted Jacobians and Hessians of each pair function f and return their buffers.
 *
 * Let J_ij = df_i/dx_j and H_ijk = d^2 f_i/(dx_j dx_k). For fixed output weights w_i, write sum_i w_i J_ij and
 * sum_i w_i H_ijk. The weighted Jacobian has one entry per coordinate, and the weighted Hessian is a square coordinate
 * matrix. Function values and the full unweighted Jacobian are not returned. The weights multiply outputs of f;
 * they are distinct from quadrature weights, which are already included in f.
 *
 * For example, suppose function is an PairNodalGapIntegral of type PairFunction for two-node
 * edges and its quadrature has already been checked. Its four outputs are weighted gaps G0, G1 followed by areas A0,
 * A1. A hypothetical nodal LM calculation could use multipliers 2.0 and 3.0, and zero area weights, to
 * differentiate 2.0*G0
 * + 3.0*G1:
 * @code
 * auto derivatives = evaluatePairWeightedJacobiansAndHessians<Exec>(
 *     pairs, mesh1, mesh2, pair_function,
 *     [] TRIBOL_HOST_DEVICE( IndexT ) {
 *       return MdArray<RealT, PairFunction::size_values>{ 2.0, 3.0, 0.0, 0.0 };
 *     } );
 * @endcode
 * Each pair receives 2.0*J_G0 + 3.0*J_G1 and 2.0*H_G0 + 3.0*H_G1. An LM formulation could assemble the latter into
 * its residual Jacobian. This example uses the same multipliers for every pair; a production reader can
 * obtain different multipliers for each pair from the nodal field.
 *
 * @tparam PairFunction Pair function whose evaluate() result supplies the fixed-size vector f(x) and quadrature state.
 * @tparam WeightReader Device-callable object returning one pair's fixed value weights.
 * @tparam Exec Concrete execution mode for pair evaluation.
 * @param pairs Current pair list in execution-accessible memory.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param pair_function Fixed pair-function configuration.
 * @param read_weights Callable with signature `MdArray<RealT, PairFunction::size_values>(IndexT)`.
 * @return Owned weighted Jacobians and Hessians in pairs.getAllocatorID(), with one slot per pair. Empty input
 * returns zero slots. Evaluation finishes before returning; the arrays remain valid after pairs and the input meshes
 * are destroyed. Quadrature status is not returned or checked.
 * @pre The caller has checked pair quadrature for errors at these coordinates.
 */
template <ExecutionMode Exec, PairFunctionType PairFunction, typename WeightReader>
  requires( PairFunction::Coords1::rank() == 2 && PairFunction::Coords2::rank() == 2 )
PairJacobianHessianBuffer<PairFunction::size_coords> evaluatePairWeightedJacobiansAndHessians(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2, PairFunction pair_function,
    WeightReader read_weights )
{
  PairJacobianHessianBuffer<PairFunction::size_coords> all_pair_values( pairs.size(), pairs.getAllocatorID() );
  const auto all_pair_values_view = all_pair_values.view();
  const auto pairs_view = pairs.view();
  forAllExec<Exec>( pairs.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
    const auto pair = pairs_view[pair_index];
    const auto coords1 = mesh1.getFaceCoords<typename PairFunction::Coords1>( pair.element_id1_ );
    const auto coords2 = mesh2.getFaceCoords<typename PairFunction::Coords2>( pair.element_id2_ );
    const auto weights = read_weights( pair_index );
    const auto pair_values_struct = EnzymePairDerivative<PairFunction>::weightedJacobianAndHessian(
        coords1.view(), coords2.view(), pair_function, weights.view() );
    for ( IndexT coordinate_row{ 0 }; coordinate_row < PairFunction::size_coords; ++coordinate_row ) {
      all_pair_values_view.setJacobian( pair_index, coordinate_row, pair_values_struct.jacobian[coordinate_row] );
      for ( IndexT coordinate_column{ 0 }; coordinate_column < PairFunction::size_coords; ++coordinate_column ) {
        all_pair_values_view.setHessian( pair_index, coordinate_row, coordinate_column,
                                         pair_values_struct.hessian( coordinate_row, coordinate_column ) );
      }
    }
  } );
  return all_pair_values;
}

/**
 * @brief Evaluate each scalar pair function's value, Jacobian, and Hessian and return their buffers.
 *
 * For scalar f(x), write f, Jacobian entries J_j = df/dx_j, and Hessian entries H_jk = d^2 f/(dx_j dx_k). The Jacobian
 * has one entry per coordinate. AD supplies the value, derivatives, and quadrature state together. Failed or inactive
 * pairs receive zero values and derivatives; the caller must check quadrature results before using the outputs.
 * Active inputs retain their derivatives even when f(x) is zero.
 *
 * For example, suppose function is a configured PairEnergyIntegral of type PairFunction. A
 * quadrature-point formulation could request its scalar energy E, Jacobian J_E, and Hessian H_E together:
 * @code
 * auto results = evaluatePairValuesJacobiansAndHessians<Exec>( pairs, mesh1, mesh2, pair_function );
 * checkPairQuadratureMetadata<Exec>( results.quadratureMetadata() );
 * @endcode
 * After the check succeeds, the caller could sum E across pairs and MPI ranks, assemble J_E as the residual, and
 * assemble H_E as its residual Jacobian. The first derivatives are those of the input energy E, not of the assembled
 * residual function.
 *
 * @tparam PairFunction Scalar pair function whose evaluate() result supplies values(), activation, and quadrature
 * status.
 * @tparam Exec Concrete execution mode for pair evaluation.
 * @param pairs Current pair list in execution-accessible memory.
 * @param mesh1 Current first mesh.
 * @param mesh2 Current second mesh.
 * @param pair_function Fixed scalar pair function configuration.
 * @return Owned scalar values, quadrature results, Jacobians, and Hessians in pairs.getAllocatorID(), with one slot
 * per pair. Empty input returns zero slots. Evaluation finishes before returning; the arrays remain valid after pairs
 * and the input meshes are destroyed. Quadrature failures are recorded for the caller to check.
 */
template <ExecutionMode Exec, PairFunctionType PairFunction>
  requires( PairFunction::size_values == 1 && PairFunction::Coords1::rank() == 2 && PairFunction::Coords2::rank() == 2 )
PairValueJacobianHessianBuffer<PairFunction::size_coords> evaluatePairValuesJacobiansAndHessians(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2, PairFunction pair_function )
{
  PairValueJacobianHessianBuffer<PairFunction::size_coords> all_pair_values( pairs.size(), pairs.getAllocatorID() );
  const auto all_pair_values_view = all_pair_values.view();
  const auto pairs_view = pairs.view();
  forAllExec<Exec>( pairs.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
    const auto pair = pairs_view[pair_index];
    const auto coords1 = mesh1.getFaceCoords<typename PairFunction::Coords1>( pair.element_id1_ );
    const auto coords2 = mesh2.getFaceCoords<typename PairFunction::Coords2>( pair.element_id2_ );
    const auto pair_values_struct =
        EnzymePairDerivative<PairFunction>::valueJacobianAndHessian( coords1.view(), coords2.view(), pair_function );
    all_pair_values_view.values[pair_index] = pair_values_struct.pair_value.values()[0];
    all_pair_values_view.quadrature_metadata[pair_index] = pair_values_struct.pair_value.quadrature_metadata;
    for ( IndexT coordinate_row{ 0 }; coordinate_row < PairFunction::size_coords; ++coordinate_row ) {
      all_pair_values_view.derivatives.setJacobian( pair_index, coordinate_row,
                                                    pair_values_struct.derivatives.jacobian[coordinate_row] );
      for ( IndexT coordinate_column{ 0 }; coordinate_column < PairFunction::size_coords; ++coordinate_column ) {
        all_pair_values_view.derivatives.setHessian(
            pair_index, coordinate_row, coordinate_column,
            pair_values_struct.derivatives.hessian( coordinate_row, coordinate_column ) );
      }
    }
  } );
  return all_pair_values;
}
#endif  // TRIBOL_USE_ENZYME

}  // namespace tribol

#endif  // SRC_TRIBOL_ASSEMBLY_EVALUATEPAIRS_HPP_
