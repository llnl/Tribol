// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Evaluate frictionless and frictional single mortar with frozen-geometry or exact Jacobians.
 */
#ifndef SRC_TRIBOL_PHYSICS_SINGLEMORTARFORMULATION_HPP_
#define SRC_TRIBOL_PHYSICS_SINGLEMORTARFORMULATION_HPP_

#include "tribol/config.hpp"
#ifdef BUILD_REDECOMP
#include <memory>
#include <utility>
#include <vector>

#include "shared/infrastructure/Mpi.hpp"
#include "tribol/assembly/AssemblePairs.hpp"
#include "tribol/assembly/EdgeAveragedNodalNormalAssembler.hpp"
#include "tribol/physics/ContactFormulation.hpp"
#include "tribol/physics/integrals/FrictionalSingleMortarPairEvaluator.hpp"
#include "tribol/physics/integrals/SingleMortarPairEvaluator.hpp"
#include "tribol/search/PairListBuilder.hpp"

namespace tribol {

namespace detail {

/**
 * @brief Gather an element's previous-step coordinates in [node][spatial_dim] order.
 * @tparam NumNodes Number of nodes on the surface element.
 * @tparam SpatialDim Spatial dimension.
 * @param mesh Surface mesh with previous-step coordinates registered.
 * @param element_id Local element ID within mesh.
 * @return Previous-step nodal coordinates on the element.
 */
template <IndexT NumNodes, IndexT SpatialDim>
TRIBOL_HOST_DEVICE MdArray<RealT, NumNodes, SpatialDim> gatherPreviousCoords( MeshData::Viewer mesh, IndexT element_id )
{
  MdArray<RealT, NumNodes, SpatialDim> prev_coords{};
  for ( IndexT node = 0; node < NumNodes; ++node ) {
    const IndexT node_id = mesh.getGlobalNodeId( element_id, node );
    for ( IndexT d = 0; d < SpatialDim; ++d ) {
      prev_coords( node, d ) = mesh.getPreviousPosition()[d][node_id];
    }
  }
  return prev_coords;
}

/** @brief Assembled single mortar outputs together with surface normals and optional dn_dx for post-processing. */
struct SingleMortarAssemblyOutput {
  bool ok = false;                                ///< False when quadrature capacity overflowed on any rank.
  ContactFormulationResult result{};              ///< Assembled contact vectors and Jacobians.
  shared::ParVector surface_normals{};            ///< Edge-averaged nodal normals on surface true DOFs.
  std::unique_ptr<mfem::HypreParMatrix> dn_dx{};  ///< Surface normal Jacobian when exact derivatives are computed.
};

/**
 * @brief Transfer assembled surface normals (and optional dn_dx) onto dual submesh true DOFs for frictional output.
 * @param assembled Output returned by an assembleSingleMortar* helper.
 * @param jacobian_data Transfer paths for dual submesh and surface spaces.
 * @return Assembled result with nodal_normals (and dn_dx when present), or an empty result on overflow.
 */
inline ContactFormulationResult finalizeFrictionalSingleMortarOutput( SingleMortarAssemblyOutput&& assembled,
                                                                      const MfemJacobianData& jacobian_data )
{
  if ( !assembled.ok ) {
    return {};
  }
  auto dual_normals =
      transferEdgeAveragedNodalNormalsToDualSpace( assembled.surface_normals, assembled.dn_dx.get(), jacobian_data );
  assembled.result.nodal_normals = std::move( dual_normals.normals );
  assembled.result.dn_dx = std::move( dual_normals.dn_dx );
  return std::move( assembled.result );
}

/**
 * @brief Check that the dual submesh space has scalar DOFs for frictionless single mortar.
 * @param submesh_data Transfer data for the scalar dual submesh space.
 * @return True when the dual submesh space has scalar DOFs.
 */
inline bool hasValidScalarSingleMortarInputs( const MfemSubmeshData& submesh_data )
{
  return submesh_data.GetSubmeshFESpace().GetVDim() == 1;
}

/** @brief Return the root error message for invalid frictionless single mortar inputs. */
inline const char* scalarSingleMortarInvalidInputMessage()
{
  return "Single mortar requires current MFEM decomposition, reference coordinates, and an LM input "
         "on submesh true DOFs when calculating the residual.";
}

/**
 * @brief Check that the dual submesh space has vector DOFs and non-empty meshes provide previous-step coordinates.
 * @param mesh1 Current non-mortar mesh.
 * @param mesh2 Current mortar mesh.
 * @param submesh_data Transfer data for the 3D vector dual submesh space.
 * @param spatial_dim Spatial dimension of the formulation.
 * @return True when the dual submesh space has vector DOFs and non-empty meshes provide previous-step coordinates.
 */
inline bool hasValidFrictionalSingleMortarInputs( MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                                  const MfemSubmeshData& submesh_data, IndexT spatial_dim )
{
  return submesh_data.GetSubmeshFESpace().GetVDim() == spatial_dim &&
         ( mesh1.numberOfElements() == 0 || mesh1.hasPreviousPosition() ) &&
         ( mesh2.numberOfElements() == 0 || mesh2.hasPreviousPosition() );
}

/** @brief Return the root error message for invalid frictional single mortar inputs. */
inline const char* frictionalSingleMortarInvalidInputMessage()
{
  return "Frictional single mortar requires current MFEM decomposition, reference coordinates, previous-step "
         "coordinates, a 3D vector submesh space, and a 3D LM input on submesh true DOFs when calculating the "
         "residual.";
}

#ifdef TRIBOL_USE_ENZYME
/**
 * @brief Construct a matrix assembler with dual submesh rows and linear-surface nodal normal columns.
 * @tparam NumNodes Number of nodes per surface element.
 * @param mesh_data Transfer data supplying Redecomp FE space and element map.
 * @param submesh_data Transfer data supplying Redecomp dual field FE space.
 * @param jacobian_data Transfer paths for submesh rows and surface normal columns.
 * @param num_pairs Number of contributing pairs.
 * @param allocator_id Allocator for element blocks.
 * @return Configured matrix assembler for gap_dn.
 */
template <IndexT NumNodes>
MfemMatrixAssembler makeSubmeshNormalJacobianAssembler( const MfemMeshData& mesh_data,
                                                        const MfemSubmeshData& submesh_data,
                                                        const MfemJacobianData& jacobian_data, IndexT num_pairs,
                                                        int allocator_id )
{
  const auto& coords_fes = *mesh_data.GetRedecompResponse().FESpace();
  const auto& elem_map1 = mesh_data.GetElemMap1();
  return MfemMatrixAssembler( MfemMatrixSpace{ jacobian_data.SubmeshPath(), submesh_data.GetRedecompFESpace() },
                              MfemMatrixSpace{ jacobian_data.SurfacePath(), coords_fes },
                              std::vector<MfemMatrixBlock>{ { 0, 0, NumNodes, NumNodes, 0, 0, elem_map1, elem_map1 } },
                              num_pairs, allocator_id );
}
#endif

/**
 * @brief Assemble single mortar gaps and frozen-geometry gap Jacobian from a per-pair evaluator callable.
 * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
 * @tparam NumNodes Number of nodes per surface element.
 * @tparam SpatialDim Spatial dimension.
 * @tparam DualVDim Number of dual field components per node (1 for frictionless, SpatialDim for frictional).
 * @tparam Coords1 Geometry1 coordinate view type.
 * @tparam Coords2 Geometry2 coordinate view type.
 * @tparam EvaluatePair Device-callable `(pair, coords1, coords2, normals1) -> GapEvaluation`.
 * @param pairs Refined candidate pairs in local element numbering.
 * @param mesh1 Current non-mortar mesh with reference coordinates.
 * @param mesh2 Current mortar mesh.
 * @param mesh_data Transfer data for coordinates and element numbering.
 * @param submesh_data Transfer data for dual fields and gaps.
 * @param jacobian_data Transfer paths for assembled true DOFs.
 * @param evaluate_pair Per-pair gap evaluator.
 * @return Assembled gap, frozen weighted_gap_jacobian, and surface_normals, or ok=false on overflow.
 */
template <ExecutionMode Exec, IndexT NumNodes, IndexT SpatialDim, IndexT DualVDim, typename Coords1, typename Coords2,
          typename EvaluatePair>
SingleMortarAssemblyOutput assembleSingleMortarFrozenGaps( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                                           MeshData::Viewer mesh2, const MfemMeshData& mesh_data,
                                                           const MfemSubmeshData& submesh_data,
                                                           const MfemJacobianData& jacobian_data,
                                                           EvaluatePair evaluate_pair )
{
  constexpr IndexT size_geom1_coords = NumNodes * SpatialDim;
  constexpr IndexT size_dual_dofs = NumNodes * DualVDim;
  auto normals = assembleEdgeAveragedNodalNormals<Exec, NumNodes>( mesh1, mesh_data, jacobian_data );
  const auto* normal_values = normals.redecomp_normals.Read( isOnDevice( Exec ) );
  const IndexT num_normal_nodes = normals.redecomp_normals.FESpace()->GetNDofs();
  const auto allocator_id = pairs.getAllocatorID();
  const auto& field_fes = submesh_data.GetRedecompFESpace();
  const auto map1 = mesh_data.GetElemMap1().view();

  MfemElementVectorAssembler gap( jacobian_data.SubmeshPath(), field_fes, allocator_id );
  auto gap_dx = makeSubmeshFieldJacobianAssembler( mesh_data, submesh_data, jacobian_data, mesh1, mesh2, pairs.size(),
                                                   allocator_id );
  const auto gap_view = gap.view();
  const auto gap_dx_view = gap_dx.template view<size_dual_dofs, size_geom1_coords, 2>();

  const bool ok = forEachPairChecked<Exec, Coords1, Coords2>(
      pairs, mesh1, mesh2, submesh_data.GetSubmeshFESpace().GetComm(),
      [=] TRIBOL_HOST_DEVICE( IndexT index, const InterfacePair& pair, Coords1 coords1, Coords2 coords2 ) {
        const auto normals1 = gatherRedecompNodalVectors<NumNodes, SpatialDim>( mesh1, pair.element_id1_, normal_values,
                                                                                num_normal_nodes );
        const auto values = evaluate_pair( pair, coords1, coords2, normals1.view() );
        assembleElementFieldVector<NumNodes, DualVDim>( gap_view, map1[pair.element_id1_], values.gaps );
        gap_dx_view.packPair( index, pair, [&]( IndexT, IndexT row, IndexT column ) {
          return values.frozen_gap_jacobian( row, column );
        } );
        return values.metadata;
      } );
  if ( !ok ) {
    return {};
  }

  SingleMortarAssemblyOutput output;
  output.ok = true;
  output.result.gap.reset( gap.assemble().release() );
  output.result.weighted_gap_jacobian.reset( gap_dx.assemble().release() );
  output.surface_normals = std::move( normals.surface_normals );
  return output;
}

/**
 * @brief Assemble single mortar gaps, residuals, multiplier, df_dp, and frozen gap Jacobian from a per-pair callable.
 * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
 * @tparam NumNodes Number of nodes per surface element.
 * @tparam SpatialDim Spatial dimension.
 * @tparam DualVDim Number of dual field components per node (1 for frictionless, SpatialDim for frictional).
 * @tparam Coords1 Geometry1 coordinate view type.
 * @tparam Coords2 Geometry2 coordinate view type.
 * @tparam EvaluatePair Device-callable `(pair, coords1, coords2, normals1, multipliers, num_mult_nodes) ->
 * ResidualEvaluation`.
 * @param pairs Refined candidate pairs in local element numbering.
 * @param mesh1 Current non-mortar mesh with reference coordinates.
 * @param mesh2 Current mortar mesh.
 * @param mesh_data Transfer data for coordinates and element numbering.
 * @param submesh_data Transfer data for dual fields and gaps.
 * @param jacobian_data Transfer paths for assembled true DOFs.
 * @param multiplier Caller-supplied multipliers on submesh true DOFs.
 * @param evaluate_pair Per-pair residual evaluator.
 * @return Assembled gap, residual, pressure, df_dp, frozen weighted_gap_jacobian, and surface_normals.
 */
template <ExecutionMode Exec, IndexT NumNodes, IndexT SpatialDim, IndexT DualVDim, typename Coords1, typename Coords2,
          typename EvaluatePair>
SingleMortarAssemblyOutput assembleSingleMortarFrozenResiduals(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2, const MfemMeshData& mesh_data,
    const MfemSubmeshData& submesh_data, const MfemJacobianData& jacobian_data, const mfem::HypreParVector& multiplier,
    EvaluatePair evaluate_pair )
{
  constexpr IndexT size_geom1_coords = NumNodes * SpatialDim;
  constexpr IndexT size_dual_dofs = NumNodes * DualVDim;
  auto normals = assembleEdgeAveragedNodalNormals<Exec, NumNodes>( mesh1, mesh_data, jacobian_data );
  const auto* normal_values = normals.redecomp_normals.Read( isOnDevice( Exec ) );
  const IndexT num_normal_nodes = normals.redecomp_normals.FESpace()->GetNDofs();
  const auto redecomp_multiplier = submesh_data.TransferTrueDofsToRedecomp( multiplier );
  const auto* multipliers = redecomp_multiplier.Read( isOnDevice( Exec ) );
  const IndexT num_multiplier_nodes = redecomp_multiplier.FESpace()->GetNDofs();
  const auto allocator_id = pairs.getAllocatorID();
  const auto& coords_fes = *mesh_data.GetRedecompResponse().FESpace();
  const auto& field_fes = submesh_data.GetRedecompFESpace();
  const auto map1 = mesh_data.GetElemMap1().view();
  const auto map2 = mesh_data.GetElemMap2().view();

  MfemElementVectorAssembler gap( jacobian_data.SubmeshPath(), field_fes, allocator_id );
  MfemElementVectorAssembler residual( jacobian_data.ParentPath(), coords_fes, allocator_id );
  auto gap_dx = makeSubmeshFieldJacobianAssembler( mesh_data, submesh_data, jacobian_data, mesh1, mesh2, pairs.size(),
                                                   allocator_id );
  const auto gap_view = gap.view();
  const auto residual_view = residual.view();
  const auto gap_dx_view = gap_dx.template view<size_dual_dofs, size_geom1_coords, 2>();

  const bool ok = forEachPairChecked<Exec, Coords1, Coords2>(
      pairs, mesh1, mesh2, submesh_data.GetSubmeshFESpace().GetComm(),
      [=] TRIBOL_HOST_DEVICE( IndexT index, const InterfacePair& pair, Coords1 coords1, Coords2 coords2 ) {
        const auto normals1 = gatherRedecompNodalVectors<NumNodes, SpatialDim>( mesh1, pair.element_id1_, normal_values,
                                                                                num_normal_nodes );
        const auto values = evaluate_pair( pair, coords1, coords2, normals1.view(), multipliers, num_multiplier_nodes );
        assembleElementFieldVector<NumNodes, DualVDim>( gap_view, map1[pair.element_id1_], values.gap.gaps );
        assembleElementResidualVectors<NumNodes, SpatialDim>( residual_view, map1[pair.element_id1_],
                                                              map2[pair.element_id2_], values.residuals );
        gap_dx_view.packPair( index, pair, [&]( IndexT, IndexT row, IndexT column ) {
          return values.gap.frozen_gap_jacobian( row, column );
        } );
        return values.gap.metadata;
      } );
  if ( !ok ) {
    return {};
  }

  auto gap_jacobian = gap_dx.assemble();
  SingleMortarAssemblyOutput output;
  output.ok = true;
  output.result.gap.reset( gap.assemble().release() );
  output.result.residual.reset( residual.assemble().release() );
  output.result.pressure.reset( shared::ParVector( multiplier ).release() );
  output.result.df_dp.reset( gap_jacobian.transpose().release() );
  output.result.weighted_gap_jacobian.reset( gap_jacobian.release() );
  output.surface_normals = std::move( normals.surface_normals );
  return output;
}

#ifdef TRIBOL_USE_ENZYME
/**
 * @brief Assemble single mortar gaps and exact gap Jacobian (including gap_dn * dn_dx) from a per-pair callable.
 * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
 * @tparam NumNodes Number of nodes per surface element.
 * @tparam SpatialDim Spatial dimension.
 * @tparam DualVDim Number of dual field components per node (1 for frictionless, SpatialDim for frictional).
 * @tparam Coords1 Geometry1 coordinate view type.
 * @tparam Coords2 Geometry2 coordinate view type.
 * @tparam EvaluatePair Device-callable `(pair, coords1, coords2, normals1) -> GapEvaluationAndPartials`.
 * @param pairs Refined candidate pairs in local element numbering.
 * @param mesh1 Current non-mortar mesh with reference coordinates.
 * @param mesh2 Current mortar mesh.
 * @param mesh_data Transfer data for coordinates and element numbering.
 * @param submesh_data Transfer data for dual fields and gaps.
 * @param jacobian_data Transfer paths for assembled true DOFs.
 * @param evaluate_pair Per-pair differentiated gap evaluator.
 * @return Assembled gap, exact weighted_gap_jacobian, surface_normals, and surface dn_dx.
 */
template <ExecutionMode Exec, IndexT NumNodes, IndexT SpatialDim, IndexT DualVDim, typename Coords1, typename Coords2,
          typename EvaluatePair>
SingleMortarAssemblyOutput assembleSingleMortarExactGaps( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                                          MeshData::Viewer mesh2, const MfemMeshData& mesh_data,
                                                          const MfemSubmeshData& submesh_data,
                                                          const MfemJacobianData& jacobian_data,
                                                          EvaluatePair evaluate_pair )
{
  constexpr IndexT size_geom1_coords = NumNodes * SpatialDim;
  constexpr IndexT size_dual_dofs = NumNodes * DualVDim;
  auto normals = assembleEdgeAveragedNodalNormalsAndJacobian<Exec, NumNodes>( mesh1, mesh_data, jacobian_data );
  const auto* normal_values = normals.redecomp_normals.Read( isOnDevice( Exec ) );
  const IndexT num_normal_nodes = normals.redecomp_normals.FESpace()->GetNDofs();
  const auto allocator_id = pairs.getAllocatorID();
  const auto& field_fes = submesh_data.GetRedecompFESpace();
  const auto map1 = mesh_data.GetElemMap1().view();

  MfemElementVectorAssembler gap( jacobian_data.SubmeshPath(), field_fes, allocator_id );
  auto gap_dx = makeSubmeshFieldJacobianAssembler( mesh_data, submesh_data, jacobian_data, mesh1, mesh2, pairs.size(),
                                                   allocator_id );
  auto gap_dn = makeSubmeshNormalJacobianAssembler<NumNodes>( mesh_data, submesh_data, jacobian_data, pairs.size(),
                                                              allocator_id );
  const auto gap_view = gap.view();
  const auto gap_dx_view = gap_dx.template view<size_dual_dofs, size_geom1_coords, 2>();
  const auto gap_dn_view = gap_dn.template view<size_dual_dofs, size_geom1_coords, 1>();

  const bool ok = forEachPairChecked<Exec, Coords1, Coords2>(
      pairs, mesh1, mesh2, submesh_data.GetSubmeshFESpace().GetComm(),
      [=] TRIBOL_HOST_DEVICE( IndexT index, const InterfacePair& pair, Coords1 coords1, Coords2 coords2 ) {
        const auto normals1 = gatherRedecompNodalVectors<NumNodes, SpatialDim>( mesh1, pair.element_id1_, normal_values,
                                                                                num_normal_nodes );
        const auto differentiated = evaluate_pair( pair, coords1, coords2, normals1.view() );
        assembleElementFieldVector<NumNodes, DualVDim>( gap_view, map1[pair.element_id1_],
                                                        differentiated.evaluation.gaps );
        gap_dx_view.packPair(
            index, pair, [&]( IndexT, IndexT row, IndexT column ) { return differentiated.gap_dx( row, column ); } );
        gap_dn_view.packPair(
            index, pair, [&]( IndexT, IndexT row, IndexT column ) { return differentiated.gap_dn( row, column ); } );
        return differentiated.evaluation.metadata;
      } );
  if ( !ok ) {
    return {};
  }

  auto gap_jacobian = gap_dx.assemble();
  const shared::ParSparseMatView dn_dx( normals.dn_dx.get() );
  gap_jacobian += gap_dn.assemble() * dn_dx;

  SingleMortarAssemblyOutput output;
  output.ok = true;
  output.result.gap.reset( gap.assemble().release() );
  output.result.weighted_gap_jacobian.reset( gap_jacobian.release() );
  output.surface_normals = std::move( normals.surface_normals );
  output.dn_dx = std::move( normals.dn_dx );
  return output;
}

/**
 * @brief Assemble single mortar gaps, residuals, df_dp, fixed-normal df_dx, and exact dg_dx from a per-pair callable.
 *
 * Callers whose residual depends on nodal normals (frictionless single mortar) can pack residual_dn inside
 * evaluate_pair and add residual_dn.assemble() * dn_dx using the returned dn_dx matrix.
 *
 * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
 * @tparam NumNodes Number of nodes per surface element.
 * @tparam SpatialDim Spatial dimension.
 * @tparam DualVDim Number of dual field components per node (1 for frictionless, SpatialDim for frictional).
 * @tparam Coords1 Geometry1 coordinate view type.
 * @tparam Coords2 Geometry2 coordinate view type.
 * @tparam EvaluatePair Device-callable `(index, pair, coords1, coords2, normals1, multipliers, num_mult_nodes) ->
 * ResidualEvaluationAndPartials`.
 * @param pairs Refined candidate pairs in local element numbering.
 * @param mesh1 Current non-mortar mesh with reference coordinates.
 * @param mesh2 Current mortar mesh.
 * @param mesh_data Transfer data for coordinates and element numbering.
 * @param submesh_data Transfer data for dual fields and gaps.
 * @param jacobian_data Transfer paths for assembled true DOFs.
 * @param multiplier Caller-supplied multipliers on submesh true DOFs.
 * @param evaluate_pair Per-pair differentiated residual evaluator.
 * @return Assembled gap, residual, pressure, df_dp, fixed-normal df_dx, exact weighted_gap_jacobian, surface_normals,
 * and surface dn_dx.
 */
template <ExecutionMode Exec, IndexT NumNodes, IndexT SpatialDim, IndexT DualVDim, typename Coords1, typename Coords2,
          typename EvaluatePair>
SingleMortarAssemblyOutput assembleSingleMortarExactResiduals(
    const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1, MeshData::Viewer mesh2, const MfemMeshData& mesh_data,
    const MfemSubmeshData& submesh_data, const MfemJacobianData& jacobian_data, const mfem::HypreParVector& multiplier,
    EvaluatePair evaluate_pair )
{
  constexpr IndexT size_geom1_coords = NumNodes * SpatialDim;
  constexpr IndexT size_dual_dofs = NumNodes * DualVDim;
  auto normals = assembleEdgeAveragedNodalNormalsAndJacobian<Exec, NumNodes>( mesh1, mesh_data, jacobian_data );
  const auto* normal_values = normals.redecomp_normals.Read( isOnDevice( Exec ) );
  const IndexT num_normal_nodes = normals.redecomp_normals.FESpace()->GetNDofs();
  const auto redecomp_multiplier = submesh_data.TransferTrueDofsToRedecomp( multiplier );
  const auto* multipliers = redecomp_multiplier.Read( isOnDevice( Exec ) );
  const IndexT num_multiplier_nodes = redecomp_multiplier.FESpace()->GetNDofs();
  const auto allocator_id = pairs.getAllocatorID();
  const auto& coords_fes = *mesh_data.GetRedecompResponse().FESpace();
  const auto& field_fes = submesh_data.GetRedecompFESpace();
  const auto& coordinate_path = jacobian_data.ParentPath();
  const auto& pressure_path = jacobian_data.SubmeshPath();
  const auto& elem_map1 = mesh_data.GetElemMap1();
  const auto map1 = elem_map1.view();
  const auto map2 = mesh_data.GetElemMap2().view();

  MfemElementVectorAssembler gap( pressure_path, field_fes, allocator_id );
  MfemElementVectorAssembler residual( coordinate_path, coords_fes, allocator_id );
  auto gap_dx = makeSubmeshFieldJacobianAssembler( mesh_data, submesh_data, jacobian_data, mesh1, mesh2, pairs.size(),
                                                   allocator_id );
  auto frozen_gap_dx = makeSubmeshFieldJacobianAssembler( mesh_data, submesh_data, jacobian_data, mesh1, mesh2,
                                                          pairs.size(), allocator_id );
  auto residual_dx =
      makeResidualJacobianAssembler( mesh_data, jacobian_data, mesh1, mesh2, pairs.size(), allocator_id );
  auto gap_dn = makeSubmeshNormalJacobianAssembler<NumNodes>( mesh_data, submesh_data, jacobian_data, pairs.size(),
                                                              allocator_id );

  const auto gap_view = gap.view();
  const auto residual_view = residual.view();
  const auto gap_dx_view = gap_dx.template view<size_dual_dofs, size_geom1_coords, 2>();
  const auto frozen_gap_dx_view = frozen_gap_dx.template view<size_dual_dofs, size_geom1_coords, 2>();
  const auto residual_dx_view = residual_dx.template view<size_geom1_coords, size_geom1_coords, 4>();
  const auto gap_dn_view = gap_dn.template view<size_dual_dofs, size_geom1_coords, 1>();

  const bool ok = forEachPairChecked<Exec, Coords1, Coords2>(
      pairs, mesh1, mesh2, submesh_data.GetSubmeshFESpace().GetComm(),
      [=] TRIBOL_HOST_DEVICE( IndexT index, const InterfacePair& pair, Coords1 coords1, Coords2 coords2 ) {
        const auto normals1 = gatherRedecompNodalVectors<NumNodes, SpatialDim>( mesh1, pair.element_id1_, normal_values,
                                                                                num_normal_nodes );
        const auto differentiated =
            evaluate_pair( index, pair, coords1, coords2, normals1.view(), multipliers, num_multiplier_nodes );
        assembleElementFieldVector<NumNodes, DualVDim>( gap_view, map1[pair.element_id1_],
                                                        differentiated.evaluation.gap.gaps );
        assembleElementResidualVectors<NumNodes, SpatialDim>(
            residual_view, map1[pair.element_id1_], map2[pair.element_id2_], differentiated.evaluation.residuals );
        gap_dx_view.packPair(
            index, pair, [&]( IndexT, IndexT row, IndexT column ) { return differentiated.gap_dx( row, column ); } );
        gap_dn_view.packPair(
            index, pair, [&]( IndexT, IndexT row, IndexT column ) { return differentiated.gap_dn( row, column ); } );
        frozen_gap_dx_view.packPair( index, pair, [&]( IndexT, IndexT row, IndexT column ) {
          return differentiated.evaluation.gap.frozen_gap_jacobian( row, column );
        } );
        residual_dx_view.packPair( index, pair, [&]( IndexT, IndexT row, IndexT column ) {
          return differentiated.residual_dx( row, column );
        } );
        return differentiated.evaluation.gap.metadata;
      } );
  if ( !ok ) {
    return {};
  }

  const shared::ParSparseMatView dn_dx( normals.dn_dx.get() );
  auto gap_jacobian = gap_dx.assemble();
  gap_jacobian += gap_dn.assemble() * dn_dx;

  SingleMortarAssemblyOutput output;
  output.ok = true;
  output.result.gap.reset( gap.assemble().release() );
  output.result.residual.reset( residual.assemble().release() );
  output.result.pressure.reset( shared::ParVector( multiplier ).release() );
  output.result.df_dp.reset( frozen_gap_dx.assemble().transpose().release() );
  output.result.df_dx.reset( residual_dx.assemble().release() );
  output.result.weighted_gap_jacobian.reset( gap_jacobian.release() );
  output.surface_normals = std::move( normals.surface_normals );
  output.dn_dx = std::move( normals.dn_dx );
  return output;
}
#endif  // TRIBOL_USE_ENZYME

}  // namespace detail

/**
 * @brief Assemble frictionless single mortar gaps, residuals, and frozen-geometry Jacobians.
 *
 * In residual mode, df_dp is assembled as the transpose of the frozen weighted-gap Jacobian and df_dx is left null.
 */
struct SingleMortarFrozenJacobian {
  /// Pair evaluator used by SingleMortarFormulation for this Jacobian mode.
  template <typename RuleGenerator>
  using PairEvaluator = detail::SingleMortarPairEvaluator<RuleGenerator>;

  const MfemMeshData& mesh_data;          ///< Transfer data for coordinates and element numbering.
  const MfemSubmeshData& submesh_data;    ///< Transfer data for scalar LM pressure and gaps.
  const MfemJacobianData& jacobian_data;  ///< Transfer paths for assembled true DOFs.

  /** @brief Check that the dual submesh space has scalar DOFs. */
  bool hasValidInputs( MeshData::Viewer, MeshData::Viewer, IndexT ) const
  {
    return detail::hasValidScalarSingleMortarInputs( submesh_data );
  }

  /** @brief Return the root error message reported when input validation fails. */
  const char* invalidInputMessage() const { return detail::scalarSingleMortarInvalidInputMessage(); }

  /**
   * @brief Assemble weighted gaps and the frozen weighted-gap Jacobian.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @param evaluator Configured pair evaluator.
   * @return Owned gap and frozen weighted-gap Jacobian, or an empty result on quadrature overflow.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeGaps( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                        MeshData::Viewer mesh2, const PairEvaluator& evaluator ) const
  {
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    return detail::assembleSingleMortarFrozenGaps<Exec, PairEvaluator::num_nodes1, PairEvaluator::spatial_dim, 1,
                                                  Coords1, Coords2>(
               pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data,
               [evaluator] TRIBOL_HOST_DEVICE( const InterfacePair&, Coords1 coords1, Coords2 coords2,
                                               Coords1 normals1 ) {
                 return evaluator.evaluateGaps( coords1, coords2, normals1 );
               } )
        .result;
  }

  /**
   * @brief Assemble weighted gaps, residuals, pressure, frozen gap Jacobian, and df_dp; leave df_dx null.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @param evaluator Configured pair evaluator.
   * @param multiplier Caller-supplied pressure on submesh true DOFs.
   * @return Owned gap, residual, pressure, weighted-gap Jacobian, and df_dp, or an empty result on overflow.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeResiduals( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                             MeshData::Viewer mesh2, const PairEvaluator& evaluator,
                                             const mfem::HypreParVector& multiplier ) const
  {
    constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    return detail::assembleSingleMortarFrozenResiduals<Exec, num_nodes, PairEvaluator::spatial_dim, 1, Coords1,
                                                       Coords2>(
               pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data, multiplier,
               [mesh1, evaluator] TRIBOL_HOST_DEVICE( const InterfacePair& pair, Coords1 coords1, Coords2 coords2,
                                                      Coords1 normals1, const RealT* pressures, IndexT ) {
                 const auto pressures1 =
                     detail::gatherRedecompNodalScalars<num_nodes>( mesh1, pair.element_id1_, pressures );
                 return evaluator.evaluateResiduals( coords1, coords2, normals1, pressures1.view() );
               } )
        .result;
  }
};

/**
 * @brief Assemble frictional single mortar 3D kinematic gaps, residuals, nodal normals, and frozen-geometry Jacobians.
 *
 * In residual mode, df_dp is assembled as the transpose of the frozen kinematic-gap Jacobian and df_dx is left null.
 */
struct FrictionalSingleMortarFrozenJacobian {
  /// Pair evaluator used by SingleMortarFormulation for this Jacobian mode.
  template <typename RuleGenerator>
  using PairEvaluator = detail::FrictionalSingleMortarPairEvaluator<RuleGenerator>;

  const MfemMeshData& mesh_data;          ///< Transfer data for coordinates and element numbering.
  const MfemSubmeshData& submesh_data;    ///< Transfer data for 3D vector LM and kinematic gaps.
  const MfemJacobianData& jacobian_data;  ///< Transfer paths for assembled true DOFs.

  /** @brief Check that the dual submesh space has vector DOFs and non-empty meshes provide previous-step coordinates.
   */
  bool hasValidInputs( MeshData::Viewer mesh1, MeshData::Viewer mesh2, IndexT spatial_dim ) const
  {
    return detail::hasValidFrictionalSingleMortarInputs( mesh1, mesh2, submesh_data, spatial_dim );
  }

  /** @brief Return the root error message reported when input validation fails. */
  const char* invalidInputMessage() const { return detail::frictionalSingleMortarInvalidInputMessage(); }

  /**
   * @brief Assemble 3D kinematic gaps, dual-space unit nodal normals, and the frozen kinematic-gap Jacobian.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured frictional single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference and previous-step coordinates.
   * @param mesh2 Current mortar mesh with previous-step coordinates.
   * @param evaluator Configured pair evaluator.
   * @return Owned 3D gap, nodal_normals, and frozen weighted_gap_jacobian, or empty on overflow.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeGaps( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                        MeshData::Viewer mesh2, const PairEvaluator& evaluator ) const
  {
    constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
    constexpr IndexT spatial_dim = PairEvaluator::spatial_dim;
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    auto assembled =
        detail::assembleSingleMortarFrozenGaps<Exec, num_nodes, spatial_dim, spatial_dim, Coords1, Coords2>(
            pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data,
            [mesh1, mesh2, evaluator] TRIBOL_HOST_DEVICE( const InterfacePair& pair, Coords1 coords1, Coords2 coords2,
                                                          Coords1 normals1 ) {
              const auto prev1 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh1, pair.element_id1_ );
              const auto prev2 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh2, pair.element_id2_ );
              return evaluator.evaluateGaps( coords1, coords2, prev1.view(), prev2.view(), normals1 );
            } );
    return detail::finalizeFrictionalSingleMortarOutput( std::move( assembled ), jacobian_data );
  }

  /**
   * @brief Assemble 3D kinematic gaps, residuals, multipliers, nodal normals, frozen gap Jacobian, and df_dp.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured frictional single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference and previous-step coordinates.
   * @param mesh2 Current mortar mesh with previous-step coordinates.
   * @param evaluator Configured pair evaluator.
   * @param multiplier Caller-supplied 3D global Cartesian multipliers on submesh true DOFs.
   * @return Owned gap, residual, pressure, nodal_normals, weighted_gap_jacobian, and df_dp; df_dx is null.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeResiduals( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                             MeshData::Viewer mesh2, const PairEvaluator& evaluator,
                                             const mfem::HypreParVector& multiplier ) const
  {
    constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
    constexpr IndexT spatial_dim = PairEvaluator::spatial_dim;
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    auto assembled =
        detail::assembleSingleMortarFrozenResiduals<Exec, num_nodes, spatial_dim, spatial_dim, Coords1, Coords2>(
            pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data, multiplier,
            [mesh1, mesh2, evaluator] TRIBOL_HOST_DEVICE( const InterfacePair& pair, Coords1 coords1, Coords2 coords2,
                                                          Coords1 normals1, const RealT* multipliers,
                                                          IndexT num_multiplier_nodes ) {
              const auto prev1 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh1, pair.element_id1_ );
              const auto prev2 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh2, pair.element_id2_ );
              const auto mult1 = detail::gatherRedecompNodalVectors<num_nodes, spatial_dim>(
                  mesh1, pair.element_id1_, multipliers, num_multiplier_nodes );
              return evaluator.evaluateResiduals( coords1, coords2, prev1.view(), prev2.view(), normals1,
                                                  mult1.view() );
            } );
    return detail::finalizeFrictionalSingleMortarOutput( std::move( assembled ), jacobian_data );
  }
};

#ifdef TRIBOL_USE_ENZYME
/**
 * @brief Assemble frictionless single mortar gaps, residuals, and exact coordinate Jacobians including weight and
 * normal derivatives.
 */
struct SingleMortarExactJacobian {
  /// Pair evaluator used by SingleMortarFormulation for this Jacobian mode.
  template <typename RuleGenerator>
  using PairEvaluator = detail::SingleMortarPairEvaluator<RuleGenerator>;

  const MfemMeshData& mesh_data;          ///< Transfer data for coordinates and element numbering.
  const MfemSubmeshData& submesh_data;    ///< Transfer data for scalar LM pressure and gaps.
  const MfemJacobianData& jacobian_data;  ///< Transfer paths for assembled true DOFs.

  /** @brief Check that the dual submesh space has scalar DOFs. */
  bool hasValidInputs( MeshData::Viewer, MeshData::Viewer, IndexT ) const
  {
    return detail::hasValidScalarSingleMortarInputs( submesh_data );
  }

  /** @brief Return the root error message reported when input validation fails. */
  const char* invalidInputMessage() const { return detail::scalarSingleMortarInvalidInputMessage(); }

  /**
   * @brief Assemble weighted gaps and the exact weighted-gap coordinate Jacobian.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @param evaluator Configured pair evaluator.
   * @return Owned gap and exact weighted-gap Jacobian, or an empty result on quadrature overflow.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeGaps( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                        MeshData::Viewer mesh2, const PairEvaluator& evaluator ) const
  {
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    return detail::assembleSingleMortarExactGaps<Exec, PairEvaluator::num_nodes1, PairEvaluator::spatial_dim, 1,
                                                 Coords1, Coords2>(
               pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data,
               [evaluator] TRIBOL_HOST_DEVICE( const InterfacePair&, Coords1 coords1, Coords2 coords2,
                                               Coords1 normals1 ) {
                 return evaluator.evaluateAndDifferentiateGaps( coords1, coords2, normals1 );
               } )
        .result;
  }

  /**
   * @brief Assemble weighted gaps, residuals, pressure, exact weighted-gap Jacobian, df_dp, and exact df_dx.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @param evaluator Configured pair evaluator.
   * @param multiplier Caller-supplied pressure on submesh true DOFs.
   * @return Owned gap, residual, pressure, exact weighted-gap Jacobian, df_dp, and exact df_dx, or empty on overflow.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeResiduals( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                             MeshData::Viewer mesh2, const PairEvaluator& evaluator,
                                             const mfem::HypreParVector& multiplier ) const
  {
    constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
    constexpr IndexT spatial_dim = PairEvaluator::spatial_dim;
    constexpr IndexT size_geom1_coords = PairEvaluator::size_geom1_coords;
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    const auto& coords_fes = *mesh_data.GetRedecompResponse().FESpace();
    const auto& elem_map1 = mesh_data.GetElemMap1();
    const auto& elem_map2 = mesh_data.GetElemMap2();
    MfemMatrixAssembler residual_dn(
        MfemMatrixSpace{ jacobian_data.ParentPath(), coords_fes },
        MfemMatrixSpace{ jacobian_data.SurfacePath(), coords_fes },
        std::vector<MfemMatrixBlock>{ { 0, 0, num_nodes, num_nodes, 0, 0, elem_map1, elem_map1 },
                                      { 1, 0, num_nodes, num_nodes, size_geom1_coords, 0, elem_map2, elem_map1 } },
        pairs.size(), pairs.getAllocatorID() );
    const auto residual_dn_view = residual_dn.template view<size_geom1_coords, size_geom1_coords, 2>();

    auto assembled = detail::assembleSingleMortarExactResiduals<Exec, num_nodes, spatial_dim, 1, Coords1, Coords2>(
        pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data, multiplier,
        [mesh1, evaluator, residual_dn_view] TRIBOL_HOST_DEVICE( IndexT index, const InterfacePair& pair,
                                                                 Coords1 coords1, Coords2 coords2, Coords1 normals1,
                                                                 const RealT* pressures, IndexT ) {
          const auto pressures1 = detail::gatherRedecompNodalScalars<num_nodes>( mesh1, pair.element_id1_, pressures );
          const auto differentiated =
              evaluator.evaluateAndDifferentiateResiduals( coords1, coords2, normals1, pressures1.view() );
          residual_dn_view.packPair( index, pair, [&]( IndexT, IndexT row, IndexT column ) {
            return differentiated.residual_dn( row, column );
          } );
          return differentiated;
        } );
    if ( !assembled.ok ) {
      return {};
    }

    const shared::ParSparseMatView dn_dx( assembled.dn_dx.get() );
    shared::ParSparseMat residual_jacobian( std::move( assembled.result.df_dx ) );
    residual_jacobian += residual_dn.assemble() * dn_dx;
    assembled.result.df_dx.reset( residual_jacobian.release() );
    return std::move( assembled.result );
  }
};

/**
 * @brief Assemble frictional single mortar 3D kinematic gaps, residuals, nodal normals, and exact Jacobians.
 *
 * Includes mortar weight derivatives and normal derivatives (gap_dn * dn_dx) for weighted_gap_jacobian, mortar weight
 * derivatives for df_dx, and transfers both nodal_normals and dn_dx onto dual submesh true DOFs.
 */
struct FrictionalSingleMortarExactJacobian {
  /// Pair evaluator used by SingleMortarFormulation for this Jacobian mode.
  template <typename RuleGenerator>
  using PairEvaluator = detail::FrictionalSingleMortarPairEvaluator<RuleGenerator>;

  const MfemMeshData& mesh_data;          ///< Transfer data for coordinates and element numbering.
  const MfemSubmeshData& submesh_data;    ///< Transfer data for 3D vector LM and kinematic gaps.
  const MfemJacobianData& jacobian_data;  ///< Transfer paths for assembled true DOFs.

  /** @brief Check that the dual submesh space has vector DOFs and non-empty meshes provide previous-step coordinates.
   */
  bool hasValidInputs( MeshData::Viewer mesh1, MeshData::Viewer mesh2, IndexT spatial_dim ) const
  {
    return detail::hasValidFrictionalSingleMortarInputs( mesh1, mesh2, submesh_data, spatial_dim );
  }

  /** @brief Return the root error message reported when input validation fails. */
  const char* invalidInputMessage() const { return detail::frictionalSingleMortarInvalidInputMessage(); }

  /**
   * @brief Assemble 3D kinematic gaps, dual-space unit nodal normals, dn_dx, and exact weighted_gap_jacobian.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured frictional single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference and previous-step coordinates.
   * @param mesh2 Current mortar mesh with previous-step coordinates.
   * @param evaluator Configured pair evaluator.
   * @return Owned 3D gap, nodal_normals, dn_dx, and exact weighted_gap_jacobian, or empty on overflow.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeGaps( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                        MeshData::Viewer mesh2, const PairEvaluator& evaluator ) const
  {
    constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
    constexpr IndexT spatial_dim = PairEvaluator::spatial_dim;
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    auto assembled = detail::assembleSingleMortarExactGaps<Exec, num_nodes, spatial_dim, spatial_dim, Coords1, Coords2>(
        pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data,
        [mesh1, mesh2, evaluator] TRIBOL_HOST_DEVICE( const InterfacePair& pair, Coords1 coords1, Coords2 coords2,
                                                      Coords1 normals1 ) {
          const auto prev1 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh1, pair.element_id1_ );
          const auto prev2 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh2, pair.element_id2_ );
          return evaluator.evaluateAndDifferentiateGaps( coords1, coords2, prev1.view(), prev2.view(), normals1 );
        } );
    return detail::finalizeFrictionalSingleMortarOutput( std::move( assembled ), jacobian_data );
  }

  /**
   * @brief Assemble 3D kinematic gaps, residuals, multipliers, nodal normals, dn_dx, df_dp, df_dx, and exact dg_dx.
   * @tparam Exec Concrete execution mode for normal assembly and pair evaluation.
   * @tparam PairEvaluator Configured frictional single mortar pair evaluator.
   * @param pairs Refined candidate pairs in local element numbering.
   * @param mesh1 Current non-mortar mesh with reference and previous-step coordinates.
   * @param mesh2 Current mortar mesh with previous-step coordinates.
   * @param evaluator Configured pair evaluator.
   * @param multiplier Caller-supplied 3D global Cartesian multipliers on submesh true DOFs.
   * @return Owned gap, residual, pressure, nodal_normals, dn_dx, df_dp, df_dx, and weighted_gap_jacobian.
   */
  template <ExecutionMode Exec, typename PairEvaluator>
  ContactFormulationResult computeResiduals( const ArrayT<InterfacePair>& pairs, MeshData::Viewer mesh1,
                                             MeshData::Viewer mesh2, const PairEvaluator& evaluator,
                                             const mfem::HypreParVector& multiplier ) const
  {
    constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
    constexpr IndexT spatial_dim = PairEvaluator::spatial_dim;
    using Coords1 = typename PairEvaluator::Coords1;
    using Coords2 = typename PairEvaluator::Coords2;
    auto assembled =
        detail::assembleSingleMortarExactResiduals<Exec, num_nodes, spatial_dim, spatial_dim, Coords1, Coords2>(
            pairs, mesh1, mesh2, mesh_data, submesh_data, jacobian_data, multiplier,
            [mesh1, mesh2, evaluator] TRIBOL_HOST_DEVICE( IndexT, const InterfacePair& pair, Coords1 coords1,
                                                          Coords2 coords2, Coords1 normals1, const RealT* multipliers,
                                                          IndexT num_multiplier_nodes ) {
              const auto prev1 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh1, pair.element_id1_ );
              const auto prev2 = detail::gatherPreviousCoords<num_nodes, spatial_dim>( mesh2, pair.element_id2_ );
              const auto mult1 = detail::gatherRedecompNodalVectors<num_nodes, spatial_dim>(
                  mesh1, pair.element_id1_, multipliers, num_multiplier_nodes );
              return evaluator.evaluateAndDifferentiateResiduals( coords1, coords2, prev1.view(), prev2.view(),
                                                                  normals1, mult1.view() );
            } );
    return detail::finalizeFrictionalSingleMortarOutput( std::move( assembled ), jacobian_data );
  }
};
#endif  // TRIBOL_USE_ENZYME

/**
 * @brief Assemble nodal single mortar on parent displacement and submesh multiplier true DOFs.
 * @tparam Exec Execution mode for search and evaluation kernels.
 * @tparam RuleGenerator Generates quadrature on the full projected overlap.
 * @tparam JacobianMode Selects frictionless or frictional and frozen-geometry or exact Jacobian assembly
 * (SingleMortarFrozenJacobian, SingleMortarExactJacobian, FrictionalSingleMortarFrozenJacobian, or
 * FrictionalSingleMortarExactJacobian).
 */
template <ExecutionMode Exec, typename RuleGenerator, typename JacobianMode>
class SingleMortarFormulation final : public ContactFormulation {
  using PairEvaluator = typename JacobianMode::template PairEvaluator<RuleGenerator>;
  static constexpr IndexT num_nodes = PairEvaluator::num_nodes1;
  static constexpr IndexT spatial_dim = PairEvaluator::spatial_dim;
  static_assert( PairEvaluator::num_nodes2 == num_nodes );

 public:
  /**
   * @brief Keep the search, integration, and Jacobian mode settings.
   * @param rule_generator Generates the pair's quadrature.
   * @param jacobian_mode Selects frictionless or frictional and frozen-geometry or exact Jacobian evaluation.
   * @param pair_builder Owns the coarse and refined searches.
   */
  SingleMortarFormulation( RuleGenerator rule_generator, JacobianMode jacobian_mode, PairListBuilder pair_builder )
      : evaluator_( std::move( rule_generator ) ),
        jacobian_mode_( std::move( jacobian_mode ) ),
        pair_builder_( std::move( pair_builder ) )
  {
  }

  /**
   * @brief Calculate assembled weighted gaps without multiplier input.
   * @param mesh1 Current non-mortar mesh.
   * @param mesh2 Current mortar mesh.
   * @return Owned weighted gap and its coordinate Jacobian (plus nodal normals for frictional), or empty on error.
   */
  ContactFormulationResult computeNodalGaps( MeshData::Viewer mesh1, MeshData::Viewer mesh2 ) const override
  {
    if ( !validateMeshes( mesh1, mesh2 ) ) {
      return {};
    }
    const auto refined_candidates = pair_builder_.build( mesh1, mesh2 );
    return jacobian_mode_.template computeGaps<Exec>( refined_candidates, mesh1, mesh2, evaluator_ );
  }

  /**
   * @brief Calculate the residual, weighted gap, multiplier, and requested Jacobians.
   * @param mesh1 Current non-mortar mesh.
   * @param mesh2 Current mortar mesh.
   * @param inputs Includes multipliers on the submesh true DOFs.
   * @return Owned outputs, or an empty result on input error. Frozen-geometry mode leaves df_dx null.
   */
  ContactFormulationResult computeNodalResiduals( MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                                                  const ContactFormulationInputs& inputs ) const override
  {
    if ( !validateResidualInputs( mesh1, mesh2, inputs.multiplier ) ) {
      return {};
    }
    const auto refined_candidates = pair_builder_.build( mesh1, mesh2 );
    return jacobian_mode_.template computeResiduals<Exec>( refined_candidates, mesh1, mesh2, evaluator_,
                                                           *inputs.multiplier );
  }

 private:
  /**
   * @brief Check mesh and decomposition validity collectively across MPI ranks.
   * @param mesh1 Current non-mortar mesh, including reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @return True when all ranks have valid meshes; false after reporting a root SLIC error.
   */
  bool validateMeshes( MeshData::Viewer mesh1, MeshData::Viewer mesh2 ) const
  {
    return validateAllRanks( hasValidMeshes( mesh1, mesh2 ) );
  }

  /**
   * @brief Check mesh, decomposition, and multiplier validity collectively across MPI ranks.
   * @param mesh1 Current non-mortar mesh, including reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @param multiplier Caller-supplied multiplier on submesh true DOFs.
   * @return True when all ranks have valid meshes and multiplier; false after reporting a root SLIC error.
   */
  bool validateResidualInputs( MeshData::Viewer mesh1, MeshData::Viewer mesh2,
                               const mfem::HypreParVector* multiplier ) const
  {
    const auto& dual_fes = jacobian_mode_.submesh_data.GetSubmeshFESpace();
    const bool valid_multiplier = multiplier && multiplier->Size() == dual_fes.GetTrueVSize() &&
                                  multiplier->GlobalSize() == dual_fes.GlobalTrueVSize();
    return validateAllRanks( hasValidMeshes( mesh1, mesh2 ) && valid_multiplier );
  }

  /**
   * @brief Check that the local mesh views and transfer paths satisfy single mortar requirements.
   *
   * Verifies that:
   * - the parent Jacobian transfer path is initialized,
   * - both meshes match the formulation's spatial dimension, linear Lagrange face order, and nodes per element,
   * - mesh1 provides reference coordinates when it has at least one local element, and
   * - the requirements of JacobianMode hold via jacobian_mode_.hasValidInputs() (scalar dual vdim for frictionless;
   *   vector dual vdim and previous-step coordinates on non-empty meshes for frictional).
   *
   * @param mesh1 Current non-mortar mesh, including reference coordinates.
   * @param mesh2 Current mortar mesh.
   * @return True if all local mesh and JacobianMode requirements hold.
   */
  bool hasValidMeshes( MeshData::Viewer mesh1, MeshData::Viewer mesh2 ) const
  {
    return jacobian_mode_.jacobian_data.HasParentPath() && mesh1.spatialDim() == spatial_dim &&
           mesh2.spatialDim() == spatial_dim && mesh1.getFaceOrder() == LINEAR_LAGRANGE &&
           mesh2.getFaceOrder() == LINEAR_LAGRANGE && mesh1.numberOfNodesPerElement() == num_nodes &&
           mesh2.numberOfNodesPerElement() == num_nodes &&
           ( mesh1.numberOfElements() == 0 || mesh1.hasReferencePosition() ) &&
           jacobian_mode_.hasValidInputs( mesh1, mesh2, spatial_dim );
  }

  /**
   * @brief Reduce a local input-validity flag across all MPI ranks and report a root error on failure.
   * @param local_valid Whether this rank's inputs are valid.
   * @return True when every rank is valid; false after reporting a root SLIC error.
   */
  bool validateAllRanks( bool local_valid ) const
  {
    const auto comm = jacobian_mode_.submesh_data.GetSubmeshFESpace().GetComm();
    if ( !shared::mpi::all( comm, local_valid ) ) {
      SLIC_ERROR_ROOT( jacobian_mode_.invalidInputMessage() );
      return false;
    }
    return true;
  }

  PairEvaluator evaluator_;       ///< Shared pair evaluator for gap and residual calculations.
  JacobianMode jacobian_mode_;    ///< Selected frictionless/frictional and frozen-geometry/exact Jacobian mode.
  PairListBuilder pair_builder_;  ///< Current search settings.
};

}  // namespace tribol

#endif  // BUILD_REDECOMP

#endif  // SRC_TRIBOL_PHYSICS_SINGLEMORTARFORMULATION_HPP_
