// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "MatrixTransfer.hpp"

#include "axom/slic.hpp"

#include "redecomp/RedecompMesh.hpp"
#include "redecomp/common/TypeDefs.hpp"
#include "shared/math/ParSparseMat.hpp"
#include "shared/infrastructure/Profiling.hpp"

#include <algorithm>
#include <vector>

namespace redecomp {
namespace {

/// @brief Append a length-prefixed record of signed global trial DOFs and any parent face orientation data.
/// @param space Parent trial space on the rank that owns the element.
/// @param element Parent trial element index.
/// @param first_dof First global trial DOF on the parent rank.
/// @param records Buffer to append to.
void packTrialElement( const mfem::ParFiniteElementSpace& space, int element, HYPRE_BigInt first_dof,
                       mfem::Array<HYPRE_BigInt>& records )
{
  mfem::Array<int> dofs;
  const auto* transform = space.GetElementVDofs( element, dofs );
  const int start = records.Size();
  records.Append( 0 );
  for ( int local : dofs ) {
    const auto global = first_dof + mfem::FiniteElementSpace::DecodeDof( local );
    records.Append( local < 0 ? -1 - global : global );
  }
  if ( transform && !transform->IsIdentity() ) {
    records.Append( space.GetFE( element )->GetGeomType() );
    records.Append( space.GetElementOrder( element ) );
    for ( int orientation : transform->GetFaceOrientations() ) {
      records.Append( orientation );
    }
  }
  records[start] = records.Size() - start;
}

/// @brief Apply the parent trial basis transformation to the rows of an element matrix.
/// @param space Parent trial space, possibly on a different rank from the trial element.
/// @param metadata Packed geometry, element order and face orientations following the signed trial DOFs.
/// @param size Number of packed metadata entries.
/// @param matrix Element matrix to transform in place.
void transformTrialRows( const mfem::ParFiniteElementSpace& space, const HYPRE_BigInt* metadata, int size,
                         mfem::DenseMatrix& matrix )
{
  const auto geometry = static_cast<mfem::Geometry::Type>( metadata[0] );
  const int order = metadata[1];
  const auto* collection = space.FEColl();
  const auto* stateless = order == collection->GetOrder()
                              ? collection->DofTransformationForGeometry( geometry )
                              : collection->GetFE( geometry, order )->GetDofTransformation();
  MFEM_VERIFY( stateless, "Missing parent trial DOF transformation." );
  mfem::DofTransformation transform( *stateless, space.GetVDim(), space.GetOrdering() );
  constexpr int header_size = 2;  // Geometry and order precede the face orientations.
  mfem::Array<int> orientations( size - header_size );
  std::copy_n( metadata + header_size, orientations.Size(), orientations.GetData() );
  transform.SetFaceOrientations( orientations );
  transform.TransformDualRows( matrix );
}

}  // namespace

void MatrixTransfer::validateTransferInputs( const axom::Array<int>& test_elem_idx,
                                             const axom::Array<int>& trial_elem_idx, int data_size,
                                             const char* data_name ) const
{
  SLIC_ERROR_IF(
      test_elem_idx.size() != trial_elem_idx.size() || test_elem_idx.size() != data_size,
      axom::fmt::format( "redecomp::MatrixTransfer::validateTransferInputs: test/trial element-id arrays and {} must "
                         "have the same length. Got test_elem_idx.size()={}, trial_elem_idx.size()={}, {}.size()={}. "
                         "Expected one data entry per (test_elem_idx[i], trial_elem_idx[i]) pair.",
                         data_name, test_elem_idx.size(), trial_elem_idx.size(), data_name, data_size ) );
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    SLIC_ERROR_IF( test_elem_idx[i] < 0,
                   axom::fmt::format( "redecomp::MatrixTransfer::validateTransferInputs: invalid test element index at "
                                      "entry {} (value={}). Expected a non-negative redecomp element id.",
                                      i, test_elem_idx[i] ) );
    SLIC_ERROR_IF(
        trial_elem_idx[i] < 0,
        axom::fmt::format( "redecomp::MatrixTransfer::validateTransferInputs: invalid trial element index at entry {} "
                           "(value={}). Expected a non-negative redecomp element id.",
                           i, trial_elem_idx[i] ) );
  }
}

void MatrixTransfer::validateDenseMatrices( const axom::Array<int>& test_elem_idx,
                                            const axom::Array<int>& trial_elem_idx,
                                            const axom::Array<mfem::DenseMatrix>& src_elem_mat ) const
{
  validateTransferInputs( test_elem_idx, trial_elem_idx, src_elem_mat.size(), "element Jacobian contribution array" );
  for ( int i{ 0 }; i < src_elem_mat.size(); ++i ) {
    auto n_test_elem_vdofs = redecomp_test_fes_.GetFE( test_elem_idx[i] )->GetDof() * redecomp_test_fes_.GetVDim();
    auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_elem_idx[i] )->GetDof() * redecomp_trial_fes_.GetVDim();

    SLIC_ERROR_IF(
        src_elem_mat[i].Height() != n_test_elem_vdofs,
        axom::fmt::format(
            "redecomp::MatrixTransfer::validateDenseMatrices: DenseMatrix height mismatch for entry {} "
            "(test_elem_idx={}, trial_elem_idx={}). Got Height()={}, expected {} (= test_FE_dofs * test_vdim). ",
            i, test_elem_idx[i], trial_elem_idx[i], src_elem_mat[i].Height(), n_test_elem_vdofs ) );
    SLIC_ERROR_IF(
        src_elem_mat[i].Width() != n_trial_elem_vdofs,
        axom::fmt::format(
            "redecomp::MatrixTransfer::validateDenseMatrices: DenseMatrix width mismatch for entry {} "
            "(test_elem_idx={}, trial_elem_idx={}). Got Width()={}, expected {} (= trial_FE_dofs * trial_vdim). ",
            i, test_elem_idx[i], trial_elem_idx[i], src_elem_mat[i].Width(), n_trial_elem_vdofs ) );
  }
}

void MatrixTransfer::validateFlatMatrices( const axom::Array<int>& test_elem_idx,
                                           const axom::Array<int>& trial_elem_idx,
                                           const axom::Array<RealT>& src_elem_mat_data,
                                           const axom::Array<int>& src_elem_mat_offsets ) const
{
  validateTransferInputs( test_elem_idx, trial_elem_idx, src_elem_mat_offsets.size(),
                          "element Jacobian offsets array" );
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto n_test_elem_vdofs = redecomp_test_fes_.GetFE( test_elem_idx[i] )->GetDof() * redecomp_test_fes_.GetVDim();
    auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_elem_idx[i] )->GetDof() * redecomp_trial_fes_.GetVDim();
    auto expected_size = n_test_elem_vdofs * n_trial_elem_vdofs;

    SLIC_ERROR_IF(
        src_elem_mat_offsets[i] < 0 || src_elem_mat_offsets[i] + expected_size > src_elem_mat_data.size(),
        axom::fmt::format( "redecomp::MatrixTransfer::validateFlatMatrices: flat-buffer bounds error for entry {} "
                           "(test_elem_idx={}, trial_elem_idx={}). offset={}, expected_entry_size={}, data.size()={}. ",
                           i, test_elem_idx[i], trial_elem_idx[i], src_elem_mat_offsets[i], expected_size,
                           src_elem_mat_data.size() ) );
  }
}

MatrixTransfer::CommunicationData MatrixTransfer::buildCommunicationData( const RedecompMesh& test_redecomp,
                                                                          const RedecompMesh& trial_redecomp,
                                                                          const axom::Array<int>& test_elem_idx,
                                                                          const axom::Array<int>& trial_elem_idx ) const
{
  TRIBOL_MARK_BEGIN( "BuildCommunicationData" );
  CommunicationData comm_data{
      buildSendArrayIDs( test_elem_idx ), buildSendNumMatEntries( test_elem_idx, trial_elem_idx ),
      buildRecvMatSizes( test_elem_idx, trial_elem_idx ), buildRecvTestElemOffsets( test_redecomp, test_elem_idx ),
      buildRecvTrialElemDofs( trial_redecomp, test_elem_idx, trial_elem_idx ) };
  TRIBOL_MARK_END( "BuildCommunicationData" );
  return comm_data;
}

MatrixTransfer::MatrixTransfer( const mfem::ParFiniteElementSpace& parent_test_fes,
                                const mfem::ParFiniteElementSpace& parent_trial_fes,
                                const mfem::FiniteElementSpace& redecomp_test_fes,
                                const mfem::FiniteElementSpace& redecomp_trial_fes )
    : parent_test_fes_{ parent_test_fes },
      parent_trial_fes_{ parent_trial_fes },
      redecomp_test_fes_{ redecomp_test_fes },
      redecomp_trial_fes_{ redecomp_trial_fes }
{
  auto test_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_test_fes_.GetMesh() );
  auto trial_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_trial_fes_.GetMesh() );
  SLIC_ERROR_ROOT_IF( test_redecomp == nullptr,
                      "redecomp::MatrixTransfer::MatrixTransfer: redecomp_test_fes must be defined on a "
                      "redecomp::RedecompMesh (dynamic_cast failed)." );
  SLIC_ERROR_ROOT_IF( trial_redecomp == nullptr,
                      "redecomp::MatrixTransfer::MatrixTransfer: redecomp_trial_fes must be defined on a "
                      "redecomp::RedecompMesh (dynamic_cast failed)." );
  SLIC_ERROR_ROOT_IF( &test_redecomp->getParent() != parent_test_fes_.GetParMesh(),
                      "redecomp::MatrixTransfer::MatrixTransfer: parent_test_fes mesh does not match the parent mesh "
                      "used to build redecomp_test_fes." );
  SLIC_ERROR_ROOT_IF( &trial_redecomp->getParent() != parent_trial_fes_.GetParMesh(),
                      "redecomp::MatrixTransfer::MatrixTransfer: parent_trial_fes mesh does not match the parent mesh "
                      "used to build redecomp_trial_fes." );
  SLIC_ERROR_ROOT_IF( &test_redecomp->getMPIUtility().MPIComm() != &trial_redecomp->getMPIUtility().MPIComm(),
                      "redecomp::MatrixTransfer::MatrixTransfer: MPI communicator mismatch between test and trial "
                      "redecomp meshes. Both FE spaces must be created on the same MPI_Comm." );

  trial_r2p_elem_rank_ = buildRedecomp2ParentElemRank( *trial_redecomp, false );
  test_r2p_elem_rank_ = buildRedecomp2ParentElemRank( *test_redecomp, true );
}

shared::ParSparseMat MatrixTransfer::TransferToParallel( const axom::Array<int>& test_elem_idx,
                                                         const axom::Array<int>& trial_elem_idx,
                                                         const axom::Array<mfem::DenseMatrix>& src_elem_mat ) const
{
  TRIBOL_MARK_FUNCTION;
  validateDenseMatrices( test_elem_idx, trial_elem_idx, src_elem_mat );

  return transferToHostMatrix( test_elem_idx, trial_elem_idx,
                               [&src_elem_mat]( const CommunicationData& comm_data, axom::IndexType dst ) {
                                 auto send_vals = axom::Array<RealT>( 0, comm_data.send_num_mat_entries[dst] );
                                 for ( auto src_array_idx : comm_data.send_array_ids[dst] ) {
                                   send_vals.append( axom::ArrayView<const RealT>(
                                       src_elem_mat[src_array_idx].GetData(),
                                       src_elem_mat[src_array_idx].Width() * src_elem_mat[src_array_idx].Height() ) );
                                 }
                                 return send_vals;
                               } );
}

shared::ParSparseMat MatrixTransfer::TransferToParallel( const axom::Array<int>& test_elem_idx,
                                                         const axom::Array<int>& trial_elem_idx,
                                                         const axom::Array<RealT>& src_elem_mat_data,
                                                         const axom::Array<int>& src_elem_mat_offsets ) const
{
  TRIBOL_MARK_FUNCTION;
  validateFlatMatrices( test_elem_idx, trial_elem_idx, src_elem_mat_data, src_elem_mat_offsets );

  return transferToHostMatrix(
      test_elem_idx, trial_elem_idx,
      [&src_elem_mat_data, &src_elem_mat_offsets, &test_elem_idx, &trial_elem_idx, this](
          const CommunicationData& comm_data, axom::IndexType dst ) {
        auto send_vals = axom::Array<RealT>( 0, comm_data.send_num_mat_entries[dst] );
        for ( auto src_array_idx : comm_data.send_array_ids[dst] ) {
          auto test_e = test_elem_idx[src_array_idx];
          auto trial_e = trial_elem_idx[src_array_idx];
          auto n_test_elem_vdofs = redecomp_test_fes_.GetFE( test_e )->GetDof() * redecomp_test_fes_.GetVDim();
          auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_e )->GetDof() * redecomp_trial_fes_.GetVDim();
          auto size = n_test_elem_vdofs * n_trial_elem_vdofs;

          send_vals.append(
              axom::ArrayView<const RealT>( &src_elem_mat_data[src_elem_mat_offsets[src_array_idx]], size ) );
        }
        return send_vals;
      } );
}

shared::ParSparseMat MatrixTransfer::transferToHostMatrix(
    const axom::Array<int>& test_elem_idx, const axom::Array<int>& trial_elem_idx,
    const std::function<axom::Array<RealT>( const CommunicationData&, axom::IndexType )>& pack_send_values ) const
{
  auto test_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_test_fes_.GetMesh() );
  auto trial_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_trial_fes_.GetMesh() );
  auto comm_data = buildCommunicationData( *test_redecomp, *trial_redecomp, test_elem_idx, trial_elem_idx );

  TRIBOL_MARK_BEGIN( "SetupTriplets" );
  struct Triplet {
    int row;
    HYPRE_BigInt col;
    RealT val;
  };
  std::vector<Triplet> triplets;
  int total_recv_entries = 0;
  for ( int src = 0; src < getMPIUtility().NRanks(); ++src ) {
    for ( int e = 0; e < comm_data.recv_mat_sizes[src].shape()[0]; ++e ) {
      total_recv_entries += comm_data.recv_mat_sizes[src]( e, 0 ) * comm_data.recv_mat_sizes[src]( e, 1 );
    }
  }
  triplets.reserve( total_recv_entries );
  TRIBOL_MARK_END( "SetupTriplets" );

  TRIBOL_MARK_BEGIN( "SendRecvEach" );
  getMPIUtility().SendRecvEach(
      type<axom::Array<RealT>>(),
      [&comm_data, &pack_send_values]( axom::IndexType dst ) { return pack_send_values( comm_data, dst ); },
      [this, test_redecomp, &triplets, &comm_data]( axom::Array<RealT>&& send_vals, axom::IndexType src ) {
        if ( comm_data.recv_trial_elem_dofs[src].IsEmpty() ) {
          return;
        }
        int trial_offset = 0;
        auto dof_ct = 0;
        for ( int e{ 0 }; e < comm_data.recv_test_elem_offsets[src].Size(); ++e ) {
          auto test_elem_id =
              test_redecomp->getParentToRedecompElems().first[src][comm_data.recv_test_elem_offsets[src][e]];
          auto test_elem_dofs = mfem::Array<int>();
          const auto* test_transform = parent_test_fes_.GetElementVDofs( test_elem_id, test_elem_dofs );
          const auto* record = &comm_data.recv_trial_elem_dofs[src][trial_offset];
          const int record_size = record[0];
          const int trial_size = comm_data.recv_mat_sizes[src]( e, 1 );
          trial_offset += record_size;
          if ( trial_size == 0 || test_elem_dofs.Size() == 0 ) {
            continue;
          }
          const auto* trial_elem_dofs = record + 1;
          mfem::DenseMatrix element_matrix( &send_vals[dof_ct], test_elem_dofs.Size(), trial_size );
          if ( test_transform && !test_transform->IsIdentity() ) {
            test_transform->TransformDualCols( element_matrix );
          }
          const int metadata_size = record_size - 1 - trial_size;
          if ( metadata_size > 0 ) {
            transformTrialRows( parent_trial_fes_, trial_elem_dofs + trial_size, metadata_size, element_matrix );
          }
          for ( int j{ 0 }; j < trial_size; ++j ) {
            const HYPRE_BigInt signed_col = trial_elem_dofs[j];
            const HYPRE_BigInt col = signed_col < 0 ? -1 - signed_col : signed_col;
            for ( int i{ 0 }; i < test_elem_dofs.Size(); ++i ) {
              const int signed_row = test_elem_dofs[i];
              const int row = mfem::FiniteElementSpace::DecodeDof( signed_row );
              // Reversing either basis function changes the entry's sign. Reversing both leaves it unchanged.
              const bool opposite_orientations = ( signed_row < 0 ) != ( signed_col < 0 );
              const RealT value = element_matrix( i, j );
              triplets.push_back( { row, col, opposite_orientations ? -value : value } );
            }
          }
          dof_ct += element_matrix.Height() * element_matrix.Width();
        }
      } );
  TRIBOL_MARK_END( "SendRecvEach" );

  TRIBOL_MARK_BEGIN( "SortTriplets" );
  std::sort( triplets.begin(), triplets.end(), []( const Triplet& a, const Triplet& b ) {
    if ( a.row != b.row ) {
      return a.row < b.row;
    }
    return a.col < b.col;
  } );
  TRIBOL_MARK_END( "SortTriplets" );

  TRIBOL_MARK_BEGIN( "CSRConstruction" );
  int num_unique_nonzeros = 0;
  if ( !triplets.empty() ) {
    num_unique_nonzeros = 1;
    for ( size_t i = 1; i < triplets.size(); ++i ) {
      if ( triplets[i].row != triplets[i - 1].row || triplets[i].col != triplets[i - 1].col ) {
        num_unique_nonzeros++;
      }
    }
  }

  auto num_rows = parent_test_fes_.GetVSize();
  std::vector<int> I_ptr( num_rows + 1, 0 );
  std::vector<HYPRE_BigInt> J_ptr( num_unique_nonzeros );
  std::vector<RealT> data_ptr( num_unique_nonzeros );

  if ( !triplets.empty() ) {
    int unique_idx = 0;
    J_ptr[0] = triplets[0].col;
    data_ptr[0] = triplets[0].val;
    I_ptr[triplets[0].row + 1]++;

    for ( size_t i = 1; i < triplets.size(); ++i ) {
      if ( triplets[i].row == triplets[i - 1].row && triplets[i].col == triplets[i - 1].col ) {
        data_ptr[unique_idx] += triplets[i].val;
      } else {
        unique_idx++;
        J_ptr[unique_idx] = triplets[i].col;
        data_ptr[unique_idx] = triplets[i].val;
        I_ptr[triplets[i].row + 1]++;
      }
    }
  }

  for ( int i = 0; i < num_rows; ++i ) {
    I_ptr[i + 1] += I_ptr[i];
  }
  TRIBOL_MARK_END( "CSRConstruction" );

  const shared::HostCSRView csr{
      { I_ptr.data(), I_ptr.size() }, { J_ptr.data(), J_ptr.size() }, { data_ptr.data(), data_ptr.size() } };
  // MFEM's GlobalVSize() builds a true-DOF matrix, which MFEM 4.10 assembles incorrectly for multiple copies of a
  // Nédélec field. The last rank's local partition ends give both global L-DOF dimensions directly.
  auto has_multiple_edge_fields = []( const mfem::ParFiniteElementSpace& space ) {
    return space.GetVDim() > 1 && space.FEColl()->GetContType() == mfem::FiniteElementCollection::TANGENTIAL;
  };
  HYPRE_BigInt dimensions[2];
  if ( has_multiple_edge_fields( parent_test_fes_ ) || has_multiple_edge_fields( parent_trial_fes_ ) ) {
    dimensions[0] = parent_test_fes_.GetMyDofOffset() + parent_test_fes_.GetVSize();
    dimensions[1] = parent_trial_fes_.GetMyDofOffset() + parent_trial_fes_.GetVSize();
    MPI_Bcast( dimensions, 2, HYPRE_MPI_BIG_INT, getMPIUtility().NRanks() - 1, getMPIUtility().MPIComm() );
  } else {
    dimensions[0] = parent_test_fes_.GlobalVSize();
    dimensions[1] = parent_trial_fes_.GlobalVSize();
  }
  return shared::ParSparseMat::fromCSR( shared::MemorySpace::Host, getMPIUtility().MPIComm(), dimensions[0],
                                        dimensions[1], csr, parent_test_fes_.GetDofOffsets(),
                                        parent_trial_fes_.GetDofOffsets() );
}

axom::Array<int> MatrixTransfer::buildRedecomp2ParentElemRank( const RedecompMesh& redecomp, bool mark_ghost )
{
  auto r2p_elem_rank = axom::Array<int>( 0, redecomp.GetNE() );

  const auto& elem_offsets = redecomp.getRedecompToParentElemOffsets();
  for ( int r{ 0 }; r < getMPIUtility().NRanks(); ++r ) {
    r2p_elem_rank.insert( elem_offsets[r], elem_offsets[r + 1] - elem_offsets[r], r );
  }

  if ( mark_ghost ) {
    // mark ghost elements as rank -1
    const auto& ghost_elems = redecomp.getRedecompToParentGhostElems();
    auto ghost_ct = 0;
    auto r = 0;
    for ( int e{ 0 }; e < redecomp.GetNE(); ++e ) {
      if ( r != r2p_elem_rank[e] ) {
        r = r2p_elem_rank[e];
        ghost_ct = 0;
      }
      if ( ghost_ct < ghost_elems[r].Size() && ghost_elems[r][ghost_ct] == e ) {
        r2p_elem_rank[e] = -1;
        ++ghost_ct;
      }
    }
  }

  return r2p_elem_rank;
}

MPIArray<int> MatrixTransfer::buildSendArrayIDs( const axom::Array<int>& test_elem_idx ) const
{
  auto send_array_ids = MPIArray<int>( &getMPIUtility() );

  auto n_ranks = getMPIUtility().NRanks();
  auto est_max_elems = 2 * test_elem_idx.size() / n_ranks;
  for ( int r{ 0 }; r < n_ranks; ++r ) {
    send_array_ids[r].Reserve( est_max_elems );
  }
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto test_e = test_elem_idx[i];
    // rank is selected by the test element space
    auto r = test_r2p_elem_rank_[test_e];
    // test element is owned by this rank (since -1 denotes a ghost element)
    if ( r != -1 ) {
      send_array_ids[r].push_back( i );
    }
  }
  return send_array_ids;
}

axom::Array<int> MatrixTransfer::buildSendNumMatEntries( const axom::Array<int>& test_elem_idx,
                                                         const axom::Array<int>& trial_elem_idx ) const
{
  auto n_ranks = getMPIUtility().NRanks();
  auto send_num_mat_entries = axom::Array<int>( n_ranks, n_ranks );

  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto test_e = test_elem_idx[i];
    auto trial_e = trial_elem_idx[i];
    auto n_test_elem_vdofs = redecomp_test_fes_.GetFE( test_e )->GetDof() * redecomp_test_fes_.GetVDim();
    auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_e )->GetDof() * redecomp_trial_fes_.GetVDim();
    // rank is selected by the test element space
    auto r = test_r2p_elem_rank_[test_e];
    // test element is owned by this rank (since -1 denotes a ghost element)
    if ( r != -1 ) {
      send_num_mat_entries[r] += n_test_elem_vdofs * n_trial_elem_vdofs;
    }
  }

  return send_num_mat_entries;
}

MPIArray<int, axom::Array<int, 2>> MatrixTransfer::buildRecvMatSizes( const axom::Array<int>& test_elem_idx,
                                                                      const axom::Array<int>& trial_elem_idx ) const
{
  auto recv_mat_sizes = MPIArray<int, axom::Array<int, 2>>( &getMPIUtility() );

  // Number of test and trial vdofs for each element matrix to be sent to each
  // parent test space rank.  MPI communication is used to turn this array into
  // recv_mat_sizes.
  auto send_mat_sizes = MPIArray<int, axom::Array<int, 2>>( &getMPIUtility() );
  auto n_ranks = getMPIUtility().NRanks();
  auto est_max_elems = 2 * test_elem_idx.size() / n_ranks;
  for ( int r{ 0 }; r < n_ranks; ++r ) {
    send_mat_sizes[r].reserve( 2 * est_max_elems );
  }
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto test_e = test_elem_idx[i];
    auto trial_e = trial_elem_idx[i];
    auto n_test_elem_vdofs = redecomp_test_fes_.GetFE( test_e )->GetDof() * redecomp_test_fes_.GetVDim();
    auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_e )->GetDof() * redecomp_trial_fes_.GetVDim();
    // rank is selected by the test element space
    auto r = test_r2p_elem_rank_[test_e];
    // test element is owned by this rank (since -1 denotes a ghost element)
    if ( r != -1 ) {
      auto row = send_mat_sizes[r].shape()[0];
      send_mat_sizes[r].resize( row + 1, 2 );
      send_mat_sizes[r]( row, 0 ) = n_test_elem_vdofs;
      send_mat_sizes[r]( row, 1 ) = n_trial_elem_vdofs;
    }
  }
  recv_mat_sizes.SendRecvArrayEach( send_mat_sizes );

  return recv_mat_sizes;
}

MPIArray<int> MatrixTransfer::buildRecvTestElemOffsets( const RedecompMesh& test_redecomp,
                                                        const axom::Array<int>& test_elem_idx ) const
{
  auto recv_test_elem_offsets = MPIArray<int>( &getMPIUtility() );

  // List of test element offsets that will be sent to each parent test space rank.
  // MPI communication is used to turn this array into recv_test_elem_offsets.
  auto send_test_elem_offsets = MPIArray<int>( &getMPIUtility() );
  auto n_ranks = getMPIUtility().NRanks();
  auto est_max_elems = 2 * test_elem_idx.size() / n_ranks;
  for ( int r{ 0 }; r < n_ranks; ++r ) {
    send_test_elem_offsets[r].Reserve( est_max_elems );
  }
  const auto& test_r2p_elem_offsets = test_redecomp.getRedecompToParentElemOffsets();
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto test_e = test_elem_idx[i];
    // rank is selected by the test element space
    auto r = test_r2p_elem_rank_[test_e];
    // test element is owned by this rank (since -1 denotes a ghost element)
    if ( r != -1 ) {
      send_test_elem_offsets[r].push_back( test_e - test_r2p_elem_offsets[r] );
    }
  }
  recv_test_elem_offsets.SendRecvArrayEach( send_test_elem_offsets );

  return recv_test_elem_offsets;
}

MPIArray<HYPRE_BigInt> MatrixTransfer::buildRecvTrialElemDofs( const RedecompMesh& trial_redecomp,
                                                               const axom::Array<int>& test_elem_idx,
                                                               const axom::Array<int>& trial_elem_idx ) const
{
  auto recv_trial_elem_dofs = MPIArray<HYPRE_BigInt>( &getMPIUtility() );

  auto n_ranks = getMPIUtility().NRanks();

  // List of trial element offsets sorted by the parent test space rank and the
  // parent trial space rank it belongs to.  Used to get the trial space parent
  // vdofs (on the parent trial space rank) onto the parent test space rank.
  auto send_trial_elem_offsets = MPIArray<mfem::Array<int>, std::vector<mfem::Array<int>>>( &getMPIUtility() );
  // Used to order the trial vdofs by element in the same order as received test
  // elements.  Stores the ordered trial rank of the vdofs.
  auto send_trial_elem_rank = MPIArray<int>( &getMPIUtility() );
  auto send_trial_elem_dofs = MPIArray<HYPRE_BigInt>( &getMPIUtility() );

  // allocate space for the above arrays
  auto est_max_elems = 2 * test_elem_idx.size() / n_ranks;
  for ( int r{ 0 }; r < n_ranks; ++r ) {
    send_trial_elem_offsets[r].resize( n_ranks );
    for ( auto& send_trial_elem_offsets_rank : send_trial_elem_offsets[r] ) {
      send_trial_elem_offsets_rank.Reserve( est_max_elems / n_ranks );
    }
    send_trial_elem_rank[r].Reserve( est_max_elems );
  }

  const auto& trial_r2p_elem_offsets = trial_redecomp.getRedecompToParentElemOffsets();
  // loop over dense matrices and determine what needs to be sent where
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto test_e = test_elem_idx[i];
    auto trial_e = trial_elem_idx[i];

    // rank is selected by the test element space
    auto r = test_r2p_elem_rank_[test_e];
    // test element is owned by this rank (since -1 denotes a ghost element)
    if ( r != -1 ) {
      // mark trial elements rank
      auto trial_r = trial_r2p_elem_rank_[trial_e];
      send_trial_elem_offsets[r][trial_r].push_back( trial_e - trial_r2p_elem_offsets[trial_r] );
      send_trial_elem_rank[r].push_back( trial_r );
    }
  }

  const auto& trial_p2r_elems = trial_redecomp.getParentToRedecompElems();
  const auto first_dof = parent_trial_fes_.GetMyDofOffset();
  for ( int dst_test_r{ 0 }; dst_test_r < n_ranks; ++dst_test_r ) {
    // send parent trial element offsets to parent trial rank
    auto recv_trial_elem_offsets = MPIArray<int>( &getMPIUtility() );
    getMPIUtility().SendRecvEach(
        type<mfem::Array<int>>(),
        [dst_test_r, &send_trial_elem_offsets]( axom::IndexType dst_trial_r ) {
          return send_trial_elem_offsets[dst_test_r][dst_trial_r];
        },
        [&recv_trial_elem_offsets]( mfem::Array<int>&& send_vals, axom::IndexType src_trial_r ) {
          recv_trial_elem_offsets[src_trial_r] = std::move( send_vals );
        } );
    // send parent trial vdofs back to test redecomp rank
    auto trial_dofs_by_rank = MPIArray<HYPRE_BigInt>( &getMPIUtility() );
    trial_dofs_by_rank.SendRecvEach(
        [this, &trial_p2r_elems, &recv_trial_elem_offsets, first_dof]( axom::IndexType src_trial_r ) {
          mfem::Array<HYPRE_BigInt> records;
          for ( int offset : recv_trial_elem_offsets[src_trial_r] ) {
            packTrialElement( parent_trial_fes_, trial_p2r_elems.first[src_trial_r][offset], first_dof, records );
          }
          return records;
        } );

    // Merge the replies in the same element order as the dense matrix entries sent to this test rank.
    std::vector<int> cursor( n_ranks );
    for ( int trial_rank : send_trial_elem_rank[dst_test_r] ) {
      const auto* record = &trial_dofs_by_rank[trial_rank][cursor[trial_rank]];
      const int length = record[0];
      send_trial_elem_dofs[dst_test_r].Append( record, length );
      cursor[trial_rank] += length;
    }
  }
  recv_trial_elem_dofs.SendRecvArrayEach( send_trial_elem_dofs );

  return recv_trial_elem_dofs;
}

const MPIUtility& MatrixTransfer::getMPIUtility() const
{
  return static_cast<RedecompMesh*>( redecomp_test_fes_.GetMesh() )->getMPIUtility();
}

}  // end namespace redecomp
