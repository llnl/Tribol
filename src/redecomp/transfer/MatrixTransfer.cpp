// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "MatrixTransfer.hpp"

#include "axom/slic.hpp"

#include "mfem/general/forall.hpp"

#include "redecomp/RedecompMesh.hpp"
#include "redecomp/common/TypeDefs.hpp"
#include "shared/math/ParSparseMat.hpp"
#include "shared/infrastructure/Profiling.hpp"

#include <vector>

namespace redecomp {

namespace {

shared::MemorySpace SelectRAPMemorySpace( shared::MemorySpace test_memory_space, shared::MemorySpace trial_memory_space,
                                          shared::MemorySpace destination_memory_space )
{
  return test_memory_space == trial_memory_space ? test_memory_space : destination_memory_space;
}

/// Construct a matrix only after every rank has validated its local CSR inputs.
shared::ParSparseMat AssembleCSR( shared::MemorySpace space, MPI_Comm comm, HYPRE_BigInt rows, HYPRE_BigInt cols,
                                  shared::HostCSRView csr, const HYPRE_BigInt* row_starts,
                                  const HYPRE_BigInt* col_starts )
{
  int invalid = !shared::ParSparseMat::validCSR( comm, rows, cols, csr, row_starts, col_starts );
  MPI_Allreduce( MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, comm );
  if ( invalid ) {
    SLIC_ERROR( "Invalid distributed CSR input." );
    throw std::invalid_argument( "Invalid distributed CSR input." );
  }
  return shared::ParSparseMat::fromCSR( space, comm, rows, cols, csr, row_starts, col_starts ).value();
}

shared::ParSparseMat AssembleTrueMatrix( shared::ParSparseMat matrix, mfem::HypreParMatrix* test_prolongation,
                                         mfem::HypreParMatrix* trial_prolongation,
                                         shared::MemorySpace destination_memory_space )
{
  shared::ParSparseMatView test_view( *test_prolongation );
  shared::ParSparseMatView trial_view( *trial_prolongation );
  const auto rap_memory_space = matrix.memorySpace();
  const bool test_in_rap_memory = test_view.memorySpace() == rap_memory_space;
  const bool trial_in_rap_memory = trial_view.memorySpace() == rap_memory_space;
  auto result = [&]() {
    // RAP executes and creates its result in the middle matrix's memory space.
    if ( test_in_rap_memory && trial_in_rap_memory ) {
      return transpose( test_view ) * matrix * trial_view;
    }
    if ( !test_in_rap_memory && !trial_in_rap_memory ) {
      auto test_copy = test_view.cloneTo( rap_memory_space );
      auto trial_copy = trial_view.cloneTo( rap_memory_space );
      return transpose( test_copy ) * matrix * trial_copy;
    }
    if ( !test_in_rap_memory ) {
      auto test_copy = test_view.cloneTo( rap_memory_space );
      return transpose( test_copy ) * matrix * trial_view;
    }
    auto trial_copy = trial_view.cloneTo( rap_memory_space );
    return transpose( test_view ) * matrix * trial_copy;
  }();
  if ( result.memorySpace() == destination_memory_space ) {
    return result;
  }
  return result.cloneTo( destination_memory_space );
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
                                                         const axom::Array<mfem::DenseMatrix>& src_elem_mat,
                                                         shared::MemorySpace destination_memory_space,
                                                         bool parallel_assemble ) const
{
  auto J_sparse = TransferToParallelSparse( test_elem_idx, trial_elem_idx, src_elem_mat );
  J_sparse.Finalize();
  return ConvertToParSparseMat( std::move( J_sparse ), destination_memory_space, parallel_assemble );
}

mfem::SparseMatrix MatrixTransfer::TransferToParallelSparse( const axom::Array<int>& test_elem_idx,
                                                             const axom::Array<int>& trial_elem_idx,
                                                             const axom::Array<mfem::DenseMatrix>& src_elem_mat ) const
{
  TRIBOL_MARK_SCOPE( "TransferToParallelSparse_Method1" );
  // TODO (EBC): we need a SparseMatrix-like data structure that allows HYPRE_BigInt on the columns
  auto parentJ = mfem::SparseMatrix( parent_test_fes_.GetVSize(), parent_trial_fes_.GlobalVSize() );

  validateDenseMatrices( test_elem_idx, trial_elem_idx, src_elem_mat );

  auto test_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_test_fes_.GetMesh() );
  auto trial_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_trial_fes_.GetMesh() );
  auto comm_data = buildCommunicationData( *test_redecomp, *trial_redecomp, test_elem_idx, trial_elem_idx );

  TRIBOL_MARK_BEGIN( "SendRecvEach" );
  // aggregate dense matrix values, send and assemble
  getMPIUtility().SendRecvEach(
      type<axom::Array<RealT>>(),
      [&comm_data, &src_elem_mat]( axom::IndexType dst ) {
        auto send_vals = axom::Array<RealT>( 0, comm_data.send_num_mat_entries[dst] );

        for ( auto src_array_idx : comm_data.send_array_ids[dst] ) {
          send_vals.append(
              axom::ArrayView<RealT>( src_elem_mat[src_array_idx].Data(),
                                      src_elem_mat[src_array_idx].Width() * src_elem_mat[src_array_idx].Height() ) );
        }

        return send_vals;
      },
      [this, test_redecomp, &parentJ, &comm_data]( axom::Array<RealT>&& send_vals, axom::IndexType src ) {
        if ( comm_data.recv_trial_elem_dofs[src].IsEmpty() ) {
          return;
        }
        auto trial_dof_ct = 0;
        auto dof_ct = 0;
        // element loop
        for ( int e{ 0 }; e < comm_data.recv_test_elem_offsets[src].Size(); ++e ) {
          auto test_elem_id =
              test_redecomp->getParentToRedecompElems().first[src][comm_data.recv_test_elem_offsets[src][e]];
          auto test_elem_dofs = mfem::Array<int>();
          parent_test_fes_.GetElementVDofs( test_elem_id, test_elem_dofs );
          auto trial_elem_dofs = mfem::Array<HYPRE_BigInt>( &comm_data.recv_trial_elem_dofs[src][trial_dof_ct],
                                                            comm_data.recv_mat_sizes[src]( e, 1 ) );
          // trial loop
          for ( int j{ 0 }; j < trial_elem_dofs.Size(); ++j ) {
            // test loop
            for ( int i{ 0 }; i < test_elem_dofs.Size(); ++i ) {
              parentJ.Add( test_elem_dofs[i], trial_elem_dofs[j],
                           // send_vals comes from mfem::SparseMatrix (column major)
                           send_vals[dof_ct + i + j * test_elem_dofs.Size()] );
            }
          }
          trial_dof_ct += comm_data.recv_mat_sizes[src]( e, 1 );
          dof_ct += comm_data.recv_mat_sizes[src]( e, 0 ) * comm_data.recv_mat_sizes[src]( e, 1 );
        }
      } );
  TRIBOL_MARK_END( "SendRecvEach" );

  return parentJ;
}

shared::ParSparseMat MatrixTransfer::TransferToParallel( const axom::Array<int>& test_elem_idx,
                                                         const axom::Array<int>& trial_elem_idx,
                                                         const axom::Array<RealT>& src_elem_mat_data,
                                                         const axom::Array<int>& src_elem_mat_offsets,
                                                         shared::MemorySpace destination_memory_space,
                                                         bool parallel_assemble ) const
{
  TRIBOL_MARK_FUNCTION;
  validateFlatMatrices( test_elem_idx, trial_elem_idx, src_elem_mat_data, src_elem_mat_offsets );

  auto test_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_test_fes_.GetMesh() );
  auto trial_redecomp = dynamic_cast<const RedecompMesh*>( redecomp_trial_fes_.GetMesh() );
  auto comm_data = buildCommunicationData( *test_redecomp, *trial_redecomp, test_elem_idx, trial_elem_idx );

  TRIBOL_MARK_BEGIN( "SetupTriplets" );
  // Intermediate storage for triplets
  struct Triplet {
    int row;
    HYPRE_BigInt col;
    RealT val;
  };
  std::vector<Triplet> triplets;
  // Estimate capacity to reduce reallocations
  int total_recv_entries = 0;
  for ( int src = 0; src < getMPIUtility().NRanks(); ++src ) {
    for ( int e = 0; e < comm_data.recv_mat_sizes[src].shape()[0]; ++e ) {
      total_recv_entries += comm_data.recv_mat_sizes[src]( e, 0 ) * comm_data.recv_mat_sizes[src]( e, 1 );
    }
  }
  triplets.reserve( total_recv_entries );
  TRIBOL_MARK_END( "SetupTriplets" );

  TRIBOL_MARK_BEGIN( "SendRecvEach" );
  // aggregate dense matrix values, send and assemble
  getMPIUtility().SendRecvEach(
      type<axom::Array<RealT>>(),
      [&comm_data, &src_elem_mat_data, &src_elem_mat_offsets, &test_elem_idx, &trial_elem_idx,
       this]( axom::IndexType dst ) {
        auto send_vals = axom::Array<RealT>( 0, comm_data.send_num_mat_entries[dst] );

        for ( auto src_array_idx : comm_data.send_array_ids[dst] ) {
          // Calculate size from FE spaces
          auto test_e = test_elem_idx[src_array_idx];
          auto trial_e = trial_elem_idx[src_array_idx];
          auto n_test_elem_vdofs = redecomp_test_fes_.GetFE( test_e )->GetDof() * redecomp_test_fes_.GetVDim();
          auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_e )->GetDof() * redecomp_trial_fes_.GetVDim();
          auto size = n_test_elem_vdofs * n_trial_elem_vdofs;

          send_vals.append(
              axom::ArrayView<const RealT>( &src_elem_mat_data[src_elem_mat_offsets[src_array_idx]], size ) );
        }

        return send_vals;
      },
      [this, test_redecomp, &triplets, &comm_data]( axom::Array<RealT>&& send_vals, axom::IndexType src ) {
        if ( comm_data.recv_trial_elem_dofs[src].IsEmpty() ) {
          return;
        }
        auto trial_dof_ct = 0;
        auto dof_ct = 0;
        // element loop
        for ( int e{ 0 }; e < comm_data.recv_test_elem_offsets[src].Size(); ++e ) {
          auto test_elem_id =
              test_redecomp->getParentToRedecompElems().first[src][comm_data.recv_test_elem_offsets[src][e]];
          auto test_elem_dofs = mfem::Array<int>();
          parent_test_fes_.GetElementVDofs( test_elem_id, test_elem_dofs );
          auto trial_elem_dofs = mfem::Array<HYPRE_BigInt>( &comm_data.recv_trial_elem_dofs[src][trial_dof_ct],
                                                            comm_data.recv_mat_sizes[src]( e, 1 ) );
          // trial loop
          for ( int j{ 0 }; j < trial_elem_dofs.Size(); ++j ) {
            // test loop
            for ( int i{ 0 }; i < test_elem_dofs.Size(); ++i ) {
              triplets.push_back( { test_elem_dofs[i], trial_elem_dofs[j],
                                    // send_vals comes from mfem::SparseMatrix (column major)
                                    send_vals[dof_ct + i + j * test_elem_dofs.Size()] } );
            }
          }
          trial_dof_ct += comm_data.recv_mat_sizes[src]( e, 1 );
          dof_ct += comm_data.recv_mat_sizes[src]( e, 0 ) * comm_data.recv_mat_sizes[src]( e, 1 );
        }
      } );
  TRIBOL_MARK_END( "SendRecvEach" );

  TRIBOL_MARK_BEGIN( "SortTriplets" );
  // Sort triplets by row then column
  std::sort( triplets.begin(), triplets.end(), []( const Triplet& a, const Triplet& b ) {
    if ( a.row != b.row ) return a.row < b.row;
    return a.col < b.col;
  } );
  TRIBOL_MARK_END( "SortTriplets" );

  TRIBOL_MARK_BEGIN( "CSRConstruction" );
  // Count non-zeros and merge duplicates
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

  // Initialize I_ptr with zeros
  for ( int i = 0; i <= num_rows; ++i ) {
    I_ptr[i] = 0;
  }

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

  // Transform I_ptr from counts to offsets (prefix sum)
  for ( int i = 0; i < num_rows; ++i ) {
    I_ptr[i + 1] += I_ptr[i];
  }
  TRIBOL_MARK_END( "CSRConstruction" );

  if ( !parallel_assemble ) {
    return AssembleCSR(
        destination_memory_space, getMPIUtility().MPIComm(), parent_test_fes_.GlobalVSize(),
        parent_trial_fes_.GlobalVSize(),
        { { I_ptr.data(), I_ptr.size() }, { J_ptr.data(), J_ptr.size() }, { data_ptr.data(), data_ptr.size() } },
        parent_test_fes_.GetDofOffsets(), parent_trial_fes_.GetDofOffsets() );
  }

  auto* test_prolongation = parent_test_fes_.Dof_TrueDof_Matrix();
  auto* trial_prolongation = parent_trial_fes_.Dof_TrueDof_Matrix();
  const auto rap_memory_space =
      SelectRAPMemorySpace( shared::ParSparseMatView::memorySpaceOf( *test_prolongation ),
                            shared::ParSparseMatView::memorySpaceOf( *trial_prolongation ), destination_memory_space );
  auto J_full = AssembleCSR(
      rap_memory_space, getMPIUtility().MPIComm(), parent_test_fes_.GlobalVSize(), parent_trial_fes_.GlobalVSize(),
      { { I_ptr.data(), I_ptr.size() }, { J_ptr.data(), J_ptr.size() }, { data_ptr.data(), data_ptr.size() } },
      parent_test_fes_.GetDofOffsets(), parent_trial_fes_.GetDofOffsets() );
  return AssembleTrueMatrix( std::move( J_full ), test_prolongation, trial_prolongation, destination_memory_space );
}

shared::ParSparseMat MatrixTransfer::ConvertToParSparseMat( mfem::SparseMatrix&& sparse,
                                                            shared::MemorySpace destination_memory_space,
                                                            bool parallel_assemble ) const
{
  SLIC_ERROR_IF(
      sparse.Height() != parent_test_fes_.GetVSize(),
      axom::fmt::format( "redecomp::MatrixTransfer::ConvertToParSparseMat: sparse.Height() mismatch. Got {}, expected "
                         "{} (= parent_test_fes_.GetVSize()).",
                         sparse.Height(), parent_test_fes_.GetVSize() ) );
  SLIC_ERROR_IF(
      sparse.Width() != parent_trial_fes_.GlobalVSize(),
      axom::fmt::format( "redecomp::MatrixTransfer::ConvertToParSparseMat: sparse.Width() mismatch. Got {}, expected "
                         "{} (= parent_trial_fes_.GlobalVSize()).",
                         sparse.Width(), parent_trial_fes_.GlobalVSize() ) );

  // TODO (EBC): mfem::SparseMatrix uses int for global column values; this needs to be HYPRE_BigInt to be compatible
  // with mfem::HypreParMatrix. The following copy is a hack to get this working for now, but true support for
  // HYPRE_BigInt needs a data structure for sparse that allows HYPRE_BigInt on the columns (J)
  auto* J_int = sparse.HostReadJ();
  auto num_J_vals = sparse.NumNonZeroElems();
  mfem::Array<HYPRE_BigInt> J_bigint( num_J_vals );
  auto* J_bigint_write = J_bigint.HostWrite();
  mfem::forall_switch( false, num_J_vals, [=] MFEM_HOST_DEVICE( int i ) { J_bigint_write[i] = J_int[i]; } );
  // update the host pointer
  J_bigint.HostRead();

  if ( !parallel_assemble ) {
    return AssembleCSR( destination_memory_space, getMPIUtility().MPIComm(), parent_test_fes_.GlobalVSize(),
                        parent_trial_fes_.GlobalVSize(),
                        { { sparse.HostReadI(), sparse.Height() + 1 },
                          { J_bigint.HostRead(), num_J_vals },
                          { sparse.HostReadData(), num_J_vals } },
                        parent_test_fes_.GetDofOffsets(), parent_trial_fes_.GetDofOffsets() );
  }

  auto* test_prolongation = parent_test_fes_.Dof_TrueDof_Matrix();
  auto* trial_prolongation = parent_trial_fes_.Dof_TrueDof_Matrix();
  const auto rap_memory_space =
      SelectRAPMemorySpace( shared::ParSparseMatView::memorySpaceOf( *test_prolongation ),
                            shared::ParSparseMatView::memorySpaceOf( *trial_prolongation ), destination_memory_space );
  auto J_full = AssembleCSR( rap_memory_space, getMPIUtility().MPIComm(), parent_test_fes_.GlobalVSize(),
                             parent_trial_fes_.GlobalVSize(),
                             { { sparse.HostReadI(), sparse.Height() + 1 },
                               { J_bigint.HostRead(), num_J_vals },
                               { sparse.HostReadData(), num_J_vals } },
                             parent_test_fes_.GetDofOffsets(), parent_trial_fes_.GetDofOffsets() );
  return AssembleTrueMatrix( std::move( J_full ), test_prolongation, trial_prolongation, destination_memory_space );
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
  for ( auto send_array_ids_rank : send_array_ids ) {
    auto tmp_send_array_ids_rank = send_array_ids_rank;
    send_array_ids_rank = std::move( tmp_send_array_ids_rank );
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
  // Used to order the trial vdofs by element in the same order as received test
  // elements.  Stores the start index and length of the vdofs for each element.
  auto send_trial_dof_extents = MPIArray<int, axom::Array<int, 2>>( &getMPIUtility() );
  // Total trial element vdofs to be sent to each parent test space rank
  auto send_trial_dof_sizes = axom::Array<int>( n_ranks, n_ranks );
  // Running count of number of DOFs in each send test/trial rank combo.  Used
  // in send_trial_dof_extents.
  auto trial_elem_offsets_dof_ct = MPIArray<int>( &getMPIUtility() );
  // List of trial element global vtdofs corresponding to the element matrix
  // entries to send to parent ranks.  The second column of send_mat_sizes
  // determines the offset for each trial element.  MPI communication is used
  // to turn this array into recv_trial_elem_dofs.
  auto send_trial_elem_dofs = MPIArray<HYPRE_BigInt>( &getMPIUtility() );

  // allocate space for the above arrays
  auto est_max_elems = 2 * test_elem_idx.size() / n_ranks;
  for ( int r{ 0 }; r < n_ranks; ++r ) {
    send_trial_elem_offsets[r].resize( n_ranks );
    for ( auto& send_trial_elem_offsets_rank : send_trial_elem_offsets[r] ) {
      send_trial_elem_offsets_rank.Reserve( est_max_elems / n_ranks );
    }
    send_trial_elem_rank[r].Reserve( est_max_elems );
    send_trial_dof_extents[r].reserve( 2 * est_max_elems );
    trial_elem_offsets_dof_ct[r].SetSize( n_ranks );
    trial_elem_offsets_dof_ct[r] = 0;
  }

  const auto& trial_r2p_elem_offsets = trial_redecomp.getRedecompToParentElemOffsets();
  // loop over dense matrices and determine what needs to be sent where
  for ( int i{ 0 }; i < test_elem_idx.size(); ++i ) {
    auto test_e = test_elem_idx[i];
    auto trial_e = trial_elem_idx[i];

    auto n_trial_elem_vdofs = redecomp_trial_fes_.GetFE( trial_e )->GetDof() * redecomp_trial_fes_.GetVDim();

    // rank is selected by the test element space
    auto r = test_r2p_elem_rank_[test_e];
    // test element is owned by this rank (since -1 denotes a ghost element)
    if ( r != -1 ) {
      // mark trial elements rank
      auto trial_r = trial_r2p_elem_rank_[trial_e];
      send_trial_elem_offsets[r][trial_r].push_back( trial_e - trial_r2p_elem_offsets[trial_r] );
      send_trial_elem_rank[r].push_back( trial_r );
      auto row = send_trial_dof_extents[r].shape()[0];
      send_trial_dof_extents[r].resize( row + 1, 2 );
      send_trial_dof_extents[r]( row, 0 ) = trial_elem_offsets_dof_ct[r][trial_r];
      send_trial_dof_extents[r]( row, 1 ) = n_trial_elem_vdofs;
      trial_elem_offsets_dof_ct[r][trial_r] += n_trial_elem_vdofs;
      send_trial_dof_sizes[r] += n_trial_elem_vdofs;
    }
  }

  // grab test DOFs from the parent rank and return them to the redecomp rank
  auto unsorted_trial_dofs = std::vector<std::vector<mfem::Array<HYPRE_BigInt>>>( n_ranks );
  for ( auto& test_dof_rank : unsorted_trial_dofs ) {
    test_dof_rank = std::vector<mfem::Array<HYPRE_BigInt>>( n_ranks );
  }
  const auto& trial_p2r_elems = trial_redecomp.getParentToRedecompElems();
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
    auto first_dof = parent_trial_fes_.GetMyDofOffset();
    auto trial_dofs_by_rank = MPIArray<HYPRE_BigInt>( &getMPIUtility() );
    trial_dofs_by_rank.SendRecvEach(
        [this, &trial_p2r_elems, &recv_trial_elem_offsets, first_dof]( axom::IndexType src_trial_r ) {
          auto trial_dofs = MPIArray<HYPRE_BigInt>::ArrayT();

          const auto& rank_elem_offsets = recv_trial_elem_offsets[src_trial_r];
          auto n_elems = rank_elem_offsets.Size();
          if ( n_elems > 0 ) {
            auto elem_id = trial_p2r_elems.first[src_trial_r][rank_elem_offsets[0]];
            auto est_n_dofs = n_elems * parent_trial_fes_.GetFE( elem_id )->GetDof() * parent_trial_fes_.GetVDim();
            trial_dofs.Reserve( est_n_dofs );
            for ( auto elem_offset : rank_elem_offsets ) {
              elem_id = trial_p2r_elems.first[src_trial_r][elem_offset];
              auto n_elem_dofs = parent_trial_fes_.GetFE( elem_id )->GetDof() * parent_trial_fes_.GetVDim();
              trial_dofs.SetSize( trial_dofs.Size() + n_elem_dofs );
              auto dof_array = mfem::Array<HYPRE_BigInt>( &trial_dofs[trial_dofs.Size() - n_elem_dofs], n_elem_dofs );
              auto int_dof_array = mfem::Array<int>( n_elem_dofs );
              parent_trial_fes_.GetElementVDofs( elem_id, int_dof_array );
              for ( int i{ 0 }; i < n_elem_dofs; ++i ) {
                dof_array[i] = first_dof + static_cast<HYPRE_BigInt>( int_dof_array[i] );
              }
              // NOTE (EBC): this can probably be used when redecomp is GPU-ified
              // auto dof_array_write = dof_array.HostWrite();
              // auto int_dof_array_read = int_dof_array.HostRead();
              // mfem::forall_switch( false, n_elem_dofs,
              //                      [=] MFEM_HOST_DEVICE ( int i ) { dof_array_write[i] = first_dof +
              //                      int_dof_array_read[i]; } );
            }
          }

          return trial_dofs;
        } );
    for ( int dst_trial_r{ 0 }; dst_trial_r < n_ranks; ++dst_trial_r ) {
      unsorted_trial_dofs[dst_test_r][dst_trial_r] = std::move( trial_dofs_by_rank[dst_trial_r] );
    }
  }
  // construct trial vdof vectors for each test rank
  for ( int test_r{ 0 }; test_r < n_ranks; ++test_r ) {
    send_trial_elem_dofs[test_r].Reserve( send_trial_dof_sizes[test_r] );
    auto n_trial_elems = send_trial_elem_rank[test_r].Size();
    for ( int e{ 0 }; e < n_trial_elems; ++e ) {
      auto trial_elem_dofs = mfem::Array<HYPRE_BigInt>(
          &unsorted_trial_dofs[test_r][send_trial_elem_rank[test_r][e]][send_trial_dof_extents[test_r]( e, 0 )],
          send_trial_dof_extents[test_r]( e, 1 ) );
      send_trial_elem_dofs[test_r].Append( trial_elem_dofs );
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
