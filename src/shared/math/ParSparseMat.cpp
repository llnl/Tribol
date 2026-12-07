// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/math/ParSparseMat.hpp"

#include <algorithm>

#include <_hypre_parcsr_mv.h>

#include "axom/slic.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

namespace {

HYPRE_ExecutionPolicy ExecutionPolicyFor( HYPRE_MemoryLocation memory_location )
{
  return memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
}

mfem::HypreParMatrix& RequireMatrix( mfem::HypreParMatrix* matrix )
{
  SLIC_ERROR_IF( matrix == nullptr, "Cannot wrap a null MFEM HYPRE matrix." );
  return *matrix;
}

}  // namespace

ParSparseMatView::ParSparseMatView( mfem::HypreParMatrix& matrix ) : ParSparseMatView( &matrix, policyOf( matrix ) ) {}

ParSparseMatView::ParSparseMatView( mfem::HypreParMatrix& matrix, ExecutionMode execution_mode )
    : ParSparseMatView( &matrix, HyprePolicy( policyOf( matrix ).memorySpace(), execution_mode ) )
{
}

ParSparseMatView::ParSparseMatView( mfem::HypreParMatrix* mat, HyprePolicy policy ) : mat_( mat ), policy_( policy )
{
  validatePolicy();
}

HYPRE_MemoryLocation ParSparseMatView::getMemoryLocation( const mfem::HypreParMatrix* mat )
{
  if ( mat == nullptr ) {
    return HYPRE_MEMORY_UNDEFINED;
  }
  auto* hypre_mat = static_cast<hypre_ParCSRMatrix*>( *const_cast<mfem::HypreParMatrix*>( mat ) );
  return hypre_mat == nullptr ? HYPRE_MEMORY_UNDEFINED : hypre_ParCSRMatrixMemoryLocation( hypre_mat );
}

void ParSparseMatView::validatePolicy() const
{
  if ( mat_ != nullptr ) {
    SLIC_ERROR_IF( getMemoryLocation( mat_ ) != policy_.hypreMemoryLocation(),
                   "ParSparseMat policy does not match the active HYPRE matrix data." );
  }
}

void ParSparseMatView::validateMatchingPolicy( const ParSparseMatView& other ) const
{
  validatePolicy();
  other.validatePolicy();
  SLIC_ERROR_IF( policy_ != other.policy_, "ParSparseMat operands require identical HYPRE policies." );
}

void ParSparseMatView::validateMatchingPolicy( const ParVectorView& vector ) const
{
  validatePolicy();
  vector.validatePolicy();
  SLIC_ERROR_IF( policy_ != vector.policy(), "ParSparseMat and ParVector require identical HYPRE policies." );
}

void ParSparseMatView::normalizeHostMatrixOwnership( mfem::HypreParMatrix* mat )
{
  HyprePolicy::ScopedActivation scoped_policy( HyprePolicy::hostSequential() );
  mat->HostReadWrite();
  auto* hypre_mat = static_cast<hypre_ParCSRMatrix*>( *mat );
  if ( hypre_mat == nullptr ) {
    return;
  }

  mat->CopyRowStarts();
  mat->CopyColStarts();

  for ( auto* csr_mat : { hypre_ParCSRMatrixDiag( hypre_mat ), hypre_ParCSRMatrixOffd( hypre_mat ) } ) {
    hypre_TFree( hypre_CSRMatrixRownnz( csr_mat ), HYPRE_MEMORY_HOST );
    hypre_CSRMatrixRownnz( csr_mat ) = nullptr;
    hypre_CSRMatrixNumRownnz( csr_mat ) = hypre_CSRMatrixNumRows( csr_mat );
  }

  if ( mat->OwnsColMap() != 1 ) {
    const HYPRE_Int offd_col_count = hypre_CSRMatrixNumCols( hypre_ParCSRMatrixOffd( hypre_mat ) );
    auto* hypre_col_map = hypre_ParCSRMatrixColMapOffd( hypre_mat );
    auto* mfem_col_map = offd_col_count > 0 ? new HYPRE_BigInt[offd_col_count] : nullptr;
    if ( offd_col_count > 0 ) {
      std::copy_n( hypre_col_map, offd_col_count, mfem_col_map );
    }
    if ( mat->OwnsColMap() == -1 ) {
      hypre_TFree( hypre_col_map, HYPRE_MEMORY_HOST );
    }
    hypre_ParCSRMatrixColMapOffd( hypre_mat ) = mfem_col_map;
  }

  constexpr int hypre_owned_host_arrays = -1;
  constexpr int mfem_owned_host_array = 1;
  mat->SetOwnerFlags( hypre_owned_host_arrays, hypre_owned_host_arrays, mfem_owned_host_array );
}

HyprePolicy ParSparseMatView::policyOf( const mfem::HypreParMatrix& matrix )
{
  return HyprePolicy::fromHypreMemoryLocation( getMemoryLocation( &matrix ) );
}

void ParSparseMatView::mult( const mfem::Vector& input, mfem::Vector& output ) const
{
  validatePolicy();
  invokeHypreMethod( policy_, [&]() { mat_->Mult( input, output ); } );
}

void ParSparseMatView::multTranspose( const mfem::Vector& input, mfem::Vector& output ) const
{
  validatePolicy();
  invokeHypreMethod( policy_, [&]() { mat_->MultTranspose( input, output ); } );
}

ParSparseMat operator+( const ParSparseMatView& lhs, const ParSparseMatView& rhs )
{
  return ParSparseMatView::add( 1.0, lhs, 1.0, rhs );
}

ParSparseMat operator-( const ParSparseMatView& lhs, const ParSparseMatView& rhs )
{
  return ParSparseMatView::add( 1.0, lhs, -1.0, rhs );
}

ParSparseMat ParSparseMatView::operator*( RealT scalar ) const { return add( scalar, *this, 0.0, *this ); }

ParSparseMat operator*( const ParSparseMatView& lhs, const ParSparseMatView& rhs )
{
  lhs.validateMatchingPolicy( rhs );
  return ParSparseMat( ParSparseMatView::createHypreParMatrix(
                           lhs.policy_, [&]() { return mfem::ParMult( lhs.mat_, rhs.mat_, true ); } ),
                       lhs.executionMode() );
}

ParVector ParSparseMatView::operator*( const ParVectorView& vector ) const
{
  validateMatchingPolicy( vector );
  return invokeHypreMethod( policy_, [&]() {
    ParVector result( policy_, new mfem::HypreParVector( *mat_, 1 ) );
    mat_->Mult( static_cast<const mfem::Vector&>( vector.get() ), static_cast<mfem::Vector&>( result.get() ) );
    return result;
  } );
}

ParVector operator*( const ParVectorView& vector, const ParSparseMatView& mat )
{
  mat.validateMatchingPolicy( vector );
  return ParSparseMatView::invokeHypreMethod( mat.policy_, [&]() {
    ParVector result( new mfem::HypreParVector( *mat.mat_, 0 ), mat.executionMode() );
    mat.mat_->MultTranspose( static_cast<const mfem::Vector&>( vector.get() ),
                             static_cast<mfem::Vector&>( result.get() ) );
    return result;
  } );
}

ParSparseMat ParSparseMatView::transpose() const
{
  validatePolicy();
  return ParSparseMat( policy_, createHypreParMatrix( policy_, [&]() { return mat_->Transpose(); } ) );
}

ParSparseMat ParSparseMatView::square() const { return *this * *this; }

ParSparseMat ParSparseMatView::cloneTo( HyprePolicy policy ) const
{
  validatePolicy();
  HyprePolicy::ScopedActivation scoped_policy( HyprePolicy::hostSequential() );
  auto* source = static_cast<hypre_ParCSRMatrix*>( *mat_ );
  auto* copy = hypre_ParCSRMatrixClone_v2( source, true, HYPRE_MEMORY_HOST );
  ParSparseMat result( HyprePolicy::hostSequential(), createHypreParMatrix( HyprePolicy::hostSequential(), [&]() {
                         return new mfem::HypreParMatrix( copy );
                       } ) );
  if ( policy.memorySpace() == MemorySpace::Device ) {
    HyprePolicy::ScopedActivation device_policy( policy );
    result.get().HypreRead();
  }
  result.policy_ = policy;
  result.validatePolicy();
  return result;
}

ParSparseMat ParSparseMatView::rap( const ParSparseMatView& prolongation ) const
{
  validateMatchingPolicy( prolongation );
  if ( memorySpace() == MemorySpace::Device ) {
    auto matrix_times_prolongation = *this * prolongation;
    auto prolongation_transpose = prolongation.transpose();
    return prolongation_transpose * matrix_times_prolongation;
  }
  return ParSparseMat( policy_,
                       createHypreParMatrix( policy_, [&]() { return mfem::RAP( mat_, prolongation.mat_ ); } ) );
}

ParSparseMat ParSparseMatView::rap( const ParSparseMatView& matrix, const ParSparseMatView& prolongation )
{
  matrix.validateMatchingPolicy( prolongation );
  if ( matrix.memorySpace() == MemorySpace::Device ) {
    auto matrix_times_prolongation = matrix * prolongation;
    auto prolongation_transpose = prolongation.transpose();
    return prolongation_transpose * matrix_times_prolongation;
  }
  return ParSparseMat( matrix.policy_, createHypreParMatrix( matrix.policy_, [&]() {
                         return mfem::RAP( matrix.mat_, prolongation.mat_ );
                       } ) );
}

ParSparseMat ParSparseMatView::rap( const ParSparseMatView& restriction_transpose, const ParSparseMatView& matrix,
                                    const ParSparseMatView& prolongation )
{
  matrix.validateMatchingPolicy( restriction_transpose );
  matrix.validateMatchingPolicy( prolongation );
  if ( matrix.memorySpace() == MemorySpace::Device ) {
    auto matrix_times_prolongation = matrix * prolongation;
    auto restriction = restriction_transpose.transpose();
    return restriction * matrix_times_prolongation;
  }
  return ParSparseMat( matrix.policy_, createHypreParMatrix( matrix.policy_, [&]() {
                         return mfem::RAP( restriction_transpose.mat_, matrix.mat_, prolongation.mat_ );
                       } ) );
}

void ParSparseMatView::eliminateRows( const mfem::Array<int>& rows )
{
  validatePolicy();
  invokeHypreMethod( policy_, [&]() { mat_->EliminateRows( rows ); } );
}

ParSparseMat ParSparseMatView::eliminateRowsCols( const mfem::Array<int>& rows_cols )
{
  validatePolicy();
  return ParSparseMat( policy_,
                       createHypreParMatrix( policy_, [&]() { return mat_->EliminateRowsCols( rows_cols ); } ) );
}

ParSparseMat ParSparseMatView::eliminateCols( const mfem::Array<int>& cols )
{
  validatePolicy();
  return ParSparseMat( policy_, createHypreParMatrix( policy_, [&]() { return mat_->EliminateCols( cols ); } ) );
}

ParSparseMat operator*( RealT scalar, const ParSparseMatView& mat ) { return mat * scalar; }

ParSparseMat ParSparseMatView::add( RealT alpha, const ParSparseMatView& lhs, RealT beta, const ParSparseMatView& rhs )
{
  lhs.validateMatchingPolicy( rhs );
  return ParSparseMat( lhs.policy_, createHypreParMatrix( lhs.policy_, [&]() {
                         return mfem::Add( alpha, lhs.get(), beta, rhs.get() );
                       } ) );
}

ParSparseMat::~ParSparseMat()
{
  if ( owned_mat_ ) {
    const auto memory_location = getMemoryLocation( owned_mat_.get() );
    HyprePolicy::ScopedActivation scoped_policy( memory_location, ExecutionPolicyFor( memory_location ) );
    owned_mat_.reset();
    mat_ = nullptr;
  }
}

ParSparseMat::ParSparseMat( mfem::HypreParMatrix* mat ) : ParSparseMatView( RequireMatrix( mat ) ), owned_mat_( mat ) {}

ParSparseMat::ParSparseMat( mfem::HypreParMatrix* mat, ExecutionMode execution_mode )
    : ParSparseMatView( RequireMatrix( mat ), execution_mode ), owned_mat_( mat )
{
}

ParSparseMat::ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat )
    : ParSparseMatView( RequireMatrix( mat.get() ) ), owned_mat_( std::move( mat ) )
{
}

ParSparseMat::ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat, ExecutionMode execution_mode )
    : ParSparseMatView( RequireMatrix( mat.get() ), execution_mode ), owned_mat_( std::move( mat ) )
{
}

ParSparseMat::ParSparseMat( HyprePolicy policy, mfem::HypreParMatrix* mat )
    : ParSparseMatView( mat, policy ), owned_mat_( mat )
{
}

ParSparseMat::ParSparseMat( HyprePolicy policy, std::unique_ptr<mfem::HypreParMatrix> mat )
    : ParSparseMatView( mat.get(), policy ), owned_mat_( std::move( mat ) )
{
}

ParSparseMat::ParSparseMat( HyprePolicy policy, MPI_Comm comm, HYPRE_Int local_num_rows, HYPRE_BigInt global_num_rows,
                            HYPRE_BigInt global_num_cols, HYPRE_Int* row_offsets, HYPRE_BigInt* column_indices,
                            RealT* values, HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts )
    : ParSparseMatView( nullptr, HyprePolicy::hostSequential() )
{
  owned_mat_.reset( createHypreParMatrix( HyprePolicy::hostSequential(), comm, local_num_rows, global_num_rows,
                                          global_num_cols, row_offsets, column_indices, values, row_starts,
                                          col_starts ) );
  mat_ = owned_mat_.get();
  moveToPolicy( policy );
}

ParSparseMat::ParSparseMat( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size, HYPRE_BigInt* row_starts,
                            mfem::SparseMatrix&& diagonal_block )
    : ParSparseMatView( nullptr, HyprePolicy::hostSequential() )
{
  owned_mat_.reset( createHypreParMatrix( HyprePolicy::hostSequential(), [&]() {
    return new mfem::HypreParMatrix( comm, global_size, row_starts, &diagonal_block );
  } ) );
  mat_ = owned_mat_.get();
  mfem::HypreStealOwnership( *owned_mat_, diagonal_block );
  moveToPolicy( policy );
}

ParSparseMat::ParSparseMat( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_num_rows,
                            HYPRE_BigInt global_num_cols, HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts,
                            mfem::SparseMatrix&& diagonal_block )
    : ParSparseMatView( nullptr, HyprePolicy::hostSequential() )
{
  owned_mat_.reset( createHypreParMatrix( HyprePolicy::hostSequential(), [&]() {
    return new mfem::HypreParMatrix( comm, global_num_rows, global_num_cols, row_starts, col_starts, &diagonal_block );
  } ) );
  mat_ = owned_mat_.get();
  mfem::HypreStealOwnership( *owned_mat_, diagonal_block );
  moveToPolicy( policy );
}

void ParSparseMat::moveToPolicy( HyprePolicy policy )
{
  if ( policy_ != policy ) {
    *this = cloneTo( policy );
  }
}

ParSparseMat::ParSparseMat( ParSparseMat&& other ) noexcept
    : ParSparseMatView( other.owned_mat_.get(), other.policy_ ), owned_mat_( std::move( other.owned_mat_ ) )
{
  other.mat_ = nullptr;
}

ParSparseMat& ParSparseMat::operator=( ParSparseMat&& other ) noexcept
{
  if ( this != &other ) {
    if ( owned_mat_ ) {
      const auto memory_location = getMemoryLocation( owned_mat_.get() );
      HyprePolicy::ScopedActivation scoped_policy( memory_location, ExecutionPolicyFor( memory_location ) );
      owned_mat_.reset();
    }
    owned_mat_ = std::move( other.owned_mat_ );
    mat_ = owned_mat_.get();
    policy_ = other.policy_;
    other.mat_ = nullptr;
  }
  return *this;
}

mfem::HypreParMatrix* ParSparseMat::release()
{
  mat_ = nullptr;
  return owned_mat_.release();
}

ParSparseMat& ParSparseMat::operator+=( const ParSparseMatView& other )
{
  *this = *this + other;
  return *this;
}

ParSparseMat& ParSparseMat::operator-=( const ParSparseMatView& other )
{
  *this = *this - other;
  return *this;
}

ParSparseMat& ParSparseMat::operator*=( const ParSparseMatView& other )
{
  *this = *this * other;
  return *this;
}

ParSparseMat ParSparseMat::diagonalMatrix( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size,
                                           const mfem::Array<HYPRE_BigInt>& row_starts, RealT diagonal_value,
                                           const mfem::Array<int>& ordered_rows, bool skip_rows )
{
  int local_num_rows = 0;
  if ( HYPRE_AssumedPartitionCheck() ) {
    local_num_rows = static_cast<int>( row_starts[1] - row_starts[0] );
  } else {
    int rank;
    MPI_Comm_rank( comm, &rank );
    local_num_rows = static_cast<int>( row_starts[rank + 1] - row_starts[rank] );
  }
  local_num_rows = std::max( local_num_rows, 0 );

  mfem::SparseMatrix diagonal_block( local_num_rows );
  int ordered_index = 0;
  for ( int row = 0; row < local_num_rows; ++row ) {
    while ( ordered_index < ordered_rows.Size() && ordered_rows[ordered_index] < row ) {
      ++ordered_index;
    }
    const bool row_is_selected = ordered_index < ordered_rows.Size() && ordered_rows[ordered_index] == row;
    if ( skip_rows != row_is_selected ) {
      diagonal_block.Set( row, row, diagonal_value );
    }
  }
  diagonal_block.Finalize();

  mfem::Array<HYPRE_BigInt> owned_row_starts = row_starts;
  return ParSparseMat( policy, comm, global_size, owned_row_starts.GetData(), std::move( diagonal_block ) );
}

ParSparseMat ParSparseMat::diagonalMatrix( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size,
                                           HYPRE_BigInt* row_starts, RealT diagonal_value,
                                           const mfem::Array<int>& ordered_rows, bool skip_rows )
{
  int num_ranks;
  MPI_Comm_size( comm, &num_ranks );
  const int row_starts_size = HYPRE_AssumedPartitionCheck() ? 3 : num_ranks + 1;
  mfem::Array<HYPRE_BigInt> row_starts_view( row_starts, row_starts_size );
  return diagonalMatrix( policy, comm, global_size, row_starts_view, diagonal_value, ordered_rows, skip_rows );
}

ParSparseMat ParSparseMat::diagonalMatrix( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size,
                                           HYPRE_BigInt* row_starts, const mfem::Vector& diagonal_values )
{
  const int local_num_rows = diagonal_values.Size();
  mfem::SparseMatrix diagonal_block( local_num_rows );
  const auto* host_values = diagonal_values.HostRead();
  for ( int row = 0; row < local_num_rows; ++row ) {
    diagonal_block.Set( row, row, host_values[row] );
  }
  diagonal_block.Finalize();
  return ParSparseMat( policy, comm, global_size, row_starts, std::move( diagonal_block ) );
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared
