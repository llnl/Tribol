// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/math/ParSparseMat.hpp"

#include <algorithm>
#include <cmath>

#include <_hypre_parcsr_mv.h>

#include "axom/slic.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

namespace {

mfem::HypreParMatrix& RequireMatrix( mfem::HypreParMatrix* matrix )
{
  SLIC_ERROR_IF( matrix == nullptr, "Cannot wrap a null MFEM HYPRE matrix." );
  return *matrix;
}

}  // namespace

ConstParSparseMatView::ConstParSparseMatView( const mfem::HypreParMatrix& matrix )
    : ConstParSparseMatView( &matrix, memorySpaceOf( matrix ) )
{
}

ConstParSparseMatView::ConstParSparseMatView( const mfem::HypreParMatrix* mat, MemorySpace memory_space )
    : mat_( mat ), memory_space_( memory_space )
{
  validateMemorySpace();
}

ParSparseMatView::ParSparseMatView( mfem::HypreParMatrix& matrix ) : ConstParSparseMatView( matrix ) {}

ParSparseMatView::ParSparseMatView( mfem::HypreParMatrix* mat, MemorySpace memory_space )
    : ConstParSparseMatView( mat, memory_space )
{
}

HYPRE_MemoryLocation ConstParSparseMatView::getMemoryLocation( const mfem::HypreParMatrix* mat )
{
  if ( mat == nullptr ) {
    return HYPRE_MEMORY_UNDEFINED;
  }
  auto* hypre_mat = static_cast<hypre_ParCSRMatrix*>( *mat );
  return hypre_mat == nullptr ? HYPRE_MEMORY_UNDEFINED : hypre_ParCSRMatrixMemoryLocation( hypre_mat );
}

void ConstParSparseMatView::validateMemorySpace() const
{
  if ( mat_ == nullptr ) {
    detail::HypreMemory::validate( memory_space_ );
    return;
  }
  SLIC_ERROR_IF( getMemoryLocation( mat_ ) != detail::HypreMemory::location( memory_space_ ),
                 "ParSparseMat memory space does not match the active HYPRE matrix data." );
}

void ConstParSparseMatView::validateMatchingMemorySpace( const ConstParSparseMatView& other ) const
{
  validateMemorySpace();
  other.validateMemorySpace();
  SLIC_ERROR_IF( memory_space_ != other.memory_space_, "ParSparseMat operands require identical memory spaces." );
}

void ConstParSparseMatView::validateMatchingMemorySpace( const ConstParVectorView& vector ) const
{
  validateMemorySpace();
  vector.validateMemorySpace();
  SLIC_ERROR_IF( memory_space_ != vector.memorySpace(), "ParSparseMat and ParVector require identical memory spaces." );
}

void ConstParSparseMatView::normalizeHostMatrixOwnership( mfem::HypreParMatrix* mat )
{
  detail::HypreMemory::ScopedActivation scoped_memory( MemorySpace::Host );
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
    auto mfem_col_map =
        offd_col_count > 0 ? std::make_unique<HYPRE_BigInt[]>( static_cast<std::size_t>( offd_col_count ) ) : nullptr;
    if ( offd_col_count > 0 ) {
      std::copy_n( hypre_col_map, offd_col_count, mfem_col_map.get() );
    }
    if ( mat->OwnsColMap() == -1 ) {
      hypre_TFree( hypre_col_map, HYPRE_MEMORY_HOST );
    }
    hypre_ParCSRMatrixColMapOffd( hypre_mat ) = mfem_col_map.release();
  }

  constexpr int hypre_owned_host_arrays = -1;
  constexpr int mfem_owned_host_array = 1;
  mat->SetOwnerFlags( hypre_owned_host_arrays, hypre_owned_host_arrays, mfem_owned_host_array );
}

MemorySpace ConstParSparseMatView::memorySpaceOf( const mfem::HypreParMatrix& matrix )
{
  return detail::HypreMemory::fromLocation( getMemoryLocation( &matrix ) );
}

void ConstParSparseMatView::mult( const mfem::Vector& input, mfem::Vector& output ) const
{
  validateMemorySpace();
  invokeWithHypreMemorySpace( memory_space_, [&]() { mat_->Mult( input, output ); } );
}

void ConstParSparseMatView::absRowSums( mfem::Vector& row_sums ) const
{
  validateMemorySpace();
  invokeWithHypreMemorySpace( memory_space_, [&]() {
    mat_->HypreRead();
    auto* parcsr = static_cast<hypre_ParCSRMatrix*>( *mat_ );
    const auto* diagonal = hypre_ParCSRMatrixDiag( parcsr );
    const auto* off_diagonal = hypre_ParCSRMatrixOffd( parcsr );
    const auto* diagonal_offsets = hypre_CSRMatrixI( diagonal );
    const auto* diagonal_values = hypre_CSRMatrixData( diagonal );
    const auto* off_diagonal_offsets = hypre_CSRMatrixI( off_diagonal );
    const auto* off_diagonal_values = hypre_CSRMatrixData( off_diagonal );
    const bool use_device = detail::HypreMemory::usesDevice( memory_space_ );
    row_sums.SetSize( height() );
    row_sums.UseDevice( use_device );
    auto* sums = row_sums.Write( use_device );
    mfem::forall_switch( use_device, height(), [=] MFEM_HOST_DEVICE( int row ) {
      RealT sum = 0.0;
      for ( HYPRE_Int entry = diagonal_offsets[row]; entry < diagonal_offsets[row + 1]; ++entry ) {
        sum += std::abs( diagonal_values[entry] );
      }
      for ( HYPRE_Int entry = off_diagonal_offsets[row]; entry < off_diagonal_offsets[row + 1]; ++entry ) {
        sum += std::abs( off_diagonal_values[entry] );
      }
      sums[row] = sum;
    } );
  } );
}

void ConstParSparseMatView::diagonal( mfem::Vector& diagonal ) const
{
  validateMemorySpace();
  invokeWithHypreMemorySpace( memory_space_, [&]() {
    mat_->HypreRead();
    auto* parcsr = static_cast<hypre_ParCSRMatrix*>( *mat_ );
    const auto* diagonal_block = hypre_ParCSRMatrixDiag( parcsr );
    const auto* row_offsets = hypre_CSRMatrixI( diagonal_block );
    const auto* column_indices = hypre_CSRMatrixJ( diagonal_block );
    const auto* values = hypre_CSRMatrixData( diagonal_block );
    const bool use_device = detail::HypreMemory::usesDevice( memory_space_ );
    diagonal.SetSize( height() );
    diagonal.UseDevice( use_device );
    auto* diagonal_values = diagonal.Write( use_device );
    mfem::forall_switch( use_device, height(), [=] MFEM_HOST_DEVICE( int row ) {
      RealT value = 0.0;
      for ( HYPRE_Int entry = row_offsets[row]; entry < row_offsets[row + 1]; ++entry ) {
        if ( column_indices[entry] == row ) {
          value = values[entry];
          break;
        }
      }
      diagonal_values[row] = value;
    } );
  } );
}

void ConstParSparseMatView::multTranspose( const mfem::Vector& input, mfem::Vector& output ) const
{
  validateMemorySpace();
  invokeWithHypreMemorySpace( memory_space_, [&]() { mat_->MultTranspose( input, output ); } );
}

ParSparseMat operator+( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs )
{
  return ConstParSparseMatView::add( 1.0, lhs, 1.0, rhs );
}

ParSparseMat operator-( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs )
{
  return ConstParSparseMatView::add( 1.0, lhs, -1.0, rhs );
}

ParSparseMat ConstParSparseMatView::operator*( RealT scalar ) const { return add( scalar, *this, 0.0, *this ); }

ParSparseMat operator*( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs )
{
  lhs.validateMatchingMemorySpace( rhs );
  return ParSparseMat( ConstParSparseMatView::createOwnedHypreParMatrix(
      lhs.memory_space_, [&]() { return mfem::ParMult( lhs.mat_, rhs.mat_, true ); } ) );
}

ParVector ConstParSparseMatView::operator*( const ConstParVectorView& vector ) const
{
  validateMatchingMemorySpace( vector );
  return invokeWithHypreMemorySpace( memory_space_, [&]() {
    ParVector result( memory_space_, *mat_, 1 );
    mat_->Mult( static_cast<const mfem::Vector&>( vector.get() ), static_cast<mfem::Vector&>( result.get() ) );
    return result;
  } );
}

ParVector operator*( const ConstParVectorView& vector, const ConstParSparseMatView& mat )
{
  mat.validateMatchingMemorySpace( vector );
  return ConstParSparseMatView::invokeWithHypreMemorySpace( mat.memory_space_, [&]() {
    ParVector result( mat.memory_space_, *mat.mat_, 0 );
    mat.mat_->MultTranspose( static_cast<const mfem::Vector&>( vector.get() ),
                             static_cast<mfem::Vector&>( result.get() ) );
    return result;
  } );
}

ParSparseMat ConstParSparseMatView::transpose() const
{
  validateMemorySpace();
  return ParSparseMat( memory_space_, createOwnedHypreParMatrix( memory_space_, [&]() { return mat_->Transpose(); } ) );
}

ParSparseMat ConstParSparseMatView::square() const { return *this * *this; }

ParSparseMat ConstParSparseMatView::cloneTo( MemorySpace memory_space ) const
{
  validateMemorySpace();
  auto* source = static_cast<hypre_ParCSRMatrix*>( *mat_ );
  if ( detail::HypreMemory::usesDevice( memory_space ) ) {
    const auto destination = detail::HypreMemory::location( memory_space );
    return ParSparseMat( memory_space, createOwnedHypreParMatrix( memory_space, [&]() {
                           return new mfem::HypreParMatrix( hypre_ParCSRMatrixClone_v2( source, true, destination ) );
                         } ) );
  }

  detail::HypreMemory::ScopedActivation host_memory( MemorySpace::Host );
  auto* copy = hypre_ParCSRMatrixClone_v2( source, true, HYPRE_MEMORY_HOST );
  ParSparseMat result( MemorySpace::Host, createOwnedHypreParMatrix( MemorySpace::Host, copy ) );
  result.validateMemorySpace();
  return result;
}

ParSparseMat ConstParSparseMatView::rap( const ConstParSparseMatView& prolongation ) const
{
  validateMatchingMemorySpace( prolongation );
  if ( detail::HypreMemory::usesDevice( memorySpace() ) ) {
    auto matrix_times_prolongation = *this * prolongation;
    auto prolongation_transpose = prolongation.transpose();
    return prolongation_transpose * matrix_times_prolongation;
  }
  return ParSparseMat( memory_space_, createOwnedHypreParMatrix(
                                          memory_space_, [&]() { return mfem::RAP( mat_, prolongation.mat_ ); } ) );
}

ParSparseMat ConstParSparseMatView::rap( const ConstParSparseMatView& matrix,
                                         const ConstParSparseMatView& prolongation )
{
  matrix.validateMatchingMemorySpace( prolongation );
  if ( detail::HypreMemory::usesDevice( matrix.memorySpace() ) ) {
    auto matrix_times_prolongation = matrix * prolongation;
    auto prolongation_transpose = prolongation.transpose();
    return prolongation_transpose * matrix_times_prolongation;
  }
  return ParSparseMat( matrix.memory_space_, createOwnedHypreParMatrix( matrix.memory_space_, [&]() {
                         return mfem::RAP( matrix.mat_, prolongation.mat_ );
                       } ) );
}

ParSparseMat ConstParSparseMatView::rap( const ConstParSparseMatView& restriction_transpose,
                                         const ConstParSparseMatView& matrix,
                                         const ConstParSparseMatView& prolongation )
{
  matrix.validateMatchingMemorySpace( restriction_transpose );
  matrix.validateMatchingMemorySpace( prolongation );
  if ( detail::HypreMemory::usesDevice( matrix.memorySpace() ) ) {
    auto matrix_times_prolongation = matrix * prolongation;
    auto restriction = restriction_transpose.transpose();
    return restriction * matrix_times_prolongation;
  }
  return ParSparseMat( matrix.memory_space_, createOwnedHypreParMatrix( matrix.memory_space_, [&]() {
                         return mfem::RAP( restriction_transpose.mat_, matrix.mat_, prolongation.mat_ );
                       } ) );
}

ParSparseMat ConstParSparseMatView::weightedRap( const ConstParVectorView& diagonal,
                                                 const ConstParSparseMatView& prolongation )
{
  return weightedRap( prolongation, diagonal, prolongation );
}

ParSparseMat ConstParSparseMatView::weightedRap( const ConstParSparseMatView& restriction_transpose,
                                                 const ConstParVectorView& diagonal,
                                                 const ConstParSparseMatView& prolongation )
{
  restriction_transpose.validateMatchingMemorySpace( diagonal );
  restriction_transpose.validateMatchingMemorySpace( prolongation );
  SLIC_ERROR_IF(
      restriction_transpose.height() != diagonal.get().Size() || prolongation.height() != diagonal.get().Size(),
      "Weighted RAP matrices must have one row per diagonal value." );

  auto scaled_prolongation = prolongation.cloneTo( prolongation.memorySpace() );
  invokeWithHypreMemorySpace( prolongation.memorySpace(), [&]() {
    auto* scaled_matrix = static_cast<hypre_ParCSRMatrix*>( scaled_prolongation.get() );
    auto* diagonal_vector = static_cast<hypre_ParVector*>( diagonal.get() );
    hypre_ParCSRMatrixDiagScale( scaled_matrix, diagonal_vector, nullptr );
  } );

  auto restriction = restriction_transpose.transpose();
  return restriction * scaled_prolongation;
}

void ParSparseMatView::eliminateRows( const mfem::Array<int>& rows )
{
  validateMemorySpace();
  invokeWithHypreMemorySpace( memory_space_, [&]() { get().EliminateRows( rows ); } );
}

ParSparseMat ParSparseMatView::eliminateRowsCols( const mfem::Array<int>& rows_cols )
{
  validateMemorySpace();
  return ParSparseMat( memory_space_, createOwnedHypreParMatrix(
                                          memory_space_, [&]() { return get().EliminateRowsCols( rows_cols ); } ) );
}

ParSparseMat ParSparseMatView::eliminateCols( const mfem::Array<int>& cols )
{
  validateMemorySpace();
  return ParSparseMat( memory_space_,
                       createOwnedHypreParMatrix( memory_space_, [&]() { return get().EliminateCols( cols ); } ) );
}

ParSparseMat operator*( RealT scalar, const ConstParSparseMatView& mat ) { return mat * scalar; }

ParSparseMat ConstParSparseMatView::add( RealT alpha, const ConstParSparseMatView& lhs, RealT beta,
                                         const ConstParSparseMatView& rhs )
{
  lhs.validateMatchingMemorySpace( rhs );
  return ParSparseMat( lhs.memory_space_, createOwnedHypreParMatrix( lhs.memory_space_, [&]() {
                         return mfem::Add( alpha, lhs.get(), beta, rhs.get() );
                       } ) );
}

ParSparseMat::~ParSparseMat()
{
  if ( owned_mat_ ) {
    const auto memory_location = getMemoryLocation( owned_mat_.get() );
    detail::HypreMemory::ScopedActivation scoped_memory( memory_location );
    owned_mat_.reset();
    mat_ = nullptr;
  }
}

ParSparseMat::ParSparseMat( mfem::HypreParMatrix* mat ) : ParSparseMatView( RequireMatrix( mat ) ), owned_mat_( mat ) {}

ParSparseMat::ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat )
    : ParSparseMatView( RequireMatrix( mat.get() ) ), owned_mat_( std::move( mat ) )
{
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, mfem::HypreParMatrix* mat )
    : ParSparseMatView( &RequireMatrix( mat ), memory_space ), owned_mat_( mat )
{
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, std::unique_ptr<mfem::HypreParMatrix> mat )
    : ParSparseMatView( &RequireMatrix( mat.get() ), memory_space ), owned_mat_( std::move( mat ) )
{
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_Int local_num_rows,
                            HYPRE_BigInt global_num_rows, HYPRE_BigInt global_num_cols, HYPRE_Int* row_offsets,
                            HYPRE_BigInt* column_indices, RealT* values, HYPRE_BigInt* row_starts,
                            HYPRE_BigInt* col_starts )
    : ParSparseMatView( nullptr, MemorySpace::Host )
{
  owned_mat_ = createOwnedHypreParMatrix( MemorySpace::Host, comm, local_num_rows, global_num_rows, global_num_cols,
                                          row_offsets, column_indices, values, row_starts, col_starts );
  mat_ = owned_mat_.get();
  moveToMemorySpace( memory_space );
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size, HYPRE_BigInt* row_starts,
                            mfem::SparseMatrix&& diagonal_block )
    : ParSparseMatView( nullptr, MemorySpace::Host )
{
  owned_mat_ = createOwnedHypreParMatrix( MemorySpace::Host, comm, global_size, row_starts, &diagonal_block );
  mat_ = owned_mat_.get();
  mfem::HypreStealOwnership( *owned_mat_, diagonal_block );
  moveToMemorySpace( memory_space );
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_num_rows,
                            HYPRE_BigInt global_num_cols, HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts,
                            mfem::SparseMatrix&& diagonal_block )
    : ParSparseMatView( nullptr, MemorySpace::Host )
{
  owned_mat_ = createOwnedHypreParMatrix( MemorySpace::Host, comm, global_num_rows, global_num_cols, row_starts,
                                          col_starts, &diagonal_block );
  mat_ = owned_mat_.get();
  mfem::HypreStealOwnership( *owned_mat_, diagonal_block );
  moveToMemorySpace( memory_space );
}

void ParSparseMat::moveToMemorySpace( MemorySpace memory_space )
{
  if ( memory_space_ != memory_space ) {
    *this = cloneTo( memory_space );
  }
}

ParSparseMat::ParSparseMat( ParSparseMat&& other ) noexcept
    : ParSparseMatView( other.owned_mat_.get(), other.memory_space_ ), owned_mat_( std::move( other.owned_mat_ ) )
{
  other.mat_ = nullptr;
}

ParSparseMat& ParSparseMat::operator=( ParSparseMat&& other ) noexcept
{
  if ( this != &other ) {
    if ( owned_mat_ ) {
      const auto memory_location = getMemoryLocation( owned_mat_.get() );
      detail::HypreMemory::ScopedActivation scoped_memory( memory_location );
      owned_mat_.reset();
    }
    owned_mat_ = std::move( other.owned_mat_ );
    mat_ = owned_mat_.get();
    memory_space_ = other.memory_space_;
    other.mat_ = nullptr;
  }
  return *this;
}

mfem::HypreParMatrix* ParSparseMat::release()
{
  mat_ = nullptr;
  return owned_mat_.release();
}

ParSparseMat& ParSparseMat::operator+=( const ConstParSparseMatView& other )
{
  *this = *this + other;
  return *this;
}

ParSparseMat& ParSparseMat::operator-=( const ConstParSparseMatView& other )
{
  *this = *this - other;
  return *this;
}

ParSparseMat& ParSparseMat::operator*=( const ConstParSparseMatView& other )
{
  *this = *this * other;
  return *this;
}

ParSparseMat ParSparseMat::diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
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

  constexpr int maximum_entries_per_row = 1;
  mfem::SparseMatrix diagonal_block( local_num_rows, local_num_rows, maximum_entries_per_row );
  auto* row_offsets = diagonal_block.HostWriteI();
  auto* column_indices = diagonal_block.HostWriteJ();
  auto* values = diagonal_block.HostWriteData();

  row_offsets[0] = 0;
  int diagonal_index = 0;
  int ordered_index = 0;
  for ( int row = 0; row < local_num_rows; ++row ) {
    while ( ordered_index < ordered_rows.Size() && ordered_rows[ordered_index] < row ) {
      ++ordered_index;
    }
    const bool row_is_selected = ordered_index < ordered_rows.Size() && ordered_rows[ordered_index] == row;
    if ( skip_rows != row_is_selected ) {
      column_indices[diagonal_index] = row;
      values[diagonal_index] = diagonal_value;
      ++diagonal_index;
    }
    row_offsets[row + 1] = diagonal_index;
  }

  mfem::Array<HYPRE_BigInt> owned_row_starts = row_starts;
  return ParSparseMat( memory_space, comm, global_size, owned_row_starts.GetData(), std::move( diagonal_block ) );
}

ParSparseMat ParSparseMat::diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                           HYPRE_BigInt* row_starts, RealT diagonal_value,
                                           const mfem::Array<int>& ordered_rows, bool skip_rows )
{
  int num_ranks;
  MPI_Comm_size( comm, &num_ranks );
  const int row_starts_size = HYPRE_AssumedPartitionCheck() ? 3 : num_ranks + 1;
  mfem::Array<HYPRE_BigInt> row_starts_view( row_starts, row_starts_size );
  return diagonalMatrix( memory_space, comm, global_size, row_starts_view, diagonal_value, ordered_rows, skip_rows );
}

ParSparseMat ParSparseMat::diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                           HYPRE_BigInt* row_starts, const mfem::Vector& diagonal_values )
{
  const int local_num_rows = diagonal_values.Size();
  constexpr int entries_per_row = 1;
  mfem::SparseMatrix diagonal_block( local_num_rows, local_num_rows, entries_per_row );
  auto* column_indices = diagonal_block.GetJ();
  auto* values = diagonal_block.GetData();
  const auto* host_values = diagonal_values.HostRead();
  for ( int row = 0; row < local_num_rows; ++row ) {
    column_indices[row] = row;
    values[row] = host_values[row];
  }
  return ParSparseMat( memory_space, comm, global_size, row_starts, std::move( diagonal_block ) );
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared
