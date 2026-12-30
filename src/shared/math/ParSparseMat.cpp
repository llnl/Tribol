// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/math/ParSparseMat.hpp"

#include <algorithm>
#include <limits>

#include <_hypre_parcsr_mv.h>
#if defined( TRIBOL_USE_CUDA ) && defined( HYPRE_USING_CUSPARSE ) && defined( hypre_HandleSpMVUseVendor )
#include <_hypre_utilities.hpp>
#include <cusparse.h>
#endif

#include "axom/slic.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

namespace {

#if defined( TRIBOL_USE_CUDA ) && defined( HYPRE_USING_CUSPARSE ) && defined( hypre_HandleSpMVUseVendor )
/// @return Whether the loaded cuSPARSE version has the one-row CSR ALG2 accumulation bug.
bool hasSingleRowSpMVError()
{
  static const bool affected = []() {
    int major, minor, patch;
    return cusparseGetProperty( MAJOR_VERSION, &major ) == CUSPARSE_STATUS_SUCCESS && major == 12 &&
           cusparseGetProperty( MINOR_VERSION, &minor ) == CUSPARSE_STATUS_SUCCESS && minor == 5 &&
           cusparseGetProperty( PATCH_LEVEL, &patch ) == CUSPARSE_STATUS_SUCCESS && patch == 10;
  }();
  return affected;
}

/// Use HYPRE's native GPU kernel for a one-entry output, including the off-rank accumulation inside a forward matvec.
class ScopedSingleRowSpMV {
 public:
  /// @param space Matrix memory space.
  /// @param output_size Local length of the forward or transpose result.
  ScopedSingleRowSpMV( MemorySpace space, int output_size )
  {
    if ( space != MemorySpace::Host && output_size == 1 && hasSingleRowSpMVError() ) {
      previous_vendor_ = hypre_HandleSpMVUseVendor( hypre_handle() );
      if ( previous_vendor_ ) {
        HYPRE_SetSpMVUseVendor( 0 );
      }
    }
  }
  /// Restore the caller's process-wide HYPRE setting on exit.
  ~ScopedSingleRowSpMV()
  {
    if ( previous_vendor_ ) {
      HYPRE_SetSpMVUseVendor( previous_vendor_ );
    }
  }

 private:
  HYPRE_Int previous_vendor_ = 0;  ///< Nonzero when this call disabled vendor SpMV.
};
#endif

/// @param begin First locally owned global index.
/// @param end One past the last locally owned global index.
/// @param global_size Global extent along this matrix axis.
/// @return Whether the interval lies in the partition and its extent fits MFEM and HYPRE local indices.
bool validLocalInterval( HYPRE_BigInt begin, HYPRE_BigInt end, HYPRE_BigInt global_size )
{
  return begin >= 0 && end >= begin && end <= global_size && end - begin <= std::numeric_limits<int>::max() &&
         end - begin <= std::numeric_limits<HYPRE_Int>::max();
}

/// @param matrix MFEM wrapper being adopted.
/// @return Whether destroying the wrapper also destroys the HYPRE matrix handle.
bool ownsHypreMatrix( const mfem::HypreParMatrix& matrix );

/// MFEM exposes ownership of the CSR arrays, but keeps the handle's ownership flag private. An explicit template
/// instantiation can name that member so adoption can check it without assuming a memory layout or copying the matrix.
/// @tparam OwnerFlag MFEM member that controls destruction of the HYPRE matrix handle.
template <signed char mfem::HypreParMatrix::* OwnerFlag>
struct HypreMatrixOwnership {
  friend bool ownsHypreMatrix( const mfem::HypreParMatrix& matrix ) { return matrix.*OwnerFlag != 0; }
};

template struct HypreMatrixOwnership<&mfem::HypreParMatrix::ParCSROwner>;

mfem::HypreParMatrix& RequireMatrix( mfem::HypreParMatrix* matrix )
{
  detail::requireHypre( matrix && static_cast<hypre_ParCSRMatrix*>( *matrix ),
                        "An initialized MFEM HYPRE matrix is required." );
  detail::requireHypre( ownsHypreMatrix( *matrix ), "Use a matrix view when MFEM borrows the HYPRE matrix handle." );
  return *matrix;
}

}  // namespace

HypreMatrixHandle borrowIJMatrix( HYPRE_IJMatrix matrix )
{
  void* object = nullptr;
  detail::requireHypre( matrix && HYPRE_IJMatrixGetObject( matrix, &object ) == 0 && object,
                        "Expected an assembled HYPRE IJ matrix." );
  auto* parcsr = static_cast<hypre_ParCSRMatrix*>( object );
  // Populate the same ParCSR field that MFEM's NNZ() reads. Every rank participates once at import.
  detail::requireHypre( hypre_ParCSRMatrixSetNumNonzeros( parcsr ) == 0, "Could not count IJ matrix entries." );
  return HypreMatrixHandle( new mfem::HypreParMatrix( parcsr, false ) );
}

HYPRE_BigInt ConstParSparseMatView::globalNonzeros() const
{
  const auto count = mat_->NNZ();
  detail::requireHypre( count >= 0,
                        "Unknown global stored-entry count. Initialize it collectively after assembly "
                        "(use borrowIJMatrix for HYPRE IJ matrices)." );
  return count;
}

ConstParSparseMatView::ConstParSparseMatView( const mfem::HypreParMatrix& matrix )
    : ConstParSparseMatView( &matrix, memorySpaceOf( matrix ) )
{
  detail::HypreMemory::validateForAlgebra( memory_space_ );
}

ConstParSparseMatView::ConstParSparseMatView( const mfem::HypreParMatrix* mat, MemorySpace memory_space )
    : mat_( mat ), memory_space_( memory_space )
{
  validateMemorySpace();
}

ParSparseMatView::ParSparseMatView( mfem::HypreParMatrix& object )
    : ParSparseMatView( &object, memorySpaceOf( object ) )
{
  detail::HypreMemory::validateForAlgebra( memory_space_ );
}

HYPRE_MemoryLocation ConstParSparseMatView::getMemoryLocation( const mfem::HypreParMatrix* mat )
{
  if ( mat == nullptr ) {
    return HYPRE_MEMORY_UNDEFINED;
  }
  auto* hypre_mat = static_cast<hypre_ParCSRMatrix*>( *mat );
  return hypre_mat == nullptr ? HYPRE_MEMORY_UNDEFINED : hypre_ParCSRMatrixMemoryLocation( hypre_mat );
}

bool ConstParSparseMatView::hasValidMemorySpace() const
{
  return mat_ && detail::HypreMemory::supported( memory_space_ ) &&
         detail::HypreMemory::spaceOfLocation( getMemoryLocation( mat_ ) ) == memory_space_;
}

void ConstParSparseMatView::validateMemorySpace() const
{
  detail::requireHypre( hasValidMemorySpace(), "ParSparseMat requires live storage in the recorded memory space." );
}

bool ConstParSparseMatView::hasMatchingMemorySpace( const ConstParSparseMatView& other ) const
{
  return memory_space_ == other.memory_space_ && hasValidMemorySpace() && other.hasValidMemorySpace();
}

bool ConstParSparseMatView::checkCollectiveOperands( bool locally_valid ) const
{
#ifdef TRIBOL_DEBUG
  // When one rank rejects an operand, its peers must also stop before MFEM starts exchanging matrix entries.
  int valid = locally_valid;
  MPI_Allreduce( MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, mat_->GetComm() );
  return valid != 0;
#else
  return locally_valid;
#endif
}

void ConstParSparseMatView::normalizeHostMatrixOwnership( mfem::HypreParMatrix* mat, bool preserve_diag )
{
  detail::HypreMemory::ScopedActivation scoped_memory( MemorySpace::Host );
  mat->HostReadWrite();
  auto* hypre_mat = static_cast<hypre_ParCSRMatrix*>( *mat );
  if ( hypre_mat == nullptr ) {
    return;
  }

  for ( auto* csr_mat : { hypre_ParCSRMatrixDiag( hypre_mat ), hypre_ParCSRMatrixOffd( hypre_mat ) } ) {
    hypre_TFree( hypre_CSRMatrixRownnz( csr_mat ), HYPRE_MEMORY_HOST );
    hypre_CSRMatrixRownnz( csr_mat ) = nullptr;
    hypre_CSRMatrixNumRownnz( csr_mat ) = hypre_CSRMatrixNumRows( csr_mat );
  }

  if ( mat->OwnsColMap() != 1 ) {
    const HYPRE_Int offd_col_count = hypre_CSRMatrixNumCols( hypre_ParCSRMatrixOffd( hypre_mat ) );
    auto* hypre_col_map = hypre_ParCSRMatrixColMapOffd( hypre_mat );
    // HypreParMatrix releases this map through MFEM's host allocator, which may use Umpire rather than new[].
    mfem::Array<HYPRE_BigInt> mfem_col_map;
    if ( offd_col_count > 0 ) {
      mfem_col_map.SetSize( offd_col_count );
      std::copy_n( hypre_col_map, offd_col_count, mfem_col_map.GetData() );
    }
    if ( mat->OwnsColMap() == -1 ) {
      hypre_TFree( hypre_col_map, HYPRE_MEMORY_HOST );
    }
    mfem_col_map.StealData( &hypre_ParCSRMatrixColMapOffd( hypre_mat ) );
  }

  constexpr int hypre_owned_host_arrays = -1;
  constexpr int mfem_owned_host_array = 1;
  mat->SetOwnerFlags( preserve_diag ? mat->OwnsDiag() : hypre_owned_host_arrays, hypre_owned_host_arrays,
                      mfem_owned_host_array );
}

MemorySpace ConstParSparseMatView::memorySpaceOf( const mfem::HypreParMatrix& matrix )
{
  return detail::HypreMemory::fromLocation( getMemoryLocation( &matrix ) );
}

ParSparseMat operator+( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs )
{
  return ConstParSparseMatView::add( 1.0, lhs, 1.0, rhs );
}

ParSparseMat operator-( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs )
{
  return ConstParSparseMatView::add( 1.0, lhs, -1.0, rhs );
}

ParSparseMat ConstParSparseMatView::operator*( RealT scalar ) const
{
  auto result = cloneTo( memory_space_ );
  result *= scalar;
  return result;
}

ParSparseMat operator*( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs )
{
  detail::requireHypre(
      lhs.checkCollectiveOperands( lhs.hasMatchingMemorySpace( rhs ) && lhs.columnPartition() == rhs.rowPartition() ),
      "Matrix product operands require matching memory spaces and inner partitions." );
  return ParSparseMat( lhs.memory_space_, ConstParSparseMatView::createOwnedHypreParMatrix( lhs.memory_space_, [&]() {
                         return mfem::ParMult( lhs.mat_, rhs.mat_, true );
                       } ) );
}

ParSparseMat operator*( ParSparseMat&& lhs, ConstParSparseMatView rhs ) { return lhs * rhs; }
ParSparseMat operator*( ConstParSparseMatView lhs, ParSparseMat&& rhs ) { return lhs * rhs; }
ParSparseMat operator*( ParSparseMat&& lhs, ParSparseMat&& rhs ) { return lhs * rhs; }

ParSparseMat ConstParSparseMatView::transpose() const
{
  validateMemorySpace();
  return ParSparseMat( memory_space_, createOwnedHypreParMatrix( memory_space_, [&]() { return mat_->Transpose(); } ) );
}

namespace {
/// Sum CSR entries in each local row.
/// @param matrix Matrix with readable HYPRE storage.
/// @param output One entry per local row.
/// @param diagonal_only Include only entries on the diagonal when true.
/// @param use_device Run the loop on the device when true.
void sumRows( hypre_ParCSRMatrix* matrix, Array1DView<RealT> output, bool diagonal_only, bool use_device )
{
  auto* local = hypre_ParCSRMatrixDiag( matrix );
  auto* remote = hypre_ParCSRMatrixOffd( matrix );
  const auto* offsets = hypre_CSRMatrixI( local );
  const auto* indices = hypre_CSRMatrixJ( local );
  const auto* values = hypre_CSRMatrixData( local );
  const auto* other_offsets = hypre_CSRMatrixI( remote );
  const auto* other_values = hypre_CSRMatrixData( remote );

  mfem::forall_switch( use_device, hypre_ParCSRMatrixNumRows( matrix ), [=] TRIBOL_HOST_DEVICE( int i ) {
    RealT sum = 0.0;
    for ( int j = offsets[i]; j < offsets[i + 1]; ++j ) {
      if ( !diagonal_only || indices[j] == i ) {
        sum += values[j];
      }
    }
    if ( !diagonal_only && other_offsets ) {
      for ( int j = other_offsets[i]; j < other_offsets[i + 1]; ++j ) {
        sum += other_values[j];
      }
    }
    output[i] = sum;
  } );
}
}  // namespace
ParVector ConstParSparseMatView::reduceRows( bool diagonal_only ) const
{
  validateMemorySpace();
  detail::requireHypre( !diagonal_only || rowPartition() == columnPartition(),
                        "Diagonal extraction requires matching row and column partitions." );
  auto result = rangeVector();
  invokeWithHypreMemorySpace( memory_space_, [&]() {
    mat_->HypreRead();
    auto* matrix = static_cast<hypre_ParCSRMatrix*>( *mat_ );
    sumRows( matrix, result.write(), diagonal_only, detail::HypreMemory::usesDevice( memory_space_ ) );
  } );
  return result;
}

void ParSparseMatView::scaleDiagonal( const ConstParVectorView* left, const ConstParVectorView* right,
                                      bool feeds_matrix_product )
{
  const auto matrix_view = asConst();
  const bool row_factors_match =
      !left || ( left->canAccess( memory_space_ ) && left->partition() == matrix_view.rowPartition() );
  const bool column_factors_match =
      !right || ( right->canAccess( memory_space_ ) && right->partition() == matrix_view.columnPartition() );
  bool factors_match = row_factors_match && column_factors_match;
  if ( right || feeds_matrix_product ) {
    factors_match = matrix_view.checkCollectiveOperands( factors_match );
  }
  detail::requireHypre( factors_match, "Incompatible distributed diagonal factors." );
  ConstParSparseMatView::invokeWithHypreMemorySpace( memory_space_, [&]() {
    auto factors = []( const ConstParVectorView* v ) -> hypre_ParVector* {
      if ( !v ) {
        return nullptr;
      }
      v->get().HypreRead();
      return static_cast<hypre_ParVector*>( v->get() );
    };
    get().ResetTranspose();
    get().HypreReadWrite();
    auto* matrix = static_cast<hypre_ParCSRMatrix*>( get() );
    // Right scaling needs factors for columns owned by neighboring ranks.
    if ( right && !hypre_ParCSRMatrixCommPkg( matrix ) ) {
      hypre_MatvecCommPkgCreate( matrix );
    }
    hypre_ParCSRMatrixDiagScale( matrix, factors( left ), factors( right ) );
  } );
}

ParSparseMat& ParSparseMat::operator*=( Diagonal d )
{
  view().scaleDiagonal( nullptr, &d.values );
  return *this;
}
ParSparseMat& ParSparseMat::operator=( const DiagonalProduct& p )
{
  if ( p.action.transposed || p.action.matrix.mat_ != owned_mat_.get() ) {
    return *this = p.eval();
  }
  p.scale( *this );
  return *this;
}
void DiagonalProduct::scale( ParSparseMat& result, bool feeds_matrix_product ) const
{
  result.view().scaleDiagonal( left ? &*left : nullptr, right ? &*right : nullptr, feeds_matrix_product );
  if ( action.scale != 1.0 ) {
    result *= action.scale;
  }
}
DiagonalProduct operator*( DiagonalProduct p, Diagonal d )
{
  detail::requireHypre( !p.right, "Repeated column scaling requires an explicit intermediate." );
  p.right = d.values;
  return p;
}
ParSparseMat DiagonalProduct::eval() const
{
  constexpr bool feeds_matrix_product = false;
  return scaledCopy( feeds_matrix_product );
}
ParSparseMat DiagonalProduct::scaledCopy( bool feeds_matrix_product ) const
{
  auto result = action.transposed ? action.matrix.transpose() : action.matrix.cloneTo( action.matrix.memorySpace() );
  scale( result, feeds_matrix_product );
  return result;
}
ParSparseMat DiagonalProduct::operator*( ConstParSparseMatView rhs ) const
{
  constexpr bool feeds_matrix_product = true;
  if ( action.transposed && right && !left ) {
    auto scaled = ( diag( *right ) * rhs ).scaledCopy( feeds_matrix_product );
    return MatrixProduct{ action, scaled }.eval();
  }
  return scaledCopy( feeds_matrix_product ) * rhs;
}
ParSparseMat operator/( ConstParSparseMatView matrix, RealT divisor )
{
  detail::requireHypre( divisor != 0.0, "Cannot divide a matrix by zero." );
  return matrix * ( 1.0 / divisor );
}
ParSparseMat& ParSparseMat::operator/=( RealT divisor )
{
  if ( divisor == 0.0 ) {
    SLIC_ERROR( "Cannot divide a matrix by zero." );
    return *this;
  }
  return *this *= ( 1.0 / divisor );
}
ParSparseMat MatrixAction::plus( MatrixAction rhs ) const
{
  if ( transposed ) {
    auto a = matrix.transpose();
    return MatrixAction{ a, false, scale }.plus( rhs );
  }
  if ( rhs.transposed ) {
    auto b = rhs.matrix.transpose();
    return ConstParSparseMatView::add( scale, matrix, rhs.scale, b );
  }
  return ConstParSparseMatView::add( scale, matrix, rhs.scale, rhs.matrix );
}
ParSparseMat MatrixProduct::eval() const
{
  auto result = lhs.transposed ? lhs.matrix.transpose() * middle : lhs.matrix * middle;
  if ( lhs.scale != 1.0 ) {
    result *= lhs.scale;
  }
  return result;
}
ParSparseMat MatrixProduct::operator*( ConstParSparseMatView rhs ) const
{
  if ( !lhs.transposed ) {
    return eval() * rhs;
  }
  auto result = lhs.matrix.mat_ == rhs.mat_ ? ConstParSparseMatView::rap( middle, rhs )
                                            : ConstParSparseMatView::rap( lhs.matrix, middle, rhs );
  if ( lhs.scale != 1.0 ) {
    result *= lhs.scale;
  }
  return result;
}

void ParSparseMatView::scaleInPlace( RealT scalar )
{
  asConst().validateMemorySpace();
  ConstParSparseMatView::invokeWithHypreMemorySpace( memory_space_, [&]() {
    get().ResetTranspose();
    get().HypreReadWrite();
    hypre_ParCSRMatrixScale( static_cast<hypre_ParCSRMatrix*>( get() ), scalar );
  } );
}

ParSparseMat ConstParSparseMatView::cloneTo( MemorySpace memory_space ) const
{
  validateMemorySpace();
  invokeWithHypreMemorySpace( memory_space_, [&]() { mat_->HypreRead(); } );
  auto* source = static_cast<hypre_ParCSRMatrix*>( *mat_ );
  const auto destination = detail::HypreMemory::location( memory_space );
  return ParSparseMat( memory_space, createOwnedHypreParMatrix( memory_space, [&]() {
                         return new mfem::HypreParMatrix( hypre_ParCSRMatrixClone_v2( source, true, destination ) );
                       } ) );
}

ParSparseMat ConstParSparseMatView::rap( const ConstParSparseMatView& matrix,
                                         const ConstParSparseMatView& prolongation )
{
  detail::requireHypre( matrix.checkCollectiveOperands( matrix.hasMatchingMemorySpace( prolongation ) &&
                                                        matrix.columnPartition() == prolongation.rowPartition() &&
                                                        matrix.rowPartition() == prolongation.rowPartition() ),
                        "Galerkin product operands require matching memory spaces and inner partitions." );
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
  detail::requireHypre( matrix.checkCollectiveOperands( matrix.hasMatchingMemorySpace( restriction_transpose ) &&
                                                        matrix.hasMatchingMemorySpace( prolongation ) &&
                                                        matrix.rowPartition() == restriction_transpose.rowPartition() &&
                                                        matrix.columnPartition() == prolongation.rowPartition() ),
                        "Triple product operands require matching memory spaces and inner partitions." );
  if ( detail::HypreMemory::usesDevice( matrix.memorySpace() ) ) {
    auto matrix_times_prolongation = matrix * prolongation;
    auto restriction = restriction_transpose.transpose();
    return restriction * matrix_times_prolongation;
  }
  return ParSparseMat( matrix.memory_space_, createOwnedHypreParMatrix( matrix.memory_space_, [&]() {
                         return mfem::RAP( restriction_transpose.mat_, matrix.mat_, prolongation.mat_ );
                       } ) );
}

void ParSparseMatView::eliminateRows( const mfem::Array<int>& rows )
{
  asConst().validateMemorySpace();
  ConstParSparseMatView::invokeWithHypreMemorySpace( memory_space_, [&]() {
    get().ResetTranspose();
    get().EliminateRows( rows );
  } );
}

ParSparseMat ParSparseMatView::eliminateRowsCols( const mfem::Array<int>& rows_cols )
{
  asConst().validateMemorySpace();
  return ParSparseMat( memory_space_, ConstParSparseMatView::createOwnedHypreParMatrix( memory_space_, [&]() {
                         get().ResetTranspose();
                         return get().EliminateRowsCols( rows_cols );
                       } ) );
}

ParSparseMat ParSparseMatView::eliminateCols( const mfem::Array<int>& cols )
{
  asConst().validateMemorySpace();
  return ParSparseMat( memory_space_, ConstParSparseMatView::createOwnedHypreParMatrix( memory_space_, [&]() {
                         get().ResetTranspose();
                         return get().EliminateCols( cols );
                       } ) );
}

ParSparseMat MatrixAction::eval() const
{
  if ( !transposed ) {
    return matrix * scale;
  }
  auto result = matrix.transpose();
  if ( scale != 1.0 ) {
    result *= scale;
  }
  return result;
}

MatVecProduct::MatVecProduct( MatrixAction action, LocalEntries input ) : action_( action ), input_( &input.vector )
{
#ifndef TRIBOL_DEBUG
  // Debug builds report input errors at collective evaluation so binding a deferred expression stays local.
  const auto& matrix = action.matrix;
  matrix.validateMemorySpace();
  if ( input.vector.Size() != ( action.transposed ? matrix.localHeight() : matrix.localWidth() ) ) {
    SLIC_ERROR( "Matrix-vector input has the wrong local size." );
    input_ = nullptr;
  }
#endif
}

MatVecProduct::MatVecProduct( MatrixAction action, ConstParVectorView input )
    : MatVecProduct( action, localEntries( input.get() ) )
{
  distributed_input_ = input;
#ifndef TRIBOL_DEBUG
  detail::requireHypre( input.canAccess( action.matrix.memorySpace() ),
                        "ParSparseMat and ParVector require identical memory spaces." );
  const auto expected = action.transposed ? action.matrix.rowPartition() : action.matrix.columnPartition();
  if ( input.partition() != expected ) {
    SLIC_ERROR( "Matrix-vector input has the wrong partition." );
    input_ = nullptr;
  }
#endif
}

bool MatVecProduct::validForEvaluation( bool output_matches ) const
{
  const auto& matrix = action_.matrix;
  const bool input_matches =
      matrix.hasValidMemorySpace() && input_ &&
      input_->Size() == ( action_.transposed ? matrix.localHeight() : matrix.localWidth() ) &&
      ( !distributed_input_ || ( distributed_input_->canAccess( matrix.memorySpace() ) &&
                                 distributed_input_->partition() ==
                                     ( action_.transposed ? matrix.rowPartition() : matrix.columnPartition() ) ) );
  return matrix.checkCollectiveOperands( input_matches && output_matches );
}

bool MatVecProduct::outputMatches( ConstParVectorView output ) const
{
  const auto& matrix = action_.matrix;
  const int rows = action_.transposed ? matrix.localWidth() : matrix.localHeight();
  return output.canAccess( matrix.memorySpace() ) && output.localSize() == rows &&
         output.partition() == ( action_.transposed ? matrix.columnPartition() : matrix.rowPartition() );
}

void MatVecProduct::apply( mfem::Vector& output, RealT alpha, RealT beta ) const
{
  const auto& matrix = action_.matrix;
  ConstParSparseMatView::invokeWithHypreMemorySpace( matrix.memorySpace(), [&]() {
    // MFEM requires disjoint input and output. Copy only when the same vector appears on both sides.
    mfem::Vector saved;
    if ( input_ == &output ) {
      saved = output;
    }
    const auto& input = input_ == &output ? saved : *input_;
#if defined( TRIBOL_USE_CUDA ) && defined( HYPRE_USING_CUSPARSE ) && defined( hypre_HandleSpMVUseVendor )
    ScopedSingleRowSpMV spmv( matrix.memorySpace(), output.Size() );
#endif
    if ( action_.transposed ) {
      matrix.mat_->MultTranspose( alpha * action_.scale, input, beta, output );
    } else {
      matrix.mat_->Mult( alpha * action_.scale, input, beta, output );
    }
  } );
}

void MatVecProduct::evalTo( mfem::HypreParVector& output ) const
{
  if ( !validForEvaluation( outputMatches( ConstParVectorView( output ) ) ) ) {
    SLIC_ERROR( "Incompatible distributed matrix-vector operands." );
    return;
  }
  apply( output, 1.0, 0.0 );
}

void MatVecProduct::evalTo( mfem::Vector& output ) const
{
  const int rows = action_.transposed ? action_.matrix.localWidth() : action_.matrix.localHeight();
  if ( !validForEvaluation( output.Size() == rows ) ) {
    SLIC_ERROR( "Incompatible matrix-vector input or output size." );
    return;
  }
  apply( output, 1.0, 0.0 );
}

ParVector MatVecProduct::evalWithValidInput() const
{
  auto result = action_.transposed ? action_.matrix.domainVector() : action_.matrix.rangeVector();
  apply( *result.owned_vec_, 1.0, 0.0 );
  return result;
}

ParVector MatVecProduct::eval() const
{
  detail::requireHypre( validForEvaluation(), "Invalid matrix-vector input." );
  return evalWithValidInput();
}

ParVector::ParVector( const MatVecProduct& product ) : ParVector( product.eval() ) {}

ParVector& ParVector::operator=( const MatVecProduct& product )
{
  if ( !product.validForEvaluation() ) {
    SLIC_ERROR( "Invalid matrix-vector input." );
    return *this;
  }
  if ( !owned_vec_ || !product.outputMatches( *this ) ) {
    return *this = product.evalWithValidInput();
  }
  product.apply( *owned_vec_, 1.0, 0.0 );
  return *this;
}

ParVector MatVecUpdate::eval() const
{
  detail::requireHypre( product.validForEvaluation( product.outputMatches( addend.vector ) ),
                        "Incompatible matrix-vector update." );
  auto result = addend.vector.cloneTo( addend.vector.memorySpace() );
  product.apply( *result.owned_vec_, 1.0, addend.scale );
  return result;
}
ParVector& ParVector::operator=( const MatVecUpdate& update )
{
  if ( owned_vec_.get() != &update.addend.vector.get() ) {
    return *this = update.eval();
  }
  accumulate( update );
  return *this;
}
void ParVector::accumulate( const MatVecUpdate& update )
{
  if ( !update.product.validForEvaluation( update.product.outputMatches( *this ) ) ) {
    SLIC_ERROR( "Incompatible update destination." );
    return;
  }
  update.product.apply( *owned_vec_, 1.0, update.addend.scale );
}

ParVector& ParVector::operator+=( const MatVecProduct& product )
{
  if ( !product.validForEvaluation( product.outputMatches( *this ) ) ) {
    SLIC_ERROR( "Incompatible product destination." );
    return *this;
  }
  product.apply( *owned_vec_, 1.0, 1.0 );
  return *this;
}

ParVector& ParVector::operator-=( const MatVecProduct& product )
{
  if ( !product.validForEvaluation( product.outputMatches( *this ) ) ) {
    SLIC_ERROR( "Incompatible product destination." );
    return *this;
  }
  product.apply( *owned_vec_, -1.0, 1.0 );
  return *this;
}

ParVector operator+( const MatVecProduct& lhs, const MatVecProduct& rhs )
{
  auto result = lhs.eval();
  result += rhs;
  return result;
}

ParVector operator-( const MatVecProduct& lhs, const MatVecProduct& rhs )
{
  auto result = lhs.eval();
  result -= rhs;
  return result;
}

ParVector operator+( const MatVecProduct& lhs, ConstParVectorView rhs )
{
  auto result = rhs.cloneTo( rhs.memorySpace() );
  result += lhs;
  return result;
}

ParVector operator+( ConstParVectorView lhs, const MatVecProduct& rhs ) { return rhs + lhs; }

ParVector operator-( ConstParVectorView lhs, const MatVecProduct& rhs )
{
  auto result = lhs.cloneTo( lhs.memorySpace() );
  result -= rhs;
  return result;
}

ParVector operator-( const MatVecProduct& lhs, ConstParVectorView rhs ) { return lhs.eval() - rhs; }

ParSparseMat ConstParSparseMatView::add( RealT alpha, const ConstParSparseMatView& lhs, RealT beta,
                                         const ConstParSparseMatView& rhs )
{
  detail::requireHypre(
      lhs.checkCollectiveOperands( lhs.hasMatchingMemorySpace( rhs ) && lhs.rowPartition() == rhs.rowPartition() &&
                                   lhs.columnPartition() == rhs.columnPartition() ),
      "Matrix addition requires matching memory spaces and row and column partitions." );
  return ParSparseMat( lhs.memory_space_, createOwnedHypreParMatrix( lhs.memory_space_, [&]() {
                         return mfem::Add( alpha, *lhs.mat_, beta, *rhs.mat_ );
                       } ) );
}

void detail::HypreMatrixDeleter::operator()( mfem::HypreParMatrix* object ) const noexcept
{
  if ( object ) {
    auto* raw = static_cast<hypre_ParCSRMatrix*>( *object );
    if ( raw ) {
      HypreMemory::ScopedActivation policy( hypre_ParCSRMatrixMemoryLocation( raw ) );
      delete object;
    } else {
      delete object;
    }
  }
}

ParSparseMat::ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat )
    : ParSparseMat( HypreMatrixHandle( mat.release() ) )
{
}

ParSparseMat::ParSparseMat( HypreMatrixHandle mat )
    : memory_space_( memorySpaceOf( RequireMatrix( mat.get() ) ) ), owned_mat_( std::move( mat ) )
{
  detail::HypreMemory::ScopedActivation policy( memory_space_ );
  auto* matrix = static_cast<hypre_ParCSRMatrix*>( *owned_mat_ );
  // MFEM flags 1 and 2 own only part of a CSR block. Negative flags delegate ownership to HYPRE.
  auto incomplete = []( signed char owner, hypre_CSRMatrix* block ) {
    if ( !block || !hypre_CSRMatrixNumRows( block ) ) {
      return false;
    }
    return owner == 0 || owner == 1 || owner == 2 ||
           ( owner < 0 && !hypre_CSRMatrixOwnsData( block ) && hypre_CSRMatrixNumNonzeros( block ) > 0 );
  };
  auto* offd = hypre_ParCSRMatrixOffd( matrix );
  detail::requireHypre(
      hypre_ParCSRMatrixOwnsData( matrix ) && !incomplete( owned_mat_->OwnsDiag(), hypre_ParCSRMatrixDiag( matrix ) ) &&
          !( offd && hypre_CSRMatrixNumNonzeros( offd ) > 0 && incomplete( owned_mat_->OwnsOffd(), offd ) ) &&
          !( offd && hypre_CSRMatrixNumCols( offd ) > 0 && owned_mat_->OwnsColMap() == 0 ),
      "Use a matrix view when MFEM does not own all sparse matrix storage." );
  owned_mat_->CopyRowStarts();
  owned_mat_->CopyColStarts();
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, HypreMatrixHandle mat )
    : memory_space_( memory_space ), owned_mat_( std::move( mat ) )
{
  view().asConst().validateMemorySpace();
}

bool ParSparseMat::validCSR( MPI_Comm comm, HYPRE_BigInt global_rows, HYPRE_BigInt global_cols, HostCSRView csr,
                             const HYPRE_BigInt* row_starts, const HYPRE_BigInt* col_starts )
{
  if ( !row_starts || !col_starts || global_rows < 0 || global_cols < 0 || csr.offsets.empty() ||
       csr.columns.size() != csr.values.size() ) {
    return false;
  }
  int rank = 0;
  if ( !HYPRE_AssumedPartitionCheck() ) {
    MPI_Comm_rank( comm, &rank );
  }
  if ( !validLocalInterval( row_starts[rank], row_starts[rank + 1], global_rows ) ||
       !validLocalInterval( col_starts[rank], col_starts[rank + 1], global_cols ) ||
       row_starts[rank + 1] - row_starts[rank] != csr.offsets.size() - 1 || csr.offsets[0] != 0 ||
       csr.offsets[csr.offsets.size() - 1] != csr.values.size() ) {
    return false;
  }
  for ( IndexT i = 1; i < csr.offsets.size(); ++i ) {
    if ( csr.offsets[i] < csr.offsets[i - 1] ) {
      return false;
    }
  }
  for ( auto column : csr.columns ) {
    if ( column < 0 || column >= global_cols ) {
      return false;
    }
  }
  return true;
}

ParSparseMat ParSparseMat::fromCSR( MemorySpace space, MPI_Comm comm, HYPRE_BigInt global_rows,
                                    HYPRE_BigInt global_cols, HostCSRView csr, const HYPRE_BigInt* row_starts,
                                    const HYPRE_BigInt* col_starts )
{
  detail::requireHypre( comm != MPI_COMM_NULL, "CSR matrix construction requires a valid MPI communicator." );
  // MFEM constructs the matrix collectively. If one rank rejects its input, its peers must also skip construction.
  int all_inputs_valid = detail::HypreMemory::supported( space ) && detail::HypreMemory::hasMfemBackend( space ) &&
                         validCSR( comm, global_rows, global_cols, csr, row_starts, col_starts );
#ifdef TRIBOL_DEBUG
  int rank, ranks;
  MPI_Comm_rank( comm, &rank );
  MPI_Comm_size( comm, &ranks );
  const int partition_index = HYPRE_AssumedPartitionCheck() ? 0 : rank;
  HYPRE_BigInt ends[2] = {};
  if ( all_inputs_valid ) {
    ends[0] = row_starts[partition_index + 1];
    ends[1] = col_starts[partition_index + 1];
  }

  // Even a rank with invalid input must take part so its neighbors can reach the allreduce.
  // Rank zero receives from MPI_PROC_NULL, leaving its expected row and column starts at zero.
  const int previous = rank == 0 ? MPI_PROC_NULL : rank - 1;
  const int next = rank == ranks - 1 ? MPI_PROC_NULL : rank + 1;
  constexpr int partition_tag = 29137;
  HYPRE_BigInt expected_starts[2] = {};
  MPI_Sendrecv( ends, 2, HYPRE_MPI_BIG_INT, next, partition_tag, expected_starts, 2, HYPRE_MPI_BIG_INT, previous,
                partition_tag, comm, MPI_STATUS_IGNORE );
  all_inputs_valid = all_inputs_valid && row_starts[partition_index] == expected_starts[0] &&
                     col_starts[partition_index] == expected_starts[1] &&
                     ( rank != ranks - 1 || ( ends[0] == global_rows && ends[1] == global_cols ) );
#endif
  MPI_Allreduce( MPI_IN_PLACE, &all_inputs_valid, 1, MPI_INT, MPI_LAND, comm );
  detail::requireHypre(
      all_inputs_valid != 0,
      "At least one rank has invalid CSR data or partitions, unsupported storage, or a missing MFEM backend." );
  return ParSparseMat( space, comm, csr.offsets.size() - 1, global_rows, global_cols, csr.offsets.data(),
                       csr.columns.data(), csr.values.data(), row_starts, col_starts );
}

ParSparseMat ParSparseMat::fromLocalBlock( MemorySpace space, MPI_Comm comm, HYPRE_BigInt global_rows,
                                           HYPRE_BigInt global_cols, HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts,
                                           mfem::SparseMatrix&& block )
{
  detail::requireHypre( comm != MPI_COMM_NULL, "Local block construction requires a valid MPI communicator." );
  int rank = 0;
  if ( !HYPRE_AssumedPartitionCheck() ) {
    MPI_Comm_rank( comm, &rank );
  }
  int valid = detail::HypreMemory::supported( space ) && detail::HypreMemory::hasMfemBackend( space ) && row_starts &&
              col_starts && block.Finalized() && block.OwnsGraph() && block.OwnsData() &&
              validLocalInterval( row_starts[rank], row_starts[rank + 1], global_rows ) &&
              validLocalInterval( col_starts[rank], col_starts[rank + 1], global_cols ) &&
              row_starts[rank + 1] - row_starts[rank] == block.Height() &&
              col_starts[rank + 1] - col_starts[rank] == block.Width();
#ifdef TRIBOL_DEBUG
  MPI_Allreduce( MPI_IN_PLACE, &valid, 1, MPI_INT, MPI_LAND, comm );
#endif
  detail::requireHypre( valid, "Expected supported storage and a finalized, owned block matching its partitions." );
  return ParSparseMat( space, comm, global_rows, global_cols, row_starts, col_starts, std::move( block ) );
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, MPI_Comm comm, int local_num_rows, HYPRE_BigInt global_num_rows,
                            HYPRE_BigInt global_num_cols, const int* row_offsets, const HYPRE_BigInt* column_indices,
                            const RealT* values, const HYPRE_BigInt* row_starts, const HYPRE_BigInt* col_starts )
    : memory_space_( MemorySpace::Host )
{
  owned_mat_ = ConstParSparseMatView::createOwnedHypreParMatrix( MemorySpace::Host, comm, local_num_rows,
                                                                 global_num_rows, global_num_cols, row_offsets,
                                                                 column_indices, values, row_starts, col_starts );

  moveToMemorySpace( memory_space );
}

ParSparseMat::ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_num_rows,
                            HYPRE_BigInt global_num_cols, HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts,
                            mfem::SparseMatrix&& diagonal_block )
    : memory_space_( MemorySpace::Host )
{
  {
    detail::HypreMemory::ScopedActivation policy( MemorySpace::Host );
    diagonal_block.HostReadI();
    diagonal_block.HostReadJ();
    diagonal_block.HostReadData();
    owned_mat_.reset(
        new mfem::HypreParMatrix( comm, global_num_rows, global_num_cols, row_starts, col_starts, &diagonal_block ) );
    mfem::HypreStealOwnership( *owned_mat_, diagonal_block );
    owned_mat_->CopyRowStarts();
    owned_mat_->CopyColStarts();
    ConstParSparseMatView::normalizeHostMatrixOwnership( owned_mat_.get(), true );
  }
  moveToMemorySpace( memory_space );
}

void ParSparseMat::moveToMemorySpace( MemorySpace memory_space )
{
  if ( memory_space_ != memory_space ) {
    *this = cloneTo( memory_space );
  }
}

HypreMatrixHandle ConstParSparseMatView::copyToMfem() const { return cloneTo( activeHypreMemorySpace() ).intoMfem(); }

HypreMatrixHandle ParSparseMat::intoMfem() && { return std::move( *this ).intoMfem( activeHypreMemorySpace() ); }

HypreMatrixHandle ParSparseMat::intoMfem( MemorySpace destination ) &&
{
  if ( !detail::HypreMemory::supported( destination ) ) {
    SLIC_ERROR( "Unsupported destination memory space." );
    return {};
  }
  if ( owned_mat_ && destination != memory_space_ ) {
    *this = cloneTo( destination );
  }

  if ( owned_mat_ ) {
    detail::HypreMemory::ScopedActivation policy( destination );
    owned_mat_->HypreRead();
  }
  return std::move( owned_mat_ );
}

ParSparseMat& ParSparseMat::operator+=( MatrixAction other ) { return *this = *this + other; }
ParSparseMat& ParSparseMat::operator-=( MatrixAction other ) { return *this = *this - other; }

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
  return fromLocalBlock( memory_space, comm, global_size, global_size, owned_row_starts.GetData(),
                         owned_row_starts.GetData(), std::move( diagonal_block ) );
}

ParSparseMat ParSparseMat::diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                           HYPRE_BigInt* row_starts, RealT diagonal_value,
                                           const mfem::Array<int>& ordered_rows, bool skip_rows )
{
  int num_ranks;
  MPI_Comm_size( comm, &num_ranks );
  const int row_starts_size = HYPRE_AssumedPartitionCheck() ? 2 : num_ranks + 1;
  mfem::Array<HYPRE_BigInt> row_starts_view( row_starts, row_starts_size );
  return diagonalMatrix( memory_space, comm, global_size, row_starts_view, diagonal_value, ordered_rows, skip_rows );
}

ParSparseMat ParSparseMat::diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                           HYPRE_BigInt* row_starts, const mfem::Vector& diagonal_values )
{
  const int local_num_rows = diagonal_values.Size();
  constexpr int entries_per_row = 1;
  mfem::SparseMatrix diagonal_block( local_num_rows, local_num_rows, entries_per_row );
  auto* column_indices = diagonal_block.HostWriteJ();
  auto* values = diagonal_block.HostWriteData();
  const auto* host_values = diagonal_values.HostRead();
  for ( int row = 0; row < local_num_rows; ++row ) {
    column_indices[row] = row;
    values[row] = host_values[row];
  }
  return fromLocalBlock( memory_space, comm, global_size, global_size, row_starts, row_starts,
                         std::move( diagonal_block ) );
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared
