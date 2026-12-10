// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_MATH_PARSPARSEMAT_HPP_
#define SRC_SHARED_MATH_PARSPARSEMAT_HPP_

#include "shared/config.hpp"

#include <memory>
#include <type_traits>
#include <utility>

#include "mfem.hpp"

#include "shared/common/BasicTypes.hpp"
#include "shared/math/detail/HypreMemory.hpp"
#include "shared/math/ParVector.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

class ParSparseMat;
class ParSparseMatView;

/**
 * @brief Immutable, non-owning parallel sparse-matrix access using its detected memory space.
 *
 * Borrowing never moves matrix data. Algebra validates both operands and never migrates either one implicitly.
 */
class ConstParSparseMatView {
 public:
  /**
   * @brief Wrap an immutable MFEM parallel matrix using its current residency.
   * @param matrix Matrix to borrow without moving its data.
   */
  explicit ConstParSparseMatView( const mfem::HypreParMatrix& matrix );

  /** @brief Preserve borrowed matrix ownership when the view is destroyed. */
  virtual ~ConstParSparseMatView() = default;

  /**
   * @brief Access the wrapped MFEM matrix directly.
   *
   * This accessor does not configure HYPRE's active memory space. Operations that access matrix entries must use
   * memorySpace(), and the matrix must remain in that memory space while this view is in use.
   * @return Read-only access to the borrowed MFEM matrix.
   */
  const mfem::HypreParMatrix& get() const { return *mat_; }
  /** @copydoc get() */
  const mfem::HypreParMatrix* operator->() const { return mat_; }
  /** @return Number of locally owned matrix rows. */
  int height() const { return mat_->Height(); }
  /** @return Number of locally stored matrix columns. */
  int width() const { return mat_->Width(); }

  /** @return Concrete memory space of the wrapped matrix. */
  MemorySpace memorySpace() const { return memory_space_; }

  /**
   * @param lhs First matrix.
   * @param rhs Second matrix in the same memory space.
   * @return Sum of lhs and rhs.
   */
  friend ParSparseMat operator+( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  /**
   * @param lhs First matrix.
   * @param rhs Second matrix in the same memory space.
   * @return Difference of lhs and rhs.
   */
  friend ParSparseMat operator-( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  /**
   * @brief Scale every matrix entry.
   * @param scalar Scale factor.
   * @return Owned matrix in this view's memory space.
   */
  ParSparseMat operator*( RealT scalar ) const;
  /**
   * @param lhs Left matrix.
   * @param rhs Right matrix in the same memory space.
   * @return Matrix product lhs * rhs.
   */
  friend ParSparseMat operator*( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  /**
   * @param vector Right vector in the same memory space.
   * @return Matrix-vector product.
   */
  ParVector operator*( const ConstParVectorView& vector ) const;
  /**
   * @param vector Left vector in the same memory space as mat.
   * @param mat Matrix applied through its transpose.
   * @return Transposed matrix-vector product.
   */
  friend ParVector operator*( const ConstParVectorView& vector, const ConstParSparseMatView& mat );
  /**
   * @param scalar Scale factor.
   * @param mat Matrix to scale.
   * @return Owned scaled matrix with mat's policy.
   */
  friend ParSparseMat operator*( RealT scalar, const ConstParSparseMatView& mat );

  /** @return Owned transpose in this view's memory space. */
  ParSparseMat transpose() const;
  /** @return Product of the matrix transpose and the matrix. */
  ParSparseMat square() const;
  /**
   * @brief Deep-copy this matrix to another memory space.
   *
   * The result has independent ownership even when the destination matches this matrix, so matching memory spaces
   * still require a data copy. Device destinations are cloned directly into HYPRE device memory. Host destinations
   * normalize array ownership after cloning.
   * @param memory_space Destination memory space.
   * @return Independently owned matrix using memory_space.
   */
  ParSparseMat cloneTo( MemorySpace memory_space ) const;

  /**
   * @brief Identify the memory space of an existing MFEM HYPRE matrix without moving its data.
   * @param matrix Matrix whose concrete HYPRE memory location is already established.
   * @return Memory space matching the matrix's actual storage.
   */
  static MemorySpace memorySpaceOf( const mfem::HypreParMatrix& matrix );

  /**
   * @brief Apply the matrix to MFEM vectors in this matrix's memory space.
   * @param input Input vector readable in this matrix's memory space.
   * @param output Output vector writable in this matrix's memory space.
   */
  void mult( const mfem::Vector& input, mfem::Vector& output ) const;

  /**
   * @brief Compute the sum of the absolute values in each locally owned row.
   * @param row_sums Output vector with one entry per locally owned row, stored in this matrix's memory space.
   */
  void absRowSums( mfem::Vector& row_sums ) const;

  /**
   * @brief Extract the locally owned diagonal entries.
   * @param diagonal Output vector with one entry per locally owned row, stored in this matrix's memory space.
   */
  void diagonal( mfem::Vector& diagonal ) const;

  /**
   * @brief Apply the matrix transpose to MFEM vectors in this matrix's memory space.
   * @param input Input vector readable in this matrix's memory space.
   * @param output Output vector writable in this matrix's memory space.
   */
  void multTranspose( const mfem::Vector& input, mfem::Vector& output ) const;
  /**
   * @brief Form the Galerkin product with this matrix and a prolongation matrix.
   * @param prolongation Prolongation matrix in this view's memory space.
   * @return Product prolongation^T * this * prolongation.
   */
  ParSparseMat rap( const ConstParSparseMatView& prolongation ) const;
  /**
   * @brief Form a Galerkin product.
   * @param matrix Middle matrix.
   * @param prolongation Prolongation matrix in the same memory space.
   * @return Product prolongation^T * matrix * prolongation.
   */
  static ParSparseMat rap( const ConstParSparseMatView& matrix, const ConstParSparseMatView& prolongation );
  /**
   * @brief Form a product with explicit left and right transfer matrices.
   * @param restriction_transpose Left transfer matrix.
   * @param matrix Middle matrix in the same memory space.
   * @param prolongation Right transfer matrix in the same memory space.
   * @return Product restriction_transpose^T * matrix * prolongation.
   */
  static ParSparseMat rap( const ConstParSparseMatView& restriction_transpose, const ConstParSparseMatView& matrix,
                           const ConstParSparseMatView& prolongation );

  /**
   * @brief Form a Galerkin product whose middle operator is a diagonal vector.
   * @param diagonal Local diagonal values in the same memory space as prolongation.
   * @param prolongation Prolongation matrix whose rows match diagonal.
   * @return Product prolongation^T * diagonal * prolongation.
   */
  static ParSparseMat weightedRap( const ConstParVectorView& diagonal, const ConstParSparseMatView& prolongation );
  /**
   * @brief Form a weighted product with distinct left and right transfer matrices.
   * @param restriction_transpose Left transfer matrix whose rows match diagonal.
   * @param diagonal Local diagonal values in the same memory space as both matrices.
   * @param prolongation Right transfer matrix whose rows match diagonal.
   * @return Product restriction_transpose^T * diagonal * prolongation.
   */
  static ParSparseMat weightedRap( const ConstParSparseMatView& restriction_transpose,
                                   const ConstParVectorView& diagonal, const ConstParSparseMatView& prolongation );

 protected:
  /**
   * @brief Read the actual memory location stored in a HYPRE matrix.
   * @param mat Matrix to inspect.
   * @return HYPRE host, device, or undefined memory location.
   */
  static HYPRE_MemoryLocation getMemoryLocation( const mfem::HypreParMatrix* mat );
  /** @brief Report an error when the matrix's actual memory location differs from memory_space_. */
  void validateMemorySpace() const;
  /**
   * @brief Validate both matrices and require identical memory spaces.
   * @param other Second matrix in an algebra operation.
   */
  void validateMatchingMemorySpace( const ConstParSparseMatView& other ) const;
  /**
   * @brief Validate a matrix and vector and require identical memory spaces.
   * @param vector Vector in a matrix-vector operation.
   */
  void validateMatchingMemorySpace( const ConstParVectorView& vector ) const;

  /**
   * @brief Form a weighted sum in the common operand memory space.
   * @param alpha Weight applied to lhs.
   * @param lhs First matrix.
   * @param beta Weight applied to rhs.
   * @param rhs Second matrix in the same memory space.
   * @return Owned weighted sum.
   */
  static ParSparseMat add( RealT alpha, const ConstParSparseMatView& lhs, RealT beta,
                           const ConstParSparseMatView& rhs );
  /**
   * @brief Make a newly allocated host HYPRE algebra result safe for MFEM ownership.
   *
   * MFEM operations such as ParMult(), RAP(), and Add() can return a HypreParMatrix whose arrays have mixed ownership.
   * Numerical CSR arrays may be allocated and owned by HYPRE, partition arrays may be borrowed from an input matrix,
   * and the off-diagonal column map may use either HYPRE or MFEM ownership conventions.
   *
   * This function makes the result self-contained and assigns ownership according to the allocator that must release
   * each array:
   * - Row and column partition arrays are copied.
   * - Diagonal and off-diagonal CSR arrays remain HYPRE-owned.
   * - The off-diagonal column map is made MFEM-owned, copying it when necessary.
   * - Optional HYPRE row-nonzero metadata is removed.
   *
   * Normal algebra implementations should call createOwnedHypreParMatrix(), which invokes this function automatically
   * for host-resident matrix results.
   *
   * @par Example
   * @code
   * return ParSparseMat( MemorySpace::Host, createOwnedHypreParMatrix( MemorySpace::Host, [&]() {
   *                        return mfem::ParMult( lhs.mat_, rhs.mat_, true );
   *                      } ) );
   * @endcode
   *
   * @warning Use only for newly allocated, host-resident algebra results. Do not use it to take ownership of borrowed
   * input matrices or device-resident data.
   *
   * @param mat Newly allocated host-resident matrix returned by an MFEM/HYPRE algebra operation.
   */
  static void normalizeHostMatrixOwnership( mfem::HypreParMatrix* mat );

  /**
   * @brief Invoke one operation while its memory space controls HYPRE's process-wide settings.
   * @tparam Function Callable type.
   * @param memory_space Storage location for the operation.
   * @param function Callable to invoke.
   * @return Callable result when Function is non-void.
   */
  template <typename Function>
  static auto invokeWithHypreMemorySpace( MemorySpace memory_space, Function&& function )
  {
    detail::HypreMemory::ScopedActivation scoped_memory( memory_space );
    if constexpr ( std::is_same_v<decltype( function() ), void> ) {
      function();
    } else {
      return function();
    }
  }

  /**
   * @brief Create a self-contained MFEM matrix under one HYPRE memory space.
   *
   * Copies borrowed partition arrays and normalizes host array ownership before returning the matrix to its caller.
   *
   * @tparam Function Callable type.
   * @param memory_space Storage location for construction.
   * @param function Callable returning an MFEM matrix pointer.
   * @return Owned matrix returned by function.
   */
  template <typename Function, std::enable_if_t<std::is_invocable_v<Function>, int> = 0>
  static std::unique_ptr<mfem::HypreParMatrix> createOwnedHypreParMatrix( MemorySpace memory_space,
                                                                          Function&& function )
  {
    return invokeWithHypreMemorySpace( memory_space, [&]() {
      std::unique_ptr<mfem::HypreParMatrix> result( std::forward<Function>( function )() );
      if ( result ) {
        result->CopyRowStarts();
        result->CopyColStarts();
        if ( memory_space == MemorySpace::Host ) {
          normalizeHostMatrixOwnership( result.get() );
        }
      }
      return result;
    } );
  }

  /**
   * @brief Forward constructor arguments to an MFEM matrix in one memory space.
   * @tparam Args MFEM constructor argument types.
   * @param memory_space Storage location for construction.
   * @param args MFEM constructor arguments.
   * @return Owned matrix.
   */
  template <typename... Args>
  static std::unique_ptr<mfem::HypreParMatrix> createOwnedHypreParMatrix( MemorySpace memory_space, Args&&... args )
  {
    return createOwnedHypreParMatrix(
        memory_space, [&]() { return std::make_unique<mfem::HypreParMatrix>( std::forward<Args>( args )... ); } );
  }

  /// Borrowed matrix used for all view operations.
  const mfem::HypreParMatrix* mat_;
  /// Memory space containing the matrix's numerical data.
  MemorySpace memory_space_;

 private:
  /**
   * @brief Build wrapper-owned objects with an already established memory space.
   * @param mat Matrix to wrap, or null while an owning wrapper constructs its matrix.
   * @param memory_space Memory space selected by the owning wrapper.
   */
  ConstParSparseMatView( const mfem::HypreParMatrix* mat, MemorySpace memory_space );

  friend class ParSparseMatView;
  friend class ParSparseMat;
};

/** @brief Mutable, non-owning parallel sparse-matrix access. */
class ParSparseMatView : public ConstParSparseMatView {
 public:
  /**
   * @brief Wrap a mutable MFEM parallel matrix using its current residency.
   * @param matrix Matrix to borrow without moving its data.
   */
  explicit ParSparseMatView( mfem::HypreParMatrix& matrix );

  /** @return Mutable access to the borrowed MFEM matrix. */
  mfem::HypreParMatrix& get() { return *const_cast<mfem::HypreParMatrix*>( mat_ ); }
  /** @copydoc ConstParSparseMatView::get() */
  const mfem::HypreParMatrix& get() const { return *mat_; }
  /** @copydoc get() */
  mfem::HypreParMatrix* operator->() { return const_cast<mfem::HypreParMatrix*>( mat_ ); }
  /** @copydoc ConstParSparseMatView::get() */
  const mfem::HypreParMatrix* operator->() const { return mat_; }

  /**
   * @brief Eliminate local matrix rows in place.
   * @param rows Local row indices to eliminate.
   */
  void eliminateRows( const mfem::Array<int>& rows );
  /**
   * @brief Eliminate matching local rows and columns in place.
   * @param rows_cols Local row and column indices to eliminate.
   * @return Eliminated entries required to adjust a right-hand side.
   */
  ParSparseMat eliminateRowsCols( const mfem::Array<int>& rows_cols );
  /**
   * @brief Eliminate local matrix columns in place.
   * @param cols Local column indices to eliminate.
   * @return Eliminated entries required to adjust a right-hand side.
   */
  ParSparseMat eliminateCols( const mfem::Array<int>& cols );

 private:
  /** @brief Build an owning wrapper whose matrix residency is already known. */
  ParSparseMatView( mfem::HypreParMatrix* mat, MemorySpace memory_space );

  friend class ParSparseMat;
};

/**
 * @brief Owning parallel sparse matrix with explicit host or device CSR storage.
 *
 * MemorySpace selects where the CSR row offsets, column indices, and coefficients are stored. MPI row and column
 * partition arrays are copied into host-owned storage so their lifetime is independent of the MFEM finite-element
 * space used to construct the matrix.
 */
class ParSparseMat : public ParSparseMatView {
 public:
  /** @brief Destroy the owned matrix under its actual HYPRE memory location. */
  ~ParSparseMat() override;

  /**
   * @brief Take ownership of an MFEM matrix using its current residency.
   * @param mat Matrix whose ownership is transferred.
   */
  explicit ParSparseMat( mfem::HypreParMatrix* mat );

  /** @copydoc ParSparseMat(mfem::HypreParMatrix*) */
  explicit ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat );

  /**
   * @brief Build from host CSR arrays, then move the owned matrix when needed.
   * @param memory_space Destination memory space.
   * @param comm MPI communicator.
   * @param local_num_rows Number of rows owned by this rank.
   * @param global_num_rows Global row count.
   * @param global_num_cols Global column count.
   * @param row_offsets Local CSR row offsets.
   * @param column_indices Global CSR column indices.
   * @param values Local CSR values.
   * @param row_starts Global row partitioning.
   * @param col_starts Global column partitioning.
   */
  ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_Int local_num_rows, HYPRE_BigInt global_num_rows,
                HYPRE_BigInt global_num_cols, HYPRE_Int* row_offsets, HYPRE_BigInt* column_indices, RealT* values,
                HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts );

  /**
   * @brief Build a square matrix from an MFEM host sparse diagonal block.
   * @param memory_space Destination memory space.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning.
   * @param diagonal_block On-rank sparse block whose CSR ownership is transferred.
   */
  ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size, HYPRE_BigInt* row_starts,
                mfem::SparseMatrix&& diagonal_block );

  /**
   * @brief Build a rectangular matrix from an MFEM host sparse diagonal block.
   * @param memory_space Destination memory space.
   * @param comm MPI communicator.
   * @param global_num_rows Global row count.
   * @param global_num_cols Global column count.
   * @param row_starts Global row partitioning.
   * @param col_starts Global column partitioning.
   * @param diagonal_block On-rank sparse block whose CSR ownership is transferred.
   */
  ParSparseMat( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_num_rows, HYPRE_BigInt global_num_cols,
                HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts, mfem::SparseMatrix&& diagonal_block );

  /**
   * @brief Move ownership and residency from another matrix.
   * @param other Matrix to move from.
   */
  ParSparseMat( ParSparseMat&& other ) noexcept;

  /**
   * @brief Replace this matrix with another matrix's ownership and residency.
   * @param other Matrix to move from.
   * @return This matrix.
   */
  ParSparseMat& operator=( ParSparseMat&& other ) noexcept;

  /** @brief Owning parallel matrices cannot be copied implicitly. */
  ParSparseMat( const ParSparseMat& ) = delete;

  /** @brief Owning parallel matrices cannot be copy-assigned implicitly. */
  ParSparseMat& operator=( const ParSparseMat& ) = delete;

  /** @return Owned MFEM matrix pointer after transferring responsibility to the caller. */
  mfem::HypreParMatrix* release();
  /**
   * @param other Matrix in the same memory space.
   * @return This matrix after addition.
   */
  ParSparseMat& operator+=( const ConstParSparseMatView& other );
  /**
   * @param other Matrix in the same memory space.
   * @return This matrix after subtraction.
   */
  ParSparseMat& operator-=( const ConstParSparseMatView& other );
  /**
   * @param other Right matrix in the same memory space.
   * @return This matrix after multiplication.
   */
  ParSparseMat& operator*=( const ConstParSparseMatView& other );

  /**
   * @brief Build a distributed diagonal matrix from one value and selected local rows.
   * @param memory_space Destination memory space.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_value Value assigned to selected rows.
   * @param ordered_rows Selected local rows, or empty for every row.
   * @param skip_rows When true, selected rows are skipped instead of retained.
   * @return Owned diagonal matrix using memory_space.
   */
  static ParSparseMat diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                      const mfem::Array<HYPRE_BigInt>& row_starts, RealT diagonal_value,
                                      const mfem::Array<int>& ordered_rows = mfem::Array<int>(),
                                      bool skip_rows = true );
  /**
   * @brief Build a distributed diagonal matrix from one value and selected local rows.
   * @param memory_space Destination memory space.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_value Value assigned to selected rows.
   * @param ordered_rows Selected local rows, or empty for every row.
   * @param skip_rows When true, selected rows are skipped instead of retained.
   * @return Owned diagonal matrix using memory_space.
   */
  static ParSparseMat diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                      HYPRE_BigInt* row_starts, RealT diagonal_value,
                                      const mfem::Array<int>& ordered_rows = mfem::Array<int>(),
                                      bool skip_rows = true );
  /**
   * @brief Build a distributed diagonal matrix from local vector values.
   * @param memory_space Destination memory space.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_values Local diagonal values staged from host memory.
   * @return Owned diagonal matrix using memory_space.
   */
  static ParSparseMat diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                      HYPRE_BigInt* row_starts, const mfem::Vector& diagonal_values );

 private:
  /** @brief Take ownership of an internally created matrix whose residency is already known. */
  ParSparseMat( MemorySpace memory_space, mfem::HypreParMatrix* mat );

  /** @copydoc ParSparseMat(MemorySpace,mfem::HypreParMatrix*) */
  ParSparseMat( MemorySpace memory_space, std::unique_ptr<mfem::HypreParMatrix> mat );

  friend class ConstParSparseMatView;
  friend class ParSparseMatView;

  /**
   * @brief Transfer the owned matrix from host staging to its destination memory space.
   * @param memory_space Destination memory space.
   */
  void moveToMemorySpace( MemorySpace memory_space );

  /// Owning storage for the wrapped parallel matrix.
  std::unique_ptr<mfem::HypreParMatrix> owned_mat_;
};

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_PARSPARSEMAT_HPP_
