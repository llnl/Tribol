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
#include "shared/math/HyprePolicy.hpp"
#include "shared/math/ParVector.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

class ParSparseMat;

/**
 * @brief Non-owning parallel sparse-matrix access using its detected residency and selected execution mode.
 *
 * Borrowing never moves matrix data. Algebra validates both operands and never migrates either one implicitly.
 */
class ParSparseMatView {
 public:
  /**
   * @brief Wrap an MFEM parallel matrix using the canonical policy for its current residency.
   * @param matrix Matrix to borrow without moving its data.
   */
  explicit ParSparseMatView( mfem::HypreParMatrix& matrix );

  /**
   * @brief Wrap an MFEM parallel matrix with a caller-selected execution mode.
   *
   * The matrix's current HYPRE memory location determines the policy memory space. The constructor rejects an
   * execution mode that is incompatible with that location.
   *
   * @param matrix Matrix to borrow without moving its data.
   * @param execution_mode Execution mode for wrapper-controlled operations.
   */
  ParSparseMatView( mfem::HypreParMatrix& matrix, ExecutionMode execution_mode );

  /** @brief Preserve borrowed matrix ownership when the view is destroyed. */
  virtual ~ParSparseMatView() = default;

  /**
   * @brief Access the MFEM matrix for interoperability code.
   *
   * This escape hatch does not activate policy() and does not make raw numerical operations safe. If external code
   * changes matrix residency, the next wrapper operation reports the stale policy before accessing numerical data.
   * @return Mutable access to the borrowed MFEM matrix.
   */
  mfem::HypreParMatrix& get() { return *mat_; }
  /** @copydoc get() */
  const mfem::HypreParMatrix& get() const { return *mat_; }
  /** @copydoc get() */
  mfem::HypreParMatrix* operator->() { return mat_; }
  /** @copydoc get() */
  const mfem::HypreParMatrix* operator->() const { return mat_; }
  /** @return Number of locally owned matrix rows. */
  int height() const { return mat_->Height(); }
  /** @return Number of locally stored matrix columns. */
  int width() const { return mat_->Width(); }

  /** @return Policy required for storage and operations on the wrapped matrix. */
  const HyprePolicy& policy() const { return policy_; }
  /** @return Concrete memory space of the wrapped matrix. */
  MemorySpace memorySpace() const { return policy_.memorySpace(); }
  /** @return Concrete execution mode for matrix operations. */
  ExecutionMode executionMode() const { return policy_.executionMode(); }

  /**
   * @param lhs First matrix.
   * @param rhs Second matrix with the same policy.
   * @return Sum of lhs and rhs.
   */
  friend ParSparseMat operator+( const ParSparseMatView& lhs, const ParSparseMatView& rhs );
  /**
   * @param lhs First matrix.
   * @param rhs Second matrix with the same policy.
   * @return Difference of lhs and rhs.
   */
  friend ParSparseMat operator-( const ParSparseMatView& lhs, const ParSparseMatView& rhs );
  /**
   * @brief Scale every matrix entry.
   * @param scalar Scale factor.
   * @return Owned matrix with this view's policy.
   */
  ParSparseMat operator*( RealT scalar ) const;
  /**
   * @param lhs Left matrix.
   * @param rhs Right matrix with the same policy.
   * @return Matrix product lhs * rhs.
   */
  friend ParSparseMat operator*( const ParSparseMatView& lhs, const ParSparseMatView& rhs );
  /**
   * @param vector Right vector with the same policy.
   * @return Matrix-vector product.
   */
  ParVector operator*( const ParVectorView& vector ) const;
  /**
   * @param vector Left vector with the same policy as mat.
   * @param mat Matrix applied through its transpose.
   * @return Transposed matrix-vector product.
   */
  friend ParVector operator*( const ParVectorView& vector, const ParSparseMatView& mat );
  /**
   * @param scalar Scale factor.
   * @param mat Matrix to scale.
   * @return Owned scaled matrix with mat's policy.
   */
  friend ParSparseMat operator*( RealT scalar, const ParSparseMatView& mat );

  /** @return Owned transpose with this view's policy. */
  ParSparseMat transpose() const;
  /** @return Product of the matrix transpose and the matrix. */
  ParSparseMat square() const;
  /**
   * @brief Deep-copy this matrix to another HYPRE policy.
   *
   * The result has independent ownership even when policy matches this matrix, so matching policies still require a
   * data copy.
   * @param policy Destination storage and execution policy.
   * @return Independently owned matrix using policy.
   */
  ParSparseMat cloneTo( HyprePolicy policy ) const;

  /**
   * @brief Identify the policy of an existing MFEM HYPRE matrix without moving its data.
   * @param matrix Matrix whose concrete HYPRE memory location is already established.
   * @return Canonical policy matching matrix's actual storage. Host storage maps to Host/Sequential because HYPRE does
   * not record a Tribol host execution mode.
   */
  static HyprePolicy policyOf( const mfem::HypreParMatrix& matrix );

  /**
   * @brief Apply the matrix to MFEM vectors under this matrix's policy.
   * @param input Input vector readable in this matrix's memory space.
   * @param output Output vector writable in this matrix's memory space.
   */
  void mult( const mfem::Vector& input, mfem::Vector& output ) const;
  /**
   * @brief Apply the matrix transpose to MFEM vectors under this matrix's policy.
   * @param input Input vector readable in this matrix's memory space.
   * @param output Output vector writable in this matrix's memory space.
   */
  void multTranspose( const mfem::Vector& input, mfem::Vector& output ) const;
  /**
   * @brief Form the Galerkin product with this matrix and a prolongation matrix.
   * @param prolongation Prolongation matrix with this view's policy.
   * @return Product prolongation^T * this * prolongation.
   */
  ParSparseMat rap( const ParSparseMatView& prolongation ) const;
  /**
   * @brief Form a Galerkin product.
   * @param matrix Middle matrix.
   * @param prolongation Prolongation matrix with the same policy.
   * @return Product prolongation^T * matrix * prolongation.
   */
  static ParSparseMat rap( const ParSparseMatView& matrix, const ParSparseMatView& prolongation );
  /**
   * @brief Form a product with explicit left and right transfer matrices.
   * @param restriction_transpose Left transfer matrix.
   * @param matrix Middle matrix with the same policy.
   * @param prolongation Right transfer matrix with the same policy.
   * @return Product restriction_transpose^T * matrix * prolongation.
   */
  static ParSparseMat rap( const ParSparseMatView& restriction_transpose, const ParSparseMatView& matrix,
                           const ParSparseMatView& prolongation );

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

 protected:
  /**
   * @brief Read the actual memory location stored in a HYPRE matrix.
   * @param mat Matrix to inspect.
   * @return HYPRE host, device, or undefined memory location.
   */
  static HYPRE_MemoryLocation getMemoryLocation( const mfem::HypreParMatrix* mat );
  /** @brief Report an error when the matrix's actual memory location differs from policy_. */
  void validatePolicy() const;
  /**
   * @brief Validate both matrices and require identical policies.
   * @param other Second matrix in an algebra operation.
   */
  void validateMatchingPolicy( const ParSparseMatView& other ) const;
  /**
   * @brief Validate a matrix and vector and require identical policies.
   * @param vector Vector in a matrix-vector operation.
   */
  void validateMatchingPolicy( const ParVectorView& vector ) const;

  /**
   * @brief Form a weighted sum under the common operand policy.
   * @param alpha Weight applied to lhs.
   * @param lhs First matrix.
   * @param beta Weight applied to rhs.
   * @param rhs Second matrix with the same policy.
   * @return Owned weighted sum.
   */
  static ParSparseMat add( RealT alpha, const ParSparseMatView& lhs, RealT beta, const ParSparseMatView& rhs );
  /**
   * @brief Give MFEM consistent ownership of host arrays returned by HYPRE.
   * @param mat Host matrix to normalize.
   */
  static void normalizeHostMatrixOwnership( mfem::HypreParMatrix* mat );

  /**
   * @brief Invoke one operation while policy controls HYPRE's process-wide settings.
   * @tparam Function Callable type.
   * @param policy Storage and execution choices for the operation.
   * @param function Callable to invoke.
   * @return Callable result when Function is non-void.
   */
  template <typename Function>
  static auto invokeHypreMethod( const HyprePolicy& policy, Function&& function )
  {
    HyprePolicy::ScopedActivation scoped_policy( policy );
    if constexpr ( std::is_same_v<decltype( function() ), void> ) {
      function();
    } else {
      auto result = function();
      if constexpr ( std::is_same_v<decltype( result ), mfem::HypreParMatrix*> ) {
        if ( result != nullptr ) {
          result->CopyRowStarts();
          result->CopyColStarts();
          if ( policy.memorySpace() == MemorySpace::Host ) {
            normalizeHostMatrixOwnership( result );
          }
        }
      }
      return result;
    }
  }

  /**
   * @brief Create a matrix with a callable under one policy.
   * @tparam Function Callable type.
   * @param policy Storage and execution choices for construction.
   * @param function Callable returning an MFEM matrix pointer.
   * @return Owned raw matrix pointer returned by function.
   */
  template <typename Function, std::enable_if_t<std::is_invocable_v<Function>, int> = 0>
  static auto createHypreParMatrix( const HyprePolicy& policy, Function&& function )
  {
    return invokeHypreMethod( policy, std::forward<Function>( function ) );
  }

  /**
   * @brief Forward constructor arguments to an MFEM matrix under one policy.
   * @tparam Args MFEM constructor argument types.
   * @param policy Storage and execution choices for construction.
   * @param args MFEM constructor arguments.
   * @return Owned raw matrix pointer.
   */
  template <typename... Args>
  static mfem::HypreParMatrix* createHypreParMatrix( const HyprePolicy& policy, Args&&... args )
  {
    return invokeHypreMethod( policy, [&]() { return new mfem::HypreParMatrix( std::forward<Args>( args )... ); } );
  }

  /// Borrowed matrix used for all view operations.
  mfem::HypreParMatrix* mat_;
  /// Required storage and execution choices for mat_.
  HyprePolicy policy_;

 private:
  /**
   * @brief Build wrapper-owned objects with an already established policy.
   * @param mat Matrix to wrap, or null while an owning wrapper constructs its matrix.
   * @param policy Policy selected by the owning wrapper.
   */
  ParSparseMatView( mfem::HypreParMatrix* mat, HyprePolicy policy );

  friend class ParSparseMat;
};

/**
 * @brief Owning parallel sparse matrix with an explicit HYPRE policy.
 *
 * HyprePolicy controls numerical matrix data. Row and column partition arrays are copied into host-owned storage so
 * temporary MFEM finite-element spaces cannot invalidate an owned matrix.
 */
class ParSparseMat : public ParSparseMatView {
 public:
  /** @brief Destroy the owned matrix under its actual HYPRE memory location. */
  ~ParSparseMat() override;

  /**
   * @brief Take ownership of an MFEM matrix using the canonical policy for its current residency.
   * @param mat Matrix whose ownership is transferred.
   */
  explicit ParSparseMat( mfem::HypreParMatrix* mat );

  /**
   * @brief Take ownership of an MFEM matrix with a caller-selected execution mode.
   * @param mat Matrix whose ownership is transferred.
   * @param execution_mode Execution mode for wrapper-controlled operations.
   */
  ParSparseMat( mfem::HypreParMatrix* mat, ExecutionMode execution_mode );

  /** @copydoc ParSparseMat(mfem::HypreParMatrix*) */
  explicit ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat );

  /** @copydoc ParSparseMat(mfem::HypreParMatrix*,ExecutionMode) */
  ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat, ExecutionMode execution_mode );

  /**
   * @brief Build from host CSR arrays, then move the owned matrix to policy when needed.
   * @param policy Destination policy.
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
  ParSparseMat( HyprePolicy policy, MPI_Comm comm, HYPRE_Int local_num_rows, HYPRE_BigInt global_num_rows,
                HYPRE_BigInt global_num_cols, HYPRE_Int* row_offsets, HYPRE_BigInt* column_indices, RealT* values,
                HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts );

  /**
   * @brief Build a square matrix from an MFEM host sparse diagonal block.
   * @param policy Destination policy.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning.
   * @param diagonal_block On-rank sparse block whose CSR ownership is transferred.
   */
  ParSparseMat( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size, HYPRE_BigInt* row_starts,
                mfem::SparseMatrix&& diagonal_block );

  /**
   * @brief Build a rectangular matrix from an MFEM host sparse diagonal block.
   * @param policy Destination policy.
   * @param comm MPI communicator.
   * @param global_num_rows Global row count.
   * @param global_num_cols Global column count.
   * @param row_starts Global row partitioning.
   * @param col_starts Global column partitioning.
   * @param diagonal_block On-rank sparse block whose CSR ownership is transferred.
   */
  ParSparseMat( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_num_rows, HYPRE_BigInt global_num_cols,
                HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts, mfem::SparseMatrix&& diagonal_block );

  /**
   * @brief Move ownership and policy from another matrix.
   * @param other Matrix to move from.
   */
  ParSparseMat( ParSparseMat&& other ) noexcept;

  /**
   * @brief Replace this matrix with another matrix's ownership and policy.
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
   * @param other Matrix with the same policy.
   * @return This matrix after addition.
   */
  ParSparseMat& operator+=( const ParSparseMatView& other );
  /**
   * @param other Matrix with the same policy.
   * @return This matrix after subtraction.
   */
  ParSparseMat& operator-=( const ParSparseMatView& other );
  /**
   * @param other Right matrix with the same policy.
   * @return This matrix after multiplication.
   */
  ParSparseMat& operator*=( const ParSparseMatView& other );

  /**
   * @brief Build a distributed diagonal matrix from one value and selected local rows.
   * @param policy Destination storage and execution policy.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_value Value assigned to selected rows.
   * @param ordered_rows Selected local rows, or empty for every row.
   * @param skip_rows When true, selected rows are skipped instead of retained.
   * @return Owned diagonal matrix using policy.
   */
  static ParSparseMat diagonalMatrix( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size,
                                      const mfem::Array<HYPRE_BigInt>& row_starts, RealT diagonal_value,
                                      const mfem::Array<int>& ordered_rows = mfem::Array<int>(),
                                      bool skip_rows = true );
  /**
   * @brief Build a distributed diagonal matrix from one value and selected local rows.
   * @param policy Destination storage and execution policy.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_value Value assigned to selected rows.
   * @param ordered_rows Selected local rows, or empty for every row.
   * @param skip_rows When true, selected rows are skipped instead of retained.
   * @return Owned diagonal matrix using policy.
   */
  static ParSparseMat diagonalMatrix( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size,
                                      HYPRE_BigInt* row_starts, RealT diagonal_value,
                                      const mfem::Array<int>& ordered_rows = mfem::Array<int>(),
                                      bool skip_rows = true );
  /**
   * @brief Build a distributed diagonal matrix from local vector values.
   * @param policy Destination storage and execution policy.
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_values Local diagonal values staged from host memory.
   * @return Owned diagonal matrix using policy.
   */
  static ParSparseMat diagonalMatrix( HyprePolicy policy, MPI_Comm comm, HYPRE_BigInt global_size,
                                      HYPRE_BigInt* row_starts, const mfem::Vector& diagonal_values );

 private:
  /** @brief Take ownership of an internally created matrix whose full policy is already known. */
  ParSparseMat( HyprePolicy policy, mfem::HypreParMatrix* mat );

  /** @copydoc ParSparseMat(HyprePolicy,mfem::HypreParMatrix*) */
  ParSparseMat( HyprePolicy policy, std::unique_ptr<mfem::HypreParMatrix> mat );

  friend class ParSparseMatView;

  /**
   * @brief Transfer the owned matrix from its host staging policy to policy.
   * @param policy Destination policy.
   */
  void moveToPolicy( HyprePolicy policy );

  /// Owning storage for the wrapped parallel matrix.
  std::unique_ptr<mfem::HypreParMatrix> owned_mat_;
};

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_PARSPARSEMAT_HPP_
