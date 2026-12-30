// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Distributed parallel sparse-matrix types, non-owning views, and lazy algebra wrapping `mfem::HypreParMatrix`.
 *
 * ### Ownership and views
 * `shared::ParSparseMat` is move-only and owns its HYPRE CSR matrix and numerical arrays. `shared::ParSparseMatView`
 * and `shared::ConstParSparseMatView` are lightweight, trivially copyable, rebindable views referencing an existing
 * `mfem::HypreParMatrix` without extending its lifetime. Finish all use of a view before destroying, releasing, or
 * replacing the underlying matrix (for example, views from Tribol MFEM getters expire on the next `update()`,
 * formulation replacement, or coupling-scheme destruction). Destroy all `ParSparseMat` owners before finalizing HYPRE
 * and MPI.
 *
 * ### Memory spaces and MFEM interoperability
 * Precondition violations report a SLIC error and throw `std::invalid_argument` if SLIC returns, unless the operation
 * explicitly documents a return.
 * `fromCSR()` checks input validity across ranks. Debug builds also check operand compatibility across ranks before
 * distributed matrix products, matrix sums, matrix-vector evaluation and column scaling.
 * Operands in every matrix and matrix-vector operation must share the same `shared::MemorySpace` (`Host`, `Device`, or
 * `Unified`), compatible MPI communicators, and matching partitions. For `y = A * x`, `x` uses the column partition
 * and `y` uses the row partition. Transposition exchanges these roles. Checks compare global sizes and each
 * rank's own interval without gathering every rank's partition. GPU-enabled HYPRE provides either `Device` or `Unified`
 * storage depending on its build configuration. Configure MFEM with the matching CUDA or HIP backend before
 * constructing or borrowing a `Device` or `Unified` matrix. Operations on `Unified` matrices default to GPU execution.
 * - `cloneTo(space)` creates an independent `ParSparseMat` copy (even when `space == memorySpace()`).
 * - `copyToMfem()` returns an independent `mfem::HypreParMatrix` copy in the caller's active HYPRE memory space, owned
 *   by a `HypreMatrixHandle` (`std::unique_ptr` with a custom deleter that ensures HYPRE data is deleted under its
 *   matching memory space).
 * - `intoMfem()` / `intoMfem(destination)` transfers ownership to a `HypreMatrixHandle`, copying only when the
 *   destination memory space differs. Activate the matching HYPRE policy before using the returned matrix.
 * - Adopting an `mfem::HypreParMatrix` into `ParSparseMat` requires MFEM/HYPRE to own the underlying CSR blocks and
 *   column map (and the HYPRE matrix handle, which MFEM does not expose publicly); use a view for externally owned
 *   matrices.
 *
 * ### Deferred vs. eager expressions (`auto` rules)
 * In the expressions below, `a` and `b` are `RealT` scalars; `x`, `y`, `z`, `d`, `l`, and `r` are parallel vectors or
 * views; and `A`, `B`, `P`, and `R` are parallel sparse matrices or views. A fixed set of proxy types defer evaluation
 * to avoid temporary matrices and vectors. Keep referenced operands alive and their layouts fixed until evaluation.
 * A deferred expression sees in-place changes to its inputs. Evaluate it before a contact update invalidates a view.
 * Assign a product to `ParVector` or `ParSparseMat`, or call its `.eval()` method for an independent snapshot.
 * - **Deferred**: `A * x`, `transpose(A)`, `a * A`, `diag(d)`, `diag(l) * A`, `A * diag(r)`, `diag(l) * A * diag(r)`,
 *   `transpose(R) * A`, and `a * A * x + b * y`.
 * - **Eager** (produce an owning result immediately): `A * B`, `A.transpose()`, `A + B`, `A - B`, `-A`, `A * a`,
 *   `A / a`, `rowSums(A)`, `diagonal(A)`, `A * x + B * z`, nested products such as `transpose(P) * (A * (P * x))`,
 *   and operations consuming temporary owners such as `(A * B) * x` or `rowSums(A + B)`.
 *
 * Vector assignment (`y = A * x`, `y = a * A * x + b * y`) reuses compatible storage and protects self-assignment
 * (`x = A * x`). Matrix scaling (`A = diag(l) * A`, `A *= diag(r)`) updates coefficients in place, whereas `A += B`,
 * `A -= B`, and `A *= B` can replace the underlying matrix—evaluate any deferred expressions referencing `A` first.
 *
 * ### Distributed layout checks
 * Products with distributed inputs and `evalTo(mfem::HypreParVector&)` validate partition, communicator and memory
 * space. A plain `mfem::Vector` reference selects the local interface even when the underlying object is distributed.
 * The caller supplies entries in partition order. We check only local sizes. Distinct MFEM input and output vectors
 * must have disjoint storage. All ranks must evaluate distributed products in the same order, including empty ranks.
 *
 * `diag(d)` references a named vector without allocating a sparse matrix. Left factors scale rows and right factors
 * scale columns. HYPRE exchanges remote column factors as needed. `rowSums(A)` includes off-rank columns.
 * `diagonal(A)` requires identical row and column partitions and returns zero for missing diagonal entries.
 *
 * @code
 * auto x = A.domainVector();
 * x.fill( 1.0 );
 *
 * // Deferred matvec and in-place accumulation.
 * shared::ParVector y = A * x;
 * y += 2.0 * transpose( B ) * z;
 * y = 0.5 * A * x + 2.0 * y;
 * ( A * localEntries( mfem_in ) ).evalTo( mfem_out );
 *
 * // Galerkin products, diagonal scaling, and CSR reductions.
 * shared::ParSparseMat K = transpose( P ) * A * P;
 * shared::ParSparseMat M = transpose( R ) * diag( d ) * P;
 * shared::ParSparseMat S = diag( l ) * A * diag( r );
 * A = diag( l ) * A;
 * auto sums = rowSums( A );
 * auto diag_entries = diagonal( A );
 *
 * // MFEM interoperability.
 * auto mfem_copy = K.copyToMfem();
 * @endcode
 */
#ifndef SRC_SHARED_MATH_PARSPARSEMAT_HPP_
#define SRC_SHARED_MATH_PARSPARSEMAT_HPP_

#include "shared/config.hpp"

#include <memory>
#include <optional>
#include <type_traits>
#include <utility>

#include "mfem.hpp"

#include "shared/common/BasicTypes.hpp"
#include "shared/math/detail/HypreMemory.hpp"
#include "shared/math/detail/HypreOwnership.hpp"
#include "shared/math/ParVector.hpp"

#ifdef TRIBOL_USE_MPI
#include <HYPRE_IJ_mv.h>
#endif

namespace shared {

#ifdef TRIBOL_USE_MPI

class MatVecProduct;
struct Diagonal;
struct DiagonalProduct;
struct MatrixAction;
struct MatrixProduct;
class ParSparseMat;
class ParSparseMatView;

/**
 * @brief Wrap an assembled HYPRE IJ matrix and initialize its cached global stored-entry count collectively.
 * @param matrix Assembled ParCSR IJ matrix. All ranks on its communicator must participate.
 * @return Owned MFEM wrapper borrowing the ParCSR object. Destroy the wrapper before changing the sparsity pattern
 * or destroying the IJ matrix. Import again after a structural change.
 */
HypreMatrixHandle borrowIJMatrix( HYPRE_IJMatrix matrix );

/// Local CSR entries with global column indices, copied during matrix construction.
struct HostCSRView {
  Array1DView<const int, MemorySpace::Host> offsets;           ///< Local row offsets.
  Array1DView<const HYPRE_BigInt, MemorySpace::Host> columns;  ///< Global column indices.
  Array1DView<const RealT, MemorySpace::Host> values;          ///< Local coefficients.
};

/**
 * @brief Immutable, non-owning parallel sparse-matrix access using its detected memory space.
 *
 * Creating a view never moves matrix data. Matrix and matrix-vector operations (addition, subtraction, multiplication,
 * and diagonal scaling) check that operands share the same memory space and never migrate data implicitly.
 */
class ConstParSparseMatView {
 public:
  /**
   * @brief Wrap an immutable MFEM parallel matrix using its current memory space.
   * @param matrix Matrix to reference without moving its data.
   */
  explicit ConstParSparseMatView( const mfem::HypreParMatrix& matrix );

  ConstParSparseMatView( const mfem::HypreParMatrix&& ) = delete;

  /** @return A vector with this matrix's column partition (matching the input `x` of `A * x`) in `memorySpace()`. */
  ParVector domainVector() const { return ParVector( memory_space_, *mat_, 0 ); }
  /** @return A vector with this matrix's row partition (matching the output `y` of `y = A * x`) in `memorySpace()`. */
  ParVector rangeVector() const { return ParVector( memory_space_, *mat_, 1 ); }

  /** @return Number of locally owned matrix rows. */
  int localHeight() const { return mat_->Height(); }
  /** @return Number of locally stored matrix columns. */
  int localWidth() const { return mat_->Width(); }
  /** @return Cached global number of stored entries. Reports an error if the producer has not initialized the count. */
  HYPRE_BigInt globalNonzeros() const;

  /** @return Memory space of the wrapped matrix (`Host`, `Device`, or `Unified`; never `Dynamic`). */
  MemorySpace memorySpace() const { return memory_space_; }

  /**
   * @param lhs First matrix.
   * @param rhs Second matrix in the same memory space.
   * @return Sum `lhs + rhs`.
   */
  friend ParSparseMat operator+( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  /**
   * @param lhs First matrix.
   * @param rhs Second matrix in the same memory space.
   * @return Difference `lhs - rhs`.
   */
  friend ParSparseMat operator-( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  /**
   * @brief Return a scaled copy of this matrix without modifying the original.
   * @param scalar Scale factor.
   * @return Newly allocated copy of this matrix scaled by @p scalar in this view's memory space.
   */
  ParSparseMat operator*( RealT scalar ) const;
  /**
   * @param lhs Left matrix.
   * @param rhs Right matrix in the same memory space.
   * @return Matrix product lhs * rhs.
   */
  friend ParSparseMat operator*( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  /**
   * @param matrix Input matrix.
   * @return Vector of row sums across both diagonal and off-rank columns.
   */
  friend ParVector rowSums( ConstParSparseMatView matrix );
  /**
   * @param matrix Input matrix with the same number of rows and columns on every MPI rank.
   * @return Vector of diagonal entries (zero where a diagonal entry is absent).
   */
  friend ParVector diagonal( ConstParSparseMatView matrix );
  /** @return Newly allocated transposed copy in this view's memory space, without modifying the original. */
  ParSparseMat transpose() const;
  /**
   * @brief Deep-copy this matrix into the requested memory space without modifying the original.
   *
   * Always allocates an independent copy, even when @p memory_space matches `memorySpace()`.
   * @param memory_space Destination memory space (`Host`, `Device`, or `Unified`).
   * @return Independently owned copy in @p memory_space.
   */
  ParSparseMat cloneTo( MemorySpace memory_space ) const;

  /**
   * @return An independent `mfem::HypreParMatrix` copy in the caller's active HYPRE memory space, owned by a
   * `std::unique_ptr` with a custom deleter that ensures the HYPRE data is deleted under its matching memory space.
   */
  HypreMatrixHandle copyToMfem() const;

  /**
   * @brief Identify the memory space of an existing MFEM HYPRE matrix without moving its data.
   * @param matrix Matrix whose HYPRE memory location is already established.
   * @return Memory space (`Host`, `Device`, or `Unified`) matching the matrix's storage.
   */
  static MemorySpace memorySpaceOf( const mfem::HypreParMatrix& matrix );

 private:
  friend struct MatrixProduct;
  friend struct MatrixAction;

  /// Sum each local CSR row, optionally including only entries on the global diagonal.
  /// @param diagonal_only If true, sum only entries on the diagonal.
  ParVector reduceRows( bool diagonal_only ) const;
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
   * @brief Read the actual memory location stored in a HYPRE matrix.
   * @param mat Matrix to inspect.
   * @return HYPRE host, device, or undefined memory location.
   */
  static HYPRE_MemoryLocation getMemoryLocation( const mfem::HypreParMatrix* mat );
  /// @return Whether the matrix still has live storage in its recorded memory space.
  bool hasValidMemorySpace() const;
  /** @brief Report an error when the matrix's actual memory location differs from memory_space_. */
  void validateMemorySpace() const;
  /// @param other Matrix whose storage must be accessible in the same memory space.
  bool hasMatchingMemorySpace( const ConstParSparseMatView& other ) const;
  /// @param locally_valid Whether this rank's operands satisfy the operation's requirements.
  /// @return In debug builds, agreement across the matrix communicator. In other builds, this rank's result.
  bool checkCollectiveOperands( bool locally_valid ) const;
  /// Row partition of this matrix (matching `y` in `y = A * x`).
  detail::HyprePartition rowPartition() const
  {
    return { mat_->GetComm(), mat_->GetGlobalNumRows(), mat_->GetRowStarts() };
  }
  /// Column partition of this matrix (matching `x` in `y = A * x`).
  detail::HyprePartition columnPartition() const
  {
    return { mat_->GetComm(), mat_->GetGlobalNumCols(), mat_->GetColStarts() };
  }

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
   * Numerical CSR arrays may be allocated and owned by HYPRE, partition arrays may be owned by an input matrix,
   * and the off-diagonal column map may use either HYPRE or MFEM ownership conventions.
   *
   * This function makes the result self-contained and assigns ownership according to the allocator that must release
   * each array:
   * - Diagonal and off-diagonal CSR arrays remain HYPRE-owned.
   * - The off-diagonal column map is made MFEM-owned, copying it with MFEM's host allocator when necessary.
   * - Optional HYPRE row-nonzero metadata is removed.
   *
   * Normal matrix operations should call createOwnedHypreParMatrix(), which invokes this function automatically
   * for host-resident matrix results.
   *
   * @warning Use only for newly allocated, host-resident results. Do not use it to take ownership of externally owned
   * input matrices or device-resident data.
   *
   * @param mat Newly allocated host-resident matrix returned by an MFEM/HYPRE operation.
   * @param preserve_diag Keep the diagonal CSR ownership established by MFEM.
   */
  static void normalizeHostMatrixOwnership( mfem::HypreParMatrix* mat, bool preserve_diag = false );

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
    return function();
  }

  /**
   * @brief Create a self-contained MFEM matrix under one HYPRE memory space.
   *
   * Copies partition arrays into owned host storage and normalizes host array ownership before returning the matrix.
   *
   * @par Example
   * @code
   * return ParSparseMat( MemorySpace::Host, createOwnedHypreParMatrix( MemorySpace::Host, [&]() {
   *                        return mfem::ParMult( lhs.mat_, rhs.mat_, true );
   *                      } ) );
   * @endcode
   *
   * @tparam Function Callable type.
   * @param memory_space Storage location for construction.
   * @param function Callable returning an MFEM matrix pointer.
   * @return Owned matrix returned by function.
   */
  template <typename Function, std::enable_if_t<std::is_invocable_v<Function>, int> = 0>
  static HypreMatrixHandle createOwnedHypreParMatrix( MemorySpace memory_space, Function&& function )
  {
    return invokeWithHypreMemorySpace( memory_space, [&]() {
      HypreMatrixHandle result( std::forward<Function>( function )() );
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
  static HypreMatrixHandle createOwnedHypreParMatrix( MemorySpace memory_space, Args&&... args )
  {
    return createOwnedHypreParMatrix( memory_space,
                                      [&]() { return new mfem::HypreParMatrix( std::forward<Args>( args )... ); } );
  }

  /// Referenced matrix used for all view operations.
  const mfem::HypreParMatrix* mat_;
  /// Memory space containing the matrix's numerical data.
  MemorySpace memory_space_;

  /**
   * @brief Reference an object with an already established memory space.
   * @param mat Matrix to reference.
   * @param memory_space Memory space selected by the owning wrapper.
   */
  ConstParSparseMatView( const mfem::HypreParMatrix* mat, MemorySpace memory_space );

  friend class MatVecProduct;
  friend class ParSparseMatView;
  friend class ParSparseMat;
};

/** @brief Mutable, non-owning parallel sparse-matrix access. */
class ParSparseMatView {
 public:
  /**
   * @brief Wrap a mutable MFEM parallel matrix using its current memory space.
   * @param matrix Matrix to reference without moving its data.
   */
  explicit ParSparseMatView( mfem::HypreParMatrix& matrix );
  /// Read-only access to the same entries.
  operator ConstParSparseMatView() const { return asConst(); }
  /// Return a read-only view without moving entries.
  ConstParSparseMatView asConst() const { return ConstParSparseMatView( mat_, memory_space_ ); }

  /// Scale the coefficients in place, preserving the sparsity pattern.
  void scaleInPlace( RealT scalar );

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

  /// Identify the storage of an existing MFEM object.
  static MemorySpace memorySpaceOf( const mfem::HypreParMatrix& object )
  {
    return ConstParSparseMatView::memorySpaceOf( object );
  }
  /** @copydoc ConstParSparseMatView::localHeight */
  int localHeight() const { return asConst().localHeight(); }
  /** @copydoc ConstParSparseMatView::localWidth */
  int localWidth() const { return asConst().localWidth(); }
  /** @copydoc ConstParSparseMatView::globalNonzeros */
  HYPRE_BigInt globalNonzeros() const { return asConst().globalNonzeros(); }
  /** @copydoc ConstParSparseMatView::domainVector */
  ParVector domainVector() const { return asConst().domainVector(); }
  /** @copydoc ConstParSparseMatView::rangeVector */
  ParVector rangeVector() const { return asConst().rangeVector(); }
  /** @copydoc ConstParSparseMatView::transpose */
  ParSparseMat transpose() const;
  /** @copydoc ConstParSparseMatView::copyToMfem */
  HypreMatrixHandle copyToMfem() const { return asConst().copyToMfem(); }
  /** @copydoc ConstParSparseMatView::memorySpace */
  MemorySpace memorySpace() const { return memory_space_; }
  /** @copydoc ConstParSparseMatView::cloneTo */
  ParSparseMat cloneTo( MemorySpace memory_space ) const;
  /** @copydoc ConstParSparseMatView::operator* */
  ParSparseMat operator*( RealT scalar ) const;

 private:
  friend class ParSparseMat;
  friend struct DiagonalProduct;
  /// Apply left and right factors together. A null factor represents the identity.
  /// @param left Row factors or null for no row scaling.
  /// @param right Column factors or null for no column scaling.
  /// @param feeds_matrix_product Whether the scaled matrix is an operand of a collective multiplication.
  void scaleDiagonal( const ConstParVectorView* left, const ConstParVectorView* right,
                      bool feeds_matrix_product = false );
  friend class MatVecProduct;
  mfem::HypreParMatrix& get() const { return *mat_; }
  ParSparseMatView( mfem::HypreParMatrix* mat, MemorySpace space ) : mat_( mat ), memory_space_( space )
  {
    detail::requireHypre( mat_ != nullptr, "Cannot view an empty or released ParSparseMat." );
  }
  mfem::HypreParMatrix* mat_;  ///< Referenced object, owned by the caller.
  MemorySpace memory_space_;   ///< Location of its numerical data.
};

/**
 * @brief Move-only owning parallel sparse matrix with explicit `Host`, `Device`, or `Unified` CSR storage.
 *
 * `memorySpace()` selects where the CSR row offsets, column indices, and coefficients reside. MPI row and column
 * partition arrays are copied into host-owned storage so their lifetime is independent of the MFEM finite-element
 * space used to construct the matrix. Use `view()` (or implicit conversion from an lvalue) for non-owning access,
 * `cloneTo()` for an independent copy in a chosen memory space, `copyToMfem()` for an independent
 * `mfem::HypreParMatrix` copy in the caller's active HYPRE memory space, or `intoMfem()` to transfer ownership.
 */
class ParSparseMat {
 public:
  /// Views reference the MFEM object until it is destroyed, exported or replaced.
  /// A moved-from or exported owner supports assignment, destruction and repeated `intoMfem()` calls.
  ParSparseMatView view() & { return ParSparseMatView( owned_mat_.get(), memory_space_ ); }
  ConstParSparseMatView view() const& { return ConstParSparseMatView( owned_mat_.get(), memory_space_ ); }
  ConstParSparseMatView view() const&& = delete;
  operator ParSparseMatView() & { return view(); }
  operator ConstParSparseMatView() const& { return view(); }
  operator ConstParSparseMatView() const&& = delete;

  /** @brief Destroy the owned matrix under its actual HYPRE memory location. */
  ~ParSparseMat() = default;
  /// Multiply all entries in place by @p scalar without changing the sparsity pattern.
  ParSparseMat& operator*=( RealT scalar )
  {
    view().scaleInPlace( scalar );
    return *this;
  }

  /**
   * @brief Take ownership of an MFEM matrix using its current memory space.
   * @param mat Matrix whose ownership is transferred. It must own its HYPRE matrix and numerical arrays.
   * Use a view for externally managed storage.
   */
  explicit ParSparseMat( std::unique_ptr<mfem::HypreParMatrix> mat );
  /// @copydoc ParSparseMat(std::unique_ptr<mfem::HypreParMatrix>)
  explicit ParSparseMat( HypreMatrixHandle mat );

  /**
   * @brief Collectively construct a matrix from each rank's host CSR entries.
   *
   * Row and column ownership ranges must each cover their global dimension in rank order without gaps or overlaps.
   * Debug builds check the boundaries between ranks. Empty ranges are valid.
   * @param space Destination memory space (`Host`, `Device`, or `Unified`).
   * @param comm Matrix communicator. All ranks in this communicator must participate.
   * @param global_rows Global row count.
   * @param global_cols Global column count.
   * @param csr Input entries on this rank.
   * @param row_starts Row partition.
   * @param col_starts Column partition.
   * @return Independent matrix. If any rank supplies invalid CSR data or an unsupported memory space, all ranks
   * report a SLIC error and throw `std::invalid_argument` if the error handler returns.
   */
  static ParSparseMat fromCSR( MemorySpace space, MPI_Comm comm, HYPRE_BigInt global_rows, HYPRE_BigInt global_cols,
                               HostCSRView csr, const HYPRE_BigInt* row_starts, const HYPRE_BigInt* col_starts );

  /**
   * @brief Consume a finalized, owned local sparse block. All ranks must supply valid blocks.
   * @param space Destination memory space (`Host`, `Device`, or `Unified`).
   * @param comm Matrix communicator.
   * @param global_rows Global row count.
   * @param global_cols Global column count.
   * @param row_starts Row partition.
   * @param col_starts Column partition.
   * @param block Local diagonal block.
   * @return Independent matrix. Reports a SLIC error and throws `std::invalid_argument` if local validation fails.
   * In debug builds all ranks reject the construction if validation fails on any rank.
   */
  static ParSparseMat fromLocalBlock( MemorySpace space, MPI_Comm comm, HYPRE_BigInt global_rows,
                                      HYPRE_BigInt global_cols, HYPRE_BigInt* row_starts, HYPRE_BigInt* col_starts,
                                      mfem::SparseMatrix&& block );

  /**
   * @brief Move ownership and memory space from another matrix.
   * @param other Matrix to move from.
   */
  ParSparseMat( ParSparseMat&& other ) noexcept = default;

  /**
   * @brief Replace this matrix with another matrix's ownership and memory space.
   * @param other Matrix to move from.
   * @return This matrix.
   */
  ParSparseMat& operator=( ParSparseMat&& other ) noexcept = default;

  /** @brief Copy construction is deleted to prevent accidental deep copies of large CSR matrices; use `cloneTo()`. */
  ParSparseMat( const ParSparseMat& ) = delete;

  /** @brief Copy assignment is deleted to prevent accidental deep copies of large CSR matrices; use `cloneTo()`. */
  ParSparseMat& operator=( const ParSparseMat& ) = delete;

  /**
   * @return Owned `mfem::HypreParMatrix` in the caller's active HYPRE memory space (or empty handle if empty), owned by
   * a `std::unique_ptr` with a custom deleter that ensures the HYPRE data is deleted under its matching memory space.
   */
  HypreMatrixHandle intoMfem() &&;
  /**
   * @param destination Required memory space (`Host`, `Device`, or `Unified`).
   * @return Owned `mfem::HypreParMatrix` (or empty handle on failure or if empty), owned by a `std::unique_ptr` with a
   * custom deleter that ensures the HYPRE data is deleted under its matching memory space.
   */
  HypreMatrixHandle intoMfem( MemorySpace destination ) &&;
  /**
   * @brief Replace this matrix with `this + other`.
   * @param other Matrix in the same memory space.
   * @return This matrix after addition.
   */
  ParSparseMat& operator+=( const ConstParSparseMatView& other );
  /// Replace this matrix with `this + other`, consuming temporary @p other.
  ParSparseMat& operator+=( ParSparseMat&& other ) { return *this += other; }
  /**
   * @brief Replace this matrix with `this - other`.
   * @param other Matrix in the same memory space.
   * @return This matrix after subtraction.
   */
  ParSparseMat& operator-=( const ConstParSparseMatView& other );
  /**
   * @brief Replace this matrix with `this * other`.
   * @param other Right matrix in the same memory space.
   * @return This matrix after multiplication.
   */
  ParSparseMat& operator*=( const ConstParSparseMatView& other );
  /// Replace this matrix with `this + other`.
  ParSparseMat& operator+=( MatrixAction other );
  /// Replace this matrix with `this - other`.
  ParSparseMat& operator-=( MatrixAction other );
  /// Replace this matrix with `this - other`, consuming temporary @p other.
  ParSparseMat& operator-=( ParSparseMat&& other ) { return *this -= other; }
  /// Replace this matrix with `this * other`, consuming temporary @p other.
  ParSparseMat& operator*=( ParSparseMat&& other ) { return *this *= other; }

  /**
   * @brief Build a diagonal matrix from one value and selected local rows.
   * @param memory_space Destination memory space (`Host`, `Device`, or `Unified`).
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_value Value assigned to selected rows.
   * @param ordered_rows Selected local rows, or empty for every row.
   * @param skip_rows When true, selected rows are skipped instead of retained.
   * @return Owned diagonal matrix in @p memory_space.
   */
  static ParSparseMat diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                      const mfem::Array<HYPRE_BigInt>& row_starts, RealT diagonal_value,
                                      const mfem::Array<int>& ordered_rows = mfem::Array<int>(),
                                      bool skip_rows = true );
  /**
   * @brief Build a diagonal matrix from one value and selected local rows.
   * @param memory_space Destination memory space (`Host`, `Device`, or `Unified`).
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_value Value assigned to selected rows.
   * @param ordered_rows Selected local rows, or empty for every row.
   * @param skip_rows When true, selected rows are skipped instead of retained.
   * @return Owned diagonal matrix in @p memory_space.
   */
  static ParSparseMat diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                      HYPRE_BigInt* row_starts, RealT diagonal_value,
                                      const mfem::Array<int>& ordered_rows = mfem::Array<int>(),
                                      bool skip_rows = true );
  /**
   * @brief Build a diagonal matrix from local vector values.
   * @param memory_space Destination memory space (`Host`, `Device`, or `Unified`).
   * @param comm MPI communicator.
   * @param global_size Global row and column count.
   * @param row_starts Global row partitioning copied into the result.
   * @param diagonal_values Local diagonal values staged from host memory.
   * @return Owned diagonal matrix in @p memory_space.
   */
  static ParSparseMat diagonalMatrix( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size,
                                      HYPRE_BigInt* row_starts, const mfem::Vector& diagonal_values );

  /// Identify the storage of an existing MFEM object.
  static MemorySpace memorySpaceOf( const mfem::HypreParMatrix& object )
  {
    return ConstParSparseMatView::memorySpaceOf( object );
  }
  /** @copydoc ConstParSparseMatView::localHeight */
  int localHeight() const { return view().localHeight(); }
  /** @copydoc ConstParSparseMatView::localWidth */
  int localWidth() const { return view().localWidth(); }
  /** @copydoc ConstParSparseMatView::globalNonzeros */
  HYPRE_BigInt globalNonzeros() const { return view().globalNonzeros(); }
  /** @copydoc ConstParSparseMatView::domainVector */
  ParVector domainVector() const { return view().domainVector(); }
  /** @copydoc ConstParSparseMatView::rangeVector */
  ParVector rangeVector() const { return view().rangeVector(); }
  /** @copydoc ConstParSparseMatView::transpose */
  ParSparseMat transpose() const { return view().transpose(); }
  /** @copydoc ConstParSparseMatView::copyToMfem */
  HypreMatrixHandle copyToMfem() const { return view().copyToMfem(); }
  /** @copydoc ConstParSparseMatView::memorySpace */
  MemorySpace memorySpace() const { return memory_space_; }
  /** @copydoc ConstParSparseMatView::cloneTo */
  ParSparseMat cloneTo( MemorySpace memory_space ) const { return view().cloneTo( memory_space ); }
  /** @copydoc ConstParSparseMatView::operator* */
  ParSparseMat operator*( RealT scalar ) const { return view().operator*( scalar ); }
  /** @copydoc ParSparseMatView::eliminateRows */
  void eliminateRows( const mfem::Array<int>& rows ) { view().eliminateRows( rows ); }
  /** @copydoc ParSparseMatView::eliminateRowsCols */
  ParSparseMat eliminateRowsCols( const mfem::Array<int>& rows_cols ) { return view().eliminateRowsCols( rows_cols ); }
  /** @copydoc ParSparseMatView::eliminateCols */
  ParSparseMat eliminateCols( const mfem::Array<int>& cols ) { return view().eliminateCols( cols ); }
  /// Reuse coefficients for self-scaling and copy otherwise.
  /// @param product Matrix with deferred diagonal scaling.
  ParSparseMat& operator=( const DiagonalProduct& product );
  /// Scale columns in place.
  /// @param factors One factor per column.
  ParSparseMat& operator*=( Diagonal factors );
  /// Divide coefficients by a nonzero scalar.
  /// @param divisor Nonzero scalar. Zero reports a SLIC error.
  ParSparseMat& operator/=( RealT divisor );

 private:
  friend class MatVecProduct;
  friend ParSparseMat operator*( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
  MemorySpace memory_space_;  ///< Memory space of the owned numerical data.

  /**
   * @brief Check this rank's CSR entries against its portion of the matrix partitions.
   * @param comm Matrix communicator.
   * @param global_rows Global row count.
   * @param global_cols Global column count.
   * @param csr Input entries.
   * @param row_starts Row partition.
   * @param col_starts Column partition.
   * @return True if this rank's input is valid.
   */
  static bool validCSR( MPI_Comm comm, HYPRE_BigInt global_rows, HYPRE_BigInt global_cols, HostCSRView csr,
                        const HYPRE_BigInt* row_starts, const HYPRE_BigInt* col_starts );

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
  ParSparseMat( MemorySpace memory_space, MPI_Comm comm, int local_num_rows, HYPRE_BigInt global_num_rows,
                HYPRE_BigInt global_num_cols, const int* row_offsets, const HYPRE_BigInt* column_indices,
                const RealT* values, const HYPRE_BigInt* row_starts, const HYPRE_BigInt* col_starts );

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

  /** @brief Take ownership of an internally created matrix whose memory space is already known. */
  ParSparseMat( MemorySpace memory_space, HypreMatrixHandle mat );

  friend class ConstParSparseMatView;
  friend class ParSparseMatView;

  /**
   * @brief Transfer the owned matrix from host staging to its destination memory space.
   * @param memory_space Destination memory space.
   */
  void moveToMemorySpace( MemorySpace memory_space );

  /// Owning storage for the wrapped parallel matrix.
  HypreMatrixHandle owned_mat_;
};

/**
 * @brief Hold a read-only matrix view in a target memory space, cloning only when the memory space differs.
 *
 * When the input already resides in the requested memory space, this object references the input without copying and
 * the input must outlive this object. Otherwise it owns an independent clone in the requested memory space.
 */
class ParSparseMatInSpace {
 public:
  /**
   * @brief Reference @p matrix directly when it already resides in @p space, or clone it into @p space.
   * @param matrix Matrix view to reference or clone.
   * @param space Target memory space (`Host`, `Device`, or `Unified`).
   */
  ParSparseMatInSpace( ConstParSparseMatView matrix, MemorySpace space )
      : owned_( matrix.memorySpace() == space ? std::nullopt : std::optional<ParSparseMat>( matrix.cloneTo( space ) ) ),
        view_( owned_ ? owned_->view() : matrix )
  {
  }

  ParSparseMatInSpace( const ParSparseMatInSpace& ) = delete;
  ParSparseMatInSpace& operator=( const ParSparseMatInSpace& ) = delete;
  ParSparseMatInSpace( ParSparseMatInSpace&& ) = delete;
  ParSparseMatInSpace& operator=( ParSparseMatInSpace&& ) = delete;

  /** @return Read-only view in the target memory space. */
  ConstParSparseMatView view() const& { return view_; }
  ConstParSparseMatView view() const&& = delete;
  /** @return Read-only view in the target memory space. */
  operator ConstParSparseMatView() const& { return view_; }
  operator ConstParSparseMatView() const&& = delete;

 private:
  std::optional<ParSparseMat> owned_;  ///< Independent clone when the input memory space differs from the target space.
  ConstParSparseMatView view_;         ///< View of the original matrix or the owned clone.
};

/**
 * @brief Reference @p matrix directly when it already resides in @p space, or own a clone in @p space.
 * @param matrix Matrix view to reference or clone.
 * @param space Target memory space (`Host`, `Device`, or `Unified`).
 * @return Scoped holder exposing a read-only view in @p space.
 */
inline ParSparseMatInSpace inMemorySpace( ConstParSparseMatView matrix, MemorySpace space )
{
  return ParSparseMatInSpace( matrix, space );
}

/**
 * @brief Reference an MFEM matrix directly when it already resides in @p space, or own a clone in @p space.
 * @param matrix External MFEM parallel matrix.
 * @param space Target memory space (`Host`, `Device`, or `Unified`).
 * @return Scoped holder exposing a read-only view in @p space.
 */
inline ParSparseMatInSpace inMemorySpace( const mfem::HypreParMatrix& matrix, MemorySpace space )
{
  return ParSparseMatInSpace( ConstParSparseMatView( matrix ), space );
}
ParSparseMatInSpace inMemorySpace( const mfem::HypreParMatrix&&, MemorySpace ) = delete;
ParSparseMatInSpace inMemorySpace( const ParSparseMat&&, MemorySpace ) = delete;

inline ParSparseMat ParSparseMatView::transpose() const { return asConst().transpose(); }
inline ParSparseMat ParSparseMatView::cloneTo( MemorySpace memory_space ) const
{
  return asConst().cloneTo( memory_space );
}
inline ParSparseMat ParSparseMatView::operator*( RealT scalar ) const { return asConst().operator*( scalar ); }

ParSparseMat operator+( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
ParSparseMat operator-( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
ParSparseMat operator*( const ConstParSparseMatView& lhs, const ConstParSparseMatView& rhs );
/// Subtract from a temporary before its entries are destroyed.
inline ParSparseMat operator-( ParSparseMat&& lhs, ConstParSparseMatView rhs ) { return lhs - rhs; }
/// Eager matrix products can consume intermediate matrices before their lifetime ends.
ParSparseMat operator*( ParSparseMat&& lhs, ConstParSparseMatView rhs );
ParSparseMat operator*( ConstParSparseMatView lhs, ParSparseMat&& rhs );
ParSparseMat operator*( ParSparseMat&& lhs, ParSparseMat&& rhs );

/**
 * @brief A scaled matrix or transpose used without constructing a new sparse matrix.
 * The referenced matrix must remain alive and unchanged in shape until evaluation.
 */
struct MatrixAction {
  ConstParSparseMatView matrix;  ///< Original operator.
  bool transposed;               ///< Apply the transpose when true.
  RealT scale;                   ///< Factor applied during multiplication.

  /// Combine sparse coefficients in a single addition.
  /// @param rhs Right operand with compatible partitions.
  ParSparseMat plus( MatrixAction rhs ) const;
  /// Explicitly allocate the scaled or transposed matrix.
  ParSparseMat eval() const;
  /// Materialize when an owning matrix is requested.
  operator ParSparseMat() const { return eval(); }
};

/// Apply a transpose without storing it. Use A.transpose() for an independent sparse matrix.
inline MatrixAction transpose( ConstParSparseMatView matrix ) { return { matrix, true, 1.0 }; }
/// Defer scaling until the operator is applied.
inline MatrixAction operator*( RealT scale, ConstParSparseMatView matrix ) { return { matrix, false, scale }; }
/// Combine scalar factors before multiplication.
inline MatrixAction operator*( RealT scale, MatrixAction action )
{
  action.scale *= scale;
  return action;
}

/// Sum all entries in each row without modifying @p matrix.
/// @param matrix Input matrix.
inline ParVector rowSums( ConstParSparseMatView matrix ) { return matrix.reduceRows( false ); }
/// Extract the diagonal without modifying @p matrix. Missing diagonal entries give zero.
/// @param matrix Input matrix with the same number of rows and columns on every MPI rank.
inline ParVector diagonal( ConstParSparseMatView matrix ) { return matrix.reduceRows( true ); }
/// Return a newly allocated matrix `a + b` without modifying either operand.
/// @param a First matrix operand.
/// @param b Second matrix operand.
inline ParSparseMat operator+( MatrixAction a, MatrixAction b ) { return a.plus( b ); }
/// Return a newly allocated matrix `a - b` without modifying either operand.
/// @param a First matrix operand.
/// @param b Second matrix operand.
inline ParSparseMat operator-( MatrixAction a, MatrixAction b ) { return a.plus( -1.0 * b ); }
/// Return a newly allocated matrix `a + b` without modifying either operand.
/// @param a Scaled or transposed matrix operand.
/// @param b Unscaled matrix operand.
inline ParSparseMat operator+( MatrixAction a, ConstParSparseMatView b ) { return a.plus( { b, false, 1.0 } ); }
/// Return a newly allocated matrix `a + b` without modifying either operand.
/// @param a Unscaled matrix operand.
/// @param b Scaled or transposed matrix operand.
inline ParSparseMat operator+( ConstParSparseMatView a, MatrixAction b ) { return b + a; }
/// Return a newly allocated matrix `a - b` without modifying either operand.
/// @param a Scaled or transposed matrix operand.
/// @param b Unscaled matrix operand.
inline ParSparseMat operator-( MatrixAction a, ConstParSparseMatView b ) { return a.plus( { b, false, -1.0 } ); }
/// Return a newly allocated matrix `a - b` without modifying either operand.
/// @param a Unscaled matrix operand.
/// @param b Scaled or transposed matrix operand.
inline ParSparseMat operator-( ConstParSparseMatView a, MatrixAction b ) { return ( -1.0 * b ) + a; }
/// Return a newly allocated negated copy `-a` without modifying @p a.
/// @param a Matrix operand.
inline ParSparseMat operator-( ConstParSparseMatView a ) { return a * ( -1.0 ); }
/// Return a newly allocated copy `matrix / divisor` without modifying @p matrix.
/// @param matrix Input matrix.
/// @param divisor Nonzero scalar. Zero reports a SLIC error.
ParSparseMat operator/( ConstParSparseMatView matrix, RealT divisor );

/// A diagonal operator referencing a vector.
struct Diagonal {
  ConstParVectorView values;  ///< Factors in global row order.
};
/// Reference diagonal entries without allocating CSR storage.
/// @param d Vector whose entries define the diagonal.
inline Diagonal diag( ConstParVectorView d ) { return { d }; }
/// Keep temporary entries in a named vector before referencing them in a diagonal operator.
Diagonal diag( const ParVector&& ) = delete;
/// Apply a diagonal operator pointwise.
/// @param d Diagonal factors.
/// @param x Input vector.
inline ParVector operator*( Diagonal d, ConstParVectorView x ) { return d.values.multiply( x ); }

/// Defer diagonal scaling so two factors can share a copy and self-assignment can reuse storage.
struct DiagonalProduct {
  MatrixAction action;                            ///< Matrix to scale.
  std::optional<ConstParVectorView> left, right;  ///< Row and column factors.
  /// Materialize a scaled copy.
  ParSparseMat eval() const;
  /// Evaluate on conversion to an owner.
  operator ParSparseMat() const { return eval(); }
  /// Scale the right operand first for a weighted triple product.
  /// @param rhs Right operand with compatible partitions.
  ParSparseMat operator*( ConstParSparseMatView rhs ) const;

 private:
  friend class ParSparseMat;
  /// Apply both factors to @p result once the matrix has the requested orientation.
  /// @param result Matrix to scale in place.
  /// @param feeds_matrix_product Whether all ranks must finish scaling before a matrix multiplication.
  void scale( ParSparseMat& result, bool feeds_matrix_product = false ) const;
  /// @param feeds_matrix_product Whether the scaled copy will be used immediately in a matrix multiplication.
  ParSparseMat scaledCopy( bool feeds_matrix_product ) const;
};
/// Scale rows.
/// @param d Diagonal factors.
/// @param a Matrix operand.
inline DiagonalProduct operator*( Diagonal d, ConstParSparseMatView a ) { return { { a, false, 1.0 }, d.values, {} }; }
/// Scale columns.
/// @param a Matrix operand.
/// @param d Diagonal factors.
inline DiagonalProduct operator*( ConstParSparseMatView a, Diagonal d ) { return { { a, false, 1.0 }, {}, d.values }; }
/// Defer a weighted transpose product.
/// @param a Matrix operand.
/// @param d Diagonal factors.
inline DiagonalProduct operator*( MatrixAction a, Diagonal d ) { return { a, {}, d.values }; }
/// Combine column scaling with row scaling.
/// @param product Matrix with deferred diagonal scaling.
/// @param d Diagonal factors.
DiagonalProduct operator*( DiagonalProduct product, Diagonal d );

/// Hold a left matrix action and middle matrix until a possible third operand is known.
struct MatrixProduct {
  MatrixAction lhs;              ///< Scaled or transposed first operand.
  ConstParSparseMatView middle;  ///< Second operand.
  /// Evaluate the two factors.
  ParSparseMat eval() const;
  /// Materialize on conversion to an owner.
  operator ParSparseMat() const { return eval(); }
  /// Evaluate a Galerkin product when the first factor is transposed.
  /// @param rhs Right operand with compatible partitions.
  ParSparseMat operator*( ConstParSparseMatView rhs ) const;
};
/// Defer evaluation of two factors to recognize a triple product.
/// @param a Matrix operand.
/// @param b Second matrix operand.
inline MatrixProduct operator*( MatrixAction a, ConstParSparseMatView b ) { return { a, b }; }

/// Local MFEM entries in matrix partition order. The vector must outlive the product.
struct LocalEntries {
  const mfem::Vector& vector;  ///< Referenced local entries.
};
/// @param vector Local entries in partition order.
/// @return Explicit local operand.
inline LocalEntries localEntries( const mfem::Vector& vector ) { return { vector }; }
LocalEntries localEntries( const mfem::Vector&& ) = delete;

/**
 * @brief Lazy scaled matrix-vector product. Operand values are read at evaluation time.
 *
 * Keep the matrix and vector alive until evaluation. Use eval() or initialize a ParVector to retain a snapshot.
 * Evaluation is collective on the matrix communicator. Debug builds report operand mismatches at evaluation.
 * Local MFEM inputs must follow the matrix partition.
 */
class MatVecProduct {
 public:
  /// Bind a parallel vector matching the matrix's column partition (row partition when transposed).
  /// @param action Matrix, orientation and coefficient.
  /// @param input Vector referenced until evaluation.
  MatVecProduct( MatrixAction action, ConstParVectorView input );
  /// Bind local entries matching the matrix's column partition (row partition when transposed).
  /// @param action Matrix, orientation and coefficient.
  /// @param input Local entries referenced until evaluation.
  MatVecProduct( MatrixAction action, LocalEntries input );

  /// Bind an MFEM parallel vector matching the matrix's column partition (row partition when transposed).
  /// @param input Vector referenced until evaluation.
  /// @param action Matrix and orientation defining the expected partition.
  MatVecProduct( MatrixAction action, const mfem::HypreParVector& input )
      : MatVecProduct( action, ConstParVectorView( input ) )
  {
  }
  MatVecProduct( MatrixAction, const mfem::HypreParVector&& ) = delete;
  /// Compute an independent result.
  ParVector eval() const;
  /// Write into preallocated MFEM storage. Distinct MFEM vectors must not overlap.
  void evalTo( mfem::Vector& output ) const;
  /// Check the partition and memory space of @p output before writing its entries.
  void evalTo( mfem::HypreParVector& output ) const;
  /// Combine a scalar with the coefficient used by MFEM.
  friend MatVecProduct operator*( RealT scale, MatVecProduct product )
  {
    product.action_.scale *= scale;
    return product;
  }

 private:
  friend class ParVector;
  friend struct MatVecUpdate;
  /// @param output Vector whose length, partition and memory space must match the matrix output.
  bool outputMatches( ConstParVectorView output ) const;
  /// @param output_matches Whether this rank's destination is suitable when evaluating into existing storage.
  /// @return Whether evaluation can proceed. Debug builds check the operands on every rank before MFEM runs.
  bool validForEvaluation( bool output_matches = true ) const;
  /// Allocate and evaluate after the ranks have checked the input, including when only some ranks need new storage.
  ParVector evalWithValidInput() const;
  /// Apply output = alpha * product + beta * output, protecting self-assignment.
  void apply( mfem::Vector& output, RealT alpha, RealT beta ) const;
  MatrixAction action_;                                  ///< Matrix, orientation and coefficient.
  const mfem::Vector* input_;                            ///< Entries referenced until evaluation.
  std::optional<ConstParVectorView> distributed_input_;  ///< Distributed operand, if supplied.
};

/// Bind a matrix and a distributed vector for deferred multiplication.
inline MatVecProduct operator*( ConstParSparseMatView matrix, ConstParVectorView input )
{
  return { { matrix, false, 1.0 }, input };
}
/// Bind a scaled or transposed matrix to a distributed vector.
inline MatVecProduct operator*( MatrixAction action, ConstParVectorView input ) { return { action, input }; }
/// Bind local MFEM entries to an operator.
inline MatVecProduct operator*( ConstParSparseMatView matrix, LocalEntries input )
{
  return { { matrix, false, 1.0 }, input };
}
/// Bind local MFEM entries to a scaled or transposed operator.
inline MatVecProduct operator*( MatrixAction action, LocalEntries input ) { return { action, input }; }
MatVecProduct operator*( ConstParSparseMatView, const mfem::Vector&& ) = delete;
MatVecProduct operator*( MatrixAction, const mfem::Vector&& ) = delete;

/// Bind distributed @p input to @p matrix without losing the partition through a base conversion.
inline MatVecProduct operator*( ConstParSparseMatView matrix, const mfem::HypreParVector& input )
{
  return matrix * ConstParVectorView( input );
}
/// Apply @p action with the distributed partition of @p input.
inline MatVecProduct operator*( MatrixAction action, const mfem::HypreParVector& input ) { return { action, input }; }
MatVecProduct operator*( ConstParSparseMatView, const mfem::HypreParVector&& ) = delete;
MatVecProduct operator*( MatrixAction, const mfem::HypreParVector&& ) = delete;
/// Fold the coefficient of @p input into @p matrix.
inline MatVecProduct operator*( ConstParSparseMatView matrix, ScaledVector input )
{
  return ( input.scale * matrix ) * input.vector;
}
/// Fold the coefficient of @p input into @p action.
inline MatVecProduct operator*( MatrixAction action, ScaledVector input )
{
  return ( input.scale * action ) * input.vector;
}

/// Evaluate a nested product before its intermediate vector expires.
/// @param a Matrix operand.
/// @param x Input vector.
inline ParVector operator*( MatrixAction a, ParVector&& x ) { return ( a * x ).eval(); }
/// Apply a matrix to a temporary vector immediately.
/// @param a Matrix operand.
/// @param x Input vector.
inline ParVector operator*( ConstParSparseMatView a, ParVector&& x ) { return ( a * x ).eval(); }
/// Apply the inner operator first without constructing a sparse matrix product.
/// @param a Matrix operand.
/// @param x Product to evaluate first.
inline ParVector operator*( MatrixAction a, const MatVecProduct& x ) { return a * x.eval(); }
/// Apply a matrix to a deferred product.
/// @param a Matrix operand.
/// @param x Product to evaluate first.
inline ParVector operator*( ConstParSparseMatView a, const MatVecProduct& x ) { return a * x.eval(); }

/// Deferred product plus a multiple of a vector, for direct accumulation into that vector.
struct MatVecUpdate {
  MatVecProduct product;  ///< Scaled matrix action.
  ScaledVector addend;    ///< Vector and its coefficient.
  /// Materialize an independent result.
  ParVector eval() const;
  /// Evaluate on conversion to an owner.
  operator ParVector() const { return eval(); }
};
/// Defer a scaled update until the destination is known.
/// @param p Matrix-vector product.
/// @param v Vector and its coefficient.
inline MatVecUpdate operator+( MatVecProduct p, ScaledVector v ) { return { p, v }; }
/// Add the product to a scaled vector.
/// @param v Vector and its coefficient.
/// @param p Matrix-vector product.
inline MatVecUpdate operator+( ScaledVector v, MatVecProduct p ) { return { p, v }; }
/// Subtract a scaled vector.
/// @param p Matrix-vector product.
/// @param v Vector and its coefficient.
inline MatVecUpdate operator-( MatVecProduct p, ScaledVector v ) { return { p, { -v.scale, v.vector } }; }
/// Subtract a product.
/// @param v Vector and its coefficient.
/// @param p Matrix-vector product.
inline MatVecUpdate operator-( ScaledVector v, MatVecProduct p ) { return { -1.0 * p, v }; }

/// Evaluate two products into a single result vector.
ParVector operator+( const MatVecProduct& lhs, const MatVecProduct& rhs );
/// Subtract two products using one result vector.
ParVector operator-( const MatVecProduct& lhs, const MatVecProduct& rhs );
/// Accumulate the product into an independent copy of the addend.
ParVector operator+( const MatVecProduct& lhs, ConstParVectorView rhs );
/// Add a product to a vector.
ParVector operator+( ConstParVectorView lhs, const MatVecProduct& rhs );
/// Subtract a product from a vector.
ParVector operator-( ConstParVectorView lhs, const MatVecProduct& rhs );
/// Subtract a vector from a product.
ParVector operator-( const MatVecProduct& lhs, ConstParVectorView rhs );

// Operations on temporary owners finish before the owners expire.
/// Add @p a and @p b.
inline ParSparseMat operator+( ParSparseMat&& a, ConstParSparseMatView b ) { return a + b; }
/// Add @p a and @p b.
inline ParSparseMat operator+( ConstParSparseMatView a, ParSparseMat&& b ) { return a + b; }
/// Add @p a and @p b.
inline ParSparseMat operator+( ParSparseMat&& a, ParSparseMat&& b ) { return a + b; }
/// Subtract @p b from @p a.
inline ParSparseMat operator-( ConstParSparseMatView a, ParSparseMat&& b ) { return a - b; }
/// Subtract @p b from @p a.
inline ParSparseMat operator-( ParSparseMat&& a, ParSparseMat&& b ) { return a - b; }
/// Scale @p a by @p factor in place.
inline ParSparseMat operator*( RealT factor, ParSparseMat&& a )
{
  a *= factor;
  return std::move( a );
}
/// Negate @p a in place.
inline ParSparseMat operator-( ParSparseMat&& a ) { return -1.0 * std::move( a ); }
/// Divide @p a by @p divisor in place.
inline ParSparseMat operator/( ParSparseMat&& a, RealT divisor )
{
  a /= divisor;
  return std::move( a );
}
/// Scale rows of @p a by @p d.
inline ParSparseMat operator*( Diagonal d, ParSparseMat&& a )
{
  a = d * a;
  return std::move( a );
}
/// Scale columns of @p a by @p d.
inline ParSparseMat operator*( ParSparseMat&& a, Diagonal d )
{
  a *= d;
  return std::move( a );
}
/// Apply @p d to rows of @p action.
inline DiagonalProduct operator*( Diagonal d, MatrixAction action ) { return { action, d.values, {} }; }
/// Sum rows of @p a.
inline ParVector rowSums( ParSparseMat&& a ) { return rowSums( a ); }
/// Extract the diagonal of @p a.
inline ParVector diagonal( ParSparseMat&& a ) { return diagonal( a ); }
/// Apply temporary @p a immediately to @p x.
inline ParVector operator*( ParSparseMat&& a, ConstParVectorView x ) { return ( a * x ).eval(); }
/// Apply temporary @p a immediately to temporary @p x.
inline ParVector operator*( ParSparseMat&& a, ParVector&& x ) { return ( a * x ).eval(); }
/// Add @p product directly into @p y.
inline ParVector operator+( ParVector&& y, const MatVecProduct& product )
{
  y += product;
  return std::move( y );
}
/// Accumulate @p product in @p y.
inline ParVector operator+( const MatVecProduct& product, ParVector&& y ) { return std::move( y ) + product; }
/// Subtract @p product from @p y.
inline ParVector operator-( ParVector&& y, const MatVecProduct& product )
{
  y -= product;
  return std::move( y );
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_PARSPARSEMAT_HPP_
