// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Distributed parallel vector types and non-owning views wrapping `mfem::HypreParVector`.
 *
 * ### Ownership and views
 * `shared::ParVector` owns its HYPRE vector and numerical storage and deep-copies on copy construction or assignment.
 * `shared::ParVectorView` and `shared::ConstParVectorView` are lightweight, trivially copyable, rebindable references
 * to an existing `mfem::HypreParVector` (from a `ParVector`, a Tribol contact getter, or external caller storage).
 * Views never extend lifetime: finish all use of a view before destroying, releasing, or replacing the underlying
 * vector (for example, views from Tribol MFEM getters expire on the next `update()`, formulation replacement, or
 * coupling-scheme destruction). Destroy all `ParVector` owners before finalizing HYPRE and MPI.
 *
 * ### Memory spaces and MFEM interoperability
 * Checked factories and tagged entry access return an empty optional on failure. Other algebra precondition
 * violations report a SLIC error and throw if SLIC returns, unless the operation explicitly documents a return.
 * Callers must agree on distributed input validity before invoking collective algebra.
 * Each owner and view records the concrete `shared::MemorySpace` (`Host`, `Device`, or `Unified`) of its entries and
 * validates matching memory spaces, communicators, and partitions without implicit data migration. In host-only HYPRE
 * builds, HYPRE allocations tagged as logical device memory reside on the host and are treated as `MemorySpace::Host`.
 * In GPU builds, HYPRE's logical device location represents either device or unified memory, according to its
 * build configuration. Algebra on unified allocations defaults to GPU execution.
 * - Adopting an MFEM vector requires ownership of its HYPRE object and entries. Adoption synchronizes the entries
 *   before setting the MFEM device preference for the vector's memory space.
 * - `view()` references the distributed vector. For a kernel, use a local `shared::Array1DView` in `memorySpace()`.
 *   Use `read()` for read-only access, `write()` to overwrite every entry (old values may be discarded), and
 *   `readWrite()` when an update needs the old values. Finish the kernel before accessing or releasing the vector.
 *   To inspect device entries on the host, keep the result of `cloneTo(MemorySpace::Host)` alive while reading it.
 *   Unified entries can be used directly by either backend. Complete GPU work before accessing them on the host.
 * - Use `addTo()`, `copyTo()`, `setFromTrueDofs()` or `applyLocalOperator()` for MFEM interoperability.
 * - `cloneTo(space)` creates an independent `ParVector` copy (even when `space == memorySpace()`).
 * - `copyToMfem()` returns an independent `mfem::HypreParVector` in the caller's active HYPRE memory space.
 * - `intoMfem()` / `intoMfem(destination)` transfers ownership to an MFEM handle, copying only when the
 *   destination memory space differs. The handle deleter selects the matching HYPRE policy. Activate that
 *   policy before using the MFEM object. After a move or export, an owner supports assignment, destruction and
 *   repeated `intoMfem()` calls that
 *   return null.
 * - HYPRE memory and execution policies are process-wide; callers must serialize concurrent policy changes.
 *
 * ### Expressions and distributed reductions
 * In the expressions below, `a` and `b` are `RealT` scalars and `x` and `y` are parallel vectors or views. Left
 * scalar multiplication on a named vector (`a * x`) returns a deferred `shared::ScaledVector` so `y += a * x` and
 * `a * x + b * y` run in a single pass; keep `x` alive until evaluation and capture a snapshot with `ParVector` or
 * `.eval()`. Negation (`-x`), right scalar multiplication (`x * a`), and division (`x / a`) evaluate immediately.
 * `dot()`, `normL2()`, `sum()`, `min()`, and `max()` are MPI collectives across all ranks. `localNormL2()`,
 * `localMin()`, and `localMax()` operate only on this rank (empty local ranges yield `localMin() = +infinity` and
 * `localMax() = -infinity`).
 *
 * @code
 * shared::ParVector x( shared::MemorySpace::Host, fes );
 * x.fill( 1.0 );
 * auto y = x.cloneTo( shared::MemorySpace::Host );
 *
 * // Views are rebindable references to existing storage.
 * auto view = x.view();
 * view = y.view();
 * view.fill( 2.0 );  // Updates y, leaving x unchanged.
 *
 * // Left scalar factors fuse into single-pass updates and combinations.
 * y += 0.5 * x;
 * shared::ParVector z = 2.0 * x - 3.0 * y;
 *
 * // Local entry access and MFEM interoperability.
 * auto entries = z.readWrite();
 * mfem::HypreParVector mfem_copy = z.copyToMfem();
 * @endcode
 */
#ifndef SRC_SHARED_MATH_PARVECTOR_HPP_
#define SRC_SHARED_MATH_PARVECTOR_HPP_

#include "shared/config.hpp"
#include "shared/common/ArrayTypes.hpp"
#include "shared/common/BasicTypes.hpp"
#include "shared/math/detail/HypreMemory.hpp"
#include "shared/math/detail/HypreOwnership.hpp"

#include <memory>
#include <optional>
#include <utility>

#include "mfem.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

class MatVecProduct;
struct ScaledVector;
struct MatVecUpdate;
class ParVector;
class ConstParSparseMatView;
class ParSparseMatView;
class ParVectorView;

/**
 * @brief Immutable, non-owning parallel-vector access using its detected memory space.
 *
 * Creating a view never moves vector data. Algebra validates both operands and never migrates either one implicitly.
 */
class ConstParVectorView {
 public:
  /**
   * @brief Wrap an MFEM parallel vector using its current residency.
   * @param vector Vector to reference without moving its data.
   */
  explicit ConstParVectorView( const mfem::HypreParVector& vector );

  ConstParVectorView( const mfem::HypreParVector&& ) = delete;

  /** @return MPI communicator shared by the vector partitions. */
  MPI_Comm comm() const { return vec_->GetComm(); }
  /**
   * @return This rank's entries in memorySpace(). Finish reading before modifying or releasing the vector.
   */
  Array1DView<const RealT> read() const;

  /// @param space Requested concrete memory space.
  /// @return Whether the live vector has that residency.
  bool canAccess( MemorySpace space ) const;

  /// @param other Vector to compare.
  /// @return Whether both operands have matching residency and partitions.
  bool compatible( ConstParVectorView other ) const;

  /// @tparam Space Requested concrete memory space.
  /// @return Readable entries, or nullopt on mismatched residency.
  template <MemorySpace Space>
  std::optional<Array1DView<const RealT, Space>> read() const
  {
    if ( !canAccess( Space ) ) {
      SLIC_ERROR( "Vector read requires the selected memory space." );
      return std::nullopt;
    }
    auto entries = read();
    return Array1DView<const RealT, Space>( entries.data(), entries.size() );
  }

  /// @return Independent uninitialized vector with this partition and memory space.
  ParVector makeCompatibleVector() const;

  /// @param other Vector view to compare.
  /// @return Whether both views reference the same MFEM object.
  bool references( ConstParVectorView other ) const { return vec_ == other.vec_; }

  /// @param output Preallocated MFEM vector in this rank's entry order.
  /// @param scale Coefficient of this vector.
  void addTo( mfem::Vector& output, RealT scale = 1.0 ) const;
  /// @param output Preallocated MFEM vector in this rank's entry order.
  void copyTo( mfem::Vector& output ) const;
  /// @return An independent local MFEM vector.
  mfem::Vector copyLocal() const;
  /// @brief Populate a field using its prolongation matrix's HYPRE settings when applicable.
  /// @param field MFEM field on a compatible true DOF space.
  void setFromTrueDofs( mfem::ParGridFunction& field ) const;
  /// @brief Apply a local operator, temporarily selecting its storage policy for an MFEM HYPRE matrix.
  /// @param op MFEM operator accepting this rank's entries.
  /// @param output Preallocated output of the operator.
  void applyLocalOperator( const mfem::Operator& op, mfem::Vector& output ) const;

  /** @return Number of locally owned vector entries. */
  int size() const { return vec_->Size(); }
  /** @return Maximum on this rank, or negative infinity for no entries. */
  RealT localMax() const;
  /** @return Minimum on this rank, or positive infinity for no entries. */
  RealT localMin() const;
  /** @return Global maximum entry. */
  RealT max() const;
  /** @return Global minimum entry. */
  RealT min() const;

  /** @return Concrete memory space of the wrapped vector. */
  MemorySpace memorySpace() const { return memory_space_; }

  /**
   * @param other Vector in the same memory space.
   * @return Global dot product with other.
   */
  RealT dot( const ConstParVectorView& other ) const;

  /** @return Euclidean norm over all ranks in this vector's communicator. */
  RealT normL2() const;

  /** @return Euclidean norm of this rank's entries without an MPI reduction. */
  RealT localNormL2() const;

  /** @return Sum of all entries across this vector's communicator. */
  RealT sum() const;

  /**
   * @param other Vector in the same memory space.
   * @return Owned component-wise product with other.
   */
  ParVector multiply( const ConstParVectorView& other ) const;
  /**
   * @brief Divide entries component-wise.
   * @param other Denominator vector in the same memory space.
   * @param tolerance Minimum denominator magnitude accepted as nonzero.
   * @return Owned quotient. Entries with denominator magnitude at or below tolerance keep the numerator.
   */
  ParVector divide( const ConstParVectorView& other, RealT tolerance = 1.0e-14 ) const;
  /**
   * @brief Invert entries component-wise.
   * @param tolerance Minimum entry magnitude accepted as nonzero.
   * @return Owned inverse. Entries with magnitude at or below tolerance remain unchanged.
   */
  ParVector inverse( RealT tolerance = 1.0e-14 ) const;
  /**
   * @brief Deep-copy this vector to another memory space.
   *
   * The result has independent ownership even when the destination matches this vector, so matching memory spaces
   * still require a data copy.
   * @param memory_space Destination memory space.
   * @return Independently owned vector using memory_space.
   */
  ParVector cloneTo( MemorySpace memory_space ) const;

  /** @return An independent MFEM vector in the caller's active HYPRE memory space. */
  mfem::HypreParVector copyToMfem() const;

  /**
   * @brief Identify the memory space of an existing MFEM HYPRE vector without moving its data.
   * @param vector Vector whose concrete HYPRE memory location is already established.
   * @return Memory space matching the vector's actual storage.
   */
  static MemorySpace memorySpaceOf( const mfem::HypreParVector& vector );

  /**
   * @param lhs First vector.
   * @param rhs Second vector in the same memory space.
   * @return Sum of lhs and rhs.
   */
  friend ParVector operator+( const ConstParVectorView& lhs, const ConstParVectorView& rhs );
  /**
   * @param lhs First vector.
   * @param rhs Second vector in the same memory space.
   * @return Difference of lhs and rhs.
   */
  friend ParVector operator-( const ConstParVectorView& lhs, const ConstParVectorView& rhs );
  /**
   * @brief Scale every vector entry.
   * @param scalar Scale factor.
   * @return Owned vector in this view's memory space.
   */
  ParVector operator*( RealT scalar ) const;
  friend struct ScaledVector;

 private:
  /// @param op Operator that will multiply the local entries.
  /// @return A guard restoring the caller's HYPRE settings, or nullopt for other MFEM operators.
  static std::optional<detail::HypreMemory::ScopedActivation> activateMatrixPolicy( const mfem::Operator& op );

  /** @return The parallel vector for internal algebra under its HYPRE policy. */
  const mfem::HypreParVector& get() const { return *vec_; }

  friend class ParSparseMat;
  friend class ConstParSparseMatView;
  friend class ParSparseMatView;

  /** @brief Report an error when the vector's actual memory location differs from memory_space_. */
  void validateMemorySpace() const;
  /**
   * @brief Validate both vectors and require identical memory spaces.
   * @param other Second vector in an algebra operation.
   */
  void validateMatchingMemorySpace( const ConstParVectorView& other ) const;
  /// Distribution of the vector entries.
  detail::HyprePartition partition() const { return { comm(), vec_->GlobalSize(), vec_->Partitioning() }; }

  /// Referenced vector used for all view operations.
  const mfem::HypreParVector* vec_;
  /// Memory space containing the vector's numerical data.
  MemorySpace memory_space_;

  /**
   * @brief Reference an object with an already established memory space.
   * @param vec Vector to reference.
   * @param memory_space Memory space selected by the owning wrapper.
   */
  ConstParVectorView( const mfem::HypreParVector* vec, MemorySpace memory_space );

  friend class MatVecProduct;
  friend class ParVectorView;
  friend class ParVector;
};

/** @brief Mutable, non-owning parallel-vector access. */
class ParVectorView {
 public:
  /**
   * @brief Wrap a mutable MFEM parallel vector using its current residency.
   * @param vector Vector to reference without moving its data.
   */
  explicit ParVectorView( mfem::HypreParVector& vector );
  /// Read-only access to the same entries.
  operator ConstParVectorView() const { return asConst(); }
  /// Return a read-only view without moving entries.
  ConstParVectorView asConst() const { return ConstParVectorView( vec_, memory_space_ ); }

  /**
   * @return This rank's entries in memorySpace() for overwriting all values. Previous values may be discarded.
   * Finish writing before accessing the vector again or releasing it.
   */
  Array1DView<RealT> write();

  /**
   * @return This rank's current entries in memorySpace() for in-place updates.
   * Finish updating before accessing the vector again or releasing it.
   */
  Array1DView<RealT> readWrite();

  /// @tparam Space Requested concrete memory space.
  /// @return Entries for overwrite, or nullopt on mismatched residency.
  template <MemorySpace Space>
  std::optional<Array1DView<RealT, Space>> write()
  {
    if ( !asConst().canAccess( Space ) ) {
      SLIC_ERROR( "Vector write requires the selected memory space." );
      return std::nullopt;
    }
    auto entries = write();
    return Array1DView<RealT, Space>( entries.data(), entries.size() );
  }

  /// @tparam Space Requested concrete memory space.
  /// @return Readable and writable entries, or nullopt on mismatched residency.
  template <MemorySpace Space>
  std::optional<Array1DView<RealT, Space>> readWrite()
  {
    if ( !asConst().canAccess( Space ) ) {
      SLIC_ERROR( "Vector update requires the selected memory space." );
      return std::nullopt;
    }
    auto entries = readWrite();
    return Array1DView<RealT, Space>( entries.data(), entries.size() );
  }

  /// @copydoc ConstParVectorView::read()
  template <MemorySpace Space>
  auto read() const
  {
    return asConst().template read<Space>();
  }

  /**
   * @brief Assign one value to every local entry.
   * @param value Value assigned to each entry.
   */
  void fill( RealT value );
  /**
   * @brief Overwrite this rank's entries without changing the partition.
   * @param values Local entries. A size mismatch reports a SLIC error and leaves the vector unchanged.
   */
  void copyFrom( const mfem::Vector& values );

  /// Identify the storage of an existing MFEM object.
  static MemorySpace memorySpaceOf( const mfem::HypreParVector& object )
  {
    return ConstParVectorView::memorySpaceOf( object );
  }
  /** @copydoc ConstParVectorView::comm */
  MPI_Comm comm() const { return asConst().comm(); }
  /** @copydoc ConstParVectorView::read */
  Array1DView<const RealT> read() const { return asConst().read(); }
  /** @copydoc ConstParVectorView::localValues */
  /// @copydoc ConstParVectorView::references
  bool references( ConstParVectorView other ) const { return asConst().references( other ); }
  /// @copydoc ConstParVectorView::addTo
  void addTo( mfem::Vector& output, RealT scale = 1.0 ) const { asConst().addTo( output, scale ); }
  /// @copydoc ConstParVectorView::copyTo
  void copyTo( mfem::Vector& output ) const { asConst().copyTo( output ); }
  /// @copydoc ConstParVectorView::copyLocal
  mfem::Vector copyLocal() const { return asConst().copyLocal(); }
  /// @copydoc ConstParVectorView::setFromTrueDofs
  void setFromTrueDofs( mfem::ParGridFunction& field ) const { asConst().setFromTrueDofs( field ); }
  /// @copydoc ConstParVectorView::applyLocalOperator
  void applyLocalOperator( const mfem::Operator& op, mfem::Vector& output ) const
  {
    asConst().applyLocalOperator( op, output );
  }
  /** @copydoc ConstParVectorView::size */
  int size() const { return asConst().size(); }
  /** @copydoc ConstParVectorView::max */
  RealT max() const { return asConst().max(); }
  /** @copydoc ConstParVectorView::min */
  RealT min() const { return asConst().min(); }
  /** @copydoc ConstParVectorView::localMax */
  RealT localMax() const { return asConst().localMax(); }
  /** @copydoc ConstParVectorView::localMin */
  RealT localMin() const { return asConst().localMin(); }
  /** @copydoc ConstParVectorView::normL2 */
  RealT normL2() const { return asConst().normL2(); }
  /** @copydoc ConstParVectorView::localNormL2 */
  RealT localNormL2() const { return asConst().localNormL2(); }
  /** @copydoc ConstParVectorView::sum */
  RealT sum() const { return asConst().sum(); }
  /** @copydoc ConstParVectorView::dot */
  RealT dot( const ConstParVectorView& other ) const { return asConst().dot( other ); }
  /** @copydoc ConstParVectorView::multiply */
  ParVector multiply( const ConstParVectorView& other ) const;
  /** @copydoc ConstParVectorView::divide */
  ParVector divide( const ConstParVectorView& other, RealT tolerance = 1.0e-14 ) const;
  /** @copydoc ConstParVectorView::inverse */
  ParVector inverse( RealT tolerance = 1.0e-14 ) const;
  /** @copydoc ConstParVectorView::copyToMfem */
  mfem::HypreParVector copyToMfem() const { return asConst().copyToMfem(); }
  /** @copydoc ConstParVectorView::memorySpace */
  MemorySpace memorySpace() const { return memory_space_; }
  /** @copydoc ConstParVectorView::cloneTo */
  ParVector cloneTo( MemorySpace memory_space ) const;
  /** @copydoc ConstParVectorView::operator* */
  ParVector operator*( RealT scalar ) const;

 private:
  friend class ParVector;
  friend class MatVecProduct;
  mfem::HypreParVector& get() const { return *vec_; }
  ParVectorView( mfem::HypreParVector* vec, MemorySpace space ) : vec_( vec ), memory_space_( space )
  {
    detail::requireHypre( vec_ != nullptr, "Cannot view an empty or released ParVector." );
  }
  mfem::HypreParVector* vec_;  ///< Referenced object, owned by the caller.
  MemorySpace memory_space_;   ///< Location of its numerical data.
};

/**
 * @brief Owning parallel vector with explicit host or device value storage.
 *
 * `memorySpace()` selects where the vector entries reside. Copy construction and copy assignment deep-copy entries
 * in the same memory space; move construction and move assignment transfer ownership. Use `view()` (or implicit
 * conversion from an lvalue) for lightweight non-owning access, `cloneTo()` for an independent copy in a chosen
 * memory space, `copyToMfem()` for an independent `mfem::HypreParVector` under the caller's active HYPRE policy, or
 * `intoMfem()` to transfer ownership of the underlying `mfem::HypreParVector`.
 */
class ParVector {
 public:
  /// Views reference the MFEM object until it is destroyed, released or replaced.
  /// A moved-from or released owner supports assignment, destruction and repeated release.
  ParVectorView view() & { return ParVectorView( owned_vec_.get(), memory_space_ ); }
  ConstParVectorView view() const& { return ConstParVectorView( owned_vec_.get(), memory_space_ ); }
  ConstParVectorView view() const&& = delete;
  operator ParVectorView() & { return view(); }
  operator ConstParVectorView() const& { return view(); }
  operator ConstParVectorView() const&& = delete;

  /** @brief Destroy the owned vector under its actual HYPRE memory location. */
  ~ParVector() = default;

  /**
   * @brief Take ownership of an MFEM vector using its current residency.
   * @param vec Vector owning its HYPRE handle and entries. Use a view for externally managed storage.
   */
  explicit ParVector( std::unique_ptr<mfem::HypreParVector> vec );
  /// @copydoc ParVector(std::unique_ptr<mfem::HypreParVector>)
  explicit ParVector( HypreVectorHandle vec );

  /**
   * @brief Clone an MFEM parallel vector to a destination memory space.
   * @param memory_space Destination memory space for the independent copy.
   * @param vec Source vector.
   */
  ParVector( MemorySpace memory_space, const mfem::HypreParVector& vec );

  /** @brief Allocate true DOFs for @p space in @p memory_space.
   * @param memory_space HYPRE allocation location.
   * @param space Finite element space defining the partition.
   */
  ParVector( MemorySpace memory_space, mfem::ParFiniteElementSpace* space );
  /** @brief Allocate a distributed vector.
   * @param memory_space HYPRE allocation location.
   * @param comm Partition communicator.
   * @param global_size Total entry count.
   * @param starts Two local offsets with assumed partitioning, otherwise one offset per rank plus the end.
   */
  ParVector( MemorySpace memory_space, MPI_Comm comm, HYPRE_BigInt global_size, HYPRE_BigInt* starts );

  /** @brief Evaluate @p product into newly allocated entries. */
  ParVector( const MatVecProduct& product );
  /** @brief Overwrite compatible storage with @p product. Aliased inputs use a temporary. */
  ParVector& operator=( const MatVecProduct& product );
  /** @brief Accumulate @p product into this vector. */
  ParVector& operator+=( const MatVecProduct& product );
  /** @brief Subtract @p product from this vector. */
  ParVector& operator-=( const MatVecProduct& product );
  /// Apply a scaled product directly when this vector is the addend.
  /// @param update Product and scaled addend.
  ParVector& operator=( const MatVecUpdate& update );
  /// Accumulate a multiple of another vector in one pass.
  /// @param term Vector and its coefficient.
  ParVector& operator+=( ScaledVector term );
  /// Subtract a multiple of another vector in one pass.
  /// @param term Vector and its coefficient.
  ParVector& operator-=( ScaledVector term );
  /// Divide all entries by a nonzero scalar.
  /// @param divisor Nonzero scalar. Zero reports a SLIC error.
  ParVector& operator/=( RealT divisor );

  /**
   * @brief Move ownership and residency from another vector.
   * @param other Vector to move from.
   */
  ParVector( ParVector&& other ) noexcept = default;

  /**
   * @brief Replace this vector with another vector's ownership and residency.
   * @param other Vector to move from.
   * @return This vector.
   */
  ParVector& operator=( ParVector&& other ) noexcept = default;

  /**
   * @brief Copy a vector while preserving its residency.
   * @param other Vector to copy.
   */
  ParVector( const ParVector& other );

  /**
   * @brief Replace this vector with a copy that preserves the source residency.
   * @param other Vector to copy.
   * @return This vector.
   */
  ParVector& operator=( const ParVector& other );

  /// @return Owned MFEM object in the active HYPRE memory space, or an empty handle.
  HypreVectorHandle intoMfem() &&;
  /// @param destination Required numerical memory space.
  /// @return Owned MFEM object, or an empty handle on failure or if empty.
  HypreVectorHandle intoMfem( MemorySpace destination ) &&;
  /**
   * @param other Vector in the same memory space.
   * @return This vector after addition.
   */
  ParVector& operator+=( const ConstParVectorView& other );
  /**
   * @param other Vector in the same memory space.
   * @return This vector after subtraction.
   */
  ParVector& operator-=( const ConstParVectorView& other );
  /// Accumulate a temporary before its entries are destroyed.
  ParVector& operator+=( ParVector&& other ) { return *this += other; }
  /// Subtract a temporary before its entries are destroyed.
  ParVector& operator-=( ParVector&& other ) { return *this -= other; }
  /**
   * @brief Scale this vector in place.
   * @param scalar Scale factor.
   * @return This vector.
   */
  ParVector& operator*=( RealT scalar );
  /**
   * @param other Vector in the same memory space.
   * @return This vector after component-wise multiplication.
   */
  ParVector& multiplyInPlace( const ConstParVectorView& other );
  /**
   * @brief Divide this vector component-wise in place.
   * @param other Denominator vector in the same memory space.
   * @param tolerance Minimum denominator magnitude accepted as nonzero.
   * @return This vector.
   */
  ParVector& divideInPlace( const ConstParVectorView& other, RealT tolerance = 1.0e-14 );
  /**
   * @brief Invert this vector component-wise in place.
   * @param tolerance Minimum entry magnitude accepted as nonzero.
   * @return This vector.
   */
  ParVector& inverseInPlace( RealT tolerance = 1.0e-14 );

  /// Identify the storage of an existing MFEM object.
  static MemorySpace memorySpaceOf( const mfem::HypreParVector& object )
  {
    return ConstParVectorView::memorySpaceOf( object );
  }
  /** @copydoc ConstParVectorView::comm */
  MPI_Comm comm() const { return view().comm(); }
  /** @copydoc ConstParVectorView::read */
  Array1DView<const RealT> read() const& { return view().read(); }
  Array1DView<const RealT> read() const&& = delete;
  /// @copydoc ConstParVectorView::read()
  template <MemorySpace Space>
  auto read() const&
  {
    return view().template read<Space>();
  }
  template <MemorySpace Space>
  auto read() const&& = delete;
  /// @copydoc ConstParVectorView::compatible
  bool compatible( ConstParVectorView other ) const { return view().compatible( other ); }
  /// @copydoc ConstParVectorView::makeCompatibleVector
  ParVector makeCompatibleVector() const { return view().makeCompatibleVector(); }
  /** @copydoc ConstParVectorView::localValues */
  /// @copydoc ConstParVectorView::references
  bool references( ConstParVectorView other ) const { return view().references( other ); }
  /// @copydoc ConstParVectorView::addTo
  void addTo( mfem::Vector& output, RealT scale = 1.0 ) const { view().addTo( output, scale ); }
  /// @copydoc ConstParVectorView::copyTo
  void copyTo( mfem::Vector& output ) const { view().copyTo( output ); }
  /// @copydoc ConstParVectorView::copyLocal
  mfem::Vector copyLocal() const { return view().copyLocal(); }
  /// @copydoc ConstParVectorView::setFromTrueDofs
  void setFromTrueDofs( mfem::ParGridFunction& field ) const { view().setFromTrueDofs( field ); }
  /// @copydoc ConstParVectorView::applyLocalOperator
  void applyLocalOperator( const mfem::Operator& op, mfem::Vector& output ) const
  {
    view().applyLocalOperator( op, output );
  }
  /** @copydoc ConstParVectorView::size */
  int size() const { return view().size(); }
  /** @copydoc ConstParVectorView::max */
  RealT max() const { return view().max(); }
  /** @copydoc ConstParVectorView::min */
  RealT min() const { return view().min(); }
  /** @copydoc ConstParVectorView::localMax */
  RealT localMax() const { return view().localMax(); }
  /** @copydoc ConstParVectorView::localMin */
  RealT localMin() const { return view().localMin(); }
  /** @copydoc ConstParVectorView::normL2 */
  RealT normL2() const { return view().normL2(); }
  /** @copydoc ConstParVectorView::localNormL2 */
  RealT localNormL2() const { return view().localNormL2(); }
  /** @copydoc ConstParVectorView::sum */
  RealT sum() const { return view().sum(); }
  /** @copydoc ConstParVectorView::dot */
  RealT dot( const ConstParVectorView& other ) const { return view().dot( other ); }
  /// Compute the inner product before @p other expires.
  RealT dot( ParVector&& other ) const { return dot( other ); }
  /** @copydoc ConstParVectorView::multiply */
  ParVector multiply( const ConstParVectorView& other ) const { return view().multiply( other ); }
  /** @copydoc ConstParVectorView::divide */
  ParVector divide( const ConstParVectorView& other, RealT tolerance = 1.0e-14 ) const
  {
    return view().divide( other, tolerance );
  }
  /** @copydoc ConstParVectorView::inverse */
  ParVector inverse( RealT tolerance = 1.0e-14 ) const { return view().inverse( tolerance ); }
  /** @copydoc ConstParVectorView::copyToMfem */
  mfem::HypreParVector copyToMfem() const { return view().copyToMfem(); }
  /** @copydoc ConstParVectorView::memorySpace */
  MemorySpace memorySpace() const { return memory_space_; }
  /** @copydoc ConstParVectorView::cloneTo */
  ParVector cloneTo( MemorySpace memory_space ) const { return view().cloneTo( memory_space ); }
  /** @copydoc ConstParVectorView::operator* */
  ParVector operator*( RealT scalar ) const { return view().operator*( scalar ); }
  /** @copydoc ParVectorView::write */
  Array1DView<RealT> write() & { return view().write(); }
  /** @copydoc ParVectorView::readWrite */
  Array1DView<RealT> readWrite() & { return view().readWrite(); }
  /// @copydoc ParVectorView::write()
  template <MemorySpace Space>
  auto write() &
  {
    return view().template write<Space>();
  }
  /// @copydoc ParVectorView::readWrite()
  template <MemorySpace Space>
  auto readWrite() &
  {
    return view().template readWrite<Space>();
  }
  /** @copydoc ParVectorView::fill */
  void fill( RealT value ) { view().fill( value ); }
  /** @copydoc ParVectorView::copyFrom */
  void copyFrom( const mfem::Vector& values ) { view().copyFrom( values ); }

 private:
  friend class MatVecProduct;
  friend struct MatVecUpdate;
  /// Accumulate @p update after the addend is in this vector.
  /// @param update Product and scaled addend.
  void accumulate( const MatVecUpdate& update );
  MemorySpace memory_space_;  ///< Location of the owned numerical data.

  /// Read-only access for operations that update this owner.
  ConstParVectorView asConst() const { return view(); }

  /// Allocate the matrix domain (0) or range (1).
  ParVector( MemorySpace memory_space, const mfem::HypreParMatrix& matrix, int transpose );

  /// Adopt an internally allocated vector under its own policy.
  ParVector( MemorySpace memory_space, HypreVectorHandle vec );

  friend class ConstParVectorView;
  friend class ParVectorView;
  friend class ConstParSparseMatView;
  friend class ParSparseMatView;

  /// Owning storage for the wrapped parallel vector.
  HypreVectorHandle owned_vec_;
};

inline ParVector ParVectorView::multiply( const ConstParVectorView& other ) const
{
  return asConst().multiply( other );
}
inline ParVector ParVectorView::divide( const ConstParVectorView& other, RealT tolerance ) const
{
  return asConst().divide( other, tolerance );
}
inline ParVector ParVectorView::inverse( RealT tolerance ) const { return asConst().inverse( tolerance ); }
inline ParVector ParVectorView::cloneTo( MemorySpace memory_space ) const { return asConst().cloneTo( memory_space ); }
inline ParVector ParVectorView::operator*( RealT scalar ) const { return asConst().operator*( scalar ); }

ParVector operator+( const ConstParVectorView& lhs, const ConstParVectorView& rhs );
ParVector operator-( const ConstParVectorView& lhs, const ConstParVectorView& rhs );

/// Deferred scalar multiple. Keep the referenced vector alive through evaluation.
struct ScaledVector {
  RealT scale;                ///< Coefficient of the vector.
  ConstParVectorView vector;  ///< Referenced entries.
  /// Compute an independent vector.
  ParVector eval() const { return vector * scale; }
  /// Materialize on conversion to an owner.
  operator ParVector() const { return eval(); }
  /// Compute a linear combination in one pass.
  /// @param rhs Right operand with compatible partitions.
  ParVector plus( ScaledVector rhs ) const;
};
/// Defer a left scalar factor for accumulation.
/// @param a Vector coefficient.
/// @param x Input vector.
inline ScaledVector operator*( RealT a, ConstParVectorView x ) { return { a, x }; }
/// Add two scaled vectors.
/// @param x Input vector.
/// @param y Second vector with the same partition.
inline ParVector operator+( ScaledVector x, ScaledVector y ) { return x.plus( y ); }
/// Subtract two scaled vectors.
/// @param x Input vector.
/// @param y Second vector with the same partition.
inline ParVector operator-( ScaledVector x, ScaledVector y ) { return x.plus( { -y.scale, y.vector } ); }
/// Combine a scaled vector and an unscaled vector.
/// @param x Input vector.
/// @param y Second vector with the same partition.
inline ParVector operator+( ScaledVector x, ConstParVectorView y ) { return x.plus( { 1.0, y } ); }
/// Add a scaled vector.
/// @param x Input vector.
/// @param y Second vector with the same partition.
inline ParVector operator+( ConstParVectorView x, ScaledVector y ) { return y + x; }
/// Subtract an unscaled vector.
/// @param x Input vector.
/// @param y Second vector with the same partition.
inline ParVector operator-( ScaledVector x, ConstParVectorView y ) { return x.plus( { -1.0, y } ); }
/// Subtract a scaled vector.
/// @param x Input vector.
/// @param y Second vector with the same partition.
inline ParVector operator-( ConstParVectorView x, ScaledVector y )
{
  return ScaledVector{ 1.0, x }.plus( { -y.scale, y.vector } );
}
/// Negate all entries.
/// @param x Input vector.
inline ParVector operator-( ConstParVectorView x ) { return x * ( -1.0 ); }
/// Divide by a nonzero scalar.
/// @param x Input vector.
/// @param divisor Nonzero scalar. Zero reports a SLIC error.
ParVector operator/( ConstParVectorView x, RealT divisor );

/// Global inner product of two vectors with the same distribution.
inline RealT dot( ConstParVectorView x, ConstParVectorView y ) { return x.dot( y ); }
/// Reuse temporary vector storage for sums and differences.
ParVector operator+( ParVector&& lhs, ConstParVectorView rhs );
ParVector operator-( ParVector&& lhs, ConstParVectorView rhs );
ParVector operator+( ConstParVectorView lhs, ParVector&& rhs );
ParVector operator-( ConstParVectorView lhs, ParVector&& rhs );
ParVector operator+( ParVector&& lhs, ParVector&& rhs );
ParVector operator-( ParVector&& lhs, ParVector&& rhs );
ParVector operator*( RealT scalar, ParVector&& vector );

/// Negate @p x in place.
inline ParVector operator-( ParVector&& x ) { return -1.0 * std::move( x ); }
/// Divide @p x by @p divisor in place.
inline ParVector operator/( ParVector&& x, RealT divisor )
{
  x /= divisor;
  return std::move( x );
}
/// Compute the global inner product of @p x and @p y.
inline RealT dot( ParVector&& x, ConstParVectorView y ) { return x.dot( y ); }
/// Compute the global inner product of @p x and @p y.
inline RealT dot( ConstParVectorView x, ParVector&& y ) { return x.dot( y ); }
/// Compute the global inner product of @p x and @p y.
inline RealT dot( ParVector&& x, ParVector&& y ) { return x.dot( y ); }
/// Accumulate @p y in @p x.
inline ParVector operator+( ParVector&& x, ScaledVector y )
{
  x += y;
  return std::move( x );
}
/// Accumulate @p x in @p y.
inline ParVector operator+( ScaledVector x, ParVector&& y ) { return std::move( y ) + x; }
/// Subtract @p y from @p x.
inline ParVector operator-( ParVector&& x, ScaledVector y )
{
  x -= y;
  return std::move( x );
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_PARVECTOR_HPP_
