// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_MATH_PARVECTOR_HPP_
#define SRC_SHARED_MATH_PARVECTOR_HPP_

#include "shared/config.hpp"
#include "shared/common/BasicTypes.hpp"
#include "shared/math/detail/HypreMemory.hpp"

#include <memory>
#include <utility>

#include "mfem.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

class ParVector;
class ConstParSparseMatView;
class ParSparseMatView;
class ParVectorView;

/**
 * @brief Immutable, non-owning parallel-vector access using its detected memory space.
 *
 * Borrowing never moves vector data. Algebra validates both operands and never migrates either one implicitly.
 */
class ConstParVectorView {
 public:
  /**
   * @brief Wrap an MFEM parallel vector using its current residency.
   * @param vector Vector to borrow without moving its data.
   */
  explicit ConstParVectorView( const mfem::HypreParVector& vector );

  /** @brief Preserve borrowed vector ownership when the view is destroyed. */
  virtual ~ConstParVectorView() = default;

  /**
   * @brief Access the wrapped MFEM vector directly.
   *
   * This accessor does not configure HYPRE's active memory space. Operations that access vector entries must use
   * memorySpace(), and the vector must remain in that memory space while this view is in use.
   * @return Read-only access to the borrowed MFEM vector.
   */
  const mfem::HypreParVector& get() const { return *vec_; }
  /** @copydoc get() */
  const mfem::HypreParVector* operator->() const { return vec_; }
  /**
   * @param i Local entry index.
   * @return Read-only entry at i.
   */
  const mfem::real_t& operator[]( int i ) const { return ( *vec_ )[i]; }

  /** @return Number of locally owned vector entries. */
  int size() const { return vec_->Size(); }
  /** @return Global maximum entry. */
  mfem::real_t max() const;
  /** @return Global minimum entry. */
  mfem::real_t min() const;

  /** @return Concrete memory space of the wrapped vector. */
  MemorySpace memorySpace() const { return memory_space_; }

  /**
   * @param other Vector in the same memory space.
   * @return Global dot product with other.
   */
  mfem::real_t dot( const ConstParVectorView& other ) const;
  /**
   * @param other Vector in the same memory space.
   * @return Owned component-wise product with other.
   */
  ParVector multiply( const ConstParVectorView& other ) const;
  /**
   * @brief Divide entries component-wise.
   * @param other Denominator vector in the same memory space.
   * @param tolerance Minimum denominator magnitude accepted as nonzero.
   * @return Owned component-wise quotient.
   */
  ParVector divide( const ConstParVectorView& other, mfem::real_t tolerance = 1.0e-14 ) const;
  /**
   * @brief Invert entries component-wise.
   * @param tolerance Minimum entry magnitude accepted as nonzero.
   * @return Owned component-wise inverse.
   */
  ParVector inverse( mfem::real_t tolerance = 1.0e-14 ) const;
  /**
   * @brief Deep-copy this vector to another memory space.
   *
   * The result has independent ownership even when the destination matches this vector, so matching memory spaces
   * still require a data copy.
   * @param memory_space Destination memory space.
   * @return Independently owned vector using memory_space.
   */
  ParVector cloneTo( MemorySpace memory_space ) const;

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
  /**
   * @param scalar Scale factor.
   * @param vec Vector to scale.
   * @return Owned scaled vector with vec's policy.
   */
  friend ParVector operator*( RealT scalar, const ConstParVectorView& vec );

 protected:
  friend class ConstParSparseMatView;
  friend class ParSparseMatView;

  /** @brief Report an error when the vector's actual memory location differs from memory_space_. */
  void validateMemorySpace() const;
  /**
   * @brief Validate both vectors and require identical memory spaces.
   * @param other Second vector in an algebra operation.
   */
  void validateMatchingMemorySpace( const ConstParVectorView& other ) const;

  /// Borrowed vector used for all view operations.
  const mfem::HypreParVector* vec_;
  /// Memory space containing the vector's numerical data.
  MemorySpace memory_space_;

 private:
  /**
   * @brief Build wrapper-owned objects with an already established memory space.
   * @param vec Vector to wrap, or null while an owning wrapper constructs its vector.
   * @param memory_space Memory space selected by the owning wrapper.
   */
  ConstParVectorView( const mfem::HypreParVector* vec, MemorySpace memory_space );

  friend class ParVectorView;
  friend class ParVector;
};

/** @brief Mutable, non-owning parallel-vector access. */
class ParVectorView : public ConstParVectorView {
 public:
  /**
   * @brief Wrap a mutable MFEM parallel vector using its current residency.
   * @param vector Vector to borrow without moving its data.
   */
  explicit ParVectorView( mfem::HypreParVector& vector );

  /** @return Mutable access to the borrowed MFEM vector. */
  mfem::HypreParVector& get() { return *const_cast<mfem::HypreParVector*>( vec_ ); }
  /** @copydoc ConstParVectorView::get() */
  const mfem::HypreParVector& get() const { return *vec_; }
  /** @copydoc get() */
  mfem::HypreParVector* operator->() { return const_cast<mfem::HypreParVector*>( vec_ ); }
  /** @copydoc ConstParVectorView::get() */
  const mfem::HypreParVector* operator->() const { return vec_; }
  /**
   * @param i Local entry index.
   * @return Mutable entry at i.
   */
  mfem::real_t& operator[]( int i ) { return get()[i]; }
  /**
   * @param i Local entry index.
   * @return Read-only entry at i.
   */
  const mfem::real_t& operator[]( int i ) const { return ( *vec_ )[i]; }

  /**
   * @brief Assign one value to every local entry.
   * @param value Value assigned to each entry.
   */
  void fill( RealT value );

 private:
  /** @brief Build an owning wrapper whose vector residency is already known. */
  ParVectorView( mfem::HypreParVector* vec, MemorySpace memory_space );

  friend class ParVector;
};

/**
 * @brief Owning parallel vector with explicit host or device value storage.
 *
 * MemorySpace selects where the vector entries are stored.
 */
class ParVector : public ParVectorView {
 public:
  /** @brief Destroy the owned vector under its actual HYPRE memory location. */
  ~ParVector() override;

  /**
   * @brief Take ownership of an MFEM vector using its current residency.
   * @param vec Vector whose ownership is transferred.
   */
  explicit ParVector( mfem::HypreParVector* vec );

  /** @copydoc ParVector(mfem::HypreParVector*) */
  explicit ParVector( std::unique_ptr<mfem::HypreParVector> vec );

  /**
   * @brief Clone an MFEM parallel vector to a destination memory space.
   * @param memory_space Destination memory space for the independent copy.
   * @param vec Source vector.
   */
  ParVector( MemorySpace memory_space, const mfem::HypreParVector& vec );

  /** @copydoc ParVector(MemorySpace,const mfem::HypreParVector&) */
  ParVector( MemorySpace memory_space, mfem::HypreParVector& vec )
      : ParVector( memory_space, static_cast<const mfem::HypreParVector&>( vec ) )
  {
  }

  /**
   * @brief Forward arguments to an MFEM parallel-vector constructor in one memory space.
   * @tparam Args MFEM constructor argument types.
   * @param memory_space Concrete allocation location.
   * @param args MFEM constructor arguments.
   */
  template <typename... Args>
  ParVector( MemorySpace memory_space, Args&&... args ) : ParVectorView( nullptr, memory_space ), owned_vec_( nullptr )
  {
    detail::HypreMemory::ScopedActivation scoped_memory( memory_space );
    owned_vec_ = std::make_unique<mfem::HypreParVector>( std::forward<Args>( args )... );
    owned_vec_->UseDevice( detail::HypreMemory::usesDevice( memory_space ) );
    vec_ = owned_vec_.get();
    validateMemorySpace();
  }

  /**
   * @brief Move ownership and residency from another vector.
   * @param other Vector to move from.
   */
  ParVector( ParVector&& other ) noexcept;

  /**
   * @brief Replace this vector with another vector's ownership and residency.
   * @param other Vector to move from.
   * @return This vector.
   */
  ParVector& operator=( ParVector&& other ) noexcept;

  /**
   * @brief Copy a vector while preserving its residency.
   * @param other Vector to copy.
   */
  ParVector( const ParVector& other );

  /** @copydoc ParVector(const ParVector&) */
  ParVector( ParVector& other ) : ParVector( static_cast<const ParVector&>( other ) ) {}

  /**
   * @brief Replace this vector with a copy that preserves the source residency.
   * @param other Vector to copy.
   * @return This vector.
   */
  ParVector& operator=( const ParVector& other );

  /**
   * @brief Transfer the MFEM vector to the caller.
   *
   * In GPU builds, released vectors that own HYPRE entries switch to MFEM-owned entries. This lets MFEM redirect
   * the HYPRE data pointer when the caller's HYPRE memory policy changes without freeing the same buffer twice.
   *
   * @return Owned MFEM vector pointer, or null if the wrapper is empty.
   */
  mfem::HypreParVector* release();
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
  ParVector& divideInPlace( const ConstParVectorView& other, mfem::real_t tolerance = 1.0e-14 );
  /**
   * @brief Invert this vector component-wise in place.
   * @param tolerance Minimum entry magnitude accepted as nonzero.
   * @return This vector.
   */
  ParVector& inverseInPlace( mfem::real_t tolerance = 1.0e-14 );

 private:
  /** @brief Take ownership of an internally created vector whose residency is already known. */
  ParVector( MemorySpace memory_space, mfem::HypreParVector* vec );

  /** @copydoc ParVector(MemorySpace,mfem::HypreParVector*) */
  ParVector( MemorySpace memory_space, std::unique_ptr<mfem::HypreParVector> vec );

  friend class ConstParVectorView;
  friend class ParVectorView;
  friend class ConstParSparseMatView;
  friend class ParSparseMatView;

  /// Owning storage for the wrapped parallel vector.
  std::unique_ptr<mfem::HypreParVector> owned_vec_;
};

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_PARVECTOR_HPP_
