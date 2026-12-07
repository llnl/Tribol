// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_MATH_PARVECTOR_HPP_
#define SRC_SHARED_MATH_PARVECTOR_HPP_

#include "shared/config.hpp"
#include "shared/common/BasicTypes.hpp"
#include "shared/math/HyprePolicy.hpp"

#include <memory>
#include <utility>

#include "mfem.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

class ParVector;
class ParSparseMatView;

/**
 * @brief Non-owning parallel-vector access using its detected residency and selected execution mode.
 *
 * Borrowing never moves vector data. Algebra validates both operands and never migrates either one implicitly.
 */
class ParVectorView {
 public:
  /**
   * @brief Wrap an MFEM parallel vector using the canonical policy for its current residency.
   * @param vector Vector to borrow without moving its data.
   */
  explicit ParVectorView( mfem::HypreParVector& vector );

  /**
   * @brief Wrap an MFEM parallel vector with a caller-selected execution mode.
   *
   * The vector's current HYPRE memory location determines the policy memory space. The constructor rejects an
   * execution mode that is incompatible with that location.
   *
   * @param vector Vector to borrow without moving its data.
   * @param execution_mode Execution mode for wrapper-controlled operations.
   */
  ParVectorView( mfem::HypreParVector& vector, ExecutionMode execution_mode );

  /** @brief Preserve borrowed vector ownership when the view is destroyed. */
  virtual ~ParVectorView() = default;

  /**
   * @brief Access the MFEM vector for interoperability code.
   *
   * This escape hatch does not activate policy() and does not make raw numerical operations safe. If external code
   * changes vector residency, the next wrapper operation reports the stale policy before accessing numerical data.
   * @return Mutable access to the borrowed MFEM vector.
   */
  mfem::HypreParVector& get() { return *vec_; }
  /** @copydoc get() */
  const mfem::HypreParVector& get() const { return *vec_; }
  /** @copydoc get() */
  mfem::HypreParVector* operator->() { return vec_; }
  /** @copydoc get() */
  const mfem::HypreParVector* operator->() const { return vec_; }
  /**
   * @param i Local entry index.
   * @return Mutable entry at i.
   */
  mfem::real_t& operator[]( int i ) { return ( *vec_ )[i]; }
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
  /** @return Number of locally owned vector entries. */
  int size() const { return vec_->Size(); }
  /** @return Global maximum entry. */
  mfem::real_t max() const;
  /** @return Global minimum entry. */
  mfem::real_t min() const;

  /** @return Policy required for storage and operations on the wrapped vector. */
  const HyprePolicy& policy() const { return policy_; }
  /** @return Concrete memory space of the wrapped vector. */
  MemorySpace memorySpace() const { return policy_.memorySpace(); }
  /** @return Concrete execution mode for vector operations. */
  ExecutionMode executionMode() const { return policy_.executionMode(); }

  /**
   * @param other Vector with the same policy.
   * @return Global dot product with other.
   */
  mfem::real_t dot( const ParVectorView& other ) const;
  /**
   * @param other Vector with the same policy.
   * @return Owned component-wise product with other.
   */
  ParVector multiply( const ParVectorView& other ) const;
  /**
   * @brief Divide entries component-wise.
   * @param other Denominator vector using the same policy.
   * @param tolerance Minimum denominator magnitude accepted as nonzero.
   * @return Owned component-wise quotient.
   */
  ParVector divide( const ParVectorView& other, mfem::real_t tolerance = 1.0e-14 ) const;
  /**
   * @brief Invert entries component-wise.
   * @param tolerance Minimum entry magnitude accepted as nonzero.
   * @return Owned component-wise inverse.
   */
  ParVector inverse( mfem::real_t tolerance = 1.0e-14 ) const;
  /**
   * @brief Deep-copy this vector to another HYPRE policy.
   *
   * The result has independent ownership even when policy matches this vector, so matching policies still require a
   * data copy.
   * @param policy Destination storage and execution policy.
   * @return Independently owned vector using policy.
   */
  ParVector cloneTo( HyprePolicy policy ) const;

  /**
   * @brief Identify the policy of an existing MFEM HYPRE vector without moving its data.
   * @param vector Vector whose concrete HYPRE memory location is already established.
   * @return Canonical policy matching vector's actual storage. Host storage maps to Host/Sequential because HYPRE does
   * not record a Tribol host execution mode.
   */
  static HyprePolicy policyOf( const mfem::HypreParVector& vector );

  /**
   * @param lhs First vector.
   * @param rhs Second vector with the same policy.
   * @return Sum of lhs and rhs.
   */
  friend ParVector operator+( const ParVectorView& lhs, const ParVectorView& rhs );
  /**
   * @param lhs First vector.
   * @param rhs Second vector with the same policy.
   * @return Difference of lhs and rhs.
   */
  friend ParVector operator-( const ParVectorView& lhs, const ParVectorView& rhs );
  /**
   * @brief Scale every vector entry.
   * @param scalar Scale factor.
   * @return Owned vector with this view's policy.
   */
  ParVector operator*( RealT scalar ) const;
  /**
   * @param scalar Scale factor.
   * @param vec Vector to scale.
   * @return Owned scaled vector with vec's policy.
   */
  friend ParVector operator*( RealT scalar, const ParVectorView& vec );

 protected:
  friend class ParSparseMatView;

  /** @brief Report an error when the vector's actual memory location differs from policy_. */
  void validatePolicy() const;
  /**
   * @brief Validate both vectors and require identical policies.
   * @param other Second vector in an algebra operation.
   */
  void validateMatchingPolicy( const ParVectorView& other ) const;

  /// Borrowed vector used for all view operations.
  mfem::HypreParVector* vec_;
  /// Required storage and execution choices for vec_.
  HyprePolicy policy_;

 private:
  /**
   * @brief Build wrapper-owned objects with an already established policy.
   * @param vec Vector to wrap, or null while an owning wrapper constructs its vector.
   * @param policy Policy selected by the owning wrapper.
   */
  ParVectorView( mfem::HypreParVector* vec, HyprePolicy policy );

  friend class ParVector;
};

/** @brief Owning parallel vector with an explicit HYPRE policy. */
class ParVector : public ParVectorView {
 public:
  /** @brief Destroy the owned vector under its actual HYPRE memory location. */
  ~ParVector() override;

  /**
   * @brief Take ownership of an MFEM vector using the canonical policy for its current residency.
   * @param vec Vector whose ownership is transferred.
   */
  explicit ParVector( mfem::HypreParVector* vec );

  /**
   * @brief Take ownership of an MFEM vector with a caller-selected execution mode.
   * @param vec Vector whose ownership is transferred.
   * @param execution_mode Execution mode for wrapper-controlled operations.
   */
  ParVector( mfem::HypreParVector* vec, ExecutionMode execution_mode );

  /** @copydoc ParVector(mfem::HypreParVector*) */
  explicit ParVector( std::unique_ptr<mfem::HypreParVector> vec );

  /** @copydoc ParVector(mfem::HypreParVector*,ExecutionMode) */
  ParVector( std::unique_ptr<mfem::HypreParVector> vec, ExecutionMode execution_mode );

  /**
   * @brief Clone an MFEM parallel vector to a destination policy.
   * @param policy Destination policy for the independent copy.
   * @param vec Source vector.
   */
  ParVector( HyprePolicy policy, const mfem::HypreParVector& vec );

  /** @copydoc ParVector(HyprePolicy,const mfem::HypreParVector&) */
  ParVector( HyprePolicy policy, mfem::HypreParVector& vec )
      : ParVector( policy, static_cast<const mfem::HypreParVector&>( vec ) )
  {
  }

  /**
   * @brief Forward arguments to an MFEM parallel-vector constructor under policy.
   * @tparam Args MFEM constructor argument types.
   * @param policy Concrete allocation and execution choices.
   * @param args MFEM constructor arguments.
   */
  template <typename... Args>
  ParVector( HyprePolicy policy, Args&&... args ) : ParVectorView( nullptr, policy ), owned_vec_( nullptr )
  {
    HyprePolicy::ScopedActivation scoped_policy( policy );
    owned_vec_ = std::make_unique<mfem::HypreParVector>( std::forward<Args>( args )... );
    owned_vec_->UseDevice( policy.memorySpace() == MemorySpace::Device );
    vec_ = owned_vec_.get();
    validatePolicy();
  }

  /**
   * @brief Move ownership and policy from another vector.
   * @param other Vector to move from.
   */
  ParVector( ParVector&& other ) noexcept;

  /**
   * @brief Replace this vector with another vector's ownership and policy.
   * @param other Vector to move from.
   * @return This vector.
   */
  ParVector& operator=( ParVector&& other ) noexcept;

  /**
   * @brief Copy a vector while preserving its policy.
   * @param other Vector to copy.
   */
  ParVector( const ParVector& other );

  /** @copydoc ParVector(const ParVector&) */
  ParVector( ParVector& other ) : ParVector( static_cast<const ParVector&>( other ) ) {}

  /**
   * @brief Replace this vector with a copy that preserves the source policy.
   * @param other Vector to copy.
   * @return This vector.
   */
  ParVector& operator=( const ParVector& other );

  /** @return Owned MFEM vector pointer after transferring responsibility to the caller. */
  mfem::HypreParVector* release();
  /**
   * @param other Vector with the same policy.
   * @return This vector after addition.
   */
  ParVector& operator+=( const ParVectorView& other );
  /**
   * @param other Vector with the same policy.
   * @return This vector after subtraction.
   */
  ParVector& operator-=( const ParVectorView& other );
  /**
   * @brief Scale this vector in place.
   * @param scalar Scale factor.
   * @return This vector.
   */
  ParVector& operator*=( RealT scalar );
  /**
   * @param other Vector with the same policy.
   * @return This vector after component-wise multiplication.
   */
  ParVector& multiplyInPlace( const ParVectorView& other );
  /**
   * @brief Divide this vector component-wise in place.
   * @param other Denominator vector using the same policy.
   * @param tolerance Minimum denominator magnitude accepted as nonzero.
   * @return This vector.
   */
  ParVector& divideInPlace( const ParVectorView& other, mfem::real_t tolerance = 1.0e-14 );
  /**
   * @brief Invert this vector component-wise in place.
   * @param tolerance Minimum entry magnitude accepted as nonzero.
   * @return This vector.
   */
  ParVector& inverseInPlace( mfem::real_t tolerance = 1.0e-14 );

 private:
  /** @brief Take ownership of an internally created vector whose full policy is already known. */
  ParVector( HyprePolicy policy, mfem::HypreParVector* vec );

  /** @copydoc ParVector(HyprePolicy,mfem::HypreParVector*) */
  ParVector( HyprePolicy policy, std::unique_ptr<mfem::HypreParVector> vec );

  friend class ParVectorView;
  friend class ParSparseMatView;

  /// Owning storage for the wrapped parallel vector.
  std::unique_ptr<mfem::HypreParVector> owned_vec_;
};

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_PARVECTOR_HPP_
