// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/math/ParVector.hpp"

#include <_hypre_parcsr_mv.h>

#include "axom/slic.hpp"

namespace shared {

#ifdef TRIBOL_USE_MPI

namespace {

HYPRE_MemoryLocation GetVectorMemoryLocation( const mfem::HypreParVector* vec )
{
  if ( vec == nullptr ) {
    return HYPRE_MEMORY_UNDEFINED;
  }
  auto* hypre_vec = static_cast<hypre_ParVector*>( *const_cast<mfem::HypreParVector*>( vec ) );
  return hypre_ParVectorMemoryLocation( hypre_vec );
}

mfem::HypreParVector& RequireVector( mfem::HypreParVector* vector )
{
  SLIC_ERROR_IF( vector == nullptr, "Cannot wrap a null MFEM HYPRE vector." );
  return *vector;
}

}  // namespace

ParVectorView::ParVectorView( mfem::HypreParVector& vector ) : ParVectorView( &vector, policyOf( vector ) ) {}

ParVectorView::ParVectorView( mfem::HypreParVector& vector, ExecutionMode execution_mode )
    : ParVectorView( &vector, HyprePolicy( policyOf( vector ).memorySpace(), execution_mode ) )
{
}

ParVectorView::ParVectorView( mfem::HypreParVector* vec, HyprePolicy policy ) : vec_( vec ), policy_( policy )
{
  validatePolicy();
}

HyprePolicy ParVectorView::policyOf( const mfem::HypreParVector& vector )
{
  return HyprePolicy::fromHypreMemoryLocation( GetVectorMemoryLocation( &vector ) );
}

void ParVectorView::validatePolicy() const
{
  if ( vec_ != nullptr ) {
    SLIC_ERROR_IF( GetVectorMemoryLocation( vec_ ) != policy_.hypreMemoryLocation(),
                   "ParVector policy does not match the active HYPRE vector data." );
  }
}

void ParVectorView::validateMatchingPolicy( const ParVectorView& other ) const
{
  validatePolicy();
  other.validatePolicy();
  SLIC_ERROR_IF( policy_ != other.policy_, "ParVector operands require identical HYPRE policies." );
}

void ParVectorView::fill( RealT val )
{
  validatePolicy();
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  *vec_ = val;
}

mfem::real_t ParVectorView::max() const
{
  validatePolicy();
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  return vec_->Max();
}

mfem::real_t ParVectorView::min() const
{
  validatePolicy();
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  return vec_->Min();
}

ParVector::~ParVector()
{
  if ( owned_vec_ ) {
    const auto memory_location = GetVectorMemoryLocation( owned_vec_.get() );
    const auto execution_policy = memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
    HyprePolicy::ScopedActivation scoped_policy( memory_location, execution_policy );
    owned_vec_.reset();
    vec_ = nullptr;
  }
}

ParVector::ParVector( mfem::HypreParVector* vec ) : ParVectorView( RequireVector( vec ) ), owned_vec_( vec ) {}

ParVector::ParVector( mfem::HypreParVector* vec, ExecutionMode execution_mode )
    : ParVectorView( RequireVector( vec ), execution_mode ), owned_vec_( vec )
{
}

ParVector::ParVector( std::unique_ptr<mfem::HypreParVector> vec )
    : ParVectorView( RequireVector( vec.get() ) ), owned_vec_( std::move( vec ) )
{
}

ParVector::ParVector( std::unique_ptr<mfem::HypreParVector> vec, ExecutionMode execution_mode )
    : ParVectorView( RequireVector( vec.get() ), execution_mode ), owned_vec_( std::move( vec ) )
{
}

ParVector::ParVector( HyprePolicy policy, mfem::HypreParVector* vec ) : ParVectorView( vec, policy ), owned_vec_( vec )
{
}

ParVector::ParVector( HyprePolicy policy, std::unique_ptr<mfem::HypreParVector> vec )
    : ParVectorView( vec.get(), policy ), owned_vec_( std::move( vec ) )
{
}

ParVector::ParVector( HyprePolicy policy, const mfem::HypreParVector& vec ) : ParVectorView( nullptr, policy )
{
  const auto source_policy = ParVectorView::policyOf( vec );
  HyprePolicy::ScopedActivation source_activation( source_policy );
  vec.HypreRead();
  ParVectorView source( const_cast<mfem::HypreParVector&>( vec ), source_policy.executionMode() );
  *this = source.cloneTo( policy );
}

ParVector::ParVector( ParVector&& other ) noexcept
    : ParVectorView( other.owned_vec_.get(), other.policy_ ), owned_vec_( std::move( other.owned_vec_ ) )
{
  other.vec_ = nullptr;
}

ParVector& ParVector::operator=( ParVector&& other ) noexcept
{
  if ( this != &other ) {
    if ( owned_vec_ ) {
      const auto memory_location = GetVectorMemoryLocation( owned_vec_.get() );
      const auto execution_policy = memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
      HyprePolicy::ScopedActivation scoped_policy( memory_location, execution_policy );
      owned_vec_.reset();
    }
    owned_vec_ = std::move( other.owned_vec_ );
    vec_ = owned_vec_.get();
    policy_ = other.policy_;
    other.vec_ = nullptr;
  }
  return *this;
}

ParVector::ParVector( const ParVector& other ) : ParVectorView( nullptr, other.policy_ )
{
  *this = other.cloneTo( other.policy_ );
}

ParVector& ParVector::operator=( const ParVector& other )
{
  if ( this != &other ) {
    *this = other.cloneTo( other.policy_ );
  }
  return *this;
}

ParVector ParVectorView::cloneTo( HyprePolicy policy ) const
{
  validatePolicy();
  HyprePolicy::ScopedActivation scoped_policy( policy );
  auto* source = static_cast<hypre_ParVector*>( *vec_ );
  auto* copy = hypre_ParVectorCloneDeep_v2( source, policy.hypreMemoryLocation() );
  return ParVector( policy, new mfem::HypreParVector( reinterpret_cast<HYPRE_ParVector>( copy ) ) );
}

mfem::HypreParVector* ParVector::release()
{
  vec_ = nullptr;
  return owned_vec_.release();
}

ParVector operator+( const ParVectorView& lhs, const ParVectorView& rhs )
{
  lhs.validateMatchingPolicy( rhs );
  auto result = lhs.cloneTo( lhs.policy_ );
  result += rhs;
  return result;
}

ParVector operator-( const ParVectorView& lhs, const ParVectorView& rhs )
{
  lhs.validateMatchingPolicy( rhs );
  auto result = lhs.cloneTo( lhs.policy_ );
  result -= rhs;
  return result;
}

ParVector ParVectorView::operator*( RealT s ) const
{
  auto result = cloneTo( policy_ );
  result *= s;
  return result;
}

ParVector operator*( RealT s, const ParVectorView& vec ) { return vec * s; }

ParVector& ParVector::operator+=( const ParVectorView& other )
{
  validateMatchingPolicy( other );
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  vec_->Add( 1.0, other.get() );
  return *this;
}

ParVector& ParVector::operator-=( const ParVectorView& other )
{
  validateMatchingPolicy( other );
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  vec_->Add( -1.0, other.get() );
  return *this;
}

ParVector& ParVector::operator*=( RealT s )
{
  validatePolicy();
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  *vec_ *= s;
  return *this;
}

mfem::real_t ParVectorView::dot( const ParVectorView& other ) const
{
  validateMatchingPolicy( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  HyprePolicy::ScopedActivation scoped_policy( policy_ );
  return mfem::InnerProduct( vec_, other.vec_ );
}

ParVector ParVectorView::multiply( const ParVectorView& other ) const
{
  auto result = cloneTo( policy_ );
  result.multiplyInPlace( other );
  return result;
}

ParVector ParVectorView::divide( const ParVectorView& other, mfem::real_t tol ) const
{
  auto result = cloneTo( policy_ );
  result.divideInPlace( other, tol );
  return result;
}

ParVector ParVectorView::inverse( mfem::real_t tol ) const
{
  auto result = cloneTo( policy_ );
  result.inverseInPlace( tol );
  return result;
}

ParVector& ParVector::multiplyInPlace( const ParVectorView& other )
{
  validateMatchingPolicy( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  const int size = vec_->Size();
  if ( size > 0 ) {
    const bool use_device = memorySpace() == MemorySpace::Device;
    auto values = vec_->ReadWrite( use_device );
    auto other_values = other.get().Read( use_device );
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) { values[i] *= other_values[i]; } );
  }
  return *this;
}

ParVector& ParVector::divideInPlace( const ParVectorView& other, mfem::real_t tol )
{
  validateMatchingPolicy( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  const int size = vec_->Size();
  if ( size > 0 ) {
    const bool use_device = memorySpace() == MemorySpace::Device;
    auto values = vec_->ReadWrite( use_device );
    auto other_values = other.get().Read( use_device );
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) {
      if ( std::abs( other_values[i] ) > tol ) {
        values[i] /= other_values[i];
      }
    } );
  }
  return *this;
}

ParVector& ParVector::inverseInPlace( mfem::real_t tol )
{
  validatePolicy();
  const int size = vec_->Size();
  if ( size > 0 ) {
    const bool use_device = memorySpace() == MemorySpace::Device;
    auto values = vec_->ReadWrite( use_device );
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) {
      if ( std::abs( values[i] ) > tol ) {
        values[i] = 1.0 / values[i];
      }
    } );
  }
  return *this;
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared
