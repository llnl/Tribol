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

ParVectorView::ParVectorView( mfem::HypreParVector& vector ) : ParVectorView( &vector, memorySpaceOf( vector ) ) {}

ParVectorView::ParVectorView( mfem::HypreParVector* vec, MemorySpace memory_space )
    : vec_( vec ), memory_space_( memory_space )
{
  validateMemorySpace();
}

MemorySpace ParVectorView::memorySpaceOf( const mfem::HypreParVector& vector )
{
  return detail::HypreMemory::fromLocation( GetVectorMemoryLocation( &vector ) );
}

void ParVectorView::validateMemorySpace() const
{
  if ( vec_ == nullptr ) {
    detail::HypreMemory::validate( memory_space_ );
    return;
  }
  SLIC_ERROR_IF( GetVectorMemoryLocation( vec_ ) != detail::HypreMemory::location( memory_space_ ),
                 "ParVector memory space does not match the active HYPRE vector data." );
}

void ParVectorView::validateMatchingMemorySpace( const ParVectorView& other ) const
{
  validateMemorySpace();
  other.validateMemorySpace();
  SLIC_ERROR_IF( memory_space_ != other.memory_space_, "ParVector operands require identical memory spaces." );
}

void ParVectorView::fill( RealT val )
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  *vec_ = val;
}

mfem::real_t ParVectorView::max() const
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  return vec_->Max();
}

mfem::real_t ParVectorView::min() const
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  return vec_->Min();
}

ParVector::~ParVector()
{
  if ( owned_vec_ ) {
    const auto memory_location = GetVectorMemoryLocation( owned_vec_.get() );
    detail::HypreMemory::ScopedActivation scoped_memory( memory_location );
    owned_vec_.reset();
    vec_ = nullptr;
  }
}

ParVector::ParVector( mfem::HypreParVector* vec ) : ParVectorView( RequireVector( vec ) ), owned_vec_( vec ) {}

ParVector::ParVector( std::unique_ptr<mfem::HypreParVector> vec )
    : ParVectorView( RequireVector( vec.get() ) ), owned_vec_( std::move( vec ) )
{
}

ParVector::ParVector( MemorySpace memory_space, mfem::HypreParVector* vec )
    : ParVectorView( vec, memory_space ), owned_vec_( vec )
{
}

ParVector::ParVector( MemorySpace memory_space, std::unique_ptr<mfem::HypreParVector> vec )
    : ParVectorView( vec.get(), memory_space ), owned_vec_( std::move( vec ) )
{
}

ParVector::ParVector( MemorySpace memory_space, const mfem::HypreParVector& vec )
    : ParVectorView( nullptr, memory_space )
{
  vec.HypreRead();
  ParVectorView source( const_cast<mfem::HypreParVector&>( vec ) );
  *this = source.cloneTo( memory_space );
}

ParVector::ParVector( ParVector&& other ) noexcept
    : ParVectorView( other.owned_vec_.get(), other.memory_space_ ), owned_vec_( std::move( other.owned_vec_ ) )
{
  other.vec_ = nullptr;
}

ParVector& ParVector::operator=( ParVector&& other ) noexcept
{
  if ( this != &other ) {
    if ( owned_vec_ ) {
      const auto memory_location = GetVectorMemoryLocation( owned_vec_.get() );
      detail::HypreMemory::ScopedActivation scoped_memory( memory_location );
      owned_vec_.reset();
    }
    owned_vec_ = std::move( other.owned_vec_ );
    vec_ = owned_vec_.get();
    memory_space_ = other.memory_space_;
    other.vec_ = nullptr;
  }
  return *this;
}

ParVector::ParVector( const ParVector& other ) : ParVectorView( nullptr, other.memory_space_ )
{
  *this = other.cloneTo( other.memory_space_ );
}

ParVector& ParVector::operator=( const ParVector& other )
{
  if ( this != &other ) {
    *this = other.cloneTo( other.memory_space_ );
  }
  return *this;
}

ParVector ParVectorView::cloneTo( MemorySpace memory_space ) const
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space );
  auto* source = static_cast<hypre_ParVector*>( *vec_ );
  auto* copy = hypre_ParVectorCloneDeep_v2( source, detail::HypreMemory::location( memory_space ) );
  return ParVector( memory_space, new mfem::HypreParVector( reinterpret_cast<HYPRE_ParVector>( copy ) ) );
}

mfem::HypreParVector* ParVector::release()
{
  vec_ = nullptr;
  return owned_vec_.release();
}

ParVector operator+( const ParVectorView& lhs, const ParVectorView& rhs )
{
  lhs.validateMatchingMemorySpace( rhs );
  auto result = lhs.cloneTo( lhs.memory_space_ );
  result += rhs;
  return result;
}

ParVector operator-( const ParVectorView& lhs, const ParVectorView& rhs )
{
  lhs.validateMatchingMemorySpace( rhs );
  auto result = lhs.cloneTo( lhs.memory_space_ );
  result -= rhs;
  return result;
}

ParVector ParVectorView::operator*( RealT s ) const
{
  auto result = cloneTo( memory_space_ );
  result *= s;
  return result;
}

ParVector operator*( RealT s, const ParVectorView& vec ) { return vec * s; }

ParVector& ParVector::operator+=( const ParVectorView& other )
{
  validateMatchingMemorySpace( other );
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  vec_->Add( 1.0, other.get() );
  return *this;
}

ParVector& ParVector::operator-=( const ParVectorView& other )
{
  validateMatchingMemorySpace( other );
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  vec_->Add( -1.0, other.get() );
  return *this;
}

ParVector& ParVector::operator*=( RealT s )
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  *vec_ *= s;
  return *this;
}

mfem::real_t ParVectorView::dot( const ParVectorView& other ) const
{
  validateMatchingMemorySpace( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  return mfem::InnerProduct( vec_, other.vec_ );
}

ParVector ParVectorView::multiply( const ParVectorView& other ) const
{
  auto result = cloneTo( memory_space_ );
  result.multiplyInPlace( other );
  return result;
}

ParVector ParVectorView::divide( const ParVectorView& other, mfem::real_t tol ) const
{
  auto result = cloneTo( memory_space_ );
  result.divideInPlace( other, tol );
  return result;
}

ParVector ParVectorView::inverse( mfem::real_t tol ) const
{
  auto result = cloneTo( memory_space_ );
  result.inverseInPlace( tol );
  return result;
}

ParVector& ParVector::multiplyInPlace( const ParVectorView& other )
{
  validateMatchingMemorySpace( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  const int size = vec_->Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    auto values = vec_->ReadWrite( use_device );
    auto other_values = other.get().Read( use_device );
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) { values[i] *= other_values[i]; } );
  }
  return *this;
}

ParVector& ParVector::divideInPlace( const ParVectorView& other, mfem::real_t tol )
{
  validateMatchingMemorySpace( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  const int size = vec_->Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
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
  validateMemorySpace();
  const int size = vec_->Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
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
