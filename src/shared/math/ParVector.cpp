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
  auto* hypre_vec = static_cast<hypre_ParVector*>( *vec );
  return hypre_ParVectorMemoryLocation( hypre_vec );
}

mfem::HypreParVector& RequireVector( mfem::HypreParVector* vector )
{
  SLIC_ERROR_IF( vector == nullptr, "Cannot wrap a null MFEM HYPRE vector." );
  return *vector;
}

}  // namespace

ConstParVectorView::ConstParVectorView( const mfem::HypreParVector& vector )
    : ConstParVectorView( &vector, memorySpaceOf( vector ) )
{
}

ConstParVectorView::ConstParVectorView( const mfem::HypreParVector* vec, MemorySpace memory_space )
    : vec_( vec ), memory_space_( memory_space )
{
  validateMemorySpace();
}

ParVectorView::ParVectorView( mfem::HypreParVector& vector ) : ConstParVectorView( vector ) {}

ParVectorView::ParVectorView( mfem::HypreParVector* vec, MemorySpace memory_space )
    : ConstParVectorView( vec, memory_space )
{
}

MemorySpace ConstParVectorView::memorySpaceOf( const mfem::HypreParVector& vector )
{
  return detail::HypreMemory::fromLocation( GetVectorMemoryLocation( &vector ) );
}

void ConstParVectorView::validateMemorySpace() const
{
  if ( vec_ == nullptr ) {
    detail::HypreMemory::validate( memory_space_ );
    return;
  }
  SLIC_ERROR_IF( GetVectorMemoryLocation( vec_ ) != detail::HypreMemory::location( memory_space_ ),
                 "ParVector memory space does not match the active HYPRE vector data." );
}

void ConstParVectorView::validateMatchingMemorySpace( const ConstParVectorView& other ) const
{
  validateMemorySpace();
  other.validateMemorySpace();
  SLIC_ERROR_IF( memory_space_ != other.memory_space_, "ParVector operands require identical memory spaces." );
}

void ParVectorView::fill( RealT val )
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  get() = val;
}

mfem::real_t ConstParVectorView::max() const
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  return vec_->Max();
}

mfem::real_t ConstParVectorView::min() const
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
    : ParVectorView( &RequireVector( vec ), memory_space ), owned_vec_( vec )
{
}

ParVector::ParVector( MemorySpace memory_space, std::unique_ptr<mfem::HypreParVector> vec )
    : ParVectorView( &RequireVector( vec.get() ), memory_space ), owned_vec_( std::move( vec ) )
{
}

ParVector::ParVector( MemorySpace memory_space, const mfem::HypreParVector& vec )
    : ParVectorView( nullptr, memory_space )
{
  // HypreRead must use the input vector's memory space even when the copy will live in another space.
  const auto source_memory_space = ConstParVectorView::memorySpaceOf( vec );
  detail::HypreMemory::ScopedActivation source_memory( source_memory_space );
  vec.HypreRead();
  ConstParVectorView source( vec );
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

ParVector ConstParVectorView::cloneTo( MemorySpace memory_space ) const
{
  validateMemorySpace();
  {
    detail::HypreMemory::ScopedActivation source_memory( memory_space_ );
    vec_->HypreRead();
  }
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space );
  auto* source = static_cast<hypre_ParVector*>( *vec_ );
  auto* copy = hypre_ParVectorCloneDeep_v2( source, detail::HypreMemory::location( memory_space ) );
  return ParVector( memory_space, reinterpret_cast<HYPRE_ParVector>( copy ) );
}

mfem::HypreParVector* ParVector::release()
{
#if TRIBOL_HYPRE_GPU_EXECUTION_ENABLED
  if ( owned_vec_ && owned_vec_->GetOwnership() ) {
    auto* hypre_vector = static_cast<hypre_ParVector*>( *owned_vec_ );
    auto* local_vector = hypre_ParVectorLocalVector( hypre_vector );
    if ( hypre_VectorOwnsData( local_vector ) && hypre_VectorData( local_vector ) ) {
      const auto location = hypre_VectorMemoryLocation( local_vector );
      detail::HypreMemory::ScopedActivation scoped_memory( location );
      const int size = owned_vec_->Size();
      mfem::Memory<mfem::real_t> values( size, mfem::GetHypreMemoryType() );
      values.CopyFrom( owned_vec_->GetMemory(), size );
      values.UseDevice( owned_vec_->UseDevice() );
      auto* old_values = hypre_VectorData( local_vector );
      hypre_VectorOwnsData( local_vector ) = 0;
      owned_vec_->NewMemoryAndSize( values, size, true );
      owned_vec_->HypreRead();
      hypre_TFree( old_values, location );
    }
  }
#endif
  vec_ = nullptr;
  return owned_vec_.release();
}

ParVector operator+( const ConstParVectorView& lhs, const ConstParVectorView& rhs )
{
  lhs.validateMatchingMemorySpace( rhs );
  auto result = lhs.cloneTo( lhs.memory_space_ );
  result += rhs;
  return result;
}

ParVector operator-( const ConstParVectorView& lhs, const ConstParVectorView& rhs )
{
  lhs.validateMatchingMemorySpace( rhs );
  auto result = lhs.cloneTo( lhs.memory_space_ );
  result -= rhs;
  return result;
}

ParVector ConstParVectorView::operator*( RealT s ) const
{
  auto result = cloneTo( memory_space_ );
  result *= s;
  return result;
}

ParVector operator*( RealT s, const ConstParVectorView& vec ) { return vec * s; }

ParVector& ParVector::operator+=( const ConstParVectorView& other )
{
  validateMatchingMemorySpace( other );
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  get().Add( 1.0, other.get() );
  return *this;
}

ParVector& ParVector::operator-=( const ConstParVectorView& other )
{
  validateMatchingMemorySpace( other );
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  get().Add( -1.0, other.get() );
  return *this;
}

ParVector& ParVector::operator*=( RealT s )
{
  validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  get() *= s;
  return *this;
}

mfem::real_t ConstParVectorView::dot( const ConstParVectorView& other ) const
{
  validateMatchingMemorySpace( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  return mfem::InnerProduct( vec_->GetComm(), static_cast<const mfem::Vector&>( *vec_ ),
                             static_cast<const mfem::Vector&>( *other.vec_ ) );
}

ParVector ConstParVectorView::multiply( const ConstParVectorView& other ) const
{
  auto result = cloneTo( memory_space_ );
  result.multiplyInPlace( other );
  return result;
}

ParVector ConstParVectorView::divide( const ConstParVectorView& other, mfem::real_t tol ) const
{
  auto result = cloneTo( memory_space_ );
  result.divideInPlace( other, tol );
  return result;
}

ParVector ConstParVectorView::inverse( mfem::real_t tol ) const
{
  auto result = cloneTo( memory_space_ );
  result.inverseInPlace( tol );
  return result;
}

ParVector& ParVector::multiplyInPlace( const ConstParVectorView& other )
{
  validateMatchingMemorySpace( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  const int size = get().Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    auto values = get().ReadWrite( use_device );
    auto other_values = other.get().Read( use_device );
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) { values[i] *= other_values[i]; } );
  }
  return *this;
}

ParVector& ParVector::divideInPlace( const ConstParVectorView& other, mfem::real_t tol )
{
  validateMatchingMemorySpace( other );
  SLIC_ASSERT( vec_->Size() == other.get().Size() );
  const int size = get().Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    auto values = get().ReadWrite( use_device );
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
  const int size = get().Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    auto values = get().ReadWrite( use_device );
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
