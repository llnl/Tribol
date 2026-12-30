// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/math/ParVector.hpp"
#include "shared/math/ParSparseMat.hpp"

#include <cmath>
#include <algorithm>
#include <_hypre_parcsr_mv.h>

#include "axom/slic.hpp"
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
#include <thrust/execution_policy.h>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/transform_reduce.h>
#endif

namespace shared {

#ifdef TRIBOL_USE_MPI

namespace {

HYPRE_MemoryLocation GetVectorMemoryLocation( const mfem::HypreParVector* vec )
{
  if ( vec == nullptr ) {
    return HYPRE_MEMORY_UNDEFINED;
  }
  auto* hypre_vec = static_cast<hypre_ParVector*>( *vec );
  return hypre_vec ? hypre_ParVectorMemoryLocation( hypre_vec ) : HYPRE_MEMORY_UNDEFINED;
}

mfem::HypreParVector& RequireVector( mfem::HypreParVector* vector )
{
  detail::requireHypre( vector && GetVectorMemoryLocation( vector ) != HYPRE_MEMORY_UNDEFINED,
                        "An initialized MFEM HYPRE vector is required." );
  return *vector;
}

mfem::ParFiniteElementSpace& RequireSpace( mfem::ParFiniteElementSpace* fes )
{
  detail::requireHypre( fes != nullptr, "A valid parallel finite element space is required." );
  return *fes;
}

/// Memory class required by a kernel, including for ordinary MFEM vectors with their own allocation type.
mfem::MemoryClass entryMemoryClass( bool device )
{
  return device ? mfem::MemoryClass::DEVICE : mfem::MemoryClass::HOST;
}

/// Access the actual HYPRE allocation, including when managed memory is used by HYPRE alone.
mfem::MemoryClass hypreEntryMemoryClass( MemorySpace space )
{
#ifdef TRIBOL_USE_UMPIRE
  if ( space == MemorySpace::Unified ) {
    return mfem::MemoryClass::MANAGED;
  }
#endif
  return entryMemoryClass( space != MemorySpace::Host );
}

/**
 * @brief Reduce the local vector entries to a host scalar.
 * @tparam ValueAt Function that computes a scalar for one entry.
 * @tparam Combine Binary reduction operation.
 * @param use_device Whether the entries reside on the GPU.
 * @param size Number of local entries.
 * @param initial Reduction identity, also returned for an empty partition.
 * @param value_at Computes the contribution at a local index.
 * @param combine Combines two contributions.
 */
template <typename ValueAt, typename Combine>
RealT reduceEntries( bool use_device, int size, RealT initial, ValueAt value_at, Combine combine )
{
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  if ( use_device && size > 0 ) {
    // MFEM kernels and HYPRE matrix products can write these entries on different streams. The legacy default
    // stream waits for their earlier work, so the reduction reads the completed vector.
#ifdef TRIBOL_USE_CUDA
    const auto policy = thrust::cuda::par.on( cudaStreamLegacy );
#elif defined( TRIBOL_USE_HIP )
    const auto policy = thrust::hip::par.on( nullptr );
#endif
    const auto first = thrust::make_counting_iterator( 0 );
    return thrust::transform_reduce( policy, first, first + size, value_at, initial, combine );
  }
#else
  TRIBOL_UNUSED_VAR( use_device );
#endif
  for ( int i = 0; i < size; ++i ) {
    initial = combine( initial, value_at( i ) );
  }
  return initial;
}

/** @brief Sum the contributions in the vector's memory space.
 * @tparam ValueAt Function that computes one contribution.
 * @param use_device Whether the entries reside on the GPU.
 * @param size Number of local entries.
 * @param value_at Computes the contribution at a local index.
 */
template <typename ValueAt>
RealT sumEntries( bool use_device, int size, ValueAt value_at )
{
  return reduceEntries( use_device, size, 0.0, value_at, [] TRIBOL_HOST_DEVICE( RealT a, RealT b ) { return a + b; } );
}

/** @brief Find the largest local contribution.
 * @tparam ValueAt Function that computes one contribution.
 * @param use_device Whether the entries reside on the GPU.
 * @param size Number of local entries.
 * @param initial Lower bound, also returned for an empty partition.
 * @param value_at Computes the contribution at a local index.
 */
template <typename ValueAt>
RealT maxEntry( bool use_device, int size, RealT initial, ValueAt value_at )
{
  return reduceEntries( use_device, size, initial, value_at,
                        [] TRIBOL_HOST_DEVICE( RealT a, RealT b ) { return std::fmax( a, b ); } );
}

}  // namespace

MemorySpace activeHypreMemorySpace() { return detail::HypreMemory::fromLocation( mfem::GetHypreMemoryLocation() ); }

ConstParVectorView::ConstParVectorView( const mfem::HypreParVector& vector )
    : ConstParVectorView( &vector, memorySpaceOf( vector ) )
{
  detail::HypreMemory::validateForAlgebra( memory_space_ );
}

ConstParVectorView::ConstParVectorView( const mfem::HypreParVector* vec, MemorySpace memory_space )
    : vec_( vec ), memory_space_( memory_space )
{
  validateMemorySpace();
}

ParVectorView::ParVectorView( mfem::HypreParVector& object ) : ParVectorView( &object, memorySpaceOf( object ) )
{
  detail::HypreMemory::validateForAlgebra( memory_space_ );
}

MemorySpace ConstParVectorView::memorySpaceOf( const mfem::HypreParVector& vector )
{
  return detail::HypreMemory::fromLocation( GetVectorMemoryLocation( &vector ) );
}

bool ConstParVectorView::canAccess( MemorySpace space ) const
{
  if ( !vec_ || !detail::HypreMemory::supported( space ) || memory_space_ != space ) {
    return false;
  }
  return detail::HypreMemory::spaceOfLocation( GetVectorMemoryLocation( vec_ ) ) == space;
}

bool ConstParVectorView::compatible( ConstParVectorView other ) const
{
  return canAccess( memory_space_ ) && other.canAccess( memory_space_ ) && partition() == other.partition();
}

ParVector ConstParVectorView::makeCompatibleVector() const
{
  validateMemorySpace();
  return ParVector( memory_space_, comm(), vec_->GlobalSize(), const_cast<HYPRE_BigInt*>( vec_->Partitioning() ) );
}

void ConstParVectorView::addTo( mfem::Vector& output, RealT scale ) const
{
  if ( !canAccess( memory_space_ ) || output.Size() != localSize() ) {
    SLIC_ERROR( "Incompatible MFEM vector output." );
    return;
  }
  const bool device = detail::HypreMemory::usesDevice( memory_space_ );
  const auto x = read();
  auto* y = output.GetMemory().ReadWrite( entryMemoryClass( device ), localSize() );
  mfem::forall_switch( device, localSize(), [=] TRIBOL_HOST_DEVICE( int i ) { y[i] += scale * x[i]; } );
}

void ConstParVectorView::copyTo( mfem::Vector& output ) const
{
  if ( !canAccess( memory_space_ ) || output.Size() != localSize() ) {
    SLIC_ERROR( "Incompatible MFEM vector output." );
    return;
  }
  const bool device = detail::HypreMemory::usesDevice( memory_space_ );
  const auto x = read();
  auto* y = output.GetMemory().Write( entryMemoryClass( device ), localSize() );
  mfem::forall_switch( device, localSize(), [=] TRIBOL_HOST_DEVICE( int i ) { y[i] = x[i]; } );
}

mfem::Vector ConstParVectorView::copyLocal() const
{
  mfem::Vector output( localSize() );
  copyTo( output );
  return output;
}

std::optional<detail::HypreMemory::ScopedActivation> ConstParVectorView::activateMatrixPolicy(
    const mfem::Operator& op )
{
  // MFEM wraps the vector entries using the active HYPRE memory class. It must match the matrix's CSR arrays.
  if ( const auto* matrix = dynamic_cast<const mfem::HypreParMatrix*>( &op ) ) {
    return std::optional<detail::HypreMemory::ScopedActivation>( std::in_place,
                                                                 ConstParSparseMatView::memorySpaceOf( *matrix ) );
  }
  return std::nullopt;
}

void ConstParVectorView::setFromTrueDofs( mfem::ParGridFunction& field ) const
{
  const auto* fes = field.ParFESpace();
  if ( !canAccess( memory_space_ ) || !fes ||
       partition() != detail::HyprePartition{ fes->GetComm(), fes->GlobalTrueVSize(), fes->GetTrueDofOffsets() } ) {
    SLIC_ERROR( "Incompatible field true DOF partition." );
    return;
  }
  const auto policy = activateMatrixPolicy( *fes->GetProlongationMatrix() );
  field.SetFromTrueDofs( *vec_ );
}

void ConstParVectorView::applyLocalOperator( const mfem::Operator& op, mfem::Vector& output ) const
{
  if ( !canAccess( memory_space_ ) || op.Width() != localSize() || op.Height() != output.Size() ) {
    SLIC_ERROR( "Incompatible local MFEM operator dimensions." );
    return;
  }
  const auto policy = activateMatrixPolicy( op );
  op.Mult( *vec_, output );
}

void ConstParVectorView::validateMemorySpace() const
{
  detail::requireHypre( canAccess( memory_space_ ), "ParVector requires live storage in the recorded memory space." );
}

void ConstParVectorView::validateMatchingMemorySpace( const ConstParVectorView& other ) const
{
  detail::requireHypre( compatible( other ), "ParVector operands require matching memory spaces and partitions." );
}

Array1DView<const RealT> ConstParVectorView::read() const
{
  validateMemorySpace();
  return { vec_->GetMemory().Read( hypreEntryMemoryClass( memory_space_ ), localSize() ), localSize() };
}

Array1DView<RealT> ParVectorView::write()
{
  asConst().validateMemorySpace();
  return { get().GetMemory().Write( hypreEntryMemoryClass( memory_space_ ), localSize() ), localSize() };
}

Array1DView<RealT> ParVectorView::readWrite()
{
  asConst().validateMemorySpace();
  return { get().GetMemory().ReadWrite( hypreEntryMemoryClass( memory_space_ ), localSize() ), localSize() };
}

void ParVectorView::fill( RealT val )
{
  asConst().validateMemorySpace();
  auto entries = write();
  mfem::forall_switch( detail::HypreMemory::usesDevice( memory_space_ ), localSize(),
                       [=] TRIBOL_HOST_DEVICE( int i ) { entries[i] = val; } );
}

void ParVectorView::copyFrom( const mfem::Vector& values )
{
  if ( values.Size() != localSize() ) {
    SLIC_ERROR( "Local input size must match the parallel vector partition." );
    return;
  }
  asConst().validateMemorySpace();
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space_ );
  get().GetMemory().CopyFrom( values.GetMemory(), localSize() );
}

RealT ConstParVectorView::localMax() const
{
  validateMemorySpace();
  auto values = read();
  return maxEntry( detail::HypreMemory::usesDevice( memory_space_ ), localSize(),
                   -std::numeric_limits<RealT>::infinity(), [=] TRIBOL_HOST_DEVICE( int i ) { return values[i]; } );
}

RealT ConstParVectorView::localMin() const
{
  validateMemorySpace();
  auto values = read();
  return reduceEntries(
      detail::HypreMemory::usesDevice( memory_space_ ), localSize(), std::numeric_limits<RealT>::infinity(),
      [=] TRIBOL_HOST_DEVICE( int i ) { return values[i]; },
      [] TRIBOL_HOST_DEVICE( RealT a, RealT b ) { return std::fmin( a, b ); } );
}

RealT ConstParVectorView::globalMax() const
{
  RealT result = localMax();
  MPI_Allreduce( MPI_IN_PLACE, &result, 1, HYPRE_MPI_REAL, MPI_MAX, comm() );
  return result;
}

RealT ConstParVectorView::globalMin() const
{
  RealT result = localMin();
  MPI_Allreduce( MPI_IN_PLACE, &result, 1, HYPRE_MPI_REAL, MPI_MIN, comm() );
  return result;
}

void detail::HypreVectorDeleter::operator()( mfem::HypreParVector* object ) const noexcept
{
  if ( object ) {
    auto* raw = static_cast<hypre_ParVector*>( *object );
    if ( raw ) {
      HypreMemory::ScopedActivation policy( GetVectorMemoryLocation( object ) );
      delete object;
    } else {
      delete object;
    }
  }
}

ParVector::ParVector( std::unique_ptr<mfem::HypreParVector> vec ) : ParVector( HypreVectorHandle( vec.release() ) ) {}

ParVector::ParVector( HypreVectorHandle vec )
    : memory_space_( memorySpaceOf( RequireVector( vec.get() ) ) ), owned_vec_( std::move( vec ) )
{
  const auto* vector = static_cast<hypre_ParVector*>( *owned_vec_ );
  detail::requireHypre( owned_vec_->GetOwnership() && hypre_ParVectorOwnsData( vector ) &&
                            hypre_VectorOwnsData( hypre_ParVectorLocalVector( vector ) ),
                        "Use ParVectorView for a non-owning MFEM vector." );
  detail::HypreMemory::ScopedActivation policy( memory_space_ );
  owned_vec_->HypreRead();
  owned_vec_->UseDevice( detail::HypreMemory::usesDevice( memory_space_ ) );
}

ParVector::ParVector( MemorySpace memory_space, HypreVectorHandle vec )
    : memory_space_( memory_space ), owned_vec_( std::move( vec ) )
{
  owned_vec_->UseDevice( detail::HypreMemory::usesDevice( memory_space ) );
  asConst().validateMemorySpace();
}

ParVector::ParVector( MemorySpace memory_space, const mfem::HypreParVector& vec )
    : ParVector( ConstParVectorView( vec ).cloneTo( memory_space ) )
{
}

ParVector::ParVector( MemorySpace space, MPI_Comm comm, HYPRE_BigInt global_size, HYPRE_BigInt* starts )
    : memory_space_( space )
{
  detail::requireHypre( comm != MPI_COMM_NULL && starts && global_size >= 0, "Invalid vector partition." );
  int rank = 0;
  if ( !HYPRE_AssumedPartitionCheck() ) {
    MPI_Comm_rank( comm, &rank );
  }
  detail::requireHypre( starts[rank] >= 0 && starts[rank + 1] >= starts[rank] && starts[rank + 1] <= global_size &&
                            starts[rank + 1] - starts[rank] <= std::numeric_limits<int>::max(),
                        "Invalid local vector interval." );
  detail::HypreMemory::ScopedActivation policy( space );
  owned_vec_.reset( new mfem::HypreParVector( comm, global_size, starts ) );
#if MFEM_HYPRE_VERSION <= 22200
  // Older HYPRE versions reference the caller's partition array. Transfer a private copy to HYPRE.
  int num_ranks = 1;
  MPI_Comm_size( comm, &num_ranks );
  const int num_offsets = HYPRE_AssumedPartitionCheck() ? 2 : num_ranks + 1;
  auto* vector = static_cast<hypre_ParVector*>( *owned_vec_ );
  auto* offsets = hypre_TAlloc( HYPRE_BigInt, num_offsets, HYPRE_MEMORY_HOST );
  std::copy_n( starts, num_offsets, offsets );
  hypre_ParVectorPartitioning( vector ) = offsets;
  hypre_ParVectorSetPartitioningOwner( vector, 1 );
#endif
  owned_vec_->UseDevice( detail::HypreMemory::usesDevice( space ) );
  asConst().validateMemorySpace();
}

ParVector::ParVector( MemorySpace space, mfem::ParFiniteElementSpace* fes )
    : ParVector( space, RequireSpace( fes ).GetComm(), RequireSpace( fes ).GlobalTrueVSize(),
                 RequireSpace( fes ).GetTrueDofOffsets() )
{
}

ParVector::ParVector( MemorySpace space, const mfem::HypreParMatrix& matrix, int transpose )
    : ParVector( space, matrix.GetComm(), transpose ? matrix.GetGlobalNumRows() : matrix.GetGlobalNumCols(),
                 transpose ? matrix.GetRowStarts() : matrix.GetColStarts() )
{
}

ParVector::ParVector( const ParVector& other ) : memory_space_( other.memory_space_ )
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
  // A host write can leave the device entries stale. Synchronize before HYPRE reads the original allocation.
  {
    detail::HypreMemory::ScopedActivation source_memory( memory_space_ );
    vec_->HypreRead();
  }
  detail::HypreMemory::ScopedActivation scoped_memory( memory_space );
  auto* source = static_cast<hypre_ParVector*>( *vec_ );
  HypreVectorHandle owner( new mfem::HypreParVector() );
  auto* copy = hypre_ParVectorCloneDeep_v2( source, detail::HypreMemory::location( memory_space ) );
  owner->WrapHypreParVector( copy, true );
  return ParVector( memory_space, std::move( owner ) );
}

mfem::HypreParVector ConstParVectorView::copyToMfem() const
{
  auto copy = cloneTo( activeHypreMemorySpace() ).intoMfem();
  return std::move( *copy );
}

HypreVectorHandle ParVector::intoMfem() && { return std::move( *this ).intoMfem( activeHypreMemorySpace() ); }

HypreVectorHandle ParVector::intoMfem( MemorySpace destination ) &&
{
  if ( !detail::HypreMemory::supported( destination ) ) {
    SLIC_ERROR( "Unsupported destination memory space." );
    return {};
  }
  if ( owned_vec_ && destination != memory_space_ ) {
    *this = cloneTo( destination );
  }

  if ( owned_vec_ ) {
    detail::HypreMemory::ScopedActivation policy( destination );
    owned_vec_->HypreRead();
  }
  return std::move( owned_vec_ );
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

ParVector ScaledVector::plus( ScaledVector rhs ) const
{
  vector.validateMatchingMemorySpace( rhs.vector );
  auto* input = static_cast<hypre_ParVector*>( vector.get() );
  ParVector result( vector.memorySpace(), vector.comm(), hypre_ParVectorGlobalSize( input ),
                    hypre_ParVectorPartitioning( input ) );
  auto x = vector.read();
  auto y = rhs.vector.read();
  auto z = result.write();
  const RealT a = scale, b = rhs.scale;
  mfem::forall_switch( detail::HypreMemory::usesDevice( vector.memorySpace() ), vector.localSize(),
                       [=] TRIBOL_HOST_DEVICE( int i ) { z[i] = a * x[i] + b * y[i]; } );
  return result;
}
ParVector operator/( ConstParVectorView x, RealT divisor )
{
  detail::requireHypre( divisor != 0.0, "Cannot divide a vector by zero." );
  return x * ( 1.0 / divisor );
}
ParVector& ParVector::operator/=( RealT divisor )
{
  if ( divisor == 0.0 ) {
    SLIC_ERROR( "Cannot divide a vector by zero." );
    return *this;
  }
  return *this *= ( 1.0 / divisor );
}
ParVector& ParVector::operator+=( ScaledVector term )
{
  if ( !asConst().compatible( term.vector ) ) {
    SLIC_ERROR( "Incompatible vector operands." );
    return *this;
  }
  if ( term.scale == 0.0 ) {
    return *this;
  }
  const auto input = term.vector.read();
  auto output = readWrite();
  const auto scale = term.scale;
  mfem::forall_switch( detail::HypreMemory::usesDevice( memory_space_ ), localSize(),
                       [=] TRIBOL_HOST_DEVICE( int i ) { output[i] += scale * input[i]; } );
  return *this;
}
ParVector& ParVector::operator-=( ScaledVector term ) { return *this += ScaledVector{ -term.scale, term.vector }; }
ParVector& ParVector::operator+=( const ConstParVectorView& x ) { return *this += ScaledVector{ 1.0, x }; }
ParVector& ParVector::operator-=( const ConstParVectorView& x ) { return *this += ScaledVector{ -1.0, x }; }

ParVector& ParVector::operator*=( RealT s )
{
  asConst().validateMemorySpace();
  auto values = readWrite();
  mfem::forall_switch( detail::HypreMemory::usesDevice( memory_space_ ), localSize(),
                       [=] TRIBOL_HOST_DEVICE( int i ) { values[i] *= s; } );
  return *this;
}

RealT ConstParVectorView::dot( const ConstParVectorView& other ) const
{
  // A rank with mismatched operands must skip the local reads but still join the sum with its peers.
  RealT totals[2] = {};
  auto& [product, mismatched_ranks] = totals;
  if ( compatible( other ) ) {
    auto x = read();
    auto y = other.read();
    product = sumEntries( detail::HypreMemory::usesDevice( memory_space_ ), localSize(),
                          [=] TRIBOL_HOST_DEVICE( int i ) { return x[i] * y[i]; } );
  } else {
    mismatched_ranks = 1;
  }
  MPI_Allreduce( MPI_IN_PLACE, totals, 2, HYPRE_MPI_REAL, MPI_SUM, comm() );
  detail::requireHypre( mismatched_ranks == 0,
                        "ParVector dot operands require matching memory spaces and partitions." );
  return product;
}

RealT ConstParVectorView::globalNormL2() const { return normL2( comm() ); }

RealT ConstParVectorView::localNormL2() const { return normL2( MPI_COMM_NULL ); }

RealT ConstParVectorView::normL2( MPI_Comm reduction_comm ) const
{
  const auto x = read();
  const bool use_device = detail::HypreMemory::usesDevice( memory_space_ );
  RealT scale = maxEntry( use_device, localSize(), 0.0, [=] TRIBOL_HOST_DEVICE( int i ) { return std::abs( x[i] ); } );
  if ( reduction_comm != MPI_COMM_NULL ) {
    // Every rank must divide by the same magnitude before its squared entries can be added to the global sum.
    MPI_Allreduce( MPI_IN_PLACE, &scale, 1, HYPRE_MPI_REAL, MPI_MAX, reduction_comm );
  }
  // With zero or infinite scale, dividing by one preserves zeros, infinities and any NaNs in the sum.
  if ( scale == 0.0 || !std::isfinite( scale ) ) {
    scale = 1.0;
  }
  RealT squared = sumEntries( use_device, localSize(), [=] TRIBOL_HOST_DEVICE( int i ) {
    const RealT normalized = x[i] / scale;
    return normalized * normalized;
  } );
  if ( reduction_comm != MPI_COMM_NULL ) {
    MPI_Allreduce( MPI_IN_PLACE, &squared, 1, HYPRE_MPI_REAL, MPI_SUM, reduction_comm );
  }
  return scale * std::sqrt( squared );
}

RealT ConstParVectorView::globalSum() const
{
  validateMemorySpace();
  const auto x = read();
  RealT local = sumEntries( detail::HypreMemory::usesDevice( memory_space_ ), localSize(),
                            [=] TRIBOL_HOST_DEVICE( int i ) { return x[i]; } );
  RealT global = 0.0;
  MPI_Allreduce( &local, &global, 1, HYPRE_MPI_REAL, MPI_SUM, comm() );
  return global;
}

ParVector ConstParVectorView::multiply( const ConstParVectorView& other ) const
{
  validateMatchingMemorySpace( other );
  auto result = cloneTo( memory_space_ );
  result.multiplyInPlace( other );
  return result;
}

ParVector ConstParVectorView::divide( const ConstParVectorView& other, RealT tol ) const
{
  validateMatchingMemorySpace( other );
  auto result = cloneTo( memory_space_ );
  result.divideInPlace( other, tol );
  return result;
}

ParVector ConstParVectorView::inverse( RealT tol ) const
{
  auto result = cloneTo( memory_space_ );
  result.inverseInPlace( tol );
  return result;
}

ParVector& ParVector::multiplyInPlace( const ConstParVectorView& other )
{
  if ( !asConst().compatible( other ) ) {
    SLIC_ERROR( "Incompatible vector operands." );
    return *this;
  }
  const int size = owned_vec_->Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    const auto other_values = other.read();
    auto values = readWrite();
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) { values[i] *= other_values[i]; } );
  }
  return *this;
}

ParVector& ParVector::divideInPlace( const ConstParVectorView& other, RealT tol )
{
  if ( !asConst().compatible( other ) ) {
    SLIC_ERROR( "Incompatible vector operands." );
    return *this;
  }
  const int size = owned_vec_->Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    const auto other_values = other.read();
    auto values = readWrite();
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) {
      if ( std::abs( other_values[i] ) > tol ) {
        values[i] /= other_values[i];
      }
    } );
  }
  return *this;
}

ParVector& ParVector::inverseInPlace( RealT tol )
{
  asConst().validateMemorySpace();
  const int size = owned_vec_->Size();
  if ( size > 0 ) {
    const bool use_device = detail::HypreMemory::usesDevice( memorySpace() );
    auto values = readWrite();
    mfem::forall_switch( use_device, size, [=] TRIBOL_HOST_DEVICE( int i ) {
      if ( std::abs( values[i] ) > tol ) {
        values[i] = 1.0 / values[i];
      }
    } );
  }
  return *this;
}

ParVector operator+( ParVector&& lhs, ConstParVectorView rhs )
{
  lhs += rhs;
  return std::move( lhs );
}
ParVector operator-( ParVector&& lhs, ConstParVectorView rhs )
{
  lhs -= rhs;
  return std::move( lhs );
}
ParVector operator+( ConstParVectorView lhs, ParVector&& rhs )
{
  rhs += lhs;
  return std::move( rhs );
}
ParVector operator-( ConstParVectorView lhs, ParVector&& rhs )
{
  rhs -= lhs;
  rhs *= -1.0;
  return std::move( rhs );
}
ParVector operator+( ParVector&& lhs, ParVector&& rhs ) { return std::move( lhs ) + rhs; }
ParVector operator-( ParVector&& lhs, ParVector&& rhs ) { return std::move( lhs ) - rhs; }
ParVector operator*( RealT scalar, ParVector&& vector )
{
  vector *= scalar;
  return std::move( vector );
}

#endif  // TRIBOL_USE_MPI

}  // namespace shared
