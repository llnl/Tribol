// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/** @file
 * @brief Check view lifetimes, distributed reductions, algebra, memory placement, MFEM operator policies and copies.
 */
#include "shared/config.hpp"

#include <gtest/gtest.h>
#include <cmath>
#include <limits>
#include <numeric>
#include <type_traits>

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

#include "mfem.hpp"

#include "shared/math/ParVector.hpp"
#include "ScopedHypreSettings.hpp"
#include "SlicErrorTest.hpp"

namespace {

constexpr shared::MemorySpace HostMemorySpace() { return shared::MemorySpace::Host; }

std::vector<shared::MemorySpace> SupportedMemorySpaces()
{
  std::vector<shared::MemorySpace> memory_spaces{ HostMemorySpace() };
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  memory_spaces.push_back( test_utils::acceleratorMemorySpace() );
#endif
  return memory_spaces;
}

std::string MemorySpaceName( const testing::TestParamInfo<shared::MemorySpace>& info )
{
  if ( info.param == HostMemorySpace() ) {
    return "Host";
  }
#ifdef TRIBOL_USE_UMPIRE
  if ( info.param == shared::MemorySpace::Unified ) {
    return "Unified";
  }
#endif
  return "Device";
}

}  // namespace

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
namespace {
void setDeviceValues( shared::ParVector& vector )
{
  auto values = vector.write();
  mfem::forall( vector.localSize(), [=] MFEM_HOST_DEVICE( int index ) { values[index] = index + 1.0; } );
}
}  // namespace
#endif

class ParVectorTest : public ::testing::Test {
 protected:
  mfem::Array<HYPRE_BigInt> GetRowStarts( MPI_Comm comm, HYPRE_BigInt global_size )
  {
    int rank, num_procs;
    MPI_Comm_rank( comm, &rank );
    MPI_Comm_size( comm, &num_procs );

    int local_size = global_size / num_procs;
    int remainder = global_size % num_procs;
    if ( rank < remainder ) {
      local_size++;
    }

    mfem::Array<HYPRE_BigInt> row_starts( num_procs + 1 );
    std::vector<int> local_sizes( num_procs );
    MPI_Allgather( &local_size, 1, MPI_INT, local_sizes.data(), 1, MPI_INT, comm );
    row_starts[0] = 0;
    for ( int i = 0; i < num_procs; ++i ) {
      row_starts[i + 1] = row_starts[i] + local_sizes[i];
    }
    if ( HYPRE_AssumedPartitionCheck() ) {
      row_starts[0] = row_starts[rank];
      row_starts[1] = row_starts[rank + 1];
      row_starts.SetSize( 2 );
    }

    return row_starts;
  }
};

class ParVectorMemorySpaceTest : public ParVectorTest, public ::testing::WithParamInterface<shared::MemorySpace> {};

// MFEM must be able to use the released vector under the caller's policy. Matching locations preserve the object.
TEST_P( ParVectorMemorySpaceTest, ReleaseUsesCallerMemorySpace )
{
  constexpr HYPRE_BigInt global_size = 10;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  const auto source = GetParam();
  for ( const auto destination : SupportedMemorySpaces() ) {
    test_utils::ScopedHypreSettings policy( destination );
    shared::ParVector vector( source, MPI_COMM_WORLD, global_size, row_starts.GetData() );
    vector.fill( 3.0 );
    auto released = std::move( vector ).intoMfem();
    ASSERT_NE( released, nullptr );
    EXPECT_EQ( std::move( vector ).intoMfem(), nullptr );
    EXPECT_SLIC_ERROR( vector.view() );
    EXPECT_EQ( shared::ParVector::memorySpaceOf( *released ), destination );
    EXPECT_EQ( shared::activeHypreMemorySpace(), destination );
    mfem::HypreParVector copy( *released );
    EXPECT_EQ( copy.Max(), 3.0 );
    auto* original = released.get();
    shared::ParVector wrapped( std::move( released ) );
    released = std::move( wrapped ).intoMfem();
    EXPECT_EQ( released.get(), original );
  }
}

// Test Construction
TEST_P( ParVectorMemorySpaceTest, Construction )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  int num_procs;
  MPI_Comm_size( MPI_COMM_WORLD, &num_procs );
  constexpr int size = 10;
  int local_size = size / num_procs + ( rank < ( size % num_procs ) ? 1 : 0 );
  if ( rank == 0 ) {
    std::cout << "Testing Construction..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts_array = GetRowStarts( MPI_COMM_WORLD, size );
  test_utils::ScopedHypreSettings memory( memory_space );

  // 1. From an owning MFEM pointer
  mfem::HypreParVector* v1 = new mfem::HypreParVector( MPI_COMM_WORLD, size, row_starts_array.GetData() );
  shared::ParVector pv1{ std::unique_ptr<mfem::HypreParVector>( v1 ) };
  EXPECT_EQ( pv1.localSize(), local_size );

  // 2. From unique_ptr
  auto v2 = std::make_unique<mfem::HypreParVector>( MPI_COMM_WORLD, size, row_starts_array.GetData() );
  shared::ParVector pv2( std::move( v2 ) );
  EXPECT_EQ( pv2.localSize(), local_size );

  // 3. Template constructor
  shared::ParVector pv3( memory_space, MPI_COMM_WORLD, size, row_starts_array.GetData() );
  EXPECT_EQ( pv3.localSize(), local_size );
}

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
// Device construction and copies retain residency while restoring HYPRE's process-wide settings.
TEST_F( ParVectorTest, DeviceConstructionCopyAndClonePreserveMemorySpace )
{
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );

  test_utils::ScopedHypreSettings caller_memory( HostMemorySpace() );

  shared::ParVector device_vector( test_utils::acceleratorMemorySpace(), MPI_COMM_WORLD, 10, row_starts.GetData() );
  EXPECT_EQ( device_vector.memorySpace(), test_utils::acceleratorMemorySpace() );
  shared::ParVectorView device_view( device_vector );
  EXPECT_EQ( device_view.memorySpace(), test_utils::acceleratorMemorySpace() );

  // Constructing a device vector must not leave later HYPRE allocations on the device.
  HYPRE_MemoryLocation restored_hypre_location;
  HYPRE_GetMemoryLocation( &restored_hypre_location );
  EXPECT_EQ( restored_hypre_location, HYPRE_MEMORY_HOST );
  HYPRE_ExecutionPolicy restored_execution_policy;
  HYPRE_GetExecutionPolicy( &restored_execution_policy );
  EXPECT_EQ( restored_execution_policy, HYPRE_EXEC_HOST );

  setDeviceValues( device_vector );
  shared::ParVector copied_vector( device_vector );
  EXPECT_EQ( copied_vector.memorySpace(), test_utils::acceleratorMemorySpace() );
  EXPECT_EQ( copied_vector.localMax(), device_vector.localSize() );

  shared::ParVector assigned_vector( HostMemorySpace(), MPI_COMM_WORLD, 10, row_starts.GetData() );
  assigned_vector = device_vector;
  EXPECT_EQ( assigned_vector.memorySpace(), test_utils::acceleratorMemorySpace() );
  EXPECT_EQ( assigned_vector.localMax(), device_vector.localSize() );

  auto host_clone = device_vector.cloneTo( HostMemorySpace() );
  EXPECT_EQ( host_clone.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( host_clone.localMax(), device_vector.localSize() );
  const shared::ConstParVectorView& const_device_vector = device_vector;
  shared::ConstParVectorView const_device_view( const_device_vector );
  EXPECT_NEAR( const_device_view.dot( const_device_view ), host_clone.dot( host_clone ), 1e-12 );
  host_clone.fill( -2.0 );
  EXPECT_EQ( device_vector.localMax(), device_vector.localSize() );

  // Device-preserving copies also allocate through HYPRE and must restore the caller's allocation location.
  HYPRE_GetMemoryLocation( &restored_hypre_location );
  EXPECT_EQ( restored_hypre_location, HYPRE_MEMORY_HOST );
  HYPRE_GetExecutionPolicy( &restored_execution_policy );
  EXPECT_EQ( restored_execution_policy, HYPRE_EXEC_HOST );
}

#endif

TEST( MemorySpaceTest, ExecutionModesSelectConcreteMemory )
{
  EXPECT_EQ( shared::hypreExecutionMode( shared::ExecutionMode::Sequential ), shared::ExecutionMode::Sequential );
  EXPECT_EQ( shared::memorySpaceForExecution( shared::ExecutionMode::Sequential ), shared::MemorySpace::Host );
  EXPECT_TRUE( shared::isAccessible( shared::MemorySpace::Host, shared::ExecutionMode::Sequential ) );
#ifdef TRIBOL_USE_UMPIRE
  EXPECT_TRUE( shared::isAccessible( shared::MemorySpace::Unified, shared::ExecutionMode::Sequential ) );
  EXPECT_FALSE( shared::isAccessible( shared::MemorySpace::Device, shared::ExecutionMode::Sequential ) );
#endif
#ifdef TRIBOL_USE_OPENMP
  EXPECT_EQ( shared::hypreExecutionMode( shared::ExecutionMode::OpenMP ), shared::ExecutionMode::OpenMP );
  EXPECT_EQ( shared::memorySpaceForExecution( shared::ExecutionMode::OpenMP ), shared::MemorySpace::Host );
#endif
#ifdef TRIBOL_USE_CUDA
  EXPECT_EQ( shared::memorySpaceForExecution( shared::ExecutionMode::Cuda ), shared::MemorySpace::Device );
  const auto device_execution_mode = shared::ExecutionMode::Cuda;
#elif defined( TRIBOL_USE_HIP )
  EXPECT_EQ( shared::memorySpaceForExecution( shared::ExecutionMode::Hip ), shared::MemorySpace::Device );
  const auto device_execution_mode = shared::ExecutionMode::Hip;
#endif
#if defined( TRIBOL_USE_CUDA ) || defined( TRIBOL_USE_HIP )
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  EXPECT_EQ( shared::hypreExecutionMode( device_execution_mode ), device_execution_mode );
  EXPECT_EQ( shared::hypreMemorySpaceForExecution( device_execution_mode ), test_utils::acceleratorMemorySpace() );
#else
  EXPECT_EQ( shared::hypreExecutionMode( device_execution_mode ), shared::ExecutionMode::Sequential );
  EXPECT_EQ( shared::hypreMemorySpaceForExecution( device_execution_mode ), shared::MemorySpace::Host );
#endif
#endif
}

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED && defined( HYPRE_USING_UNIFIED_MEMORY )
// CPU and GPU kernels can update the same managed allocation without cloning the distributed vector.
TEST_F( ParVectorTest, UnifiedEntriesAccessibleFromBothBackends )
{
  constexpr auto space = shared::MemorySpace::Unified;
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  shared::ParVector vector( space, MPI_COMM_WORLD, 5, starts.GetData() );
  vector.fill( 2.0 );
  MFEM_DEVICE_SYNC;
  auto host = vector.readWrite();
  for ( int i = 0; i < vector.localSize(); ++i ) {
    EXPECT_EQ( host[i], 2.0 );
    host[i] = 3.0;
  }

  auto gpu = vector.readWrite();
  EXPECT_EQ( gpu.data(), host.data() );
  mfem::forall( vector.localSize(), [=] MFEM_HOST_DEVICE( int i ) { gpu[i] *= 2.0; } );
  MFEM_DEVICE_SYNC;
  EXPECT_EQ( vector.globalSum(), 30.0 );
  auto result = vector.read();
  for ( int i = 0; i < vector.localSize(); ++i ) {
    EXPECT_EQ( result[i], 6.0 );
  }
  EXPECT_FALSE( vector.view().asConst().canAccess( shared::MemorySpace::Device ) );
  EXPECT_FALSE( vector.view().asConst().canAccess( shared::MemorySpace::Host ) );
}
#endif

// MFEM vectors can have ordinary host/device storage even when HYPRE uses managed memory.
TEST_P( ParVectorMemorySpaceTest, CopyAndAddToMfemVector )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  shared::ParVector vector( GetParam(), MPI_COMM_WORLD, 5, starts.GetData() );
  vector.fill( 2.0 );
  mfem::Vector result( vector.localSize(), mfem::MemoryType::HOST );
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  result.GetMemory().SetDeviceMemoryType( mfem::MemoryType::DEVICE );
#endif
  vector.copyTo( result );
  vector.addTo( result, 3.0 );
  const auto* entries = result.HostRead();
  for ( int i = 0; i < result.Size(); ++i ) {
    EXPECT_EQ( entries[i], 8.0 );
  }
}

// An uneven partition on two ranks checks that each view covers only local entries and updates the same storage.
TEST_P( ParVectorMemorySpaceTest, LocalEntryViews )
{
  constexpr HYPRE_BigInt global_size = 5;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  shared::ParVector vector( GetParam(), MPI_COMM_WORLD, global_size, starts.GetData() );
  const bool use_device = GetParam() != HostMemorySpace();
  auto entries = vector.write();
  ASSERT_EQ( entries.size(), vector.localSize() );
  mfem::forall_switch( use_device, vector.localSize(), [=] MFEM_HOST_DEVICE( int i ) { entries[i] = i + 1.0; } );

  auto updates = vector.readWrite();
  ASSERT_EQ( updates.size(), vector.localSize() );
  mfem::forall_switch( use_device, vector.localSize(), [=] MFEM_HOST_DEVICE( int i ) { updates[i] *= 2.0; } );

  static_assert( std::is_same_v<decltype( vector.read() ), shared::Array1DView<const shared::RealT>> );
  EXPECT_EQ( vector.read().size(), vector.localSize() );
  const auto host = vector.cloneTo( HostMemorySpace() );
  const auto values = host.read();
  for ( int i = 0; i < vector.localSize(); ++i ) {
    EXPECT_EQ( values[i], 2.0 * ( i + 1.0 ) );
  }
}

// canAccess() distinguishes matching memory spaces from unsupported or mismatched spaces, and makeCompatibleVector()
// creates an independent vector with the same partition.
TEST_P( ParVectorMemorySpaceTest, CheckedEntryAccess )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 1 );
  shared::ParVector v( shared::MemorySpace::Host, MPI_COMM_WORLD, 1, starts.GetData() );
  v.fill( 3.0 );
  EXPECT_TRUE( v.view().asConst().canAccess( shared::MemorySpace::Host ) );
  EXPECT_FALSE( v.view().asConst().canAccess( shared::MemorySpace::Dynamic ) );
  const auto valid = v.read();
  EXPECT_EQ( valid.size(), v.localSize() );
  EXPECT_EQ( v.globalSum(), 3.0 );

  auto compatible = v.makeCompatibleVector();
  EXPECT_TRUE( compatible.compatible( v ) );
  compatible.fill( 2.0 );
  EXPECT_EQ( compatible.globalSum(), 2.0 );
  EXPECT_EQ( v.globalSum(), 3.0 );
}

// Record the settings inside MFEM's multiplication, since the caller's settings must be restored on return.
TEST_P( ParVectorMemorySpaceTest, HypreProlongationPolicy )
{
  struct Prolongation : mfem::HypreParMatrix {
    mutable HYPRE_MemoryLocation location{};
    mutable HYPRE_ExecutionPolicy execution{};

    void Mult( const mfem::Vector& input, mfem::Vector& output ) const override
    {
      HYPRE_GetMemoryLocation( &location );
      HYPRE_GetExecutionPolicy( &execution );
      mfem::HypreParMatrix::Mult( input, output );
    }
  };
  // Use the assembled prolongation even on one rank, where MFEM normally returns an identity operator.
  struct Space : mfem::ParFiniteElementSpace {
    using mfem::ParFiniteElementSpace::ParFiniteElementSpace;
    Prolongation prolongation;
    const mfem::Operator* GetProlongationMatrix() const override { return &prolongation; }
  };

  const bool host = GetParam() == HostMemorySpace();
  test_utils::ScopedHypreSettings matrix_policy( GetParam() );
  // One element per rank gives shared nodes on multiple ranks and works with MFEM builds without METIS.
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto serial = mfem::Mesh::MakeCartesian2D( ranks, 1, mfem::Element::QUADRILATERAL );
  std::vector<int> partition( ranks );
  std::iota( partition.begin(), partition.end(), 0 );
  mfem::ParMesh mesh( MPI_COMM_WORLD, serial, partition.data() );
  mfem::H1_FECollection elements( 1, 2 );
  Space fes( &mesh, &elements );
  auto& op = fes.prolongation;
  op.MakeRef( *fes.Dof_TrueDof_Matrix() );
  mfem::ParGridFunction field( &fes );
  const auto caller_location = host ? HYPRE_MEMORY_DEVICE : HYPRE_MEMORY_HOST;
  const auto caller_execution =
      host && TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED ? HYPRE_EXEC_DEVICE : HYPRE_EXEC_HOST;
  for ( auto space : SupportedMemorySpaces() ) {
    shared::ParVector x( space, &fes );
    x.fill( 2.0 );
    test_utils::ScopedHypreSettings caller( caller_location, caller_execution );
    auto check = [&]() {
      EXPECT_EQ( op.location, host ? HYPRE_MEMORY_HOST : HYPRE_MEMORY_DEVICE );
      EXPECT_EQ( op.execution, host ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE );
      HYPRE_MemoryLocation location;
      HYPRE_ExecutionPolicy execution;
      HYPRE_GetMemoryLocation( &location );
      HYPRE_GetExecutionPolicy( &execution );
      EXPECT_EQ( location, caller_location );
      EXPECT_EQ( execution, caller_execution );
      const auto* values = field.HostRead();
      for ( int i = 0; i < field.Size(); ++i ) {
        EXPECT_EQ( values[i], 2.0 );
      }
    };
    x.setFromTrueDofs( field );
    check();
    field = 0.0;
    x.applyLocalOperator( op, field );
    check();
  }
}

// External vector operations preserve the caller's MFEM execution preference.
TEST_P( ParVectorMemorySpaceTest, ExternalDevicePreference )
{
  const auto space = GetParam();
  test_utils::ScopedHypreSettings policy( space );
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  shared::ParVector owner( space, MPI_COMM_WORLD, 5, starts.GetData() );
  owner.fill( 2.0 );
  auto external = std::move( owner ).intoMfem( space );
  const bool preference = space == shared::MemorySpace::Host;
  external->UseDevice( preference );
  shared::ParVectorView v( *external );
  EXPECT_EQ( v.globalSum(), 10.0 );
  EXPECT_EQ( v.dot( v ), 20.0 );
  EXPECT_EQ( external->UseDevice(), preference );
  v.fill( 3.0 );
  EXPECT_EQ( v.globalSum(), 15.0 );
  EXPECT_EQ( external->UseDevice(), preference );
}

TEST_P( ParVectorMemorySpaceTest, Reductions )
{
  constexpr HYPRE_BigInt global_size = 5;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  shared::ParVector vector( GetParam(), MPI_COMM_WORLD, global_size, starts.GetData() );
  vector.fill( -2.0 );
  EXPECT_NEAR( vector.localNormL2(), std::sqrt( 4.0 * vector.localSize() ), 1.0e-12 );
  EXPECT_NEAR( vector.globalNormL2(), std::sqrt( 4.0 * global_size ), 1.0e-12 );
  EXPECT_EQ( vector.globalSum(), -10.0 );
}

TEST_F( ParVectorTest, ScaledGlobalNormL2 )
{
  using Real = shared::RealT;
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  constexpr int global_size = 2;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  const auto first_entry = starts[HYPRE_AssumedPartitionCheck() ? 0 : rank];
  shared::ParVector vector( HostMemorySpace(), MPI_COMM_WORLD, global_size, starts.GetData() );

  // The norm of (-3, 4) is 5. At either scale the norm fits in Real, even though squaring the entries loses it.
  const Real large = std::numeric_limits<Real>::max() / 8;
  const Real small = std::numeric_limits<Real>::min();
  for ( Real scale : { large, small } ) {
    auto entries = vector.write();
    for ( int i = 0; i < vector.localSize(); ++i ) {
      entries[i] = ( first_entry + i == 0 ? -3 : 4 ) * scale;
    }
    EXPECT_NEAR( vector.globalNormL2() / scale, 5, 8 * std::numeric_limits<Real>::epsilon() );
  }

  vector.fill( 0 );
  EXPECT_EQ( vector.globalNormL2(), 0 );
  if ( rank == 0 ) {
    vector.readWrite()[0] = std::numeric_limits<Real>::infinity();
  }
  EXPECT_EQ( vector.globalNormL2(), std::numeric_limits<Real>::infinity() );
  if ( rank == 0 ) {
    vector.readWrite()[0] = std::numeric_limits<Real>::quiet_NaN();
  }
  EXPECT_TRUE( std::isnan( vector.globalNormL2() ) );
}

// Only standalone views may be rebound. Rebinding one must leave both owners attached to their original entries.
TEST_P( ParVectorMemorySpaceTest, ViewRebindingAndCloneOwnership )
{
  static_assert( !std::is_base_of_v<shared::ParVectorView, shared::ParVector> );
  static_assert( !std::is_convertible_v<const shared::ParVector&, shared::ParVectorView> );
  static_assert( !std::is_convertible_v<shared::ParVector&&, shared::ConstParVectorView> );
  static_assert( std::is_trivially_copyable_v<shared::ConstParVectorView> );
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  shared::ParVector a( GetParam(), MPI_COMM_WORLD, 5, starts.GetData() );
  a.fill( 1.0 );
  auto b = a.cloneTo( GetParam() );
  auto view = a.view();
  view = b.view();
  view.fill( 2.0 );
  EXPECT_EQ( a.globalSum(), 5.0 );
  EXPECT_EQ( b.globalSum(), 10.0 );
  test_utils::ScopedHypreSettings policy( GetParam() );
  auto copy = b.copyToMfem();
  auto released = std::move( b ).intoMfem();
  EXPECT_EQ( copy.GetOwnership(), 1 );
  EXPECT_EQ( released->GetOwnership(), 1 );
  EXPECT_EQ( shared::ConstParVectorView( copy ).globalSum(), 10.0 );
}

// Every rank owns one distinct value. Global extrema must agree even on ranks without the extremal entry.
TEST_P( ParVectorMemorySpaceTest, DistributedExtrema )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  shared::ParVector x( GetParam(), MPI_COMM_WORLD, ranks, starts.GetData() );
  x.fill( rank + 1.0 );
  EXPECT_EQ( x.localMin(), rank + 1.0 );
  EXPECT_EQ( x.localMax(), rank + 1.0 );
  EXPECT_EQ( x.globalMin(), 1.0 );
  EXPECT_EQ( x.globalMax(), ranks );
}

// Adoption preserves the most recent values and selects the backend for the actual HYPRE allocation.
TEST_F( ParVectorTest, AdoptHostVector )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
#if defined( HYPRE_USING_HOST_MEMORY )
  test_utils::ScopedHypreSettings policy( HYPRE_MEMORY_DEVICE, HYPRE_EXEC_HOST );
#else
  test_utils::ScopedHypreSettings policy( HostMemorySpace() );
#endif
  auto input = std::make_unique<mfem::HypreParVector>( MPI_COMM_WORLD, 5, starts.GetData() );
  input->UseDevice( true );
  *input = 3.0;
  shared::ParVector v( std::move( input ) );
  EXPECT_FALSE( v.copyToMfem().UseDevice() );
  EXPECT_EQ( v.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( v.globalSum(), 15.0 );
}

// An MFEM object can own the HYPRE handle while the local data belongs to a separate array.
TEST_F( ParVectorTest, RejectExternalEntries )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  test_utils::ScopedHypreSettings policy( HostMemorySpace() );
  mfem::Vector storage( 5 );
  auto external =
      std::make_unique<mfem::HypreParVector>( MPI_COMM_WORLD, 5, storage.GetData(), starts.GetData(), false );
  EXPECT_SLIC_ERROR( shared::ParVector( std::move( external ) ) );
}

// Test View
TEST_P( ParVectorMemorySpaceTest, View )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing View..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v.fill( 1.0 );

  // Construct View
  shared::ParVectorView view( v );
  const shared::ConstParVectorView& const_vector = v;
  shared::ConstParVectorView const_view( const_vector );

  EXPECT_EQ( view.localSize(), v.localSize() );
  EXPECT_EQ( view.memorySpace(), memory_space );
  EXPECT_NEAR( view.globalMax(), 1.0, 1e-12 );
  EXPECT_EQ( const_view.localSize(), v.localSize() );
  EXPECT_EQ( const_view.memorySpace(), memory_space );
  EXPECT_NEAR( const_view.dot( view ), 10.0, 1e-12 );

  // Operate on View
  shared::ParVector v2 = const_view * 2.0;
  EXPECT_NEAR( v2.globalMax(), 2.0, 1e-12 );
}

// Test Accessors
TEST_P( ParVectorMemorySpaceTest, Accessors )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Accessors..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v.fill( 0.0 );
  auto v_host = v.cloneTo( HostMemorySpace() );
  if ( v_host.localSize() > 0 ) {
    v_host.readWrite()[0] = 5.0;
    EXPECT_NEAR( v_host.read()[0], 5.0, 1e-12 );
  }

  v.fill( 3.0 );
  EXPECT_NEAR( v.globalMax(), 3.0, 1e-12 );
  EXPECT_NEAR( v.globalMin(), 3.0, 1e-12 );
}

// Test Addition and Subtraction
TEST_P( ParVectorMemorySpaceTest, AddSub )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Addition and Subtraction..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v1( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  shared::ParVector v2( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v1.fill( 2.0 );
  v2.fill( 3.0 );

  // v1 + v2
  shared::ParVector v3 = v1 + v2;
  EXPECT_NEAR( v3.globalMax(), 5.0, 1e-12 );

  // v1 += v2
  v1 += v2;
  EXPECT_NEAR( v1.globalMax(), 5.0, 1e-12 );

  // v1 - v2
  shared::ParVector v4 = v1 - v2;
  EXPECT_NEAR( v4.globalMax(), 2.0, 1e-12 );

  // v1 -= v2
  v1 -= v2;
  EXPECT_NEAR( v1.globalMax(), 2.0, 1e-12 );
}

// Test Scalar Multiplication
TEST_P( ParVectorMemorySpaceTest, ScalarMult )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Scalar Multiplication..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v.fill( 2.0 );

  // v * s
  shared::ParVector v2 = v * 3.0;
  EXPECT_NEAR( v2.globalMax(), 6.0, 1e-12 );

  // s * v
  shared::ParVector v3 = 4.0 * v;
  EXPECT_NEAR( v3.globalMax(), 8.0, 1e-12 );

  // v *= s
  v *= 5.0;
  EXPECT_NEAR( v.globalMax(), 10.0, 1e-12 );
}

// Test Component-wise Multiplication and Division
TEST_P( ParVectorMemorySpaceTest, ComponentWise )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Component-wise operations..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v1( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  shared::ParVector v2( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v1.fill( 2.0 );
  v2.fill( 4.0 );

  // multiply
  shared::ParVector v3 = v1.multiply( v2 );
  EXPECT_NEAR( v3.globalMax(), 8.0, 1e-12 );

  // multiply in-place
  v1.multiplyInPlace( v2 );
  EXPECT_NEAR( v1.globalMax(), 8.0, 1e-12 );

  // divide
  shared::ParVector v4 = v1.divide( v2 );
  EXPECT_NEAR( v4.globalMax(), 2.0, 1e-12 );

  // divide in-place
  v1.divideInPlace( v2 );
  EXPECT_NEAR( v1.globalMax(), 2.0, 1e-12 );
}

// Test Inverse
TEST_P( ParVectorMemorySpaceTest, Inverse )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Inverse..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v1( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v1.fill( 2.0 );

  // inverse
  shared::ParVector v2 = v1.inverse();
  EXPECT_NEAR( v2.globalMax(), 0.5, 1e-12 );
  EXPECT_NEAR( v2.globalMin(), 0.5, 1e-12 );

  // inverse in-place
  v1.inverseInPlace();
  EXPECT_NEAR( v1.globalMax(), 0.5, 1e-12 );
  EXPECT_NEAR( v1.globalMin(), 0.5, 1e-12 );

  // Test with zero and tolerance
  shared::ParVector v3( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v3.fill( 0.0 );
  v3.inverseInPlace( 1e-14 );
  EXPECT_NEAR( v3.globalMax(), 0.0, 1e-12 );
}

// Test Move and Release
TEST_P( ParVectorMemorySpaceTest, MoveAndRelease )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Move and Release..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v1( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v1.fill( 7.0 );

  // Move constructor
  shared::ParVector v2( std::move( v1 ) );
  EXPECT_NEAR( v2.globalMax(), 7.0, 1e-12 );
  EXPECT_EQ( std::move( v1 ).intoMfem(), nullptr );

  // Move assignment
  shared::ParVector v3( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v3 = std::move( v2 );
  EXPECT_NEAR( v3.globalMax(), 7.0, 1e-12 );
  EXPECT_EQ( std::move( v2 ).intoMfem(), nullptr );

  // Release
  test_utils::ScopedHypreSettings memory( memory_space );
  auto raw = std::move( v3 ).intoMfem();
  ASSERT_NE( raw, nullptr );
  EXPECT_EQ( std::move( v3 ).intoMfem(), nullptr );
  EXPECT_NEAR( raw->Max(), 7.0, 1e-12 );
}

// Test Fill
TEST_P( ParVectorMemorySpaceTest, Fill )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Fill..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );

  v.fill( 1.0 );
  EXPECT_NEAR( v.globalMax(), 1.0, 1e-12 );
  EXPECT_NEAR( v.globalMin(), 1.0, 1e-12 );

  v.fill( 2.5 );
  EXPECT_NEAR( v.globalMax(), 2.5, 1e-12 );
  EXPECT_NEAR( v.globalMin(), 2.5, 1e-12 );
}

// Copying local true-DOF values preserves the partition and rejects a different local size without changing entries.
TEST_P( ParVectorMemorySpaceTest, CopyLocalEntries )
{
  constexpr HYPRE_BigInt global_size = 10;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  shared::ParVector vector( GetParam(), MPI_COMM_WORLD, global_size, row_starts.GetData() );
  mfem::Vector entries( vector.localSize() );
  for ( int i = 0; i < entries.Size(); ++i ) {
    entries[i] = i + 1.0;
  }
  vector.copyFrom( entries );
  entries = 0.0;
  mfem::Vector wrong_size( vector.localSize() + 1 );
  EXPECT_SLIC_ERROR( vector.copyFrom( wrong_size ) );
  EXPECT_EQ( vector.memorySpace(), GetParam() );
  auto host = vector.cloneTo( HostMemorySpace() );
  ASSERT_EQ( host.localSize(), entries.Size() );
  for ( int i = 0; i < entries.Size(); ++i ) {
    EXPECT_EQ( host.read()[i], i + 1.0 );
  }
}

// Test Copy
TEST_P( ParVectorMemorySpaceTest, Copy )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Copy..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParVector v1( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v1.fill( 3.0 );

  // Copy constructor
  shared::ParVector v2( v1 );
  EXPECT_NEAR( v2.globalMax(), 3.0, 1e-12 );

  // Verify it's a deep copy
  v1.fill( 4.0 );
  EXPECT_NEAR( v1.globalMax(), 4.0, 1e-12 );
  EXPECT_NEAR( v2.globalMax(), 3.0, 1e-12 );

  // Copy assignment
  shared::ParVector v3( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v3.fill( 5.0 );
  v3 = v2;
  EXPECT_NEAR( v3.globalMax(), 3.0, 1e-12 );

  // Verify deep copy for assignment
  v2.fill( 6.0 );
  EXPECT_NEAR( v2.globalMax(), 6.0, 1e-12 );
  EXPECT_NEAR( v3.globalMax(), 3.0, 1e-12 );
}

INSTANTIATE_TEST_SUITE_P( MemorySpaces, ParVectorMemorySpaceTest, testing::ValuesIn( SupportedMemorySpaces() ),
                          MemorySpaceName );

//------------------------------------------------------------------------------
#include "axom/slic/core/SimpleLogger.hpp"

int main( int argc, char* argv[] )
{
  int result = 0;

  MPI_Init( &argc, &argv );

  ::testing::InitGoogleTest( &argc, argv );

#if defined( TRIBOL_USE_CUDA )
  mfem::Device device( "cuda" );
#elif defined( TRIBOL_USE_HIP )
  mfem::Device device( "hip" );
#endif
  mfem::Hypre::Init();

  axom::slic::SimpleLogger logger;

  result = RUN_ALL_TESTS();

  mfem::Hypre::Finalize();
  MPI_Finalize();

  return result;
}
