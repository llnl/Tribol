// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/config.hpp"

#include <gtest/gtest.h>

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

#include "mfem.hpp"

#include "shared/math/ParVector.hpp"
#include "ScopedHypreSettings.hpp"

namespace {

constexpr shared::MemorySpace HostMemorySpace() { return shared::MemorySpace::Host; }

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
constexpr shared::MemorySpace DeviceMemorySpace() { return shared::MemorySpace::Device; }
#endif

std::vector<shared::MemorySpace> SupportedMemorySpaces()
{
  std::vector<shared::MemorySpace> memory_spaces{ HostMemorySpace() };
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  memory_spaces.push_back( DeviceMemorySpace() );
#endif
  return memory_spaces;
}

std::string MemorySpaceName( const testing::TestParamInfo<shared::MemorySpace>& info )
{
  return info.param == HostMemorySpace() ? "Host" : "Device";
}

}  // namespace

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
namespace {
void setDeviceValues( shared::ParVector& vector )
{
  auto* values = vector.get().Write( true );
  mfem::forall( vector.size(), [=] MFEM_HOST_DEVICE( int index ) { values[index] = index + 1.0; } );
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
      // if this is true, row starts should be {starting on-rank dof, last on-rank dof + 1, total dofs}
      auto total_dofs = row_starts[num_procs];
      row_starts.SetSize( 3 );
      row_starts[0] = row_starts[rank];
      row_starts[1] = row_starts[rank + 1];
      row_starts[2] = total_dofs;
    }

    return row_starts;
  }
};

class ParVectorMemorySpaceTest : public ParVectorTest, public ::testing::WithParamInterface<shared::MemorySpace> {};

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

  // 1. From mfem::HypreParVector*
  mfem::HypreParVector* v1 = new mfem::HypreParVector( MPI_COMM_WORLD, size, row_starts_array.GetData() );
  shared::ParVector pv1( v1 );
  EXPECT_EQ( pv1.size(), local_size );

  // 2. From unique_ptr
  auto v2 = std::make_unique<mfem::HypreParVector>( MPI_COMM_WORLD, size, row_starts_array.GetData() );
  shared::ParVector pv2( std::move( v2 ) );
  EXPECT_EQ( pv2.size(), local_size );

  // 3. Template constructor
  shared::ParVector pv3( memory_space, MPI_COMM_WORLD, size, row_starts_array.GetData() );
  EXPECT_EQ( pv3.size(), local_size );
}

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
// Device construction and copies retain residency while restoring HYPRE's process-wide settings.
TEST_F( ParVectorTest, DeviceConstructionCopyAndClonePreserveMemorySpace )
{
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );

  test_utils::ScopedHypreSettings caller_memory( HostMemorySpace() );

  shared::ParVector device_vector( DeviceMemorySpace(), MPI_COMM_WORLD, 10, row_starts.GetData() );
  EXPECT_EQ( device_vector.memorySpace(), DeviceMemorySpace() );
  EXPECT_EQ( shared::ParVectorView::memorySpaceOf( device_vector.get() ), DeviceMemorySpace() );
  shared::ParVectorView device_view( device_vector.get() );
  EXPECT_EQ( device_view.memorySpace(), DeviceMemorySpace() );

  // Constructing a device vector must not leave later HYPRE allocations on the device.
  HYPRE_MemoryLocation restored_hypre_location;
  HYPRE_GetMemoryLocation( &restored_hypre_location );
  EXPECT_EQ( restored_hypre_location, HYPRE_MEMORY_HOST );
  HYPRE_ExecutionPolicy restored_execution_policy;
  HYPRE_GetExecutionPolicy( &restored_execution_policy );
  EXPECT_EQ( restored_execution_policy, HYPRE_EXEC_HOST );

  setDeviceValues( device_vector );
  shared::ParVector copied_vector( device_vector );
  EXPECT_EQ( copied_vector.memorySpace(), DeviceMemorySpace() );
  EXPECT_EQ( copied_vector.max(), device_vector.size() );

  shared::ParVector assigned_vector( HostMemorySpace(), MPI_COMM_WORLD, 10, row_starts.GetData() );
  assigned_vector = device_vector;
  EXPECT_EQ( assigned_vector.memorySpace(), DeviceMemorySpace() );
  EXPECT_EQ( assigned_vector.max(), device_vector.size() );

  auto host_clone = device_vector.cloneTo( HostMemorySpace() );
  EXPECT_EQ( host_clone.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( shared::ParVectorView::memorySpaceOf( device_vector.get() ), DeviceMemorySpace() );
  EXPECT_EQ( shared::ParVectorView::memorySpaceOf( host_clone.get() ), HostMemorySpace() );
  EXPECT_EQ( host_clone.max(), device_vector.size() );
  const mfem::HypreParVector& const_device_vector = device_vector.get();
  shared::ConstParVectorView const_device_view( const_device_vector );
  EXPECT_NEAR( const_device_view.dot( const_device_view ), host_clone.dot( host_clone ), 1e-12 );
  host_clone.fill( -2.0 );
  EXPECT_EQ( device_vector.max(), device_vector.size() );

  // Device-preserving copies also allocate through HYPRE and must restore the caller's allocation location.
  HYPRE_GetMemoryLocation( &restored_hypre_location );
  EXPECT_EQ( restored_hypre_location, HYPRE_MEMORY_HOST );
  HYPRE_GetExecutionPolicy( &restored_execution_policy );
  EXPECT_EQ( restored_execution_policy, HYPRE_EXEC_HOST );
}

TEST_F( ParVectorTest, ReleasedHostVectorSupportsMfemAccessUnderDevicePolicy )
{
  constexpr HYPRE_BigInt global_size = 10;
  constexpr mfem::real_t entry = 7.0;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  test_utils::ScopedHypreSettings caller_memory( DeviceMemorySpace() );
  shared::ParVector vector( HostMemorySpace(), MPI_COMM_WORLD, global_size, row_starts.GetData() );
  vector.fill( entry );
  std::unique_ptr<mfem::HypreParVector> released( vector.release() );
  ASSERT_NE( released, nullptr );

  const auto& source = *released;
  shared::ParVector clone( DeviceMemorySpace(), source );
  EXPECT_EQ( shared::ConstParVectorView::memorySpaceOf( source ), HostMemorySpace() );
  EXPECT_EQ( clone.max(), entry );

  mfem::HypreParVector mfem_copy( source );
  EXPECT_EQ( mfem_copy.Max(), entry );
  EXPECT_EQ( shared::ConstParVectorView::memorySpaceOf( source ), DeviceMemorySpace() );
  EXPECT_EQ( source.HostRead()[0], entry );
}

#endif

TEST( MemorySpaceTest, ExecutionModesSelectConcreteMemory )
{
  EXPECT_EQ( shared::memorySpaceForExecution( shared::ExecutionMode::Sequential ), shared::MemorySpace::Host );
#ifdef TRIBOL_USE_OPENMP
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
  EXPECT_EQ( shared::hypreMemorySpaceForExecution( device_execution_mode ), shared::MemorySpace::Device );
#else
  EXPECT_EQ( shared::hypreMemorySpaceForExecution( device_execution_mode ), shared::MemorySpace::Host );
#endif
#endif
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
  shared::ParVectorView view( v.get() );
  const mfem::HypreParVector& const_vector = v.get();
  shared::ConstParVectorView const_view( const_vector );

  EXPECT_EQ( view.size(), v.size() );
  EXPECT_EQ( view.memorySpace(), memory_space );
  EXPECT_NEAR( view.max(), 1.0, 1e-12 );
  EXPECT_EQ( const_view.size(), v.size() );
  EXPECT_EQ( const_view.memorySpace(), memory_space );
  EXPECT_NEAR( const_view.dot( view ), 10.0, 1e-12 );

  // Operate on View
  shared::ParVector v2 = const_view * 2.0;
  EXPECT_NEAR( v2.max(), 2.0, 1e-12 );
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
  if ( v_host.size() > 0 ) {
    v_host[0] = 5.0;
    EXPECT_NEAR( v_host[0], 5.0, 1e-12 );
    EXPECT_NEAR( ( *v_host.operator->() )[0], 5.0, 1e-12 );
  }

  v.fill( 3.0 );
  EXPECT_NEAR( v.max(), 3.0, 1e-12 );
  EXPECT_NEAR( v.min(), 3.0, 1e-12 );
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
  EXPECT_NEAR( v3.max(), 5.0, 1e-12 );

  // v1 += v2
  v1 += v2;
  EXPECT_NEAR( v1.max(), 5.0, 1e-12 );

  // v1 - v2
  shared::ParVector v4 = v1 - v2;
  EXPECT_NEAR( v4.max(), 2.0, 1e-12 );

  // v1 -= v2
  v1 -= v2;
  EXPECT_NEAR( v1.max(), 2.0, 1e-12 );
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
  EXPECT_NEAR( v2.max(), 6.0, 1e-12 );

  // s * v
  shared::ParVector v3 = 4.0 * v;
  EXPECT_NEAR( v3.max(), 8.0, 1e-12 );

  // v *= s
  v *= 5.0;
  EXPECT_NEAR( v.max(), 10.0, 1e-12 );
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
  EXPECT_NEAR( v3.max(), 8.0, 1e-12 );

  // multiply in-place
  v1.multiplyInPlace( v2 );
  EXPECT_NEAR( v1.max(), 8.0, 1e-12 );

  // divide
  shared::ParVector v4 = v1.divide( v2 );
  EXPECT_NEAR( v4.max(), 2.0, 1e-12 );

  // divide in-place
  v1.divideInPlace( v2 );
  EXPECT_NEAR( v1.max(), 2.0, 1e-12 );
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
  EXPECT_NEAR( v2.max(), 0.5, 1e-12 );
  EXPECT_NEAR( v2.min(), 0.5, 1e-12 );

  // inverse in-place
  v1.inverseInPlace();
  EXPECT_NEAR( v1.max(), 0.5, 1e-12 );
  EXPECT_NEAR( v1.min(), 0.5, 1e-12 );

  // Test with zero and tolerance
  shared::ParVector v3( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v3.fill( 0.0 );
  v3.inverseInPlace( 1e-14 );
  EXPECT_NEAR( v3.max(), 0.0, 1e-12 );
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
  EXPECT_NEAR( v2.max(), 7.0, 1e-12 );
  EXPECT_EQ( v1.operator->(), nullptr );

  // Move assignment
  shared::ParVector v3( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v3 = std::move( v2 );
  EXPECT_NEAR( v3.max(), 7.0, 1e-12 );
  EXPECT_EQ( v2.operator->(), nullptr );

  // Release
  mfem::HypreParVector* raw = v3.release();
  EXPECT_NE( raw, nullptr );
  {
    test_utils::ScopedHypreSettings memory( memory_space );
    EXPECT_NEAR( raw->Max(), 7.0, 1e-12 );
    delete raw;
  }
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
  EXPECT_NEAR( v.max(), 1.0, 1e-12 );
  EXPECT_NEAR( v.min(), 1.0, 1e-12 );

  v.fill( 2.5 );
  EXPECT_NEAR( v.max(), 2.5, 1e-12 );
  EXPECT_NEAR( v.min(), 2.5, 1e-12 );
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
  EXPECT_NEAR( v2.max(), 3.0, 1e-12 );

  // Verify it's a deep copy
  v1.fill( 4.0 );
  EXPECT_NEAR( v1.max(), 4.0, 1e-12 );
  EXPECT_NEAR( v2.max(), 3.0, 1e-12 );

  // Copy assignment
  shared::ParVector v3( memory_space, MPI_COMM_WORLD, 10, row_starts.GetData() );
  v3.fill( 5.0 );
  v3 = v2;
  EXPECT_NEAR( v3.max(), 3.0, 1e-12 );

  // Verify deep copy for assignment
  v2.fill( 6.0 );
  EXPECT_NEAR( v2.max(), 6.0, 1e-12 );
  EXPECT_NEAR( v3.max(), 3.0, 1e-12 );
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
