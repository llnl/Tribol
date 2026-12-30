// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/** @file
 * @brief Check lazy products, distributed diagonal scaling and reductions, matrix ownership, and host and device
 * algebra.
 */
#include "shared/config.hpp"
#include "shared/common/BasicTypes.hpp"

#include <gtest/gtest.h>
#include <limits>
#include <type_traits>
#include "SlicErrorTest.hpp"

#include <HYPRE.h>
#include <_hypre_parcsr_mv.h>

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

#include "mfem.hpp"

#include "shared/math/ParVector.hpp"
#include "shared/math/ParSparseMat.hpp"
#include "ScopedHypreSettings.hpp"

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

class ParSparseMatTest : public ::testing::Test {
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

  std::unique_ptr<mfem::HypreParMatrix> ParMultWithMemoryLocation( const shared::ConstParSparseMatView& lhs,
                                                                   const shared::ConstParSparseMatView& rhs,
                                                                   HYPRE_MemoryLocation memory_location )
  {
    const auto execution_policy = memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
    test_utils::ScopedHypreSettings policy( memory_location, execution_policy );
    auto left = lhs.copyToMfem();
    auto right = rhs.copyToMfem();
    auto* result = mfem::ParMult( left.get(), right.get(), true );
    return std::unique_ptr<mfem::HypreParMatrix>( result );
  }

  void SetEntry( shared::ParVector& vector, int index, shared::RealT value )
  {
    const auto memory_space = vector.memorySpace();
    auto host_vector = vector.cloneTo( HostMemorySpace() );
    host_vector.readWrite()[index] = value;
    vector = host_vector.cloneTo( memory_space );
  }
};

class ParSparseMatMemorySpaceTest : public ParSparseMatTest,
                                    public ::testing::WithParamInterface<shared::MemorySpace> {};

TEST_F( ParSparseMatTest, MfemBackendForAlgebra )
{
  HYPRE_BigInt starts[] = { 0, 1 };
  shared::ParVector host( HostMemorySpace(), MPI_COMM_SELF, 1, starts );
  host.fill( 3.0 );
  EXPECT_EQ( host.globalSum(), 3.0 );

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  const auto space = test_utils::acceleratorMemorySpace();
  if ( mfem::Device::Allows( mfem::Backend::CUDA | mfem::Backend::RAJA_CUDA | mfem::Backend::HIP |
                             mfem::Backend::RAJA_HIP ) ) {
    shared::ParVector vector( space, MPI_COMM_SELF, 1, starts );
    vector.fill( 3.0 );
    EXPECT_EQ( vector.globalSum(), 3.0 );
    return;
  }

  EXPECT_SLIC_ERROR( shared::ParVector( space, MPI_COMM_SELF, 1, starts ) );
  EXPECT_SLIC_ERROR( shared::ParSparseMat::diagonalMatrix( space, MPI_COMM_SELF, 1, starts, 1.0 ) );

  // HYPRE can allocate GPU entries even when MFEM will run its loops on the CPU.
  test_utils::ScopedHypreSettings gpu_storage( space );
  auto vector = std::make_unique<mfem::HypreParVector>( MPI_COMM_SELF, 1, starts );
  ASSERT_EQ( shared::ParVector::memorySpaceOf( *vector ), space );
  EXPECT_SLIC_ERROR( shared::ConstParVectorView{ *vector } );
  EXPECT_SLIC_ERROR( shared::ParVectorView{ *vector } );
  EXPECT_SLIC_ERROR( shared::ParVector{ std::move( vector ) } );

  const int row_offsets[] = { 0, 1 };
  const HYPRE_BigInt columns[] = { 0 };
  const shared::RealT values[] = { 1.0 };
  auto matrix =
      std::make_unique<mfem::HypreParMatrix>( MPI_COMM_SELF, 1, 1, 1, row_offsets, columns, values, starts, starts );
  ASSERT_EQ( shared::ParSparseMat::memorySpaceOf( *matrix ), space );
  EXPECT_SLIC_ERROR( shared::ConstParSparseMatView{ *matrix } );
  EXPECT_SLIC_ERROR( shared::ParSparseMatView{ *matrix } );
  EXPECT_SLIC_ERROR( shared::ParSparseMat{ std::move( matrix ) } );
#endif
}

// MFEM must be able to use the released matrix under the caller's policy. Matching locations preserve the object.
TEST_P( ParSparseMatMemorySpaceTest, ReleaseUsesCallerMemorySpace )
{
  constexpr HYPRE_BigInt global_size = 10;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  const auto source = GetParam();
  for ( const auto destination : SupportedMemorySpaces() ) {
    test_utils::ScopedHypreSettings policy( destination );
    auto matrix = shared::ParSparseMat::diagonalMatrix( source, MPI_COMM_WORLD, global_size, row_starts, 3.0 );
    auto released = std::move( matrix ).intoMfem();
    ASSERT_NE( released, nullptr );
    EXPECT_EQ( std::move( matrix ).intoMfem(), nullptr );
    EXPECT_SLIC_ERROR( matrix.view() );
    EXPECT_EQ( shared::ParSparseMat::memorySpaceOf( *released ), destination );
    EXPECT_EQ( shared::activeHypreMemorySpace(), destination );
    shared::ConstParSparseMatView view( *released );
    auto x = view.domainVector();
    x.fill( 1.0 );
    EXPECT_EQ( ( view * x ).eval().globalMax(), 3.0 );
    auto* original = released.get();
    shared::ParSparseMat wrapped( std::move( released ) );
    released = std::move( wrapped ).intoMfem();
    EXPECT_EQ( released.get(), original );
  }
}

#ifdef TRIBOL_USE_UMPIRE
// HYPRE's build configuration determines which GPU allocation type it can create.
TEST_F( ParSparseMatTest, RejectUnsupportedGpuStorage )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  auto matrix = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, 5, starts, 2.0 );
  auto vector = matrix.domainVector();
  for ( auto space : { shared::MemorySpace::Device, shared::MemorySpace::Unified } ) {
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    if ( space == test_utils::acceleratorMemorySpace() ) {
      continue;
    }
#endif
    EXPECT_SLIC_ERROR( matrix.cloneTo( space ) );
    EXPECT_SLIC_ERROR( vector.cloneTo( space ) );
  }
  EXPECT_EQ( matrix.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( vector.memorySpace(), HostMemorySpace() );
}
#endif

// Test Construction
TEST_P( ParSparseMatMemorySpaceTest, Construction )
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

  auto row_starts_array = GetRowStarts( MPI_COMM_WORLD, size );

  // 1. From a memory-aware MFEM handle
  const auto memory_space = GetParam();
  auto m1 =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, size, row_starts_array, 1.0 ).intoMfem();
  shared::ParSparseMat psm1( std::move( m1 ) );
  EXPECT_EQ( psm1.localHeight(), local_size );

  // 2. From another owned MFEM matrix
  auto m2 =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, size, row_starts_array, 2.0 ).intoMfem();
  shared::ParSparseMat psm2( std::move( m2 ) );
  EXPECT_EQ( psm2.localHeight(), local_size );

  // 3. From SparseMatrix rvalue
  mfem::SparseMatrix diag( local_size );
  for ( int i = 0; i < local_size; ++i ) {
    diag.Set( i, i, 3.0 );
  }
  diag.Finalize();

  auto psm3 =
      shared::ParSparseMat::fromLocalBlock( memory_space, MPI_COMM_WORLD, size, size, row_starts_array.GetData(),
                                            row_starts_array.GetData(), std::move( diag ) );
  EXPECT_EQ( psm3.localHeight(), local_size );

  // basic, non-exhaustive check to make sure matrix multiplication is working
  auto x = psm3.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = psm3 * x;
  EXPECT_NEAR( y.globalMax(), 3.0, 1e-12 );
}

TEST_F( ParSparseMatTest, HostConstructionOwnsNormalizedHypreData )
{
  constexpr HYPRE_BigInt global_size = 10;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  test_utils::ScopedHypreSettings policy( HostMemorySpace() );
  auto matrix = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, global_size, row_starts, 2.0 )
                    .intoMfem();

  auto* hypre_matrix = static_cast<hypre_ParCSRMatrix*>( *matrix );
  ASSERT_NE( hypre_matrix, nullptr );
  EXPECT_EQ( matrix->OwnsDiag(), 3 );
  EXPECT_EQ( matrix->OwnsOffd(), -1 );
  EXPECT_EQ( matrix->OwnsColMap(), 1 );
  EXPECT_EQ( hypre_CSRMatrixRownnz( hypre_ParCSRMatrixDiag( hypre_matrix ) ), nullptr );
  EXPECT_EQ( hypre_CSRMatrixRownnz( hypre_ParCSRMatrixOffd( hypre_matrix ) ), nullptr );
  EXPECT_NE( matrix->GetRowStarts(), row_starts.GetData() );
  EXPECT_NE( matrix->GetColStarts(), row_starts.GetData() );
  const int partition_size = HYPRE_AssumedPartitionCheck() ? 2 : row_starts.Size();
  for ( int index = 0; index < partition_size; ++index ) {
    EXPECT_EQ( matrix->GetRowStarts()[index], row_starts[index] );
    EXPECT_EQ( matrix->GetColStarts()[index], row_starts[index] );
  }
}

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
TEST_F( ParSparseMatTest, HostConstructionAndDestructionRestoreDeviceGlobalPolicy )
{
  constexpr HYPRE_BigInt global_size = 10;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  test_utils::ScopedHypreSettings caller_memory( test_utils::acceleratorMemorySpace() );

  {
    auto matrix =
        shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, global_size, row_starts, 2.0 );
    EXPECT_EQ( matrix.memorySpace(), HostMemorySpace() );
    HYPRE_MemoryLocation memory_location;
    HYPRE_GetMemoryLocation( &memory_location );
    EXPECT_EQ( memory_location, HYPRE_MEMORY_DEVICE );
    HYPRE_ExecutionPolicy execution_policy;
    HYPRE_GetExecutionPolicy( &execution_policy );
    EXPECT_EQ( execution_policy, HYPRE_EXEC_DEVICE );
  }

  HYPRE_MemoryLocation memory_location;
  HYPRE_GetMemoryLocation( &memory_location );
  EXPECT_EQ( memory_location, HYPRE_MEMORY_DEVICE );
  HYPRE_ExecutionPolicy execution_policy;
  HYPRE_GetExecutionPolicy( &execution_policy );
  EXPECT_EQ( execution_policy, HYPRE_EXEC_DEVICE );
}

#endif

TEST_P( ParSparseMatMemorySpaceTest, ForwardingConstructor )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  int num_procs;
  MPI_Comm_size( MPI_COMM_WORLD, &num_procs );
  constexpr int global_size = 10;
  const int local_size = global_size / num_procs + ( rank < ( global_size % num_procs ) ? 1 : 0 );
  if ( rank == 0 ) {
    std::cout << "Testing Forwarding Constructor..." << std::endl;
  }

  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  const int row_starts_idx = HYPRE_AssumedPartitionCheck() ? 0 : rank;
  const HYPRE_BigInt first_global_row = row_starts[row_starts_idx];

  // The CSR input arrays can be destroyed before applying the matrix.
  auto create = [&]() {
    mfem::Array<int> I( local_size + 1 );
    mfem::Array<HYPRE_BigInt> J( local_size );
    mfem::Array<mfem::real_t> data( local_size );
    for ( int i = 0; i < local_size; ++i ) {
      I[i] = i;
      J[i] = first_global_row + i;
      data[i] = 7.0;
    }
    I[local_size] = local_size;
    return shared::ParSparseMat::fromCSR(
        GetParam(), MPI_COMM_WORLD, global_size, global_size,
        { { I.HostRead(), I.Size() }, { J.HostRead(), J.Size() }, { data.HostRead(), data.Size() } },
        row_starts.HostRead(), row_starts.HostRead() );
  };
  auto A = create();

  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = A * x;
  EXPECT_NEAR( y.globalMax(), 7.0, 1e-12 );
  EXPECT_NEAR( y.globalMin(), 7.0, 1e-12 );
}

TEST_F( ParSparseMatTest, FromCSRRejectsInvalidInputOnAnyRank )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  const int offsets[] = { 0, 1 };
  HYPRE_BigInt column = rank;
  const shared::RealT value = 1.0;
  const shared::HostCSRView csr{ { offsets, 2 }, { &column, 1 }, { &value, 1 } };
  auto construct = [&]( shared::MemorySpace space ) {
    return shared::ParSparseMat::fromCSR( space, MPI_COMM_WORLD, ranks, ranks, csr, starts.GetData(),
                                          starts.GetData() );
  };

  const bool abort_on_error = axom::slic::isAbortOnErrorsEnabled();
  axom::slic::disableAbortOnError();
  // Only rank zero supplies a bad column. Every rank must throw before MFEM starts building the matrix.
  if ( rank == 0 ) {
    column = ranks;
  }
  EXPECT_THROW( construct( HostMemorySpace() ), std::invalid_argument );
  column = rank;
  EXPECT_THROW( construct( rank == 0 ? shared::MemorySpace::Dynamic : HostMemorySpace() ), std::invalid_argument );
  axom::slic::setAbortOnError( abort_on_error );
}

#ifdef TRIBOL_DEBUG
TEST_F( ParSparseMatTest, LocalBlockCollectivelyRejectsWrongHeight )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  auto construct = [&]( int height ) {
    mfem::SparseMatrix block( height, 1 );
    block.Set( 0, 0, 1.0 );
    block.Finalize();
    return shared::ParSparseMat::fromLocalBlock( HostMemorySpace(), MPI_COMM_WORLD, ranks, ranks, starts.GetData(),
                                                 starts.GetData(), std::move( block ) );
  };
  EXPECT_SLIC_ERROR( construct( rank == 0 ? 2 : 1 ) );
  EXPECT_EQ( construct( 1 ).localHeight(), 1 );
}

TEST_F( ParSparseMatTest, FromCSRRejectsGapsAndOverlaps )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const int partition_index = HYPRE_AssumedPartitionCheck() ? 0 : rank;
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  auto construct = [&]( const mfem::Array<HYPRE_BigInt>& rows, const mfem::Array<HYPRE_BigInt>& cols ) {
    // Give each declared row zero entries so the local CSR is valid even when a rank changes its row range.
    const int local_rows = rows[partition_index + 1] - rows[partition_index];
    mfem::Array<int> offsets( local_rows + 1 );
    offsets = 0;
    return shared::ParSparseMat::fromCSR( HostMemorySpace(), MPI_COMM_WORLD, ranks, ranks,
                                          { { offsets.GetData(), offsets.Size() }, {}, {} }, rows.GetData(),
                                          cols.GetData() );
  };
  auto check_both_partitions = [&]( const mfem::Array<HYPRE_BigInt>& invalid ) {
    EXPECT_SLIC_ERROR( construct( invalid, starts ) );
    EXPECT_SLIC_ERROR( construct( starts, invalid ) );
  };

  auto invalid = starts;
  if ( rank == 0 ) {
    ++invalid[partition_index];
  }
  check_both_partitions( invalid );

  invalid = starts;
  if ( rank == ranks - 1 ) {
    --invalid[partition_index + 1];
  }
  check_both_partitions( invalid );

  if ( ranks > 1 ) {
    // Keep both outer boundaries valid. Only the boundary shared by ranks zero and one has a gap or overlap.
    for ( int shift : { -1, 1 } ) {
      invalid = starts;
      if ( rank == 0 ) {
        invalid[partition_index + 1] += shift;
      }
      check_both_partitions( invalid );
    }
  }
}
#endif

TEST_F( ParSparseMatTest, FromCSRAcceptsEmptyOwnershipRanges )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  // Rank zero owns the only row. The other ranks still own columns and participate in construction.
  auto rows = GetRowStarts( MPI_COMM_WORLD, 1 );
  auto cols = GetRowStarts( MPI_COMM_WORLD, ranks );
  const int local_rows = rank == 0 ? 1 : 0;
  const int offsets[] = { 0, 0 };
  auto matrix =
      shared::ParSparseMat::fromCSR( HostMemorySpace(), MPI_COMM_WORLD, 1, ranks,
                                     { { offsets, local_rows + 1 }, {}, {} }, rows.GetData(), cols.GetData() );
  EXPECT_EQ( matrix.localHeight(), local_rows );
}

TEST_F( ParSparseMatTest, FromCSRRejectsOversizedLocalWidth )
{
  HYPRE_BigInt width = std::min<HYPRE_BigInt>( std::numeric_limits<int>::max(), std::numeric_limits<HYPRE_Int>::max() );
  if ( width == std::numeric_limits<HYPRE_BigInt>::max() ) {
    GTEST_SKIP() << "Global indices cannot represent an oversized local interval.";
  }
  ++width;
  HYPRE_BigInt rows[] = { 0, 1 };
  HYPRE_BigInt cols[] = { 0, width };
  const int offsets[] = { 0, 1 };
  const HYPRE_BigInt column = 0;
  const shared::RealT value = 1.0;
  const shared::HostCSRView csr{ { offsets, 2 }, { &column, 1 }, { &value, 1 } };
  EXPECT_SLIC_ERROR( shared::ParSparseMat::fromCSR( HostMemorySpace(), MPI_COMM_SELF, 1, width, csr, rows, cols ) );
}

// A finalized local block can be consumed, and its input owner can be destroyed before multiplication.
TEST_P( ParSparseMatMemorySpaceTest, LocalBlockFactory )
{
  int ranks = 1;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto rows = GetRowStarts( MPI_COMM_WORLD, ranks );
  auto cols = GetRowStarts( MPI_COMM_WORLD, 2 * ranks );
  auto construct = [&]() {
    mfem::SparseMatrix block( 1, 2 );
    block.Set( 0, 1, 3.0 );
    block.Finalize();
    return shared::ParSparseMat::fromLocalBlock( GetParam(), MPI_COMM_WORLD, ranks, 2 * ranks, rows.GetData(),
                                                 cols.GetData(), std::move( block ) );
  };
  auto A = construct();
  auto x = A.domainVector();
  x.fill( 2.0 );
  EXPECT_EQ( ( A * x ).eval().globalSum(), 6.0 * ranks );
  auto exported = std::move( A ).intoMfem( shared::MemorySpace::Host );
  ASSERT_TRUE( exported );
  EXPECT_EQ( exported->Height(), 1 );
  EXPECT_EQ( exported->Width(), 2 );
}

// Test View
TEST_P( ParSparseMatMemorySpaceTest, View )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing View..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );

  // Construct View
  shared::ParSparseMatView view( A );

  EXPECT_EQ( view.localHeight(), A.localHeight() );
  EXPECT_EQ( view.memorySpace(), memory_space );

  // Operate on View
  shared::ParSparseMat B = view * 2.0;
  // creates a shared::ParVector compatible with the dimensions of B and using the same MPI_Comm
  auto x = B.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = B * x;
  EXPECT_NEAR( y.globalMax(), 4.0, 1e-12 );
}

// Test Addition
TEST_P( ParSparseMatMemorySpaceTest, Addition )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Addition..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );
  shared::ParSparseMat B = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );

  // A + B
  shared::ParSparseMat C = A + B;
  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = C * x;
  // Result should be C*x = (A+B)*x = (2+3)*1 = 5
  EXPECT_NEAR( y.globalMax(), 5.0, 1e-12 );
  EXPECT_NEAR( y.globalMin(), 5.0, 1e-12 );

  // A += B
  A += B;
  y = A * x;
  EXPECT_NEAR( y.globalMax(), 5.0, 1e-12 );
}

// Test Subtraction
TEST_P( ParSparseMatMemorySpaceTest, Subtraction )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Subtraction..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 5.0 );
  shared::ParSparseMat B = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );

  // A - B
  shared::ParSparseMat C = A - B;
  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = C * x;
  // Result should be (5-2)*1 = 3
  EXPECT_NEAR( y.globalMax(), 3.0, 1e-12 );

  // A -= B
  A -= B;
  y = A * x;
  EXPECT_NEAR( y.globalMax(), 3.0, 1e-12 );
}

// Test Scalar Multiplication
TEST_P( ParSparseMatMemorySpaceTest, ScalarMult )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Scalar Multiplication..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );

  // A * s
  shared::ParSparseMat B = A * 3.0;
  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = B * x;
  EXPECT_NEAR( y.globalMax(), 6.0, 1e-12 );

  // s * A
  shared::ParSparseMat C = 4.0 * A;
  y = C * x;
  EXPECT_NEAR( y.globalMax(), 8.0, 1e-12 );
}

// Test Matrix Multiplication
TEST_P( ParSparseMatMemorySpaceTest, MatrixMult )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Matrix Multiplication..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );
  shared::ParSparseMat B = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );

  // A * B
  shared::ParSparseMat C = A * B;
  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = C * x;
  // Result should be (2*3)*1 = 6
  EXPECT_NEAR( y.globalMax(), 6.0, 1e-12 );

  // A *= B
  A *= B;
  y = A * x;
  EXPECT_NEAR( y.globalMax(), 6.0, 1e-12 );
}

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
TEST_F( ParSparseMatTest, DeviceAlgebraUsesExplicitClones )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing explicit device matrix algebra..." << std::endl;
  }

  test_utils::ScopedHypreSettings caller_memory( HostMemorySpace() );
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  auto A_host = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, 10, row_starts, 2.0 );
  auto B_host = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, 10, row_starts, 3.0 );
  auto I_host = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, 10, row_starts, 1.0 );
  auto A = A_host.cloneTo( test_utils::acceleratorMemorySpace() );
  auto B = B_host.cloneTo( test_utils::acceleratorMemorySpace() );
  auto I = I_host.cloneTo( test_utils::acceleratorMemorySpace() );

  auto raw_mult = ParMultWithMemoryLocation( A, B, HYPRE_MEMORY_DEVICE );
  ASSERT_NE( raw_mult, nullptr );

  shared::ParSparseMatView device_view( A );
  EXPECT_EQ( device_view.memorySpace(), test_utils::acceleratorMemorySpace() );

  shared::ParSparseMat external_result( std::move( raw_mult ) );
  EXPECT_EQ( external_result.memorySpace(), test_utils::acceleratorMemorySpace() );
  auto x = external_result.domainVector();
  x.fill( 1.0 );

  shared::ParVector y = external_result * x;
  EXPECT_NEAR( y.globalMax(), 6.0, 1e-12 );

  auto sum = external_result + A;
  y = sum * x;
  EXPECT_NEAR( y.globalMax(), 8.0, 1e-12 );

  auto transposed = external_result.transpose();
  y = transposed * x;
  EXPECT_NEAR( y.globalMax(), 6.0, 1e-12 );

  auto rap_result = transpose( I ) * external_result * I;
  y = rap_result * x;
  EXPECT_NEAR( y.globalMax(), 6.0, 1e-12 );

  EXPECT_EQ( A_host.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( B_host.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( I_host.memorySpace(), HostMemorySpace() );
  HYPRE_MemoryLocation restored_memory_location;
  HYPRE_GetMemoryLocation( &restored_memory_location );
  EXPECT_EQ( restored_memory_location, HYPRE_MEMORY_HOST );
  HYPRE_ExecutionPolicy restored_execution_policy;
  HYPRE_GetExecutionPolicy( &restored_execution_policy );
  EXPECT_EQ( restored_execution_policy, HYPRE_EXEC_HOST );
}

TEST_F( ParSparseMatTest, DeviceClonesPreserveOffRankEntries )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  int num_ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &num_ranks );
  if ( num_ranks < 2 ) {
    GTEST_SKIP() << "Off-rank clone coverage requires at least two MPI ranks.";
  }

  constexpr int local_num_rows = 1;
  const HYPRE_BigInt global_size = num_ranks;
  int row_offsets[]{ 0, 1 };
  HYPRE_BigInt column_indices[]{ ( rank + 1 ) % num_ranks };
  constexpr shared::RealT off_rank_value = 4.0;
  shared::RealT values[]{ off_rank_value };
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  auto host_matrix =
      shared::ParSparseMat::fromCSR( HostMemorySpace(), MPI_COMM_WORLD, global_size, global_size,
                                     { { row_offsets, local_num_rows + 1 }, { column_indices, 1 }, { values, 1 } },
                                     row_starts.GetData(), row_starts.GetData() );

  auto device_matrix = host_matrix.cloneTo( test_utils::acceleratorMemorySpace() );
  auto device_clone = device_matrix.cloneTo( test_utils::acceleratorMemorySpace() );

  auto input = device_matrix.domainVector();
  input.fill( 1.0 );
  EXPECT_NEAR( ( device_matrix * input ).eval().globalMax(), off_rank_value, 1e-12 );
  EXPECT_NEAR( ( device_clone * input ).eval().globalMax(), off_rank_value, 1e-12 );
}
#endif

// Test Matrix-Vector Multiplication
TEST_P( ParSparseMatMemorySpaceTest, MatVecMult )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Matrix-Vector Multiplication..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );
  auto x_owned = A.rangeVector();
  x_owned.fill( 1.0 );
  shared::ConstParVectorView x( x_owned );

  // y = A * x
  shared::ParVector y = A * x;
  EXPECT_NEAR( y.globalMax(), 2.0, 1e-12 );
}

// Test Vector-Matrix Multiplication
TEST_P( ParSparseMatMemorySpaceTest, VecMatMult )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Vector-Matrix Multiplication..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );
  auto x = A.domainVector();
  x.fill( 1.0 );

  // y = x^T * A
  shared::ParVector y = transpose( A ) * x;
  EXPECT_NEAR( y.globalMax(), 3.0, 1e-12 );
  EXPECT_NEAR( y.globalMin(), 3.0, 1e-12 );
}

// Test Elimination
TEST_P( ParSparseMatMemorySpaceTest, Elimination )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Elimination..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );

  // Eliminate row 0 (globally)
  // Determine if I own row 0
  mfem::Array<int> indices_to_elim;
  int row_starts_idx = HYPRE_AssumedPartitionCheck() ? 0 : rank;
  if ( row_starts[row_starts_idx] == 0 ) {
    indices_to_elim.Append( 0 );
  }
  A.eliminateRows( indices_to_elim );

  // Check if row 0 is identity (or zero with diagonal 1)
  // Diagonal matrix means we can just check multiplication
  auto x = A.rangeVector();
  x.fill( 1.0 );
  shared::ParVector y = A * x;  // y = A * x
  auto y_host = y.cloneTo( HostMemorySpace() );

  // if rank owns row 0, the result for that row should be 0.0 * x[0] = 0.0 (since diag is 0.0)
  // other rows should be 3.0

  // local row 0 on rank 0 is global row 0
  if ( rank == 0 ) {
    EXPECT_NEAR( y_host.read()[0], 0.0, 1e-12 );
    for ( int i = 1; i < y_host.localSize(); ++i ) {
      EXPECT_NEAR( y_host.read()[i], 3.0, 1e-12 );
    }
  } else {
    for ( int i = 0; i < y_host.localSize(); ++i ) {
      EXPECT_NEAR( y_host.read()[i], 3.0, 1e-12 );
    }
  }

  A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );
  shared::ParSparseMat Ae = A.eliminateRowsCols( indices_to_elim );
  x.fill( 1.0 );
  y = A * x;
  shared::ParVector ye = Ae * x;
  y_host = y.cloneTo( HostMemorySpace() );
  auto ye_host = ye.cloneTo( HostMemorySpace() );
  for ( int i = 0; i < y_host.localSize(); ++i ) {
    EXPECT_NEAR( y_host.read()[i] + ye_host.read()[i], 3.0, 1e-12 );
  }

  A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );
  int num_procs;
  MPI_Comm_size( MPI_COMM_WORLD, &num_procs );

  // Eliminate last local col
  auto last_local_col = A.localWidth() - 1;
  mfem::Array<int> cols_to_elim( { last_local_col } );

  Ae = A.eliminateCols( cols_to_elim );

  // Now check A * e_last = 0
  // Create vector with 1 at last_local_col, 0 elsewhere
  auto x_last = A.rangeVector();
  x_last.fill( 0.0 );
  SetEntry( x_last, last_local_col, 1.0 );
  shared::ParVector y_last = A * x_last;
  auto y_last_host = y_last.cloneTo( HostMemorySpace() );
  EXPECT_NEAR( y_last_host.read()[last_local_col], 0.0, 1e-12 );

  // Check Ae * e_last = original value
  ye = Ae * x_last;
  shared::RealT expected_val = 3.0;

  ye_host = ye.cloneTo( HostMemorySpace() );
  EXPECT_NEAR( ye_host.read()[last_local_col], expected_val, 1e-12 );
}

// Test Transpose and Square
TEST_P( ParSparseMatMemorySpaceTest, TransposeSquare )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Transpose and Square..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );

  // Transpose (Diagonal matrix is symmetric)
  shared::ParSparseMat At = A.transpose();
  auto x = At.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = At * x;
  EXPECT_NEAR( y.globalMax(), 2.0, 1e-12 );

  // Square
  shared::ParSparseMat A2 = A * A;
  y = A2 * x;
  EXPECT_NEAR( y.globalMax(), 4.0, 1e-12 );
}

// A parallel wrapper around a caller-owned diagonal block cannot transfer that block's storage.
TEST_F( ParSparseMatTest, RejectExternalBlock )
{
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  test_utils::ScopedHypreSettings policy( HostMemorySpace() );
  mfem::SparseMatrix block( 1 );
  block.Set( 0, 0, 2.0 );
  block.Finalize();
  auto external = std::make_unique<mfem::HypreParMatrix>( MPI_COMM_WORLD, ranks, starts.GetData(), &block );
  EXPECT_SLIC_ERROR( shared::ParSparseMat( std::move( external ) ) );
  EXPECT_EQ( block.HostReadData()[0], 2.0 );
}

TEST_F( ParSparseMatTest, RejectBorrowedHypreMatrixHandle )
{
  test_utils::ScopedHypreSettings policy( HostMemorySpace() );
  constexpr HYPRE_BigInt global_size = 4;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  auto original =
      shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, global_size, starts, 3.0 ).copyToMfem();
  auto* raw = static_cast<hypre_ParCSRMatrix*>( *original );

  constexpr bool mfem_owns_hypre_handle = false;
  auto borrowed = std::make_unique<mfem::HypreParMatrix>( raw, mfem_owns_hypre_handle );
  EXPECT_SLIC_ERROR( shared::ParSparseMat{ std::move( borrowed ) } );

  shared::HypreMatrixHandle reference( new mfem::HypreParMatrix() );
  reference->MakeRef( *original );
  EXPECT_SLIC_ERROR( shared::ParSparseMat{ std::move( reference ) } );

  // Rejecting the borrowers must leave the original matrix usable and eligible for a zero-copy transfer.
  shared::ParSparseMat owner( std::move( original ) );
  EXPECT_EQ( rowSums( owner ).globalMin(), 3.0 );
  auto released = std::move( owner ).intoMfem();
  EXPECT_EQ( static_cast<hypre_ParCSRMatrix*>( *released ), raw );
}

TEST_F( ParSparseMatTest, BorrowIJMatrixInitializesSharedNonzeroCount )
{
  test_utils::ScopedHypreSettings policy( HostMemorySpace() );
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const HYPRE_BigInt row = rank;
  HYPRE_IJMatrix ij = nullptr;
  ASSERT_EQ( HYPRE_IJMatrixCreate( MPI_COMM_WORLD, row, row, row, row, &ij ), 0 );
  ASSERT_EQ( HYPRE_IJMatrixSetObjectType( ij, HYPRE_PARCSR ), 0 );
  ASSERT_EQ( HYPRE_IJMatrixInitialize( ij ), 0 );
  // Give the last rank an empty row in a multi-rank run.
  if ( rank == 0 || rank < ranks - 1 ) {
    HYPRE_Int entries = 1;
    const HYPRE_Complex value = 2.0;
    ASSERT_EQ( HYPRE_IJMatrixSetValues( ij, 1, &entries, &row, &row, &value ), 0 );
    if ( ranks > 1 ) {
      const HYPRE_BigInt neighbor = rank + 1;
      const HYPRE_Complex small_value = 0.25;
      ASSERT_EQ( HYPRE_IJMatrixSetValues( ij, 1, &entries, &row, &neighbor, &small_value ), 0 );
    }
  }
  ASSERT_EQ( HYPRE_IJMatrixAssemble( ij ), 0 );
  void* object = nullptr;
  ASSERT_EQ( HYPRE_IJMatrixGetObject( ij, &object ), 0 );
  auto* parcsr = static_cast<hypre_ParCSRMatrix*>( object );
  {
    mfem::HypreParMatrix external( parcsr, false );
    if ( external.NNZ() < 0 ) {
      EXPECT_SLIC_ERROR( shared::ConstParSparseMatView( external ).globalNonzeros() );
    }
  }
  {
    auto wrapper = shared::borrowIJMatrix( ij );
    EXPECT_EQ( wrapper->NNZ(), ranks == 1 ? 1 : 2 * ( ranks - 1 ) );
    // A rank may create a new view and read the initialized count independently of its peers.
    if ( rank == 0 ) {
      EXPECT_EQ( shared::ParSparseMatView( *wrapper ).globalNonzeros(), wrapper->NNZ() );
      EXPECT_EQ( shared::ConstParSparseMatView( *wrapper ).globalNonzeros(), wrapper->NNZ() );
    }
  }
  // Drop the small off-diagonal entries on the owner and import the new pattern.
  ASSERT_EQ( hypre_ParCSRMatrixDropSmallEntries( parcsr, 1.0, 0 ), 0 );
  EXPECT_EQ( shared::borrowIJMatrix( ij )->NNZ(), std::max( ranks - 1, 1 ) );
  EXPECT_EQ( HYPRE_IJMatrixDestroy( ij ), 0 );
}

#if defined( HYPRE_USING_HOST_MEMORY )
// A logical device allocation is still CPU storage in a host-only HYPRE build.
TEST_F( ParSparseMatTest, LogicalDeviceOnHost )
{
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  test_utils::ScopedHypreSettings policy( HYPRE_MEMORY_DEVICE, HYPRE_EXEC_HOST );
  mfem::SparseMatrix block( 1 );
  block.Set( 0, 0, 2.0 );
  block.Finalize();
  mfem::HypreParMatrix matrix( MPI_COMM_WORLD, ranks, starts.GetData(), &block );
  shared::ConstParSparseMatView view( matrix );
  EXPECT_EQ( view.memorySpace(), HostMemorySpace() );
  EXPECT_EQ( rowSums( view ).globalMin(), 2.0 );
}
#endif

// MFEM vectors on MPI_COMM_SELF have the right local length but the wrong global distribution.
TEST_P( ParSparseMatMemorySpaceTest, DistributedMfemOperands )
{
  static_assert( !std::is_constructible_v<shared::MatVecProduct, shared::MatrixAction, mfem::HypreParVector&&> );
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  test_utils::ScopedHypreSettings policy( GetParam() );
  auto A = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, ranks, starts, 2.0 );
  mfem::HypreParVector x( MPI_COMM_WORLD, ranks, starts.GetData() ), y( MPI_COMM_WORLD, ranks, starts.GetData() );
  shared::ParVectorView( x ).fill( 3.0 );
  ( A * x ).evalTo( y );
  EXPECT_EQ( shared::ConstParVectorView( y ).globalMin(), 6.0 );
  if ( ranks > 1 ) {
    auto local = GetRowStarts( MPI_COMM_SELF, 1 );
    mfem::HypreParVector wrong( MPI_COMM_SELF, 1, local.GetData() );
    EXPECT_SLIC_ERROR( ( A * wrong ).eval() );
    EXPECT_SLIC_ERROR( ( transpose( A ) * wrong ).eval() );
    EXPECT_SLIC_ERROR( ( A * x ).evalTo( wrong ) );
  }
}

TEST_F( ParSparseMatTest, CollectiveOperandMismatch )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  if ( ranks != 3 ) {
    GTEST_SKIP() << "This partition pair requires three ranks.";
  }

  // Both partitions cover all four entries. Only ranks one and two see that the middle boundary moved.
  constexpr int global_size = 4;
  HYPRE_BigInt first[] = { 0, 1, 2, global_size };
  HYPRE_BigInt second[] = { 0, 1, 3, global_size };
  const int start = HYPRE_AssumedPartitionCheck() ? rank : 0;
  auto A = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, global_size, first + start, 2.0 );
  auto B = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, global_size, second + start, 3.0 );
  auto x = A.domainVector();
  auto y = B.domainVector();
  x.fill( 2.0 );
  y.fill( 1.0 );
  EXPECT_EQ( x.compatible( y ), rank == 0 );
  EXPECT_SLIC_ERROR( x.dot( y ) );
  EXPECT_EQ( x.dot( x ), 16.0 );

#ifdef TRIBOL_DEBUG
  EXPECT_SLIC_ERROR( A * B );
  EXPECT_SLIC_ERROR( A + B );
  EXPECT_SLIC_ERROR( transpose( A ) * B * A );
  EXPECT_SLIC_ERROR( transpose( A ) * A * B );
  EXPECT_SLIC_ERROR( A *= diag( y ) );
  EXPECT_SLIC_ERROR( diag( y ) * A * A );
  EXPECT_SLIC_ERROR( transpose( A ) * diag( y ) * A );
  const auto wrong_input = A * y;
  EXPECT_SLIC_ERROR( wrong_input.eval() );
  auto Ax = A * x;
  EXPECT_SLIC_ERROR( y += Ax );
  EXPECT_SLIC_ERROR( ( Ax + 2.0 * y ).eval() );
  EXPECT_EQ( y.globalSum(), 4.0 );

  // Assignment can reuse rank zero's output and replace the other ranks' storage. All ranks still multiply once.
  y = Ax;
  EXPECT_TRUE( y.compatible( x ) );
  EXPECT_EQ( y.globalSum(), 16.0 );
#endif
}

// Eager operators must preserve their results across changes to A. Temporary products must finish before destruction.
TEST_P( ParSparseMatMemorySpaceTest, TemporaryExpressions )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  auto A = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, 5, starts, 2.0 );
  auto B = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, 5, starts, 3.0 );
  auto x = A.domainVector();
  x.fill( 1.0 );
  auto neg = -A;
  auto half = A / 2.0;
  A += 2.0 * B;
  auto deferred = transpose( A ) * ( 2.0 * x );
  static_assert( std::is_same_v<decltype( deferred ), shared::MatVecProduct> );
  EXPECT_EQ( diagonal( neg ).globalMax(), -2.0 );
  EXPECT_EQ( diagonal( half ).globalMin(), 1.0 );
  EXPECT_EQ( deferred.eval().globalMin(), 16.0 );
  EXPECT_EQ( ( A * ( 2.0 * x ) ).eval().globalMin(), 16.0 );
  A -= 2.0 * B;
  EXPECT_EQ( rowSums( A + B + A ).globalMin(), 7.0 );
  EXPECT_EQ( diagonal( ( A * B ) / 2.0 ).globalMin(), 3.0 );
  EXPECT_EQ( diagonal( diag( x ) * A + diag( x ) * B ).globalMin(), 5.0 );
  EXPECT_EQ( ( ( A * B ) * x ).globalMin(), 6.0 );
  EXPECT_EQ( ( A * x + B * x + A * x ).globalMin(), 7.0 );
  EXPECT_EQ( dot( -( x + x ), x ), -10.0 );
  EXPECT_EQ( x.dot( ( x + x ) / 2.0 ), 5.0 );
  EXPECT_EQ( ( ( x + x ) + 2.0 * x ).globalMax(), 4.0 );
  A *= B * B;
  A -= B * B;
  EXPECT_EQ( diagonal( A ).globalMin(), 9.0 );
}

// Every rank references a column on the next rank. Using a local factor instead changes the row sum.
TEST_P( ParSparseMatMemorySpaceTest, DistributedScaling )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const int next = ( rank + 1 ) % ranks;
  auto starts = GetRowStarts( MPI_COMM_WORLD, 2 * ranks );
  mfem::Array<int> offsets( { 0, 2, 3 } );
  mfem::Array<HYPRE_BigInt> columns( { 2 * rank, 2 * next + 1, 2 * rank } );
  mfem::Array<shared::RealT> entries( { 2.0, 3.0, 4.0 } );
  auto A = shared::ParSparseMat::fromCSR( GetParam(), MPI_COMM_WORLD, 2 * ranks, 2 * ranks,
                                          { { offsets.HostRead(), offsets.Size() },
                                            { columns.HostRead(), columns.Size() },
                                            { entries.HostRead(), entries.Size() } },
                                          starts.GetData(), starts.GetData() );
  auto l = A.rangeVector();
  l.fill( 2.0 );
  auto r = A.domainVector();
  r.fill( rank + 1.0 );
  const shared::ParSparseMat B = diag( l ) * A * diag( r );
  auto sums = rowSums( B ).cloneTo( HostMemorySpace() );
  EXPECT_EQ( sums.read()[0], 4.0 * ( rank + 1 ) + 6.0 * ( next + 1 ) );
  EXPECT_EQ( sums.read()[1], 8.0 * ( rank + 1 ) );
  auto d = diagonal( B ).cloneTo( HostMemorySpace() );
  EXPECT_EQ( d.read()[0], 4.0 * ( rank + 1 ) );
  EXPECT_EQ( d.read()[1], 0.0 );
  EXPECT_EQ( rowSums( A ).globalMax(), 5.0 );
  // The weighted transpose product must include remote contributions to the second column.
  const shared::ParSparseMat weighted = transpose( A ) * diag( r ) * A;
  const shared::ParVector Ax = A * l;
  const auto expected = transpose( A ) * ( diag( r ) * Ax );
  EXPECT_EQ( ( weighted * l - expected ).globalNormL2(), 0.0 );
  A *= diag( r );
  A = diag( l ) * A;
  EXPECT_EQ( ( rowSums( A ) - rowSums( B ) ).globalNormL2(), 0.0 );
  const auto pointwise = diag( l ) * r;
  EXPECT_EQ( pointwise.globalMax(), 2.0 * ranks );
}

TEST_P( ParSparseMatMemorySpaceTest, SingleLocalOutputAccumulatesNeighborAndPreviousValue )
{
  int rank, ranks;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  if ( ranks < 2 ) {
    GTEST_SKIP() << "The off-diagonal block requires a neighboring rank.";
  }
  auto starts = GetRowStarts( MPI_COMM_WORLD, ranks );
  const int next = ( rank + 1 ) % ranks;
  const int previous = ( rank + ranks - 1 ) % ranks;
  const int offsets[] = { 0, 2 };
  const HYPRE_BigInt columns[] = { rank, next };
  const shared::RealT entries[] = { 2.0, 3.0 };
  auto A = shared::ParSparseMat::fromCSR( GetParam(), MPI_COMM_WORLD, ranks, ranks,
                                          { { offsets, 2 }, { columns, 2 }, { entries, 2 } }, starts.GetData(),
                                          starts.GetData() );
  auto y = A.domainVector();
  y.fill( rank + 1.0 );
  y = A * y + 4.0 * y;
  auto forward = y.cloneTo( HostMemorySpace() );
  EXPECT_EQ( forward.read()[0], 6.0 * ( rank + 1 ) + 3.0 * ( next + 1 ) );
  y.fill( rank + 1.0 );
  y = transpose( A ) * y + 4.0 * y;
  auto transposed = y.cloneTo( HostMemorySpace() );
  EXPECT_EQ( transposed.read()[0], 6.0 * ( rank + 1 ) + 3.0 * ( previous + 1 ) );
}

// Unequal coefficients distinguish the product and addend, including when all vectors alias.
TEST_P( ParSparseMatMemorySpaceTest, ScaledExpressions )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  auto A = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, 5, starts.GetData(), 2.0 );
  auto B = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, 5, starts.GetData(), 3.0 );
  auto x = A.domainVector();
  auto y = A.rangeVector();
  x.fill( 1.0 );
  y.fill( 3.0 );
  auto storage = y.read().data();
  y += 2.0 * x;
  EXPECT_EQ( y.globalMin(), 5.0 );
  y -= 2.0 * x;
  const auto z = 3.0 * x - 2.0 * y;
  EXPECT_EQ( z.globalMax(), -3.0 );
  y = 2.0 * A * x + 3.0 * y;
  EXPECT_EQ( y.globalMin(), 13.0 );
  EXPECT_EQ( y.read().data(), storage );
  y = 2.0 * A * y - 3.0 * y;
  EXPECT_EQ( y.globalMin(), 13.0 );
  shared::ParVector independent = 2.0 * A * x + 3.0 * y;
  EXPECT_EQ( independent.globalMin(), 43.0 );
  EXPECT_EQ( y.globalMax(), 13.0 );
  auto difference = A - 2.0 * B;
  EXPECT_EQ( diagonal( difference ).globalMin(), -4.0 );
  EXPECT_EQ( ( y - 2.0 * x ).globalMin(), 11.0 );
  const auto nested = transpose( B ) * ( A * ( B * x ) );
  EXPECT_EQ( nested.globalMin(), 18.0 );
  auto C = 3.0 * A - 4.0 * B;
  EXPECT_EQ( diagonal( C ).globalMin(), -6.0 );
  C /= 2.0;
  shared::ParSparseMat D = -C;
  EXPECT_EQ( diagonal( D ).globalMin(), 3.0 );
  shared::ParSparseMat E = A / 2.0;
  EXPECT_EQ( diagonal( E ).globalMin(), 1.0 );
  auto v = y / 2.0;
  v /= 2.0;
  EXPECT_EQ( ( -v ).globalMax(), -3.25 );
  EXPECT_SLIC_ERROR( v /= 0.0 );
  EXPECT_SLIC_ERROR( C /= 0.0 );
}

// With identical rows and unequal factors, row scaling gives distinct row sums while column scaling gives equal sums.
TEST_P( ParSparseMatMemorySpaceTest, ScaledRows )
{
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const HYPRE_BigInt global_size = 2 * ranks;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  mfem::SparseMatrix block( 2 );
  for ( int row = 0; row < 2; ++row ) {
    block.Set( row, 0, 1.0 );
    block.Set( row, 1, 1.0 );
  }
  block.Finalize();
  auto matrix = shared::ParSparseMat::fromLocalBlock( GetParam(), MPI_COMM_WORLD, global_size, global_size,
                                                      starts.GetData(), starts.GetData(), std::move( block ) );
  auto factors = matrix.rangeVector();
  auto values = factors.write();
  mfem::forall_switch( GetParam() != HostMemorySpace(), 2, [=] MFEM_HOST_DEVICE( int i ) { values[i] = 2.0 + i; } );

  const shared::ParSparseMat scaled = diag( factors ) * matrix;
  auto ones = matrix.domainVector();
  ones.fill( 1.0 );
  const auto sums = ( scaled * ones ).eval().cloneTo( HostMemorySpace() );
  EXPECT_EQ( sums.read()[0], 4.0 );
  EXPECT_EQ( sums.read()[1], 6.0 );
  const auto original = ( matrix * ones ).eval().cloneTo( HostMemorySpace() );
  EXPECT_EQ( original.read()[0], 2.0 );
  EXPECT_EQ( original.read()[1], 2.0 );

  matrix = diag( factors ) * matrix;
  const auto updated = ( matrix * ones ).eval().cloneTo( HostMemorySpace() );
  EXPECT_EQ( updated.read()[0], 4.0 );
  EXPECT_EQ( updated.read()[1], 6.0 );
}

// The unequal row and column sums distinguish A*x from transpose(A)*x. Changing x checks deferred evaluation.
TEST_P( ParSparseMatMemorySpaceTest, LazyProducts )
{
  static_assert( !std::is_base_of_v<shared::ParSparseMatView, shared::ParSparseMat> );
  static_assert( !std::is_convertible_v<const shared::ParSparseMat&, shared::ParSparseMatView> );
  static_assert( !std::is_convertible_v<shared::ParSparseMat&&, shared::ConstParSparseMatView> );
  static_assert( std::is_trivially_copyable_v<shared::MatVecProduct> );
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const HYPRE_BigInt global_size = 2 * ranks;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  mfem::SparseMatrix block( 2 );
  block.Set( 0, 0, 1.0 );
  block.Set( 0, 1, 2.0 );
  block.Set( 1, 0, 3.0 );
  block.Set( 1, 1, 4.0 );
  block.Finalize();
  auto A = shared::ParSparseMat::fromLocalBlock( GetParam(), MPI_COMM_WORLD, global_size, global_size, starts.GetData(),
                                                 starts.GetData(), std::move( block ) );
  auto x = A.domainVector();
  x.fill( 2.0 );
  const auto product = A * x;
  shared::ParVector y = product;
  EXPECT_EQ( y.globalMax(), 14.0 );
  x.fill( 1.0 );
  const auto* storage = y.read().data();
  y = product;
  EXPECT_EQ( y.globalMin(), 3.0 );
  y += transpose( A ) * x;
  EXPECT_EQ( y.globalMin(), 7.0 );
  EXPECT_EQ( y.globalMax(), 13.0 );
  y -= A * x;
  EXPECT_EQ( y.read().data(), storage );
  EXPECT_EQ( y.globalMin(), 4.0 );
  EXPECT_EQ( y.globalMax(), 6.0 );
  const auto sum = 2.0 * A * x + transpose( A ) * x;
  EXPECT_EQ( sum.globalMin(), 10.0 );
  EXPECT_EQ( sum.globalMax(), 20.0 );
  const auto shifted = 2.0 * A * x + x;
  EXPECT_EQ( shifted.globalMax(), 15.0 );

  // Each output depends on both inputs, so overwriting either entry early would corrupt the other.
  y = A * y;
  EXPECT_EQ( y.globalMin(), 16.0 );
  EXPECT_EQ( y.globalMax(), 36.0 );
  x += transpose( A ) * x;
  EXPECT_EQ( x.globalMin(), 5.0 );
  EXPECT_EQ( x.globalMax(), 7.0 );
  A *= 2.0;
  x.fill( 1.0 );
  y = transpose( A ) * x;
  EXPECT_EQ( y.globalMax(), 12.0 );
}

// A view may change its referent without changing what either matrix owns.
TEST_P( ParSparseMatMemorySpaceTest, RebindAndValidatePartitions )
{
  auto starts = GetRowStarts( MPI_COMM_WORLD, 5 );
  auto a = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, 5, starts.GetData(), 1.0 );
  auto b = a.cloneTo( GetParam() );
  auto view = a.view();
  view = b.view();
  view.scaleInPlace( 2.0 );
  auto x = a.domainVector();
  x.fill( 1.0 );
  EXPECT_EQ( ( a * x ).eval().globalSum(), 5.0 );
  EXPECT_EQ( ( b * x ).eval().globalSum(), 10.0 );
  auto other_starts = GetRowStarts( MPI_COMM_WORLD, 6 );
  shared::ParVector wrong( GetParam(), MPI_COMM_WORLD, 6, other_starts.GetData() );
  EXPECT_SLIC_ERROR( ( a * wrong ).eval() );
  EXPECT_SLIC_ERROR( a = diag( wrong ) * a );
}

// A rectangular block changes the number of entries per rank. Assigning back to x must replace its partition.
TEST_P( ParSparseMatMemorySpaceTest, RectangularProduct )
{
  int ranks;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const HYPRE_BigInt rows = ranks;
  const HYPRE_BigInt columns = 2 * ranks;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, rows );
  auto column_starts = GetRowStarts( MPI_COMM_WORLD, columns );
  mfem::SparseMatrix block( 1, 2 );
  block.Set( 0, 0, 1.0 );
  block.Set( 0, 1, 2.0 );
  block.Finalize();
  const auto A = shared::ParSparseMat::fromLocalBlock( GetParam(), MPI_COMM_WORLD, rows, columns, row_starts.GetData(),
                                                       column_starts.GetData(), std::move( block ) );
  auto x = A.domainVector();
  x.fill( 1.0 );
  // Applying the rectangular factors inside out must agree with the assembled normal matrix.
  const auto nested = transpose( A ) * ( A * x );
  const shared::ParSparseMat normal = transpose( A ) * A;
  EXPECT_EQ( ( normal * x - nested ).globalNormL2(), 0.0 );
  EXPECT_EQ( nested.globalMin(), 3.0 );
  EXPECT_EQ( nested.globalMax(), 6.0 );
  EXPECT_SLIC_ERROR( diagonal( A ) );
  x = A * x;
  EXPECT_EQ( x.localSize(), 1 );
  EXPECT_EQ( x.globalMin(), 3.0 );
  x = transpose( A ) * x;
  EXPECT_EQ( x.localSize(), 2 );
  EXPECT_EQ( x.globalMin(), 3.0 );
  EXPECT_EQ( x.globalMax(), 6.0 );
}

// Test RAP
TEST_P( ParSparseMatMemorySpaceTest, RAP )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing RAP..." << std::endl;
  }

  // Use Identity for P to simplify testing: P^T * A * P = I * A * I = A
  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, 10 );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 5.0 );
  shared::ParSparseMat P = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 1.0 );
  shared::ParSparseMat R = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 1.0 );

  // Equal and distinct transfer matrices exercise the two Galerkin products.
  shared::ParSparseMat Res1 = transpose( P ) * A * P;
  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = Res1 * x;
  EXPECT_NEAR( y.globalMax(), 5.0, 1e-12 );

  shared::ParSparseMat Res2 = transpose( R ) * A * P;
  y = Res2 * x;
  EXPECT_NEAR( y.globalMax(), 5.0, 1e-12 );

  auto diagonal = A.domainVector();
  diagonal.fill( 7.0 );
  shared::ParSparseMat weighted_prolongation =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );
  shared::ParSparseMat weighted_restriction =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );

  shared::ParSparseMat weighted_result = transpose( weighted_prolongation ) * diag( diagonal ) * weighted_prolongation;
  y = weighted_result * x;
  EXPECT_NEAR( y.globalMax(), 28.0, 1e-12 );

  shared::ParSparseMat mixed_weighted_result =
      transpose( weighted_restriction ) * diag( diagonal ) * weighted_prolongation;
  y = mixed_weighted_result * x;
  EXPECT_NEAR( y.globalMax(), 42.0, 1e-12 );
}

// Test Accessors
TEST_P( ParSparseMatMemorySpaceTest, Accessors )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  int num_procs;
  MPI_Comm_size( MPI_COMM_WORLD, &num_procs );
  constexpr int size = 10;
  int local_size = size / num_procs + ( rank < ( size % num_procs ) ? 1 : 0 );
  if ( rank == 0 ) {
    std::cout << "Testing Accessors..." << std::endl;
  }

  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, size );
  shared::ParSparseMat A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, size, row_starts, 1.0 );

  EXPECT_EQ( A.localHeight(), local_size );
  EXPECT_EQ( A.localWidth(), local_size );
}

// Test Construction from Vector
TEST_P( ParSparseMatMemorySpaceTest, DiagonalFromVector )
{
  int rank;
  MPI_Comm_rank( MPI_COMM_WORLD, &rank );
  if ( rank == 0 ) {
    std::cout << "Testing Construction from Vector..." << std::endl;
  }

  int num_procs;
  MPI_Comm_size( MPI_COMM_WORLD, &num_procs );
  constexpr int size = 10;
  int local_size = size / num_procs + ( rank < ( size % num_procs ) ? 1 : 0 );

  auto row_starts = GetRowStarts( MPI_COMM_WORLD, size );

  mfem::Vector diag_vals( local_size );
  for ( int i = 0; i < local_size; ++i ) {
    diag_vals[i] = static_cast<shared::RealT>( rank * 100 + i );
  }

  const auto memory_space = GetParam();
  shared::ParSparseMat A =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, size, row_starts.GetData(), diag_vals );

  auto x = A.domainVector();
  x.fill( 1.0 );
  shared::ParVector y = A * x;
  auto y_host = y.cloneTo( HostMemorySpace() );

  for ( int i = 0; i < local_size; ++i ) {
    EXPECT_NEAR( y_host.read()[i], static_cast<shared::RealT>( rank * 100 + i ), 1e-12 );
  }
}

// With SLIC abort disabled, invalid matvec output dimensions must report an error without writing past the buffer.
TEST_P( ParSparseMatMemorySpaceTest, InvalidMatVecOutputDoesNotOverwriteGuard )
{
  int ranks = 1;
  MPI_Comm_size( MPI_COMM_WORLD, &ranks );
  const HYPRE_BigInt global_size = 2 * ranks;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  auto A = shared::ParSparseMat::diagonalMatrix( GetParam(), MPI_COMM_WORLD, global_size, starts.GetData(), 3.0 );
  auto x = A.domainVector();
  x.fill( 1.0 );

  shared::RealT buffer[2] = { -1.0, 42.0 };
  mfem::Vector short_output( buffer, 1 );
  const bool previous_abort = axom::slic::isAbortOnErrorsEnabled();
  axom::slic::disableAbortOnError();
  ( A * x ).evalTo( short_output );
  if ( previous_abort ) {
    axom::slic::enableAbortOnError();
  }
  EXPECT_EQ( buffer[0], -1.0 );
  EXPECT_EQ( buffer[1], 42.0 );
}

// Matching residency returns a direct view that observes in-place updates; differing residency clones independently.
TEST_P( ParSparseMatMemorySpaceTest, InMemorySpaceReusesMatchingResidencyAndClonesOtherwise )
{
  static_assert( !std::is_copy_constructible_v<shared::ParSparseMatInSpace> );
  static_assert( !std::is_move_constructible_v<shared::ParSparseMatInSpace> );
  constexpr HYPRE_BigInt global_size = 10;
  auto starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  const auto source = GetParam();
  auto A = shared::ParSparseMat::diagonalMatrix( source, MPI_COMM_WORLD, global_size, starts.GetData(), 2.0 );

  // Same memory space: references A directly without copying.
  const auto same_space = shared::inMemorySpace( A, source );
  EXPECT_EQ( same_space.view().memorySpace(), source );
  A *= 3.0;
  auto x_source = same_space.view().domainVector();
  x_source.fill( 1.0 );
  EXPECT_NEAR( ( same_space.view() * x_source ).eval().globalMax(), 6.0, 1e-12 );

  // External MFEM matrix overload also preserves matching residency.
  auto mfem_copy = A.copyToMfem();
  const auto mfem_space = shared::ParSparseMat::memorySpaceOf( *mfem_copy );
  const auto adapted_mfem = shared::inMemorySpace( *mfem_copy, source );
  EXPECT_EQ( adapted_mfem.view().memorySpace(), source );
  EXPECT_EQ( mfem_space, shared::activeHypreMemorySpace() );
  EXPECT_NEAR( ( adapted_mfem.view() * x_source ).eval().globalMax(), 6.0, 1e-12 );

  // Different memory space: owns an independent clone that does not change when A is scaled.
  for ( const auto destination : SupportedMemorySpaces() ) {
    if ( destination == source ) {
      continue;
    }
    const auto cloned = shared::inMemorySpace( A, destination );
    EXPECT_EQ( cloned.view().memorySpace(), destination );
    A *= 2.0;
    auto x_dest = cloned.view().domainVector();
    x_dest.fill( 1.0 );
    EXPECT_NEAR( ( cloned.view() * x_dest ).eval().globalMax(), 6.0, 1e-12 );
  }
}

INSTANTIATE_TEST_SUITE_P( MemorySpaces, ParSparseMatMemorySpaceTest, testing::ValuesIn( SupportedMemorySpaces() ),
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
