// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "shared/config.hpp"
#include "shared/common/BasicTypes.hpp"

#include <gtest/gtest.h>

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
      // if this is true, row starts should be {starting on-rank dof, last on-rank dof + 1, total dofs}
      auto total_dofs = row_starts[num_procs];
      row_starts.SetSize( 3 );
      row_starts[0] = row_starts[rank];
      row_starts[1] = row_starts[rank + 1];
      row_starts[2] = total_dofs;
    }

    return row_starts;
  }

  std::unique_ptr<mfem::HypreParMatrix> ParMultWithMemoryLocation( const shared::ConstParSparseMatView& lhs,
                                                                   const shared::ConstParSparseMatView& rhs,
                                                                   HYPRE_MemoryLocation memory_location )
  {
    const auto execution_policy = memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
    test_utils::ScopedHypreSettings policy( memory_location, execution_policy );
    if ( memory_location == HYPRE_MEMORY_HOST ) {
      lhs.get().HostRead();
      rhs.get().HostRead();
    } else {
      lhs.get().HypreRead();
      rhs.get().HypreRead();
    }
    auto* result = mfem::ParMult( &lhs.get(), &rhs.get(), true );
    return std::unique_ptr<mfem::HypreParMatrix>( result );
  }

  void SetEntry( shared::ParVector& vector, int index, shared::RealT value )
  {
    const auto memory_space = vector.memorySpace();
    auto host_vector = vector.cloneTo( HostMemorySpace() );
    host_vector[index] = value;
    vector = host_vector.cloneTo( memory_space );
  }
};

class ParSparseMatMemorySpaceTest : public ParSparseMatTest,
                                    public ::testing::WithParamInterface<shared::MemorySpace> {};

TEST_P( ParSparseMatMemorySpaceTest, EntryReductions )
{
  constexpr HYPRE_BigInt global_size = 10;
  const auto memory_space = GetParam();
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  auto matrix = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, global_size, row_starts, -3.0 );

  mfem::Vector absolute_row_sums;
  mfem::Vector diagonal;
  matrix.absRowSums( absolute_row_sums );
  matrix.diagonal( diagonal );

  const auto* row_sums_data = absolute_row_sums.HostRead();
  const auto* diagonal_data = diagonal.HostRead();
  for ( int row = 0; row < matrix.height(); ++row ) {
    EXPECT_DOUBLE_EQ( row_sums_data[row], 3.0 );
    EXPECT_DOUBLE_EQ( diagonal_data[row], -3.0 );
  }
}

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

  // 1. From mfem::HypreParMatrix*
  const auto memory_space = GetParam();
  mfem::HypreParMatrix* m1 =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, size, row_starts_array, 1.0 ).release();
  shared::ParSparseMat psm1( m1 );
  EXPECT_EQ( psm1.height(), local_size );

  // 2. From unique_ptr
  auto m2 = std::unique_ptr<mfem::HypreParMatrix>(
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, size, row_starts_array, 2.0 ).release() );
  shared::ParSparseMat psm2( std::move( m2 ) );
  EXPECT_EQ( psm2.height(), local_size );

  // 3. From SparseMatrix rvalue
  mfem::SparseMatrix diag( local_size );
  for ( int i = 0; i < local_size; ++i ) {
    diag.Set( i, i, 3.0 );
  }
  diag.Finalize();

  shared::ParSparseMat psm3( memory_space, MPI_COMM_WORLD, (HYPRE_BigInt)size, row_starts_array.GetData(),
                             std::move( diag ) );
  EXPECT_EQ( psm3.height(), local_size );

  // basic, non-exhaustive check to make sure matrix multiplication is working
  shared::ParVector x( memory_space, psm3.get(), 0 );
  x.fill( 1.0 );
  auto y = psm3 * x;
  EXPECT_NEAR( y.max(), 3.0, 1e-12 );
}

TEST_F( ParSparseMatTest, HostConstructionOwnsNormalizedHypreData )
{
  constexpr HYPRE_BigInt global_size = 10;
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  auto matrix = shared::ParSparseMat::diagonalMatrix( HostMemorySpace(), MPI_COMM_WORLD, global_size, row_starts, 2.0 );

  auto* hypre_matrix = static_cast<hypre_ParCSRMatrix*>( matrix.get() );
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
  test_utils::ScopedHypreSettings caller_memory( DeviceMemorySpace() );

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

  auto* I = new int[local_size + 1];
  auto* J = new HYPRE_BigInt[local_size];
  auto* data = new mfem::real_t[local_size];
  for ( int i = 0; i < local_size; ++i ) {
    I[i] = i;
    J[i] = first_global_row + i;
    data[i] = 7.0;
  }
  I[local_size] = local_size;

  const auto memory_space = GetParam();
  shared::ParSparseMat A( memory_space, MPI_COMM_WORLD, local_size, static_cast<HYPRE_BigInt>( global_size ),
                          static_cast<HYPRE_BigInt>( global_size ), I, J, data, row_starts.GetData(),
                          row_starts.GetData() );

  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = A * x;
  EXPECT_NEAR( y.max(), 7.0, 1e-12 );
  EXPECT_NEAR( y.min(), 7.0, 1e-12 );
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
  shared::ParSparseMatView view( A.get() );

  EXPECT_EQ( view.height(), A.height() );
  EXPECT_EQ( view.memorySpace(), memory_space );

  // Operate on View
  shared::ParSparseMat B = view * 2.0;
  // creates a shared::ParVector compatible with the dimensions of B and using the same MPI_Comm
  shared::ParVector x( memory_space, B.get() );
  x.fill( 1.0 );
  auto y = B * x;
  EXPECT_NEAR( y.max(), 4.0, 1e-12 );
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
  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = C * x;
  // Result should be C*x = (A+B)*x = (2+3)*1 = 5
  EXPECT_NEAR( y.max(), 5.0, 1e-12 );
  EXPECT_NEAR( y.min(), 5.0, 1e-12 );

  // A += B
  A += B;
  y = A * x;
  EXPECT_NEAR( y.max(), 5.0, 1e-12 );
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
  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = C * x;
  // Result should be (5-2)*1 = 3
  EXPECT_NEAR( y.max(), 3.0, 1e-12 );

  // A -= B
  A -= B;
  y = A * x;
  EXPECT_NEAR( y.max(), 3.0, 1e-12 );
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
  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = B * x;
  EXPECT_NEAR( y.max(), 6.0, 1e-12 );

  // s * A
  shared::ParSparseMat C = 4.0 * A;
  y = C * x;
  EXPECT_NEAR( y.max(), 8.0, 1e-12 );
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
  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = C * x;
  // Result should be (2*3)*1 = 6
  EXPECT_NEAR( y.max(), 6.0, 1e-12 );

  // A *= B
  A *= B;
  y = A * x;
  EXPECT_NEAR( y.max(), 6.0, 1e-12 );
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
  auto A = A_host.cloneTo( DeviceMemorySpace() );
  auto B = B_host.cloneTo( DeviceMemorySpace() );
  auto I = I_host.cloneTo( DeviceMemorySpace() );

  auto raw_mult = ParMultWithMemoryLocation( A, B, HYPRE_MEMORY_DEVICE );
  ASSERT_NE( raw_mult, nullptr );

  shared::ParSparseMatView device_view( A.get() );
  EXPECT_EQ( device_view.memorySpace(), DeviceMemorySpace() );

  shared::ParSparseMat external_result( std::move( raw_mult ) );
  EXPECT_EQ( external_result.memorySpace(), DeviceMemorySpace() );
  shared::ParVector x( DeviceMemorySpace(), external_result.get(), 0 );
  x.fill( 1.0 );

  auto y = external_result * x;
  EXPECT_NEAR( y.max(), 6.0, 1e-12 );

  auto sum = external_result + A;
  y = sum * x;
  EXPECT_NEAR( y.max(), 8.0, 1e-12 );

  auto transposed = external_result.transpose();
  y = transposed * x;
  EXPECT_NEAR( y.max(), 6.0, 1e-12 );

  auto rap_result = external_result.rap( I );
  y = rap_result * x;
  EXPECT_NEAR( y.max(), 6.0, 1e-12 );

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

  constexpr HYPRE_Int local_num_rows = 1;
  const HYPRE_BigInt global_size = num_ranks;
  HYPRE_Int row_offsets[]{ 0, 1 };
  HYPRE_BigInt column_indices[]{ ( rank + 1 ) % num_ranks };
  constexpr shared::RealT off_rank_value = 4.0;
  shared::RealT values[]{ off_rank_value };
  auto row_starts = GetRowStarts( MPI_COMM_WORLD, global_size );
  shared::ParSparseMat host_matrix( HostMemorySpace(), MPI_COMM_WORLD, local_num_rows, global_size, global_size,
                                    row_offsets, column_indices, values, row_starts.GetData(), row_starts.GetData() );

  auto device_matrix = host_matrix.cloneTo( DeviceMemorySpace() );
  auto device_clone = device_matrix.cloneTo( DeviceMemorySpace() );
  EXPECT_EQ( shared::ParSparseMat::memorySpaceOf( device_matrix.get() ), DeviceMemorySpace() );
  EXPECT_EQ( shared::ParSparseMat::memorySpaceOf( device_clone.get() ), DeviceMemorySpace() );

  shared::ParVector input( DeviceMemorySpace(), device_matrix.get(), 0 );
  input.fill( 1.0 );
  EXPECT_NEAR( ( device_matrix * input ).max(), off_rank_value, 1e-12 );
  EXPECT_NEAR( ( device_clone * input ).max(), off_rank_value, 1e-12 );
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
  shared::ParVector x_owned( memory_space, A.get(), 1 );
  x_owned.fill( 1.0 );
  const mfem::HypreParVector& const_x_hypre = x_owned.get();
  shared::ConstParVectorView x( const_x_hypre );

  // y = A * x
  shared::ParVector y = A * x;
  EXPECT_NEAR( y.max(), 2.0, 1e-12 );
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
  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );

  // y = x^T * A
  shared::ParVector y = x * A;
  EXPECT_NEAR( y.max(), 3.0, 1e-12 );
  EXPECT_NEAR( y.min(), 3.0, 1e-12 );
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
  shared::ParVector x( memory_space, A.get(), 1 );
  x.fill( 1.0 );
  shared::ParVector y = A * x;  // y = A * x
  auto y_host = y.cloneTo( HostMemorySpace() );

  // if rank owns row 0, the result for that row should be 0.0 * x[0] = 0.0 (since diag is 0.0)
  // other rows should be 3.0

  // local row 0 on rank 0 is global row 0
  if ( rank == 0 ) {
    EXPECT_NEAR( y_host[0], 0.0, 1e-12 );
    for ( int i = 1; i < y_host.size(); ++i ) {
      EXPECT_NEAR( y_host[i], 3.0, 1e-12 );
    }
  } else {
    for ( int i = 0; i < y_host.size(); ++i ) {
      EXPECT_NEAR( y_host[i], 3.0, 1e-12 );
    }
  }

  A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );
  shared::ParSparseMat Ae = A.eliminateRowsCols( indices_to_elim );
  x.fill( 1.0 );
  y = A * x;
  shared::ParVector ye = Ae * x;
  y_host = y.cloneTo( HostMemorySpace() );
  auto ye_host = ye.cloneTo( HostMemorySpace() );
  for ( int i = 0; i < y_host.size(); ++i ) {
    EXPECT_NEAR( y_host[i] + ye_host[i], 3.0, 1e-12 );
  }

  A = shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );
  int num_procs;
  MPI_Comm_size( MPI_COMM_WORLD, &num_procs );

  // Eliminate last local col
  auto last_local_col = A.width() - 1;
  mfem::Array<int> cols_to_elim( { last_local_col } );

  Ae = A.eliminateCols( cols_to_elim );

  // Now check A * e_last = 0
  // Create vector with 1 at last_local_col, 0 elsewhere
  shared::ParVector x_last( memory_space, A.get(), 1 );
  x_last.fill( 0.0 );
  SetEntry( x_last, last_local_col, 1.0 );
  shared::ParVector y_last = A * x_last;
  auto y_last_host = y_last.cloneTo( HostMemorySpace() );
  EXPECT_NEAR( y_last_host[last_local_col], 0.0, 1e-12 );

  // Check Ae * e_last = original value
  ye = Ae * x_last;
  shared::RealT expected_val = 3.0;

  ye_host = ye.cloneTo( HostMemorySpace() );
  EXPECT_NEAR( ye_host[last_local_col], expected_val, 1e-12 );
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
  shared::ParVector x( memory_space, At.get(), 0 );
  x.fill( 1.0 );
  auto y = At * x;
  EXPECT_NEAR( y.max(), 2.0, 1e-12 );

  // Square
  shared::ParSparseMat A2 = A.square();
  y = A2 * x;
  EXPECT_NEAR( y.max(), 4.0, 1e-12 );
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

  // rap(P)
  shared::ParSparseMat Res1 = A.rap( P );
  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = Res1 * x;
  EXPECT_NEAR( y.max(), 5.0, 1e-12 );

  // rap(A, P)
  shared::ParSparseMat ResMid = shared::ParSparseMat::rap( A, P );
  y = ResMid * x;
  EXPECT_NEAR( y.max(), 5.0, 1e-12 );

  // rap(R, A, P)
  shared::ParSparseMat Res2 = shared::ParSparseMat::rap( R, A, P );
  y = Res2 * x;
  EXPECT_NEAR( y.max(), 5.0, 1e-12 );

  shared::ParVector diagonal( memory_space, A.get(), 0 );
  diagonal.fill( 7.0 );
  shared::ParSparseMat weighted_prolongation =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 2.0 );
  shared::ParSparseMat weighted_restriction =
      shared::ParSparseMat::diagonalMatrix( memory_space, MPI_COMM_WORLD, 10, row_starts, 3.0 );

  shared::ParSparseMat weighted_result = shared::ParSparseMat::weightedRap( diagonal, weighted_prolongation );
  y = weighted_result * x;
  EXPECT_NEAR( y.max(), 28.0, 1e-12 );

  shared::ParSparseMat mixed_weighted_result =
      shared::ParSparseMat::weightedRap( weighted_restriction, diagonal, weighted_prolongation );
  y = mixed_weighted_result * x;
  EXPECT_NEAR( y.max(), 42.0, 1e-12 );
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

  // get()
  EXPECT_EQ( A.height(), local_size );

  // operator->
  EXPECT_EQ( A->Height(), local_size );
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

  shared::ParVector x( memory_space, A.get(), 0 );
  x.fill( 1.0 );
  auto y = A * x;
  auto y_host = y.cloneTo( HostMemorySpace() );

  for ( int i = 0; i < local_size; ++i ) {
    EXPECT_NEAR( y_host[i], static_cast<shared::RealT>( rank * 100 + i ), 1e-12 );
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
