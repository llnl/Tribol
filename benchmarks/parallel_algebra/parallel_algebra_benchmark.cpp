// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Benchmark distributed `shared::ParVector` and `shared::ParSparseMat` operations across two suites:
 *        (1) a balanced periodic stencil and (2) an imbalanced rectangular contact Jacobian workload.
 */

#include "shared/config.hpp"
#include "shared/math/ParSparseMat.hpp"

#include "axom/slic/core/SimpleLogger.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <memory>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#ifdef TRIBOL_USE_CUDA
#include <cuda_runtime.h>
#endif
#ifdef TRIBOL_USE_HIP
#include <hip/hip_runtime.h>
#endif

namespace {

using namespace shared;

const MPI_Comm kComm = MPI_COMM_WORLD;
constexpr int kParentDofs = 60000;
constexpr int kContactDofs = 4000;
constexpr int kSideDofs = 9;
constexpr int kContactWidth = 2 * kSideDofs;

/// Run settings shared by the two workloads.
struct Config {
  MemorySpace memory_space{ MemorySpace::Host };  ///< Location of matrices and vectors during timing.
  std::string suite{ "all" };                     ///< Workloads to run.
  int batches{ 11 };                              ///< Number of paired measurements per operation.
  double scale{ 1.0 };                            ///< Multiplier for the global problem dimensions.
};

/// @brief Finish queued device work so the timer includes execution.
/// @param memory_space Location of the operands.
void syncExecution( MemorySpace memory_space )
{
  if ( memory_space == MemorySpace::Host ) {
    return;
  }
#ifdef TRIBOL_USE_CUDA
  if ( cudaDeviceSynchronize() != cudaSuccess ) {
    std::fprintf( stderr, "CUDA synchronization failed.\n" );
    MPI_Abort( kComm, 3 );
  }
#elif defined( TRIBOL_USE_HIP )
  if ( hipDeviceSynchronize() != hipSuccess ) {
    std::fprintf( stderr, "HIP synchronization failed.\n" );
    MPI_Abort( kComm, 3 );
  }
#endif
}

/// Global indices shared by the matrix and vector generators.
struct Partition {
  int size;                          ///< Total number of entries.
  int begin;                         ///< First global index on this rank.
  int count;                         ///< Number of entries on this rank.
  mfem::Array<HYPRE_BigInt> starts;  ///< Local or full offsets as required by HYPRE.
};

/// @brief Divide entries evenly among the first `owners` ranks. Any remaining ranks have no entries.
/// @param size Global entry count.
/// @param owners Number of ranks over which to distribute the entries.
Partition makePartition( int size, int owners )
{
  int rank = 0;
  int ranks = 1;
  MPI_Comm_rank( kComm, &rank );
  MPI_Comm_size( kComm, &ranks );
  const auto offset = [=]( int r ) { return std::min( r, owners ) * ( size / owners ) + std::min( r, size % owners ); };
  const bool assumed = HYPRE_AssumedPartitionCheck();
  mfem::Array<HYPRE_BigInt> starts( assumed ? 2 : ranks + 1 );
  for ( int i = 0; i < starts.Size(); ++i ) {
    starts[i] = offset( assumed ? rank + i : i );
  }
  return { size, offset( rank ), offset( rank + 1 ) - offset( rank ), std::move( starts ) };
}

/// @brief Build a periodic stencil with coefficients determined by global row and stencil position.
/// @param memory_space Location of the returned matrix.
/// @param rows Row partition.
/// @param cols Column partition.
/// @param width Number of entries per row.
ParSparseMat buildPeriodicStencil( MemorySpace memory_space, Partition& rows, Partition& cols, int width )
{
  const int col_ratio = std::max( 1, rows.size / cols.size );
  const int local_rows = rows.count;
  const int global_cols = cols.size;
  mfem::Array<int> offsets( local_rows + 1 );
  mfem::Array<HYPRE_BigInt> indices( local_rows * width );
  mfem::Array<RealT> values( local_rows * width );
  for ( int i = 0; i < local_rows; ++i ) {
    offsets[i] = i * width;
    const int global_row = rows.begin + i;
    for ( int j = 0; j < width; ++j ) {
      const int col = ( global_row / col_ratio + j + global_cols - width / 2 ) % global_cols;
      indices[i * width + j] = static_cast<HYPRE_BigInt>( col );
      values[i * width + j] = ( j == width / 2 ) ? 1.0 : 0.0625 * ( 1 + ( ( global_row + j ) % 5 ) );
    }
  }
  offsets[local_rows] = local_rows * width;

  return ParSparseMat::fromCSR( memory_space, kComm, rows.size, global_cols,
                                { { offsets.HostRead(), offsets.Size() },
                                  { indices.HostRead(), indices.Size() },
                                  { values.HostRead(), values.Size() } },
                                rows.starts.HostRead(), cols.starts.HostRead() );
}

/// @brief Build a synthetic contact Jacobian with two bands of nine displacement DOFs per row.
/// @param memory_space Location of the returned matrix.
/// @param rows Contact partition, which can have empty ranks.
/// @param cols Parent displacement partition.
/// @param seed_offset Changes the values for the gap and area Jacobians while keeping their columns identical.
ParSparseMat buildContactJacobian( MemorySpace memory_space, Partition& rows, Partition& cols, int seed_offset )
{
  const int local_rows = rows.count;
  const int global_cols = cols.size;

  // Keep the two bands at a fixed global separation as MPI ownership changes.
  const int band_shift = global_cols / 3;
  const int col_stride = global_cols / rows.size;

  mfem::Array<int> offsets( local_rows + 1 );
  mfem::Array<HYPRE_BigInt> indices( local_rows * kContactWidth );
  mfem::Array<RealT> values( local_rows * kContactWidth );
  for ( int i = 0; i < local_rows; ++i ) {
    offsets[i] = i * kContactWidth;
    const int global_row = rows.begin + i;
    const int base_col = ( global_row * col_stride ) % global_cols;
    for ( int j = 0; j < kSideDofs; ++j ) {
      const int col1 = ( base_col + j ) % global_cols;
      const int col2 = ( base_col + band_shift + j ) % global_cols;
      const RealT val1 = 0.25 + 0.03125 * ( ( global_row + j + seed_offset ) % 7 );
      const RealT val2 = -0.20 - 0.03125 * ( ( global_row + 2 * j + seed_offset ) % 5 );
      indices[i * kContactWidth + j] = static_cast<HYPRE_BigInt>( col1 );
      values[i * kContactWidth + j] = val1;
      indices[i * kContactWidth + kSideDofs + j] = static_cast<HYPRE_BigInt>( col2 );
      values[i * kContactWidth + kSideDofs + j] = val2;
    }
  }
  offsets[local_rows] = local_rows * kContactWidth;

  return ParSparseMat::fromCSR( memory_space, kComm, rows.size, global_cols,
                                { { offsets.HostRead(), offsets.Size() },
                                  { indices.HostRead(), indices.Size() },
                                  { values.HostRead(), values.Size() } },
                                rows.starts.HostRead(), cols.starts.HostRead() );
}

/// @brief Fill entries by global index so changing the partition preserves all values.
/// @param space Location of the returned vector.
/// @param partition Global indices and HYPRE offsets.
/// @param shift Offset in the periodic sequence of values.
/// @param sparse_active Set every fifth entry to zero to model inactive contact.
ParVector makeVector( MemorySpace space, Partition& partition, int shift, bool sparse_active = false )
{
  ParVector host( MemorySpace::Host, kComm, partition.size, partition.starts.GetData() );
  auto entries = host.write();
  for ( int i = 0; i < host.localSize(); ++i ) {
    const int index = partition.begin + i;
    entries[i] = sparse_active && index % 5 == 0 ? 0.0 : 0.5 + ( ( index + shift ) % 29 ) / 32.0;
  }
  if ( space == MemorySpace::Host ) {
    return host;
  }
  return host.cloneTo( space );
}

/// @brief Compute the median of a nonempty sample.
/// @param data Batch measurements.
double median( std::vector<double> data )
{
  std::sort( data.begin(), data.end() );
  return 0.5 * ( data[( data.size() - 1 ) / 2] + data[data.size() / 2] );
}

/// @brief Return the slowest rank's mean time in microseconds per operation.
/// @tparam F Operation type.
/// @param fn Operation to repeat.
/// @param reps Number of calls per batch.
/// @param memory_space Location of the operands.
template <class F>
double measure( F& fn, int reps, MemorySpace memory_space )
{
  syncExecution( memory_space );
  MPI_Barrier( kComm );
  const double begin = MPI_Wtime();
  for ( int i = 0; i < reps; ++i ) {
    fn();
  }
  syncExecution( memory_space );
  const double dt = ( MPI_Wtime() - begin ) * 1.0e6 / static_cast<double>( reps );
  double slowest = 0.0;
  MPI_Allreduce( &dt, &slowest, 1, MPI_DOUBLE, MPI_MAX, kComm );
  return slowest;
}

/// Global problem dimensions used to describe each timed operation in a suite.
struct Workload {
  const char* name;    ///< Workload name.
  int primary_dofs;    ///< Fine or parent displacement DOFs.
  int secondary_dofs;  ///< Coarse or contact DOFs.
};

/// Both assembled outputs of the penalty chain rule.
struct PenaltyMatrices {
  ParSparseMat hessian;            ///< Contribution from first derivatives of gap and area.
  ParSparseMat pressure_jacobian;  ///< Pressure derivative with respect to parent displacement.
};

/// @brief Check each output before timing paired operations. Abort if any normalized error reaches the tolerance.
/// @tparam F Explicit implementation type.
/// @tparam G Expression implementation type.
/// @param workload Name and global dimensions of the workload.
/// @param name CSV operation name.
/// @param reps Number of calls per timed batch.
/// @param cfg Run settings.
/// @param before Explicit implementation.
/// @param after Expression implementation.
/// @param probe Domain vector required when the implementations return matrices.
template <class F, class G>
void compare( const Workload& workload, const char* name, int reps, const Config& cfg, F before, G after,
              const ParVector* probe = nullptr )
{
  int rank = 0;
  MPI_Comm_rank( kComm, &rank );
  const char* suite = workload.name;
  const int batches = cfg.batches;
  const auto memory_space = cfg.memory_space;
  auto verify = [&]( const ParVector& ref, const ParVector& expr, const char* output ) {
    const double error = ( ref - expr ).globalNormL2() / std::max( 1.0, ref.globalNormL2() );
    if ( !( error < 1.0e-11 ) ) {
      if ( rank == 0 ) {
        std::fprintf( stderr, "%s/%s %s verification failed: normalized error = %g\n", suite, name, output, error );
      }
      MPI_Abort( kComm, 2 );
    }
    return error;
  };
  auto check = [&]( const auto& ref, const auto& expr ) {
    using Result = std::decay_t<decltype( ref )>;
    if constexpr ( std::is_same_v<Result, ParSparseMat> || std::is_same_v<Result, PenaltyMatrices> ) {
      if ( probe == nullptr ) {
        std::fprintf( stderr, "%s/%s requires a domain vector for verification.\n", suite, name );
        MPI_Abort( kComm, 2 );
      }
    }
    if constexpr ( std::is_same_v<Result, ParSparseMat> ) {
      return verify( ref * ( *probe ), expr * ( *probe ), "matrix action" );
    } else if constexpr ( std::is_same_v<Result, PenaltyMatrices> ) {
      const double h = verify( ref.hessian * ( *probe ), expr.hessian * ( *probe ), "Hessian" );
      const double j =
          verify( ref.pressure_jacobian * ( *probe ), expr.pressure_jacobian * ( *probe ), "pressure Jacobian" );
      return std::max( h, j );
    } else {
      return verify( ref, expr, "vector" );
    }
  };
  const double err = check( before(), after() );

  constexpr int warmups = 3;
  for ( int i = 0; i < warmups; ++i ) {
    before();
    after();
  }

  std::vector<double> times1;
  std::vector<double> times2;
  std::vector<double> speed;
  times1.reserve( static_cast<std::size_t>( batches ) );
  times2.reserve( static_cast<std::size_t>( batches ) );
  speed.reserve( static_cast<std::size_t>( batches ) );
  for ( int k = 0; k < batches; ++k ) {
    double t1 = 0.0;
    double t2 = 0.0;
    if ( k % 2 == 0 ) {
      t1 = measure( before, reps, memory_space );
      t2 = measure( after, reps, memory_space );
    } else {
      t2 = measure( after, reps, memory_space );
      t1 = measure( before, reps, memory_space );
    }
    times1.push_back( t1 );
    times2.push_back( t2 );
    speed.push_back( t1 / t2 );
  }
  if ( rank == 0 ) {
    int ranks = 1;
    MPI_Comm_size( kComm, &ranks );
    std::printf( "%s,%s,%s,%s,%d,%s,%s,%d,%d,%d,%.9g,%.9g,%.9g,%.9g\n", TRIBOL_BENCHMARK_COMPILER,
                 TRIBOL_BENCHMARK_BUILD, MFEM_VERSION_STRING, HYPRE_RELEASE_VERSION, ranks, suite, name, reps,
                 workload.primary_dofs, workload.secondary_dofs, median( times1 ), median( times2 ), median( speed ),
                 err );
    std::fflush( stdout );
  }
}

/// @brief Compare algebra operations on balanced periodic stencils.
/// @param cfg Run settings.
/// @param ranks Number of MPI ranks.
void runUniformSuite( const Config& cfg, int ranks )
{
  const int n = static_cast<int>( std::lround( kParentDofs * cfg.scale ) );
  const auto space = cfg.memory_space;
  auto fine = makePartition( n, ranks );
  auto coarse = makePartition( n / 2, ranks );
  const Workload suite{ "uniform", fine.size, coarse.size };

  auto A = buildPeriodicStencil( space, fine, fine, 8 );
  auto B = buildPeriodicStencil( space, fine, fine, 6 );
  auto P = buildPeriodicStencil( space, fine, coarse, 2 );
  auto Q = buildPeriodicStencil( space, fine, coarse, 8 );

  auto x = makeVector( space, fine, 1 );
  auto y = makeVector( space, fine, 9 );
  auto z = makeVector( space, coarse, 3 );
  auto ones = A.domainVector();
  ones.fill( 1.0 );

  auto x_host = x.cloneTo( MemorySpace::Host );
  auto D = ParSparseMat::diagonalMatrix( space, kComm, n, fine.starts.GetData(), x_host.copyLocal() );

  compare(
      suite, "row_scale_vs_sparse", 3, cfg, [&]() { return D * A; }, [&]() { return ( diag( x ) * A ).eval(); }, &y );
  compare(
      suite, "column_scale_vs_sparse", 3, cfg, [&]() { return A * D; }, [&]() { return ( A * diag( x ) ).eval(); },
      &y );

  auto u = y;
  auto v = y;
  compare(
      suite, "axpy", 80, cfg,
      [&]() -> const ParVector& {
        u += x * 0.25;
        return u;
      },
      [&]() -> const ParVector& {
        v += 0.25 * x;
        return v;
      } );

  compare( suite, "vector_sum", 60, cfg, [&]() { return x * 0.5 + y * 0.75; }, [&]() { return 0.5 * x + 0.75 * y; } );

  u = y;
  v = y;
  compare(
      suite, "matvec_update", 16, cfg,
      [&]() -> const ParVector& {
        u *= 0.5;
        u += 0.25 * A * x;
        return u;
      },
      [&]() -> const ParVector& {
        v = 0.25 * A * x + 0.5 * v;
        return v;
      } );

  compare(
      suite, "matvec_scaled_input", 16, cfg,
      [&]() {
        auto sx = x * 0.25;
        return ( A * sx ).eval();
      },
      [&]() { return ( A * ( 0.25 * x ) ).eval(); } );

  compare(
      suite, "sparse_sum", 3, cfg,
      [&]() {
        auto l = A * 0.5;
        auto r = B * 0.75;
        return l + r;
      },
      [&]() { return 0.5 * A + 0.75 * B; }, &x );

  compare(
      suite, "sparse_update", 3, cfg,
      [&]() {
        auto acc = A.cloneTo( space );
        auto scaled = B * 0.75;
        acc += scaled;
        return acc;
      },
      [&]() {
        auto acc = A.cloneTo( space );
        acc += 0.75 * B;
        return acc;
      },
      &x );

  compare(
      suite, "row_sums", 20, cfg,
      [&]() {
        auto e = A.domainVector();
        e.fill( 1.0 );
        return ( A * e ).eval();
      },
      [&]() { return rowSums( A ); } );

  compare(
      suite, "row_sums_reuse_ones", 20, cfg, [&]() { return ( A * ones ).eval(); }, [&]() { return rowSums( A ); } );

  compare(
      suite, "two_sided", 4, cfg,
      [&]() {
        ParSparseMat scaled = diag( x ) * A;
        return ( scaled * diag( y ) ).eval();
      },
      [&]() { return ( diag( x ) * A * diag( y ) ).eval(); }, &x );

  compare(
      suite, "two_sided_in_place", 4, cfg,
      [&]() {
        ParSparseMat scaled = diag( x ) * A;
        scaled *= diag( y );
        return scaled;
      },
      [&]() { return ( diag( x ) * A * diag( y ) ).eval(); }, &x );

  compare(
      suite, "weighted_rap", 3, cfg,
      [&]() {
        ParSparseMat scaled = diag( x ) * P;
        auto pt = P.transpose();
        return pt * scaled;
      },
      [&]() { return transpose( P ) * diag( x ) * P; }, &z );

  compare(
      suite, "weighted_rap_width8", 2, cfg,
      [&]() {
        ParSparseMat scaled = diag( x ) * Q;
        auto qt = Q.transpose();
        return qt * scaled;
      },
      [&]() { return transpose( Q ) * diag( x ) * Q; }, &z );

  compare(
      suite, "rap", 2, cfg,
      [&]() {
        auto ap = A * P;
        auto pt = P.transpose();
        return pt * ap;
      },
      [&]() { return transpose( P ) * A * P; }, &z );

  auto nested = [&]() { return transpose( P ) * ( A * ( P * z ) ); };
  compare(
      suite, "assemble_and_apply", 2, cfg,
      [&]() {
        auto k = transpose( P ) * A * P;
        return ( k * z ).eval();
      },
      nested );

  auto K = transpose( P ) * A * P;
  compare( suite, "reuse_assembled", 12, cfg, [&]() { return ( K * z ).eval(); }, nested );

  compare(
      suite, "explicit_nested", 12, cfg,
      [&]() {
        ParVector p = P * z;
        ParVector q = A * p;
        return ( transpose( P ) * q ).eval();
      },
      nested );
}

/// @brief Compare operations on synthetic gap and area Jacobians.
/// @param cfg Run settings.
/// @param ranks Number of MPI ranks.
void runContactSuite( const Config& cfg, int ranks )
{
  const auto space = cfg.memory_space;
  auto parent = makePartition( static_cast<int>( std::lround( kParentDofs * cfg.scale ) ), ranks );
  auto contact = makePartition( static_cast<int>( std::lround( kContactDofs * cfg.scale ) ), std::max( 1, ranks / 2 ) );
  const Workload suite{ "contact", parent.size, contact.size };
  auto G_x = buildContactJacobian( space, contact, parent, 1 );
  auto A_x = buildContactJacobian( space, contact, parent, 7 );

  auto d_gg = makeVector( space, contact, 2, true );
  auto d_ga = makeVector( space, contact, 5, true );
  auto d_aa = makeVector( space, contact, 11, true );
  auto w_g = makeVector( space, contact, 3, true );
  auto w_a = makeVector( space, contact, 8, true );
  auto probe_u = makeVector( space, parent, 4 );
  auto ones_u = G_x.domainVector();
  ones_u.fill( 1.0 );

  auto d_gg_host = d_gg.cloneTo( MemorySpace::Host );
  auto D_gg_prebuilt =
      ParSparseMat::diagonalMatrix( space, kComm, contact.size, contact.starts.GetData(), d_gg_host.copyLocal() );

  compare(
      suite, "row_scale_vs_sparse", 8, cfg, [&]() { return D_gg_prebuilt * G_x; },
      [&]() { return ( diag( d_gg ) * G_x ).eval(); }, &probe_u );

  compare(
      suite, "residual_sum", 16, cfg,
      [&]() {
        auto gt = G_x.transpose();
        auto at = A_x.transpose();
        return gt * w_g + at * w_a;
      },
      [&]() { return transpose( G_x ) * w_g + transpose( A_x ) * w_a; } );

  compare(
      suite, "weighted_rap", 4, cfg,
      [&]() {
        ParSparseMat scaled = diag( d_gg ) * G_x;
        auto gt = G_x.transpose();
        return gt * scaled;
      },
      [&]() { return transpose( G_x ) * diag( d_gg ) * G_x; }, &probe_u );

  compare( suite, "row_sums", 20, cfg, [&]() { return ( G_x * ones_u ).eval(); }, [&]() { return rowSums( G_x ); } );

  // Compare the chain-rule terms from the gap and area Jacobians and the pressure Jacobian.
  // This excludes the second derivatives of the gap and area themselves.
  compare(
      suite, "penalty_chain_rule", 2, cfg,
      [&]() {
        auto gg_h = d_gg.cloneTo( MemorySpace::Host );
        auto ga_h = d_ga.cloneTo( MemorySpace::Host );
        auto D_gg =
            ParSparseMat::diagonalMatrix( space, kComm, contact.size, contact.starts.GetData(), gg_h.copyLocal() );
        auto D_ga =
            ParSparseMat::diagonalMatrix( space, kComm, contact.size, contact.starts.GetData(), ga_h.copyLocal() );
        auto dp_dx = D_gg * G_x + D_ga * A_x;

        auto H = transpose( G_x ) * diag( d_gg ) * G_x;
        const auto mixed = transpose( G_x ) * diag( d_ga ) * A_x;
        H += mixed;
        H += mixed.transpose();
        H += transpose( A_x ) * diag( d_aa ) * A_x;
        return PenaltyMatrices{ std::move( H ), std::move( dp_dx ) };
      },
      [&]() {
        ParSparseMat dp_dx = diag( d_gg ) * G_x;
        ParSparseMat H = [&]() {
          const auto gap_transpose = G_x.transpose();
          auto acc = gap_transpose * dp_dx;
          const ParSparseMat area_term = diag( d_ga ) * A_x;
          const auto mixed = gap_transpose * area_term;
          acc += mixed;
          acc += mixed.transpose();
          dp_dx += area_term;
          return acc;
        }();
        H += transpose( A_x ) * diag( d_aa ) * A_x;
        return PenaltyMatrices{ std::move( H ), std::move( dp_dx ) };
      },
      &probe_u );

  auto apply_weighted_gram = [&]() {
    ParVector g = G_x * probe_u;
    return transpose( G_x ) * ( diag( d_gg ) * g );
  };
  compare(
      suite, "assemble_and_apply_weighted_gram", 3, cfg,
      [&]() {
        auto H = transpose( G_x ) * diag( d_gg ) * G_x;
        return ( H * probe_u ).eval();
      },
      apply_weighted_gram );

  auto assembled_gram = transpose( G_x ) * diag( d_gg ) * G_x;
  compare(
      suite, "reuse_assembled_weighted_gram", 16, cfg, [&]() { return ( assembled_gram * probe_u ).eval(); },
      apply_weighted_gram );
}

/// @brief Parse run settings and stop all ranks on invalid or unsupported requests.
/// @param argc Argument count.
/// @param argv Command line including the executable name.
/// @param rank MPI rank for diagnostics.
Config parseArgs( int argc, char** argv, int rank )
{
  Config cfg;
  auto fail = [rank]( const char* message ) {
    if ( rank == 0 ) {
      std::fprintf( stderr, "%s\n", message );
    }
    MPI_Abort( kComm, 1 );
  };
  for ( int i = 1; i < argc; ++i ) {
    const std::string option( argv[i] );
    if ( option == "--help" || option == "-h" ) {
      if ( rank == 0 ) {
        std::printf(
            "Usage: parallel_algebra_benchmark [--memory-space host|device|unified] [--suite all|uniform|contact] "
            "[--batches N] [--scale F]\n" );
      }
      MPI_Finalize();
      std::exit( 0 );
    }
    if ( ++i == argc ) {
      fail( "Missing option value." );
    }
    const std::string value( argv[i] );
    char* end = nullptr;
    if ( option == "--memory-space" ) {
      if ( value == "host" ) {
        cfg.memory_space = MemorySpace::Host;
      } else if ( value == "device" ) {
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED && !defined( HYPRE_USING_UNIFIED_MEMORY )
        cfg.memory_space = MemorySpace::Device;
#else
        fail( "Device memory requires GPU-enabled HYPRE with conventional device storage and Umpire." );
#endif
      } else if ( value == "unified" ) {
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED && defined( HYPRE_USING_UNIFIED_MEMORY )
        cfg.memory_space = MemorySpace::Unified;
#else
        fail( "Unified memory requires GPU-enabled HYPRE built with unified memory and Umpire." );
#endif
      } else {
        fail( "Expected --memory-space host, device or unified." );
      }
    } else if ( option == "--suite" ) {
      if ( value != "all" && value != "uniform" && value != "contact" ) {
        fail( "Expected --suite all, uniform or contact." );
      }
      cfg.suite = value;
    } else if ( option == "--batches" ) {
      const long batches = std::strtol( argv[i], &end, 10 );
      if ( *end || batches < 3 || batches > std::numeric_limits<int>::max() ) {
        fail( "Expected at least three batches." );
      }
      cfg.batches = static_cast<int>( batches );
    } else if ( option == "--scale" ) {
      cfg.scale = std::strtod( argv[i], &end );
      // Each contact row can contribute 18 x 18 entries to a weighted Gram matrix with int CSR offsets.
      constexpr int max_rows = std::numeric_limits<int>::max() / ( kContactWidth * kContactWidth );
      constexpr double max_scale = static_cast<double>( max_rows ) / kContactDofs;
      if ( *end || !std::isfinite( cfg.scale ) || cfg.scale < 0.05 || cfg.scale > max_scale ) {
        fail( "Expected a finite scale of at least 0.05 that fits in 32-bit CSR offsets." );
      }
    } else {
      fail( "Unknown benchmark option. Use --help for usage." );
    }
  }
  return cfg;
}

}  // namespace

int main( int argc, char** argv )
{
  MPI_Init( &argc, &argv );
  int rank = 0;
  int ranks = 1;
  MPI_Comm_rank( kComm, &rank );
  MPI_Comm_size( kComm, &ranks );

  const Config cfg = parseArgs( argc, argv, rank );
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  std::unique_ptr<mfem::Device> device;
  if ( cfg.memory_space != MemorySpace::Host ) {
#ifdef TRIBOL_USE_CUDA
    device = std::make_unique<mfem::Device>( "cuda" );
#elif defined( TRIBOL_USE_HIP )
    device = std::make_unique<mfem::Device>( "hip" );
#endif
  }
#endif
  mfem::Hypre::Init();

  {
    axom::slic::SimpleLogger logger;
    if ( rank == 0 ) {
      std::puts(
          "compiler,build,mfem,hypre,ranks,suite,operation,reps,primary_dofs,secondary_dofs,"
          "explicit_us,expression_us,median_ratio,normalized_error" );
      std::fflush( stdout );
    }
    if ( cfg.suite == "all" || cfg.suite == "uniform" ) {
      runUniformSuite( cfg, ranks );
    }
    if ( cfg.suite == "all" || cfg.suite == "contact" ) {
      runContactSuite( cfg, ranks );
    }
  }

  mfem::Hypre::Finalize();
  MPI_Finalize();
  return 0;
}
