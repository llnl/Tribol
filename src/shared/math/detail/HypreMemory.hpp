// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_MATH_DETAIL_HYPREMEMORY_HPP_
#define SRC_SHARED_MATH_DETAIL_HYPREMEMORY_HPP_

#include "shared/config.hpp"

#include "shared/common/ExecModel.hpp"

#ifdef TRIBOL_USE_MPI
#include <HYPRE_utilities.h>
#include <stdexcept>

#include "axom/slic.hpp"

// HYPRE and Tribol both have a GPU execution backend.
#if defined( HYPRE_USING_GPU ) && ( defined( TRIBOL_USE_CUDA ) || defined( TRIBOL_USE_HIP ) )
#define TRIBOL_HYPRE_GPU_EXECUTION_ENABLED 1
#else
#define TRIBOL_HYPRE_GPU_EXECUTION_ENABLED 0
#endif

// Tribol can represent HYPRE device allocations through Umpire.
#if TRIBOL_HYPRE_GPU_EXECUTION_ENABLED && defined( TRIBOL_USE_UMPIRE )
#define TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED 1
#else
#define TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED 0
#endif
#endif

namespace shared {

#ifdef TRIBOL_USE_MPI

/** @return Memory space selected by MFEM for the current HYPRE policy. */
MemorySpace activeHypreMemorySpace();

class ParSparseMat;
class ConstParSparseMatView;
class ParSparseMatView;
class ParVector;
struct ScaledVector;
class ConstParVectorView;
class ParVectorView;

/**
 * @brief Select the loop backend for entries stored in HYPRE vectors.
 * @param execution_mode Concrete execution mode used to evaluate pairs.
 * @return The requested backend, or Sequential for GPU pair evaluation with host-only HYPRE storage.
 */
constexpr ExecutionMode hypreExecutionMode( ExecutionMode execution_mode )
{
#if !TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
#ifdef TRIBOL_USE_CUDA
  if ( execution_mode == ExecutionMode::Cuda ) {
    return ExecutionMode::Sequential;
  }
#endif
#ifdef TRIBOL_USE_HIP
  if ( execution_mode == ExecutionMode::Hip ) {
    return ExecutionMode::Sequential;
  }
#endif
#endif
  return execution_mode;
}

/**
 * @brief Return the memory space used by HYPRE for a given execution mode.
 * @param execution_mode Concrete execution mode used to evaluate pairs.
 * @return Device for GPU execution with HYPRE device support and Umpire, otherwise Host.
 */
inline MemorySpace hypreMemorySpaceForExecution( ExecutionMode execution_mode )
{
  return memorySpaceForExecution( hypreExecutionMode( execution_mode ) );
}

namespace detail {

/// Enforce a precondition for algebra APIs that have no failure return value.
/// @param condition Required condition.
/// @param message Diagnostic on failure.
inline void requireHypre( bool condition, const char* message )
{
  if ( !condition ) {
    SLIC_ERROR( message );
    throw std::invalid_argument( message );
  }
}

/// Distribution of matrix rows, columns or vector entries. Offsets remain owned by HYPRE.
struct HyprePartition {
  MPI_Comm comm;               ///< Communicator whose rank order defines the distribution.
  HYPRE_BigInt size;           ///< Global entry count.
  const HYPRE_BigInt* starts;  ///< Local interval or all rank offsets, according to the HYPRE build.

  /// Compare rank order, global sizes and this rank's interval without performing a collective.
  bool operator==( const HyprePartition& other ) const
  {
    if ( size != other.size ) {
      return false;
    }
    if ( comm != other.comm ) {
      int relationship;
      MPI_Comm_compare( comm, other.comm, &relationship );
      if ( relationship != MPI_IDENT && relationship != MPI_CONGRUENT ) {
        return false;
      }
    }
    int rank = 0;
    if ( !HYPRE_AssumedPartitionCheck() ) {
      MPI_Comm_rank( comm, &rank );
    }
    return starts[rank] == other.starts[rank] && starts[rank + 1] == other.starts[rank + 1];
  }
};

class HypreMemory {
 private:
  static bool supported( MemorySpace memory_space )
  {
    return memory_space == MemorySpace::Host
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
           || memory_space == MemorySpace::Device
#endif
        ;
  }

  static void validate( MemorySpace memory_space )
  {
    if ( memory_space == MemorySpace::Host ) {
      return;
    }
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    if ( memory_space == MemorySpace::Device ) {
      return;
    }
    requireHypre( false, "HYPRE numerical data requires concrete Host or Device memory." );
#else
    requireHypre( false, "HYPRE numerical data requires Host memory in this configuration." );
#endif
  }

  static HYPRE_MemoryLocation location( MemorySpace memory_space )
  {
    validate( memory_space );
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    if ( memory_space == MemorySpace::Device ) {
      return HYPRE_MEMORY_DEVICE;
    }
#endif
    return HYPRE_MEMORY_HOST;
  }

  static HYPRE_ExecutionPolicy executionPolicy( HYPRE_MemoryLocation memory_location )
  {
    return memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
  }

  static MemorySpace fromLocation( HYPRE_MemoryLocation memory_location )
  {
    // In a host-only HYPRE build, even a logical device allocation uses host storage.
#if defined( HYPRE_USING_HOST_MEMORY )
    if ( memory_location == HYPRE_MEMORY_DEVICE ) {
      return MemorySpace::Host;
    }
#endif
    if ( memory_location == HYPRE_MEMORY_HOST ) {
      return MemorySpace::Host;
    }
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    if ( memory_location == HYPRE_MEMORY_DEVICE ) {
      return MemorySpace::Device;
    }
    requireHypre( false, "A HYPRE object must use concrete Host or Device memory." );
#else
    requireHypre( false, "A HYPRE object must use Host memory in this configuration." );
#endif
    return MemorySpace::Host;
  }

  static bool usesDevice( MemorySpace memory_space )
  {
    validate( memory_space );
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    return memory_space == MemorySpace::Device;
#else
    return false;
#endif
  }

  /// Restore HYPRE's process-wide settings on exit. Callers must serialize policy changes.
  class ScopedActivation {
   public:
    explicit ScopedActivation( MemorySpace memory_space ) : ScopedActivation( location( memory_space ) ) {}

    explicit ScopedActivation( HYPRE_MemoryLocation memory_location )
    {
      HYPRE_GetMemoryLocation( &previous_memory_location_ );
      HYPRE_GetExecutionPolicy( &previous_execution_policy_ );
      changed_location_ = previous_memory_location_ != memory_location;
      changed_policy_ = previous_execution_policy_ != executionPolicy( memory_location );
      if ( changed_location_ ) {
        HYPRE_SetMemoryLocation( memory_location );
      }
      if ( changed_policy_ ) {
        HYPRE_SetExecutionPolicy( executionPolicy( memory_location ) );
      }
    }

    ~ScopedActivation()
    {
      if ( changed_policy_ ) {
        HYPRE_SetExecutionPolicy( previous_execution_policy_ );
      }
      if ( changed_location_ ) {
        HYPRE_SetMemoryLocation( previous_memory_location_ );
      }
    }

    ScopedActivation( const ScopedActivation& ) = delete;
    ScopedActivation& operator=( const ScopedActivation& ) = delete;

   private:
    bool changed_location_;
    bool changed_policy_;
    HYPRE_MemoryLocation previous_memory_location_{};
    HYPRE_ExecutionPolicy previous_execution_policy_{};
  };

  friend struct HypreVectorDeleter;
  friend struct HypreMatrixDeleter;
  friend auto ::shared::activeHypreMemorySpace() -> MemorySpace;
  friend class ::shared::ParSparseMat;
  friend class ::shared::ConstParSparseMatView;
  friend class ::shared::ParSparseMatView;
  friend class ::shared::ParVector;
  friend struct ::shared::ScaledVector;
  friend class ::shared::ConstParVectorView;
  friend class ::shared::ParVectorView;
};

}  // namespace detail

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_DETAIL_HYPREMEMORY_HPP_
