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

namespace detail {

/// @return Actual storage for HYPRE_MEMORY_DEVICE, or Dynamic if Tribol cannot represent it.
constexpr MemorySpace hypreDeviceStorage()
{
#if defined( HYPRE_USING_HOST_MEMORY )
  return MemorySpace::Host;
#elif TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
#ifdef HYPRE_USING_UNIFIED_MEMORY
  return MemorySpace::Unified;
#else
  return MemorySpace::Device;
#endif
#else
  return MemorySpace::Dynamic;
#endif
}

}  // namespace detail

/**
 * @brief Select HYPRE storage for a given execution mode.
 * @param execution_mode Concrete execution mode used to evaluate pairs.
 * @return Unified or Device for supported GPU algebra, otherwise Host.
 */
constexpr MemorySpace hypreMemorySpaceForExecution( ExecutionMode execution_mode )
{
  return isOnDevice( hypreExecutionMode( execution_mode ) ) ? detail::hypreDeviceStorage() : MemorySpace::Host;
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
    return memory_space == MemorySpace::Host ||
           ( memory_space != MemorySpace::Dynamic && memory_space == hypreDeviceStorage() );
  }

  static void validate( MemorySpace memory_space )
  {
    requireHypre( supported( memory_space ), "Unsupported HYPRE memory space for this build." );
  }

  /// @param memory_space Storage used by the algebra operation.
  /// @return Whether MFEM's forall_switch can launch the loop on the backend required by this storage.
  static bool hasMfemBackend( MemorySpace memory_space )
  {
    if ( memory_space == MemorySpace::Host ) {
      return true;
    }
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED && defined( TRIBOL_USE_CUDA )
    return mfem::Device::Allows( mfem::Backend::CUDA | mfem::Backend::RAJA_CUDA );
#elif TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED && defined( TRIBOL_USE_HIP )
    return mfem::Device::Allows( mfem::Backend::HIP | mfem::Backend::RAJA_HIP );
#else
    return false;
#endif
  }

  /// @brief Reject GPU algebra before MFEM can run a host loop over HYPRE device entries.
  /// @param memory_space Storage requested for an owner or detected in a borrowed MFEM object.
  static void validateForAlgebra( MemorySpace memory_space )
  {
    validate( memory_space );
    requireHypre( hasMfemBackend( memory_space ),
                  "Device and Unified HYPRE algebra require the matching CUDA or HIP backend to be enabled in MFEM." );
  }

  static HYPRE_MemoryLocation location( MemorySpace memory_space )
  {
    validateForAlgebra( memory_space );
    return memory_space == MemorySpace::Host ? HYPRE_MEMORY_HOST : HYPRE_MEMORY_DEVICE;
  }

  /// Map the logical location without reporting an error, so callers can check compatibility.
  static MemorySpace spaceOfLocation( HYPRE_MemoryLocation memory_location )
  {
    if ( memory_location == HYPRE_MEMORY_HOST ) {
      return MemorySpace::Host;
    }
    if ( memory_location == HYPRE_MEMORY_DEVICE ) {
      return hypreDeviceStorage();
    }
    return MemorySpace::Dynamic;
  }

  static MemorySpace fromLocation( HYPRE_MemoryLocation memory_location )
  {
    const auto space = spaceOfLocation( memory_location );
    validate( space );
    return space;
  }

  /// Default algebra execution uses the GPU for both device and managed HYPRE allocations.
  static bool usesDevice( MemorySpace memory_space )
  {
    validate( memory_space );
    return memory_space != MemorySpace::Host;
  }

  /// Restore HYPRE's process-wide settings on exit. Callers must serialize policy changes.
  class ScopedActivation {
   public:
    explicit ScopedActivation( MemorySpace memory_space )
        : ScopedActivation( location( memory_space ), usesDevice( memory_space ) ? HYPRE_EXEC_DEVICE : HYPRE_EXEC_HOST )
    {
    }

    explicit ScopedActivation( HYPRE_MemoryLocation memory_location )
        : ScopedActivation( memory_location,
                            memory_location == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE )
    {
    }

    /// Select storage and execution policy independently, including for managed allocations.
    ScopedActivation( HYPRE_MemoryLocation memory_location, HYPRE_ExecutionPolicy execution_policy )
    {
      HYPRE_GetMemoryLocation( &previous_memory_location_ );
      HYPRE_GetExecutionPolicy( &previous_execution_policy_ );
      changed_location_ = previous_memory_location_ != memory_location;
      changed_policy_ = previous_execution_policy_ != execution_policy;
      if ( changed_location_ ) {
        HYPRE_SetMemoryLocation( memory_location );
      }
      if ( changed_policy_ ) {
        HYPRE_SetExecutionPolicy( execution_policy );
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
