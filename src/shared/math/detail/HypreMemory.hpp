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

class ParSparseMat;
class ConstParSparseMatView;
class ParSparseMatView;
class ParVector;
class ConstParVectorView;
class ParVectorView;

/**
 * @brief Return the HYPRE memory space supported for one Tribol execution mode.
 * @param execution_mode Concrete host or device execution mode.
 * @return Device for GPU execution when HYPRE has GPU support, otherwise Host.
 */
inline MemorySpace hypreMemorySpaceForExecution( ExecutionMode execution_mode )
{
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  return memorySpaceForExecution( execution_mode );
#else
  static_cast<void>( execution_mode );
  return MemorySpace::Host;
#endif
}

namespace detail {

class HypreMemory {
 private:
  static void validate( MemorySpace memory_space )
  {
    if ( memory_space == MemorySpace::Host ) {
      return;
    }
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    if ( memory_space == MemorySpace::Device ) {
      return;
    }
    SLIC_ERROR( "HYPRE numerical data requires concrete Host or Device memory." );
#else
    SLIC_ERROR( "HYPRE numerical data requires Host memory in this configuration." );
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
    if ( memory_location == HYPRE_MEMORY_HOST ) {
      return MemorySpace::Host;
    }
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
    if ( memory_location == HYPRE_MEMORY_DEVICE ) {
      return MemorySpace::Device;
    }
    SLIC_ERROR( "A HYPRE object must use concrete Host or Device memory." );
#else
    SLIC_ERROR( "A HYPRE object must use Host memory in this configuration." );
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

  class ScopedActivation {
   public:
    explicit ScopedActivation( MemorySpace memory_space ) : ScopedActivation( location( memory_space ) ) {}

    explicit ScopedActivation( HYPRE_MemoryLocation memory_location )
    {
      HYPRE_GetMemoryLocation( &previous_memory_location_ );
      HYPRE_GetExecutionPolicy( &previous_execution_policy_ );
      HYPRE_SetMemoryLocation( memory_location );
      HYPRE_SetExecutionPolicy( executionPolicy( memory_location ) );
    }

    ~ScopedActivation()
    {
      HYPRE_SetExecutionPolicy( previous_execution_policy_ );
      HYPRE_SetMemoryLocation( previous_memory_location_ );
    }

    ScopedActivation( const ScopedActivation& ) = delete;
    ScopedActivation& operator=( const ScopedActivation& ) = delete;

   private:
    HYPRE_MemoryLocation previous_memory_location_{};
    HYPRE_ExecutionPolicy previous_execution_policy_{};
  };

  friend class ::shared::ParSparseMat;
  friend class ::shared::ConstParSparseMatView;
  friend class ::shared::ParSparseMatView;
  friend class ::shared::ParVector;
  friend class ::shared::ConstParVectorView;
  friend class ::shared::ParVectorView;
};

}  // namespace detail

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_DETAIL_HYPREMEMORY_HPP_
