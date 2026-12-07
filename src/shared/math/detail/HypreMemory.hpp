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
#endif

namespace shared {

#ifdef TRIBOL_USE_MPI

class ParSparseMat;
class ParSparseMatView;
class ParVector;
class ParVectorView;

namespace detail {

class HypreMemory {
 private:
  static void validate( MemorySpace memory_space )
  {
    if ( memory_space == MemorySpace::Host ) {
      return;
    }
#ifdef TRIBOL_USE_UMPIRE
    if ( memory_space == MemorySpace::Device ) {
      return;
    }
#endif
    SLIC_ERROR( "HYPRE numerical data requires concrete Host or Device memory." );
  }

  static HYPRE_MemoryLocation location( MemorySpace memory_space )
  {
    validate( memory_space );
#ifdef TRIBOL_USE_UMPIRE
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
#ifdef TRIBOL_USE_UMPIRE
    if ( memory_location == HYPRE_MEMORY_DEVICE ) {
      return MemorySpace::Device;
    }
#endif
    SLIC_ERROR( "A HYPRE object must use concrete Host or Device memory." );
    return MemorySpace::Host;
  }

  static bool usesDevice( MemorySpace memory_space )
  {
    validate( memory_space );
#ifdef TRIBOL_USE_UMPIRE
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
  friend class ::shared::ParSparseMatView;
  friend class ::shared::ParVector;
  friend class ::shared::ParVectorView;
};

}  // namespace detail

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_DETAIL_HYPREMEMORY_HPP_
