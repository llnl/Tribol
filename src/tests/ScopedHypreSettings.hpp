// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TESTS_SCOPEDHYPRESETTINGS_HPP_
#define SRC_TESTS_SCOPEDHYPRESETTINGS_HPP_

#include "shared/math/detail/HypreMemory.hpp"

namespace test_utils {

#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
/// @return The memory space provided by the GPU-enabled HYPRE build.
constexpr shared::MemorySpace acceleratorMemorySpace()
{
#ifdef HYPRE_USING_UNIFIED_MEMORY
  return shared::MemorySpace::Unified;
#else
  return shared::MemorySpace::Device;
#endif
}
#endif

/** @brief Temporarily select process-wide HYPRE settings for restoration tests. */
class ScopedHypreSettings {
 public:
  /**
   * @brief Select the HYPRE settings compatible with one memory space.
   * @param memory_space Concrete storage required by the test.
   */
  explicit ScopedHypreSettings( shared::MemorySpace memory_space )
      : ScopedHypreSettings( memoryLocation( memory_space ), executionPolicy( memory_space ) )
  {
  }

  /**
   * @brief Select raw HYPRE settings for a direct MFEM test operation.
   * @param memory_location HYPRE memory location required by the test.
   * @param execution_policy HYPRE execution policy compatible with memory_location.
   */
  ScopedHypreSettings( HYPRE_MemoryLocation memory_location, HYPRE_ExecutionPolicy execution_policy )
  {
    HYPRE_GetMemoryLocation( &previous_memory_location_ );
    HYPRE_GetExecutionPolicy( &previous_execution_policy_ );
    HYPRE_SetMemoryLocation( memory_location );
    HYPRE_SetExecutionPolicy( execution_policy );
  }

  /** @brief Restore the HYPRE settings that were active before construction. */
  ~ScopedHypreSettings()
  {
    HYPRE_SetExecutionPolicy( previous_execution_policy_ );
    HYPRE_SetMemoryLocation( previous_memory_location_ );
  }

  ScopedHypreSettings( const ScopedHypreSettings& ) = delete;
  ScopedHypreSettings& operator=( const ScopedHypreSettings& ) = delete;

 private:
  static HYPRE_MemoryLocation memoryLocation( shared::MemorySpace memory_space )
  {
    if ( memory_space == shared::MemorySpace::Host ) {
      return HYPRE_MEMORY_HOST;
    }
#ifdef TRIBOL_USE_UMPIRE
    if ( memory_space == shared::MemorySpace::Device || memory_space == shared::MemorySpace::Unified ) {
      return HYPRE_MEMORY_DEVICE;
    }
#endif
    SLIC_ERROR( "HYPRE tests require a concrete memory space." );
    return HYPRE_MEMORY_HOST;
  }

  static HYPRE_ExecutionPolicy executionPolicy( shared::MemorySpace memory_space )
  {
    return memoryLocation( memory_space ) == HYPRE_MEMORY_HOST ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
  }

  HYPRE_MemoryLocation previous_memory_location_{};
  HYPRE_ExecutionPolicy previous_execution_policy_{};
};

}  // namespace test_utils

#endif  // SRC_TESTS_SCOPEDHYPRESETTINGS_HPP_
