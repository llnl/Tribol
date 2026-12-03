// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TESTS_SCOPEDHYPRESETTINGS_HPP_
#define SRC_TESTS_SCOPEDHYPRESETTINGS_HPP_

#include "shared/math/HyprePolicy.hpp"

namespace test_utils {

/** @brief Temporarily select process-wide HYPRE settings for restoration tests. */
class ScopedHypreSettings {
 public:
  /**
   * @brief Select the HYPRE settings represented by policy.
   * @param policy Concrete settings required by the test.
   */
  explicit ScopedHypreSettings( const shared::HyprePolicy& policy )
      : ScopedHypreSettings( policy.hypreMemoryLocation(), policy.hypreExecutionPolicy() )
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
  HYPRE_MemoryLocation previous_memory_location_{};
  HYPRE_ExecutionPolicy previous_execution_policy_{};
};

}  // namespace test_utils

#endif  // SRC_TESTS_SCOPEDHYPRESETTINGS_HPP_
