// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_MATH_HYPREPOLICY_HPP_
#define SRC_SHARED_MATH_HYPREPOLICY_HPP_

#include "shared/config.hpp"

#include "shared/common/ExecModel.hpp"

#ifdef TRIBOL_USE_MPI
#include <HYPRE_utilities.h>

#include "axom/slic.hpp"
#endif

namespace shared {

#ifdef TRIBOL_USE_MPI

/**
 * @brief Concrete memory and execution choices for one HYPRE object.
 *
 * HYPRE 2.33 supports host and device matrix storage. Dynamic and unified Tribol memory spaces must be resolved before
 * constructing this policy so every matrix and vector operation has one unambiguous HYPRE configuration.
 */
class HyprePolicy {
 public:
  /**
   * @brief Construct a concrete HYPRE policy.
   * @param memory_space Host or device storage for numerical data.
   * @param execution_mode Tribol execution mode compatible with memory_space.
   */
  HyprePolicy( MemorySpace memory_space, ExecutionMode execution_mode )
      : memory_space_( memory_space ), execution_mode_( execution_mode )
  {
    SLIC_ERROR_IF( !isValid( memory_space, execution_mode ),
                   "HYPRE policy requires Host with Sequential/OpenMP or Device with CUDA/HIP." );
  }

  /**
   * @brief Resolve a concrete HYPRE memory space from a concrete Tribol execution mode.
   * @param execution_mode Sequential, OpenMP, CUDA, or HIP execution.
   * @return Policy using host storage for CPU execution or device storage for GPU execution.
   */
  static HyprePolicy fromExecutionMode( ExecutionMode execution_mode )
  {
#if defined( TRIBOL_USE_UMPIRE ) && defined( TRIBOL_USE_CUDA )
    if ( execution_mode == ExecutionMode::Cuda ) {
      return { MemorySpace::Device, execution_mode };
    }
#endif
#if defined( TRIBOL_USE_UMPIRE ) && defined( TRIBOL_USE_HIP )
    if ( execution_mode == ExecutionMode::Hip ) {
      return { MemorySpace::Device, execution_mode };
    }
#endif
    return { MemorySpace::Host, execution_mode };
  }

  /**
   * @brief Return the concrete Tribol memory space.
   * @return Host or device storage selected for HYPRE objects.
   */
  MemorySpace memorySpace() const { return memory_space_; }

  /**
   * @brief Return the concrete Tribol execution mode.
   * @return Sequential, OpenMP, CUDA, or HIP execution selected for HYPRE operations.
   */
  ExecutionMode executionMode() const { return execution_mode_; }

  /**
   * @brief Return HYPRE's matching memory location.
   * @return HYPRE host or device storage.
   */
  HYPRE_MemoryLocation hypreMemoryLocation() const
  {
    return memory_space_ == MemorySpace::Host ? HYPRE_MEMORY_HOST : HYPRE_MEMORY_DEVICE;
  }

  /**
   * @brief Return HYPRE's matching execution policy.
   * @return HYPRE host or device execution.
   */
  HYPRE_ExecutionPolicy hypreExecutionPolicy() const
  {
    return memory_space_ == MemorySpace::Host ? HYPRE_EXEC_HOST : HYPRE_EXEC_DEVICE;
  }

  /**
   * @brief Check whether a Tribol memory and execution choice maps to a concrete HYPRE policy.
   * @param memory_space Candidate memory space.
   * @param execution_mode Candidate execution mode.
   * @return True when the combination is supported by the configured HYPRE backend.
   */
  static bool isValid( MemorySpace memory_space, ExecutionMode execution_mode )
  {
    if ( memory_space == MemorySpace::Host ) {
      if ( execution_mode == ExecutionMode::Sequential ) {
        return true;
      }
#ifdef TRIBOL_USE_OPENMP
      if ( execution_mode == ExecutionMode::OpenMP ) {
        return true;
      }
#endif
      return false;
    }

#ifdef TRIBOL_USE_UMPIRE
    if ( memory_space == MemorySpace::Device ) {
#ifdef TRIBOL_USE_CUDA
      if ( execution_mode == ExecutionMode::Cuda ) {
        return true;
      }
#endif
#ifdef TRIBOL_USE_HIP
      if ( execution_mode == ExecutionMode::Hip ) {
        return true;
      }
#endif
    }
#endif
    return false;
  }

  /**
   * @brief Compare two HYPRE policies.
   * @param lhs First policy.
   * @param rhs Second policy.
   * @return True when both policies select the same memory and execution choices.
   */
  friend bool operator==( const HyprePolicy& lhs, const HyprePolicy& rhs )
  {
    return lhs.memory_space_ == rhs.memory_space_ && lhs.execution_mode_ == rhs.execution_mode_;
  }

  /**
   * @brief Compare two HYPRE policies for inequality.
   * @param lhs First policy.
   * @param rhs Second policy.
   * @return True when the policies differ.
   */
  friend bool operator!=( const HyprePolicy& lhs, const HyprePolicy& rhs ) { return !( lhs == rhs ); }

 private:
  /// Concrete storage selected for HYPRE objects.
  MemorySpace memory_space_;
  /// Concrete execution mode selected for HYPRE operations.
  ExecutionMode execution_mode_;
};

namespace detail {

/** @brief Restore HYPRE's process-wide memory and execution settings after one scoped operation. */
class ScopedHyprePolicy {
 public:
  /**
   * @brief Select a Tribol HYPRE policy for this scope.
   * @param policy Concrete memory and execution choices.
   */
  explicit ScopedHyprePolicy( const HyprePolicy& policy )
      : ScopedHyprePolicy( policy.hypreMemoryLocation(), policy.hypreExecutionPolicy() )
  {
  }

  /**
   * @brief Select raw HYPRE settings for cleanup of an object whose policy metadata is unavailable.
   * @param memory_location Active HYPRE memory location.
   * @param execution_policy HYPRE execution policy compatible with memory_location.
   */
  ScopedHyprePolicy( HYPRE_MemoryLocation memory_location, HYPRE_ExecutionPolicy execution_policy )
  {
    HYPRE_GetMemoryLocation( &previous_memory_location_ );
    HYPRE_GetExecutionPolicy( &previous_execution_policy_ );
    HYPRE_SetMemoryLocation( memory_location );
    HYPRE_SetExecutionPolicy( execution_policy );
  }

  /** @brief Restore the HYPRE settings that were active before construction. */
  ~ScopedHyprePolicy()
  {
    HYPRE_SetExecutionPolicy( previous_execution_policy_ );
    HYPRE_SetMemoryLocation( previous_memory_location_ );
  }

  /** @brief Scoped global settings cannot be copied. */
  ScopedHyprePolicy( const ScopedHyprePolicy& ) = delete;

  /** @brief Scoped global settings cannot be copy-assigned. */
  ScopedHyprePolicy& operator=( const ScopedHyprePolicy& ) = delete;

 private:
  /// HYPRE memory location restored at scope exit.
  HYPRE_MemoryLocation previous_memory_location_{};
  /// HYPRE execution policy restored at scope exit.
  HYPRE_ExecutionPolicy previous_execution_policy_{};
};

}  // namespace detail

#endif  // TRIBOL_USE_MPI

}  // namespace shared

#endif  // SRC_SHARED_MATH_HYPREPOLICY_HPP_
