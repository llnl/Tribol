// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_COMMON_EXECMODEL_HPP_
#define SRC_SHARED_COMMON_EXECMODEL_HPP_

// Shared includes
#include "shared/common/BasicTypes.hpp"

// Axom includes
#include "axom/core/memory_management.hpp"
#include "axom/slic.hpp"

namespace shared {

/**
 * @brief A MemorySpace ties a resource to an associated pointer
 */
enum class MemorySpace
{
  // Dynamic can be used for pointers whose resource is defined not using this
  // enum.
  Dynamic,
  Host,
#ifdef TRIBOL_USE_UMPIRE
  Device,
  Unified
#endif
};

/**
 * @brief An ExecutionMode defines what resource should be used to do loop
 * computations
 */
enum class ExecutionMode
{
  Sequential,
#ifdef TRIBOL_USE_OPENMP
  OpenMP,
#endif
#ifdef TRIBOL_USE_CUDA
  Cuda,
#endif
#ifdef TRIBOL_USE_HIP
  Hip,
#endif
  // Dynamic is used to determine the ExecutionMode on the fly.
  Dynamic
};

/**
 * @brief SFINAE struct to deduce axom memory space from a Tribol memory space
 * at compile time
 *
 * @tparam MSPACE
 */
template <MemorySpace MSPACE>
struct toAxomMemorySpace {
  static constexpr axom::MemorySpace value = axom::MemorySpace::Dynamic;  ///< Axom dynamic memory space.
};

#ifdef TRIBOL_USE_UMPIRE

template <>
struct toAxomMemorySpace<MemorySpace::Host> {
  static constexpr axom::MemorySpace value = axom::MemorySpace::Host;
};

template <>
struct toAxomMemorySpace<MemorySpace::Device> {
  static constexpr axom::MemorySpace value = axom::MemorySpace::Device;
};

template <>
struct toAxomMemorySpace<MemorySpace::Unified> {
  static constexpr axom::MemorySpace value = axom::MemorySpace::Unified;
};

#endif

// Waiting for C++ 17...
// template <MemorySpace MSPACE>
// inline constexpr axom::MemorySpace axomMemorySpaceV = toAxomMemorySpace<MSPACE>::value;

#ifdef TRIBOL_USE_UMPIRE

inline umpire::resource::MemoryResourceType toUmpireMemoryType( MemorySpace mem_space )
{
  switch ( mem_space ) {
    case MemorySpace::Host:
      return umpire::resource::MemoryResourceType::Host;
    case MemorySpace::Device:
      return umpire::resource::MemoryResourceType::Device;
    case MemorySpace::Unified:
      return umpire::resource::MemoryResourceType::Unified;
    default:
      return umpire::resource::MemoryResourceType::Unknown;
  }
};

#endif

inline int getDefaultAllocatorID() { return axom::getDefaultAllocatorID(); }

inline int getResourceAllocatorID( MemorySpace mem_space )
{
  int allocator_id = axom::getDefaultAllocatorID();
#ifdef TRIBOL_USE_UMPIRE
  if ( mem_space != MemorySpace::Dynamic ) {
    allocator_id = axom::getUmpireResourceAllocatorID( toUmpireMemoryType( mem_space ) );
  }
#else
  TRIBOL_UNUSED_VAR( mem_space );
#endif
  return allocator_id;
}

namespace detail {
/// Keep SLIC's macro expansion outside constexpr functions so concrete modes still evaluate at compile time.
/// @param message Diagnostic reported when a runtime call hits an invalid or unsupported branch.
inline bool reportSlicError( const char* message )
{
  SLIC_ERROR_ROOT( message );
  return false;
}
}  // namespace detail

constexpr bool isOnDevice( ExecutionMode exec )
{
  switch ( exec ) {
#if defined( TRIBOL_USE_CUDA )
    case ExecutionMode::Cuda:
      return true;
#elif defined( TRIBOL_USE_HIP )
    case ExecutionMode::Hip:
      return true;
#endif
#ifdef TRIBOL_USE_OPENMP
    case ExecutionMode::OpenMP:
      return false;
#endif
    case ExecutionMode::Dynamic:
      return detail::reportSlicError( "Dynamic execution mode does not define a memory space location." );
    case ExecutionMode::Sequential:
      return false;
    default:
      return detail::reportSlicError( "Unknown execution mode." );
  }
}

/**
 * @brief Check whether an execution mode can access an allocation in a concrete memory space.
 * @param space Allocation memory space.
 * @param exec Execution mode accessing the allocation.
 * @return True for matching host/device execution or for unified allocations accessed by either backend.
 */
constexpr bool isAccessible( MemorySpace space, ExecutionMode exec )
{
  if ( exec == ExecutionMode::Dynamic ) {
    return false;
  }
  switch ( space ) {
    case MemorySpace::Host:
      return !isOnDevice( exec );
#ifdef TRIBOL_USE_UMPIRE
    case MemorySpace::Device:
      return isOnDevice( exec );
    case MemorySpace::Unified:
      return true;
#endif
    default:
      return false;
  }
}

/**
 * @brief Return the concrete memory space used by one execution mode.
 * @param execution_mode Concrete host or device execution mode.
 * @return Host for Sequential/OpenMP or Device for CUDA/HIP.
 */
constexpr MemorySpace memorySpaceForExecution( ExecutionMode execution_mode )
{
  if ( isOnDevice( execution_mode ) ) {
#ifdef TRIBOL_USE_UMPIRE
    return MemorySpace::Device;
#else
    detail::reportSlicError( "Device execution requires device memory support." );
#endif
  }
  return MemorySpace::Host;
}

}  // namespace shared

#endif /* SRC_SHARED_COMMON_EXECMODEL_HPP_ */
