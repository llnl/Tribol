// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TRIBOL_COMMON_LOOPEXEC_HPP_
#define SRC_TRIBOL_COMMON_LOOPEXEC_HPP_

// C++ includes
#include <utility>

// Tribol includes
#include "tribol/common/BasicTypes.hpp"
#include "axom/slic/interface/slic.hpp"
#include "tribol/common/ExecModel.hpp"

#if defined( TRIBOL_USE_CUDA ) || defined( TRIBOL_USE_HIP )
#include <type_traits>
#endif

// Axom includes
// Public execution headers provide the policies for each enabled backend.
#include "axom/core/execution/execution_space.hpp"  // IWYU pragma: keep
#include "axom/slic/interface/slic_macros.hpp"

// RAJA includes
#ifdef TRIBOL_USE_RAJA
#include "RAJA/RAJA.hpp"  // IWYU pragma: keep
#endif

namespace tribol {

/**
 * @brief Select an enabled compile-time execution mode for a host operation.
 *
 * Use at construction or another runtime entry point, then carry Exec through the selected calculation's kernels.
 * For example, a formulation factory can pass a lambda with template parameter ExecutionMode Exec to construct
 * a formulation specialized for that mode.
 * @tparam Function Host callable with a templated operator()<ExecutionMode>(); every specialization has the same
 * return type, which may be void.
 * @param execution_mode Concrete execution mode to select.
 * @param function Operation called exactly once for the selected mode; not retained.
 * @return The selected operation's result, preserving references and ownership.
 * @note Reports a SLIC error if the mode is Dynamic or unsupported by this build. Execution continues past the error
 * only when SLIC aborts are disabled; function is then called with ExecutionMode::Sequential.
 */
template <typename Function>
decltype( auto ) dispatchExecutionMode( ExecutionMode execution_mode, Function&& function )
{
  switch ( execution_mode ) {
    case ExecutionMode::Sequential:
      return std::forward<Function>( function ).template operator()<ExecutionMode::Sequential>();
#ifdef TRIBOL_USE_OPENMP
    case ExecutionMode::OpenMP:
      return std::forward<Function>( function ).template operator()<ExecutionMode::OpenMP>();
#endif
#ifdef TRIBOL_USE_CUDA
    case ExecutionMode::Cuda:
      return std::forward<Function>( function ).template operator()<ExecutionMode::Cuda>();
#endif
#ifdef TRIBOL_USE_HIP
    case ExecutionMode::Hip:
      return std::forward<Function>( function ).template operator()<ExecutionMode::Hip>();
#endif
    default:
      // Execution continues past the error only when SLIC aborts are disabled; fall back to host execution then.
      SLIC_ERROR( "Execution mode must be concrete and enabled in this build." );
      return std::forward<Function>( function ).template operator()<ExecutionMode::Sequential>();
  }
}

// Check Tribol has RAJA if we are using CUDA, HIP, or OpenMP.
#if defined( TRIBOL_USE_CUDA ) && !defined( TRIBOL_USE_RAJA )
#error "RAJA is required for CUDA support in tribol."
#endif

#if defined( TRIBOL_USE_HIP ) && !defined( TRIBOL_USE_RAJA )
#error "RAJA is required for HIP support in tribol."
#endif

#if defined( TRIBOL_USE_OPENMP ) && !defined( TRIBOL_USE_RAJA )
#error "RAJA is required for OpenMP support in tribol."
#endif

// Check for compatibility with RAJA build configuration.
// RAJA_ENABLE_CUDA, RAJA_ENABLE_HIP, and RAJA_ENABLE_OPENMP are defined in RAJA/config.hpp.
#if defined( TRIBOL_USE_CUDA ) && !defined( RAJA_ENABLE_CUDA )
#error "ENABLE_CUDA was specified for tribol, but RAJA was built without RAJA_ENABLE_CUDA."
#endif

#if defined( TRIBOL_USE_HIP ) && !defined( RAJA_ENABLE_HIP )
#error "ENABLE_HIP was specified for tribol, but RAJA was built without RAJA_ENABLE_HIP."
#endif

#if defined( TRIBOL_USE_OPENMP ) && !defined( RAJA_ENABLE_OPENMP )
#error "ENABLE_OPENMP was specified for tribol, but RAJA was built without RAJA_ENABLE_OPENMP."
#endif

namespace detail {
// SFINAE type for choosing correct RAJA::forall policy at compile time
template <ExecutionMode T>
struct forAllType {};

template <ExecutionMode Exec, typename BODY, bool ASYNC, int BLOCK_SIZE>
void forAllImpl( forAllType<Exec>, IndexT, BODY&& )
{
  SLIC_ERROR_ROOT( "forAllExec not defined for the given ExecutionMode." );
}

template <typename BODY, bool ASYNC, int BLOCK_SIZE>
void forAllImpl( forAllType<ExecutionMode::Dynamic>, IndexT, BODY&& )
{
  SLIC_ERROR_ROOT( "tribol::forAllExec requires an execution mode besides Dynamic." );
}

template <typename BODY, bool ASYNC, int BLOCK_SIZE>
void forAllImpl( forAllType<ExecutionMode::Sequential>, IndexT N, BODY&& body )
{
#ifdef TRIBOL_USE_RAJA
  RAJA::forall<RAJA::seq_exec>( RAJA::TypedRangeSegment<IndexT>( 0, N ), std::move( body ) );
#else
  for ( IndexT i{ 0 }; i < N; ++i ) {
    body( i );
  }
#endif
}

#ifdef TRIBOL_USE_CUDA
template <typename BODY, bool ASYNC, int BLOCK_SIZE>
typename std::enable_if_t<ASYNC> forAllCudaImpl( IndexT N, BODY&& body )
{
  RAJA::forall<RAJA::cuda_exec_async<BLOCK_SIZE>>( RAJA::TypedRangeSegment<IndexT>( 0, N ), std::move( body ) );
}

template <typename BODY, bool ASYNC, int BLOCK_SIZE>
typename std::enable_if_t<!ASYNC> forAllCudaImpl( IndexT N, BODY&& body )
{
  RAJA::forall<RAJA::cuda_exec<BLOCK_SIZE>>( RAJA::TypedRangeSegment<IndexT>( 0, N ), std::move( body ) );
}

template <typename BODY, bool ASYNC, int BLOCK_SIZE>
void forAllImpl( forAllType<ExecutionMode::Cuda>, IndexT N, BODY&& body )
{
  forAllCudaImpl<BODY, ASYNC, BLOCK_SIZE>( N, std::move( body ) );
}
#endif

#ifdef TRIBOL_USE_HIP
template <typename BODY, bool ASYNC, int BLOCK_SIZE>
typename std::enable_if_t<ASYNC> forAllHipImpl( IndexT N, BODY&& body )
{
  RAJA::forall<RAJA::hip_exec_async<BLOCK_SIZE>>( RAJA::TypedRangeSegment<IndexT>( 0, N ), std::move( body ) );
}

template <typename BODY, bool ASYNC, int BLOCK_SIZE>
typename std::enable_if_t<!ASYNC> forAllHipImpl( IndexT N, BODY&& body )
{
  RAJA::forall<RAJA::hip_exec<BLOCK_SIZE>>( RAJA::TypedRangeSegment<IndexT>( 0, N ), std::move( body ) );
}

template <typename BODY, bool ASYNC, int BLOCK_SIZE>
void forAllImpl( forAllType<ExecutionMode::Hip>, IndexT N, BODY&& body )
{
  forAllHipImpl<BODY, ASYNC, BLOCK_SIZE>( N, std::move( body ) );
}
#endif

#ifdef TRIBOL_USE_OPENMP
template <typename BODY, bool ASYNC, int BLOCK_SIZE>
void forAllImpl( forAllType<ExecutionMode::OpenMP>, IndexT N, BODY&& body )
{
  RAJA::forall<RAJA::omp_parallel_for_exec>( RAJA::TypedRangeSegment<IndexT>( 0, N ), std::move( body ) );
}
#endif
}  // namespace detail

#define TRIBOL_BLOCK_SIZE 256

/**
 * @brief Map a Tribol execution mode to the synchronous Axom execution space required by Axom algorithms
 *
 * Keeping this conversion at the Axom call boundary allows Tribol classes to expose ExecutionMode without requiring
 * callers to select an Axom execution policy. Dynamic has no specialization because an Axom execution-space type must
 * be selected at compile time.
 *
 * @tparam Exec Tribol execution mode
 * @tparam BLOCK_SIZE Number of threads in each CUDA or HIP block
 */
template <ExecutionMode Exec, int BLOCK_SIZE = TRIBOL_BLOCK_SIZE>
struct toAxomExecSpace;

/**
 * @brief Axom execution-space mapping for sequential execution.
 * @tparam BLOCK_SIZE Unused block size retained for interface consistency.
 */
template <int BLOCK_SIZE>
struct toAxomExecSpace<ExecutionMode::Sequential, BLOCK_SIZE> {
  using type = axom::SEQ_EXEC;  ///< Axom sequential execution policy.
};

#ifdef TRIBOL_USE_OPENMP
template <int BLOCK_SIZE>
struct toAxomExecSpace<ExecutionMode::OpenMP, BLOCK_SIZE> {
  using type = axom::OMP_EXEC;
};
#endif

#ifdef TRIBOL_USE_CUDA
template <int BLOCK_SIZE>
struct toAxomExecSpace<ExecutionMode::Cuda, BLOCK_SIZE> {
  using type = axom::CUDA_EXEC<BLOCK_SIZE>;
};
#endif

#ifdef TRIBOL_USE_HIP
template <int BLOCK_SIZE>
struct toAxomExecSpace<ExecutionMode::Hip, BLOCK_SIZE> {
  using type = axom::HIP_EXEC<BLOCK_SIZE>;
};
#endif

/**
 * @brief Call a RAJA forall loop with the execution mode known at compile time
 *
 * GPU loops complete before this function returns by default because callers commonly consume their output or release
 * captured storage immediately afterward. Set ASYNC to true only when all captured storage remains valid and the caller
 * synchronizes before reading results on the host or releasing that storage. Sequential and OpenMP loops always
 * complete before returning.
 *
 * @tparam Exec Execution mode for loop
 * @tparam ASYNC Whether CUDA and HIP loops may return before their kernels complete
 * @tparam BLOCK_SIZE Block size for kernel (if applicable)
 * @tparam BODY Functor type defining what to do inside the loop
 * @param N Number of items to iterate over
 * @param body Functor body defining what to do inside the loop
 */
template <ExecutionMode Exec, bool ASYNC = false, int BLOCK_SIZE = TRIBOL_BLOCK_SIZE, typename BODY>
void forAllExec( IndexT N, BODY&& body )
{
  detail::forAllImpl<BODY, ASYNC, BLOCK_SIZE>( detail::forAllType<Exec>(), N, std::move( body ) );
}

/**
 * @brief Call a RAJA forall loop with the execution mode determined at run time
 *
 * GPU loops complete before this function returns by default because callers commonly consume their output or release
 * captured storage immediately afterward. Set ASYNC to true only when all captured storage remains valid and the caller
 * synchronizes before reading results on the host or releasing that storage. Sequential and OpenMP loops always
 * complete before returning.
 *
 * @tparam ASYNC Whether CUDA and HIP loops may return before their kernels complete
 * @tparam BLOCK_SIZE Block size for kernel (if applicable)
 * @tparam BODY Functor type defining what to do inside the loop
 * @param exec_mode Execution mode for loop
 * @param N Number of items to iterate over
 * @param body Functor body defining what to do inside the loop
 */
template <bool ASYNC = false, int BLOCK_SIZE = TRIBOL_BLOCK_SIZE, typename BODY>
void forAllExec( ExecutionMode exec_mode, IndexT N, BODY&& body )
{
  switch ( exec_mode ) {
    case ExecutionMode::Sequential:
      return detail::forAllImpl<BODY, ASYNC, BLOCK_SIZE>( detail::forAllType<ExecutionMode::Sequential>(), N,
                                                          std::move( body ) );
#ifdef TRIBOL_USE_OPENMP
    case ExecutionMode::OpenMP:
      return detail::forAllImpl<BODY, ASYNC, BLOCK_SIZE>( detail::forAllType<ExecutionMode::OpenMP>(), N,
                                                          std::move( body ) );
#endif
#ifdef TRIBOL_USE_CUDA
    case ExecutionMode::Cuda:
      return detail::forAllImpl<BODY, ASYNC, BLOCK_SIZE>( detail::forAllType<ExecutionMode::Cuda>(), N,
                                                          std::move( body ) );
#endif
#ifdef TRIBOL_USE_HIP
    case ExecutionMode::Hip:
      return detail::forAllImpl<BODY, ASYNC, BLOCK_SIZE>( detail::forAllType<ExecutionMode::Hip>(), N,
                                                          std::move( body ) );
#endif
    default:
      SLIC_ERROR_ROOT( "Unsupported execution mode in a forAllExec loop." );
      return;
  }
}

}  // namespace tribol

#endif /* SRC_TRIBOL_COMMON_LOOPEXEC_HPP_ */
