# Copyright (c) Lawrence Livermore National Security, LLC and
# other Tribol Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (MIT)

if ( TRIBOL_USE_MPI )

  blt_add_executable(
      NAME       parallel_algebra_benchmark
      SOURCES    parallel_algebra_benchmark.cpp
      OUTPUT_DIR ${CMAKE_BINARY_DIR}/benchmarks
      DEPENDS_ON tribol_shared mfem axom::slic blt::mpi ${tribol_device_depends}
      )

  if ( TRIBOL_USE_CUDA )
    set(benchmark_compiler "${CMAKE_CUDA_COMPILER_ID}-${CMAKE_CUDA_COMPILER_VERSION}")
  else()
    set(benchmark_compiler "${CMAKE_CXX_COMPILER_ID}-${CMAKE_CXX_COMPILER_VERSION}")
  endif()
  target_compile_definitions(parallel_algebra_benchmark PRIVATE
      TRIBOL_BENCHMARK_COMPILER="${benchmark_compiler}"
      TRIBOL_BENCHMARK_BUILD="$<CONFIG>"
      )

  if ( ENABLE_HIP )
    target_compile_options(parallel_algebra_benchmark PRIVATE
        $<$<CONFIG:Debug>:
            -ggdb
        >
    )
  endif()

endif()
