// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_SHARED_MATH_DETAIL_HYPREOWNERSHIP_HPP_
#define SRC_SHARED_MATH_DETAIL_HYPREOWNERSHIP_HPP_

#include "shared/config.hpp"
#ifdef TRIBOL_USE_MPI
#include <memory>
#include "mfem.hpp"

namespace shared {
namespace detail {

/// Destroy an MFEM vector under its HYPRE memory policy.
struct HypreVectorDeleter {
  /// @param vector Owned MFEM vector.
  void operator()( mfem::HypreParVector* vector ) const noexcept;
};

/// Destroy an MFEM matrix under its HYPRE memory policy.
struct HypreMatrixDeleter {
  /// @param matrix Owned MFEM matrix.
  void operator()( mfem::HypreParMatrix* matrix ) const noexcept;
};

}  // namespace detail

/// Owned MFEM vector with memory-aware deletion.
using HypreVectorHandle = std::unique_ptr<mfem::HypreParVector, detail::HypreVectorDeleter>;
/// Owned MFEM matrix with memory-aware deletion.
using HypreMatrixHandle = std::unique_ptr<mfem::HypreParMatrix, detail::HypreMatrixDeleter>;

}  // namespace shared
#endif

#endif
