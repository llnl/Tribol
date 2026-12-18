// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/** @file @brief Array views shared by Tribol and Redecomp. */
#ifndef SRC_SHARED_COMMON_ARRAYTYPES_HPP_
#define SRC_SHARED_COMMON_ARRAYTYPES_HPP_

#include "shared/common/ExecModel.hpp"
#include "axom/core/ArrayView.hpp"

namespace shared {

/**
 * @brief One-dimensional view of contiguous entries. The underlying storage must outlive the view.
 * @tparam T Entry type, qualified with const for read-only access.
 * @tparam SPACE Memory space containing the entries, or Dynamic for runtime selection.
 */
template <typename T, MemorySpace SPACE = MemorySpace::Dynamic>
using Array1DView = axom::ArrayView<T, 1, toAxomMemorySpace<SPACE>::value>;

}  // namespace shared

#endif  // SRC_SHARED_COMMON_ARRAYTYPES_HPP_
