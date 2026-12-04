# Copyright (c) Lawrence Livermore National Security, LLC and
# other Tribol Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (MIT)

#------------------------------------------------------------------------------

if (SPHINX_FOUND)
  blt_add_sphinx_target(TARGET tribol_docs)
endif()

if (DOXYGEN_FOUND)
  add_subdirectory(doxygen)
endif()
