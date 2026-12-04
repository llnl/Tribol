# Copyright (c) Lawrence Livermore National Security, LLC and
# other Tribol Project Developers. See the top-level LICENSE file for details.
#
# SPDX-License-Identifier: (MIT)

blt_add_doxygen_target( TARGET tribol_doxygen )

# Mirror the Doxygen output under the Sphinx HTML tree so links from the Sphinx docs resolve in local builds.
add_custom_command( TARGET tribol_doxygen
                    POST_BUILD
                    COMMAND ${CMAKE_COMMAND} -E copy_directory
                            ${CMAKE_CURRENT_BINARY_DIR}/html
                            ${CMAKE_BINARY_DIR}/docs/html/doxygen/html
                  )

