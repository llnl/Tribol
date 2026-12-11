.. # Copyright (c) Lawrence Livermore National Security, LLC and
.. # other Tribol Project Developers. See the top-level LICENSE file for details.
.. #
.. # SPDX-License-Identifier: (MIT)

#############
Release Guide
#############

Use this checklist to prepare and publish a Tribol release. This guide is a simplified version of the
`Axom release guide <https://axom.readthedocs.io/en/develop/docs/sphinx/dev_guide/release.html>`_, adapted for Tribol.
Let's assume the next release is version 0.3.0.

#. Create a release candidate branch. Name the branch after the
   release candidate, such as ``v0.3.0-rc``.
#. On the release candidate branch, update the Tribol version number and release
   notes, then open a pull request. In ``RELEASE-NOTES.md``, change the
   ``Unreleased`` section to ``Version 0.3.0`` and add a new ``Unreleased``
   section above it for future changes.
#. Create a pull request, setting the target branch to ``main``. Merge the pull request once it is approved.
#. Create the GitHub release from ``main`` and create the corresponding release
   tag.
#. Open a second pull request that merges ``main`` back into ``develop``.
