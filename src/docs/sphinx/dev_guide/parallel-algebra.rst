.. # Copyright (c) Lawrence Livermore National Security, LLC and
.. # other Tribol Project Developers. See the top-level LICENSE file for details.
.. #
.. # SPDX-License-Identifier: (MIT)

################
Parallel Algebra
################

``shared::ParVector`` and ``shared::ParSparseMat`` (defined in ``src/shared/math/ParVector.hpp`` and
``src/shared/math/ParSparseMat.hpp``) wrap MFEM's ``mfem::HypreParVector`` and ``mfem::HypreParMatrix`` for parallel
linear algebra across Tribol, Redecomp, and the MFEM contact interface.

This guide explains what these classes do, what kinds of bugs they are designed to help prevent, and how Tribol and
Redecomp use them. For full method lists and signatures, see the Doxygen API reference. For mesh and degree-of-freedom
(DOF) terminology, see :doc:`../user_guide/contact-formulation-glossary`.


Purpose and design
==================

Tribol and Redecomp need to build and combine distributed vectors and sparse matrices in programs where the host
application and Tribol may use different memory spaces (for example, a GPU solver calling CPU contact assembly, or a
unified CPU/GPU memory workflow). ``ParVector`` and ``ParSparseMat`` wrap MFEM and HYPRE objects behind a consistent
interface designed around five goals:

- **Explicit memory spaces without hidden copies.**
  Each vector, matrix, and view records one ``shared::MemorySpace``: ``Host`` (CPU), ``Device`` (GPU), or ``Unified``
  (shared CPU/GPU memory). Operations check that their inputs live in the same memory space and have matching MPI
  communicators and partitions. Data moves between memory spaces only when requested explicitly with ``cloneTo(space)``
  or ``inMemorySpace(space)``, which helps prevent unexpected CPU/GPU copies and wrong-space pointer accesses.

- **Scoped HYPRE settings per operation.**
  HYPRE stores its active memory location and execution policy globally for the process. Every ``ParVector`` and
  ``ParSparseMat`` constructor, math operation, and destructor temporarily sets HYPRE to match the object's memory
  space and restores the caller's previous settings on return. This allows Tribol to work in its chosen memory space
  without changing the host application's HYPRE configuration.

- **Self-contained memory ownership.**
  Each owning ``ParVector`` and ``ParSparseMat`` manages its MFEM wrapper, underlying HYPRE object, data and
  compressed sparse row (CSR) arrays, and copies of its row and column partition arrays (which record which rows and
  columns belong to each MPI rank). Moving transfers ownership, and destruction deletes the HYPRE data under its
  matching memory space through a custom deleter (``HypreVectorHandle`` and ``HypreMatrixHandle``). Centralizing this
  lifecycle is intended to help avoid memory leaks, double frees, and dangling partition pointers.

- **Compact math syntax for contact assembly.**
  Contact formulations and mesh transfers frequently combine matrices and vectors (for example,
  ``transpose(J_g) * w_g + transpose(J_a) * w_a`` or ``transpose(R) * M * P``). Operator overloads let physics and
  transfer code express these formulas directly while handling temporary lifetimes and HYPRE settings internally.

- **Early checks on invalid inputs.**
  When an operation receives incompatible memory spaces, mismatched partitions, an empty moved-from object, or invalid
  CSR arrays, it reports a SLIC error (and throws ``std::invalid_argument`` if SLIC is configured not to abort on
  errors) rather than continuing with invalid state.


Owners, views, and MFEM handles
===============================

Each class comes with an owning type and lightweight non-owning views:

.. list-table::
   :header-rows: 1
   :widths: 28 24 48

   * - Type
     - Ownership
     - Typical use
   * - ``ParVector``
     - Owns its data (copying makes an independent copy; moving transfers ownership)
     - Local variables, class members, and returned vector results.
   * - ``ParSparseMat``
     - Owns its data (move-only; call ``cloneTo()`` to copy)
     - Assembled matrices, transfer operators, and returned matrix results.
   * - ``ConstParVectorView`` / ``ConstParSparseMatView``
     - Non-owning read-only reference
     - Function parameters and read-only getters (such as ``getMfemContactResidual()``).
   * - ``ParVectorView`` / ``ParSparseMatView``
     - Non-owning writable reference
     - Updating an existing vector or matrix in place (such as ``getMfemContactMultiplier()``).
   * - ``HypreVectorHandle`` / ``HypreMatrixHandle``
     - ``std::unique_ptr`` with a custom deleter that sets HYPRE's memory space before deleting
     - Returning an owned ``mfem::HypreParVector`` or ``mfem::HypreParMatrix`` back to MFEM callers.

``ParSparseMat`` disables copy construction and copy assignment to prevent accidental deep copies of large sparse
matrices. Pass ``ConstParSparseMatView`` when you only need to read a matrix, and call ``cloneTo()`` when you want to
make an explicit copy.

Views are cheap to copy and can be reassigned to point to a different vector or matrix. You can pass a named
``ParVector`` or ``ParSparseMat`` wherever a view is expected, while passing a temporary object is blocked at compile
time so you cannot accidentally hold a view to data that is about to be destroyed.

Views never keep their underlying object alive. Finish using a view before the owning object is destroyed, moved from,
exported, or replaced. In particular, views returned by getters in ``mfem_tribol.hpp`` remain valid only until the
next ``tribol::update()``, formulation replacement, or coupling-scheme destruction.

Converting between Tribol and MFEM
----------------------------------

- **Wrap an existing MFEM object without copying:** construct ``ConstParVectorView(vec)``, ``ParVectorView(vec)``,
  ``ConstParSparseMatView(mat)``, or ``ParSparseMatView(mat)``. The view detects where the MFEM object already lives
  without moving its data.
- **Borrow an assembled HYPRE IJ matrix:** all ranks call ``auto wrapper = shared::borrowIJMatrix(ij);`` and
  construct ``ConstParSparseMatView(*wrapper)`` or ``ParSparseMatView(*wrapper)``. Import computes the global
  stored-entry count once. Destroy the views and wrapper before destroying the IJ matrix or changing its structure.
  Import again after reassembly changes the sparsity pattern.
- **Build an owned matrix from CSR data or a local sparse block:** call ``ParSparseMat::fromCSR(...)`` with host CSR
  arrays or ``ParSparseMat::fromLocalBlock(...)`` to take ownership of a local ``mfem::SparseMatrix``. Both give the
  new matrix full ownership of its arrays and copies of its partition arrays.
- **Take ownership of an existing MFEM object:** ``ParVector(std::unique_ptr<mfem::HypreParVector>)`` and
  ``ParSparseMat(std::unique_ptr<mfem::HypreParMatrix>)`` take ownership only if the MFEM object already owns its
  HYPRE handle and data arrays.
- **Hand data back to MFEM:**

  - ``copyToMfem()`` returns an independent copy in the caller's active HYPRE memory space, leaving the Tribol object
    unchanged.
  - ``std::move(x).intoMfem()`` or ``std::move(x).intoMfem(destination)`` moves ownership out into a
    ``HypreVectorHandle`` or ``HypreMatrixHandle``, making a copy only when ``destination`` differs from
    ``x.memorySpace()``. Afterward, ``x`` is empty and can be reassigned, destroyed, or exported again (returning null).
  - For rank-local MFEM vectors and grid functions, ``ParVector`` provides ``addTo()``, ``copyTo()``, ``copyLocal()``,
    ``copyFrom()``, ``setFromTrueDofs()``, and ``applyLocalOperator()``.

.. note::
   Once a vector or matrix leaves Tribol via ``intoMfem()`` or ``copyToMfem()``, its custom deleter still destroys it
   safely, but calling raw MFEM or HYPRE methods on it requires the caller to have the matching HYPRE memory space
   active.


Memory spaces and reading entries
=================================

How ``MemorySpace`` maps to HYPRE
---------------------------------

Before constructing or borrowing a ``Device`` or ``Unified`` vector or matrix, configure MFEM with the matching CUDA
or HIP backend on every participating rank. Host algebra works with either a CPU or GPU backend. Call
``mfem::Hypre::Init()`` after initializing MPI and selecting the MFEM backend so HYPRE uses the application's
memory and execution policy.

- **CPU-only HYPRE builds:** all HYPRE data lives in host memory and maps to ``MemorySpace::Host``. Asking for
  ``Device`` or ``Unified`` fails with an error.
- **GPU HYPRE builds without unified memory:** CPU memory maps to ``MemorySpace::Host`` and GPU memory maps to
  ``MemorySpace::Device``.
- **GPU HYPRE builds with ``HYPRE_USING_UNIFIED_MEMORY``:** HYPRE allocates shared CPU/GPU memory, which maps to
  ``MemorySpace::Unified``. Operations on ``Unified`` vectors and matrices run on the GPU by default. Because CPU and
  GPU share the same allocation, CPU code can read or write the entries directly once any in-progress GPU work has
  finished.

Moving data explicitly: ``cloneTo()`` vs. ``inMemorySpace()``
-------------------------------------------------------------

- ``x.cloneTo(space)`` **always** creates a brand-new independent copy in ``space``, even when ``x`` is already in
  ``space``.
- ``shared::inMemorySpace(matrix, space)`` returns a small helper object (``shared::ParSparseMatInSpace``) that avoids
  copying when ``matrix`` is already in ``space`` and holds a temporary copy in ``space`` otherwise. This is handy
  when working with an external matrix such as ``fes.Dof_TrueDof_Matrix()`` whose location depends on how the host
  application configured MFEM.

.. code-block:: cpp

   // Reuse P directly if it is already in target_space; otherwise keep a scoped copy in target_space.
   const auto P = shared::inMemorySpace( *fes.Dof_TrueDof_Matrix(), target_space );
   shared::ParSparseMat assembled = transpose( P.view() ) * local_mat * P.view();

Accessing local vector entries and reductions
---------------------------------------------

``ParVector`` lets you access this MPI rank's entries in ``memorySpace()`` through ``shared::Array1DView`` without
copying data between CPU and GPU. This is typically used to pass the vector's entries into a GPU kernel, a RAJA loop,
or a host loop:

- ``read()``: read-only access to the current entries.
- ``write()``: write-only access when you plan to overwrite every entry (old values may be discarded).
- ``readWrite()``: read-write access when updating existing entries in place.

Finish all loops or kernels using an ``Array1DView`` before calling another method on the vector or releasing it. To
inspect ``Device`` entries on the CPU, copy the vector to host first and keep the copy alive while reading:

.. code-block:: cpp

   auto host_copy = device_vec.cloneTo( shared::MemorySpace::Host );
   auto entries = host_copy.read();

Size and reduction methods say in their names whether they look only at this MPI rank or combine results across all
ranks:

- **This rank only (no MPI communication):** ``localSize()``, ``localMax()``, ``localMin()``, ``localNormL2()`` on
  ``ParVector``; ``localHeight()``, ``localWidth()`` on ``ParSparseMat``. If a rank owns zero entries,
  ``localMin()`` returns ``+infinity`` and ``localMax()`` returns ``-infinity``.
- **All ranks combined (MPI collective):** ``globalMax()``, ``globalMin()``, ``globalNormL2()``, ``globalSum()``, and
  ``dot()`` on ``ParVector``.
- ``globalNonzeros()`` reads the matrix's cached global stored-entry count locally. An external matrix producer must
  initialize the count after assembly. Ordinary MFEM view construction and repeated queries perform no reduction.


Math expressions and when they run
==================================

``ParVector`` and ``ParSparseMat`` support standard math operators. Common multi-step formulas are combined
automatically so Tribol does not allocate extra intermediate vectors or matrices.

.. list-table::
   :header-rows: 1
   :widths: 38 16 46

   * - Expression
     - When it runs
     - What happens
   * - ``a * x`` (for a named vector or view)
     - Combined on use
     - Waits to combine into ``y += a * x``, ``y -= a * x``, or ``a * x + b * y`` in one pass.
   * - ``A * x``, ``transpose(A) * x``, ``A * x + b * y``
     - Combined on use
     - Combines into a single HYPRE matrix-vector multiply on assignment or ``y += ...``.
   * - ``transpose(P) * A * P``, ``transpose(R) * A * P``
     - Combined on use
     - Calls HYPRE's triple-product routine (RAP) directly instead of building separate transpose matrices.
   * - ``diag(d) * A``, ``A * diag(d)``, ``diag(d) * A * diag(e)``
     - Combined on use
     - Scales rows and/or columns without creating a diagonal matrix; ``A *= diag(d)`` scales in place.
   * - ``A + B``, ``A - B``, ``A * B``, ``A * a``, ``A.transpose()``
     - Immediately
     - Computes and returns a new ``ParSparseMat``.
   * - ``rowSums(A)``, ``diagonal(A)``
     - Immediately
     - Computes and returns a new ``ParVector``.
   * - ``x + y``, ``x - y``, ``x * a``, ``-x``, ``x / a``
     - Immediately
     - Computes and returns a new ``ParVector`` (reusing storage when an input is a temporary ``ParVector``).

.. warning::
   Combined expressions (such as ``auto p = A * x;``) only store references to their inputs until they are evaluated.
   Do not modify or destroy an input while an unevaluated expression still refers to it:

   .. code-block:: cpp

      // Bad: A += B replaces A's matrix before product is evaluated.
      auto product = A * x;
      A += B;
      shared::ParVector y = product;  // Refers to a deleted matrix!

      // Good: store the result in a ParVector first.
      shared::ParVector y = A * x;
      A += B;

   Assign to ``ParVector`` / ``ParSparseMat`` or call ``.eval()`` before modifying any input.


How Tribol and Redecomp use parallel algebra
============================================

Redecomp matrix transfer (``redecomp::MatrixTransfer``)
-------------------------------------------------------

``redecomp::MatrixTransfer`` sends element matrices from the redistributed contact mesh (``RedecompMesh``) back to the
parent ``mfem::ParMesh`` ranks and builds a **host** ``shared::ParSparseMat`` on the parent local DOFs using
``ParSparseMat::fromCSR()``. This keeps ``MatrixTransfer`` focused on MPI communication and DOF mapping, leaving
true-DOF assembly and GPU memory movement to ``ParSparseMat``.

A caller that wants a true-DOF matrix composes the transferred matrix with MFEM's prolongation operator:

.. code-block:: cpp

   redecomp::MatrixTransfer matrix_xfer{ par_fes, par_fes, redecomp_fes, redecomp_fes };
   shared::ParSparseMat local_mat = matrix_xfer.TransferToParallel( elem_idx, elem_idx, elem_mats );

   const auto P = shared::inMemorySpace( *par_fes.Dof_TrueDof_Matrix(), shared::MemorySpace::Host );
   auto true_dof_mat = ( transpose( P.view() ) * local_mat * P.view() ).intoMfem( shared::MemorySpace::Host );

Tribol MFEM assembly (``MfemData``, ``MfemVectorAssembler``, ``MfemMatrixAssembler``)
-------------------------------------------------------------------------------------

During contact assembly, ``MfemJacobianData`` gets host local-DOF matrices from ``MatrixTransfer``, copies them to the
coupling scheme's target ``MemorySpace`` with ``cloneTo()`` if needed, and projects them through the submesh,
low-order refined (LOR), and ``Dof_TrueDof_Matrix()`` transfer matrices using ``transpose(R) * M * P``.
``MfemVectorAssembler`` maps transferred local vectors to true DOFs using
``transpose(prolongation.view()) * shared::localEntries(local)``.

Contact physics (``NodalEnergyMortar``)
---------------------------------------

Physics formulations such as ``NodalEnergyMortar`` mix local nodal loops with parallel matrix math:

1. Check that the input vectors have matching layouts and memory spaces on every rank.
2. Compute nodal energy and derivatives over local entries using ``read()`` and ``write()``.
3. Combine nodal weights and Jacobians into the true-DOF residual and Hessian with chain-rule expressions:

   .. code-block:: cpp

      auto residual =
          transpose( weighted_gap_jacobian ) * gap_weights + transpose( tributary_area_jacobian ) * area_weights;

      shared::ParSparseMat pressure_jacobian = diag( d2energy_dweighted_gap2 ) * weighted_gap_jacobian;
      jacobian += transpose( weighted_gap_jacobian ) * pressure_jacobian;

Public MFEM contact interface (``mfem_tribol.hpp``)
---------------------------------------------------

Applications using ``ContactFormulation`` get non-owning views from ``mfem_tribol.hpp`` and decide whether to use them
directly or copy them into their own MFEM objects:

.. code-block:: cpp

   // Supply Lagrange multiplier values before calling tribol::update().
   tribol::getMfemContactMultiplier( cs_id ).copyFrom( local_multiplier_values );

   tribol::update( cycle, time, dt );

   // Use outputs without copying (valid until the next update() or scheme destruction).
   shared::ConstParVectorView residual = tribol::getMfemContactResidual( cs_id );
   residual.addTo( host_residual_vec, 1.0 );

   if ( auto df_dx = tribol::getMfemDfDx( cs_id ) ) {
     // Keep an independent copy in the application's active HYPRE memory space.
     shared::HypreMatrixHandle mfem_df_dx = df_dx->copyToMfem();
     // ...
   }


Important rules to keep in mind
===============================

- **Do not run operations from multiple CPU threads at once.**
  Because HYPRE's memory and execution settings are shared across the entire program, concurrent ``ParVector`` or
  ``ParSparseMat`` calls from different CPU threads can interfere with each other's HYPRE settings.
- **All MPI ranks must agree before calling collective operations.**
  Global operations (``globalSum()``, ``globalNormL2()``, ``globalMax()``, ``globalMin()``, ``dot()``,
  ``ParSparseMat::fromCSR()``, and matrix-matrix products) require every rank in the MPI communicator to participate.
  If one rank skips a call after seeing a local error while other ranks enter it, MPI will hang. When ranks might
  disagree, check validity across ranks first (for example with ``MPI_Allreduce``).
- **Destroy all vectors and matrices before shutting down HYPRE and MPI.**
  Every ``ParVector``, ``ParSparseMat``, ``HypreVectorHandle``, and ``HypreMatrixHandle`` calls HYPRE cleanup routines
  in its destructor, so make sure they go out of scope before ``HYPRE_Finalize()`` and ``MPI_Finalize()``.
