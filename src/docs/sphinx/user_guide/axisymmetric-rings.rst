.. # Copyright (c) Lawrence Livermore National Security, LLC and
.. # other Tribol Project Developers. See the top-level LICENSE file for details.
.. #
.. # SPDX-License-Identifier: (MIT)

Contact between two concentric rings
####################################

The `MFEM example <../../doxygen/html/mfem_axisymmetric_rings_8cpp-example.html>`_ computes the outward radial force on
the outer ring and the Common Plane contact CFL vote at a fixed penetration. It evaluates the same configuration
twice to show how to register equivalent physical and meridional trace coefficients.

Build and run
=============

Configure Tribol with MPI, MFEM, Redecomp and examples enabled. The example requests the residual without a
Jacobian and runs on the CPU. From the build directory, run

.. code-block:: console

   $ cmake --build . --target mfem_axisymmetric_rings_ex
   $ mpirun -np 2 examples/mfem_axisymmetric_rings_ex
   MeridionalSurface  radial force = 12.535  contact CFL vote = 0.057759
   PhysicalSurface  radial force = 12.535  contact CFL vote = 0.057759

The program returns a nonzero exit code if an update fails or either result differs from the analytical value.
You can also :download:`download the C++ source <../../../examples/mfem_axisymmetric_rings.cpp>`.

Geometry and contact force
==========================

Both rings span the axial interval :math:`0 \le z \le 1`. The inner ring spans radii 1 to 2 and the outer ring
spans radii 1.99 to 2.99. Revolving their rectangular cross-sections through :math:`2\pi` gives two cylinders with
a radial interference of 0.01. The coordinates are ordered :math:`(z,r)`, so the radial component is
``RadialComponent::Y``. The two contact boundaries have two and three edges, respectively.

Common Plane integrates at the paired radius :math:`r_q=(2+1.99)/2=1.995`. The two mesh penalties of 200 combine
in series to give a normal penalty stiffness of 100. Multiplying by the penetration gives a pressure of 1.
The sum of outward radial force components on the outer ring is therefore :math:`1 \times 2\pi r_q \times 1`.
This scalar sum measures the load that expands the ring. The Cartesian force vectors around the circumference
cancel by symmetry.

Registering the trace coefficients
===================================

Call ``setAxisymmetricIntegration()`` before ``registerMfemContactCfl()``. Supply one entry per local parent boundary
element in MFEM order and use the same convention on every MPI rank. Call ``updateMfemParallelDecomposition()``
after each registration so the contact meshes receive the new values before ``update()``.

For these linear rectangular elements, the Cartesian trace bound with exactly integrated mass is
:math:`4/(\rho h)`, where density :math:`\rho` and radial thickness :math:`h` are both 1. The axisymmetric mass
includes the factor :math:`2\pi r`. Replacing :math:`r` by the smallest radius in each ring gives a conservative
meridional bound :math:`C_i=4/(\rho h\,2\pi r_{\min,i})`. The two minimum radii are 1 and 1.99.

* With ``MeridionalSurface``, supply :math:`C_i`. Tribol applies :math:`2\pi r_q` at each active quadrature point.
* With ``PhysicalSurface``, supply :math:`2\pi r_q C_i`. This conversion uses a single radius because the integration
  surface here is cylindrical. For varying radii, the supplied bound must cover the full integration surface.

Both conventions give :math:`\Delta t=2/\sqrt{100\,(2\pi r_q)(C_1+C_2)}`. The example sets both local bulk
frequencies to zero to isolate the contact contribution. A simulation must also account for the bulk response and
any other timestep limits. See the
`trace coefficient definition and CFL formula
<../../doxygen/html/structtribol_1_1ContactCflElement.html#contact_cfl_trace_coefficient>`_.
