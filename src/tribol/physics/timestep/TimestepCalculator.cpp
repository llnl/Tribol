// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "tribol/physics/timestep/TimestepCalculator.hpp"
#include "tribol/mesh/CouplingScheme.hpp"

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

namespace tribol::detail {

TimestepSettings makeTimestepSettings( CouplingScheme& scheme )
{
  const auto& params = scheme.getParameters();
  TimestepSettings settings;
  settings.active_criteria = params.timestep_criteria;
  settings.penetration_fraction = params.timestep_pen_frac;
  settings.explicit_integrator_stability_factor = params.explicit_integrator_stability_factor;
#ifdef BUILD_REDECOMP
  if ( scheme.hasMfemData() ) {
    // Include parent ranks that own no contact elements after redistribution.
    const auto& mesh_data = *scheme.getMfemMeshData();
    settings.communicator = mesh_data.GetParentCoords().ParFESpace()->GetComm();
    settings.use_mpi = true;
    return settings;
  }
#endif
#ifdef TRIBOL_USE_MPI
  int mpi_initialized = 0;
  MPI_Initialized( &mpi_initialized );
  settings.communicator = scheme.getProblemComm();
  settings.use_mpi = mpi_initialized != 0 && settings.communicator != MPI_COMM_NULL;
#endif
  return settings;
}

}  // namespace tribol::detail
