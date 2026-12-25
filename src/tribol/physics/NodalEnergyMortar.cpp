// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "tribol/physics/NodalEnergyMortar.hpp"

#if defined( TRIBOL_USE_ENZYME ) && defined( BUILD_REDECOMP )
namespace tribol {

ContactFormulationResult NodalPenaltyEnforcement::computeGaps( detail::EnergyMortarNodalQuantities& quantities ) const
{
  // The weighted gaps are no longer needed after normalization. Only open nodes lose their Jacobian rows.
  auto normalized_gap = std::move( quantities.weighted_gap.values );
  const auto& areas = quantities.tributary_area.values;
  int invalid = !normalized_gap.compatible( areas );
  MPI_Allreduce( MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, normalized_gap.comm() );
  if ( invalid ) {
    SLIC_ERROR( "Weighted gaps and tributary areas must have matching partitions and memory spaces." );
    return {};
  }
  const auto area = areas.read();
  auto gap = normalized_gap.readWrite();
  const bool use_device = normalized_gap.memorySpace() != MemorySpace::Host;
  mfem::Array<int> open_nodes( normalized_gap.localSize() );
  auto* rows = open_nodes.Write( use_device );
  mfem::forall_switch( use_device, normalized_gap.localSize(), [=] TRIBOL_HOST_DEVICE( int node ) {
    const bool open = gap[node] > 0.0;
    rows[node] = open ? node : -1;
    gap[node] = open || area[node] == 0.0 ? 0.0 : gap[node] / area[node];
  } );

  // MFEM eliminates rows on the host. Keep the open indices in ascending local order.
  auto* host_rows = open_nodes.HostReadWrite();
  int count = 0;
  for ( int node = 0; node < open_nodes.Size(); ++node ) {
    if ( host_rows[node] >= 0 ) {
      host_rows[count++] = host_rows[node];
    }
  }
  open_nodes.SetSize( count );
  quantities.weighted_gap.jacobian.eliminateRows( open_nodes );
  ContactFormulationResult result;
  result.gap = std::move( normalized_gap );
  result.weighted_gap_jacobian = std::move( quantities.weighted_gap.jacobian );
  return result;
}

ContactFormulationResult NodalLagrangeMultiplierEnforcement::computeGaps(
    detail::EnergyMortarNodalQuantities& quantities ) const
{
  ContactFormulationResult result;
  result.gap = std::move( quantities.weighted_gap.values );
  result.weighted_gap_jacobian = std::move( quantities.weighted_gap.jacobian );
  return result;
}

}  // namespace tribol
#endif
