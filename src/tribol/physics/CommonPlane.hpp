// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TRIBOL_PHYSICS_COMMONPLANE_HPP_
#define SRC_TRIBOL_PHYSICS_COMMONPLANE_HPP_

#include "Physics.hpp"
#include "tribol/enforcement/PairPenalty.hpp"
#include "tribol/mesh/MeshData.hpp"

namespace tribol {
/*!
 *
 * \brief computes penalty stiffness for Common Plane + Penalty
 *
 * \param [in] K1/t1 contact spring stiffness for face 1 (bulk_modulus/element_thickness for face 1)
 * \param [in] K2/t2 contact spring stiffness for face 2 (bulk_modulus/element_thickness for face 2)
 *
 * \return face-pair based, element-wise penalty stiffness per area
 *
 *
 * \pre Bulk modulus and element thickness arrays are registered by host code
 *
 */
TRIBOL_HOST_DEVICE inline RealT ComputePenaltyStiffnessPerArea( const RealT K1_over_t1, const RealT K2_over_t2 )
{
  // compute face-pair specific penalty stiffness per unit area.
  // Note: This assumes that each face has a spring stiffness
  // equal to that side's material Bulk modulus, K, over the
  // thickness of the volume element to which that face belongs,
  // times the overlap area. That is, K1_over_t1 * A and K2_over_t2 * A. We
  // then assume the two springs are in series and compute an
  // equivalent spring stiffness as,
  // k_eq = A*(K1_over_t1)*(K2_over_t2) / ((K1_over_t1)+(K2_over_t2).
  // Note, the host code registers each face's (K/t) as a penalty scale.
  //
  // UNITS: we multiply k_eq above by the overlap area A, to get a
  // stiffness per unit area. This will make the force calculations
  // commensurate with the previous calculations using only the
  // constant registered penalty scale.

  return K1_over_t1 * K2_over_t2 / ( K1_over_t1 + K2_over_t2 );

}  // end ComputePenaltyStiffnessPerArea

namespace detail {

/**
 * @brief Compute the series kinematic penalty stiffness for one legacy Common Plane pair.
 * @param mesh1 First surface mesh view.
 * @param mesh2 Second surface mesh view.
 * @param pen_options Penalty enforcement options selecting KINEMATIC_CONSTANT or KINEMATIC_ELEMENT.
 * @param index1 Element index on mesh1.
 * @param index2 Element index on mesh2.
 * @return The stiffness per unit overlap measure, or an invalid result with zero stiffness for invalid element data.
 */
TRIBOL_HOST_DEVICE inline PairPenaltyStiffness computeCommonPlanePenaltyStiffnessPerArea(
    const MeshData::Viewer& mesh1, const MeshData::Viewer& mesh2, const PenaltyEnforcementOptions& pen_options,
    IndexT index1, IndexT index2 )
{
  const auto& data1 = mesh1.getElementData();
  const auto& data2 = mesh2.getElementData();
  switch ( pen_options.kinematic_calculation ) {
    case KINEMATIC_CONSTANT:
      return { ComputePenaltyStiffnessPerArea( data1.m_penalty_scale * data1.m_penalty_stiffness,
                                               data2.m_penalty_scale * data2.m_penalty_stiffness ),
               true };
    case KINEMATIC_ELEMENT:
      return SeriesElementPairPenalty::computeStiffness( data1, data2, index1, index2 );
    default:
      return { 0.0, true };
  }
}

}  // namespace detail

/*!
 *
 * \brief routine to apply interface physics in the direction normal to the interface
 *
 * \param [in] cs pointer to the coupling scheme
 *
 * \return 0 if no error
 *
 */
template <>
int ApplyNormal<COMMON_PLANE, PENALTY>( CouplingScheme* cs );

/*!
 *
 * \brief routine to apply interface physics in the direction tangential to the interface
 *
 * \param [in] cs pointer to the coupling scheme
 *
 * \return 0 if no error
 *
 */
template <>
int ApplyTangential<COMMON_PLANE, PENALTY, VISCOUS_TANGENTIAL>( CouplingScheme* cs );

}  // end namespace tribol

#endif /* SRC_TRIBOL_PHYSICS_COMMONPLANE_HPP_ */
