// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Prepare fixed penalty stiffnesses for evaluating and differentiating element pairs.
 */
#ifndef SRC_TRIBOL_ENFORCEMENT_PAIRPENALTY_HPP_
#define SRC_TRIBOL_ENFORCEMENT_PAIRPENALTY_HPP_

#include <initializer_list>
#include <optional>

#include "tribol/config.hpp"
#include "tribol/common/ArrayTypes.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/common/Reductions.hpp"
#include "tribol/enforcement/PenaltyStiffness.hpp"
#include "tribol/mesh/InterfacePairs.hpp"
#include "tribol/mesh/MeshData.hpp"

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

namespace tribol {

/** @brief Use one effective penalty stiffness for all element pairs. */
class ConstantPairPenalty {
 public:
  /**
   * @brief Accept an already combined stiffness directly when configuring a formulation.
   * @param stiffness Already combined stiffness per unit overlap measure.
   */
  ConstantPairPenalty( RealT stiffness ) : stiffness_( stiffness ) {}

  /**
   * @brief Scale and combine two mesh penalties.
   * @tparam Combination Rule for combining two stiffnesses.
   * @param stiffness1 Registered stiffness on mesh1.
   * @param stiffness2 Registered stiffness on mesh2.
   * @param combine Configured stiffness combination rule.
   * @param scale1 Penalty scale on mesh1.
   * @param scale2 Penalty scale on mesh2.
   * @return Constant penalty with the combined stiffness.
   * @note Reports a SLIC error for a nonpositive or nonfinite scaled or combined stiffness.
   */
  template <typename Combination>
  static ConstantPairPenalty fromMeshStiffnesses( RealT stiffness1, RealT stiffness2, Combination combine,
                                                  RealT scale1 = 1.0, RealT scale2 = 1.0 )
  {
    const auto scaled1 = detail::checkedPenaltyStiffness( stiffness1 * scale1 );
    const auto scaled2 = detail::checkedPenaltyStiffness( stiffness2 * scale2 );
    return { detail::checkedPenaltyStiffness( combine.computeEffectiveStiffness( scaled1, scaled2 ) ) };
  }

  /**
   * @brief Supply the fixed stiffness for a pair evaluation.
   * @tparam Exec Pair evaluation execution mode.
   * @param pairs Unused pair list.
   * @param mesh1 Unused first mesh.
   * @param mesh2 Unused second mesh.
   * @return A constant penalty for any input, with no per-pair allocation.
   */
  template <ExecutionMode Exec>
  std::optional<ConstantPairPenalty> prepare( const ArrayT<InterfacePair>& TRIBOL_UNUSED_PARAM( pairs ),
                                              const MeshData::Viewer& TRIBOL_UNUSED_PARAM( mesh1 ),
                                              const MeshData::Viewer& TRIBOL_UNUSED_PARAM( mesh2 ) ) const
  {
    return *this;
  }

  /** @brief Return a device-copyable reader of the prepared penalty. @return A copy of the constant penalty. */
  ConstantPairPenalty view() const { return *this; }

  /** @brief Read the constant stiffness. @param pair_index Unused pair index. @return The fixed stiffness. */
  TRIBOL_HOST_DEVICE RealT operator[]( IndexT TRIBOL_UNUSED_PARAM( pair_index ) ) const { return stiffness_; }

 private:
  RealT stiffness_;  ///< Fixed effective stiffness per unit overlap measure.
};

/** @brief Result of calculating the penalty stiffness for one element pair. */
struct PairPenaltyStiffness {
  RealT stiffness{ 0.0 };  ///< Stiffness per unit overlap measure, or zero on failure.
  bool valid{ false };     ///< Whether the inputs and calculated stiffness can be used.
};

/** @brief Use the registered moduli, thicknesses, and scales to combine each pair's element springs in series. */
class SeriesElementPairPenalty {
 public:
  /**
   * @brief Combine the two element penalties by adding their compliances (inverse stiffnesses).
   * @param data1 Penalty fields on mesh1.
   * @param data2 Penalty fields on mesh2.
   * @param index1 Element index on mesh1.
   * @param index2 Element index on mesh2.
   * @return Positive finite series stiffness on success; otherwise an invalid result with zero stiffness.
   */
  TRIBOL_HOST_DEVICE static PairPenaltyStiffness computeStiffness( const MeshElemData& data1, const MeshElemData& data2,
                                                                   IndexT index1, IndexT index2 )
  {
    if ( index1 < 0 || index2 < 0 || index1 >= data1.m_thickness.size() || index1 >= data1.m_mat_mod.size() ||
         index2 >= data2.m_thickness.size() || index2 >= data2.m_mat_mod.size() ) {
      return {};
    }
    const RealT t1 = data1.m_thickness[index1];
    const RealT t2 = data2.m_thickness[index2];
    const RealT mod1 = data1.m_mat_mod[index1];
    const RealT mod2 = data2.m_mat_mod[index2];
    using detail::isValidPenaltyStiffness;
    if ( !isValidPenaltyStiffness( t1 ) || !isValidPenaltyStiffness( t2 ) || !isValidPenaltyStiffness( mod1 ) ||
         !isValidPenaltyStiffness( mod2 ) || !isValidPenaltyStiffness( data1.m_penalty_scale ) ||
         !isValidPenaltyStiffness( data2.m_penalty_scale ) ) {
      return {};
    }
    const RealT scaled_mod1 = data1.m_penalty_scale * mod1;
    const RealT scaled_mod2 = data2.m_penalty_scale * mod2;
    if ( !isValidPenaltyStiffness( scaled_mod1 ) || !isValidPenaltyStiffness( scaled_mod2 ) ) {
      return {};
    }
    const RealT compliance = t1 / scaled_mod1 + t2 / scaled_mod2;
    if ( !isValidPenaltyStiffness( compliance ) ) {
      return {};
    }
    const RealT stiffness = 1.0 / compliance;
    return isValidPenaltyStiffness( stiffness ) ? PairPenaltyStiffness{ stiffness, true } : PairPenaltyStiffness{};
  }

  /**
   * @brief Configure how ranks agree on invalid data before pair evaluation or assembly.
   * @param comm Communicator for the contact calculation, which must outlive this penalty. A null communicator
   * checks the local meshes and pairs only.
   */
  explicit SeriesElementPairPenalty( CommT comm ) : comm_( comm ) {}

  /**
   * @brief Calculate the fixed stiffness for each pair from the current mesh fields.
   * @tparam Exec Execution mode for mesh field validation and stiffness calculation.
   * @param pairs Refined pairs in execution-accessible memory.
   * @param mesh1 Current first mesh and its penalty fields.
   * @param mesh2 Current second mesh and its penalty fields.
   * @return Owned stiffnesses in pair order, or an empty optional after reporting invalid data on any rank.
   */
  template <ExecutionMode Exec>
  std::optional<ArrayT<RealT>> prepare( const ArrayT<InterfacePair>& pairs, const MeshData::Viewer& mesh1,
                                        const MeshData::Viewer& mesh2 ) const
  {
    ReduceMax<Exec, int> invalid_fields( 0 );
    bool missing_fields = false;
    for ( const auto* mesh : { &mesh1, &mesh2 } ) {
      const auto num_elements = mesh->numberOfElements();
      if ( num_elements == 0 ) {
        continue;
      }
      const auto& data = mesh->getElementData();
      const auto modulus = data.m_mat_mod;
      const auto thickness = data.m_thickness;
      if ( modulus.size() != num_elements || thickness.size() != num_elements ||
           !detail::isValidPenaltyStiffness( data.m_penalty_scale ) ) {
        missing_fields = true;
        break;
      }
      forAllExec<Exec>( num_elements, [=] TRIBOL_HOST_DEVICE( IndexT element ) {
        if ( !detail::isValidPenaltyStiffness( modulus[element] ) ||
             !detail::isValidPenaltyStiffness( thickness[element] ) ) {
          invalid_fields.max( 1 );
        }
      } );
    }

    int invalid = missing_fields || invalid_fields.get() != 0;
    ArrayT<RealT> stiffness( axom::ArrayOptions::Uninitialized{}, pairs.size(), pairs.size(), pairs.getAllocatorID() );
    if ( !invalid ) {
      const auto data1 = mesh1.getElementData();
      const auto data2 = mesh2.getElementData();
      const auto pair_view = pairs.view();
      const auto stiffness_view = stiffness.view();
      ReduceMax<Exec, int> invalid_pair( 0 );
      forAllExec<Exec>( pairs.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
        const auto& pair = pair_view[pair_index];
        const auto penalty = computeStiffness( data1, data2, pair.element_id1_, pair.element_id2_ );
        stiffness_view[pair_index] = penalty.stiffness;
        if ( !penalty.valid ) {
          invalid_pair.max( 1 );
        }
      } );
      invalid = invalid_pair.get();
    }
#ifdef TRIBOL_USE_MPI
    if ( comm_ != TRIBOL_COMM_NULL ) {
      MPI_Allreduce( MPI_IN_PLACE, &invalid, 1, MPI_INT, MPI_MAX, comm_ );
    }
#endif
    if ( invalid ) {
      SLIC_ERROR_ROOT( "Element pair penalty requires positive finite modulus, thickness, scale, and stiffness." );
      return std::nullopt;
    }
    return stiffness;
  }

 private:
  [[maybe_unused]] CommT comm_;  ///< Referenced communicator used to check validity across contact ranks.
};

}  // namespace tribol
#endif  // SRC_TRIBOL_ENFORCEMENT_PAIRPENALTY_HPP_
