// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_REDECOMP_TRANSFER_MATRIXTRANSFER_HPP_
#define SRC_REDECOMP_TRANSFER_MATRIXTRANSFER_HPP_

#include <functional>

#include "mfem.hpp"

#include "axom/core.hpp"

#include "redecomp/common/TypeDefs.hpp"
#include "shared/math/ParSparseMat.hpp"

#include "redecomp/utils/MPIArray.hpp"

namespace redecomp {

class RedecompMesh;

/**
 * @brief Transfers element matrices from RedecompMesh to mfem::ParMesh
 *
 * This class transfers element-level dense matrices on a RedecompMesh to a host
 * shared::ParSparseMat on the local DOFs (ldofs) of parent
 * mfem::ParFiniteElementSpaces. Callers that need true-DOF assembly or a
 * different memory space apply the parent spaces' Dof_TrueDof_Matrix()
 * operators or cloneTo() on the returned matrix. Both square and rectangular
 * matrices are supported, necessitating test and trial finite element spaces in
 * the constructor.
 */
class MatrixTransfer {
 public:
  /**
   * @brief Construct a new Matrix Transfer object
   *
   * @param parent_test_fes Test finite element space on parent mfem::ParMesh
   * @param parent_trial_fes Trial finite element space on parent mfem::ParMesh
   * @param redecomp_test_fes Test finite element space on RedecompMesh
   * @param redecomp_trial_fes Trial finite element space on RedecompMesh
   */
  MatrixTransfer( const mfem::ParFiniteElementSpace& parent_test_fes,
                  const mfem::ParFiniteElementSpace& parent_trial_fes,
                  const mfem::FiniteElementSpace& redecomp_test_fes,
                  const mfem::FiniteElementSpace& redecomp_trial_fes );

  /**
   * @brief Transfers element RedecompMesh matrices to parent mfem::ParMesh local DOFs
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @param src_elem_mat List of element-level dense matrices from the redecomp mesh
   * @return Host parallel sparse matrix on the parent test/trial local DOFs
   */
  shared::ParSparseMat TransferToParallel( const axom::Array<int>& test_elem_idx,
                                           const axom::Array<int>& trial_elem_idx,
                                           const axom::Array<mfem::DenseMatrix>& src_elem_mat ) const;

  /**
   * @brief Transfers flattened element RedecompMesh matrices to parent mfem::ParMesh local DOFs
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @param src_elem_mat_data Flattened array of element-level dense matrix data from the redecomp mesh
   * @param src_elem_mat_offsets Offsets into src_elem_mat_data for each element
   * @return Host parallel sparse matrix on the parent test/trial local DOFs
   */
  shared::ParSparseMat TransferToParallel( const axom::Array<int>& test_elem_idx,
                                           const axom::Array<int>& trial_elem_idx,
                                           const axom::Array<RealT>& src_elem_mat_data,
                                           const axom::Array<int>& src_elem_mat_offsets ) const;

 private:
  /**
   * @brief Precomputed send/receive metadata for redecomp->parent element-matrix transfer
   *
   * MatrixTransfer communicates element Jacobian contributions from the ranks that own the redecomp elements
   * to the ranks that own the corresponding parent mfem::ParMesh elements. CommunicationData stores the per-rank
   * packing plan (what to send) and the unpacking metadata (how to interpret received buffers) so the transfer
   * kernels can focus on inserting values into the parent mfem::ParMesh sparse matrix.
   *
   * All arrays are indexed by MPI rank unless otherwise noted.
   */
  struct CommunicationData {
    MPIArray<int> send_array_ids;                       ///< Matrix entries to send to each parent rank
    axom::Array<int> send_num_mat_entries;              ///< Packed value count sent to each rank
    MPIArray<int, axom::Array<int, 2>> recv_mat_sizes;  ///< Received per-element test/trial vdof counts
    MPIArray<int> recv_test_elem_offsets;               ///< Received test-element offsets on each rank
    MPIArray<HYPRE_BigInt> recv_trial_elem_dofs;        ///< Received global trial vdofs on each rank
  };

  /**
   * @brief Communicate packed element values and build a host L-DOF parallel sparse matrix.
   * @param test_elem_idx List of element IDs on the redecomp test space.
   * @param trial_elem_idx List of element IDs on the redecomp trial space.
   * @param pack_send_values Callback that packs all element-matrix entries destined for a given parent rank.
   * @return Host parallel sparse matrix on the parent test/trial local DOFs.
   */
  shared::ParSparseMat transferToHostMatrix(
      const axom::Array<int>& test_elem_idx, const axom::Array<int>& trial_elem_idx,
      const std::function<axom::Array<RealT>( const CommunicationData&, axom::IndexType )>& pack_send_values ) const;

  /**
   * @brief Validate shared element-index inputs for redecomp transfer
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @param data_size Number of contribution entries stored alongside the element ids
   * @param data_name Description of the contribution array used in error messages
   */
  void validateTransferInputs( const axom::Array<int>& test_elem_idx, const axom::Array<int>& trial_elem_idx,
                               int data_size, const char* data_name ) const;

  /**
   * @brief Validate dense element matrices against redecomp FE-space sizes
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @param src_elem_mat Dense element matrices on the redecomp mesh
   */
  void validateDenseMatrices( const axom::Array<int>& test_elem_idx, const axom::Array<int>& trial_elem_idx,
                              const axom::Array<mfem::DenseMatrix>& src_elem_mat ) const;

  /**
   * @brief Validate flattened element matrices against redecomp FE-space sizes
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @param src_elem_mat_data Flattened dense element matrices on the redecomp mesh
   * @param src_elem_mat_offsets Offsets into the flattened element-matrix buffer
   */
  void validateFlatMatrices( const axom::Array<int>& test_elem_idx, const axom::Array<int>& trial_elem_idx,
                             const axom::Array<RealT>& src_elem_mat_data,
                             const axom::Array<int>& src_elem_mat_offsets ) const;

  /**
   * @brief Build shared send/receive metadata for the redecomp->parent transfer
   *
   * @param test_redecomp Redecomp mesh of the test space
   * @param trial_redecomp Redecomp mesh of the trial space
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @return CommunicationData Packed communication metadata reused by both transfer paths
   */
  CommunicationData buildCommunicationData( const RedecompMesh& test_redecomp, const RedecompMesh& trial_redecomp,
                                            const axom::Array<int>& test_elem_idx,
                                            const axom::Array<int>& trial_elem_idx ) const;

  /**
   * @brief Returns a map of the corresponding parent rank for a given redecomp index
   *
   * @param redecomp Redecomp mesh holding elements whose parent rank should be mapped
   * @param mark_ghost If true, mark ghost element ranks as -1
   * @return axom::Array<int> Map indicating parent rank for given redecomp element id
   */
  axom::Array<int> buildRedecomp2ParentElemRank( const RedecompMesh& redecomp, bool mark_ghost );

  /**
   * @brief List of entries in test_elem_idx that belong on each parent test space rank
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @return MPIArray<int>
   */
  MPIArray<int> buildSendArrayIDs( const axom::Array<int>& test_elem_idx ) const;

  /**
   * @brief Number of matrix entries to be sent to each parent test space rank
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @return axom::Array<int>
   */
  axom::Array<int> buildSendNumMatEntries( const axom::Array<int>& test_elem_idx,
                                           const axom::Array<int>& trial_elem_idx ) const;

  /**
   * @brief Number of test and trial vdofs received from test space redecomp ranks
   *
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @return MPIArray<int, 2>
   */
  MPIArray<int, axom::Array<int, 2>> buildRecvMatSizes( const axom::Array<int>& test_elem_idx,
                                                        const axom::Array<int>& trial_elem_idx ) const;

  /**
   * @brief List of test element offsets received from test space redecomp ranks
   *
   * @param test_redecomp Redecomp mesh of the test space
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @return MPIArray<int>
   */
  MPIArray<int> buildRecvTestElemOffsets( const RedecompMesh& test_redecomp,
                                          const axom::Array<int>& test_elem_idx ) const;

  /**
   * @brief List of trial element global vdofs corresponding to the element matrix
   *        entries received from redecomp ranks
   *
   * @param trial_redecomp Redecomp mesh of the trial space
   * @param test_elem_idx List of element IDs on the redecomp test space
   * @param trial_elem_idx List of element IDs on the redecomp trial space
   * @return MPIArray<HYPRE_BigInt>
   */
  MPIArray<HYPRE_BigInt> buildRecvTrialElemDofs( const RedecompMesh& trial_redecomp,
                                                 const axom::Array<int>& test_elem_idx,
                                                 const axom::Array<int>& trial_elem_idx ) const;

  /**
   * @brief Returns MPIUtility pointer for the MatrixTransfer object
   *
   * @return const MPIUtility*
   */
  const MPIUtility& getMPIUtility() const;

  /**
   * @brief Test finite element space on the parent mfem::ParMesh
   */
  const mfem::ParFiniteElementSpace& parent_test_fes_;

  /**
   * @brief Trial finite element space on the parent mfem::ParMesh
   */
  const mfem::ParFiniteElementSpace& parent_trial_fes_;

  /**
   * @brief Test finite element space on the RedecompMesh
   */
  const mfem::FiniteElementSpace& redecomp_test_fes_;

  /**
   * @brief Trial finite element space on the RedecompMesh
   */
  const mfem::FiniteElementSpace& redecomp_trial_fes_;

  /**
   * @brief Parent rank of given test redecomp element id
   *
   * Note: r2p = redecomp to parent
   */
  axom::Array<int> test_r2p_elem_rank_;

  /**
   * @brief Parent rank of given trial redecomp element id
   *
   * Note: r2p = redecomp to parent
   */
  axom::Array<int> trial_r2p_elem_rank_;
};

}  // end namespace redecomp

#endif /* SRC_REDECOMP_TRANSFER_MATRIXTRANSFER_HPP_ */
