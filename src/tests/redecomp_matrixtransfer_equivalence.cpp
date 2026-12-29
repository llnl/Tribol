// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include <gtest/gtest.h>

#include "mfem.hpp"

#include "shared/common/BasicTypes.hpp"
#include "shared/math/ParSparseMat.hpp"

#include "redecomp/redecomp.hpp"
#include "redecomp/utils/ArrayUtility.hpp"

namespace redecomp {

namespace {

shared::RealT MaxAbsEntry( mfem::HypreParMatrix& mat )
{
  // Hypre stores diagonal and off-diagonal CSR blocks separately, so inspect both.
  shared::RealT local_max = 0.0;
  HYPRE_ParCSRMatrix csr = mat;
  auto* parcsr = (hypre_ParCSRMatrix*)csr;

  auto* diag = hypre_ParCSRMatrixDiag( parcsr );
  if ( auto* data = hypre_CSRMatrixData( diag ) ) {
    const int nnz = hypre_CSRMatrixNumNonzeros( diag );
    for ( int i = 0; i < nnz; ++i ) {
      local_max = std::max( local_max, std::abs( data[i] ) );
    }
  }

  auto* offd = hypre_ParCSRMatrixOffd( parcsr );
  if ( auto* data = hypre_CSRMatrixData( offd ) ) {
    const int nnz = hypre_CSRMatrixNumNonzeros( offd );
    for ( int i = 0; i < nnz; ++i ) {
      local_max = std::max( local_max, std::abs( data[i] ) );
    }
  }

  shared::RealT global_max = 0.0;
  MPI_Allreduce( &local_max, &global_max, 1, MPI_DOUBLE, MPI_MAX, MPI_COMM_WORLD );
  return global_max;
}

shared::RealT MaxAbsDiff( const shared::ParSparseMat& A, const shared::ParSparseMat& B )
{
  auto host_diff = ( A - B ).intoMfem( shared::MemorySpace::Host );
  return MaxAbsEntry( *host_diff );
}

}  // namespace

// NOTE: This test exists only to keep the two MatrixTransfer overloads equivalent
// while the dense-matrix overload is still supported. Remove it when the
// DenseMatrix overload is deprecated/removed.
TEST( MatrixTransfer, dense_and_flat_overloads_match )
{
  // Small mesh so the test is cheap; MPI correctness is what we care about.
  mfem::Mesh serial_mesh = mfem::Mesh::MakeCartesian2D( 2, 2, mfem::Element::QUADRILATERAL, false, 1.0, 1.0 );
  mfem::ParMesh par_mesh( MPI_COMM_WORLD, serial_mesh );

  const int dim = par_mesh.SpaceDimension();
  mfem::H1_FECollection h1_trial( 1, dim );
  mfem::H1_FECollection h1_test( 2, dim );

  // Mixed bilinear form gives a rectangular matrix and exercises the test/trial
  // FE-space sizing logic in MatrixTransfer.
  mfem::ParFiniteElementSpace par_trial_fes( &par_mesh, &h1_trial, 1 );
  mfem::ParFiniteElementSpace par_test_fes( &par_mesh, &h1_test, 1 );

  redecomp::RedecompMesh redecomp_mesh( par_mesh );
  mfem::FiniteElementSpace redecomp_trial_fes( &redecomp_mesh, &h1_trial, 1 );
  mfem::FiniteElementSpace redecomp_test_fes( &redecomp_mesh, &h1_test, 1 );

  mfem::ConstantCoefficient rho0{ 1.0 };
  mfem::MixedBilinearForm redecomp_bf( &redecomp_trial_fes, &redecomp_test_fes );
  redecomp_bf.AddDomainIntegrator( new mfem::MixedScalarMassIntegrator( rho0 ) );

  const int n_els = redecomp_trial_fes.GetNE();
  auto elem_idx = redecomp::ArrayUtility::IndexArray<int>( n_els );

  axom::Array<mfem::DenseMatrix> elem_mats( n_els, n_els );
  axom::Array<shared::RealT> flat_data;
  axom::Array<int> flat_offsets( n_els, n_els );

  int total_values = 0;
  for ( int e = 0; e < n_els; ++e ) {
    redecomp_bf.ComputeElementMatrix( e, elem_mats[e] );
    total_values += elem_mats[e].Height() * elem_mats[e].Width();
  }
  flat_data.reserve( total_values );

  for ( int e = 0; e < n_els; ++e ) {
    flat_offsets[e] = flat_data.size();
    const int size = elem_mats[e].Height() * elem_mats[e].Width();
    flat_data.append( axom::ArrayView<const shared::RealT>( elem_mats[e].GetData(), size ) );
  }

  redecomp::MatrixTransfer xfer( par_test_fes, par_trial_fes, redecomp_test_fes, redecomp_trial_fes );
  auto A = xfer.TransferToParallel( elem_idx, elem_idx, elem_mats );
  auto B = xfer.TransferToParallel( elem_idx, elem_idx, flat_data, flat_offsets );
  EXPECT_EQ( A.memorySpace(), shared::MemorySpace::Host );
  EXPECT_EQ( B.memorySpace(), shared::MemorySpace::Host );
  EXPECT_LT( MaxAbsDiff( A, B ), 1.0e-13 );
}

TEST( MatrixTransfer, signed_edge_dofs_match_mfem_assembly )
{
  mfem::Mesh mesh = mfem::Mesh::MakeCartesian2D( 2, 2, mfem::Element::TRIANGLE );
  mfem::ParMesh parent_mesh( MPI_COMM_WORLD, mesh );
  RedecompMesh redecomp_mesh( parent_mesh );
  mfem::ND_FECollection edges( 1, mesh.Dimension() );
  mfem::ParFiniteElementSpace parent_space( &parent_mesh, &edges );
  mfem::FiniteElementSpace redecomp_space( &redecomp_mesh, &edges );

  // Distinct entries expose a misplaced row or column as well as a wrong orientation sign.
  constexpr int edges_per_triangle = 3;
  axom::Array<shared::RealT> flat_element{ 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0 };
  mfem::DenseMatrix element_matrix( flat_element.data(), edges_per_triangle, edges_per_triangle );
  mfem::SparseMatrix parent_block( parent_space.GetVSize() );
  mfem::Array<int> vdofs;
  for ( int e = 0; e < parent_space.GetNE(); ++e ) {
    parent_space.GetElementVDofs( e, vdofs );
    parent_block.AddSubMatrix( vdofs, vdofs, element_matrix );
  }
  parent_block.Finalize();
  auto expected = shared::ParSparseMat::fromLocalBlock(
      shared::MemorySpace::Host, MPI_COMM_WORLD, parent_space.GlobalVSize(), parent_space.GlobalVSize(),
      parent_space.GetDofOffsets(), parent_space.GetDofOffsets(), std::move( parent_block ) );

  MatrixTransfer transfer( parent_space, parent_space, redecomp_space, redecomp_space );
  auto elements = ArrayUtility::IndexArray<int>( redecomp_space.GetNE() );
  axom::Array<mfem::DenseMatrix> matrices( elements.size() );
  matrices.fill( element_matrix );
  EXPECT_EQ( MaxAbsDiff( transfer.TransferToParallel( elements, elements, matrices ), expected ), 0.0 );

  // Every element uses the same matrix, so all offsets refer to the start of the flat buffer.
  axom::Array<int> offsets( elements.size() );
  offsets.fill( 0 );
  EXPECT_EQ( MaxAbsDiff( transfer.TransferToParallel( elements, elements, flat_element, offsets ), expected ), 0.0 );
}

}  // namespace redecomp

//------------------------------------------------------------------------------
#include "axom/slic/core/SimpleLogger.hpp"

int main( int argc, char* argv[] )
{
  int result = 0;

  MPI_Init( &argc, &argv );

  ::testing::InitGoogleTest( &argc, argv );

  axom::slic::SimpleLogger logger;

  result = RUN_ALL_TESTS();

  MPI_Finalize();

  return result;
}
