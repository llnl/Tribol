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
  settings.native_cfl_max_rank_sharing = params.native_cfl_max_rank_sharing;
#ifdef BUILD_REDECOMP
  if ( scheme.hasMfemData() ) {
    const auto& mesh_data = *scheme.getMfemMeshData();
    settings.communicator = mesh_data.GetParentCoords().ParFESpace()->GetComm();
    settings.use_mpi = true;
    settings.uses_lor_mesh = ( mesh_data.GetLORMesh() != nullptr );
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

#ifdef BUILD_REDECOMP

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <utility>
#include <vector>

namespace tribol::detail {

namespace {

/**
 * @brief Fill a true-DOF vector with reproducible, pseudorandom values in [-1, 1].
 * @param vector Local entries of the distributed vector.
 * @param first_global_dof Global ID of the first local entry.
 * @param use_device Whether to fill the vector on the device.
 */
void fillDeterministicRandomVector( mfem::Vector& vector, HYPRE_BigInt first_global_dof, bool use_device )
{
  constexpr std::uint64_t splitmix_increment = 0x9e3779b97f4a7c15ULL;
  constexpr std::uint64_t splitmix_mul1 = 0xbf58476d1ce4e5b9ULL;
  constexpr std::uint64_t splitmix_mul2 = 0x94d049bb133111ebULL;
  constexpr double inv_two_pow_53 = 1.0 / 9007199254740992.0;

  vector.UseDevice( use_device );
  auto* data = vector.Write( use_device );
  mfem::forall_switch( use_device, vector.Size(), [=] MFEM_HOST_DEVICE( int i ) {
    std::uint64_t state = static_cast<std::uint64_t>( first_global_dof + i ) + splitmix_increment;
    state = ( state ^ ( state >> 30 ) ) * splitmix_mul1;
    state = ( state ^ ( state >> 27 ) ) * splitmix_mul2;
    state ^= ( state >> 31 );
    const double unit_sample = static_cast<double>( state >> 11 ) * inv_two_pow_53;
    data[i] = 2.0 * unit_sample - 1.0;
  } );
}

bool usesDevice( const shared::ConstParSparseMatView& matrix )
{
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  return matrix.memorySpace() == shared::MemorySpace::Device;
#else
  static_cast<void>( matrix );
  return false;
#endif
}

/** @brief Largest eigenpair of the tridiagonal matrix formed by Lanczos. */
struct TridiagonalEigenpair {
  RealT eigenvalue;                ///< Largest eigenvalue.
  std::vector<RealT> eigenvector;  ///< Its unit eigenvector in the Lanczos basis.
};

/**
 * @brief Diagonalize a small symmetric tridiagonal matrix with Jacobi rotations.
 * @param diagonal Diagonal entries.
 * @param off_diagonal Entries above the diagonal, with matching entries below it.
 * @return Largest eigenvalue and the corresponding unit eigenvector.
 */
TridiagonalEigenpair largestSymmetricTridiagonalEigenpair( const std::vector<RealT>& diagonal,
                                                           const std::vector<RealT>& off_diagonal )
{
  const int size = static_cast<int>( diagonal.size() );
  if ( size == 1 ) {
    return { diagonal[0], { 1.0 } };
  }

  std::vector<RealT> matrix( static_cast<std::size_t>( size * size ), 0.0 );
  std::vector<RealT> eigenvectors( static_cast<std::size_t>( size * size ), 0.0 );
  RealT matrix_scale = 0.0;
  for ( int i = 0; i < size; ++i ) {
    matrix[static_cast<std::size_t>( i * size + i )] = diagonal[static_cast<std::size_t>( i )];
    eigenvectors[static_cast<std::size_t>( i * size + i )] = 1.0;
    matrix_scale = std::max( matrix_scale, std::abs( diagonal[static_cast<std::size_t>( i )] ) );
    if ( i + 1 < size ) {
      const RealT off_diagonal_entry = off_diagonal[static_cast<std::size_t>( i )];
      matrix[static_cast<std::size_t>( i * size + ( i + 1 ) )] = off_diagonal_entry;
      matrix[static_cast<std::size_t>( ( i + 1 ) * size + i )] = off_diagonal_entry;
      matrix_scale = std::max( matrix_scale, std::abs( off_diagonal_entry ) );
    }
  }

  // Rotations zero off-diagonal entries and apply the same change of basis to the eigenvectors.
  constexpr int max_jacobi_sweeps = 50;
  constexpr RealT jacobi_tol = 1.0e-14;
  const RealT off_diag_threshold = jacobi_tol * matrix_scale;

  for ( int sweep = 0; sweep < max_jacobi_sweeps; ++sweep ) {
    RealT max_off_diag = 0.0;
    for ( int p = 0; p < size; ++p ) {
      for ( int r = p + 1; r < size; ++r ) {
        const RealT apr = matrix[static_cast<std::size_t>( p * size + r )];
        max_off_diag = std::max( max_off_diag, std::abs( apr ) );
        if ( std::abs( apr ) <= off_diag_threshold ) {
          continue;
        }
        const RealT app = matrix[static_cast<std::size_t>( p * size + p )];
        const RealT arr = matrix[static_cast<std::size_t>( r * size + r )];
        const RealT tau = ( arr - app ) / ( 2.0 * apr );
        const RealT t = ( tau >= 0.0 ? 1.0 : -1.0 ) / ( std::abs( tau ) + std::sqrt( 1.0 + tau * tau ) );
        const RealT c = 1.0 / std::sqrt( 1.0 + t * t );
        const RealT s = t * c;

        matrix[static_cast<std::size_t>( p * size + p )] = app - t * apr;
        matrix[static_cast<std::size_t>( r * size + r )] = arr + t * apr;
        matrix[static_cast<std::size_t>( p * size + r )] = 0.0;
        matrix[static_cast<std::size_t>( r * size + p )] = 0.0;

        for ( int k = 0; k < size; ++k ) {
          if ( k == p || k == r ) {
            continue;
          }
          const RealT akp = matrix[static_cast<std::size_t>( k * size + p )];
          const RealT akr = matrix[static_cast<std::size_t>( k * size + r )];
          const RealT new_akp = c * akp - s * akr;
          const RealT new_akr = s * akp + c * akr;
          matrix[static_cast<std::size_t>( k * size + p )] = new_akp;
          matrix[static_cast<std::size_t>( p * size + k )] = new_akp;
          matrix[static_cast<std::size_t>( k * size + r )] = new_akr;
          matrix[static_cast<std::size_t>( r * size + k )] = new_akr;
        }
        for ( int k = 0; k < size; ++k ) {
          const RealT qkp = eigenvectors[static_cast<std::size_t>( k * size + p )];
          const RealT qkr = eigenvectors[static_cast<std::size_t>( k * size + r )];
          eigenvectors[static_cast<std::size_t>( k * size + p )] = c * qkp - s * qkr;
          eigenvectors[static_cast<std::size_t>( k * size + r )] = s * qkp + c * qkr;
        }
      }
    }
    if ( max_off_diag <= off_diag_threshold ) {
      break;
    }
  }

  int largest_index = 0;
  RealT largest_eigenvalue = matrix[0];
  for ( int i = 1; i < size; ++i ) {
    const RealT value = matrix[static_cast<std::size_t>( i * size + i )];
    if ( value > largest_eigenvalue ) {
      largest_eigenvalue = value;
      largest_index = i;
    }
  }

  std::vector<RealT> eigenvector( static_cast<std::size_t>( size ) );
  for ( int k = 0; k < size; ++k ) {
    eigenvector[static_cast<std::size_t>( k )] = eigenvectors[static_cast<std::size_t>( k * size + largest_index )];
  }
  return { largest_eigenvalue, std::move( eigenvector ) };
}

/**
 * @brief Bound the largest eigenvalue for a symmetric positive semidefinite contact matrix.
 * @param matrix Penalty or damping matrix on parent true DOFs.
 * @param inverse_mass Nonnegative diagonal inverse mass on the same true DOFs.
 * @return Minimum of the trace and maximum absolute row sum of the mass-scaled matrix.
 */
RealT diagonalMassEigenvalueBound( const shared::ConstParSparseMatView& matrix, const mfem::Vector& inverse_mass )
{
  const bool use_device = usesDevice( matrix );
  mfem::Vector absolute_row_sums;
  mfem::Vector diagonal;
  matrix.absRowSums( absolute_row_sums );
  matrix.diagonal( diagonal );

  mfem::Vector scaled_row_sums( matrix.height() );
  mfem::Vector trace_terms( matrix.height() );
  mfem::Vector invalid_entries( matrix.height() );
  scaled_row_sums.UseDevice( use_device );
  trace_terms.UseDevice( use_device );
  invalid_entries.UseDevice( use_device );
  const auto* row_sums = absolute_row_sums.Read( use_device );
  const auto* diagonal_values = diagonal.Read( use_device );
  const auto* inverse_masses = inverse_mass.Read( use_device );
  auto* scaled_sums = scaled_row_sums.Write( use_device );
  auto* scaled_diagonal = trace_terms.Write( use_device );
  auto* invalid = invalid_entries.Write( use_device );

  // Scaling each row by its inverse mass bounds the spectral radius by the maximum absolute row sum.
  // The trace also bounds the largest eigenvalue because the mass-scaled matrix has nonnegative eigenvalues.
  mfem::forall_switch( use_device, matrix.height(), [=] MFEM_HOST_DEVICE( int row ) {
    if ( inverse_masses[row] == 0.0 ) {
      scaled_sums[row] = 0.0;
      scaled_diagonal[row] = 0.0;
      invalid[row] = 0.0;
      return;
    }
    scaled_sums[row] = inverse_masses[row] * row_sums[row];
    scaled_diagonal[row] = inverse_masses[row] * std::abs( diagonal_values[row] );
    invalid[row] = std::isfinite( scaled_sums[row] ) && std::isfinite( scaled_diagonal[row] ) ? 0.0 : 1.0;
  } );

  RealT row_sum_bound = matrix.height() > 0 ? scaled_row_sums.Max() : 0.0;
  RealT trace = trace_terms.Sum();
  int invalid_matrix = matrix.height() > 0 && invalid_entries.Max() > 0.0 ? 1 : 0;

  const auto comm = matrix->GetComm();
  MPI_Allreduce( MPI_IN_PLACE, &row_sum_bound, 1, MPI_DOUBLE, MPI_MAX, comm );
  MPI_Allreduce( MPI_IN_PLACE, &trace, 1, MPI_DOUBLE, MPI_SUM, comm );
  MPI_Allreduce( MPI_IN_PLACE, &invalid_matrix, 1, MPI_INT, MPI_MAX, comm );
  return invalid_matrix ? std::numeric_limits<RealT>::infinity() : std::min( trace, row_sum_bound );
}

std::optional<mfem::Vector> validatedParentDiagonalInverseMass( const MfemMeshData& mesh_data, int local_size,
                                                                MPI_Comm comm, bool use_device )
{
  const auto* inverse_mass = mesh_data.GetParentInverseMass();
  const auto& parent_space = *mesh_data.GetParentCoords().ParFESpace();
  const auto* mass_space = inverse_mass ? inverse_mass->ParFESpace() : nullptr;
  const bool compatible_space = mass_space && mass_space->GetParMesh() == parent_space.GetParMesh() &&
                                mass_space->GetVDim() == parent_space.GetVDim() &&
                                mass_space->GetOrdering() == parent_space.GetOrdering() &&
                                mass_space->GetTrueVSize() == local_size && parent_space.GetTrueVSize() == local_size &&
                                std::strcmp( mass_space->FEColl()->Name(), parent_space.FEColl()->Name() ) == 0;

  int invalid_mass = compatible_space ? 0 : 1;
  mfem::Vector diagonal_inverse_mass;
  if ( compatible_space ) {
    diagonal_inverse_mass.UseDevice( use_device );
    inverse_mass->GetTrueDofs( diagonal_inverse_mass );
    mfem::Vector invalid_entries( diagonal_inverse_mass.Size() );
    invalid_entries.UseDevice( use_device );
    const auto* values = diagonal_inverse_mass.Read( use_device );
    auto* invalid = invalid_entries.Write( use_device );
    mfem::forall_switch( use_device, diagonal_inverse_mass.Size(), [=] MFEM_HOST_DEVICE( int dof ) {
      invalid[dof] = isFiniteNonnegative( values[dof] ) ? 0.0 : 1.0;
    } );
    invalid_mass = diagonal_inverse_mass.Size() > 0 && invalid_entries.Max() > 0.0 ? 1 : 0;
  }
  MPI_Allreduce( MPI_IN_PLACE, &invalid_mass, 1, MPI_INT, MPI_MAX, comm );
  if ( invalid_mass ) {
    SLIC_ERROR(
        "nodal_penalty_cfl requires finite, nonnegative inverse diagonal masses on the parent coordinate "
        "finite-element space. Correct the field registered via registerMfemInverseMass(), or set "
        "nodal_penalty_cfl = false via setTimestepCriteria()." );
    return std::nullopt;
  }
  return diagonal_inverse_mass;
}

/** @brief Result of one Lanczos run on the current contact matrix. */
struct LanczosResult {
  RealT eigenvalue;                            ///< Largest eigenvalue found in the current search subspace.
  std::optional<mfem::Vector> restart_vector;  ///< Best vector found when more iterations are needed.
};

/**
 * @brief Multiply a true-DOF vector by a diagonal field on the selected execution backend.
 * @param diagonal Diagonal field to multiply.
 * @param input Source true-DOF vector.
 * @param output Destination true-DOF vector.
 * @param use_device True to use device memory.
 */
void scaleByDiagonal( const mfem::Vector& diagonal, const mfem::Vector& input, mfem::Vector& output, bool use_device )
{
  const auto* diagonal_values = diagonal.Read( use_device );
  const auto* input_values = input.Read( use_device );
  auto* output_values = output.Write( use_device );
  mfem::forall_switch( use_device, input.Size(), [=] MFEM_HOST_DEVICE( int dof ) {
    output_values[dof] = diagonal_values[dof] * input_values[dof];
  } );
}

/**
 * @brief Run Lanczos on the symmetric mass-scaled contact matrix or in the contact inner product.
 * @tparam ApplyInverseMass Callable applying the inverse mass to a true-DOF vector.
 * @param contact_matrix Symmetric positive semidefinite penalty or damping matrix.
 * @param apply_inverse_mass Applies a general inverse mass to its input vector.
 * @param start Initial true-DOF vector.
 * @param diagonal_sqrt_inverse_mass Square root of diagonal inverse mass, or nullptr for a general mass operator.
 * @return Largest eigenvalue found and a restart vector if needed, zero for a zero operator, or std::nullopt on error.
 */
template <typename ApplyInverseMass>
std::optional<LanczosResult> runLanczos( const shared::ConstParSparseMatView& contact_matrix,
                                         const ApplyInverseMass& apply_inverse_mass, mfem::Vector start,
                                         const mfem::Vector* diagonal_sqrt_inverse_mass )
{
  const auto comm = contact_matrix->GetComm();
  const int local_size = contact_matrix.height();
  const bool use_device = usesDevice( contact_matrix );
  mfem::Vector contact_start( local_size );
  contact_start.UseDevice( use_device );
  if ( diagonal_sqrt_inverse_mass ) {
    contact_start = start;
  } else {
    contact_matrix.mult( start, contact_start );
  }
  const RealT contact_norm_sq = mfem::InnerProduct( comm, start, contact_start );
  if ( !std::isfinite( contact_norm_sq ) ) {
    SLIC_ERROR(
        "nodal_penalty_cfl produced a nonfinite penalty or damping matrix action. Check the contact coefficients." );
    return std::nullopt;
  }
  if ( contact_norm_sq <= 0.0 ) {
    return LanczosResult{ 0.0, std::nullopt };
  }
  const RealT inverse_norm = 1.0 / std::sqrt( contact_norm_sq );
  start *= inverse_norm;
  contact_start *= inverse_norm;

  // For a general mass operator, use u^T A v: M^{-1} A is self-adjoint in this inner product.
  // For diagonal mass, instead use the Euclidean inner product on sqrt(M^{-1}) A sqrt(M^{-1}).
  // This symmetric form controls directions in the kernel of A during restarted iterations.
  constexpr int max_iterations = 32;
  constexpr RealT general_mass_residual_tol = 1.0e-6;
  constexpr RealT diagonal_mass_residual_tol = 1.0e-4;
  const RealT relative_residual_tol =
      diagonal_sqrt_inverse_mass ? diagonal_mass_residual_tol : general_mass_residual_tol;
  // The K-seminorm sqrt(next_direction^T K next_direction) has a sqrt(eps_mach) ~ 1e-8 roundoff floor when
  // next_direction has components in ker(K).
  constexpr RealT breakdown_tol = 1.0e-7;
  constexpr RealT negative_rayleigh_tol = 1.0e-12;

  std::vector<mfem::Vector> basis_vectors;
  std::vector<mfem::Vector> contact_basis_vectors;
  basis_vectors.reserve( max_iterations );
  contact_basis_vectors.reserve( max_iterations );
  basis_vectors.push_back( std::move( start ) );
  contact_basis_vectors.push_back( std::move( contact_start ) );

  std::vector<RealT> diagonal;
  std::vector<RealT> off_diagonal;
  diagonal.reserve( max_iterations );
  off_diagonal.reserve( max_iterations );

  RealT largest_eigenvalue = 0.0;
  bool converged = false;
  std::vector<RealT> eigenvector_weights;
  RealT max_rayleigh_quotient = 0.0;

  mfem::Vector next_direction( local_size );
  mfem::Vector contact_next_direction( local_size );
  mfem::Vector scaled_basis( local_size );
  mfem::Vector contact_scaled_basis( local_size );
  next_direction.UseDevice( use_device );
  contact_next_direction.UseDevice( use_device );
  scaled_basis.UseDevice( use_device );
  contact_scaled_basis.UseDevice( use_device );

  for ( int j = 0; j < max_iterations; ++j ) {
    if ( diagonal_sqrt_inverse_mass ) {
      scaleByDiagonal( *diagonal_sqrt_inverse_mass, basis_vectors[static_cast<std::size_t>( j )], scaled_basis,
                       use_device );
      contact_matrix.mult( scaled_basis, contact_scaled_basis );
      scaleByDiagonal( *diagonal_sqrt_inverse_mass, contact_scaled_basis, next_direction, use_device );
    } else {
      apply_inverse_mass( contact_basis_vectors[static_cast<std::size_t>( j )], next_direction );
    }
    RealT rayleigh_quotient =
        mfem::InnerProduct( comm, contact_basis_vectors[static_cast<std::size_t>( j )], next_direction );
    if ( !std::isfinite( rayleigh_quotient ) || rayleigh_quotient < -negative_rayleigh_tol * max_rayleigh_quotient ) {
      SLIC_ERROR(
          "nodal_penalty_cfl produced an invalid Rayleigh quotient on parent true DOFs. Check that the registered "
          "inverse mass is finite and symmetric positive semi-definite, or set nodal_penalty_cfl = false via "
          "setTimestepCriteria()." );
      return std::nullopt;
    }
    rayleigh_quotient = std::max( 0.0, rayleigh_quotient );
    max_rayleigh_quotient = std::max( max_rayleigh_quotient, rayleigh_quotient );
    diagonal.push_back( rayleigh_quotient );

    if ( j == 0 && rayleigh_quotient == 0.0 ) {
      return LanczosResult{ 0.0, std::nullopt };
    }

    // Remove the two recurrence terms and reorthogonalize in the inner product defined by the contact matrix.
    next_direction.Add( -rayleigh_quotient, basis_vectors[static_cast<std::size_t>( j )] );
    if ( j > 0 ) {
      const RealT previous_coefficient = off_diagonal[static_cast<std::size_t>( j - 1 )];
      next_direction.Add( -previous_coefficient, basis_vectors[static_cast<std::size_t>( j - 1 )] );
    }
    for ( int k = 0; k <= j; ++k ) {
      const RealT projection =
          mfem::InnerProduct( comm, contact_basis_vectors[static_cast<std::size_t>( k )], next_direction );
      next_direction.Add( -projection, basis_vectors[static_cast<std::size_t>( k )] );
    }

    // Apply the matrix after orthogonalization. Updating both vectors separately before normalization lets
    // roundoff accumulate and can corrupt the contact norm and the subsequent eigenvalue estimates.
    if ( diagonal_sqrt_inverse_mass ) {
      contact_next_direction = next_direction;
    } else {
      contact_matrix.mult( next_direction, contact_next_direction );
    }
    const RealT next_norm_sq = mfem::InnerProduct( comm, next_direction, contact_next_direction );
    if ( !std::isfinite( next_norm_sq ) ) {
      SLIC_ERROR(
          "nodal_penalty_cfl encountered a nonfinite Krylov norm on parent true DOFs. Check the penalty coefficients "
          "and inverse mass, or set nodal_penalty_cfl = false via setTimestepCriteria()." );
      return std::nullopt;
    }

    auto eigenpair = largestSymmetricTridiagonalEigenpair( diagonal, off_diagonal );
    largest_eigenvalue = eigenpair.eigenvalue;
    eigenvector_weights = std::move( eigenpair.eigenvector );
    if ( next_norm_sq <= 0.0 || std::sqrt( next_norm_sq ) <= breakdown_tol * largest_eigenvalue ) {
      converged = true;
      break;
    }

    const RealT next_basis_norm = std::sqrt( next_norm_sq );
    const RealT ritz_residual_norm = next_basis_norm * std::abs( eigenvector_weights[static_cast<std::size_t>( j )] );
    converged = ritz_residual_norm <= relative_residual_tol * largest_eigenvalue;
    if ( converged || j + 1 == max_iterations ) {
      break;
    }

    off_diagonal.push_back( next_basis_norm );
    mfem::Vector next_basis_vector( local_size );
    mfem::Vector next_contact_vector( local_size );
    next_basis_vector.UseDevice( use_device );
    next_contact_vector.UseDevice( use_device );
    next_basis_vector = next_direction;
    next_contact_vector = contact_next_direction;
    next_basis_vector /= next_basis_norm;
    next_contact_vector /= next_basis_norm;
    basis_vectors.push_back( std::move( next_basis_vector ) );
    contact_basis_vectors.push_back( std::move( next_contact_vector ) );
  }

  if ( !std::isfinite( largest_eigenvalue ) ) {
    SLIC_ERROR(
        "nodal_penalty_cfl produced a nonfinite eigenvalue estimate on parent true DOFs. Check the penalty "
        "coefficients "
        "and inverse mass, or set nodal_penalty_cfl = false via setTimestepCriteria()." );
    return std::nullopt;
  }

  if ( converged ) {
    return LanczosResult{ largest_eigenvalue, std::nullopt };
  }

  // Reconstruct the approximate eigenvector only when another run needs it.
  mfem::Vector restart_vector( local_size );
  restart_vector.UseDevice( use_device );
  restart_vector = 0.0;
  for ( std::size_t k = 0; k < eigenvector_weights.size(); ++k ) {
    restart_vector.Add( eigenvector_weights[k], basis_vectors[k] );
  }
  return LanczosResult{ largest_eigenvalue, std::move( restart_vector ) };
}

}  // namespace

MfemParentPenaltyCflData prepareMfemParentPenaltyCfl( CouplingScheme& scheme )
{
  auto& mesh_data = *scheme.getMfemMeshData();
  const bool use_vector_cfl = canUseParentVectorCfl(
      mesh_data, scheme.getParameters().timestep_criteria.estimate_nodal_penalty_cfl, scheme.getExecutionMode() );
  if ( use_vector_cfl ) {
    return { mesh_data, nullptr, true };
  }
  if ( !scheme.hasMfemJacobianData() ) {
    if ( mesh_data.GetLORMesh() ) {
      mesh_data.EnableLORJacobianTransfer();
    }
    scheme.setMfemJacobianData( std::make_unique<MfemJacobianData>( mesh_data ) );
  }
  auto& transfer_data = *scheme.getMfemJacobianData();
  if ( !transfer_data.HasParentPath() ) {
    transfer_data.UpdateJacobianXfer();
  }
  return { mesh_data, &transfer_data, false };
}

bool canUseParentVectorCfl( const MfemMeshData& mesh_data, bool estimate_diagonal_mass, ExecutionMode execution_mode )
{
  const auto& parent_space = *mesh_data.GetParentCoords().ParFESpace();
  const auto* parent_mesh = parent_space.GetParMesh();
  const bool parent_space_is_supported = !estimate_diagonal_mass && !mesh_data.GetParentInverseMassOperator() &&
                                         mesh_data.GetParentInverseMass() && !mesh_data.GetLORMesh() &&
                                         !parent_mesh->Nonconforming() && parent_space.FEColl()->GetOrder() == 1 &&
                                         dynamic_cast<const mfem::H1_FECollection*>( parent_space.FEColl() ) != nullptr;
  const auto& transfer = mesh_data.GetParentRedecompTransfer();
  bool locally_supported = parent_space_is_supported && transfer.HasNonnegativeInjectiveSubmeshMap();
  if ( locally_supported ) {
    // On conforming linear H1 meshes, interpolation and true-DOF prolongation have nonnegative coefficients.
    // Transferring a unit field checks that their combined row sums do not exceed one on this decomposition.
    const bool use_device = isOnDevice( execution_mode );
    mfem::ParGridFunction unit_parent( const_cast<mfem::ParFiniteElementSpace*>( &parent_space ) );
    mfem::GridFunction unit_redecomp(
        const_cast<mfem::FiniteElementSpace*>( mesh_data.GetRedecompResponse().FESpace() ) );
    unit_parent.UseDevice( use_device );
    unit_redecomp.UseDevice( use_device );
    unit_parent = 1.0;
    transfer.ParentToRedecomp( unit_parent, unit_redecomp );
    constexpr RealT transfer_tolerance = 1.0e-12;
    locally_supported = unit_redecomp.Size() == 0 || ( unit_redecomp.Min() >= -transfer_tolerance &&
                                                       unit_redecomp.Max() <= 1.0 + transfer_tolerance );
  }
  int every_rank_can_use_vector = locally_supported ? 1 : 0;
  MPI_Allreduce( MPI_IN_PLACE, &every_rank_can_use_vector, 1, MPI_INT, MPI_MIN, parent_mesh->GetComm() );
  return every_rank_can_use_vector != 0;
}

std::optional<RealT> computeParentVectorCflBound( const shared::ConstParVectorView& absolute_row_sums,
                                                  const MfemMeshData& mesh_data )
{
  const auto& parent_space = *mesh_data.GetParentCoords().ParFESpace();
  const MPI_Comm comm = parent_space.GetParMesh()->GetComm();
#if TRIBOL_HYPRE_UMPIRE_DEVICE_INTEROP_ENABLED
  const bool use_device = absolute_row_sums.memorySpace() == shared::MemorySpace::Device;
#else
  constexpr bool use_device = false;
#endif
  const int local_size = absolute_row_sums.size();
  auto diagonal_inverse_mass = validatedParentDiagonalInverseMass( mesh_data, local_size, comm, use_device );
  if ( !diagonal_inverse_mass ) {
    return std::nullopt;
  }

  mfem::Vector scaled_row_sums( local_size );
  mfem::Vector invalid_entries( local_size );
  scaled_row_sums.UseDevice( use_device );
  invalid_entries.UseDevice( use_device );
  const auto* row_sums = absolute_row_sums.get().Read( use_device );
  const auto* inverse_masses = diagonal_inverse_mass->Read( use_device );
  auto* scaled = scaled_row_sums.Write( use_device );
  auto* invalid = invalid_entries.Write( use_device );
  mfem::forall_switch( use_device, local_size, [=] MFEM_HOST_DEVICE( int row ) {
    scaled[row] = inverse_masses[row] * row_sums[row];
    invalid[row] = isFiniteNonnegative( row_sums[row] ) && std::isfinite( scaled[row] ) ? 0.0 : 1.0;
  } );

  RealT bound = local_size > 0 ? scaled_row_sums.Max() : 0.0;
  int invalid_bound = local_size > 0 && invalid_entries.Max() > 0.0 ? 1 : 0;
  MPI_Allreduce( MPI_IN_PLACE, &invalid_bound, 1, MPI_INT, MPI_MAX, comm );
  MPI_Allreduce( MPI_IN_PLACE, &bound, 1, MPI_DOUBLE, MPI_MAX, comm );
  if ( invalid_bound ) {
    SLIC_ERROR( "nodal_penalty_cfl produced nonfinite vector row sums. Check the contact coefficients." );
    return std::nullopt;
  }
  return bound;
}

std::optional<RealT> computeParentCflEigenvalue( const shared::ConstParSparseMatView& contact_matrix,
                                                 const MfemMeshData& mesh_data, bool estimate_diagonal_mass )
{
  const MPI_Comm comm = contact_matrix->GetComm();
  const int local_size = contact_matrix.height();
  const bool use_device = usesDevice( contact_matrix );
  const mfem::Operator* inverse_mass_op = mesh_data.GetParentInverseMassOperator();
  mfem::Vector diagonal_inverse_mass;

  int operator_count = inverse_mass_op ? 1 : 0;
  int num_ranks = 0;
  MPI_Comm_size( comm, &num_ranks );
  MPI_Allreduce( MPI_IN_PLACE, &operator_count, 1, MPI_INT, MPI_SUM, comm );
  if ( operator_count != 0 && operator_count != num_ranks ) {
    SLIC_ERROR( "nodal_penalty_cfl requires the inverse mass operator on every rank of the coupling scheme." );
    return std::nullopt;
  }

  if ( inverse_mass_op ) {
    int invalid_op = ( inverse_mass_op->Height() != local_size || inverse_mass_op->Width() != local_size ||
                       contact_matrix.width() != local_size )
                         ? 1
                         : 0;
    MPI_Allreduce( MPI_IN_PLACE, &invalid_op, 1, MPI_INT, MPI_MAX, comm );
    if ( invalid_op ) {
      SLIC_ERROR(
          "nodal_penalty_cfl requires the registered inverse mass operator to match the parent displacement true-DOF "
          "size. Check registerMfemInverseMassOperator(), or set nodal_penalty_cfl = false via "
          "setTimestepCriteria()." );
      return std::nullopt;
    }
  } else {
    auto validated_mass = validatedParentDiagonalInverseMass( mesh_data, local_size, comm, use_device );
    if ( !validated_mass ) {
      return std::nullopt;
    }
    diagonal_inverse_mass = std::move( *validated_mass );
  }

  if ( !estimate_diagonal_mass && !inverse_mass_op ) {
    const RealT bound = diagonalMassEigenvalueBound( contact_matrix, diagonal_inverse_mass );
    if ( !std::isfinite( bound ) ) {
      SLIC_ERROR( "nodal_penalty_cfl produced a nonfinite eigenvalue bound. Check the penalty and inverse mass." );
      return std::nullopt;
    }
    return bound;
  }

  mfem::Vector sqrt_inverse_mass;
  if ( !inverse_mass_op ) {
    sqrt_inverse_mass.SetSize( local_size );
    sqrt_inverse_mass.UseDevice( use_device );
    const auto* inverse_masses = diagonal_inverse_mass.Read( use_device );
    auto* sqrt_masses = sqrt_inverse_mass.Write( use_device );
    mfem::forall_switch( use_device, local_size,
                         [=] MFEM_HOST_DEVICE( int dof ) { sqrt_masses[dof] = std::sqrt( inverse_masses[dof] ); } );
  }

  const auto apply_inverse_mass = [&]( const mfem::Vector& src, mfem::Vector& dst ) {
    if ( inverse_mass_op ) {
      inverse_mass_op->Mult( src, dst );
      return;
    }
    dst.UseDevice( use_device );
    const auto* src_data = src.Read( use_device );
    const auto* inv_m_data = diagonal_inverse_mass.Read( use_device );
    auto* dst_data = dst.Write( use_device );
    mfem::forall_switch( use_device, local_size,
                         [=] MFEM_HOST_DEVICE( int i ) { dst_data[i] = inv_m_data[i] * src_data[i]; } );
  };

  // Start each calculation from entries indexed by global DOF so the initial vector is reproducible.
  mfem::Vector start( local_size );
  const HYPRE_BigInt first_global_dof = local_size > 0 ? contact_matrix->GetRowStarts()[0] : 0;
  fillDeterministicRandomVector( start, first_global_dof, use_device );

  // Closely spaced contact modes can require more diagonal-mass restarts before the Ritz residual converges.
  constexpr int max_general_mass_runs = 4;
  constexpr int max_diagonal_mass_runs = 32;
  const int max_runs = inverse_mass_op ? max_general_mass_runs : max_diagonal_mass_runs;
  for ( int run = 0; run < max_runs; ++run ) {
    auto result = runLanczos( contact_matrix, apply_inverse_mass, std::move( start ),
                              inverse_mass_op ? nullptr : &sqrt_inverse_mass );
    if ( !result ) {
      return std::nullopt;
    }
    if ( !result->restart_vector ) {
      return result->eigenvalue;
    }
    start = std::move( *result->restart_vector );
  }
  SLIC_ERROR( "nodal_penalty_cfl did not converge to a contact eigenpair within the Lanczos iteration limit." );
  return std::nullopt;
}

}  // namespace tribol::detail

#endif  // BUILD_REDECOMP
