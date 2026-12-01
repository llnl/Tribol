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
  settings.pen_frac = params.timestep_pen_frac;
  settings.explicit_integrator_stability_factor = params.explicit_integrator_stability_factor;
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
  settings.use_mpi = ( mpi_initialized != 0 );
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

/** @brief Fill a true-DOF vector with deterministic values in [-1, 1] indexed by global row ID. */
void fillDeterministicRandomVector( mfem::Vector& vec, HYPRE_BigInt global_row_start )
{
  constexpr std::uint64_t splitmix_increment = 0x9e3779b97f4a7c15ULL;
  constexpr std::uint64_t splitmix_mul1 = 0xbf58476d1ce4e5b9ULL;
  constexpr std::uint64_t splitmix_mul2 = 0x94d049bb133111ebULL;
  constexpr double inv_two_pow_53 = 1.0 / 9007199254740992.0;

  auto* data = vec.HostWrite();
  for ( int i = 0; i < vec.Size(); ++i ) {
    std::uint64_t state = static_cast<std::uint64_t>( global_row_start + i ) + splitmix_increment;
    state = ( state ^ ( state >> 30 ) ) * splitmix_mul1;
    state = ( state ^ ( state >> 27 ) ) * splitmix_mul2;
    state ^= ( state >> 31 );
    const double unit = static_cast<double>( state >> 11 ) * inv_two_pow_53;
    data[i] = 2.0 * unit - 1.0;
  }
}

/** @brief Compute the largest eigenvalue and corresponding unit eigenvector of a small symmetric tridiagonal matrix. */
std::pair<RealT, std::vector<RealT>> largestSymmetricTridiagonalEigenpair( const std::vector<RealT>& alpha,
                                                                           const std::vector<RealT>& beta )
{
  const int m = static_cast<int>( alpha.size() );
  if ( m == 1 ) {
    return { alpha[0], { 1.0 } };
  }

  std::vector<RealT> a( static_cast<std::size_t>( m * m ), 0.0 );
  std::vector<RealT> q( static_cast<std::size_t>( m * m ), 0.0 );
  RealT matrix_scale = 0.0;
  for ( int i = 0; i < m; ++i ) {
    a[static_cast<std::size_t>( i * m + i )] = alpha[static_cast<std::size_t>( i )];
    q[static_cast<std::size_t>( i * m + i )] = 1.0;
    matrix_scale = std::max( matrix_scale, std::abs( alpha[static_cast<std::size_t>( i )] ) );
    if ( i + 1 < m ) {
      const RealT off = beta[static_cast<std::size_t>( i )];
      a[static_cast<std::size_t>( i * m + ( i + 1 ) )] = off;
      a[static_cast<std::size_t>( ( i + 1 ) * m + i )] = off;
      matrix_scale = std::max( matrix_scale, std::abs( off ) );
    }
  }

  constexpr int max_jacobi_sweeps = 50;
  constexpr RealT jacobi_tol = 1.0e-14;
  const RealT off_diag_threshold = jacobi_tol * std::max( 1.0, matrix_scale );

  for ( int sweep = 0; sweep < max_jacobi_sweeps; ++sweep ) {
    RealT max_off_diag = 0.0;
    for ( int p = 0; p < m; ++p ) {
      for ( int r = p + 1; r < m; ++r ) {
        const RealT apr = a[static_cast<std::size_t>( p * m + r )];
        max_off_diag = std::max( max_off_diag, std::abs( apr ) );
        if ( std::abs( apr ) <= off_diag_threshold ) {
          continue;
        }
        const RealT app = a[static_cast<std::size_t>( p * m + p )];
        const RealT arr = a[static_cast<std::size_t>( r * m + r )];
        const RealT tau = ( arr - app ) / ( 2.0 * apr );
        const RealT t = ( tau >= 0.0 ? 1.0 : -1.0 ) / ( std::abs( tau ) + std::sqrt( 1.0 + tau * tau ) );
        const RealT c = 1.0 / std::sqrt( 1.0 + t * t );
        const RealT s = t * c;

        a[static_cast<std::size_t>( p * m + p )] = app - t * apr;
        a[static_cast<std::size_t>( r * m + r )] = arr + t * apr;
        a[static_cast<std::size_t>( p * m + r )] = 0.0;
        a[static_cast<std::size_t>( r * m + p )] = 0.0;

        for ( int k = 0; k < m; ++k ) {
          if ( k == p || k == r ) {
            continue;
          }
          const RealT akp = a[static_cast<std::size_t>( k * m + p )];
          const RealT akr = a[static_cast<std::size_t>( k * m + r )];
          const RealT new_akp = c * akp - s * akr;
          const RealT new_akr = s * akp + c * akr;
          a[static_cast<std::size_t>( k * m + p )] = new_akp;
          a[static_cast<std::size_t>( p * m + k )] = new_akp;
          a[static_cast<std::size_t>( k * m + r )] = new_akr;
          a[static_cast<std::size_t>( r * m + k )] = new_akr;
        }
        for ( int k = 0; k < m; ++k ) {
          const RealT qkp = q[static_cast<std::size_t>( k * m + p )];
          const RealT qkr = q[static_cast<std::size_t>( k * m + r )];
          q[static_cast<std::size_t>( k * m + p )] = c * qkp - s * qkr;
          q[static_cast<std::size_t>( k * m + r )] = s * qkp + c * qkr;
        }
      }
    }
    if ( max_off_diag <= off_diag_threshold ) {
      break;
    }
  }

  int best = 0;
  RealT max_eigenvalue = a[0];
  for ( int i = 1; i < m; ++i ) {
    const RealT value = a[static_cast<std::size_t>( i * m + i )];
    if ( value > max_eigenvalue ) {
      max_eigenvalue = value;
      best = i;
    }
  }

  std::vector<RealT> eigenvector( static_cast<std::size_t>( m ) );
  for ( int k = 0; k < m; ++k ) {
    eigenvector[static_cast<std::size_t>( k )] = q[static_cast<std::size_t>( k * m + best )];
  }
  return { max_eigenvalue, std::move( eigenvector ) };
}

}  // namespace

MfemParentPenaltyCflData prepareMfemParentPenaltyCfl( CouplingScheme& scheme )
{
  auto& mesh_data = *scheme.getMfemMeshData();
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
  return { mesh_data, transfer_data };
}

std::optional<ParentPenaltyEigenvalueResult> computeParentPenaltyEigenvalue(
    const mfem::HypreParMatrix& contact_matrix, const MfemMeshData& mesh_data,
    std::optional<std::reference_wrapper<const mfem::Vector>> initial_vector )
{
  const MPI_Comm comm = contact_matrix.GetComm();
  const int local_size = contact_matrix.Height();
  const mfem::Operator* inverse_mass_op = mesh_data.GetParentInverseMassOperator();
  mfem::Vector diagonal_inverse_mass;

  if ( inverse_mass_op ) {
    int invalid_op = ( inverse_mass_op->Height() != local_size || inverse_mass_op->Width() != local_size ||
                       contact_matrix.Width() != local_size )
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
    const auto* inverse_mass = mesh_data.GetParentInverseMass();
    const auto& parent_space = *mesh_data.GetParentCoords().ParFESpace();
    const auto* mass_space = inverse_mass ? inverse_mass->ParFESpace() : nullptr;
    const bool compatible_space =
        mass_space && mass_space->GetParMesh() == parent_space.GetParMesh() &&
        mass_space->GetVDim() == parent_space.GetVDim() && mass_space->GetOrdering() == parent_space.GetOrdering() &&
        mass_space->GetTrueVSize() == contact_matrix.Width() && contact_matrix.Width() == local_size &&
        std::strcmp( mass_space->FEColl()->Name(), parent_space.FEColl()->Name() ) == 0;

    int invalid_mass = compatible_space ? 0 : 1;
    if ( compatible_space ) {
      inverse_mass->GetTrueDofs( diagonal_inverse_mass );
      const auto* values = diagonal_inverse_mass.HostRead();
      for ( int dof = 0; dof < diagonal_inverse_mass.Size(); ++dof ) {
        if ( !isValidInverseMass( values[dof] ) ) {
          invalid_mass = 1;
          break;
        }
      }
    }
    MPI_Allreduce( MPI_IN_PLACE, &invalid_mass, 1, MPI_INT, MPI_MAX, comm );
    if ( invalid_mass ) {
      SLIC_ERROR(
          "nodal_penalty_cfl requires finite, nonnegative inverse diagonal masses on the parent coordinate "
          "finite-element space. Correct the field registered via registerMfemInverseMass(), or set "
          "nodal_penalty_cfl = false via setTimestepCriteria()." );
      return std::nullopt;
    }
  }

  if ( initial_vector.has_value() ) {
    int invalid_initial = ( initial_vector->get().Size() != local_size ) ? 1 : 0;
    MPI_Allreduce( MPI_IN_PLACE, &invalid_initial, 1, MPI_INT, MPI_MAX, comm );
    if ( invalid_initial ) {
      SLIC_ERROR(
          "ContactFormulationInputs::cfl_initial_vector must match the parent displacement true-DOF size on every "
          "rank." );
      return std::nullopt;
    }
  }

  const auto apply_inverse_mass = [&]( const mfem::Vector& src, mfem::Vector& dst ) {
    if ( inverse_mass_op ) {
      inverse_mass_op->Mult( src, dst );
      return;
    }
    const auto* src_data = src.HostRead();
    const auto* inv_m_data = diagonal_inverse_mass.HostRead();
    auto* dst_data = dst.HostWrite();
    for ( int i = 0; i < local_size; ++i ) {
      dst_data[i] = inv_m_data[i] * src_data[i];
    }
  };

  // Build an MPI-decomposition-independent pseudo-random vector for cold starts or blending into a warm-start guess.
  mfem::Vector random_vec( local_size );
  const HYPRE_BigInt global_row_start = local_size > 0 ? contact_matrix.GetRowStarts()[0] : 0;
  fillDeterministicRandomVector( random_vec, global_row_start );

  mfem::Vector v0( local_size );
  mfem::Vector w0( local_size );
  bool have_v0 = false;

  if ( initial_vector.has_value() ) {
    v0 = initial_vector->get();
    contact_matrix.Mult( v0, w0 );
    const RealT guess_norm_sq = mfem::InnerProduct( comm, v0, w0 );
    if ( std::isfinite( guess_norm_sq ) && guess_norm_sq > 0.0 ) {
      const RealT inv_norm = 1.0 / std::sqrt( guess_norm_sq );
      v0 *= inv_norm;
      w0 *= inv_norm;
      // Blend a small deterministic perturbation so newly activated contact patches orthogonal to the previous
      // eigenvector still enter the Krylov subspace without noticeably perturbing a converged warm start.
      mfem::Vector w_rand( local_size );
      contact_matrix.Mult( random_vec, w_rand );
      const RealT rand_norm_sq = mfem::InnerProduct( comm, random_vec, w_rand );
      if ( std::isfinite( rand_norm_sq ) && rand_norm_sq > 0.0 ) {
        constexpr RealT warm_start_perturbation = 1.0e-7;
        const RealT scale = warm_start_perturbation / std::sqrt( rand_norm_sq );
        v0.Add( scale, random_vec );
        w0.Add( scale, w_rand );
        const RealT combined_norm_sq = mfem::InnerProduct( comm, v0, w0 );
        if ( std::isfinite( combined_norm_sq ) && combined_norm_sq > 0.0 ) {
          const RealT inv_combined = 1.0 / std::sqrt( combined_norm_sq );
          v0 *= inv_combined;
          w0 *= inv_combined;
          have_v0 = true;
        }
      } else {
        have_v0 = true;
      }
    }
  }

  if ( !have_v0 ) {
    v0 = random_vec;
    contact_matrix.Mult( v0, w0 );
    const RealT k_norm_sq = mfem::InnerProduct( comm, v0, w0 );
    if ( !std::isfinite( k_norm_sq ) ) {
      SLIC_ERROR(
          "nodal_penalty_cfl produced a nonfinite penalty matrix action on parent true DOFs. Check the penalty "
          "coefficients, or set nodal_penalty_cfl = false via setTimestepCriteria()." );
      return std::nullopt;
    }
    if ( k_norm_sq <= 0.0 ) {
      return ParentPenaltyEigenvalueResult{ 0.0, mfem::Vector() };
    }
    const RealT inv_norm = 1.0 / std::sqrt( k_norm_sq );
    v0 *= inv_norm;
    w0 *= inv_norm;
  }

  // K-inner-product Lanczos on A = M^{-1} K: <u, v>_K = u^T K v, so <v_j, A v_j>_K = w_j^T (M^{-1} w_j) with w_j = K
  // v_j.
  constexpr int max_lanczos_iterations = 30;
  constexpr RealT relative_residual_tol = 1.0e-6;
  // The K-seminorm sqrt(z^T K z) has a sqrt(eps_mach) ~ 1e-8 roundoff floor when z has components in ker(K).
  constexpr RealT breakdown_tol = 1.0e-7;
  constexpr RealT negative_rayleigh_tol = 1.0e-12;

  std::vector<mfem::Vector> v_basis;
  std::vector<mfem::Vector> w_basis;
  v_basis.reserve( max_lanczos_iterations );
  w_basis.reserve( max_lanczos_iterations );
  v_basis.push_back( std::move( v0 ) );
  w_basis.push_back( std::move( w0 ) );

  std::vector<RealT> alpha;
  std::vector<RealT> beta;
  alpha.reserve( max_lanczos_iterations );
  beta.reserve( max_lanczos_iterations );

  RealT theta_max = 0.0;
  RealT residual_bound = 0.0;
  std::vector<RealT> y_max;
  RealT max_alpha_seen = 0.0;

  mfem::Vector z( local_size );
  mfem::Vector r( local_size );

  for ( int j = 0; j < max_lanczos_iterations; ++j ) {
    apply_inverse_mass( w_basis[static_cast<std::size_t>( j )], z );
    RealT alpha_j = mfem::InnerProduct( comm, w_basis[static_cast<std::size_t>( j )], z );
    if ( !std::isfinite( alpha_j ) || alpha_j < -negative_rayleigh_tol * std::max( 1.0, max_alpha_seen ) ) {
      SLIC_ERROR(
          "nodal_penalty_cfl produced an invalid Rayleigh quotient on parent true DOFs. Check that the registered "
          "inverse mass is finite and symmetric positive semi-definite, or set nodal_penalty_cfl = false via "
          "setTimestepCriteria()." );
      return std::nullopt;
    }
    alpha_j = std::max( 0.0, alpha_j );
    max_alpha_seen = std::max( max_alpha_seen, alpha_j );
    alpha.push_back( alpha_j );

    if ( j == 0 && alpha_j == 0.0 ) {
      return ParentPenaltyEigenvalueResult{ 0.0, mfem::Vector() };
    }

    contact_matrix.Mult( z, r );

    // Three-term Lanczos update followed by one pass of K-inner-product modified Gram-Schmidt reorthogonalization.
    z.Add( -alpha_j, v_basis[static_cast<std::size_t>( j )] );
    r.Add( -alpha_j, w_basis[static_cast<std::size_t>( j )] );
    if ( j > 0 ) {
      const RealT prev_beta = beta[static_cast<std::size_t>( j - 1 )];
      z.Add( -prev_beta, v_basis[static_cast<std::size_t>( j - 1 )] );
      r.Add( -prev_beta, w_basis[static_cast<std::size_t>( j - 1 )] );
    }
    for ( int k = 0; k <= j; ++k ) {
      const RealT proj = mfem::InnerProduct( comm, w_basis[static_cast<std::size_t>( k )], z );
      z.Add( -proj, v_basis[static_cast<std::size_t>( k )] );
      r.Add( -proj, w_basis[static_cast<std::size_t>( k )] );
    }

    const RealT next_norm_sq = mfem::InnerProduct( comm, z, r );
    if ( !std::isfinite( next_norm_sq ) ) {
      SLIC_ERROR(
          "nodal_penalty_cfl encountered a nonfinite Krylov norm on parent true DOFs. Check the penalty coefficients "
          "and inverse mass, or set nodal_penalty_cfl = false via setTimestepCriteria()." );
      return std::nullopt;
    }

    std::tie( theta_max, y_max ) = largestSymmetricTridiagonalEigenpair( alpha, beta );
    if ( next_norm_sq <= 0.0 || std::sqrt( next_norm_sq ) <= breakdown_tol * std::max( 1.0, theta_max ) ) {
      residual_bound = 0.0;
      break;
    }

    const RealT beta_j = std::sqrt( next_norm_sq );
    residual_bound = beta_j * std::abs( y_max[static_cast<std::size_t>( j )] );
    if ( residual_bound <= relative_residual_tol * std::max( 1.0, theta_max ) || j + 1 == max_lanczos_iterations ) {
      break;
    }

    beta.push_back( beta_j );
    mfem::Vector next_v( local_size );
    mfem::Vector next_w( local_size );
    next_v = z;
    next_w = r;
    next_v /= beta_j;
    next_w /= beta_j;
    v_basis.push_back( std::move( next_v ) );
    w_basis.push_back( std::move( next_w ) );
  }

  const RealT eigenvalue_bound = theta_max + residual_bound;
  if ( !std::isfinite( eigenvalue_bound ) ) {
    SLIC_ERROR(
        "nodal_penalty_cfl produced a nonfinite eigenvalue bound on parent true DOFs. Check the penalty coefficients "
        "and inverse mass, or set nodal_penalty_cfl = false via setTimestepCriteria()." );
    return std::nullopt;
  }

  mfem::Vector eigenvector( local_size );
  eigenvector = 0.0;
  for ( std::size_t k = 0; k < y_max.size(); ++k ) {
    eigenvector.Add( y_max[k], v_basis[k] );
  }
  const RealT l2_norm_sq = mfem::InnerProduct( comm, eigenvector, eigenvector );
  if ( std::isfinite( l2_norm_sq ) && l2_norm_sq > 0.0 ) {
    eigenvector /= std::sqrt( l2_norm_sq );
  }

  return ParentPenaltyEigenvalueResult{ eigenvalue_bound, std::move( eigenvector ) };
}

}  // namespace tribol::detail

#endif  // BUILD_REDECOMP
