// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "mfem_tribol.hpp"

#ifdef BUILD_REDECOMP

#include <algorithm>
#include <map>
#include <utility>
#include <vector>

#include "tribol.hpp"
#include "shared/math/ParSparseMat.hpp"
#include "shared/math/ParVector.hpp"
#include "tribol/mesh/CouplingScheme.hpp"
#include "tribol/physics/ContactFormulationFactory.hpp"
#include "tribol/enforcement/PenaltyStiffness.hpp"
#include "axom/slic/interface/slic.hpp"
#include "axom/slic/interface/slic_macros.hpp"

namespace tribol {

namespace {

/**
 * @brief Drop both mesh views before replacing the MFEM storage that backs their inverse masses.
 * @param mesh_data Supplies the IDs of the two registered meshes.
 */
void clearRegisteredInverseMass( const MfemMeshData& mesh_data )
{
  auto& meshes = MeshManager::getInstance();
  for ( const auto mesh_id : { mesh_data.GetMesh1ID(), mesh_data.GetMesh2ID() } ) {
    if ( auto* mesh = meshes.findData( mesh_id ) ) {
      mesh->clearInverseMass();
    }
  }
}

mfem::Array<int> BuildSolverOffsets( int max_block, int primary_size, int dual_size )
{
  // Compatibility helper: map Tribol's current hard-coded 2x2 solver block layout (primary/dual) into
  // mfem::BlockOperator offsets. This is only used by the MFEM-interface convenience Jacobian path and should
  // eventually move to the physics routine (or host code) that actually defines the block structure.
  mfem::Array<int> offsets( max_block + 2 );
  offsets[0] = 0;
  offsets[1] = primary_size;
  if ( max_block > 0 ) {
    offsets[2] = primary_size + dual_size;
  }
  return offsets;
}

mfem::Array<int> ComputeSingleMortarInactiveDualTrueDofs( const MfemMeshData& mesh_data,
                                                          const MfemSubmeshData& submesh_data )
{
  // Compatibility helper: for single mortar, eliminate LM rows/cols that are not on the nonmortar side by constraining
  // them in the solver's dual-dual block.
  auto& submesh_fe_space = submesh_data.GetSubmeshFESpace();
  auto& submesh = mesh_data.GetSubmesh();

  // Create marker of attributes for faster querying.
  mfem::Array<int> attr_marker( submesh.attributes.Max() );
  attr_marker = 0;
  for ( auto nonmortar_attr : mesh_data.GetBoundaryAttribs2() ) {
    attr_marker[nonmortar_attr - 1] = 1;
  }

  // Create marker of dofs only on the mortar surface.
  mfem::Array<int> mortar_dof_marker( submesh_fe_space.GetVSize() );
  mortar_dof_marker = 1;
  for ( int e{ 0 }; e < submesh.GetNE(); ++e ) {
    if ( attr_marker[submesh_fe_space.GetAttribute( e ) - 1] ) {
      mfem::Array<int> vdofs;
      submesh_fe_space.GetElementVDofs( e, vdofs );
      for ( int d{ 0 }; d < vdofs.Size(); ++d ) {
        int k = vdofs[d];
        if ( k < 0 ) {
          k = -1 - k;
        }
        mortar_dof_marker[k] = 0;
      }
    }
  }

  // Convert marker of dofs to marker of tdofs.
  mfem::Array<int> mortar_tdof_marker( submesh_fe_space.GetTrueVSize() );
  submesh_fe_space.GetRestrictionMatrix()->BooleanMult( mortar_dof_marker, mortar_tdof_marker );

  // Convert markers of tdofs only on mortar surface to a list.
  mfem::Array<int> mortar_tdof_list;
  mfem::FiniteElementSpace::MarkerToList( mortar_tdof_marker, mortar_tdof_list );
  return mortar_tdof_list;
}

std::vector<PackedPairJacobianContribs> BuildPackedPairJacobianContribs(
    const MfemJacobianData& jac_data, const MfemMeshData& mesh_data, const MfemSubmeshData& submesh_data,
    const MethodData& method_data, const std::vector<std::pair<BlockSpace, BlockSpace>>& contribs )
{
  // Compatibility helper: convert legacy MethodData block-J storage into the
  // newer packed PackedPairJacobianContribs representation used by the MFEM transfer
  // code. This glue should eventually live alongside the physics routines that
  // own MethodData and understand the intended block partitioning.
  std::vector<PackedPairJacobianContribs> computed;
  computed.reserve( contribs.size() );

  for ( const auto& pair : contribs ) {
    auto surface_fes_for = [&]( BlockSpace space ) -> const mfem::ParFiniteElementSpace& {
      // "Surface" here means the parent FE space of the redecomp FE space used for the transfer. In this MFEM path
      // that surface FE space is either the LOR surface mesh (when LOR is active) or the boundary submesh (otherwise).
      const auto& primary_surface_fes = *jac_data.ParentPath().surface_fes;
      const auto& dual_surface_fes = *jac_data.SubmeshPath().surface_fes;
      switch ( space ) {
        case BlockSpace::MORTAR:
        case BlockSpace::NONMORTAR:
          return primary_surface_fes;
        case BlockSpace::LAGRANGE_MULTIPLIER:
          return dual_surface_fes;
        default:
          SLIC_ERROR_ROOT( "Unsupported block space." );
          return primary_surface_fes;
      }
    };

    auto redecomp_fes_for = [&]( BlockSpace space ) -> const mfem::FiniteElementSpace& {
      switch ( space ) {
        case BlockSpace::MORTAR:
        case BlockSpace::NONMORTAR:
          return *mesh_data.GetRedecompResponse().FESpace();
        case BlockSpace::LAGRANGE_MULTIPLIER:
          return *submesh_data.GetRedecompGap().FESpace();
        default:
          SLIC_ERROR_ROOT( "Unsupported block space." );
          return *mesh_data.GetRedecompResponse().FESpace();
      }
    };

    auto elem_map_for = [&]( BlockSpace space ) -> const Array1D<int>& {
      switch ( space ) {
        case BlockSpace::MORTAR:
          return mesh_data.GetElemMap1();
        case BlockSpace::NONMORTAR:
        case BlockSpace::LAGRANGE_MULTIPLIER:
          return mesh_data.GetElemMap2();
        default:
          SLIC_ERROR_ROOT( "Unsupported block space." );
          return mesh_data.GetElemMap1();
      }
    };

    PackedPairJacobianContribs data( surface_fes_for( pair.first ), surface_fes_for( pair.second ),
                                     redecomp_fes_for( pair.first ), redecomp_fes_for( pair.second ),
                                     elem_map_for( pair.first ), elem_map_for( pair.second ) );

    const auto& J_block = method_data.getBlockJ()( static_cast<int>( pair.first ), static_cast<int>( pair.second ) );
    const auto& row_elem_ids = method_data.getBlockJElementIds()[static_cast<int>( pair.first )];
    const auto& col_elem_ids = method_data.getBlockJElementIds()[static_cast<int>( pair.second )];

    SLIC_ERROR_ROOT_IF( J_block.size() != row_elem_ids.size() || J_block.size() != col_elem_ids.size(),
                        "MethodData block Jacobians and element-id arrays must have matching sizes." );

    int total_scalar_values = 0;
    for ( int i = 0; i < J_block.size(); ++i ) {
      total_scalar_values += J_block[i].Height() * J_block[i].Width();
    }
    data.reserve( J_block.size(), total_scalar_values );

    for ( int i = 0; i < J_block.size(); ++i ) {
      // MatrixTransfer expects one flat buffer plus per-element offsets, so keep
      // the packed layout but hide the offset bookkeeping behind append().
      const int size = J_block[i].Height() * J_block[i].Width();
      data.append( row_elem_ids[i], col_elem_ids[i], J_block[i].GetData(), size );
    }

    computed.push_back( std::move( data ) );
  }

  return computed;
}

std::unique_ptr<mfem::BlockOperator> BuildMfemBlockJacobian( const CouplingScheme& cs, const MethodData& method_data,
                                                             const std::vector<std::pair<int, BlockSpace>>& row_info,
                                                             const std::vector<std::pair<int, BlockSpace>>& col_info )
{
  // Compatibility helper: assemble a solver-facing mfem::BlockOperator from
  // MethodData. The specific block sizing and mapping (row_info/col_info) is a
  // policy decision that belongs in the physics routine (or host application)
  // where the meaning of "block 0/1" is defined; this is kept here so the
  // existing public convenience API can continue to work.
  const auto* jac_data = cs.getMfemJacobianData();
  const auto* mesh_data = cs.getMfemMeshData();
  const auto* submesh_data = cs.getMfemSubmeshData();
  SLIC_ERROR_ROOT_IF( jac_data == nullptr || mesh_data == nullptr || submesh_data == nullptr,
                      "MFEM Jacobian block assembly requires initialized MFEM mesh, submesh, and Jacobian data." );

  int max_row_block = 0;
  for ( const auto& info : row_info ) {
    max_row_block = std::max( max_row_block, info.first );
  }
  int max_col_block = 0;
  for ( const auto& info : col_info ) {
    max_col_block = std::max( max_col_block, info.first );
  }

  const int primary_size = mesh_data->GetParentCoords().ParFESpace()->GetTrueVSize();
  const int dual_size = submesh_data->GetSubmeshFESpace().GetTrueVSize();
  auto row_offsets = BuildSolverOffsets( max_row_block, primary_size, dual_size );
  auto col_offsets = BuildSolverOffsets( max_col_block, primary_size, dual_size );

  auto block_J = std::make_unique<mfem::BlockOperator>( row_offsets, col_offsets );
  block_J->owns_blocks = 1;

  // Multiple Tribol block spaces can map into the same solver block, so collect
  // those contributions first and transfer each solver-visible block once.
  std::map<std::pair<int, int>, std::vector<std::pair<BlockSpace, BlockSpace>>> block_contribs;
  for ( const auto& r_pair : row_info ) {
    for ( const auto& c_pair : col_info ) {
      block_contribs[{ r_pair.first, c_pair.first }].push_back( { r_pair.second, c_pair.second } );
    }
  }

  for ( const auto& entry : block_contribs ) {
    const int r_blk = entry.first.first;
    const int c_blk = entry.first.second;
    auto contributions =
        BuildPackedPairJacobianContribs( *jac_data, *mesh_data, *submesh_data, method_data, entry.second );

    // Compatibility: dual-dual blocks are solver constraints and do not flow through redecomp transfer.
    if ( r_blk == 1 && c_blk == 1 ) {
      auto comm = mesh_data->GetParentCoords().ParFESpace()->GetComm();
      auto& dual_fes = submesh_data->GetSubmeshFESpace();
      mfem::Array<int> inactive_tdofs;
      if ( cs.getContactMethod() == SINGLE_MORTAR ) {
        inactive_tdofs = ComputeSingleMortarInactiveDualTrueDofs( *mesh_data, *submesh_data );
      }
      auto block_mat = shared::ParSparseMat::diagonalMatrix( jac_data->memorySpace(), comm, dual_fes.GlobalTrueVSize(),
                                                             dual_fes.GetTrueDofOffsets(), 1.0, inactive_tdofs, false );
      block_J->SetBlock( r_blk, c_blk, block_mat.release() );
      continue;
    }

    const mfem::ParFiniteElementSpace* row_final_fes =
        ( r_blk == 0 ) ? mesh_data->GetParentCoords().ParFESpace() : &submesh_data->GetSubmeshFESpace();
    const mfem::ParFiniteElementSpace* col_final_fes =
        ( c_blk == 0 ) ? mesh_data->GetParentCoords().ParFESpace() : &submesh_data->GetSubmeshFESpace();

    auto block_mat = jac_data->GetMfemJacobian( row_final_fes, col_final_fes, contributions );

    if ( block_mat->NNZ() > 0 || ( r_blk == 1 && c_blk == 1 ) ) {
      block_J->SetBlock( r_blk, c_blk, block_mat.release() );
    }
  }

  return block_J;
}

}  // namespace

void registerMfemCouplingScheme( IndexT cs_id, int mesh_id_1, int mesh_id_2, const mfem::ParMesh& mesh,
                                 const mfem::ParGridFunction& current_coords, std::set<int> b_attributes_1,
                                 std::set<int> b_attributes_2, ContactMode contact_mode, ContactCase contact_case,
                                 ContactMethod contact_method, ContactModel contact_model,
                                 EnforcementMethod enforcement_method, BinningMethod binning_method,
                                 ExecutionMode exec_mode )
{
  // verify valid execution mode and set memory space
  MemorySpace mem_space = MemorySpace::Host;
#ifdef TRIBOL_USE_CUDA
  if ( exec_mode == ExecutionMode::Cuda ) {
    mem_space = MemorySpace::Device;
    SLIC_ERROR_ROOT_IF( !mfem::Device::Allows( mfem::Backend::CUDA_MASK ), "CUDA execution is not enabled in MFEM." );
  }
#endif
#ifdef TRIBOL_USE_HIP
  if ( exec_mode == ExecutionMode::Hip ) {
    mem_space = MemorySpace::Device;
    SLIC_ERROR_ROOT_IF( !mfem::Device::Allows( mfem::Backend::HIP_MASK ), "HIP execution is not enabled in MFEM." );
  }
#endif
  if ( exec_mode == ExecutionMode::Dynamic ) {
    // start with trying to use openmp...
#ifdef TRIBOL_USE_OPENMP
    exec_mode = ExecutionMode::OpenMP;
#else
    // ...but default with sequential
    exec_mode = ExecutionMode::Sequential;
#endif
    // try to use device, if built and if mfem is using it
#if defined( TRIBOL_USE_CUDA )
    if ( mfem::Device::Allows( mfem::Backend::CUDA ) ) {
      exec_mode = ExecutionMode::Cuda;
      mem_space = MemorySpace::Device;
    }
#elif defined( TRIBOL_USE_HIP )
    if ( mfem::Device::Allows( mfem::Backend::HIP ) ) {
      exec_mode = ExecutionMode::Hip;
      mem_space = MemorySpace::Device;
    }
#endif
  }
  // create transfer operators from parent mesh to redecomp mesh
  constexpr bool transfers_fields_through_lor = true;
  const bool assembles_lor_jacobian_transfer = contact_method != COMMON_PLANE;
  auto mfem_data = std::make_unique<MfemMeshData>(
      mesh_id_1, mesh_id_2, mesh, current_coords, std::move( b_attributes_1 ), std::move( b_attributes_2 ), exec_mode,
      mem_space, transfers_fields_through_lor, assembles_lor_jacobian_transfer );
  // register empty meshes so the coupling scheme is valid
  registerMesh( mesh_id_1, 0, 0, nullptr, EDGE, LINEAR_LAGRANGE, nullptr, nullptr, nullptr, mem_space );
  registerMesh( mesh_id_2, 0, 0, nullptr, EDGE, LINEAR_LAGRANGE, nullptr, nullptr, nullptr, mem_space );
  registerCouplingScheme( cs_id, mesh_id_1, mesh_id_2, contact_mode, contact_case, contact_method, contact_model,
                          enforcement_method, binning_method, exec_mode );
  auto& cs = CouplingSchemeManager::getInstance().at( cs_id );
  cs.setMPIComm( mesh.GetComm() );
  if ( contact_method == ENERGY_MORTAR && enforcement_method == LAGRANGE_MULTIPLIER ) {
    cs.getParameters().enforcement_location = EnforcementLocation::Nodal;
    SLIC_WARNING_ROOT(
        "ENERGY_MORTAR with Lagrange multiplier enforcement is experimental, has no testing, and has "
        "no support from Tribol developers." );
  }

  // Initialize methods that require definition of a submesh. Coupling scheme validity will be checked
  // later, but here some initial data is created/initialized for use with LMs.
  if ( contact_method == SINGLE_MORTAR ) {
    std::unique_ptr<mfem::FiniteElementCollection> pressure_fec = std::make_unique<mfem::H1_FECollection>(
        current_coords.FESpace()->FEColl()->GetOrder(), mesh.SpaceDimension() );
    int pressure_vdim = 0;
    if ( contact_model == FRICTIONLESS )  // only contact model supported with Lagrange multipliers now
    {
      pressure_vdim = 1;
    }
    // TODO add the following if they are implemented with Lagrange multipliers:
    //
    // 1) contact_model == FRICTION_COULOMB
    // 2) contact_case == TIED_NORMAL
    // 3) contact_case == TIED_FULL
    //
    // and set pressure_vdim = mesh.SpaceDimension();
    else {
      SLIC_ERROR_ROOT(
          "Unsupported contact model. "
          "Only FRICTIONLESS is supported with Lagrange multipliers." );
    }
    // create pressure field on the parent-linked boundary submesh and
    // transfer operators to the redecomp level
    cs.setMfemSubmeshData( std::make_unique<MfemSubmeshData>( mfem_data->GetSubmesh(), mfem_data->GetLORMesh(),
                                                              std::move( pressure_fec ), pressure_vdim,
                                                              isOnDevice( exec_mode ) ) );
    // Legacy mortar constructs matrix transfer only when its requested outputs include a Jacobian.
    auto lm_options = cs.getEnforcementOptions().lm_implicit_options;
    if ( ( lm_options.enforcement_option_set &&
           ( lm_options.eval_mode == ImplicitEvalMode::MORTAR_JACOBIAN ||
             lm_options.eval_mode == ImplicitEvalMode::MORTAR_RESIDUAL_JACOBIAN ) ) ) {
      // create matrix transfer operator between redecomp and parent/parent-linked boundary submesh
      cs.setMfemJacobianData( std::make_unique<MfemJacobianData>( *mfem_data, *cs.getMfemSubmeshData() ) );
    }
  }
  cs.setMfemMeshData( std::move( mfem_data ) );
}

void setMfemUseCommonPlaneFormulation( IndexT cs_id, bool enabled, bool compute_jacobian )
{
  auto* cs = CouplingSchemeManager::getInstance().findData( cs_id );
  if ( !cs || cs->getContactMethod() != COMMON_PLANE || !cs->hasMfemData() ) {
    SLIC_ERROR_ROOT( "Register an MFEM COMMON_PLANE scheme before selecting its formulation." );
    return;
  }
  if ( !enabled ) {
    if ( cs->getParameters().use_common_plane_formulation ) {
      cs->getParameters().use_common_plane_formulation = false;
      const bool restore_lor = cs->getParameters().use_quadrature_subdivision;
      cs->getParameters().use_quadrature_subdivision = false;
      cs->invalidateContactFormulation();
      cs->setMfemJacobianData( nullptr );
      if ( restore_lor ) {
        cs->getMfemMeshData()->SetLORFieldTransferEnabled( true );
      }
      // Mesh re-registration can change pair indices while the formulation is active. Search again before using
      // legacy pair arrays, including schemes that previously fixed their binning.
      cs->setFixedBinning( false );
      cs->setBinned( false );
    }
    return;
  }
  if ( !detail::validateCommonPlaneFormulation( *cs, compute_jacobian ) ) {
    return;
  }
  if ( cs->getParameters().use_common_plane_formulation &&
       cs->getParameters().common_plane_compute_jacobian == compute_jacobian ) {
    return;
  }
  // A Jacobian-enabled formulation retains MfemJacobianData by reference. Destroy it before replacing transfer data,
  // then let the next update construct one formulation from the completed configuration.
  cs->invalidateContactFormulation();
  if ( !cs->getParameters().use_common_plane_formulation &&
       cs->getEnforcementOptions().penalty_options.kinematic_calculation == KINEMATIC_ELEMENT ) {
    // The penalty may have been configured before the reference coordinates were registered.
    cs->getMfemMeshData()->ComputeElementThicknesses();
  }
  if ( compute_jacobian && !cs->getParameters().use_quadrature_subdivision ) {
    cs->getMfemMeshData()->EnableLORJacobianTransfer();
  }
  auto jacobian = compute_jacobian ? std::make_unique<MfemJacobianData>( *cs->getMfemMeshData() ) : nullptr;
  if ( jacobian ) {
    jacobian->UpdateJacobianXfer();
  }
  cs->getParameters().use_common_plane_formulation = true;
  cs->getParameters().common_plane_compute_jacobian = compute_jacobian;
  cs->setMfemJacobianData( std::move( jacobian ) );
}

void setMfemLORFactor( IndexT cs_id, int lor_factor )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the LOR factor." );
  const bool uses_formulation = cs->usesContactFormulation();
  const auto* previous_lor = cs->getMfemMeshData()->GetLORMesh();
  cs->getMfemMeshData()->SetLORFactor( lor_factor );
  if ( previous_lor == cs->getMfemMeshData()->GetLORMesh() ) {
    return;
  }
  if ( uses_formulation ) {
    cs->invalidateContactFormulation();
  }

  if ( cs->getMfemSubmeshData() ) {
    cs->getMfemSubmeshData()->SetLORMesh( cs->getMfemMeshData()->GetLORMesh() );
  }
  if ( cs->hasMfemJacobianData() ) {
    cs->setMfemJacobianData( cs->hasMfemSubmeshData() ? std::make_unique<MfemJacobianData>( *cs->getMfemMeshData(),
                                                                                            *cs->getMfemSubmeshData() )
                                                      : std::make_unique<MfemJacobianData>( *cs->getMfemMeshData() ) );
  }
}

void setMfemRedecompTriggerDisplacement( IndexT cs_id, RealT val )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF(
      !cs->hasMfemData(),
      "Coupling scheme does not contain MFEM data. "
      "Create the coupling scheme using registerMfemCouplingScheme() to set the trigger displacement." );
  cs->getMfemMeshData()->SetRedecompTriggerDisplacement( val );
}

void setMfemKinematicConstantPenalty( IndexT cs_id, RealT mesh1_penalty, RealT mesh2_penalty )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the penalty." );
  const bool uses_formulation = cs->usesContactFormulation();
  if ( uses_formulation ) {
    const RealT effective_penalty =
        cs->getContactMethod() == ENERGY_MORTAR
            ? AveragePenaltyStiffness{}.computeEffectiveStiffness( mesh1_penalty, mesh2_penalty )
            : SeriesPenaltyStiffness{}.computeEffectiveStiffness( mesh1_penalty, mesh2_penalty );
    if ( !detail::isValidPenaltyStiffness( mesh1_penalty ) || !detail::isValidPenaltyStiffness( mesh2_penalty ) ||
         !detail::isValidPenaltyStiffness( effective_penalty ) ) {
      SLIC_ERROR_ROOT( "Contact penalty stiffness must be positive and finite." );
      return;
    }
  }
  setPenaltyOptions( cs_id, KINEMATIC, KINEMATIC_CONSTANT );
  cs->getMfemMeshData()->ClearAllPenaltyData();
  cs->getMfemMeshData()->SetMesh1KinematicConstantPenalty( mesh1_penalty );
  cs->getMfemMeshData()->SetMesh2KinematicConstantPenalty( mesh2_penalty );

  if ( uses_formulation ) {
    cs->invalidateContactFormulation();
  }
}

void setMfemViscousDampingCoeff( IndexT cs_id, RealT mesh1_coeff, RealT mesh2_coeff )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF(
      !cs->hasMfemData(),
      "Coupling scheme does not contain MFEM data. "
      "Create the coupling scheme using registerMfemCouplingScheme() to set the viscous damping coefficient." );
  cs->getMfemMeshData()->SetMesh1ViscousDampingCoeff( mesh1_coeff );
  cs->getMfemMeshData()->SetMesh2ViscousDampingCoeff( mesh2_coeff );
}

void setMfemKinematicElementPenalty( IndexT cs_id, mfem::Coefficient& modulus_coefficient )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the penalty." );
  if ( cs->getParameters().use_common_plane_formulation && !cs->getMfemMeshData()->HasReferenceCoords() ) {
    SLIC_ERROR_ROOT( "Common Plane element penalty requires registerMfemReferenceCoords()." );
    return;
  }
  setPenaltyOptions( cs_id, KINEMATIC, KINEMATIC_ELEMENT );
  cs->getMfemMeshData()->ClearAllPenaltyData();
  cs->getMfemMeshData()->ComputeElementThicknesses();
  cs->getMfemMeshData()->SetMaterialModulus( modulus_coefficient );
}

void setMfemRateConstantPenalty( IndexT cs_id, RealT mesh1_penalty, RealT mesh2_penalty )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the penalty." );
  auto penalty_opts = cs->getEnforcementOptions().penalty_options;
  SLIC_ERROR_ROOT_IF( !penalty_opts.kinematic_calc_set,
                      "No kinematic enforcement method set. Call setMfemKinematicConstantPenalty() or "
                      "setMfemKinematicElementPenalty() first." );
  setPenaltyOptions( cs_id, KINEMATIC_AND_RATE, penalty_opts.kinematic_calculation, RATE_CONSTANT );
  cs->getMfemMeshData()->ClearRatePenaltyData();
  cs->getMfemMeshData()->SetMesh1RateConstantPenalty( mesh1_penalty );
  cs->getMfemMeshData()->SetMesh2RateConstantPenalty( mesh2_penalty );
}

void setMfemRatePercentPenalty( IndexT cs_id, RealT mesh1_ratio, RealT mesh2_ratio )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the penalty." );
  auto penalty_opts = cs->getEnforcementOptions().penalty_options;
  SLIC_ERROR_ROOT_IF( !penalty_opts.kinematic_calc_set,
                      "No kinematic enforcement method set. Call setMfemKinematicConstantPenalty() or "
                      "setMfemKinematicElementPenalty() first." );
  setPenaltyOptions( cs_id, KINEMATIC_AND_RATE, penalty_opts.kinematic_calculation, RATE_PERCENT );
  cs->getMfemMeshData()->ClearRatePenaltyData();
  cs->getMfemMeshData()->SetMesh1RatePercentPenalty( mesh1_ratio );
  cs->getMfemMeshData()->SetMesh2RatePercentPenalty( mesh2_ratio );
}

void setMfemKinematicPenaltyScale( IndexT cs_id, RealT mesh1_scale, RealT mesh2_scale )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the penalty." );
  auto penalty_opts = cs->getEnforcementOptions().penalty_options;
  SLIC_ERROR_ROOT_IF( !penalty_opts.kinematic_calc_set,
                      "No kinematic enforcement method set. Call setMfemKinematicConstantPenalty() or "
                      "setMfemKinematicElementPenalty() first." );
  if ( cs->getParameters().use_common_plane_formulation ) {
    const auto& data = *cs->getMfemMeshData();
    if ( !detail::isValidPenaltyStiffness( mesh1_scale ) || !detail::isValidPenaltyStiffness( mesh2_scale ) ) {
      SLIC_ERROR_ROOT( "Contact penalty scales must be positive and finite." );
      return;
    }
    if ( penalty_opts.kinematic_calculation == KINEMATIC_CONSTANT ) {
      const auto* mesh1_penalty = data.GetMesh1KinematicConstantPenalty();
      const auto* mesh2_penalty = data.GetMesh2KinematicConstantPenalty();
      if ( !mesh1_penalty || !mesh2_penalty ) {
        SLIC_ERROR_ROOT( "Call setMfemKinematicConstantPenalty() before setting constant penalty scales." );
        return;
      }
      const RealT penalty1 = *mesh1_penalty * mesh1_scale;
      const RealT penalty2 = *mesh2_penalty * mesh2_scale;
      if ( !detail::isValidPenaltyStiffness( penalty1 ) || !detail::isValidPenaltyStiffness( penalty2 ) ||
           !detail::isValidPenaltyStiffness(
               SeriesPenaltyStiffness{}.computeEffectiveStiffness( penalty1, penalty2 ) ) ) {
        SLIC_ERROR_ROOT( "Contact penalty stiffness must be positive and finite." );
        return;
      }
    }
  }
  cs->getMfemMeshData()->SetMesh1KinematicPenaltyScale( mesh1_scale );
  cs->getMfemMeshData()->SetMesh2KinematicPenaltyScale( mesh2_scale );
  if ( cs->getParameters().use_common_plane_formulation ) {
    cs->invalidateContactFormulation();
  }
}

void updateMfemElemThickness( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to update element thickness." );
  cs->getMfemMeshData()->ComputeElementThicknesses();
}

void updateMfemMaterialModulus( IndexT cs_id, mfem::Coefficient& modulus_coefficient )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to set the penalty." );
  const auto& penalty_opts = cs->getEnforcementOptions().penalty_options;
  if ( !penalty_opts.kinematic_calc_set || penalty_opts.kinematic_calculation != KINEMATIC_ELEMENT ) {
    SLIC_ERROR_ROOT(
        "Material modulus can only be updated when kinematic penalty has been set using "
        "setMfemKinematicElementPenalty()." );
    return;
  }
  cs->getMfemMeshData()->SetMaterialModulus( modulus_coefficient );
}

void registerMfemVelocity( IndexT cs_id, const mfem::ParGridFunction& v )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to register a velocity." );
  cs->getMfemMeshData()->SetParentVelocity( v );
}

void registerMfemInverseMass( IndexT cs_id, const mfem::ParGridFunction& inverse_mass )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  if ( !cs || !cs->hasMfemData() ) {
    SLIC_ERROR_ROOT( "Call registerMfemCouplingScheme() before registering inverse mass for scheme " << cs_id << "." );
    return;
  }
  auto& mesh_data = *cs->getMfemMeshData();
  clearRegisteredInverseMass( mesh_data );
  mesh_data.SetParentInverseMass( inverse_mass );
}

void registerMfemInverseMassOperator( IndexT cs_id, const mfem::Operator& inverse_mass_operator )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  if ( !cs || !cs->hasMfemData() ) {
    SLIC_ERROR_ROOT( "Call registerMfemCouplingScheme() before registering an inverse mass operator for scheme "
                     << cs_id << "." );
    return;
  }
  auto& mesh_data = *cs->getMfemMeshData();
  clearRegisteredInverseMass( mesh_data );
  mesh_data.SetParentInverseMassOperator( inverse_mass_operator );
}

void registerMfemReferenceCoords( IndexT cs_id, const mfem::ParGridFunction& reference_coords )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF(
      !cs->hasMfemData(),
      "Coupling scheme does not contain MFEM data. "
      "Create the coupling scheme using registerMfemCouplingScheme() to register reference coordinates." );
  cs->getMfemMeshData()->SetParentReferenceCoords( reference_coords );
  if ( cs->getParameters().use_common_plane_formulation &&
       cs->getEnforcementOptions().penalty_options.kinematic_calculation == KINEMATIC_ELEMENT ) {
    cs->getMfemMeshData()->ComputeElementThicknesses();
  }
}

void getMfemResponse( IndexT cs_id, mfem::Vector& r )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF(
      cs->usesContactFormulation(),
      "Coupling scheme has a contact formulation. Residuals are returned using getMfemContactResidual() instead." );
  SLIC_ERROR_ROOT_IF( !cs->hasMfemData(),
                      "Coupling scheme does not contain MFEM data. "
                      "Create the coupling scheme using registerMfemCouplingScheme() to return a response vector." );
  cs->getMfemMeshData()->GetParentResponse( r );
}

namespace {
/**
 * @brief Deep-copy a cached formulation vector into a requested memory space.
 * @param vector Cached formulation vector.
 * @param destination_memory_space Memory space for the returned vector's numerical data.
 * @return Independent vector whose destruction cannot invalidate the cached vector.
 */
mfem::HypreParVector copyResultVector( const mfem::HypreParVector& vector,
                                       shared::MemorySpace destination_memory_space )
{
  shared::ParVector copy( destination_memory_space, vector );
  std::unique_ptr<mfem::HypreParVector> owned_copy( copy.release() );
  return mfem::HypreParVector( std::move( *owned_copy ) );
}
}  // namespace

mfem::HypreParVector getMfemContactResidual( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF(
      !cs->hasContactFormulation(),
      "Coupling scheme does not contain a contact formulation. Physical forces are returned using getMfemResponse() "
      "instead." );
  const auto& residual = cs->getContactFormulationResult().residual;
  if ( !residual ) {
    SLIC_ERROR_ROOT( "No contact residual is available; call update() first." );
    return {};
  }
  return copyResultVector( *residual, shared::ParVectorView::memorySpaceOf( *residual ) );
}

mfem::HypreParVector getMfemContactResidual( IndexT cs_id, shared::MemorySpace destination_memory_space )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasContactFormulation(), "Coupling scheme does not contain a contact formulation." );
  const auto& residual = cs->getContactFormulationResult().residual;
  if ( !residual ) {
    SLIC_ERROR_ROOT( "No contact residual is available; call update() first." );
    return {};
  }
  return copyResultVector( *residual, destination_memory_space );
}

namespace {
/**
 * @brief Deep-copy a cached formulation matrix so repeated getter calls return independent results.
 * @param matrix Cached matrix owned by the coupling scheme result, or null when it was not calculated.
 * @param destination_memory_space Memory space for the returned matrix's numerical data.
 * @return Caller-owned deep copy, or null when the input is null.
 */
std::unique_ptr<mfem::HypreParMatrix> copyResultMatrix( const std::unique_ptr<mfem::HypreParMatrix>& matrix,
                                                        shared::MemorySpace destination_memory_space )
{
  if ( !matrix ) {
    return nullptr;
  }
  shared::ParSparseMatView source( *matrix );
  auto copy = source.cloneTo( destination_memory_space );
  return std::unique_ptr<mfem::HypreParMatrix>( copy.release() );
}

std::unique_ptr<mfem::HypreParMatrix> copyResultMatrix( const std::unique_ptr<mfem::HypreParMatrix>& matrix )
{
  if ( !matrix ) {
    return nullptr;
  }
  return copyResultMatrix( matrix, shared::ParSparseMatView::memorySpaceOf( *matrix ) );
}
}  // namespace

std::unique_ptr<mfem::BlockOperator> getMfemBlockJacobian( IndexT cs_id )
{
  CouplingScheme* cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  SLIC_ERROR_ROOT_IF( cs->getEnforcementMethod() == PENALTY,
                      "getMfemBlockJacobian() is not supported for coupling schemes with penalty enforcement. "
                      "Use getMfemDfDx() instead." );

  if ( cs->hasContactFormulation() ) {
    const auto& result = cs->getContactFormulationResult();
    if ( !result.df_dx ) {
      SLIC_ERROR_ROOT( "No contact Jacobian is available; call update() first." );
      return nullptr;
    }
    auto DfDx = copyResultMatrix( result.df_dx );
    auto DfDp = copyResultMatrix( result.df_dp );
    auto DgDx = copyResultMatrix( result.weighted_gap_jacobian );

    // Determine sizes
    mfem::Array<int> offsets( 3 );
    offsets[0] = 0;
    offsets[1] = DfDx->Height();  // Residual rows (displacement dofs)
    offsets[2] = offsets[1] + ( DfDp ? DfDp->Width() : DgDx ? DgDx->Height() : 0 );  // Pressure cols (pressure dofs)

    auto blockOp = std::make_unique<mfem::BlockOperator>( offsets );
    if ( DfDx ) {
      blockOp->SetBlock( 0, 0, DfDx.release() );
    }
    if ( DfDp ) {
      blockOp->SetBlock( 0, 1, DfDp.release() );
    }
    if ( DgDx ) {
      blockOp->SetBlock( 1, 0, DgDx.release() );
    }
    // 1,1 block (DgDp) is implicitly zero for standard contact

    // Manually set ownership to avoid leaks, as BlockOperator owns nothing by default
    blockOp->owns_blocks = 1;
    return blockOp;
  }

  SparseMode sparse_mode = cs->getEnforcementOptions().lm_implicit_options.sparse_mode;
  if ( sparse_mode != SparseMode::MFEM_ELEMENT_DENSE ) {
    SLIC_ERROR_ROOT(
        "Jacobian is assembled and can be accessed by "
        "getMfemSparseMatrix() or getCSRMatrix(). For (unassembled) element "
        "Jacobian contributions, call setLagrangeMultiplierOptions() with "
        "SparseMode::MFEM_ELEMENT_DENSE before calling update()." );
  }
  SLIC_ERROR_ROOT_IF(
      !cs->hasMfemData(),
      axom::fmt::format(
          "Coupling scheme cs_id={0} does not contain MFEM data."
          "Create the coupling scheme using registerMfemCouplingScheme() to return a MFEM block Jacobian.",
          cs_id ) );
  // creates a block Jacobian on the parent mesh/parent-linked boundary submesh based on the element Jacobians stored in
  // the coupling scheme's method data
  const std::vector<std::pair<int, BlockSpace>> all_info{
      { 0, BlockSpace::MORTAR }, { 0, BlockSpace::NONMORTAR }, { 1, BlockSpace::LAGRANGE_MULTIPLIER } };
  if ( cs->isEnzymeEnabled() ) {
    auto dfdx = BuildMfemBlockJacobian( *cs, *cs->getMethodData(), all_info, all_info );
    const std::vector<std::pair<int, BlockSpace>> nonmortar_info{ { 0, BlockSpace::NONMORTAR } };
    auto dfdn = BuildMfemBlockJacobian( *cs, *cs->getDfDnMethodData(), all_info, nonmortar_info );
    auto dndx = BuildMfemBlockJacobian( *cs, *cs->getDnDxMethodData(), nonmortar_info, nonmortar_info );

    if ( !dfdn->IsZeroBlock( 0, 0 ) && !dndx->IsZeroBlock( 0, 0 ) ) {
      shared::ParSparseMatView dfdn_view( static_cast<mfem::HypreParMatrix&>( dfdn->GetBlock( 0, 0 ) ) );
      shared::ParSparseMatView dndx_view( static_cast<mfem::HypreParMatrix&>( dndx->GetBlock( 0, 0 ) ) );
      auto block_00 = dfdn_view * dndx_view;
      if ( !dfdx->IsZeroBlock( 0, 0 ) ) {
        block_00 += shared::ParSparseMatView( static_cast<mfem::HypreParMatrix&>( dfdx->GetBlock( 0, 0 ) ) );
      }
      dfdx->SetBlock( 0, 0, block_00.release() );
    }

    if ( !dfdn->IsZeroBlock( 1, 0 ) && !dndx->IsZeroBlock( 0, 0 ) ) {
      shared::ParSparseMatView dfdn_view( static_cast<mfem::HypreParMatrix&>( dfdn->GetBlock( 1, 0 ) ) );
      shared::ParSparseMatView dndx_view( static_cast<mfem::HypreParMatrix&>( dndx->GetBlock( 0, 0 ) ) );
      auto block_10 = dfdn_view * dndx_view;
      if ( !dfdx->IsZeroBlock( 1, 0 ) ) {
        block_10 += shared::ParSparseMatView( static_cast<mfem::HypreParMatrix&>( dfdx->GetBlock( 1, 0 ) ) );
      }
      dfdx->SetBlock( 1, 0, block_10.release() );
    }

    return dfdx;
  } else {
    return BuildMfemBlockJacobian( *cs, *cs->getMethodData(), all_info, all_info );
  }
}

std::unique_ptr<mfem::HypreParMatrix> getMfemDfDx( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().df_dx );
  }
  SLIC_ERROR_ROOT( "getMfemDfDx() is only supported for coupling schemes with a ContactFormulation." );
  return nullptr;
}

std::unique_ptr<mfem::HypreParMatrix> getMfemDfDx( IndexT cs_id, shared::MemorySpace destination_memory_space )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().df_dx, destination_memory_space );
  }
  SLIC_ERROR_ROOT( "getMfemDfDx() is only supported for coupling schemes with a ContactFormulation." );
  return nullptr;
}

std::unique_ptr<mfem::HypreParMatrix> getMfemDfDp( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().df_dp );
  }
  SLIC_ERROR_ROOT( "getMfemDfDp() is only supported for coupling schemes with a ContactFormulation." );
  return nullptr;
}

std::unique_ptr<mfem::HypreParMatrix> getMfemDfDp( IndexT cs_id, shared::MemorySpace destination_memory_space )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().df_dp, destination_memory_space );
  }
  SLIC_ERROR_ROOT( "getMfemDfDp() is only supported for coupling schemes with a ContactFormulation." );
  return nullptr;
}

std::unique_ptr<mfem::HypreParMatrix> getMfemWeightedGapJacobian( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().weighted_gap_jacobian );
  }
  SLIC_ERROR_ROOT( "getMfemWeightedGapJacobian() is only supported for coupling schemes with a ContactFormulation." );
  return nullptr;
}

std::unique_ptr<mfem::HypreParMatrix> getMfemContactPressureJacobian( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF( !cs, "getMfemContactPressureJacobian(): coupling scheme does not exist." );
  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().pressure_jacobian );
  }
  SLIC_ERROR_ROOT( "getMfemContactPressureJacobian() requires a contact formulation." );
  return nullptr;
}

std::unique_ptr<mfem::HypreParMatrix> getMfemWeightedGapJacobian( IndexT cs_id,
                                                                  shared::MemorySpace destination_memory_space )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    return copyResultMatrix( cs->getContactFormulationResult().weighted_gap_jacobian, destination_memory_space );
  }
  SLIC_ERROR_ROOT( "getMfemWeightedGapJacobian() is only supported for coupling schemes with a ContactFormulation." );
  return nullptr;
}

void getMfemGap( IndexT cs_id, mfem::Vector& g )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( cs->hasContactFormulation() ) {
    SLIC_ERROR_ROOT( "Contact formulations return nodal gaps through getMfemContactGap()." );
    return;
  }
  SLIC_ERROR_ROOT_IF( !cs->hasMfemSubmeshData(),
                      axom::fmt::format( "Coupling scheme cs_id={0} does not contain MFEM pressure field data. "
                                         "Create the coupling scheme using registerMfemCouplingScheme() and set the "
                                         "enforcement_method to LAGRANGE_MULTIPLIER to set the gap vector.",
                                         cs_id ) );
  cs->getMfemSubmeshData()->GetSubmeshGap( g );
}

mfem::HypreParVector getMfemContactGap( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasContactFormulation(), "Coupling scheme does not contain a contact formulation." );
  const auto& gap = cs->getContactFormulationResult().gap;
  if ( !gap ) {
    SLIC_ERROR_ROOT( "No nodal contact gap is available." );
    return {};
  }
  return copyResultVector( *gap, shared::ParVectorView::memorySpaceOf( *gap ) );
}

mfem::HypreParVector getMfemContactGap( IndexT cs_id, shared::MemorySpace destination_memory_space )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  SLIC_ERROR_ROOT_IF( !cs->hasContactFormulation(), "Coupling scheme does not contain a contact formulation." );
  const auto& gap = cs->getContactFormulationResult().gap;
  if ( !gap ) {
    SLIC_ERROR_ROOT( "No nodal contact gap is available." );
    return {};
  }
  return copyResultVector( *gap, destination_memory_space );
}

mfem::ParGridFunction& getMfemPressure( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );

  if ( !cs->hasMfemSubmeshData() && cs->getContactMethod() == ENERGY_MORTAR &&
       cs->getEnforcementMethod() == LAGRANGE_MULTIPLIER &&
       cs->getParameters().enforcement_location == EnforcementLocation::Nodal ) {
    // The caller may initialize LM pressure before the first update. Preparing that input creates its field and
    // transfer data without constructing the contact formulation.
    cs->getContactMultiplier();
  }
  SLIC_ERROR_ROOT_IF( !cs->hasMfemSubmeshData(),
                      axom::fmt::format( "Coupling scheme cs_id={0} does not contain MFEM pressure field data. "
                                         "Create the coupling scheme using registerMfemCouplingScheme() and set the "
                                         "enforcement_method to LAGRANGE_MULTIPLIER to access the pressure field.",
                                         cs_id ) );
  return cs->getMfemSubmeshData()->GetSubmeshPressure();
}

mfem::HypreParVector& getMfemContactPressure( IndexT cs_id )
{
  auto cs = CouplingSchemeManager::getInstance().findData( cs_id );
  SLIC_ERROR_ROOT_IF(
      !cs, axom::fmt::format( "Coupling scheme cs_id={0} does not exist. Call tribol::registerMfemCouplingScheme() "
                              "to create a coupling scheme with this cs_id.",
                              cs_id ) );
  if ( cs->getEnforcementMethod() == LAGRANGE_MULTIPLIER &&
       cs->getParameters().enforcement_location == EnforcementLocation::Nodal ) {
    return cs->getContactMultiplier();
  }
  SLIC_ERROR_ROOT_IF( !cs->hasContactFormulation(), "Coupling scheme does not contain a contact formulation." );
  const auto& pressure = cs->getContactFormulationResult().pressure;
  if ( !pressure ) {
    SLIC_ERROR_ROOT( "No nodal contact pressure is available." );
  }
  return *pressure;
}

mfem::HypreParVector getMfemContactPressure( IndexT cs_id, shared::MemorySpace destination_memory_space )
{
  return copyResultVector( getMfemContactPressure( cs_id ), destination_memory_space );
}

void updateMfemParallelDecomposition( int n_ranks, bool force_new_redecomp )
{
  for ( auto& cs_pair : CouplingSchemeManager::getInstance() ) {
    auto& cs = cs_pair.second;

    // update redecomp meshes if supplied mfem data
    if ( cs.hasMfemData() ) {
      auto mfem_data = cs.getMfemMeshData();
      ArrayT<int> mesh_ids{ 2, 2 };
      mesh_ids[0] = mfem_data->GetMesh1ID();
      mesh_ids[1] = mfem_data->GetMesh2ID();
      // NOTE: effective binning proximity must be computed independently here, since, in general,
      // CouplingScheme::init() hasn't been called yet
      auto effective_binning_proximity = cs.getParameters().binning_proximity_scale;
      if ( mfem_data->GetLORFactor() > 1 ) {
        effective_binning_proximity *= static_cast<RealT>( mfem_data->GetLORFactor() );
      }
      auto residual_gap = cs.getParameters().residual_gap;
      if ( cs.getParameters().enable_timestep_vote && cs.getParameters().timestep_criteria.requiresElementThickness() &&
           !mfem_data->HasElemThickness() ) {
        mfem_data->ComputeElementThicknesses();
      }
      // creates a new redecomp mesh based on updated coordinates (if criteria is met) and updates transfer operators
      // and displacement, velocity, and response grid functions based on new redecomp mesh
      auto new_redecomp =
          mfem_data->UpdateMfemMeshData( effective_binning_proximity, n_ranks, force_new_redecomp, residual_gap );
      auto coord_ptrs = mfem_data->GetRedecompCoordsPtrs();

      registerMesh( mesh_ids[0], mfem_data->GetMesh1NE(), mfem_data->GetNumNodes(), mfem_data->GetMesh1Conn(),
                    mfem_data->GetElemType(), mfem_data->GetFaceOrder(), coord_ptrs[0], coord_ptrs[1], coord_ptrs[2],
                    mfem_data->GetMemorySpace() );
      registerMesh( mesh_ids[1], mfem_data->GetMesh2NE(), mfem_data->GetNumNodes(), mfem_data->GetMesh2Conn(),
                    mfem_data->GetElemType(), mfem_data->GetFaceOrder(), coord_ptrs[0], coord_ptrs[1], coord_ptrs[2],
                    mfem_data->GetMemorySpace() );

      // Mesh registration replaces MeshData objects; direct formulation calls must use the replacements.
      cs.setMeshPointers();

      auto f_ptrs = mfem_data->GetRedecompResponsePtrs();
      registerNodalResponse( mesh_ids[0], f_ptrs[0], f_ptrs[1], f_ptrs[2] );
      registerNodalResponse( mesh_ids[1], f_ptrs[0], f_ptrs[1], f_ptrs[2] );
      if ( mfem_data->HasVelocity() ) {
        auto v_ptrs = mfem_data->GetRedecompVelocityPtrs();
        registerNodalVelocities( mesh_ids[0], v_ptrs[0], v_ptrs[1], v_ptrs[2] );
        registerNodalVelocities( mesh_ids[1], v_ptrs[0], v_ptrs[1], v_ptrs[2] );
      }
      if ( mfem_data->HasInverseMass() ) {
        auto inv_m_ptrs = mfem_data->GetRedecompInverseMassPtrs();
        registerNodalInverseMass( mesh_ids[0], inv_m_ptrs[0], inv_m_ptrs[1], inv_m_ptrs[2] );
        registerNodalInverseMass( mesh_ids[1], inv_m_ptrs[0], inv_m_ptrs[1], inv_m_ptrs[2] );
      }
      if ( mfem_data->HasElemThickness() ) {
        registerRealElementField( mesh_ids[0], ELEMENT_THICKNESS, mfem_data->GetRedecompElemThickness1() );
        registerRealElementField( mesh_ids[1], ELEMENT_THICKNESS, mfem_data->GetRedecompElemThickness2() );
      }
      if ( mfem_data->HasReferenceCoords() ) {
        auto xref_ptrs = mfem_data->GetRedecompReferenceCoordsPtrs();
        registerNodalReferenceCoords( mesh_ids[0], xref_ptrs[0], xref_ptrs[1], xref_ptrs[2] );
        registerNodalReferenceCoords( mesh_ids[1], xref_ptrs[0], xref_ptrs[1], xref_ptrs[2] );
      }
      if ( cs.hasMfemSubmeshData() ) {
        SLIC_ERROR_ROOT_IF( cs.getContactModel() != FRICTIONLESS, "Only frictionless contact is supported." );
        SLIC_ERROR_ROOT_IF( cs.getContactMethod() != SINGLE_MORTAR && cs.getContactMethod() != ENERGY_MORTAR,
                            "Only single mortar or ENERGY_MORTAR contact is supported." );
        auto submesh_data = cs.getMfemSubmeshData();
        // updates submesh-native grid functions and transfer operators on
        // the new redecomp mesh
        submesh_data->UpdateMfemSubmeshData( mfem_data->GetRedecompMesh(), new_redecomp );
        if ( cs.getContactMethod() == SINGLE_MORTAR ) {
          // Legacy single mortar reads gap and pressure through MeshData. Contact formulations return their outputs
          // directly and do not write these redecomposed fields.
          const auto nonmortar_mesh_id = mesh_ids[1];
          auto g_ptrs = submesh_data->GetRedecompGapPtrs();
          registerMortarGaps( nonmortar_mesh_id, g_ptrs[0] );
          auto p_ptrs = submesh_data->GetRedecompPressurePtrs();
          registerMortarPressures( nonmortar_mesh_id, p_ptrs[0] );
        }
      }
      if ( cs.hasMfemJacobianData() && new_redecomp ) {
        cs.getMfemJacobianData()->UpdateJacobianXfer();
      }
      auto& penalty_opts = cs.getEnforcementOptions().penalty_options;
      if ( penalty_opts.kinematic_calc_set ) {
        if ( penalty_opts.kinematic_calculation == KINEMATIC_ELEMENT ) {
          if ( !mfem_data->HasElemThickness() ) {
            SLIC_ERROR_ROOT( "No element thickness data available. Call setMfemKinematicElementPenalty()." );
          }
          if ( !mfem_data->HasMaterialModulus() ) {
            SLIC_ERROR_ROOT(
                "Material modulus is missing on the active mesh. Call setMfemKinematicElementPenalty() "
                "or updateMfemMaterialModulus() after changing the LOR refinement factor." );
          } else {
            registerRealElementField( mesh_ids[0], BULK_MODULUS, mfem_data->GetRedecompMaterialModulus1() );
            registerRealElementField( mesh_ids[1], BULK_MODULUS, mfem_data->GetRedecompMaterialModulus2() );
          }
        } else if ( penalty_opts.kinematic_calculation == KINEMATIC_CONSTANT ) {
          SLIC_ERROR_ROOT_IF(
              !mfem_data->GetMesh1KinematicConstantPenalty() || !mfem_data->GetMesh2KinematicConstantPenalty(),
              "Penalty parameters have not been set.  Call setMfemKinematicConstantPenalty()." );
          setKinematicConstantPenalty( mesh_ids[0], *mfem_data->GetMesh1KinematicConstantPenalty() );
          setKinematicConstantPenalty( mesh_ids[1], *mfem_data->GetMesh2KinematicConstantPenalty() );
        }
        if ( mfem_data->GetMesh1KinematicPenaltyScale() ) {
          setPenaltyScale( mesh_ids[0], *mfem_data->GetMesh1KinematicPenaltyScale() );
        }
        if ( mfem_data->GetMesh2KinematicPenaltyScale() ) {
          setPenaltyScale( mesh_ids[1], *mfem_data->GetMesh2KinematicPenaltyScale() );
        }
      }
      if ( penalty_opts.rate_calc_set ) {
        if ( penalty_opts.rate_calculation == RATE_CONSTANT ) {
          SLIC_ERROR_ROOT_IF( !mfem_data->GetMesh1RateConstantPenalty() || !mfem_data->GetMesh2RateConstantPenalty(),
                              "Rate penalty values have not been set.  Call setMfemRateConstantPenalty()." );
          setRateConstantPenalty( mesh_ids[0], *mfem_data->GetMesh1RateConstantPenalty() );
          setRateConstantPenalty( mesh_ids[1], *mfem_data->GetMesh2RateConstantPenalty() );
        } else if ( penalty_opts.rate_calculation == RATE_PERCENT ) {
          SLIC_ERROR_ROOT_IF( !mfem_data->GetMesh1RatePercentPenalty() || !mfem_data->GetMesh2RatePercentPenalty(),
                              "Rate penalty values have not been set.  Call setMfemRatePercentPenalty()." );
          setRatePercentPenalty( mesh_ids[0], *mfem_data->GetMesh1RatePercentPenalty() );
          setRatePercentPenalty( mesh_ids[1], *mfem_data->GetMesh2RatePercentPenalty() );
        }
      }
      if ( cs.getContactModel() == VISCOUS_TANGENTIAL ) {
        SLIC_ERROR_ROOT_IF(
            !mfem_data->GetMesh1ViscousDampingCoeff() || !mfem_data->GetMesh2ViscousDampingCoeff(),
            "Tangential viscous damping coefficients have not been set.  Call setMfemViscousDampingCoeff()." );
        setViscousDampingCoeff( mesh_ids[0], *mfem_data->GetMesh1ViscousDampingCoeff() );
        setViscousDampingCoeff( mesh_ids[1], *mfem_data->GetMesh2ViscousDampingCoeff() );
      }
    }
  }
}

void saveRedecompMesh( int output_id )
{
  for ( auto& cs_pair : CouplingSchemeManager::getInstance() ) {
    auto& cs = cs_pair.second;

    if ( cs.hasMfemData() ) {
      auto mfem_data = cs.getMfemMeshData();
      auto& redecomp_mesh = mfem_data->GetRedecompMesh();
      std::string dc_name( "redecomp_cs" + std::to_string( cs_pair.first ) + "_id" + std::to_string( output_id ) +
                           "_rank" + std::to_string( redecomp_mesh.getMPIUtility().MyRank() ) );
      mfem::VisItDataCollection visit_datacoll( dc_name, &redecomp_mesh );
      visit_datacoll.RegisterField( "pos", redecomp_mesh.GetNodes() );
      visit_datacoll.Save();
    }
  }
}

}  // namespace tribol

#endif /* BUILD_REDECOMP */
