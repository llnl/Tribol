// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#include "tribol/mesh/CouplingScheme.hpp"

// C++ includes
#include <cmath>

// MFEM includes
#include "mfem.hpp"

// Axom includes
#include "axom/slic/core/MessageLevel.hpp"
#include "axom/slic/interface/slic.hpp"
#include "axom/slic/interface/slic_macros.hpp"

// Tribol includes
#include "tribol/common/ExecModel.hpp"
#include "tribol/common/LoopExec.hpp"
#include "tribol/common/Atomics.hpp"
#include "tribol/geom/ElementNormal.hpp"
#include "tribol/mesh/MethodCouplingData.hpp"
#include "tribol/mesh/InterfacePairs.hpp"
#include "tribol/utils/ContactPlaneOutput.hpp"
#include "tribol/utils/Math.hpp"
#include "tribol/search/InterfacePairFinder.hpp"
#include "tribol/common/Parameters.hpp"
#include "tribol/physics/CommonPlane.hpp"
#include "tribol/physics/Physics.hpp"
#include "tribol/physics/ContactFormulationFactory.hpp"
#include "tribol/physics/timestep/TimestepCalculator.hpp"

#include "tribol/integ/FE.hpp"
#include "tribol/integ/Integration.hpp"
namespace tribol {

//------------------------------------------------------------------------------
// INTERNAL HELPER METHODS
//------------------------------------------------------------------------------
namespace {

//------------------------------------------------------------------------------
inline bool validMeshID( IndexT mesh_id )
{
  MeshManager& meshManager = MeshManager::getInstance();
  return ( mesh_id == ANY_MESH ) || meshManager.findData( mesh_id );
}

} /* end anonymous namespace */

//------------------------------------------------------------------------------
// Struct implementation for CouplingSchemeErrors
//------------------------------------------------------------------------------
void CouplingSchemeErrors::printModeErrors()
{
  switch ( this->cs_mode_error ) {
    case INVALID_MODE: {
      SLIC_WARNING_ROOT( "The specified ContactMode is invalid." );
      break;
    }
    case NO_MODE_IMPLEMENTATION: {
      SLIC_WARNING_ROOT( "The specified ContactMode has no implementation." );
      break;
    }
    case NO_MODE_ERROR: {
      break;
    }
    default:
      break;
  }  // end switch over mode errors
}  // end CouplingSchemeErrors::printModeErrors()

//------------------------------------------------------------------------------
void CouplingSchemeErrors::printCaseErrors()
{
  switch ( this->cs_case_error ) {
    case INVALID_CASE: {
      SLIC_WARNING_ROOT( "The specified ContactCase is invalid." );
      break;
    }
    case NO_CASE_IMPLEMENTATION: {
      SLIC_WARNING_ROOT( "The specified ContactCase has no implementation." );
      break;
    }
    case INVALID_CASE_DATA: {
      SLIC_WARNING_ROOT( "The specified ContactCase has invalid data. "
                         << "AUTO contact requires element thickness registration." );
      break;
    }
    case NO_CASE_ERROR: {
      break;
    }
    default:
      break;
  }  // end switch over case errors
}  // end CouplingSchemeErrors::printCaseErrors()

//------------------------------------------------------------------------------
void CouplingSchemeErrors::printMethodErrors()
{
  switch ( this->cs_method_error ) {
    case INVALID_ELEMENT_TYPE: {
      SLIC_WARNING_ROOT( "The specified element type is invalid." );
      break;
    }
    case INVALID_METHOD: {
      SLIC_WARNING_ROOT( "The specified ContactMethod is invalid." );
      break;
    }
    case NO_METHOD_IMPLEMENTATION: {
      SLIC_WARNING_ROOT( "The specified ContactMethod has no implementation." );
      break;
    }
    case DIFFERENT_FACE_TYPES: {
      SLIC_WARNING_ROOT( "The specified ContactMethod does not support different face types." );
      break;
    }
    case SAME_MESH_IDS: {
      SLIC_WARNING_ROOT( "The specified ContactMethod cannot be used in coupling schemes with identical mesh IDs." );
      break;
    }
    case SAME_MESH_IDS_INVALID_DIM: {
      SLIC_WARNING_ROOT( "The specified ContactMethod is not implemented for the problem dimension and "
                         << "cannot be used in coupling schemes with identical mesh IDs." );
      break;
    }
    case INVALID_DIM: {
      SLIC_WARNING_ROOT( "The specified ContactMethod is not implemented for the problem dimension." );
      break;
    }
    case NULL_NODAL_RESPONSE: {
      SLIC_WARNING_ROOT( "User must call tribol::registerNodalResponse() for each mesh to use this ContactMethod." );
      break;
    }
    case NULL_REFERENCE_COORDS: {
      SLIC_WARNING_ROOT(
          "User must call tribol::registerNodalReferenceCoords() for one or both meshes per registered "
          "ContactMethod." );
      break;
    }
    case NO_METHOD_ERROR: {
      break;
    }
    default:
      break;
  }  // end switch over method errors
}  // end CouplingSchemeErrors::printMethodErrors()

//------------------------------------------------------------------------------
void CouplingSchemeErrors::printModelErrors()
{
  switch ( this->cs_model_error ) {
    case INVALID_MODEL: {
      SLIC_WARNING_ROOT( "The specified ContactModel is invalid." );
      break;
    }
    case NO_MODEL_IMPLEMENTATION: {
      SLIC_WARNING_ROOT( "The specified ContactModel has no implementation." );
      break;
    }
    case NO_MODEL_IMPLEMENTATION_FOR_REGISTERED_METHOD: {
      SLIC_WARNING_ROOT( "The specified ContactModel has no implementation for the registered ContactMethod." );
      break;
    }
    case NO_MODEL_ERROR: {
      break;
    }
    default:
      break;
  }  // end switch over model errors
}  // end CouplingSchemeErrors::printModelErrors()

//------------------------------------------------------------------------------
void CouplingSchemeErrors::printEnforcementErrors()
{
  switch ( this->cs_enforcement_error ) {
    case INVALID_ENFORCEMENT: {
      SLIC_WARNING_ROOT( "The specified EnforcementMethod is invalid." );
      break;
    }
    case INVALID_ENFORCEMENT_FOR_REGISTERED_METHOD: {
      SLIC_WARNING_ROOT( "The specified EnforcementMethod is invalid for the registered ContactMethod." );
      break;
    }
    case INVALID_ENFORCEMENT_OPTION: {
      SLIC_WARNING_ROOT( "The specified enforcement option is invalid." );
      break;
    }
    case OPTIONS_NOT_SET: {
      SLIC_WARNING_ROOT( "User must call 'tribol::set<EnforcementMethod>Options(..)' to set options for "
                         << "registered EnforcementMethod." );
      break;
    }
    case NO_ENFORCEMENT_IMPLEMENTATION: {
      SLIC_WARNING_ROOT( "The specified enforcement option has no implementation." );
      break;
    }
    case NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_METHOD: {
      SLIC_WARNING_ROOT( "The specified enforcement option has no implementation for the registered ContactMethod." );
      break;
    }
    case NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_OPTION: {
      SLIC_WARNING_ROOT(
          "The specified enforcement option has no implementation for the specified EnforcementMethod." );
      break;
    }
    case NO_ENFORCEMENT_ERROR: {
      break;
    }
    default:
      break;
  }  // end switch over enforcement errors
}  // end CouplingSchemeErrors::printEnforcementErrors()

//------------------------------------------------------------------------------
void CouplingSchemeErrors::printEnforcementDataErrors()
{
  switch ( this->cs_enforcement_data_error ) {
    case ERROR_IN_REGISTERED_ENFORCEMENT_DATA: {
      SLIC_WARNING_ROOT( "Error in registered enforcement data; see warnings." );
      break;
    }
    case NO_ENFORCEMENT_DATA_ERROR: {
      break;
    }
    default:
      break;
  }  // end switch over enforcement data errors
}  // end CouplingSchemeErrors::printEnforcementDataErrors()

//------------------------------------------------------------------------------
void CouplingSchemeErrors::printExecutionModeErrors()
{
  switch ( this->cs_execution_mode_error ) {
    case ExecutionModeError::NON_MATCHING_MEMORY_SPACE: {
      SLIC_WARNING_ROOT( "Memory spaces for meshes do not match; see warnings." );
      break;
    }
    case ExecutionModeError::BAD_MODE_FOR_MEMORY_SPACE: {
      SLIC_WARNING_ROOT( "Memory space is not compatible with execution mode; see warnings." );
      break;
    }
    case ExecutionModeError::INCOMPATIBLE_METHOD: {
      SLIC_WARNING_ROOT( "Contact method not compatible with execution mode; see warnings." );
      break;
    }
    default:
      break;
  }  // end switch over execution mode errors
}  // end CouplingSchemeErrors::printExecutionModeErrors()

//------------------------------------------------------------------------------
// Struct implementation for CouplingSchemeInfo
//------------------------------------------------------------------------------
void CouplingSchemeInfo::printCaseInfo()
{
  switch ( this->cs_case_info ) {
    case SPECIFYING_NO_SLIDING_WITH_REGISTERED_MODE: {
      SLIC_DEBUG_ROOT( "Overriding with ContactCase=NO_SLIDING with registered ContactMode." );
      break;
    }
    case SPECIFYING_NO_SLIDING_WITH_REGISTERED_METHOD: {
      SLIC_DEBUG_ROOT( "Overriding with ContactCase=NO_SLIDING with registered ContactMethod." );
      break;
    }
    case SPECIFYING_NONE_WITH_REGISTERED_METHOD: {
      SLIC_DEBUG_ROOT( "Overriding with ContactCase=NO_CASE with registered ContactMethod." );
      break;
    }
    case NO_CASE_INFO: {
      break;
    }
    default:
      break;
  }  // end switch over case info
}  // end CouplingSchemeInfo::printCaseInfo()

//------------------------------------------------------------------------------
void CouplingSchemeInfo::printExecutionModeInfo()
{
  switch ( this->cs_execution_mode_info ) {
    case ExecutionModeInfo::NONOPTIMAL_MODE_FOR_MEMORY_SPACE: {
      SLIC_WARNING_ROOT( "Execution mode is not optimal for memory space; see warnings." );
      break;
    }
    default:
      break;
  }  // end switch over execution mode info
}  // end CouplingSchemeInfo::printExecutionModeInfo()

//------------------------------------------------------------------------------
void CouplingSchemeInfo::printEnforcementInfo()
{
  switch ( this->cs_enforcement_info ) {
    case SPECIFYING_NULL_ENFORCEMENT_WITH_REGISTERED_METHOD: {
      SLIC_DEBUG_ROOT( "Overriding with EnforcementMethod=NULL_ENFORCEMENT with registered ContactMethod." );
      break;
    }
    case NO_ENFORCEMENT_INFO: {
      break;
    }
    default:
      break;
  }  // end switch over enforcement info
}  // end CouplingSchemeInfo::printEnforcementInfo()

//------------------------------------------------------------------------------
// CouplingScheme class implementation
//------------------------------------------------------------------------------

//------------------------------------------------------------------------------
CouplingScheme::CouplingScheme( IndexT cs_id, IndexT mesh_id1, IndexT mesh_id2, int contact_mode, int contact_case,
                                int contact_method, int contact_model, int enforcement_method, int binning_method,
                                ExecutionMode given_exec_mode )
    : m_id( cs_id ),
      m_mesh_id1( mesh_id1 ),
      m_mesh_id2( mesh_id2 ),
      m_given_exec_mode( given_exec_mode ),
      m_exec_mode( given_exec_mode ),
      m_numTotalNodes( 0 ),
      m_fixedBinning( false ),
      m_isBinned( false ),
      m_isTied( false ),
      m_methodData( nullptr )
{
  // error sanity checks
  SLIC_ERROR_ROOT_IF( mesh_id1 == ANY_MESH, "mesh_id1 cannot be set to ANY_MESH" );
  SLIC_ERROR_ROOT_IF( !validMeshID( m_mesh_id1 ), "invalid mesh_id1=" << mesh_id1 );
  SLIC_ERROR_ROOT_IF( !validMeshID( m_mesh_id2 ), "invalid mesh_id2=" << mesh_id2 );

  SLIC_ERROR_ROOT_IF( !in_range( contact_mode, NUM_CONTACT_MODES ), "invalid contact_mode=" << contact_mode );
  SLIC_ERROR_ROOT_IF( !in_range( contact_method, NUM_CONTACT_METHODS ), "invalid contact_method=" << contact_method );
  SLIC_ERROR_ROOT_IF( !in_range( contact_model, NUM_CONTACT_MODELS ), "invalid contact_model=" << contact_model );
  SLIC_ERROR_ROOT_IF( !in_range( enforcement_method, NUM_ENFORCEMENT_METHODS ),
                      "invalid enforcement_method=" << enforcement_method );
  SLIC_ERROR_ROOT_IF( !in_range( binning_method, NUM_BINNING_METHODS ), "invalid binning_method=" << binning_method );

  m_contactMode = static_cast<ContactMode>( contact_mode );
  m_contactCase = static_cast<ContactCase>( contact_case );
  m_contactMethod = static_cast<ContactMethod>( contact_method );
  m_contactModel = static_cast<ContactModel>( contact_model ),
  m_enforcementMethod = static_cast<EnforcementMethod>( enforcement_method );
  m_binningMethod = static_cast<BinningMethod>( binning_method );
  if ( m_contactMethod == ENERGY_MORTAR ) {
    m_formulation_state = ContactFormulationState::NeedsBuild;
  }

  m_couplingSchemeErrors.cs_mode_error = NO_MODE_ERROR;
  m_couplingSchemeErrors.cs_case_error = NO_CASE_ERROR;
  m_couplingSchemeErrors.cs_method_error = NO_METHOD_ERROR;
  m_couplingSchemeErrors.cs_model_error = NO_MODEL_ERROR;
  m_couplingSchemeErrors.cs_enforcement_error = NO_ENFORCEMENT_ERROR;

  m_couplingSchemeInfo.cs_case_info = NO_CASE_INFO;
  m_couplingSchemeInfo.cs_enforcement_info = NO_ENFORCEMENT_INFO;

  m_loggingLevel = LoggingLevel::Undefined;

}  // end CouplingScheme::CouplingScheme()

//------------------------------------------------------------------------------
const ContactPlanePair& CouplingScheme::getContactPlanePair( IndexT id ) const
{
  switch ( this->m_contactMethod ) {
    case COMMON_PLANE: {
      return m_cg_pairs.getCommonPlane( id );
      break;
    }
    case MORTAR_WEIGHTS:
    case SINGLE_MORTAR: {
      return m_cg_pairs.getMortarPlane( id );
      break;
    }
    case ALIGNED_MORTAR: {
      return m_cg_pairs.getAlignedMortarPlane( id );
      break;
    }
    default: {
      // won't get here, but just return something to suppress warnings
      return m_cg_pairs.getMortarPlane( id );
      break;
    }
  }  // end switch
}

//------------------------------------------------------------------------------
bool CouplingScheme::setMeshPointers()
{
  // verify meshes exist and set pointers to meshes
  MeshManager& meshManager = MeshManager::getInstance();
  if ( !meshManager.findData( this->m_mesh_id1 ) || !meshManager.findData( this->m_mesh_id2 ) ) {
    SLIC_WARNING_ROOT( "Please register meshes for coupling scheme, " << this->m_id << "." );
    return false;
  }

  this->m_mesh1 = &MeshManager::getInstance().at( this->m_mesh_id1 );
  this->m_mesh2 = &MeshManager::getInstance().at( this->m_mesh_id2 );

  return true;
}

//------------------------------------------------------------------------------
bool CouplingScheme::isValidCouplingScheme()
{
  bool valid{ true };

  if ( !setMeshPointers() ) {
    return false;
  }

  // set boolean for null meshes
  this->m_nullMeshes = this->m_mesh1->numberOfElements() <= 0 || this->m_mesh2->numberOfElements() <= 0;

  // check for invalid mesh topology matches in a coupling scheme
  if ( this->m_mesh1->getElementType() != this->m_mesh2->getElementType() ) {
    SLIC_WARNING_ROOT( "Coupling scheme " << this->m_id << " does not support meshes with "
                                          << "different surface element types." );
    this->m_mesh1->isMeshValid() = false;
    this->m_mesh2->isMeshValid() = false;
  }

  // check for invalid meshes. A mesh could be deemed invalid when registered.
  if ( !this->m_mesh1->isMeshValid() || !this->m_mesh2->isMeshValid() ) {
    return false;
  }

  // check valid contact mode. Not all modes have an implementation
  if ( !this->isValidMode() ) {
    this->m_couplingSchemeErrors.printModeErrors();
    valid = false;
  }

  // TODO check whether info should be printed before
  // errors in case AUTO needs to be change to NO_CASE
  // and the check on element thickness needs to be modified
  if ( !this->isValidCase() ) {
    this->m_couplingSchemeErrors.printCaseErrors();
    valid = false;
  } else {
    // print reasons why case may have been modified
    this->m_couplingSchemeInfo.printCaseInfo();
  }

  if ( !this->isValidMethod() ) {
    this->m_couplingSchemeErrors.printMethodErrors();
    valid = false;
  }

  if ( !this->isValidModel() ) {
    this->m_couplingSchemeErrors.printModelErrors();
    valid = false;
  }

  switch ( this->checkExecutionModeData() ) {
    case 1:
      this->m_couplingSchemeErrors.printExecutionModeErrors();
      valid = false;
      break;
    case 2:
      this->m_couplingSchemeInfo.printExecutionModeInfo();
      break;
    default:
      // no info or error messages
      break;
  }

  if ( !this->isValidEnforcement() ) {
    this->m_couplingSchemeErrors.printEnforcementErrors();
    valid = false;
  } else if ( this->checkEnforcementData() != 0 ) {
    this->m_couplingSchemeErrors.printEnforcementDataErrors();
    valid = false;
  }

  return valid;
}  // end CouplingScheme::isValidCouplingScheme()

//------------------------------------------------------------------------------
bool CouplingScheme::isValidMode()
{
  // check if contactMode is not an existing option
  if ( !in_range( this->m_contactMode, NUM_CONTACT_MODES ) ) {
    this->m_couplingSchemeErrors.cs_mode_error = INVALID_MODE;
    return false;
  } else if ( this->m_contactMode != SURFACE_TO_SURFACE && this->m_contactMode != SURFACE_TO_SURFACE_CONFORMING ) {
    this->m_couplingSchemeErrors.cs_mode_error = NO_MODE_IMPLEMENTATION;
    return false;
  } else {
    this->m_couplingSchemeErrors.cs_mode_error = NO_MODE_ERROR;
  }
  return true;
}  // end CouplingScheme::isValidMode()

//------------------------------------------------------------------------------
bool CouplingScheme::isValidCase()
{
  // set to no error until otherwise noted
  this->m_couplingSchemeErrors.cs_case_error = NO_CASE_ERROR;
  bool isValid = true;  // pre-set to a valid case

  // check if contactCase is not an existing option
  if ( !in_range( this->m_contactCase, NUM_CONTACT_CASES ) ) {
    this->m_couplingSchemeErrors.cs_case_error = INVALID_CASE;
    isValid = false;
  }

  // modify incompatible case with SURFACE_TO_SURFACE_CONFORMING to
  // NO_SLIDING
  if ( this->m_contactMode == SURFACE_TO_SURFACE_CONFORMING && this->m_contactCase != NO_SLIDING ) {
    this->m_couplingSchemeInfo.cs_case_info = SPECIFYING_NO_SLIDING_WITH_REGISTERED_MODE;
    this->m_contactCase = NO_SLIDING;
  }

  // make sure NO_SLIDING case is specified with ALIGNED_MORTAR
  if ( this->m_contactMethod == ALIGNED_MORTAR && this->m_contactCase != NO_SLIDING ) {
    this->m_couplingSchemeInfo.cs_case_info = SPECIFYING_NO_SLIDING_WITH_REGISTERED_METHOD;
    this->m_contactCase = NO_SLIDING;
  }

  // catch invalid case with SINGLE_MORTAR and MORTAR_WEIGHTS and switch
  // case to NONE (no case required).
  if ( ( this->m_contactMethod == SINGLE_MORTAR || this->m_contactMethod == MORTAR_WEIGHTS ) &&
       ( this->m_contactCase != NO_CASE && this->m_contactCase != NO_SLIDING ) ) {
    this->m_couplingSchemeInfo.cs_case_info = SPECIFYING_NONE_WITH_REGISTERED_METHOD;
    this->m_contactCase = NO_CASE;
  }

  if ( this->m_contactMethod == COMMON_PLANE ) {
    switch ( this->m_contactCase ) {
      case AUTO: {
        // enable auto-contact specific checks through boolean, and check to
        // make sure element thicknesses have been registered for auto-contact
        // length scale calculations
        this->m_parameters.auto_contact_check = true;

        if ( !this->m_mesh1->getElementData().m_is_element_thickness_set ||
             !this->m_mesh2->getElementData().m_is_element_thickness_set ) {
          this->m_couplingSchemeErrors.cs_case_error = INVALID_CASE_DATA;
          isValid = false;
        }
        break;
      }
      case TIED_FULL: {
        // uncomment when there is an implementation
        // this->m_parameters.auto_contact_check = false;
        this->m_couplingSchemeErrors.cs_case_error = NO_CASE_IMPLEMENTATION;
        isValid = false;
        break;
      }
      default:
        this->m_parameters.auto_contact_check = false;
    }  // end switch on case
  }  // end if check on common-plane

  return isValid;
}  // end CouplingScheme::isValidCase()

//------------------------------------------------------------------------------
bool CouplingScheme::isValidMethod()
{
  ////////////////////////
  //        NOTE        //
  ////////////////////////
  // Any new method has to be added as a case in the switch statement, even
  // if there are no specific checks, otherwise Tribol will error out assuming
  // that there is no implementation for a method in the ContactMethod enum list

  // check if contactMethod is not an existing option
  if ( !in_range( this->m_contactMethod, NUM_CONTACT_METHODS ) ) {
    this->m_couplingSchemeErrors.cs_method_error = INVALID_METHOD;
    return false;
  }

  int dim = this->spatialDim();

  // check all methods for basic validity issues for non-null meshes
  if ( !this->m_nullMeshes ) {
    if ( ( this->m_mesh1->getElementType() != EDGE && this->m_mesh1->getElementType() != QUAD &&
           this->m_mesh1->getElementType() != TRIANGLE ) ||
         ( this->m_mesh2->getElementType() != EDGE && this->m_mesh2->getElementType() != QUAD &&
           this->m_mesh2->getElementType() != TRIANGLE ) ) {
      this->m_couplingSchemeErrors.cs_method_error = INVALID_ELEMENT_TYPE;
      return false;
    }

    if ( this->m_contactMethod == ALIGNED_MORTAR || this->m_contactMethod == MORTAR_WEIGHTS ||
         this->m_contactMethod == SINGLE_MORTAR ) {
      if ( this->m_mesh1->numberOfNodesPerElement() != this->m_mesh2->numberOfNodesPerElement() ) {
        this->m_couplingSchemeErrors.cs_method_error = DIFFERENT_FACE_TYPES;
        return false;
      }
      if ( this->m_mesh_id1 == this->m_mesh_id2 ) {
        this->m_couplingSchemeErrors.cs_method_error = SAME_MESH_IDS;
        if ( dim != 3 ) {
          this->m_couplingSchemeErrors.cs_method_error = SAME_MESH_IDS_INVALID_DIM;
        }
        return false;
      }

      if ( dim != 3 ) {
        this->m_couplingSchemeErrors.cs_method_error = INVALID_DIM;
        return false;
      }
    } else if ( this->m_contactMethod == COMMON_PLANE ) {
      // check for different face types. This is not yet supported
      if ( this->m_mesh1->numberOfNodesPerElement() != this->m_mesh2->numberOfNodesPerElement() ) {
        this->m_couplingSchemeErrors.cs_method_error = DIFFERENT_FACE_TYPES;
        return false;
      }
    }  // end switch on contact method
    else {
      // if we are here there may be a method with no implementation.
      // See note at top of routine.
      this->m_couplingSchemeErrors.cs_method_error = NO_METHOD_IMPLEMENTATION;
      return false;
    }

    if ( this->m_contactMethod == ALIGNED_MORTAR || this->m_contactMethod == SINGLE_MORTAR ||
         this->m_contactMethod == COMMON_PLANE ) {
      if ( this->m_mesh1->numberOfElements() > 0 && !this->m_mesh1->getNodalFields().m_is_nodal_response_set ) {
        this->m_couplingSchemeErrors.cs_method_error = NULL_NODAL_RESPONSE;
        return false;
      }

      if ( this->m_mesh2->numberOfElements() > 0 && !this->m_mesh2->getNodalFields().m_is_nodal_response_set ) {
        this->m_couplingSchemeErrors.cs_method_error = NULL_NODAL_RESPONSE;
        return false;
      }
    }

    if ( this->m_contactMethod == SINGLE_MORTAR && this->m_useEnzyme ) {
      // this is only needed on the nonmortar mesh (def'd as mesh2 for Enzyme mortar method)
      if ( this->m_mesh2->numberOfElements() > 0 && !this->m_mesh2->hasReferencePosition() ) {
        this->m_couplingSchemeErrors.cs_method_error = NULL_REFERENCE_COORDS;
      }
    }
  }  // end if-check on non-null meshes

  // TODO check for nodal displacements for methods that require this data

  // no method error if here
  this->m_couplingSchemeErrors.cs_method_error = NO_METHOD_ERROR;
  return true;

}  // end CouplingScheme::isValidMethod()

//------------------------------------------------------------------------------
bool CouplingScheme::isValidModel()
{
  // Note: add a method check for compatible models when implementing a new
  // method in Tribol

  // check if the m_contactModel is not an existing option
  if ( !in_range( this->m_contactModel, NUM_CONTACT_MODELS ) ) {
    this->m_couplingSchemeErrors.cs_model_error = INVALID_MODEL;
    return false;
  }

  // check for model and method compatibility issues
  switch ( this->m_contactMethod ) {
    case SINGLE_MORTAR:
    case ALIGNED_MORTAR:
    case MORTAR_WEIGHTS: {
      if ( this->m_contactModel != FRICTIONLESS && this->m_contactModel != NULL_MODEL ) {
        this->m_couplingSchemeErrors.cs_model_error = NO_MODEL_IMPLEMENTATION_FOR_REGISTERED_METHOD;
        return false;
      }
      break;
    }

    case COMMON_PLANE: {
      if ( this->m_contactModel != FRICTIONLESS && this->m_contactModel != NULL_MODEL &&
           this->m_contactModel != VISCOUS_TANGENTIAL ) {
        this->m_couplingSchemeErrors.cs_model_error = NO_MODEL_IMPLEMENTATION_FOR_REGISTERED_METHOD;
        return false;
      }
      if ( this->m_contactCase == TIED_NORMAL && this->m_contactModel == ADHESION_SEPARATION_SCALAR_LAW ) {
        this->m_couplingSchemeErrors.cs_model_error = NO_MODEL_IMPLEMENTATION;
        return false;
      }
      break;
    }

    default: {
      // Don't need to add default error/info. Compatibility is driven by existing
      // method implementations, which are checked in isValidMethod()
      break;
    }
  }  // end switch

  this->m_couplingSchemeErrors.cs_model_error = NO_MODEL_ERROR;
  return true;
}  // end isValidModel()

//------------------------------------------------------------------------------
bool CouplingScheme::isValidEnforcement()
{
  // NOTE: Add a method check here for compatible enforcement when adding a
  // new method to Tribol

  // check if the enforcementMethod is not an existing option
  if ( !in_range( this->m_enforcementMethod, NUM_ENFORCEMENT_METHODS ) ) {
    this->m_couplingSchemeErrors.cs_enforcement_error = INVALID_ENFORCEMENT;
    return false;
  }

  // check for invalid method/enforcement compatibility
  switch ( this->m_contactMethod ) {
    case MORTAR_WEIGHTS: {
      // force NULL_ENFORCEMENT for MORTAR_WEIGHTS. Only possible choice
      if ( this->m_enforcementMethod != NULL_ENFORCEMENT ) {
        this->m_couplingSchemeInfo.cs_enforcement_info = SPECIFYING_NULL_ENFORCEMENT_WITH_REGISTERED_METHOD;
        this->m_enforcementMethod = NULL_ENFORCEMENT;
        // don't return
      }
      if ( this->m_enforcementOptions.lm_implicit_options.eval_mode != ImplicitEvalMode::MORTAR_WEIGHTS_EVAL ) {
        // Note, not adding a cs_enforcement_info note here since MORTAR_WEIGHTS only
        // works with this eval mode. This is simply protecting a user from specifying
        // something that doesn't make sense for this specialized 'method'. This does
        // not affect requirements on registered data or output for the user.
        this->m_enforcementOptions.lm_implicit_options.eval_mode = ImplicitEvalMode::MORTAR_WEIGHTS_EVAL;
        // don't return
      }
      if ( this->m_enforcementOptions.lm_implicit_options.sparse_mode != SparseMode::MFEM_LINKED_LIST ) {
        this->m_couplingSchemeErrors.cs_enforcement_error = NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_OPTION;
        return false;
      }
      break;
    }  // end case MORTAR_WEIGHTS

    case ALIGNED_MORTAR:
    case SINGLE_MORTAR: {
      if ( this->m_enforcementMethod == PENALTY ) {
        this->m_couplingSchemeErrors.cs_enforcement_error = NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_METHOD;
        return false;
      } else if ( this->m_enforcementMethod != LAGRANGE_MULTIPLIER ) {
        // Don't change to valid enforcement method. Data required
        // for valid method likely not registered
        this->m_couplingSchemeErrors.cs_enforcement_error = INVALID_ENFORCEMENT_FOR_REGISTERED_METHOD;
        return false;
      } else if ( this->m_enforcementMethod == LAGRANGE_MULTIPLIER ) {
        if ( !this->m_enforcementOptions.lm_implicit_options.enforcement_option_set ) {
          this->m_couplingSchemeErrors.cs_enforcement_error = OPTIONS_NOT_SET;
          return false;
        } else if ( this->m_enforcementOptions.lm_implicit_options.sparse_mode != SparseMode::MFEM_LINKED_LIST &&
                    this->m_enforcementOptions.lm_implicit_options.sparse_mode != SparseMode::MFEM_ELEMENT_DENSE ) {
          this->m_couplingSchemeErrors.cs_enforcement_error = NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_OPTION;
          return false;
        } else if ( this->m_enforcementOptions.lm_implicit_options.eval_mode ==
                    ImplicitEvalMode::MORTAR_WEIGHTS_EVAL ) {
          this->m_couplingSchemeErrors.cs_enforcement_error = NO_ENFORCEMENT_IMPLEMENTATION_FOR_REGISTERED_OPTION;
          return false;
        }
      }
      break;
    }  // end case SINGLE_MORTAR

    case COMMON_PLANE: {
      // check if PENALTY is not chosen. This is the only possible (and foreseeable)
      // choice for COMMON_PLANE
      if ( this->m_enforcementMethod != PENALTY ) {
        this->m_couplingSchemeErrors.cs_enforcement_error = INVALID_ENFORCEMENT_FOR_REGISTERED_METHOD;
        return false;
      } else if ( !this->m_enforcementOptions.penalty_options.constraint_type_set ) {
        this->m_couplingSchemeErrors.cs_enforcement_error = OPTIONS_NOT_SET;
        return false;
      }
      break;
    }

    default: {
      // no default check. These are method driven and method checks are performed
      // in isValidMethod().
      break;
    }
  }  // end switch

  this->m_couplingSchemeErrors.cs_enforcement_error = NO_ENFORCEMENT_ERROR;
  return true;
}  // end CouplingScheme::isValidEnforcement()

//------------------------------------------------------------------------------
int CouplingScheme::checkEnforcementData()
{
  this->m_couplingSchemeErrors.cs_enforcement_data_error = NO_ENFORCEMENT_DATA_ERROR;

  int err = 0;
  switch ( this->m_contactMethod ) {
    case MORTAR_WEIGHTS:
      // no-op for now
      break;
    case ALIGNED_MORTAR:
      // don't break
    case SINGLE_MORTAR: {
      switch ( this->m_enforcementMethod ) {
        case LAGRANGE_MULTIPLIER: {
          // check LM data. Note, this routine is guarded against null-meshes
          if ( this->m_mesh2->checkLagrangeMultiplierData() != 0 )  // nonmortar side only
          {
            this->m_couplingSchemeErrors.cs_enforcement_data_error = ERROR_IN_REGISTERED_ENFORCEMENT_DATA;
            err = 1;
          }
          break;
        }  // end case LAGRANGE_MULTIPLIER
        default:
          // no-op
          break;
      }  // end switch over enforcement method
      break;
    }  // end case SINGLE_MORTAR
    case COMMON_PLANE: {
      switch ( this->m_enforcementMethod ) {
        case PENALTY: {
          // check penalty data. Note, this routine is guarded against null-meshes
          PenaltyEnforcementOptions& pen_enfrc_options = this->m_enforcementOptions.penalty_options;
          if ( this->m_mesh1->checkPenaltyData( pen_enfrc_options, this->m_exec_mode ) != 0 ||
               this->m_mesh2->checkPenaltyData( pen_enfrc_options, this->m_exec_mode ) != 0 ) {
            this->m_couplingSchemeErrors.cs_enforcement_data_error = ERROR_IN_REGISTERED_ENFORCEMENT_DATA;
            err = 1;
          }
          break;
        }  // end case PENALTY
        default:
          // no-op
          break;
      }  // end switch over enforcement method
    }  // end case COMMON_PLANE
    default:
      // no-op
      break;
  }  // end switch on method

  return err;

}  // end CouplingScheme::checkEnforcementData()

//------------------------------------------------------------------------------
int CouplingScheme::checkExecutionModeData()
{
  int err = 0;
  this->m_exec_mode = ExecutionMode::Sequential;
  this->m_couplingSchemeErrors.cs_execution_mode_error = ExecutionModeError::NO_ERROR;
  this->m_couplingSchemeInfo.cs_execution_mode_info = ExecutionModeInfo::NO_INFO;

  if ( this->m_mesh1->getMemorySpace() != this->m_mesh2->getMemorySpace() ) {
    SLIC_WARNING_ROOT( "Coupling scheme " << this->m_id << ": Paired meshes reside in "
                                          << "different memory spaces." );
    this->m_mesh1->isMeshValid() = false;
    this->m_mesh2->isMeshValid() = false;
    this->m_couplingSchemeErrors.cs_execution_mode_error = ExecutionModeError::NON_MATCHING_MEMORY_SPACE;
    err = 1;
    return err;
  }

  switch ( this->m_mesh1->getMemorySpace() ) {
    case MemorySpace::Dynamic:
#ifdef TRIBOL_USE_UMPIRE
      // trust the user here...
      this->m_exec_mode = this->m_given_exec_mode;
      if ( this->m_exec_mode == ExecutionMode::Dynamic ) {
        SLIC_WARNING_ROOT(
            "Dynamic execution with dynamic memory space. "
            "Unable to determine execution mode." );
        this->m_couplingSchemeErrors.cs_execution_mode_error = ExecutionModeError::BAD_MODE_FOR_MEMORY_SPACE;
        err = 1;
      }
#else
      // if we have RAJA but no Umpire, execute serially on host
      this->m_exec_mode = ExecutionMode::Sequential;
#endif
      break;
#ifdef TRIBOL_USE_UMPIRE
    case MemorySpace::Unified:
      // this should be able to run anywhere. let the user decide.
      this->m_exec_mode = this->m_given_exec_mode;
      if ( this->m_exec_mode == ExecutionMode::Dynamic ) {
#if defined( TRIBOL_USE_CUDA )
        SLIC_INFO_ROOT(
            "Dynamic execution with unified memory space. "
            "Assuming CUDA parallel execution." );
        this->m_exec_mode = ExecutionMode::Cuda;
#elif defined( TRIBOL_USE_HIP )
        SLIC_INFO_ROOT(
            "Dynamic execution with unified memory space. "
            "Assuming HIP parallel execution." );
        this->m_exec_mode = ExecutionMode::Hip;
#elif defined( TRIBOL_USE_OPENMP )
        SLIC_INFO_ROOT(
            "Dynamic execution with unified memory space. "
            "Tribol not built with CUDA/HIP support. "
            "Assuming OpenMP parallel execution." );
        this->m_exec_mode = ExecutionMode::OpenMP;
        this->m_couplingSchemeInfo.cs_execution_mode_info = ExecutionModeInfo::NONOPTIMAL_MODE_FOR_MEMORY_SPACE;
        err = 2;
#else
        SLIC_INFO_ROOT(
            "Dynamic execution with unified memory space. "
            "Tribol not built with CUDA/HIP/OpenMP support. "
            "Assuming sequential execution." );
        this->m_exec_mode = ExecutionMode::Sequential;
        this->m_couplingSchemeInfo.cs_execution_mode_info = ExecutionModeInfo::NONOPTIMAL_MODE_FOR_MEMORY_SPACE;
        err = 2;
#endif
      }
      break;
#endif
    case MemorySpace::Host:
      switch ( this->m_given_exec_mode ) {
        case ExecutionMode::Sequential:
#ifdef TRIBOL_USE_OPENMP
        case ExecutionMode::OpenMP:
#endif
          this->m_exec_mode = this->m_given_exec_mode;
          break;
        case ExecutionMode::Dynamic:
#ifdef TRIBOL_USE_OPENMP
          SLIC_INFO_ROOT(
              "Dynamic execution with a host memory space. "
              "Assuming OpenMP parallel execution." );
          this->m_exec_mode = ExecutionMode::OpenMP;
#else
          SLIC_INFO_ROOT(
              "Dynamic execution with a host memory space. "
              "Assuming sequential execution." );
          this->m_exec_mode = ExecutionMode::Sequential;
#endif
          break;
        default:
          SLIC_WARNING_ROOT(
              "Unsupported execution mode for host memory. "
              "Unable to determine execution mode." );
          this->m_couplingSchemeErrors.cs_execution_mode_error = ExecutionModeError::BAD_MODE_FOR_MEMORY_SPACE;
          err = 1;
          break;
      }
      break;
#ifdef TRIBOL_USE_UMPIRE
    case MemorySpace::Device:
      switch ( this->m_given_exec_mode ) {
#if defined( TRIBOL_USE_CUDA ) || defined( TRIBOL_USE_HIP )
#ifdef TRIBOL_USE_CUDA
        case ExecutionMode::Cuda:
#endif
#ifdef TRIBOL_USE_HIP
        case ExecutionMode::Hip:
#endif
          this->m_exec_mode = this->m_given_exec_mode;
          break;
#endif
        case ExecutionMode::Dynamic:
#if defined( TRIBOL_USE_CUDA )
          this->m_exec_mode = ExecutionMode::Cuda;
          break;
#elif defined( TRIBOL_USE_HIP )
          this->m_exec_mode = ExecutionMode::Hip;
          break;
#endif
        default:
          SLIC_ERROR_ROOT(
              "Unknown execution mode for device memory. "
              "Unable to determine execution mode." );
          this->m_couplingSchemeErrors.cs_execution_mode_error = ExecutionModeError::BAD_MODE_FOR_MEMORY_SPACE;
          err = 1;
          break;
      }
#endif
  }

  // Update memory spaces of mesh data which are originally set as dynamic
  // (ensures data owned by MeshData is in the right memory space)
  if ( this->m_mesh1->getMemorySpace() == MemorySpace::Dynamic ) {
    switch ( this->m_exec_mode ) {
      case ExecutionMode::Sequential:
#ifdef TRIBOL_USE_OPENMP
      case ExecutionMode::OpenMP:
#endif
        this->m_mesh1->updateAllocatorId( getResourceAllocatorID( MemorySpace::Host ) );
        this->m_mesh2->updateAllocatorId( getResourceAllocatorID( MemorySpace::Host ) );
        break;
#ifdef TRIBOL_USE_CUDA
      case ExecutionMode::Cuda:
        this->m_mesh1->updateAllocatorId( getResourceAllocatorID( MemorySpace::Device ) );
        this->m_mesh2->updateAllocatorId( getResourceAllocatorID( MemorySpace::Device ) );
        break;
#endif
#ifdef TRIBOL_USE_HIP
      case ExecutionMode::Hip:
        this->m_mesh1->updateAllocatorId( getResourceAllocatorID( MemorySpace::Device ) );
        this->m_mesh2->updateAllocatorId( getResourceAllocatorID( MemorySpace::Device ) );
        break;
#endif
      default:
        // no-op
        break;
    }
  }
  this->m_allocator_id = this->m_mesh1->getAllocatorId();

  if ( m_contactMethod != COMMON_PLANE && m_contactMethod != ENERGY_MORTAR ) {
    if ( m_exec_mode != ExecutionMode::Sequential ) {
      SLIC_WARNING_ROOT(
          "Only sequential execution on host supported for contact methods other than COMMON_PLANE and "
          "ENERGY_MORTAR." );
      this->m_couplingSchemeErrors.cs_execution_mode_error = ExecutionModeError::INCOMPATIBLE_METHOD;
      err = 1;
    }
  }

  return err;
}

//------------------------------------------------------------------------------
void CouplingScheme::performBinning()
{
  // Contact formulations own their candidate search because each formulation decides which coarse pairs are usable.
  if ( m_formulation ) {
    return;
  }

  // Find the interacting pairs for this coupling scheme. Will not use
  // binning if setInterfacePairs has been called.
  if ( !this->hasFixedBinning() ) {
    // create interface pairs based on allocator id
    m_interface_pairs = ArrayT<InterfacePair>( 0, 0, m_allocator_id );

    InterfacePairFinder finder( this );
    finder.findInterfacePairs();

    // For Cartesian binning, we only need to compute the binning once
    if ( this->getBinningMethod() == BINNING_CARTESIAN_PRODUCT ) {
      this->setFixedBinning( true );
    }

    // set fixed binning depending on contact case,
    // e.g. NO_SLIDING
    this->setFixedBinningPerCase();
  }
  return;
}

//------------------------------------------------------------------------------
int CouplingScheme::apply( int cycle, RealT t, RealT& dt )
{
  const RealT current_dt = dt;
  if ( m_parameters.enable_timestep_vote ) {
    // A scheme can return without voting, including when its contact method has no timestep calculation.
    dt = std::numeric_limits<RealT>::infinity();
  }
  if ( usesContactFormulation() && !m_formulation ) {
    SLIC_ERROR_ROOT( "Contact formulation is not ready; call update() after changing its configuration." );
    return 1;
  }
  if ( m_formulation ) {
    if ( m_parameters.use_common_plane_formulation &&
         !detail::validateCommonPlaneFormulation( *this, m_parameters.common_plane_compute_jacobian ) ) {
      return 1;
    }
    // The formulation performs the search and gap calculations needed to compute the residual from the current mesh.
    ContactFormulationInputs inputs;
    inputs.compute_time_step = m_parameters.enable_timestep_vote;
    inputs.dt = current_dt;
#ifdef BUILD_REDECOMP
    inputs.multiplier = m_contact_multiplier.get();
#endif
    m_formulation_result = m_formulation->computeNodalResiduals( getMesh1().getView(), getMesh2().getView(), inputs );
    if ( m_parameters.enable_timestep_vote ) {
      if ( m_formulation_result.time_step_failed ) {
        return 1;
      }
      dt = m_formulation_result.time_step.value_or( std::numeric_limits<RealT>::infinity() );
    }
    return 0;
  }

  auto& params = m_parameters;

  if ( m_contactMethod == COMMON_PLANE && params.enable_timestep_vote && params.timestep_criteria.nodal_penalty_cfl &&
       getMesh1().getElementType() == TRIANGLE &&
       ( m_enforcementOptions.penalty_options.constraint_type == KINEMATIC_AND_RATE ||
         m_contactModel == VISCOUS_TANGENTIAL ) ) {
    SLIC_ERROR(
        "Legacy Common Plane nodal_penalty_cfl does not support damping on triangular faces. "
        "Set nodal_penalty_cfl = false via setTimestepCriteria() to disable this criterion." );
    return 1;
  }

  // loop over number of interface pairs
  IndexT numPairs = m_interface_pairs.size();

  SLIC_DEBUG( "Coupling scheme " << m_id << " has " << numPairs << " pairs." );

  // loop over all pairs and perform geometry checks to see if they are
  // interacting
  auto pairs = getInterfacePairs().view();
  auto contact_method = m_contactMethod;
  auto contact_case = m_contactCase;
  ArrayT<int> pair_err_data( 1, 1, getAllocatorId() );
  auto pair_err = pair_err_data.view();

  // allocate planes based on contact method
  m_cg_pairs.allocatePlanePairs( contact_method, numPairs, getAllocatorId() );

  // get comp geom container view after allocating pair arrays
  auto cg_view = m_cg_pairs.getView();

  // get mesh views
  auto mesh1 = getMesh1().getView();
  auto mesh2 = getMesh2().getView();
  // array of size one for counting number of planes on device
  ArrayT<IndexT> planes_ct_data( 1, 1, getAllocatorId() );
  auto planes_ct = planes_ct_data.view();
  // Check every binned pair and leave the pair array unchanged. Fixed binning reruns geometry checks on this array, so
  // a pair that does not create a contact plane this cycle can still create one after the meshes move. Contact planes
  // keep pointers to their source entries, so the array must not be resized or reordered until interface physics
  // finishes. Note: A true reduction would be more efficient here. However, it is not currently implemented because
  // forAllExec would need to know the execution mode at compile time to instantiate the correct reducer.
  forAllExec( getExecutionMode(), numPairs,
              [pairs, mesh1, mesh2, params, contact_method, contact_case, cg_view, planes_ct,
               pair_err] TRIBOL_HOST_DEVICE( IndexT i ) mutable {
                auto& pair = pairs[i];

                FaceGeomException interact_err = CheckInterfacePair( pair, mesh1, mesh2, params, contact_method,
                                                                     contact_case, cg_view, planes_ct.data() );

                // // Update pair reporting data for this coupling scheme
                // this->updatePairReportingData( interact_err );

                // TODO refine how these errors are handled. Here we skip over face-pairs with errors. That is,
                // they are not registered for contact, but we don't error out.
                if ( interact_err != NO_FACE_GEOM_EXCEPTION ) {
                  tribol::atomicMax( &pair_err[0], 1 );
                  // TODO consider printing offending face(s) coordinates for debugging
                  // SLIC_DEBUG("Face geometry error, " << static_cast<int>(interact_err) << "for pair, " << kp << ".");
                }
              } );

  ArrayT<IndexT, 1, MemorySpace::Host> planes_ct_host( planes_ct_data );
  // shrink array to actual number of contact planes
  m_cg_pairs.resizeActivePairs( contact_method, planes_ct_host[0] );

  // Here, the pair_err is checked, which detects an issue with a face-pair geometry
  // (which has been skipped over for contact eligibility) and reports this warning.
  // This is intended to indicate to a user that there may be bad geometry, or issues with
  // complex cg calculations that need debugging.
  //
  // This is complex because a host-code may have unavoidable 'bad' geometry and wish
  // to continue the simulation. In this case, we may 'punt' on those face-pairs, which
  // may be reasonable and not an error. Alternatively, this warning may indicate a bug
  // or issue in the cg that a host-code does desire to have resolved. For this reason, this
  // message is kept at the warning level.
  ArrayT<int, 1, MemorySpace::Host> pair_err_host( pair_err_data );
  SLIC_DEBUG_IF( pair_err_host[0] != 0, "CouplingScheme::apply(): possible issues with orientation, "
                                            << "input, or invalid overlaps in CheckInterfacePair()." );

  // aggregate across ranks for this coupling scheme? SRW
  SLIC_DEBUG( "Number of active interface pairs: " << getNumActivePairs() );

  // wrapper around contact method, case, and
  // enforcement to apply the interface physics in both
  // normal and tangential directions. This function loops
  // over the pairs on the coupling scheme and applies the
  // appropriate physics in the normal and tangential directions.
  int err = ApplyInterfacePhysics( this, cycle, t );

  SLIC_WARNING_IF( err != 0, "CouplingScheme::apply(): error in ApplyInterfacePhysics for " << "coupling scheme, "
                                                                                            << this->m_id << "." );

  // Compute Tribol timestep vote on the coupling scheme. Every rank participates so parallel reductions remain
  // collective even when some ranks have zero local active pairs.
  if ( m_contactMethod == COMMON_PLANE && m_parameters.enable_timestep_vote ) {
#ifdef TRIBOL_USE_MPI
    const auto timestep_settings = detail::makeTimestepSettings( *this );
    if ( timestep_settings.use_mpi ) {
      MPI_Allreduce( MPI_IN_PLACE, &err, 1, MPI_INT, MPI_MAX, timestep_settings.communicator );
    }
#endif
    if ( err == 0 ) {
      dt = current_dt;
      if ( !computeTimeStep( dt ) ) {
        err = 1;
      }
    }
  }

  // write contact plane output if it is on host
  if ( !isOnDevice( this->m_exec_mode ) ) {
    writeInterfaceOutput( m_output_directory, params.vis_type, cycle, t );
  }

  if ( err != 0 ) {
    return 1;
  } else {
    // here we don't have any error in the application of interface physics,
    // but may have face-pair data reporting skipped pair statistics for debug print
    this->printPairReportingData();
    return 0;
  }

}  // end CouplingScheme::apply()

//------------------------------------------------------------------------------
void CouplingScheme::setContactFormulation( std::unique_ptr<ContactFormulation> formulation )
{
  m_formulation = std::move( formulation );
  m_formulation_result = {};
  m_formulation_state = m_formulation              ? ContactFormulationState::Current
                        : usesContactFormulation() ? ContactFormulationState::NeedsBuild
                                                   : ContactFormulationState::Disabled;
#ifdef BUILD_REDECOMP
  if ( m_formulation ) {
    updateContactMultiplier();
  }
#endif
}

#ifdef BUILD_REDECOMP
void CouplingScheme::updateContactMultiplier()
{
  if ( m_enforcementMethod != LAGRANGE_MULTIPLIER || m_parameters.enforcement_location != EnforcementLocation::Nodal ||
       !hasMfemSubmeshData() ) {
    return;
  }
  auto* fes = const_cast<mfem::ParFiniteElementSpace*>( &getMfemSubmeshData()->GetSubmeshFESpace() );
  if ( !m_contact_multiplier || m_contact_multiplier->Size() != fes->GetTrueVSize() ) {
    shared::ParVector multiplier( shared::hypreMemorySpaceForExecution( m_exec_mode ), fes );
    multiplier.fill( 0.0 );
    m_contact_multiplier.reset( multiplier.release() );
  }
}

mfem::HypreParVector& CouplingScheme::getContactMultiplier()
{
  if ( !m_contact_multiplier && m_contactMethod == ENERGY_MORTAR && m_enforcementMethod == LAGRANGE_MULTIPLIER &&
       m_parameters.enforcement_location == EnforcementLocation::Nodal && hasMfemData() ) {
    // LM values are caller inputs for the first update, so prepare their transfer space without constructing the
    // contact formulation early.
    if ( !setMeshPointers() || checkExecutionModeData() == 1 ) {
      SLIC_ERROR_ROOT( "Contact multiplier input requires valid registered meshes." );
    }
    updateEnergyMortarTransferData();
  }
  if ( !m_contact_multiplier ) {
    SLIC_ERROR_ROOT( "No contact multiplier input is available." );
  }
  return *m_contact_multiplier;
}

void CouplingScheme::updateEnergyMortarTransferData()
{
  const bool nodal = m_parameters.enforcement_location == EnforcementLocation::Nodal;
  if ( hasMfemJacobianData() && hasMfemSubmeshData() == nodal ) {
    updateContactMultiplier();
    return;
  }
  auto& mesh_data = *getMfemMeshData();
  std::unique_ptr<MfemSubmeshData> dual_data;
  if ( nodal ) {
    if ( m_contactModel != FRICTIONLESS ) {
      SLIC_ERROR_ROOT( "Nodal Energy Mortar requires frictionless contact." );
      return;
    }
    const auto* parent_fes = mesh_data.GetParentCoords().ParFESpace();
    auto pressure_fec = std::make_unique<mfem::H1_FECollection>( parent_fes->FEColl()->GetOrder(),
                                                                 parent_fes->GetParMesh()->SpaceDimension() );
    dual_data = std::make_unique<MfemSubmeshData>( mesh_data.GetSubmesh(), mesh_data.GetLORMesh(),
                                                   std::move( pressure_fec ), 1, isOnDevice( m_exec_mode ) );
    if ( mesh_data.HasRedecompMesh() ) {
      dual_data->UpdateMfemSubmeshData( mesh_data.GetRedecompMesh(), true );
    }
  }
  auto jacobian_data = nodal ? std::make_unique<MfemJacobianData>( mesh_data, *dual_data )
                             : std::make_unique<MfemJacobianData>( mesh_data );
  if ( mesh_data.HasRedecompMesh() ) {
    jacobian_data->UpdateJacobianXfer();
  }

  // Release outputs and formulations before the transfer spaces they reference.
  setContactFormulation( nullptr );
  setMfemJacobianData( nullptr );
  setMfemSubmeshData( std::move( dual_data ) );
  setMfemJacobianData( std::move( jacobian_data ) );
  updateContactMultiplier();
}
#endif

//------------------------------------------------------------------------------
void CouplingScheme::buildContactFormulation()
{
  if ( !usesContactFormulation() ) {
    SLIC_ERROR_ROOT( "Contact formulation construction requires Energy Mortar or opted-in Common Plane." );
    return;
  }
#ifdef BUILD_REDECOMP
  if ( m_contactMethod == ENERGY_MORTAR && hasMfemData() ) {
    updateEnergyMortarTransferData();
  }
#endif
  setContactFormulation( createContactFormulation( this ) );
  if ( !m_formulation ) {
    SLIC_ERROR_ROOT( ( m_contactMethod == ENERGY_MORTAR
                           ? "Configure Energy Mortar penalty settings before calling update()."
                           : "The enabled contact formulation could not be constructed." ) );
  }
}

//------------------------------------------------------------------------------
bool CouplingScheme::init()
{
  if ( usesContactFormulation() ) {
    // ContactFormulation constructors validate method-specific settings. Meshes and the execution mode must be current
    // first because the factory captures both in the formulation's search objects.
    this->m_isValid = true;
    // Status 2 selects a usable but nonoptimal execution mode, so only status 1 prevents initialization.
    if ( !setMeshPointers() || checkExecutionModeData() == 1 ) {
      return false;
    }
    if ( m_formulation_state != ContactFormulationState::Current || !m_formulation ) {
      buildContactFormulation();
    }
  } else {
    if ( m_formulation_state != ContactFormulationState::Disabled || m_formulation ) {
      setContactFormulation( nullptr );
    }
    this->m_isValid = this->isValidCouplingScheme();
  }

  if ( this->m_isValid ) {
    // set individual coupling scheme logging level
    this->setSlicLoggingLevel();

    // Formulations compute pair geometry and assemble their outputs without legacy face or method data.
    if ( m_formulation ) {
      m_numTotalNodes = m_mesh1->numberOfNodes();
      return true;
    }

    // compute the face data
    // different element normals for enzyme + mortar (matching Puso and Laursen)
    if ( this->isEnzymeEnabled() && this->m_contactMethod == SINGLE_MORTAR ) {
      this->m_mesh1->computeFaceData( this->m_exec_mode, ElementCentroidNormal() );
      if ( this->m_mesh_id2 != this->m_mesh_id1 ) {
        this->m_mesh2->computeFaceData( this->m_exec_mode, ElementCentroidNormal() );
      }
    } else {
      this->m_mesh1->computeFaceData( this->m_exec_mode, PalletAvgNormal() );
      if ( this->m_mesh_id2 != this->m_mesh_id1 ) {
        this->m_mesh2->computeFaceData( this->m_exec_mode, PalletAvgNormal() );
      }
    }

    this->allocateMethodData();

    return true;
  } else {
    return false;
  }
}

//------------------------------------------------------------------------------
RealT CouplingScheme::getEffectiveBinningProximityScale() const
{
  RealT effective_binning_proximity_scale = m_parameters.binning_proximity_scale;
#ifdef BUILD_REDECOMP
  if ( hasMfemData() && getMfemMeshData()->GetLORFactor() > 1 ) {
    effective_binning_proximity_scale *= static_cast<RealT>( getMfemMeshData()->GetLORFactor() );
  }
#endif
  return effective_binning_proximity_scale;
}

//------------------------------------------------------------------------------
void CouplingScheme::setSlicLoggingLevel()
{
  // set slic logging level for coupling schemes that have API modified logging levels
  if ( this->m_loggingLevel != LoggingLevel::Undefined ) {
    switch ( this->m_loggingLevel ) {
      case LoggingLevel::Debug: {
        axom::slic::setLoggingMsgLevel( axom::slic::message::Debug );
        break;
      }
      case LoggingLevel::Info: {
        axom::slic::setLoggingMsgLevel( axom::slic::message::Info );
        break;
      }
      case LoggingLevel::Warning: {
        axom::slic::setLoggingMsgLevel( axom::slic::message::Warning );
        break;
      }
      case LoggingLevel::Error: {
        axom::slic::setLoggingMsgLevel( axom::slic::message::Error );
        break;
      }
      default: {
        axom::slic::setLoggingMsgLevel( axom::slic::message::Warning );
        break;
      }
    }  // end switch
  }  // end if
}

//------------------------------------------------------------------------------
void CouplingScheme::allocateMethodData()
{
  auto& mesh1 = MeshManager::getInstance().getData( m_mesh_id1 );
  this->m_numTotalNodes = mesh1.numberOfNodes();

  // dynamically allocate method data object for mortar method
  switch ( this->m_contactMethod ) {
    case ALIGNED_MORTAR:
    case MORTAR_WEIGHTS:
    case SINGLE_MORTAR: {
      // dynamically allocate method data object
      this->m_methodData = std::make_unique<MortarData>();
      static_cast<MortarData*>( m_methodData.get() )->m_numTotalNodes = this->m_numTotalNodes;
      break;
    }  // end case SINGLE_MORTAR
    default: {
      this->m_methodData = nullptr;
      break;
    }
  }
}  // end CouplingScheme::allocateMethodData()

//------------------------------------------------------------------------------
bool CouplingScheme::computeTimeStep( RealT& dt )
{
  if ( !m_parameters.enable_timestep_vote ) {
    return true;
  }
  if ( !m_parameters.timestep_criteria.anyEnabled() ) {
    dt = std::numeric_limits<RealT>::infinity();
    return true;
  }

  switch ( m_contactMethod ) {
    case SINGLE_MORTAR:
    case ALIGNED_MORTAR:
    case MORTAR_WEIGHTS:
      // no-op
      break;
    case COMMON_PLANE:
      if ( m_enforcementMethod == PENALTY ) {
        return this->computeCommonPlaneTimeStep( dt );
      }
      break;
    default:
      break;
  }  // end-switch
  return true;
}

namespace detail {
namespace {

/**
 * @brief Interpolate a surface element's nodal velocity at the projected overlap centroid.
 * @param mesh Registered mesh containing the element coordinates and velocity.
 * @param element Surface element index in the mesh.
 * @param point Projected centroid on the element in spatial coordinates.
 * @param spatial_dim Spatial dimension.
 * @return Interpolated velocity, with zero z component in two dimensions.
 */
TRIBOL_HOST_DEVICE axom::primal::Vector<RealT, 3> interpolateSurfaceVelocity(
    const MeshData::Viewer& mesh, IndexT element, const axom::primal::Point<RealT, 3>& point, int spatial_dim )
{
  constexpr int size_values = 3 * CommonPlanePairBasis::max_num_nodes;
  MdArray<RealT, size_values> coords{};
  MdArray<RealT, size_values> nodal_velocity{};
  mesh.getFaceCoords( element, coords.data() );
  mesh.getFaceVelocities( element, nodal_velocity.data() );
  const int num_nodes = mesh.numberOfNodesPerElement();
  axom::primal::Vector<RealT, 3> velocity{};
  for ( int basis_index = 0; basis_index < num_nodes; ++basis_index ) {
    RealT basis_value = 0.0;
    EvalBasis( coords.data(), point[0], point[1], point[2], num_nodes, basis_index, basis_value );
    for ( int d = 0; d < spatial_dim; ++d ) {
      velocity[d] += basis_value * nodal_velocity[basis_index * spatial_dim + d];
    }
  }
  return velocity;
}

#ifdef BUILD_REDECOMP

/** @brief Force coefficients for one legacy contact plane with the geometry held fixed. */
struct LegacyCflCoefficients {
  CommonPlanePairBasis force_basis;         ///< Basis used to distribute the contact force.
  axom::primal::Vector<RealT, 3> normal{};  ///< Contact plane unit normal.
  RealT weighted_penalty{ 0.0 };            ///< Normal penalty stiffness times overlap measure.
  RealT weighted_rate_penalty{ 0.0 };       ///< Active gap-rate penalty times overlap measure.
  RealT tangential_damping{ 0.0 };          ///< Viscous coefficient applied directly to tangential velocity.
};

/**
 * @brief Read entries of a pair matrix with the contact plane and basis values held fixed.
 * @tparam Dim Spatial dimension.
 * @tparam NumNodes Number of finite-element nodes per surface element.
 */
template <int Dim, int NumNodes>
struct LegacyCflMatrixEntry {
  ArrayViewT<const LegacyCflCoefficients> points;  ///< Coefficients indexed by contact plane.
  bool damping;                                    ///< Read damping entries when true, penalty entries otherwise.

  /**
   * @brief Evaluate one entry in geometry1-then-geometry2 DOF order.
   * @param pair_index Contact plane index.
   * @param row Pair-local row DOF index.
   * @param column Pair-local column DOF index.
   * @return Pair matrix entry before assembly.
   */
  TRIBOL_HOST_DEVICE RealT operator()( IndexT pair_index, IndexT row, IndexT column ) const
  {
    constexpr int size_geom_dofs = NumNodes * Dim;
    const auto& point = points[pair_index];
    const IndexT row_basis_index = ( row % size_geom_dofs ) / Dim;
    const IndexT column_basis_index = ( column % size_geom_dofs ) / Dim;
    const RealT row_value = row < size_geom_dofs ? point.force_basis.geometry1[row_basis_index]
                                                 : -point.force_basis.geometry2[row_basis_index];
    const RealT column_value = column < size_geom_dofs ? point.force_basis.geometry1[column_basis_index]
                                                       : -point.force_basis.geometry2[column_basis_index];
    const RealT normal_product = point.normal[row % Dim] * point.normal[column % Dim];
    if ( !damping ) {
      return row_value * point.weighted_penalty * normal_product * column_value;
    }

    // The normal component uses n*n^T. Tangential damping applies to the remaining components, I - n*n^T.
    const RealT tangential_projection = ( row % Dim == column % Dim ? 1.0 : 0.0 ) - normal_product;
    return row_value *
           ( point.weighted_rate_penalty * normal_product + point.tangential_damping * tangential_projection ) *
           column_value;
  }
};

/**
 * @brief Sum absolute legacy pair-matrix entries before transferring a dual row to parent true DOFs.
 * @tparam Dim Spatial dimension.
 * @tparam NumNodes Number of finite-element nodes per surface element.
 */
template <int Dim, int NumNodes>
struct LegacyCflRowSum {
  LegacyCflMatrixEntry<Dim, NumNodes> read_entry;  ///< Frozen penalty or damping pair entry.

  /**
   * @brief Calculate one nonnegative pair row sum.
   * @param pair_index Contact plane index.
   * @param row Pair-local row DOF index.
   * @return Sum before the Redecomp-to-parent transfer.
   */
  TRIBOL_HOST_DEVICE RealT operator()( IndexT pair_index, IndexT row ) const
  {
    constexpr int size_pair_dofs = 2 * NumNodes * Dim;
    RealT absolute_row_sum = 0.0;
    for ( IndexT column = 0; column < size_pair_dofs; ++column ) {
      absolute_row_sum += std::abs( read_entry( pair_index, row, column ) );
    }
    return absolute_row_sum;
  }
};

/**
 * @brief Assemble the legacy penalty or damping matrix on MFEM parent true DOFs with contact geometry fixed.
 * @tparam Exec Concrete execution mode for packing the element blocks.
 * @tparam Dim Spatial dimension.
 * @tparam NumNodes Number of nodes per element on each mesh.
 * @param cs_view Provides the element IDs of the legacy contact planes.
 * @param points Force coefficients indexed by contact plane.
 * @param data MFEM mesh and matrix transfer data.
 * @param damping True to assemble the damping matrix, false to assemble the normal penalty matrix.
 * @return The assembled matrix on the parent true DOFs.
 */
template <ExecutionMode Exec, int Dim, int NumNodes>
shared::ParSparseMat assembleLegacyCommonPlaneCflMatrix( CouplingScheme::Viewer cs_view,
                                                         ArrayViewT<const LegacyCflCoefficients> points,
                                                         const MfemParentPenaltyCflData& data, bool damping )
{
  constexpr int size_geom_dofs = NumNodes * Dim;
  auto assembler = makeResidualJacobianAssembler( data.mesh_data, *data.transfer_data, cs_view.getMesh1View(),
                                                  cs_view.getMesh2View(), points.size(), points.getAllocatorID() );
  const auto matrix_view = assembler.template view<size_geom_dofs, size_geom_dofs, 4>();
  const LegacyCflMatrixEntry<Dim, NumNodes> read_entry{ points, damping };
  forAllExec<Exec>( points.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
    const auto& plane = cs_view.getCompGeomView().getCommonPlane( pair_index );
    matrix_view.packPair( pair_index, { plane.getCpElementId1(), plane.getCpElementId2() }, read_entry );
  } );
  return assembler.assemble();
}

/**
 * @brief Transfer absolute pair-row sums for one legacy penalty or damping operator to parent true DOFs.
 * @tparam Exec Concrete execution mode for pair accumulation.
 * @tparam Dim Spatial dimension.
 * @tparam NumNodes Number of nodes per surface element.
 * @param cs_view Provides the element IDs of the legacy contact planes.
 * @param points Force coefficients indexed by contact plane.
 * @param mesh_data MFEM coordinate and response transfer data.
 * @param damping True for the damping operator, false for the penalty operator.
 * @return Nonnegative parent true-DOF row sums before inverse-mass scaling.
 */
template <ExecutionMode Exec, int Dim, int NumNodes>
shared::ParVector assembleLegacyCommonPlaneCflRowSums( CouplingScheme::Viewer cs_view,
                                                       ArrayViewT<const LegacyCflCoefficients> points,
                                                       const MfemMeshData& mesh_data, bool damping )
{
  auto assembler = makeResidualVectorAssembler( mesh_data, cs_view.getMesh1View(), cs_view.getMesh2View() );
  const auto vector_view = assembler.template view<Exec, 2>();
  const LegacyCflRowSum<Dim, NumNodes> read_row_sum{ { points, damping } };
  forAllExec<Exec>( points.size(), [=] TRIBOL_HOST_DEVICE( IndexT pair_index ) {
    const auto& plane = cs_view.getCompGeomView().getCommonPlane( pair_index );
    const InterfacePair pair{ plane.getCpElementId1(), plane.getCpElementId2() };
    vector_view.scatterAddPair( pair_index, pair, read_row_sum );
  } );
  return assembler.assemble( Exec );
}

#endif  // BUILD_REDECOMP

}  // namespace

/**
 * @brief Evaluate enabled timestep criteria on the legacy Common Plane contact planes.
 * @tparam Exec Concrete execution mode for the pair and row-sum reduction kernels.
 * @param cs_view Coupling scheme view supplying contact planes and mesh views.
 * @param calculator Timestep calculator holding active criteria and parameters.
 * @param current_dt Incoming simulation timestep for velocity projection (<= 0 disables velocity projection).
 * @param num_planes Number of contact planes, including planes without active penalty contact.
 * @param size_row_sums Number of local DOF slots for nodal penalty CFL row-sum accumulation.
 * @param allocator_id Umpire allocator ID matching the execution space.
 * @param spatial_dim Spatial dimension (2 or 3).
 * @param include_damping True when rate penalty or tangential viscous damping is active.
 * @param include_tangential_damping True when tangential viscous damping is active.
 * @param mesh2_dof_offset Offset into row-sum arrays for mesh2 DOFs (0 when meshes share DOFs).
 * @param parent_cfl_data MFEM transfer and parent inverse mass for the nodal CFL vote, when using MFEM.
 * @return Unclamped global allowable timestep, or +infinity when no criterion votes or after reporting invalid input.
 */
template <ExecutionMode Exec>
std::optional<RealT> computeCommonPlaneTimeStep( CouplingScheme::Viewer cs_view, const TimestepCalculator& calculator,
                                                 RealT current_dt, IndexT num_planes, IndexT size_row_sums,
                                                 int allocator_id, int spatial_dim, bool include_damping,
                                                 bool include_tangential_damping, IndexT mesh2_dof_offset,
                                                 const MfemParentPenaltyCflData* parent_cfl_data )
{
  const TimestepSettings& settings = calculator.settings();
  const TimestepCriteria criteria = settings.active_criteria;

  const bool use_parent_penalty_cfl = parent_cfl_data != nullptr;
  const bool use_surface_penalty_cfl = criteria.nodal_penalty_cfl && !use_parent_penalty_cfl;
  const bool compute_local_surface_row_sums = use_surface_penalty_cfl && num_planes > 0;
  const IndexT size_penalty_row_sums =
      compute_local_surface_row_sums ? axom::utilities::max( static_cast<IndexT>( 1 ), size_row_sums ) : 0;
  const IndexT size_damping_row_sums =
      ( compute_local_surface_row_sums && include_damping ) ? size_penalty_row_sums : 0;

  ArrayT<RealT> penalty_row_sums_data( size_penalty_row_sums, size_penalty_row_sums, allocator_id );
  ArrayT<RealT> penalty_trace_sums_data( size_penalty_row_sums, size_penalty_row_sums, allocator_id );
  ArrayT<RealT> damping_row_sums_data( size_damping_row_sums, size_damping_row_sums, allocator_id );
  penalty_row_sums_data.fill( 0.0 );
  penalty_trace_sums_data.fill( 0.0 );
  damping_row_sums_data.fill( 0.0 );
  ArrayViewT<RealT> penalty_row_sums = penalty_row_sums_data.view();
  ArrayViewT<RealT> penalty_trace_sums = penalty_trace_sums_data.view();
  ArrayViewT<RealT> damping_row_sums = damping_row_sums_data.view();
  ArrayT<int> invalid_cfl_data( { 0, 0, 0 }, allocator_id );
  auto invalid_surface_nodal_data = invalid_cfl_data.view().subspan( 0, 1 );
  auto invalid_pair_mass = invalid_cfl_data.view().subspan( 1, 1 );
  const auto invalid_coefficients = invalid_cfl_data.view().subspan( 2, 1 );
#ifdef BUILD_REDECOMP
  const IndexT num_parent_planes = use_parent_penalty_cfl ? num_planes : 0;
  ArrayT<LegacyCflCoefficients> parent_coefficients( num_parent_planes, num_parent_planes, allocator_id );
  auto parent_coefficients_view = parent_coefficients.view();
#endif

  constexpr RealT no_timestep_vote = std::numeric_limits<RealT>::max();
  ReduceMin<Exec, RealT> min_dt( no_timestep_vote );

  forAllExec<Exec>( num_planes, [=] TRIBOL_HOST_DEVICE( IndexT plane_index ) {
    const auto& plane = cs_view.getCompGeomView().getCommonPlane( plane_index );

    const auto& mesh1 = cs_view.getMesh1View();
    const auto& mesh2 = cs_view.getMesh2View();

    const IndexT element1 = plane.getCpElementId1();
    const IndexT element2 = plane.getCpElementId2();

    const axom::primal::Vector<RealT, 3> overlap_normal{ plane.m_nX, plane.m_nY, spatial_dim == 3 ? plane.m_nZ : 0.0 };
    if ( criteria.requiresVelocity() ) {
      // The two positions are the contact-plane centroid projected onto each surface element.
      TimestepPointData point_data;
      point_data.point1 = { plane.m_cXf1, plane.m_cYf1, spatial_dim == 3 ? plane.m_cZf1 : 0.0 };
      point_data.point2 = { plane.m_cXf2, plane.m_cYf2, spatial_dim == 3 ? plane.m_cZf2 : 0.0 };
      point_data.contact_normal = overlap_normal;
      point_data.velocity1 = interpolateSurfaceVelocity( mesh1, element1, point_data.point1, spatial_dim );
      point_data.velocity2 = interpolateSurfaceVelocity( mesh2, element2, point_data.point2, spatial_dim );
      point_data.thickness1 = mesh1.getElementData().m_thickness[element1];
      point_data.thickness2 = mesh2.getElementData().m_thickness[element2];
      point_data.penalty_active = plane.m_inContact;

      const RealT dt_point = calculator.evaluatePenetrationCriteria( point_data, current_dt );
      if ( std::isfinite( dt_point ) && dt_point > 0.0 ) {
        min_dt.min( dt_point );
      }
    }

    if ( plane.m_inContact && criteria.requiresInverseMass() && plane.m_area > 0.0 ) {
      RealT penalty_stiffness = 0.0;
      const auto& pen_options = cs_view.getEnforcementOptions().penalty_options;
      detail::computeCommonPlanePenaltyStiffnessPerArea( mesh1, mesh2, pen_options, element1, element2,
                                                         penalty_stiffness );

      if ( criteria.pair_spring_mass_cfl ) {
        bool local_invalid_mass = false;
        TimestepPairSpringMassData pair_data;
        pair_data.inverse_mass1 =
            computeSurfaceElementNormalInverseMass( mesh1, element1, overlap_normal, spatial_dim, local_invalid_mass );
        pair_data.inverse_mass2 =
            computeSurfaceElementNormalInverseMass( mesh2, element2, overlap_normal, spatial_dim, local_invalid_mass );
        if ( local_invalid_mass ) {
          tribol::atomicMax( &invalid_pair_mass[0], 1 );
        } else {
          pair_data.penalty_stiffness = penalty_stiffness;
          pair_data.overlap_measure = plane.m_area;
          pair_data.penalty_active = true;
          const RealT dt_pair = calculator.evaluatePairSpringMassCfl( pair_data );
          if ( std::isfinite( dt_pair ) && dt_pair > 0.0 ) {
            min_dt.min( dt_pair );
          }
        }
      }

      if ( criteria.nodal_penalty_cfl ) {
        const int num_nodes_per_face1 = static_cast<int>( mesh1.numberOfNodesPerElement() );
        const int num_nodes_per_face2 = static_cast<int>( mesh2.numberOfNodesPerElement() );

        const auto force_basis = computeCommonPlaneForceBasis( plane, mesh1, mesh2 );
        const RealT rate_penalty =
            pen_options.constraint_type == KINEMATIC_AND_RATE && plane.m_velGap <= 0.0
                ? computeCommonPlaneRatePenalty( mesh1, mesh2, penalty_stiffness, pen_options.rate_calculation )
                : 0.0;
        const RealT tangential_damping =
            include_tangential_damping ? computeCommonPlaneTangentialDamping( mesh1, mesh2 ) : 0.0;
        const RealT weighted_penalty = plane.m_area * penalty_stiffness;
        const RealT weighted_rate_penalty = plane.m_area * rate_penalty;
        if ( !isFiniteNonnegative( weighted_penalty ) || !isFiniteNonnegative( weighted_rate_penalty ) ||
             !isFiniteNonnegative( tangential_damping ) ) {
          tribol::atomicMax( &invalid_coefficients[0], 1 );
          return;
        }
        if ( rate_penalty != 0.0 || tangential_damping != 0.0 ) {
          // A symmetric damping matrix requires the same basis values for velocity interpolation and force
          // distribution at the overlap centroid.
          const int num_velocity_nodes = GetNumFaceNodes( spatial_dim, LINEAR_LAGRANGE );
          if ( num_nodes_per_face1 != num_velocity_nodes || num_nodes_per_face2 != num_velocity_nodes ) {
            tribol::atomicMax( &invalid_coefficients[0], 2 );
            return;
          }
          const auto velocity_basis = computeCommonPlaneVelocityBasis( plane, num_velocity_nodes );
          constexpr RealT basis_tolerance = 1.0e-10;
          for ( int basis_index = 0; basis_index < num_velocity_nodes; ++basis_index ) {
            const RealT difference1 = velocity_basis.geometry1[basis_index] - force_basis.geometry1[basis_index];
            const RealT difference2 = velocity_basis.geometry2[basis_index] - force_basis.geometry2[basis_index];
            if ( !( std::abs( difference1 ) <= basis_tolerance && std::abs( difference2 ) <= basis_tolerance ) ) {
              tribol::atomicMax( &invalid_coefficients[0], 2 );
              return;
            }
          }
        }
#ifdef BUILD_REDECOMP
        if ( use_parent_penalty_cfl ) {
          // These coefficients keep the contact geometry fixed during the penalty and damping calculations.
          const LegacyCflCoefficients point{ force_basis, overlap_normal, weighted_penalty, weighted_rate_penalty,
                                             tangential_damping };
          parent_coefficients_view[plane_index] = point;
          return;
        }
#endif

        TimestepNodalPenaltyPointData cfl_point;
        cfl_point.integration_weight = plane.m_area;
        cfl_point.penalty_stiffness = penalty_stiffness;
        cfl_point.normal_rate_penalty = rate_penalty;
        cfl_point.tangential_viscous_coeff = tangential_damping;
        cfl_point.contact_normal = overlap_normal;
        cfl_point.spatial_dim = spatial_dim;
        cfl_point.size_basis[0] = num_nodes_per_face1;
        cfl_point.size_basis[1] = num_nodes_per_face2;
        for ( int a = 0; a < num_nodes_per_face1; ++a ) {
          cfl_point.basis_values[0][a] = force_basis.geometry1[a];
          const IndexT node_id = mesh1.getGlobalNodeId( element1, a );
          for ( int d = 0; d < spatial_dim; ++d ) {
            cfl_point.inverse_mass[0][a][d] = mesh1.getInverseMass( node_id, d );
            cfl_point.dof_indices[0][a][d] = node_id * spatial_dim + d;
          }
        }
        for ( int b = 0; b < num_nodes_per_face2; ++b ) {
          cfl_point.basis_values[1][b] = force_basis.geometry2[b];
          const IndexT node_id = mesh2.getGlobalNodeId( element2, b );
          for ( int d = 0; d < spatial_dim; ++d ) {
            cfl_point.inverse_mass[1][b][d] = mesh2.getInverseMass( node_id, d );
            cfl_point.dof_indices[1][b][d] = mesh2_dof_offset + node_id * spatial_dim + d;
          }
        }
        calculator.accumulateNodalPenaltyPoint( cfl_point, penalty_row_sums, penalty_trace_sums, damping_row_sums,
                                                invalid_surface_nodal_data );
      }
    }
  } );

  RealT local_penalty_bound = 0.0;
  RealT local_penalty_trace_bound = 0.0;
  RealT local_damping_bound = 0.0;
  if ( compute_local_surface_row_sums ) {
    ReduceMax<Exec, RealT> max_penalty( 0.0 );
    ReduceMax<Exec, RealT> max_penalty_trace( 0.0 );
    ReduceMax<Exec, RealT> max_damping( 0.0 );
    const bool has_damping_sums = size_damping_row_sums > 0;
    forAllExec<Exec>( size_penalty_row_sums, [=] TRIBOL_HOST_DEVICE( IndexT dof ) {
      max_penalty.max( penalty_row_sums[dof] );
      max_penalty_trace.max( penalty_trace_sums[dof] );
      if ( has_damping_sums ) {
        max_damping.max( damping_row_sums[dof] );
      }
    } );
    local_penalty_bound = max_penalty.get();
    local_penalty_trace_bound = max_penalty_trace.get();
    local_damping_bound = max_damping.get();
  }

  ArrayT<int, 1, MemorySpace::Host> invalid_cfl_host( invalid_cfl_data );
  RealT global_penalty_bound = local_penalty_bound;
  RealT global_penalty_trace_bound = local_penalty_trace_bound;
  RealT global_damping_bound = local_damping_bound;
  RealT global_dt = min_dt.get();

#ifdef TRIBOL_USE_MPI
  if ( settings.use_mpi ) {
    MPI_Allreduce( MPI_IN_PLACE, invalid_cfl_host.data(), invalid_cfl_host.size(), MPI_INT, MPI_MAX,
                   settings.communicator );
    if ( use_surface_penalty_cfl ) {
      int rank_count = 1;
      MPI_Comm_size( settings.communicator, &rank_count );
      const int configured_sharing = settings.native_cfl_max_rank_sharing;
      int sharing_range[2]{ configured_sharing, configured_sharing };
      MPI_Allreduce( MPI_IN_PLACE, &sharing_range[0], 1, MPI_INT, MPI_MIN, settings.communicator );
      MPI_Allreduce( MPI_IN_PLACE, &sharing_range[1], 1, MPI_INT, MPI_MAX, settings.communicator );
      const bool invalid_sharing =
          sharing_range[0] != sharing_range[1] || configured_sharing < 0 || configured_sharing > rank_count;
      const bool use_default_sharing = sharing_range[0] == 0 && sharing_range[1] == 0;
      RealT bounds[3]{ global_penalty_bound, global_penalty_trace_bound, global_damping_bound };
      MPI_Allreduce( MPI_IN_PLACE, bounds, 3, MPI_DOUBLE, use_default_sharing ? MPI_SUM : MPI_MAX,
                     settings.communicator );
      bool invalid_bound = false;
      for ( RealT& bound : bounds ) {
        if ( !std::isfinite( bound ) || ( !use_default_sharing && configured_sharing > 0 &&
                                          bound > std::numeric_limits<RealT>::max() / configured_sharing ) ) {
          invalid_bound = true;
        } else if ( !use_default_sharing && configured_sharing > 0 ) {
          bound *= configured_sharing;
        }
      }
      if ( invalid_sharing || invalid_bound ) {
        invalid_cfl_host[2] = 3;
      }
      global_penalty_bound = bounds[0];
      global_penalty_trace_bound = bounds[1];
      global_damping_bound = bounds[2];
    }
    MPI_Allreduce( MPI_IN_PLACE, &global_dt, 1, MPI_DOUBLE, MPI_MIN, settings.communicator );
  }
#endif

  if ( use_surface_penalty_cfl && !settings.use_mpi &&
       ( settings.native_cfl_max_rank_sharing < 0 || settings.native_cfl_max_rank_sharing > 1 ) ) {
    invalid_cfl_host[2] = 3;
  }

  if ( !calculator.validateSurfaceCflData( invalid_cfl_host[0] != 0, invalid_cfl_host[1] != 0 ) ) {
    return std::nullopt;
  }

  if ( invalid_cfl_host[2] != 0 ) {
    if ( invalid_cfl_host[2] == 3 ) {
      SLIC_ERROR(
          "Native CFL rank sharing must agree across ranks, be at most the communicator size, and produce "
          "finite bounds. Check setNativeCflMaxRankSharing() and the contact coefficients." );
      return std::nullopt;
    }
    const char* reason = invalid_cfl_host[2] == 2
                             ? "Legacy Common Plane velocity and force basis values must agree for a symmetric "
                               "damping matrix."
                             : "Legacy Common Plane penalty and damping coefficients must be finite and nonnegative.";
    SLIC_ERROR( reason << " Set nodal_penalty_cfl = false via setTimestepCriteria() to disable this criterion." );
    return std::nullopt;
  }
  if ( use_surface_penalty_cfl &&
       ( !std::isfinite( global_penalty_bound ) || !std::isfinite( global_penalty_trace_bound ) ||
         !std::isfinite( global_damping_bound ) ) ) {
    SLIC_ERROR( "Native nodal penalty CFL produced a nonfinite bound. Check the penalty and inverse masses." );
    return std::nullopt;
  }

#ifdef BUILD_REDECOMP
  if ( use_parent_penalty_cfl ) {
    if ( parent_cfl_data->use_vector_cfl ) {
      const auto assemble_rows = [&]( bool damping ) {
        if ( spatial_dim == 2 ) {
          return assembleLegacyCommonPlaneCflRowSums<Exec, 2, 2>( cs_view, parent_coefficients_view,
                                                                  parent_cfl_data->mesh_data, damping );
        }
        if ( cs_view.getMesh1View().numberOfNodesPerElement() == 3 ) {
          return assembleLegacyCommonPlaneCflRowSums<Exec, 3, 3>( cs_view, parent_coefficients_view,
                                                                  parent_cfl_data->mesh_data, damping );
        }
        return assembleLegacyCommonPlaneCflRowSums<Exec, 3, 4>( cs_view, parent_coefficients_view,
                                                                parent_cfl_data->mesh_data, damping );
      };
      const auto penalty_rows = assemble_rows( false );
      const auto penalty_bound = computeParentVectorCflBound( penalty_rows, parent_cfl_data->mesh_data );
      if ( !penalty_bound ) {
        return std::nullopt;
      }
      global_penalty_bound = *penalty_bound;
      if ( include_damping ) {
        const auto damping_rows = assemble_rows( true );
        const auto damping_bound = computeParentVectorCflBound( damping_rows, parent_cfl_data->mesh_data );
        if ( !damping_bound ) {
          return std::nullopt;
        }
        global_damping_bound = *damping_bound;
      }
    } else {
      const auto assemble = [&]( bool damping ) {
        if ( spatial_dim == 2 ) {
          return assembleLegacyCommonPlaneCflMatrix<Exec, 2, 2>( cs_view, parent_coefficients_view, *parent_cfl_data,
                                                                 damping );
        }
        if ( cs_view.getMesh1View().numberOfNodesPerElement() == 3 ) {
          return assembleLegacyCommonPlaneCflMatrix<Exec, 3, 3>( cs_view, parent_coefficients_view, *parent_cfl_data,
                                                                 damping );
        }
        return assembleLegacyCommonPlaneCflMatrix<Exec, 3, 4>( cs_view, parent_coefficients_view, *parent_cfl_data,
                                                               damping );
      };
      const auto penalty_matrix = assemble( false );
      const auto penalty_eig =
          computeParentCflEigenvalue( penalty_matrix, parent_cfl_data->mesh_data, criteria.estimate_nodal_penalty_cfl );
      if ( !penalty_eig ) {
        return std::nullopt;
      }
      global_penalty_bound = *penalty_eig;
      if ( include_damping ) {
        const auto damping_matrix = assemble( true );
        const auto damping_eig = computeParentCflEigenvalue( damping_matrix, parent_cfl_data->mesh_data,
                                                             criteria.estimate_nodal_penalty_cfl );
        if ( !damping_eig ) {
          return std::nullopt;
        }
        global_damping_bound = *damping_eig;
      }
    }
  }
#endif

  if ( criteria.nodal_penalty_cfl ) {
    if ( use_surface_penalty_cfl ) {
      global_penalty_bound = std::min( global_penalty_bound, global_penalty_trace_bound );
    }
    const RealT nodal_penalty_dt = calculator.finalizeNodalPenaltyCfl( global_penalty_bound, global_damping_bound );
    if ( std::isfinite( nodal_penalty_dt ) && nodal_penalty_dt > 0.0 ) {
      global_dt = std::min( global_dt, nodal_penalty_dt );
    } else if ( global_penalty_bound > 0.0 || global_damping_bound > 0.0 ) {
      SLIC_ERROR( "Nodal penalty CFL produced an invalid timestep from positive contact bounds." );
      return std::nullopt;
    }
  }

  return global_dt == no_timestep_vote ? std::numeric_limits<RealT>::infinity() : global_dt;
}

}  // namespace detail

//------------------------------------------------------------------------------
bool CouplingScheme::computeCommonPlaneTimeStep( RealT& dt )
{
  auto& mesh1 = getMesh1();
  auto& mesh2 = getMesh2();

  const TimestepSettings settings = detail::makeTimestepSettings( *this );
  const TimestepCalculator calculator( settings );
  const detail::MfemParentPenaltyCflData* parent_cfl_data = nullptr;
  bool use_parent_penalty_cfl = false;
#ifdef BUILD_REDECOMP
  use_parent_penalty_cfl = settings.active_criteria.nodal_penalty_cfl && hasMfemData();
  std::optional<detail::MfemParentPenaltyCflData> transfer_data;
  if ( use_parent_penalty_cfl && getMfemMeshData()->HasRedecompMesh() ) {
    transfer_data.emplace( detail::prepareMfemParentPenaltyCfl( *this ) );
    parent_cfl_data = &*transfer_data;
  }
#endif
  if ( !calculator.anyEnabled() ) {
    dt = std::numeric_limits<RealT>::infinity();
    return true;
  }
  if ( ( use_parent_penalty_cfl && !calculator.validateParentPenaltyCflData( parent_cfl_data ) ) ||
       !calculator.validateRequiredFields( mesh1.getView(), mesh2.getView(), use_parent_penalty_cfl ) ) {
    return false;
  }

  const int spatial_dim = spatialDim();
  bool meshes_share_dofs = ( m_mesh_id1 == m_mesh_id2 );
#ifdef BUILD_REDECOMP
  meshes_share_dofs = meshes_share_dofs || hasMfemData();
#endif
  const IndexT first_dof_count = mesh1.numberOfNodes() * spatial_dim;
  const IndexT second_dof_count = mesh2.numberOfNodes() * spatial_dim;
  const IndexT mesh2_dof_offset = meshes_share_dofs ? 0 : first_dof_count;
  const IndexT num_planes = getNumActivePairs();
  const IndexT size_row_sums = meshes_share_dofs ? axom::utilities::max( first_dof_count, second_dof_count )
                                                 : first_dof_count + second_dof_count;
  const int allocator_id = getAllocatorId();
  const RealT current_dt = dt > 0.0 ? dt : 0.0;
  const bool include_damping = ( m_enforcementOptions.penalty_options.constraint_type == KINEMATIC_AND_RATE ) ||
                               ( m_contactModel == VISCOUS_TANGENTIAL );
  const bool include_tangential_damping = ( m_contactModel == VISCOUS_TANGENTIAL );

  const auto vote = dispatchExecutionMode( getExecutionMode(), [&]<ExecutionMode Exec>() {
    return detail::computeCommonPlaneTimeStep<Exec>( getView(), calculator, current_dt, num_planes, size_row_sums,
                                                     allocator_id, spatial_dim, include_damping,
                                                     include_tangential_damping, mesh2_dof_offset, parent_cfl_data );
  } );
  if ( !vote ) {
    return false;
  }
  dt = *vote;
  return true;
}

//------------------------------------------------------------------------------
void CouplingScheme::writeInterfaceOutput( const std::string& dir, const VisType v_type, const int cycle,
                                           const RealT t )
{
  int dim = this->spatialDim();
  if ( m_parameters.vis_cycle_incr > 0 && !( cycle % m_parameters.vis_cycle_incr ) ) {
    switch ( m_contactMethod ) {
      case SINGLE_MORTAR:
      case ALIGNED_MORTAR:
      case MORTAR_WEIGHTS:
      case COMMON_PLANE:
        WriteContactPlaneMeshToVtk( dir, v_type, m_id, m_mesh_id1, m_mesh_id2, dim, cycle, t );
        break;
      default:
        // Can this be called on root? SRW
        SLIC_INFO(
            "CouplingScheme::writeInterfaceOutput(): " << "output routine not yet written for interface method. " );
        break;
    }  // end-switch
  }  // end-if
  return;
}

//------------------------------------------------------------------------------
void CouplingScheme::updatePairReportingData( const FaceGeomException face_exception )
{
  switch ( face_exception ) {
    case NO_FACE_GEOM_EXCEPTION: {
      // no-op
      break;
    }
    case FACE_ORIENTATION: {
      ++this->m_pairReportingData.numBadOrientation;
      break;
    }
    case INVALID_FACE_INPUT: {
      ++this->m_pairReportingData.numBadFaceGeometry;
      break;
    }
    case DEGENERATE_OVERLAP: {
      ++this->m_pairReportingData.numBadOverlaps;
      break;
    }
    case FACE_VERTEX_INDEX_EXCEEDS_OVERLAP_VERTICES: {
      // no-op; this is a very specific, in-the-weeds computational geometry
      // debug print and does not indicate an issue with the host-code mesh
      break;
    }
    default:
      break;
  }  // end switch
}

//------------------------------------------------------------------------------
void CouplingScheme::printPairReportingData()
{
  SLIC_DEBUG_IF( getInterfacePairs().size() > 0, this->getNumActivePairs() * 100. / getInterfacePairs().size()
                                                     << "% of binned interface pairs are active contact candidates." );

  SLIC_DEBUG_IF( this->m_pairReportingData.numBadOrientation > 0,
                 "Number of bad orientations is "
                     << this->m_pairReportingData.numBadOrientation << " equaling "
                     << this->m_pairReportingData.numBadOrientation * 100. / getInterfacePairs().size()
                     << "% of total number of binned interface pairs." );

  SLIC_DEBUG_IF( this->m_pairReportingData.numBadFaceGeometry > 0,
                 "Number of bad face geometries is "
                     << this->m_pairReportingData.numBadFaceGeometry << " equaling "
                     << this->m_pairReportingData.numBadFaceGeometry * 100. / getInterfacePairs().size()
                     << "% of total number of binned interface pairs." );

  SLIC_DEBUG_IF( this->m_pairReportingData.numBadOverlaps > 0,
                 "Number of bad contact overlaps is "
                     << this->m_pairReportingData.numBadOverlaps << " equaling "
                     << this->m_pairReportingData.numBadOverlaps * 100. / getInterfacePairs().size()
                     << "% of total number of binned interface pairs." );
}

//------------------------------------------------------------------------------
void CouplingScheme::enableEnzyme( [[maybe_unused]] bool useEnzyme )
{
#ifdef TRIBOL_USE_ENZYME
  this->m_useEnzyme = useEnzyme;
#else
  SLIC_WARNING( "CouplingScheme::enableEnzyme(): Tribol is not built with Enzyme. Continuing without Enzyme support." );
#endif
}

//------------------------------------------------------------------------------
void CouplingScheme::createNodalNormalJacobianData()
{
  m_dfdnJacobian = std::make_unique<MethodData>();
  m_dndxJacobian = std::make_unique<MethodData>();
}

//------------------------------------------------------------------------------
CouplingScheme::Viewer::Viewer( CouplingScheme& cs )
    : m_parameters( cs.m_parameters ),
      m_effective_binning_proximity_scale( cs.getEffectiveBinningProximityScale() ),
      m_contact_mode( cs.m_contactMode ),
      m_contact_case( cs.m_contactCase ),
      m_contact_method( cs.m_contactMethod ),
      m_enforcement_options( cs.m_enforcementOptions ),
      m_mesh1( cs.getMesh1().getView() ),
      m_mesh2( cs.getMesh2().getView() ),
      m_cg_pairs( cs.m_cg_pairs )
{
}

} /* namespace tribol */
