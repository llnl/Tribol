// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

/**
 * @file
 * @brief Lightweight type-safe MPI communicator queries and allreduce helpers.
 */
#ifndef SRC_SHARED_INFRASTRUCTURE_MPI_HPP_
#define SRC_SHARED_INFRASTRUCTURE_MPI_HPP_

#include <type_traits>

#include "shared/common/BasicTypes.hpp"

#ifdef TRIBOL_USE_MPI
#include <mpi.h>
#endif

namespace shared::mpi {

#ifdef TRIBOL_USE_MPI

namespace detail {

/**
 * @brief Map a C++ scalar type to its corresponding MPI_Datatype.
 * @tparam T Unqualified scalar type supported by MPI reductions and transfers.
 * @return MPI_Datatype matching T.
 */
template <typename T>
inline MPI_Datatype mpiDatatype() = delete;

template <>
inline MPI_Datatype mpiDatatype<bool>()
{
  return MPI_C_BOOL;
}

template <>
inline MPI_Datatype mpiDatatype<int>()
{
  return MPI_INT;
}

template <>
inline MPI_Datatype mpiDatatype<long>()
{
  return MPI_LONG;
}

template <>
inline MPI_Datatype mpiDatatype<long long>()
{
  return MPI_LONG_LONG;
}

template <>
inline MPI_Datatype mpiDatatype<unsigned int>()
{
  return MPI_UNSIGNED;
}

template <>
inline MPI_Datatype mpiDatatype<unsigned long>()
{
  return MPI_UNSIGNED_LONG;
}

template <>
inline MPI_Datatype mpiDatatype<unsigned long long>()
{
  return MPI_UNSIGNED_LONG_LONG;
}

template <>
inline MPI_Datatype mpiDatatype<float>()
{
  return MPI_FLOAT;
}

template <>
inline MPI_Datatype mpiDatatype<double>()
{
  return MPI_DOUBLE;
}

}  // namespace detail

/**
 * @brief Return the MPI_Datatype corresponding to a C++ scalar type (ignoring cv-qualifiers).
 * @tparam T Scalar type supported by detail::mpiDatatype.
 * @return Corresponding MPI_Datatype.
 */
template <typename T>
inline MPI_Datatype datatype()
{
  return detail::mpiDatatype<std::remove_cv_t<T>>();
}

/**
 * @brief Query the calling process's rank in the given communicator.
 * @param comm MPI communicator.
 * @return Zero-based rank of this process.
 */
inline int rank( CommT comm )
{
  int my_rank = 0;
  MPI_Comm_rank( comm, &my_rank );
  return my_rank;
}

/**
 * @brief Query the number of processes in the given communicator.
 * @param comm MPI communicator.
 * @return Total number of ranks in comm.
 */
inline int size( CommT comm )
{
  int num_ranks = 1;
  MPI_Comm_size( comm, &num_ranks );
  return num_ranks;
}

/**
 * @brief Check whether MPI_Init has been called.
 * @return True if MPI is initialized.
 */
inline bool isInitialized()
{
  int initialized = 0;
  MPI_Initialized( &initialized );
  return initialized != 0;
}

/**
 * @brief Perform an MPI_Allreduce on a single scalar value and return the reduced result.
 * @tparam T Scalar type supported by datatype<T>().
 * @param comm MPI communicator.
 * @param local_value Calling rank's local value.
 * @param op MPI reduction operation (for example MPI_SUM, MPI_MIN, MPI_MAX, MPI_LAND, MPI_LOR).
 * @return Reduced value across all ranks in comm.
 */
template <typename T>
inline T allreduceValue( CommT comm, T local_value, MPI_Op op )
{
  MPI_Allreduce( MPI_IN_PLACE, &local_value, 1, datatype<T>(), op, comm );
  return local_value;
}

/**
 * @brief Perform an in-place MPI_Allreduce on a contiguous array.
 * @tparam T Element type supported by datatype<T>().
 * @param comm MPI communicator.
 * @param data Pointer to the first element to reduce in place.
 * @param count Number of elements to reduce.
 * @param op MPI reduction operation.
 */
template <typename T>
inline void allreduce( CommT comm, T* data, int count, MPI_Op op )
{
  MPI_Allreduce( MPI_IN_PLACE, data, count, datatype<T>(), op, comm );
}

/**
 * @brief Perform an in-place MPI_Allreduce on a contiguous container exposing data() and size().
 * @tparam Container Contiguous container type (for example std::array, std::vector, MdArray, Array1D).
 * @param comm MPI communicator.
 * @param container Container whose elements are reduced in place.
 * @param op MPI reduction operation.
 */
template <typename Container>
inline void allreduce( CommT comm, Container& container, MPI_Op op )
{
  allreduce( comm, container.data(), static_cast<int>( container.size() ), op );
}

/**
 * @brief Return true if and only if local_value is true on every rank in comm.
 * @param comm MPI communicator.
 * @param local_value Calling rank's boolean flag.
 * @return Logical AND across all ranks in comm.
 */
inline bool all( CommT comm, bool local_value ) { return allreduceValue( comm, local_value, MPI_LAND ); }

/**
 * @brief Return true if local_value is true on at least one rank in comm.
 * @param comm MPI communicator.
 * @param local_value Calling rank's boolean flag.
 * @return Logical OR across all ranks in comm.
 */
inline bool any( CommT comm, bool local_value ) { return allreduceValue( comm, local_value, MPI_LOR ); }

#else

/** @brief Return rank 0 when built without MPI. */
inline int rank( CommT ) { return 0; }

/** @brief Return 1 rank when built without MPI. */
inline int size( CommT ) { return 1; }

/** @brief Return false when built without MPI. */
inline bool isInitialized() { return false; }

/** @brief Return local_value unchanged when built without MPI. */
inline bool all( CommT, bool local_value ) { return local_value; }

/** @brief Return local_value unchanged when built without MPI. */
inline bool any( CommT, bool local_value ) { return local_value; }

#endif  // TRIBOL_USE_MPI

}  // namespace shared::mpi

#endif  // SRC_SHARED_INFRASTRUCTURE_MPI_HPP_
