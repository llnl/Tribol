// Copyright (c) Lawrence Livermore National Security, LLC and
// other Tribol Project Developers. See the top-level LICENSE file for details.
//
// SPDX-License-Identifier: (MIT)

#ifndef SRC_TRIBOL_COMMON_CONTAINERS_HPP_
#define SRC_TRIBOL_COMMON_CONTAINERS_HPP_

// C++ includes
#include <utility>

// Tribol includes
#include "tribol/common/BasicTypes.hpp"

namespace tribol {

/**
 * @brief Storage base class for device-compatible free store (heap) allocated
 * arrays
 *
 * @tparam T Datatype stored in array
 */
template <typename T>
class DeviceArrayData {
 protected:
  /// Construct empty storage.
  TRIBOL_HOST_DEVICE DeviceArrayData() : size_{ 0 }, data_{ nullptr } {}

  /**
   * @brief Allocate storage with the requested number of entries.
   * @param size Number of entries to allocate.
   */
  TRIBOL_HOST_DEVICE DeviceArrayData( IndexT size ) : size_{ size }, data_{ new T[size] } {}

  /// Release owned storage.
  TRIBOL_HOST_DEVICE virtual ~DeviceArrayData() { deleteData(); }

  /**
   * @brief Deep-copy another storage object.
   * @param other Storage object to copy.
   */
  TRIBOL_HOST_DEVICE DeviceArrayData( const DeviceArrayData& other ) : DeviceArrayData( other.size_ )
  {
    // deep copy data
    for ( IndexT i{ 0 }; i < size_; ++i ) {
      data_[i] = other.data_[i];
    }
  }

  /**
   * @brief Move storage ownership from another object.
   * @param other Storage object to move from.
   */
  TRIBOL_HOST_DEVICE DeviceArrayData( DeviceArrayData&& other ) : size_{ other.size_ }, data_{ other.data_ }
  {
    // reset other
    other.size_ = 0;
    other.data_ = nullptr;
  }

  /**
   * @brief Deep-copy assign another storage object.
   * @param other Storage object to copy.
   * @return Reference to this storage object.
   */
  TRIBOL_HOST_DEVICE DeviceArrayData& operator=( const DeviceArrayData& other )
  {
    deleteData();
    size_ = other.size_;
    data_ = new T[size_];
    // deep copy data
    for ( IndexT i{ 0 }; i < size_; ++i ) {
      data_[i] = other.data_[i];
    }
    return *this;
  }

  /**
   * @brief Move-assign storage ownership from another object.
   * @param other Storage object to move from.
   * @return Reference to this storage object.
   */
  TRIBOL_HOST_DEVICE DeviceArrayData& operator=( DeviceArrayData&& other )
  {
    deleteData();
    size_ = other.size_;
    data_ = other.data_;
    other.size_ = 0;
    other.data_ = nullptr;
    return *this;
  }

  /// Number of allocated entries.
  IndexT size_;
  /// Pointer to allocated entries.
  T* data_;

 private:
  TRIBOL_HOST_DEVICE void deleteData()
  {
    if ( data_ != nullptr ) {
      delete[] data_;
      size_ = 0;
      data_ = nullptr;
    }
  }
};

/**
 * @brief Simple free store (heap) allocated array that can be created on device
 *
 * @tparam T Datatype stored in array
 */
template <typename T>
class DeviceArray : public DeviceArrayData<T> {
 public:
  /// Construct an empty array.
  TRIBOL_HOST_DEVICE DeviceArray() : DeviceArrayData<T>() {}
  /**
   * @brief Construct an array with the requested number of entries.
   * @param size Number of entries.
   */
  TRIBOL_HOST_DEVICE DeviceArray( IndexT size ) : DeviceArrayData<T>( size ) {}
  /** @brief Release the owned array through the storage base on host or device. */
  TRIBOL_HOST_DEVICE ~DeviceArray() override {}

  /**
   * @brief Deep-copy construct an array.
   * @param other Array to copy.
   */
  TRIBOL_HOST_DEVICE DeviceArray( const DeviceArray& other ) : DeviceArrayData<T>( other ) {}
  /**
   * @brief Move construct an array.
   * @param other Array to move from.
   */
  TRIBOL_HOST_DEVICE DeviceArray( DeviceArray&& other ) : DeviceArrayData<T>( std::move( other ) ) {}

  /**
   * @brief Deep-copy assign an array.
   * @param other Array to copy.
   * @return Reference to this array.
   */
  TRIBOL_HOST_DEVICE DeviceArray& operator=( const DeviceArray& other )
  {
    DeviceArrayData<T>::operator=( other );
    return *this;
  }

  /**
   * @brief Move assign an array.
   * @param other Array to move from.
   * @return Reference to this array.
   */
  TRIBOL_HOST_DEVICE DeviceArray& operator=( DeviceArray&& other )
  {
    DeviceArrayData<T>::operator=( std::move( other ) );
    return *this;
  }

  /**
   * @brief Access an entry by flat index.
   * @param i Flat index.
   * @return Mutable entry reference.
   */
  TRIBOL_HOST_DEVICE T& operator[]( IndexT i ) { return DeviceArrayData<T>::data_[i]; }

  /**
   * @brief Access an entry by flat index.
   * @param i Flat index.
   * @return Immutable entry reference.
   */
  TRIBOL_HOST_DEVICE const T& operator[]( IndexT i ) const { return DeviceArrayData<T>::data_[i]; }

  /**
   * @brief Get the number of entries.
   * @return Number of entries.
   */
  TRIBOL_HOST_DEVICE IndexT size() const { return DeviceArrayData<T>::size_; }

  /**
   * @brief Get the contiguous entry storage.
   * @return Pointer to storage.
   */
  TRIBOL_HOST_DEVICE T* data() const { return DeviceArrayData<T>::data_; }
};

/**
 * @brief Simple free store (heap) allocated two-dimensional array that can be
 * created on device
 *
 * @tparam T Datatype stored in array
 */
template <typename T>
class DeviceArray2D : public DeviceArrayData<T> {
 public:
  /// Construct an empty two-dimensional array.
  TRIBOL_HOST_DEVICE DeviceArray2D() : DeviceArrayData<T>(), height_{ 0 }, width_{ 0 } {}
  /**
   * @brief Construct a two-dimensional array.
   * @param height Number of rows.
   * @param width Number of columns.
   */
  TRIBOL_HOST_DEVICE DeviceArray2D( IndexT height, IndexT width )
      : DeviceArrayData<T>( width * height ), height_{ height }, width_{ width }
  {
  }
  /** @brief Release the owned array through the storage base on host or device. */
  TRIBOL_HOST_DEVICE ~DeviceArray2D() override {}

  /**
   * @brief Deep-copy construct a two-dimensional array.
   * @param other Array to copy.
   */
  TRIBOL_HOST_DEVICE DeviceArray2D( const DeviceArray2D& other )
      : DeviceArrayData<T>( other ), height_{ other.height_ }, width_{ other.width_ }
  {
  }
  /**
   * @brief Move construct a two-dimensional array.
   * @param other Array to move from.
   */
  TRIBOL_HOST_DEVICE DeviceArray2D( DeviceArray2D&& other )
      : DeviceArrayData<T>( std::move( other ) ), height_{ other.height_ }, width_{ other.width_ }
  {
  }

  /**
   * @brief Deep-copy assign a two-dimensional array.
   * @param other Array to copy.
   * @return Reference to this array.
   */
  TRIBOL_HOST_DEVICE DeviceArray2D& operator=( const DeviceArray2D& other )
  {
    DeviceArrayData<T>::operator=( other );
    height_ = other.height_;
    width_ = other.width_;
    return *this;
  }

  /**
   * @brief Move assign a two-dimensional array.
   * @param other Array to move from.
   * @return Reference to this array.
   */
  TRIBOL_HOST_DEVICE DeviceArray2D& operator=( DeviceArray2D&& other )
  {
    DeviceArrayData<T>::operator=( std::move( other ) );
    height_ = other.height_;
    width_ = other.width_;
    other.width_ = 0;
    other.height_ = 0;
    return *this;
  }

  /**
   * @brief Access an entry by flat index.
   * @param i Flat index.
   * @return Mutable entry reference.
   */
  TRIBOL_HOST_DEVICE T& operator[]( IndexT i ) { return DeviceArrayData<T>::data_[i]; }

  /**
   * @brief Access an entry by flat index.
   * @param i Flat index.
   * @return Immutable entry reference.
   */
  TRIBOL_HOST_DEVICE const T& operator[]( IndexT i ) const { return DeviceArrayData<T>::data_[i]; }

  /**
   * @brief Access an entry by row and column.
   * @param i Row index.
   * @param j Column index.
   * @return Mutable entry reference.
   */
  TRIBOL_HOST_DEVICE T& operator()( IndexT i, IndexT j ) { return DeviceArrayData<T>::data_[i + j * height_]; }

  /**
   * @brief Access an entry by row and column.
   * @param i Row index.
   * @param j Column index.
   * @return Immutable entry reference.
   */
  TRIBOL_HOST_DEVICE const T& operator()( IndexT i, IndexT j ) const
  {
    return DeviceArrayData<T>::data_[i + j * height_];
  }

  /**
   * @brief Get the number of entries.
   * @return Number of entries.
   */
  TRIBOL_HOST_DEVICE IndexT size() const { return DeviceArrayData<T>::size_; }

  /**
   * @brief Get the contiguous entry storage.
   * @return Pointer to storage.
   */
  TRIBOL_HOST_DEVICE T* data() const { return DeviceArrayData<T>::data_; }

  /**
   * @brief Get the number of rows.
   * @return Number of rows.
   */
  TRIBOL_HOST_DEVICE IndexT height() const { return height_; }

  /**
   * @brief Get the number of columns.
   * @return Number of columns.
   */
  TRIBOL_HOST_DEVICE IndexT width() const { return width_; }

  /**
   * @brief Fill every entry with a value.
   * @param value Value to assign.
   */
  TRIBOL_HOST_DEVICE void fill( T value )
  {
    for ( int i{ 0 }; i < size(); ++i ) {
      data()[i] = value;
    }
  }

 private:
  IndexT height_;
  IndexT width_;
};

/**
 * @brief Simple automatic storage (stack) allocated array that can be
 * created on device
 */
template <typename T, IndexT N>
class StackArray {
 public:
  /// Construct with the default row width.
  TRIBOL_DEFAULT_HOST_DEVICE StackArray() = default;

  /**
   * @brief Construct with a row width for two-dimensional indexing.
   * @param width Number of columns used by operator().
   */
  TRIBOL_HOST_DEVICE StackArray( IndexT width ) : width_{ width } {}

  /// Destroy stack storage.
  TRIBOL_DEFAULT_HOST_DEVICE ~StackArray() = default;

  /// Copy construct stack storage.
  TRIBOL_DEFAULT_HOST_DEVICE StackArray( const StackArray& other ) = default;
  /// Move construct stack storage.
  TRIBOL_DEFAULT_HOST_DEVICE StackArray( StackArray&& other ) = default;

  /// Copy assign stack storage.
  TRIBOL_DEFAULT_HOST_DEVICE StackArray& operator=( const StackArray& other ) = default;
  /// Move assign stack storage.
  TRIBOL_DEFAULT_HOST_DEVICE StackArray& operator=( StackArray&& other ) = default;

  /// Convert to a mutable pointer to contiguous storage.
  TRIBOL_HOST_DEVICE operator T*() noexcept { return &data_[0]; }
  /// Convert to an immutable pointer to contiguous storage.
  TRIBOL_HOST_DEVICE operator const T*() const noexcept { return &data_[0]; }

  /**
   * @brief Access an entry by flat index.
   * @param i Flat index.
   * @return Mutable entry reference.
   */
  TRIBOL_HOST_DEVICE T& operator[]( IndexT i ) { return data_[i]; }

  /**
   * @brief Access an entry by flat index.
   * @param i Flat index.
   * @return Immutable entry reference.
   */
  TRIBOL_HOST_DEVICE const T& operator[]( IndexT i ) const { return data_[i]; }

  /**
   * @brief Access an entry using row and column indices.
   * @param i Row index.
   * @param j Column index.
   * @return Mutable entry reference.
   */
  TRIBOL_HOST_DEVICE T& operator()( IndexT i, IndexT j ) { return data_[i * width_ + j]; }

  /**
   * @brief Access an entry using row and column indices.
   * @param i Row index.
   * @param j Column index.
   * @return Immutable entry reference.
   */
  TRIBOL_HOST_DEVICE const T& operator()( IndexT i, IndexT j ) const { return data_[i * width_ + j]; }

 private:
  T data_[N];
  IndexT width_;
};

}  // namespace tribol
#endif /* SRC_TRIBOL_COMMON_CONTAINERS_HPP_ */
