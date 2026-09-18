#ifndef CORE_CONE_DATA_HEADER
#define CORE_CONE_DATA_HEADER

#include <cstdint>

enum class ConeTypes : std::uint8_t { PSD };

struct PSDData {
  int matrix_size;
  bool is_complex;

  PSDData(int dim, bool is_complex)
      : matrix_size(dim), is_complex(is_complex) {};

  int degree() const { return matrix_size; }

  int num_variables() const {
    return (is_complex ? matrix_size * matrix_size
                       : matrix_size * (matrix_size + 1) / 2);
  }
};

#endif /*CORE_CONE_DATA_HEADER*/
