#ifndef COMMON_CONE_SPECIFICATIONS_HEADER
#define COMMON_CONE_SPECIFICATIONS_HEADER

enum class ConeTypes { PSD };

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

#endif /*COMMON_CONE_SPECIFICATION_HEADER*/
