#ifndef CONVERSIONS_HEADER
#define CONVERSIONS_HEADER

#include <Eigen/Core>
#include <unsupported/Eigen/Tensor>

using namespace Eigen;

enum class SolversEnum { Unset, NesterovTodd };

enum class ConeTypeEnum { PSD };

void vec_to_mat(const Vector<double, Dynamic>& vec,
                Matrix<double, Dynamic, Dynamic>& out);
void mat_to_vec(const Matrix<double, Dynamic, Dynamic>& mat,
                Vector<double, Dynamic>& out);
void tens_to_mat(const Tensor<double, 3>& T,
                 Matrix<double, Dynamic, Dynamic>& out);
void mat_to_tens(const Matrix<double, Dynamic, Dynamic>& M,
                 Tensor<double, 3>& out);

#endif /*CONVERSIONS_HEADER*/
