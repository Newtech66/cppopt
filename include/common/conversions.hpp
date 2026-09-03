#ifndef COMMON_CONVERSIONS_HEADER
#define COMMON_CONVERSIONS_HEADER

#include <Eigen/Core>
#include <unsupported/Eigen/Tensor>

void vec_to_mat(const Eigen::Vector<double, Eigen::Dynamic>& vec,
                Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& out);
void mat_to_vec(
    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& mat,
    Eigen::Vector<double, Eigen::Dynamic>& out);
void tens_to_mat(const Eigen::Tensor<double, 3>& T,
                 Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& out);
void mat_to_tens(const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>& M,
                 Eigen::Tensor<double, 3>& out);

#endif /*COMMON_CONVERSIONS_HEADER*/
