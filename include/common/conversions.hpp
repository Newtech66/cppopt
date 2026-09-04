#ifndef COMMON_CONVERSIONS_HEADER
#define COMMON_CONVERSIONS_HEADER

#include <Eigen/Core>
#include <unsupported/Eigen/Tensor>

void vec_to_mat(
    const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& vec,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> out);
void mat_to_vec(const Eigen::Ref<
                    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>
                    mat,
                Eigen::Ref<Eigen::Vector<double, Eigen::Dynamic>> out);
void tens_to_mat(
    const Eigen::TensorRef<const Eigen::Tensor<double, 3>>& T,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> out);
void mat_to_tens(const Eigen::Ref<const Eigen::Matrix<double, Eigen::Dynamic,
                                                      Eigen::Dynamic>>& M,
                 Eigen::TensorRef<Eigen::Tensor<double, 3>> out);

#endif /*COMMON_CONVERSIONS_HEADER*/
