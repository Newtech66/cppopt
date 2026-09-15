#ifndef COMMON_CONVERSIONS_HEADER
#define COMMON_CONVERSIONS_HEADER

#include <Eigen/Core>
#include <complex>
#include <unsupported/Eigen/Tensor>

template <bool is_complex>
void vec_to_mat(
    const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& vec,
    Eigen::Ref<Eigen::Matrix<
        std::conditional_t<is_complex, std::complex<double>, double>,
        Eigen::Dynamic, Eigen::Dynamic>>
        out);
template <bool is_complex>
void mat_to_vec(
    const Eigen::Ref<const Eigen::Matrix<
        std::conditional_t<is_complex, std::complex<double>, double>,
        Eigen::Dynamic, Eigen::Dynamic>>& mat,
    Eigen::Ref<Eigen::Vector<double, Eigen::Dynamic>> out);
template <bool is_complex>
void mat_to_tens(
    const Eigen::Ref<
        const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& M,
    Eigen::Tensor<std::conditional_t<is_complex, std::complex<double>, double>,
                  3>& out);
template <bool is_complex>
void tens_to_mat(
    const Eigen::TensorRef<const Eigen::Tensor<
        std::conditional_t<is_complex, std::complex<double>, double>, 3>>& T,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> out);

#endif /*COMMON_CONVERSIONS_HEADER*/
