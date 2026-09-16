#ifndef COMMON_CONVERSIONS_HEADER
#define COMMON_CONVERSIONS_HEADER

#include <Eigen/Core>
#include <complex>
#include <unsupported/Eigen/Tensor>

/// \brief Convert from a compressed vector representation to a
/// symmetric/Hermitian matrix.
///
/// Only the lower half of the matrix is written to.
template <bool is_complex>
void vec_to_mat(
    const Eigen::Ref<const Eigen::Vector<double, Eigen::Dynamic>>& vec,
    Eigen::Ref<Eigen::Matrix<
        std::conditional_t<is_complex, std::complex<double>, double>,
        Eigen::Dynamic, Eigen::Dynamic>>
        out);
/// \brief Convert from a symmetric/Hermitian matrix to a compressed vector
/// representation.
///
/// Only the lower half of the matrix is read.
template <bool is_complex>
void mat_to_vec(
    const Eigen::Ref<const Eigen::Matrix<
        std::conditional_t<is_complex, std::complex<double>, double>,
        Eigen::Dynamic, Eigen::Dynamic>>& mat,
    Eigen::Ref<Eigen::Vector<double, Eigen::Dynamic>> out);
/// \brief Apply `vec_to_mat()` on each column of a matrix to generate a batch
/// of symmetric/Hermitian matrices. The batch index is the last index.
///
/// The full tensor is written to.
template <bool is_complex>
void mat_to_tens(
    const Eigen::Ref<
        const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>>& M,
    Eigen::Tensor<std::conditional_t<is_complex, std::complex<double>, double>,
                  3>& out);
/// \brief Apply `mat_to_vec()` on each matrix of a batch to generate a matrix
/// where each column is a compressed vector representation. The batch index
/// must be the last index.
///
/// Only the lower half of each matrix is read.
template <bool is_complex>
void tens_to_mat(
    const Eigen::TensorRef<const Eigen::Tensor<
        std::conditional_t<is_complex, std::complex<double>, double>, 3>>& T,
    Eigen::Ref<Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>> out);

#endif /*COMMON_CONVERSIONS_HEADER*/
