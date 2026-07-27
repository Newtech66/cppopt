#ifndef UTIL_HEADER
#define UTIL_HEADER

enum class SolversEnum { Unset, NesterovTodd };

enum class ConeTypeEnum { PSD };

void vec_to_mat(const Ref<const Vector<double, Dynamic>> &vec,
                Matrix<double, Dynamic, Dynamic> &out) {
    int msz = out.rows();
    for (int i = 0; i < msz; i++) {
        for (int j = i; j < msz; j++) {
            out(j, i) = vec(j * (j + 1) / 2 + i);
        }
    }
}

void mat_to_vec(const Ref<const Matrix<double, Dynamic, Dynamic>> &mat,
                Vector<double, Dynamic> &out) {
    int msz = mat.rows();
    for (int i = 0; i < msz; i++) {
        for (int j = i; j < msz; j++) {
            out(j * (j + 1) / 2 + i) = mat(j, i);
        }
    }
}

#endif /*UTIL_HEADER*/
