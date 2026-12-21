#pragma once
#include <cublas_v2.h>
#include <stdexcept>
#include <string>
// cuBLAS column-major call descriptor. Logical row-major M,N are n,m.
struct Call {
  int m, n, k, lda, ldb, ldc;
  long long sa, sb, sc;
  int batch;
  bool trans;
  void invoke(cublasHandle_t h, const float *a, const float *b,
              float *c) const {
    const float one = 1, zero = 0;
    auto ta = trans ? CUBLAS_OP_T : CUBLAS_OP_N;
    auto r = batch == 1
                 ? cublasSgemm(h, ta, CUBLAS_OP_N, m, n, k, &one, a, lda, b,
                               ldb, &zero, c, ldc)
                 : cublasSgemmStridedBatched(h, ta, CUBLAS_OP_N, m, n, k, &one,
                                             a, lda, sa, b, ldb, sb, &zero, c,
                                             ldc, sc, batch);
    if (r != CUBLAS_STATUS_SUCCESS)
      throw std::runtime_error(cublasGetStatusString(r));
  }
  std::string id() const {
    return std::string(trans ? "TN" : "NN") + "_" + std::to_string(n) + "_" +
           std::to_string(m) + "_" + std::to_string(k) + "_" +
           std::to_string(batch) + "_" + std::to_string(lda) + "_" +
           std::to_string(ldb) + "_" + std::to_string(ldc) + "_" +
           std::to_string(sa) + "_" + std::to_string(sb) + "_" +
           std::to_string(sc);
  }
};
using Hook = void (*)(const char *, const Call &);
extern thread_local Hook record_call;
