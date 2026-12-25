#include "kernels.cuh"
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <cuda_runtime.h>
#include <stdexcept>
#include <vector>
#define CHECK(call)                                                            \
  if ((call) != cudaSuccess)                                                   \
  throw std::runtime_error(#call)
int main() {
  for (int m : {1, 7, 17, 32}) {
    int k = 1024, n = 33;
    float *x, *f, *out;
    fp8 *q;
    CHECK(cudaMallocManaged(&x, (m + n) * k * 4));
    CHECK(cudaMallocManaged(&f, (m + n) * 4));
    CHECK(cudaMallocManaged(&q, (m + n) * k));
    CHECK(cudaMallocManaged(&out, m * n * 4));
    for (int i = 0; i < (m + n) * k; i++)
      x[i] = i < k && m > 1 ? 0.0f : sinf(i * .19f) * cosf(i * .107f);
    encode8<<<m + n, 256>>>(x, q, f, k);
    mma8<<<dim3((n + 7) / 8, (m + 15) / 16), 32>>>(q, q + m * k, f, f + m, out,
                                                   m, n, k);
    CHECK(cudaDeviceSynchronize());
    double peak = 0;
    for (int r = 0; r < m; r++)
      for (int c = 0; c < n; c++) {
        double z = 0;
        for (int j = 0; j < k; j++)
          z += double(float(q[r * k + j])) * float(q[(m + c) * k + j]);
        double ref = z * f[r] * f[m + c];
        double err = fabs(ref - out[r * n + c]);
        if (!std::isfinite(err) || err > 3e-4 + 1e-4 * fabs(ref))
          return 2;
        peak = fmax(peak, err);
      }
    printf("W8A8 m=%d n=%d k=%d max_abs=%g\n", m, n, k, peak);
    CHECK(cudaFree(x));
    CHECK(cudaFree(f));
    CHECK(cudaFree(q));
    CHECK(cudaFree(out));
  }
}
