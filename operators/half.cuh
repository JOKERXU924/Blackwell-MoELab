#include <mma.h>
__global__ void cast16(const float *x, half *y, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n)
    y[i] = __float2half_rn(x[i]);
}
void convert(const float *x, half *y, int n) {
  cast16<<<(n + 255) / 256, 256>>>(x, y, n);
  CK(cudaGetLastError());
}
__global__ void tensor16(Call d, const half *w, const half *x, float *y) {
  using namespace nvcuda;
  __shared__ __align__(32) half a[256], b[256];
  __shared__ __align__(32) float o[256];
  int row = blockIdx.y * 16, col = blockIdx.x * 16, l = threadIdx.x;
  wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> A;
  wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> B;
  wmma::fragment<wmma::accumulator, 16, 16, 16, float> C;
  wmma::fill_fragment(C, 0.f);
  for (int k = 0; k < d.k; k += 16) {
    for (int i = l; i < 256; i += 32) {
      int r = row + i / 16, n = col + i / 16, t = k + i % 16;
      a[i] = r < d.n && t < d.k ? x[r * d.ldb + t] : __float2half(0.f);
      b[i] = n < d.m && t < d.k ? w[n * d.lda + t] : __float2half(0.f);
    }
    __syncwarp();
    wmma::load_matrix_sync(A, a, 16);
    wmma::load_matrix_sync(B, b, 16);
    wmma::mma_sync(C, A, B, C);
    __syncwarp();
  }
  wmma::store_matrix_sync(o, C, 16, wmma::mem_row_major);
  __syncwarp();
  for (int i = l; i < 256; i += 32) {
    int r = row + i / 16, n = col + i % 16;
    if (r < d.n && n < d.m)
      y[r * d.ldc + n] = o[i];
  }
}
void mixed_run(int id, cublasHandle_t h, Call d, const half *w, const half *x,
               float *y) {
  if (id == 11) {
    tensor16<<<dim3((d.m + 15) / 16, (d.n + 15) / 16), 32>>>(d, w, x, y);
    CK(cudaGetLastError());
    return;
  }
  ensure(id == 10);
  float alpha = 1, beta = 0;
  auto t = d.trans ? CUBLAS_OP_T : CUBLAS_OP_N;
  if (d.batch == 1)
    ok(cublasGemmEx(h, t, CUBLAS_OP_N, d.m, d.n, d.k, &alpha, w, CUDA_R_16F,
                    d.lda, x, CUDA_R_16F, d.ldb, &beta, y, CUDA_R_32F, d.ldc,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
  else
    ok(cublasGemmStridedBatchedEx(
        h, t, CUBLAS_OP_N, d.m, d.n, d.k, &alpha, w, CUDA_R_16F, d.lda, d.sa, x,
        CUDA_R_16F, d.ldb, d.sb, &beta, y, CUDA_R_32F, d.ldc, d.sc, d.batch,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
}
