#include <cfloat>
#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <math_constants.h>
using bf = __nv_bfloat16;
using fp8 = __nv_fp8_e4m3;
constexpr int D = 128, H = 16, Q = 2048;
struct Row {
  int token, pos, seq, offset;
};
__global__ void expand(const bf *src, float *dst, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    dst[i] = float(src[i]);
}
__global__ void embed(const Row *r, const float *w, float *y, int width) {
  for (int i = threadIdx.x; i < width; i += blockDim.x)
    y[blockIdx.x * width + i] = w[r[blockIdx.x].token * width + i];
}
__global__ void rms(const float *x, const float *w, float *y, int width,
                    float eps) {
  __shared__ float a[256];
  int t = threadIdx.x, s = blockIdx.x * width;
  float u = 0;
  for (int i = t; i < width; i += 256)
    u += x[s + i] * x[s + i];
  a[t] = u;
  __syncthreads();
  for (int j = 128; j; j >>= 1) {
    if (t < j)
      a[t] += a[t + j];
    __syncthreads();
  }
  float f = rsqrtf(a[0] / width + eps);
  for (int i = t; i < width; i += 256)
    y[s + i] = (x[s + i] * f) * w[i];
}
__global__ void rotate(float *x, const Row *row, const float *freq, int heads) {
  int t = threadIdx.x, r = blockIdx.x / heads, idx = blockIdx.x * D + t;
  float a = x[idx], b = x[idx + D / 2],
        angle = (row[r].offset + row[r].pos) * freq[t];
  float c = cosf(angle), s = sinf(angle);
  x[idx] = a * c - b * s;
  x[idx + D / 2] = b * c + a * s;
}
struct Pages {
  float *keys, *values;
  int *table;
  int stride, block, width;
  __device__ int address(int seq, int pos) const {
    return (table[seq * stride + pos / block] * block + pos % block) * width;
  }
};
__global__ void commit(Pages p, const Row *r, const float *k, const float *v) {
  int i = blockIdx.x, addr = p.address(r[i].seq, r[i].pos);
  for (int d = threadIdx.x; d < p.width; d += 256) {
    p.keys[addr + d] = k[i * p.width + d];
    p.values[addr + d] = v[i * p.width + d];
  }
}
// One block per packed query and head. Logical positions resolve via a
// request-specific page table for both K and V, without repacking the cache.
__global__ void paged(Pages p, const Row *rows, const float *q, float *out) {
  __shared__ float temp[D], prob[D];
  int r = blockIdx.x / H, t = threadIdx.x, i = blockIdx.x * D;
  int g = (blockIdx.x % H) / (Q / p.width) * D, seq = rows[r].seq,
      limit = rows[r].pos + 1;
  float m = -CUDART_INF_F, den = 0, acc = 0;
  for (int start = 0; start < limit; start += D) {
    int j = start + t;
    float score = -CUDART_INF_F;
    if (j < limit) {
      const float *key = p.keys + p.address(seq, j) + g;
      float dot = 0;
      for (int k = 0; k < D; k++)
        dot = fmaf(q[i + k], key[k], dot);
      score = dot * 0.08838834764831844f;
    }
    temp[t] = score;
    __syncthreads();
    for (int s = 64; s; s /= 2) {
      if (t < s)
        temp[t] = fmaxf(temp[t], temp[t + s]);
      __syncthreads();
    }
    float nm = fmaxf(m, temp[0]);
    __syncthreads();
    float decay = expf(m - nm);
    temp[t] = prob[t] = expf(score - nm);
    __syncthreads();
    for (int s = 64; s; s /= 2) {
      if (t < s)
        temp[t] += temp[t + s];
      __syncthreads();
    }
    den = den * decay + temp[0];
    acc *= decay;
    m = nm;
    for (int s = 0; s < min(D, limit - start); s++)
      acc = fmaf(prob[s], p.values[p.address(seq, start + s) + g + t], acc);
    __syncthreads();
  }
  out[i + t] = acc / den;
}
__global__ void add(float *y, const float *x, int n, float weight = 1) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    y[i] += x[i] * weight;
}
__global__ void silu(float *g, const float *up, int n) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < n)
    g[i] = (g[i] / (1 + expf(-g[i]))) * up[i];
}
__global__ void encode8(const float *x, fp8 *q, float *scale, int width) {
  __shared__ float a[256];
  int t = threadIdx.x, s = blockIdx.x * width;
  float peak = 0;
  for (int i = t; i < width; i += 256)
    peak = fmaxf(peak, fabsf(x[s + i]));
  a[t] = peak;
  __syncthreads();
  for (int j = 128; j; j /= 2) {
    if (t < j)
      a[t] = fmaxf(a[t], a[t + j]);
    __syncthreads();
  }
  float f = a[0] == 0 ? 1.0f : fmaxf(a[0] / 448.0f, FLT_MIN);
  if (t == 0)
    scale[blockIdx.x] = f;
  for (int i = t; i < width; i += 256)
    q[s + i] = fp8(x[s + i] / f);
}
// A [M,K], B [N,K]. K multiple of 32. Each lane loads four packed E4M3s.
__global__ void mma8(const fp8 *a, const fp8 *b, const float *as,
                     const float *bs, float *y, int m, int n, int k) {
  int lane = threadIdx.x, t = lane / 4, c = lane % 4;
  int row = blockIdx.y * 16 + t, col = blockIdx.x * 8 + t;
  float d[4] = {};
  for (int u = 0; u < k; u += 32) {
    unsigned x[4], w[2];
    for (int j = 0; j < 4; j++) {
      int i = row + (j % 2) * 8;
      x[j] = i < m ? *reinterpret_cast<const unsigned *>(a + i * k + u + c * 4 +
                                                         (j / 2) * 16)
                   : 0;
    }
    for (int j = 0; j < 2; j++)
      w[j] = col < n ? *reinterpret_cast<const unsigned *>(b + col * k + u +
                                                           c * 4 + j * 16)
                     : 0;
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(x[0]), "r"(x[1]), "r"(x[2]), "r"(x[3]), "r"(w[0]),
                   "r"(w[1]));
  }
  for (int i = 0; i < 4; i++) {
    int r = row + 8 * (i / 2), j = blockIdx.x * 8 + 2 * c + i % 2;
    if (r < m && j < n)
      y[r * n + j] = d[i] * as[r] * bs[j];
  }
}
// Project-native W4 format. Low nibble first, groups along K.
__global__ void unpack4(const unsigned char *codes, const float *scale,
                        const unsigned char *zero, const float *smooth,
                        float *dst, int width, int group, int count) {
  int i = blockIdx.x * 256 + threadIdx.x;
  if (i < count) {
    int q = (codes[i / 2] >> (4 * (i % 2))) & 15;
    dst[i] = (q - int(zero[i / group])) * scale[i / group] / smooth[i % width];
  }
}
