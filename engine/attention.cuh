// Q [R,16,128], K,V [past+R,8,128]. One CTA per row and query head.
// valid is an optional physical key mask. The engine compacts pads before
// assigning positions. Standalone masked tests also exercise empty tiles.
__global__ void online(const float *q, const float *k, const float *v,
                       float *out, int past, const unsigned char *valid) {
  constexpr int T = 128;
  __shared__ float tmp[T], prob[T];
  int t = threadIdx.x, r = blockIdx.x / Heads, h = blockIdx.x % Heads;
  int limit = past + r + 1, base = r * Query + h * Dim;
  int g = h / (Heads / KvHeads) * Dim;
  float m = -CUDART_INF_F, den = 0, acc = 0;
  if (valid && !valid[limit - 1]) {
    out[base + t] = 0;
    return;
  }
  for (int start = 0; start < limit; start += T) {
    int j = start + t;
    bool use = j < limit && (!valid || valid[j]);
    float z = -CUDART_INF_F;
    if (use) {
      float dot = 0;
#pragma unroll 8
      for (int a = 0; a < Dim; a++)
        dot = fmaf(q[base + a], k[j * Kv + g + a], dot);
      z = dot * 0.08838834764831844f;
    }
    tmp[t] = z;
    __syncthreads();
    for (int u = T / 2; u; u >>= 1) {
      if (t < u)
        tmp[t] = fmaxf(tmp[t], tmp[t + u]);
      __syncthreads();
    }
    float tile = tmp[0];
    __syncthreads();
    if (tile == -CUDART_INF_F)
      continue;
    float next = fmaxf(m, tile), scale = den == 0 ? 0 : expf(m - next);
    float p = use ? expf(z - next) : 0;
    tmp[t] = prob[t] = p;
    __syncthreads();
    for (int u = T / 2; u; u >>= 1) {
      if (t < u)
        tmp[t] += tmp[t + u];
      __syncthreads();
    }
    den = den * scale + tmp[0];
    m = next;
    acc *= scale;
    int width = min(T, limit - start);
    // Single-tile rows can normalize before PV as the denominator is final.
    if (limit <= T)
      prob[t] /= den;
    __syncthreads();
    for (int u = 0; u < width; u++) {
      if (!valid || valid[start + u])
        acc = fmaf(prob[u], v[(start + u) * Kv + g + t], acc);
    }
    __syncthreads();
  }
  out[base + t] = den == 0 ? 0 : (limit <= T ? acc : acc / den);
}

__global__ void rotate_commit(float *q, const float *k, const float *v,
                              float *key, float *value, const float *co,
                              const float *si) {
  int r = blockIdx.x / (Heads + KvHeads), h = blockIdx.x % (Heads + KvHeads),
      d = threadIdx.x;
  bool isq = h < Heads;
  int a = r * (isq ? Query : Kv) + (isq ? h : h - Heads) * Dim + d,
      b = a + Dim / 2;
  const float *src = isq ? q : k;
  float *dst = isq ? q : key;
  float x = src[a], y = src[b], c = co[r * Dim + d], s = si[r * Dim + d];
  dst[a] = x * c - y * s;
  dst[b] = y * c + x * s;
  if (!isq) {
    value[a] = v[a];
    value[b] = v[b];
  }
}
