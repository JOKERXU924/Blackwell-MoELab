#include "calls.hpp"
#include <cuda_runtime.h>
#include <climits>
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <algorithm>
#include <chrono>
#include <cuda_fp16.h>
#include <cuda_profiler_api.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <random>
#include <sstream>
using namespace std;

using U = unsigned long long;
void ensure(bool b, string msg = "invariant") {
  if (!b)
    throw runtime_error(msg);
}
void ok(cublasStatus_t s) {
  ensure(s == CUBLAS_STATUS_SUCCESS, cublasGetStatusString(s));
}
void check_cuda(cudaError_t result) {
  if (result != cudaSuccess) throw runtime_error(cudaGetErrorString(result));
}
#define CK(x) check_cuda(x)

class DeviceBuffer {
  float *ptr = nullptr;
public:
  explicit DeviceBuffer(size_t count) {
    CK(cudaMalloc(&ptr, count * sizeof(float)));
  }
  ~DeviceBuffer() { cudaFree(ptr); }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  float *data() const { return ptr; }
};
struct Shape {
  Call c;
  string set;
  int offset = 0;
  U A, B, C;
  void bounds() {
    auto [N, M, K, la, lb, lc, sa, sb, sc, h, t] = c;
    ensure(M >= 1 && N >= 1 && K >= 1 && M <= 65535 && N <= 200000 &&
               K <= 4096 && la >= (t ? K : N) && lb >= K && lc >= N && h >= 1 &&
               h <= 16,
           "dimensions");
    ensure(sa >= 0 && sb >= 0 && sc >= 0 && sa <= INT_MAX && sb <= INT_MAX &&
               sc <= INT_MAX,
           "stride");
    A = sa * (h - 1) + U(t ? N - 1 : K - 1) * la + (t ? K : N);
    B = sb * (h - 1) + U(M - 1) * lb + K;
    C = sc * (h - 1) + U(M - 1) * lc + N;
    ensure(max({A, B, C}) <= INT_MAX - 128 &&
               (h == 1 || sc >= U(M - 1) * lc + N),
           "overflow");
  }
  bool eligible() const { return c.batch == 1 && c.trans; }
};
vector<Shape> catalog() {
  ifstream in("shapes.csv");
  string line;
  getline(in, line);
  vector<Shape> v;
  while (getline(in, line)) {
    replace(line.begin(), line.end(), ',', ' ');
    istringstream f(line);
    Shape s{};
    auto &c = s.c;
    string id, op;
    f >> id >> s.set >> c.n >> c.m >> c.k >> op >> c.lda >> c.ldb >> c.ldc >>
        c.sa >> c.sb >> c.sc >> c.batch;
    c.trans = op == "TN";
    ensure(f && id == c.id() && (op == "TN" || op == "NN"));
    s.bounds();
    v.push_back(s);
  }
  ensure(v.size() == 39);
  return v;
}
__global__ void scalar(Call d, const float *w, const float *x, float *y) {
  int r = blockIdx.y * 16 + threadIdx.y, n = blockIdx.x * 16 + threadIdx.x;
  if (r >= d.n || n >= d.m)
    return;
  float v = 0;
  for (int i = 0; i < d.k; i++)
    v = fmaf(w[n * d.lda + i], x[r * d.ldb + i], v);
  y[r * d.ldc + n] = v;
}
// BM x BN output tile, (BM/R)*(BN/S) threads per block.
template <int BM, int BN, int R, int S>
__global__ void tiled(Call d, const float *w, const float *x, float *y) {
  __shared__ float a[BM][17], b[BN][17];
  int i = threadIdx.x / (BN / S), j = threadIdx.x % (BN / S);
  int row = blockIdx.y * BM, col = blockIdx.x * BN;
  float sum[R][S] = {};
  for (int k = 0; k < d.k; k += 16) {
    for (int q = threadIdx.x; q < BM * 16; q += blockDim.x) {
      int r = row + q / 16, t = k + q % 16;
      a[q / 16][q % 16] = r < d.n && t < d.k ? x[r * d.ldb + t] : 0;
    }
    for (int q = threadIdx.x; q < BN * 16; q += blockDim.x) {
      int n = col + q / 16, t = k + q % 16;
      b[q / 16][q % 16] = n < d.m && t < d.k ? w[n * d.lda + t] : 0;
    }
    __syncthreads();
#pragma unroll
    for (int t = 0; t < 16; t++) {
#pragma unroll
      for (int u = 0; u < R; u++) {
#pragma unroll
        for (int v = 0; v < S; v++)
          sum[u][v] =
              fmaf(a[i + u * (BM / R)][t], b[j + v * (BN / S)][t], sum[u][v]);
      }
    }
    __syncthreads();
  }
  for (int u = 0; u < R; u++)
    for (int v = 0; v < S; v++) {
      int r = row + i + u * (BM / R), n = col + j + v * (BN / S);
      if (r < d.n && n < d.m)
        y[r * d.ldc + n] = sum[u][v];
    }
}
// One warp reduces K for a column. Multiple rows reuse the same weight.
template <int R, bool vec, int W>
__global__ void warp_dot(Call d, const float *w, const float *x, float *y) {
  int lane = threadIdx.x % 32, n = blockIdx.x * W + threadIdx.x / 32,
      r = blockIdx.y * R;
  if (n >= d.m)
    return;
  w += n * d.lda;
  float z[R] = {};
  int first = 0;
  if constexpr (vec) {
    for (int k = lane * 4; k + 3 < d.k; k += 128) {
      float4 a = *reinterpret_cast<const float4 *>(w + k);
#pragma unroll
      for (int u = 0; u < R; u++)
        if (r + u < d.n) {
          float4 b = *reinterpret_cast<const float4 *>(x + (r + u) * d.ldb + k);
          z[u] = fmaf(a.w, b.w,
                      fmaf(a.z, b.z, fmaf(a.y, b.y, fmaf(a.x, b.x, z[u]))));
        }
    }
    first = d.k / 4 * 4;
  }
  for (int k = first + lane; k < d.k; k += 32) {
    float a = w[k];
#pragma unroll
    for (int u = 0; u < R; u++)
      if (r + u < d.n)
        z[u] = fmaf(a, x[(r + u) * d.ldb + k], z[u]);
  }
#pragma unroll
  for (int u = 0; u < R; u++) {
    for (int j = 16; j; j /= 2)
      z[u] += __shfl_down_sync(0xffffffff, z[u], j);
    if (!lane && r + u < d.n)
      y[(r + u) * d.ldc + n] = z[u];
  }
}
vector<string> names = {"blas",       "naive", "shared16", "reg16x2", "reg32x2",
                        "tile64x8x2", "warp",  "vec4",     "gemv",    "small4",
                        "halfblas",   "wmma",  "tile32x4", "tile64x4"};
bool aligned(Call d, const void *w, const void *x) {
  return !((uintptr_t(w) | uintptr_t(x) | U(d.lda) * 4 | U(d.ldb) * 4) & 15);
}
int legal(int id, Call d, const void *w, const void *x) {
  if (!d.trans || d.batch != 1)
    return (id == 10 || id == 11) ? 10 : 0;
  if (id == 8 && d.n != 1)
    return 0;
  if (id >= 7 && id <= 9 && !aligned(d, w, x))
    return 6;
  return id;
}
void fp(int id, cublasHandle_t h, Call d, const float *w, const float *x,
        float *y) {
  auto grid = [&](int m, int n) {
    return dim3((d.m + n - 1) / n, (d.n + m - 1) / m);
  };
  switch (id) {
  case 0:
    d.invoke(h, w, x, y);
    return;
  case 1:
    scalar<<<grid(16, 16), dim3(16, 16)>>>(d, w, x, y);
    break;
  case 2:
    tiled<16, 16, 1, 1><<<grid(16, 16), 256>>>(d, w, x, y);
    break;
  case 3:
    tiled<16, 16, 2, 2><<<grid(16, 16), 64>>>(d, w, x, y);
    break;
  case 4:
    tiled<32, 32, 2, 2><<<grid(32, 32), 256>>>(d, w, x, y);
    break;
  case 12:
    tiled<32, 32, 4, 4><<<grid(32, 32), 64>>>(d, w, x, y);
    break;
  case 13:
    tiled<64, 64, 4, 4><<<grid(64, 64), 256>>>(d, w, x, y);
    break;
  case 5:
    tiled<64, 64, 8, 2><<<grid(64, 64), 256>>>(d, w, x, y);
    break;
  case 6:
    warp_dot<1, false, 4><<<grid(1, 4), 128>>>(d, w, x, y);
    break;
  case 7:
    warp_dot<1, true, 4><<<grid(1, 4), 128>>>(d, w, x, y);
    break;
  case 8:
    warp_dot<1, true, 1><<<grid(1, 1), 32>>>(d, w, x, y);
    break;
  case 9:
    warp_dot<4, true, 4><<<grid(4, 4), 128>>>(d, w, x, y);
    break;
  default:
    throw runtime_error("backend");
  }
  CK(cudaGetLastError());
}
#ifdef ENABLE_HALF
#include "half.cuh"
#endif

__global__ void seed_data(float *p, int n, int seed, int mode) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n)
    return;
  unsigned v = (unsigned(i) * 2654435761u) ^ unsigned(seed * 31337);
  v = (v ^ (v >> 16)) * 0x7feb352du;
  v ^= v >> 15;
  p[i] = mode == 0   ? float((1LL * i * seed) % 31 - 15) / 16
         : mode == 1 ? (int(v % 20001) - 10000) * 0.0001f
                     : ((i & 1) ? -1024.f : 1024.f);
}
struct Events {
  cudaEvent_t a, b;
  Events() {
    CK(cudaEventCreate(&a));
    CK(cudaEventCreate(&b));
  }
  ~Events() {
    cudaEventDestroy(a);
    cudaEventDestroy(b);
  }
};
using Clock = chrono::steady_clock;
ofstream checks, raw;
int samples = 30, inner = 20;
void run(Shape s, cublasHandle_t h, int mode, int round, bool mixed,
         int profile = -1) {
  s.bounds();
  auto d = s.c;
  DeviceBuffer A(s.A + 64), B(s.B + 64), C(s.C + 64), D(s.C + 64);
  float *w = A.data() + s.offset, *x = B.data() + s.offset,
        *y = C.data() + 16 + s.offset, *ref = D.data() + 16 + s.offset;
  seed_data<<<(s.A + 255) / 256, 256>>>(w, s.A, 3, mode);
  seed_data<<<(s.B + 255) / 256, 256>>>(x, s.B, 5, mode);
  CK(cudaGetLastError());
  vector<int> ids = {0};
  if (s.eligible()) {
    for (int i : {1, 2, 3, 4, 12, 13, 5, 6, 7, 8, 9})
      if (legal(i, d, w, x) == i)
        ids.push_back(i);
  }
#ifdef ENABLE_HALF
  DeviceBuffer aw(mixed ? s.A + 64 : 1), ax(mixed ? s.B + 64 : 1);
  half *hw = (half *)aw.data() + s.offset, *hx = (half *)ax.data() + s.offset;
  if (mixed) {
    ids = {10};
    if (s.eligible())
      ids.push_back(11);
    convert(w, hw, s.A);
    convert(x, hx, s.B);
  }
#endif
  auto launch = [&](int i, float *out) {
#ifdef ENABLE_HALF
    if (mixed) {
      mixed_run(i, h, d, hw, hx, out);
      return;
    }
#endif
    fp(i, h, d, w, x, out);
  };
  if (profile >= 0) {
    ensure(find(ids.begin(), ids.end(), profile) != ids.end());
    for (int i = 0; i < 7; i++)
      launch(profile, y);
    CK(cudaDeviceSynchronize());
    CK(cudaProfilerStart());
    launch(profile, y);
    CK(cudaDeviceSynchronize());
    CK(cudaProfilerStop());
    return;
  }
  auto bytes = (s.C + 64) * 4;
  CK(cudaMemset(D.data(), 0xff, bytes));
  launch(ids[0], ref);
  vector<float> gold(s.C + 64), out(s.C + 64);
  CK(cudaMemcpy(gold.data(), D.data(), bytes, cudaMemcpyDeviceToHost));
  vector<char> live(gold.size());
  for (int z = 0; z < d.batch; z++)
    for (int r = 0; r < d.n; r++)
      for (int n = 0; n < d.m; n++)
        live[16 + s.offset + z * d.sc + r * d.ldc + n] = 1;
  if (mode == 0) {
    for (int z = 0; z < d.batch; z++)
      for (int r : {0, d.n - 1})
        for (int n : {0, d.m - 1}) {
          double expected = 0;
          for (int k = 0; k < d.k; k++) {
            long long i = z * d.sa + (d.trans ? n * d.lda + k : k * d.lda + n),
                      j = z * d.sb + r * d.ldb + k;
            expected += double((i * 3 % 31 - 15) * (j * 5 % 31 - 15)) / 256;
          }
          ensure(gold[16 + s.offset + z * d.sc + r * d.ldc + n] == expected,
                 "CPU corner");
        }
  }
  mt19937 rng(50905 + round);
  shuffle(ids.begin(), ids.end(), rng);
  Events events;
  for (int id : ids) {
    CK(cudaMemset(C.data(), 0xff, bytes));
    launch(id, y);
    CK(cudaMemcpy(out.data(), C.data(), bytes, cudaMemcpyDeviceToHost));
    double mx = 0;
    int bad = 0;
    for (size_t j = 0; j < gold.size(); j++) {
      if (!live[j]) {
        uint32_t sentinel = 0xffffffffu;
        bad += memcmp(&gold[j], &sentinel, 4) != 0 ||
               memcmp(&out[j], &sentinel, 4) != 0;
        continue;
      }
      double e = abs(double(out[j]) - gold[j]);
      mx = max(mx, e);
      bad += !isfinite(out[j]) || !isfinite(gold[j]) ||
             e > (mode == 1 ? 0.0003 + 0.0001 * abs(gold[j]) : 0);
    }
    checks << d.id() << "," << s.set << "," << s.offset << "," << mode << ","
           << names[id] << "," << d.m * d.n * d.batch << "," << mx << "," << bad
           << endl;
    ensure(!bad, "mismatch " + names[id] + " " + d.id());
    if (round < 0)
      continue;
    for (int j = -7; j < samples; j++) {
      auto epoch = chrono::duration_cast<chrono::nanoseconds>(
                       chrono::system_clock::now().time_since_epoch())
                       .count();
      auto a = Clock::now();
      CK(cudaEventRecord(events.a));
      for (int i = 0; i < inner; i++)
        launch(id, y);
      CK(cudaEventRecord(events.b));
      CK(cudaEventSynchronize(events.b));
      auto ns =
          chrono::duration_cast<chrono::nanoseconds>(Clock::now() - a).count();
      float ms;
      CK(cudaEventElapsedTime(&ms, events.a, events.b));
      ensure(ms > 0);
      if (j >= 0)
        raw << round << "," << d.id() << "," << names[id] << "," << j << ","
            << epoch << "," << inner << "," << ms << "," << ns << "\n";
    }
  }
}
int main(int argc, char **argv) {
  ensure(argc >= 4);
  string dir = argv[1];
  int round = stoi(argv[2]);
  int precision = stoi(argv[3]);
  ensure(precision == 0 || precision == 1, "precision");
  bool mixed = precision;
#ifndef ENABLE_HALF
  ensure(!mixed);
#endif
  CK(cudaSetDevice(0));
  cublasHandle_t h;
  ok(cublasCreate(&h));
  ok(cublasSetMathMode(h, mixed ? CUBLAS_DEFAULT_MATH : CUBLAS_PEDANTIC_MATH));
  auto v = catalog();
  if (round == -3) {
    ensure(argc == 6);
    int m = stoi(argv[4]), id = stoi(argv[5]);
    for (auto s : v)
      if (s.c.n == m && s.c.m == 2048 && s.c.k == 1024 && s.eligible()) {
        run(s, h, 0, round, mixed, id);
        ok(cublasDestroy(h));
        return 0;
      }
    return 1;
  }
  checks.exceptions(ios::failbit | ios::badbit);
  checks.open(dir + "/check.csv");
  checks << "id,set,offset,input,backend,elements,max_abs,bad\n";
  if (round >= 0) {
    raw.exceptions(ios::failbit | ios::badbit);
    raw.open(dir + "/raw.csv");
    raw << setprecision(10)
        << "round,id,backend,sample,epoch_ns,inner,event_ms,wall_ns\n";
    if (round == 0) {
      inner = 5;
      samples = 11;
    }
  }
  if (round == -2 || round == -1) {
    if (round == -2)
      v.clear();
    for (int offset : {0, 1})
      for (int m : {1, 5, 17, 67}) {
        Shape s{{19, m, 21, 24, 28, 23, 0, 0, 0, 1, true}, "padded", offset};
        s.bounds();
        v.push_back(s);
        ensure(legal(7, s.c, (void *)uintptr_t(16 + 4 * offset),
                     (void *)uintptr_t(16 + 4 * offset)) == (offset ? 6 : 7));
      }
    for (int k : {0, -1, 4097, INT_MAX}) {
      Shape bad{{1024, 7, k, 1024, 1024, 1024, 0, 0, 0, 1, true}, "invalid"};
      bool rejected = false;
      try {
        bad.bounds();
      } catch (runtime_error &) {
        rejected = true;
      }
      ensure(rejected);
    }
    Shape huge{{200000, 65535, 128, 128, 128, 200000, 0, 0, 0, 1, true},
               "invalid"};
    bool rejected = false;
    try {
      huge.bounds();
    } catch (runtime_error &) {
      rejected = true;
    }
    ensure(rejected);
  }
  shuffle(v.begin(), v.end(), mt19937(50905 + round));
  for (auto s : v) {
    if (round == 0 && s.set == "holdout")
      continue;
    run(s, h, 0, round, mixed);
    if (round == -1)
      for (int mode : {1, 2})
        run(s, h, mode, round, mixed);
  }
  CK(cudaDeviceSynchronize());
  ok(cublasDestroy(h));
  cout << "PASS " << dir << endl;
}
