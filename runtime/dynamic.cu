#include "../engine/inv_freq.hpp"
#include "kernels.cuh"
#include "consistent.hpp"
#include "ordered.cuh"
struct Packed4 {
 const unsigned char *code,*zero;
 const float *scale,*smooth;
 int width,base;
 __device__ void operator+=(int offset){base+=offset;}
 __device__ float operator[](int j)const{
  int i=base+j;
  int q=(code[i/2]>>(4*(i&1)))&15;
  return (q-int(zero[i/128]))*scale[i/128]/smooth[j];
 }
};
#include <cfloat>
#include <cmath>
#include <cublas_v2.h>
#include <cuda_runtime.h>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <json.hpp>
#include <map>
#include <memory>
#include <numeric>
#include <set>
#include <vector>
using namespace std;
using J = nlohmann::json;
namespace fs = std::filesystem;
void require(bool ok, string why) {
  if (!ok)
    throw runtime_error(why);
}
void ck(cudaError_t e) { require(e == cudaSuccess, cudaGetErrorString(e)); }
void blas(cublasStatus_t e) {
  require(e == CUBLAS_STATUS_SUCCESS, "cuBLAS error");
}
template <class T> struct Buf {
  T *p = nullptr;
  size_t size = 0;
  Buf(size_t n = 0) {
    if (n)
      alloc(n);
  }
  void alloc(size_t n) {
    require(!p && n && n <= SIZE_MAX / sizeof(T), "allocation size");
    ck(cudaMalloc(&p, n * sizeof(T)));
    size = n;
  }
  Buf(const Buf &) = delete;
  ~Buf() {
    if (p)
      cudaFree(p);
  }
  void put(const T *a, size_t n) {
    require(n <= size, "upload");
    ck(cudaMemcpy(p, a, n * sizeof(T), cudaMemcpyHostToDevice));
  }
  vector<T> get(size_t n) {
    require(n <= size, "download");
    vector<T> v(n);
    ck(cudaMemcpy(v.data(), p, n * sizeof(T), cudaMemcpyDeviceToHost));
    return v;
  }
};
struct Handle {
  cublasHandle_t h;
  Handle() {
    blas(cublasCreate(&h));
    blas(cublasSetMathMode(h, CUBLAS_PEDANTIC_MATH));
  }
  ~Handle() { cublasDestroy(h); }
};
struct Reader {
  struct Field {
    fs::path path;
    size_t start;
    J meta;
  };
  map<string, Field> entries;
  void file(fs::path path) {
    ifstream f(path, ios::binary);
    uint64_t n = 0;
    f.read((char *)&n, 8);
    require(f && n > 1 && n < 1 << 26, "safetensors header");
    string h(n, ' ');
    f.read(h.data(), n);
    require(bool(f), "short header");
    J parsed = J::parse(h);
    for (auto &[name, item] : parsed.items())
      if (name != "__metadata__")
        require(entries.emplace(name, Field{path, n + 8, item}).second,
                "duplicate field");
  }
  template <class T>
  vector<T> read(string name, string dtype, vector<int> shape) {
    require(entries.count(name), "missing tensor " + name);
    auto &r = entries.at(name);
    auto &j = r.meta;
    require(j.at("dtype") == dtype && j.at("shape") == shape,
            "shape or dtype " + name);
    size_t a = j.at("data_offsets")[0], b = j.at("data_offsets")[1], n = 1;
    for (int v : shape) {
      require(v > 0 && n < (1ULL << 32) / v, "shape");
      n *= v;
    }
    require(a <= b && b - a == n * sizeof(T) &&
                b <= fs::file_size(r.path) - r.start,
            "offset");
    vector<T> out(n);
    ifstream f(r.path, ios::binary);
    f.seekg(r.start + a);
    f.read((char *)out.data(), n * sizeof(T));
    require(bool(f), "truncated tensor");
    return out;
  }
};
struct Weight {
  Buf<float> f, s, sm;
  Buf<bf> b;
  Buf<fp8> q;
  Buf<unsigned char> code, zero;
  int group = 0;
};
struct Request {
  string id;
  uint64_t gen;
  vector<int> prompt, generated, blocks;
  int cap, pos = 0, offset, need;
  bool ignore;
  int draft;
};
struct Runtime {
  int hidden, kv, layers, mlp, vocab, limit, eos, block, pages, budget, slots,
      chunk;
  bool moe;
  float eps;
  string mode;
  Handle handle;
  map<string, Weight> weights;
  Buf<float> keys, values, workspace, freq;
  Buf<int> table;
  Buf<Row> meta;
  Buf<fp8> activation;
  Buf<float> as;
  int64_t n8 = 0, n4 = 0, fused4=0;
  ofstream audit;
  bool aligned=false,tc=false;
  int fusion_limit=1;
  vector<int> spans;
  void norm(const float*x,const float*w,float*y,int rows,int width) {
#ifdef CONSISTENT
    if(aligned){
      int heads=rows/accumulate(spans.begin(),spans.end(),0);
      int offset=0;
      for(int m:spans){
        exact_norm(x+offset,w,y+offset,m*heads,width,eps);
        offset+=m*heads*width;
      }
      return;
    }
#endif
    rms<<<rows,256>>>(x,w,y,width,eps);
  }
  vector<int> free;
  deque<Request> pending;
  vector<Request> active;
  set<string> ids;
  uint64_t next = 1;
  int credit = 0;
  int divup(int n) const { return (n + block - 1) / block; }
  Runtime(fs::path root, string precision, int count, int bs, int tokens,
          int maxseq, int per)
      : mode(precision) {
    require(count > 0 && count <= 8192 && bs > 0 && bs <= 128 &&
                tokens >= maxseq && maxseq >= 1 && tokens <= 256 && per >= 1 &&
                per <= tokens,
            "limits");
    if (auto path = getenv("MOELAB_AUDIT")) {
      audit.open(path, ios::binary);
      require(bool(audit), "audit open");
    }
    string policy=getenv("MOELAB_W4")?getenv("MOELAB_W4"):"auto";
    require(policy=="auto"||policy=="off"||policy=="force","MOELAB_W4 mode");
    fusion_limit=policy=="force"?16:(policy=="off"?0:1);
    pages = count;
    block = bs;
    budget = tokens;
    slots = maxseq;
    chunk = per;
    J config = J::parse(ifstream(root / "config.json"));
    moe = config.at("model_type") == "olmoe";
    require(moe || config.at("model_type") == "qwen3", "architecture");
    hidden = moe ? 2048 : 1024;
    kv = moe ? 2048 : 1024;
    layers = moe ? 16 : 28;
    vocab = moe ? 50304 : 151936;
    mlp = moe ? 1024 : 3072;
    limit = moe ? 4096 : 40960;
    eps = moe ? 1e-5 : 1e-6;
    eos = moe ? 50279 : 151645;
    require(
        config["num_hidden_layers"] == layers &&
            config["hidden_size"] == hidden && config["vocab_size"] == vocab &&
            config["num_attention_heads"] == H &&
            config["num_key_value_heads"] == kv / D &&
            config["intermediate_size"] == mlp &&
            config["hidden_act"] == "silu" &&
            config["tie_word_embeddings"] == !moe &&
            config["eos_token_id"] == eos &&
            config.value("head_dim", 128) == 128 &&
            config.value("rms_norm_eps", eps) == eps &&
            config["rope_theta"] == (moe ? 10000 : 1000000) &&
            config["rope_scaling"].is_null() && config["clip_qkv"].is_null() &&
            !config.value("attention_bias", false) &&
            !config.value("use_sliding_window", false) &&
            (!moe || (config["num_experts"] == 64 &&
                      config["num_experts_per_tok"] == 8 &&
                      config["norm_topk_prob"] == false)),
        "unsupported config");
    require(int64_t(count) * bs * kv < INT_MAX, "KV indexing");
#ifdef CONSISTENT
    tc=mode=="fp8tc"||mode=="fp8mlp";
    aligned=!moe && (tc||mode=="fp8ref"||mode=="awq"||mode=="gptq");
#endif
    require((aligned&&(tc||mode=="fp8ref"))||mode == "fp32" || mode == "w8a8" || mode == "awq" || mode == "gptq",
            "precision");
    keys.alloc(size_t(count) * bs * kv * layers);
    values.alloc(keys.size);
    table.alloc(slots * divup(limit));
    meta.alloc(budget);
    freq.alloc(64);
    workspace.alloc(2048 * 2048);
    activation.alloc(budget * 3072);
    as.alloc(budget);
    vector<float> inv(64);
    for (int i = 0; i < 64; i++)
      inv[i] = 1.0f / powf(moe ? 10000.f : 1000000.f, i / 64.f);
    freq.put(moe ? inv.data() : InvFreq, 64);
    for (int i = 0; i < count; i++)
      free.push_back(i);
    Reader reader;
    if (moe) {
      J index = J::parse(ifstream(root / "model.safetensors.index.json"));
      set<string> files;
      for (auto &v : index.at("weight_map"))
        files.insert(v.get<string>());
      for (auto &file : files) {
        require(fs::path(file).filename() == file, "shard path");
        reader.file(root / file);
      }
    } else
      reader.file(root / "model.safetensors");
    bool four = mode == "awq" || mode == "gptq";
    if (four) {
      require(!moe, "W4 calibration covers Qwen3 only");
      reader.file(root / (mode + ".safetensors"));
    }
    auto load = [&](string name, int n, int k = 0, bool quant = false,
                    bool expert = false) {
      Weight &w = weights[name];
      int size = k ? n * k : n;
      if (four && quant) {
        w.group = 128;
        auto c = reader.read<unsigned char>(name + ".codes", "U8", {n, k / 2});
        auto z =
            reader.read<unsigned char>(name + ".zero", "U8", {n, k / w.group});
        auto s = reader.read<float>(name + ".scale", "F32", {n, k / w.group});
        auto sm = reader.read<float>(name + ".smooth", "F32", {k});
        for (float x : s)
          require(isfinite(x) && x > 0, "scale");
        for (float x : sm)
          require(isfinite(x) && x > 0, "smooth");
        for (auto x : z)
          require(x <= 15, "zero");
        w.code.alloc(c.size());
        w.code.put(c.data(), c.size());
        w.zero.alloc(z.size());
        w.zero.put(z.data(), z.size());
        w.s.alloc(s.size());
        w.s.put(s.data(), s.size());
        w.sm.alloc(k);
        w.sm.put(sm.data(), k);
        return;
      }
      auto cpu = reader.read<bf>(name + ".weight", "BF16",
                                 k ? vector<int>{n, k} : vector<int>{n});
      bool fp = quant && (mode == "w8a8"||tc||mode=="fp8ref") && (mode!="fp8mlp" || name.find(".mlp.")!=string::npos);
      if (expert && !fp) {
        w.b.alloc(size);
        w.b.put(cpu.data(), size);
        return;
      }
      Buf<bf> tmp(size);
      tmp.put(cpu.data(), size);
      if (fp) {
        w.q.alloc(size);
        w.s.alloc(n);
        expand<<<(size + 255) / 256, 256>>>(tmp.p, workspace.p, size);
        encode8<<<n, 256>>>(workspace.p, w.q.p, w.s.p, k);
      } else {
        w.f.alloc(size);
        expand<<<(size + 255) / 256, 256>>>(tmp.p, w.f.p, size);
      }
      ck(cudaGetLastError());
    };
    load("model.embed_tokens", vocab, hidden);
    if (moe)
      load("lm_head", vocab, hidden);
    load("model.norm", hidden);
    for (int i = 0; i < layers; i++) {
      string p = "model.layers." + to_string(i) + ".", a = p + "self_attn.",
             m = p + "mlp.";
      load(p + "input_layernorm", hidden);
      load(p + "post_attention_layernorm", hidden);
      load(a + "q_norm", moe ? Q : D);
      load(a + "k_norm", moe ? kv : D);
      load(a + "q_proj", Q, hidden, true);
      load(a + "k_proj", kv, hidden, true);
      load(a + "v_proj", kv, hidden, true);
      load(a + "o_proj", hidden, Q, true);
      if (moe)
        load(m + "gate", 64, hidden);
      for (int e = 0; e < (moe ? 64 : 1); e++) {
        string b = m + (moe ? "experts." + to_string(e) + "." : "");
        load(b + "gate_proj", mlp, hidden, true, moe);
        load(b + "up_proj", mlp, hidden, true, moe);
        load(b + "down_proj", hidden, mlp, true, moe);
      }
    }
    ck(cudaDeviceSynchronize());
  }
  void linear(string name, const float *x, float *y, int m, int k, int n) {
    auto &w = weights.at(name);
    if (w.q.p) {
      encode8<<<m, 256>>>(x, activation.p, as.p, k);
#ifdef CONSISTENT
      if(aligned){
        int start=0;
        for(int size:spans){
          exact_linear(handle.h,activation.p+start*k,w.q.p,y+start*n,size,k,n,as.p+start,w.s.p,tc);
          start+=size;
        }
      }else
#endif
      mma8<<<dim3((n + 7) / 8, (m + 15) / 16), 32>>>(activation.p, w.q.p, as.p,
                                                     w.s.p, y, m, n, k);
      if (audit.is_open()) {
        audit << name << " " << m << " " << k << " " << n << "\n";
        for (auto pair : {make_pair(x, m * k),
                          make_pair(static_cast<const float *>(y), m * n)}) {
          vector<float> host(pair.second);
          ck(cudaMemcpy(host.data(), pair.first, host.size() * 4,
                        cudaMemcpyDeviceToHost));
          audit.write((char *)host.data(), host.size() * 4);
        }
        require(bool(audit), "audit write");
      }
      n8++;
      return;
    }
    const float *ptr = w.f.p;
    if (w.code.p) {
      if(aligned && !getenv("MOELAB_W4_UNPACK") && *max_element(spans.begin(),spans.end())<=fusion_limit){
        Packed4 packed{w.code.p,w.zero.p,w.s.p,w.sm.p,k,0};
        int start=0;
        for(int size:spans){
          ordered_projection<<<(size*n+7)/8,256>>>(packed,x+start*k,y+start*n,size,n,k);
          start+=size;
          fused4++;
        }
        n4++;
        return;
      }
      unpack4<<<(n * k + 255) / 256, 256>>>(w.code.p, w.s.p, w.zero.p, w.sm.p,
                                            workspace.p, k, w.group, n * k);
      ptr = workspace.p;
      n4++;
    } else if (w.b.p) {
      expand<<<(n * k + 255) / 256, 256>>>(w.b.p, workspace.p, n * k);
      ptr = workspace.p;
    }
#ifdef CONSISTENT
    if(aligned){
      int start=0;
      for(int size:spans){
        exact_linear(handle.h,x+start*k,ptr,y+start*n,size,k,n,nullptr,nullptr,false);
        start+=size;
      }
      return;
    }
#endif
    const float one = 1, zero = 0;
    blas(cublasSgemm(handle.h, CUBLAS_OP_T, CUBLAS_OP_N, n, m, k, &one, ptr, k,
                     x, k, &zero, y, n));
  }
#include "forward.inc"
#include "handoff.inc"
#include "scheduler.inc"
};
#include "driver.inc"
