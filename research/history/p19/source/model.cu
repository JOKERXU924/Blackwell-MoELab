#include "model.hpp"
#include "inv_freq.hpp"

#include <cublas_v2.h>
#include <math_constants.h>
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace qwen {
void check_cuda(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

DeviceBuffer::DeviceBuffer(std::size_t count) {
    check_cuda(cudaMalloc(&data_, count * sizeof(float)));
}

DeviceBuffer::~DeviceBuffer() { if (data_) cudaFree(data_); }

namespace {
constexpr int Block = 128;

template<class Launch>
void launch(Launch fn) {
    fn();
    check_cuda(cudaGetLastError());
}

void check_blas(cublasStatus_t status) {
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error(std::string("cuBLAS: ") + cublasGetStatusString(status));
}

class Blas {
public:
    Blas() {
        check_blas(cublasCreate(&handle));
        const auto status = cublasSetMathMode(handle, CUBLAS_PEDANTIC_MATH);
        if (status != CUBLAS_STATUS_SUCCESS) {
            cublasDestroy(handle);
            check_blas(status);
        }
    }
    ~Blas() { cublasDestroy(handle); }

    void gemm(cublasOperation_t op_a, int m, int n, int k,
              const float* a, int lda, const float* b, int ldb, float* c, int ldc,
              float alpha = 1.0f) const {
        const float zero = 0;
        check_blas(cublasSgemm(handle, op_a, CUBLAS_OP_N, m, n, k, &alpha, a, lda, b, ldb, &zero, c, ldc));
    }
    // Q:[T,H,D] and packed K:[H,S,D]. Produce row-major [H,T,S].
    void dot(const float* q,const float* k,float* scores,int rows,int total) const {
        const float one=1.f,zero=0.f;
        check_blas(cublasSgemmStridedBatched(handle,CUBLAS_OP_T,CUBLAS_OP_N,
            total,rows,Dim,&one,k,Dim,total*Dim,q,Query,Dim,
            &zero,scores,total,1LL*total*rows,Heads));
    }
    // P:[H,T,S], packed V:[H,S,D]. Use the same batch shape as eager GQA.
    void weighted(const float* p,const float* v,float* out,int rows,int total) const {
        const float one=1.f,zero=0.f;
        check_blas(cublasSgemmStridedBatched(handle,CUBLAS_OP_N,CUBLAS_OP_N,
            Dim,rows,total,&one,v,Dim,total*Dim,p,total,1LL*total*rows,
            &zero,out,Dim,rows*Dim,Heads));
    }
    // W is row-major [out,in]. Column-major views compute C^T = W * X^T.
    void linear(const float* x, const float* w, float* out, int rows, int in, int width) const {
        gemm(CUBLAS_OP_T, width, rows, in, w, in, x, in, out, width);
    }
private:
    cublasHandle_t handle{};
};

__global__ void embedding(const int* ids, const float* weights, float* out) {
    const int row = blockIdx.x;
    for (int i = threadIdx.x; i < Hidden; i += blockDim.x)
        out[row * Hidden + i] = weights[std::size_t(ids[row]) * Hidden + i];
}

__global__ void norm(const float* in, const float* weight, float* out, int width) {
    // Reproduce the FP32 reference reduction tree. Adjacent lanes combine
    // first inside each warp, after the inter-warp partial sums.
    __shared__ float sums[256];
    const int t = threadIdx.x;
    const int start = blockIdx.x * width;
    int height = 1;
    while (height < 16 && height * 2 <= gridDim.x) height *= 2;
    int lanes = min(width == Dim ? Dim : Hidden/4, 512/height);
    float accum[4] = {};
    if (t < lanes) {
        for (int i = 0; i < 4; ++i) {
            for (int j = width == Dim ? t+i*lanes : 4*t+i; j < width; j += 4*lanes) {
                float v = in[start+j];
                accum[i] += v*v;
            }
        }
        sums[t] = ((accum[0]+accum[1])+accum[2])+accum[3];
    }
    __syncthreads();
    for (int n=lanes/2; n>=32; n/=2) {
        if (t<n) sums[t] += sums[t+n];
        __syncthreads();
    }
    for (int n=1; n<32; n*=2) {
        if (t<32 && t%(2*n)==0) sums[t] += sums[t+n];
        __syncthreads();
    }
    const float scale = rsqrtf(sums[0] / width + Epsilon);
    for (int i = t; i < width; i += Block) out[start + i] = (in[start + i] * scale) * weight[i];
}

__global__ void frequencies(const float* inv, float* cosine, float* sine, int position) {
    const int d = threadIdx.x;
    const float angle = (position + int(blockIdx.x)) * inv[d % (Dim/2)];
    cosine[blockIdx.x * Dim + d] = cosf(angle);
    sine[blockIdx.x * Dim + d] = sinf(angle);
}

__global__ void rope(float* tensor, const float* cosine, const float* sine, int heads) {
    const int position = blockIdx.x / heads;
    const int h = blockIdx.x * Dim;
    const int d = threadIdx.x;
    const float x = tensor[h + d], y = tensor[h + d + Dim / 2];
    const float c = cosine[position * Dim + d], s = sine[position * Dim + d];
    tensor[h + d] = x * c - y * s;
    tensor[h + d + Dim / 2] = y * c + x * s;
}

__global__ void pack_kv(const float* src,float* dst,int total) {
    const int row = blockIdx.x % total, head = blockIdx.x / total;
    dst[blockIdx.x*Dim+threadIdx.x] =
        src[row*Kv+head/(Heads/KvHeads)*Dim+threadIdx.x];
}

__global__ void join_heads(const float* input, float* out, int rows) {
    const int row = blockIdx.x % rows, head = blockIdx.x / rows;
    out[row*Query+head*Dim+threadIdx.x]=input[blockIdx.x*Dim+threadIdx.x];
}

__global__ void softmax(float* scores, int keys, int past) {
    __shared__ float cache[Block];
    const int row = blockIdx.x, t = threadIdx.x;
    const int limit = past + row + 1;
    float* values = scores + std::size_t(row) * keys;
    for (int i=t; i<limit; i+=Block) values[i]*=0.08838834764831844f;
    __syncthreads();
    // For short sequences preserve the reference pairwise order, including
    // zero-probability masked columns. No thread reads an invalid column.
    if (keys<=32) {
        if (t>=32) return;
        int span=1;
        while (span<keys) span*=2;
        const float x = t<limit ? values[t] : -CUDART_INF_F;
        float m=x;
        for(int step=span/2;step;step/=2) m=fmaxf(m,__shfl_xor_sync(0xffffffff,m,step));
        const float p=t<limit ? expf(x-m) : 0.0f;
        float sum=p;
        for(int step=span/2;step;step/=2) sum+=__shfl_xor_sync(0xffffffff,sum,step);
        if(t<keys) values[t]=p/sum;
        return;
    }
    float max_value = -CUDART_INF_F;
    for (int i = t; i < limit; i += Block) max_value = fmaxf(max_value, values[i]);
    cache[t] = max_value;
    __syncthreads();
    for (int width = Block / 2; width; width /= 2) {
        if (t < width) cache[t] = fmaxf(cache[t], cache[t + width]);
        __syncthreads();
    }
    max_value = cache[0];
    __syncthreads();
    float sum = 0;
    for (int i = t; i < keys; i += Block) {
        const float p = i < limit ? expf(values[i] - max_value) : 0.0f;
        values[i] = p;
        sum += p;
    }
    cache[t] = sum;
    __syncthreads();
    for (int width = Block / 2; width; width /= 2) {
        if (t < width) cache[t] += cache[t + width];
        __syncthreads();
    }
    for (int i = t; i < keys; i += Block) values[i] /= cache[0];
}

__global__ void add(float* x, const float* y, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] += y[i];
}

__global__ void swiglu(float* gate, const float* up, int n) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) gate[i] = (gate[i] / (1.0f + expf(-gate[i]))) * up[i];
}

__global__ void head_major(const float* input, float* output, int rows) {
    const int r = blockIdx.x / KvHeads, h = blockIdx.x % KvHeads, d = threadIdx.x;
    output[(h * rows + r) * Dim + d] = input[r * Kv + h * Dim + d];
}

int checked_capacity(int capacity) {
    if (capacity <= 0 || capacity > MaxPosition) throw std::invalid_argument("invalid cache capacity");
    return capacity;
}
}

struct Model::Impl {
    const Weights& weights;
    Blas blas;
    int capacity, past = 0, offset = 0;
    DeviceBuffer keys, values;

    Impl(const Weights& w, int cap)
        : weights(w), capacity(checked_capacity(cap)),
          keys(std::size_t(Layers) * capacity * Kv), values(std::size_t(Layers) * capacity * Kv) {}

    std::vector<float> forward(const std::vector<int>& ids, const Trace& trace) {
        if (ids.empty() || ids.size() > std::size_t(capacity - past) ||
            ids.size() > std::size_t(MaxPosition - offset - past))
            throw std::invalid_argument("empty input or cache/position limit exceeded");
        if (std::any_of(ids.begin(), ids.end(), [](int id) { return id < 0 || id >= Vocab; }))
            throw std::invalid_argument("token id out of vocabulary");
        const int rows = static_cast<int>(ids.size()), total = past + rows;
        DeviceBuffer token_storage(rows);
        auto* device_ids = reinterpret_cast<int*>(token_storage.data());
        check_cuda(cudaMemcpy(device_ids, ids.data(), rows * sizeof(int), cudaMemcpyHostToDevice));
        DeviceBuffer hidden(rows * Hidden), normalized(rows * Hidden), residual(rows * Hidden);
        DeviceBuffer q(rows * Query), k(rows * Kv), v(rows * Kv), qn(rows * Query), kn(rows * Kv);
        DeviceBuffer context(rows * Query), gate(rows * Mlp), up(rows * Mlp);
        DeviceBuffer cosine(rows * Dim), sine(rows * Dim), scores(std::size_t(rows) * total * Heads), packed(total*Query);
        DeviceBuffer head_layout(trace ? total * Kv : 1);
        static_assert(sizeof(InvFreq) == Dim/2 * sizeof(float));
        DeviceBuffer freq(Dim/2);
        check_cuda(cudaMemcpy(freq.data(),InvFreq,sizeof(InvFreq),cudaMemcpyHostToDevice));
        launch([&]{ frequencies<<<rows,Dim>>>(freq.data(),cosine.data(),sine.data(),offset+past); });
        auto emit = [&](const std::string& name, const DeviceBuffer& buffer, const std::vector<int>& shape) {
            if (trace) trace(name, buffer.data(), shape);
        };
        launch([&] { embedding<<<rows, Block>>>(device_ids, weights["model.embed_tokens.weight"], hidden.data()); });
        emit("embedding", hidden, {1, rows, Hidden});
        emit("rope.cos", cosine, {1, rows, Dim});
        emit("rope.sin", sine, {1, rows, Dim});
        for (int layer = 0; layer < Layers; ++layer) {
            const std::string prefix = "model.layers." + std::to_string(layer) + ".";
            const std::string label = "layer" + std::string(layer < 10 ? "0" : "") + std::to_string(layer) + ".";
            const bool selected = static_cast<bool>(trace);
            auto capture = [&](const char* name, const DeviceBuffer& buffer, const std::vector<int>& shape) {
                if (selected) emit(label + name, buffer, shape);
            };
            auto w = [&](const char* name) { return weights[prefix + name + ".weight"]; };
            launch([&] { norm<<<rows, 256>>>(hidden.data(), w("input_layernorm"), normalized.data(), Hidden); });
            capture("input_norm", normalized, {1, rows, Hidden});
            blas.linear(normalized.data(), w("self_attn.q_proj"), q.data(), rows, Hidden, Query);
            capture("q_proj", q, {1, rows, Query});
            launch([&] { norm<<<rows * Heads, Block>>>(q.data(), w("self_attn.q_norm"), qn.data(), Dim); });
            capture("q_norm", qn, {1, rows, Heads, Dim});
            blas.linear(normalized.data(), w("self_attn.k_proj"), k.data(), rows, Hidden, Kv);
            capture("k_proj", k, {1, rows, Kv});
            launch([&] { norm<<<rows * KvHeads, Block>>>(k.data(), w("self_attn.k_norm"), kn.data(), Dim); });
            capture("k_norm", kn, {1, rows, KvHeads, Dim});
            blas.linear(normalized.data(), w("self_attn.v_proj"), v.data(), rows, Hidden, Kv);
            capture("v_proj", v, {1, rows, Kv});
            launch([&] { rope<<<rows * Heads, Dim / 2>>>(qn.data(), cosine.data(), sine.data(), Heads); });
            launch([&] { rope<<<rows * KvHeads, Dim / 2>>>(kn.data(), cosine.data(), sine.data(), KvHeads); });
            capture("q_rot", qn, {1, rows, Heads, Dim});
            capture("k_rot", kn, {1, rows, KvHeads, Dim});
            auto* key = keys.data() + std::size_t(layer) * capacity * Kv;
            auto* value = values.data() + std::size_t(layer) * capacity * Kv;
            check_cuda(cudaMemcpyAsync(key + past * Kv, kn.data(), rows * Kv * sizeof(float), cudaMemcpyDeviceToDevice));
            check_cuda(cudaMemcpyAsync(value + past * Kv, v.data(), rows * Kv * sizeof(float), cudaMemcpyDeviceToDevice));
            if (trace) {
                launch([&] { head_major<<<total * KvHeads, Dim>>>(key, head_layout.data(), total); });
                emit(label + "key", head_layout, {1, KvHeads, total, Dim});
                launch([&] { head_major<<<total * KvHeads, Dim>>>(value, head_layout.data(), total); });
                emit(label + "value", head_layout, {1, KvHeads, total, Dim});
            }
            launch([&]{ pack_kv<<<Heads*total,Dim>>>(key,packed.data(),total); });
            blas.dot(qn.data(),packed.data(),scores.data(),rows,total);
            for (int head = 0; head < Heads; ++head) {

                float* prob = scores.data()+std::size_t(head)*rows*total;
                launch([&] { softmax<<<rows, Block>>>(prob, total, past); });
                if (trace) trace(label+"probs"+std::to_string(head),prob,{rows,total});
            }
            launch([&]{ pack_kv<<<Heads*total,Dim>>>(value,packed.data(),total); });
            // q_proj is dead after per-head normalization. Reuse its [T*H*D] buffer.
            blas.weighted(scores.data(),packed.data(),q.data(),rows,total);
            launch([&]{ join_heads<<<Heads*rows,Dim>>>(q.data(),context.data(),rows); });
            capture("attention_context", context, {1, rows, Query});
            blas.linear(context.data(), w("self_attn.o_proj"), residual.data(), rows, Query, Hidden);
            capture("o_proj", residual, {1, rows, Hidden});
            capture("attention", residual, {1, rows, Hidden});
            launch([&] { add<<<rows * Hidden / Block, Block>>>(hidden.data(), residual.data(), rows * Hidden); });
            capture("attention_residual", hidden, {1, rows, Hidden});
            launch([&] { norm<<<rows, 256>>>(hidden.data(), w("post_attention_layernorm"), normalized.data(), Hidden); });
            capture("post_attention_norm", normalized, {1, rows, Hidden});
            // Transformers evaluates up_proj before gate_proj in its SwiGLU expression.
            blas.linear(normalized.data(), w("mlp.up_proj"), up.data(), rows, Hidden, Mlp);
            capture("up_proj", up, {1, rows, Mlp});
            blas.linear(normalized.data(), w("mlp.gate_proj"), gate.data(), rows, Hidden, Mlp);
            capture("gate_proj", gate, {1, rows, Mlp});
            launch([&] { swiglu<<<rows * Mlp / Block, Block>>>(gate.data(), up.data(), rows * Mlp); });
            capture("swiglu", gate, {1, rows, Mlp});
            blas.linear(gate.data(), w("mlp.down_proj"), residual.data(), rows, Mlp, Hidden);
            capture("down_proj", residual, {1, rows, Hidden});
            capture("mlp", residual, {1, rows, Hidden});
            launch([&] { add<<<rows * Hidden / Block, Block>>>(hidden.data(), residual.data(), rows * Hidden); });
            if (trace) emit(label + "output", hidden, {1, rows, Hidden});
        }
        launch([&] { norm<<<rows, 256>>>(hidden.data(), weights["model.norm.weight"], normalized.data(), Hidden); });
        emit("final_norm", normalized, {1, rows, Hidden});
        const int logits_rows = trace ? rows : 1;
        DeviceBuffer logits(std::size_t(logits_rows) * Vocab);
        blas.linear(normalized.data() + (rows - logits_rows) * Hidden, weights["lm_head.weight"],
                    logits.data(), logits_rows, Hidden, Vocab);
        emit("logits", logits, {1, logits_rows, Vocab});
        std::vector<float> last(Vocab);
        check_cuda(cudaMemcpy(last.data(), logits.data() + (logits_rows - 1) * Vocab,
                              Vocab * sizeof(float), cudaMemcpyDeviceToHost));
        if (std::any_of(last.begin(), last.end(), [](float x) { return !std::isfinite(x); }))
            throw std::runtime_error("nonfinite logits");
        past = total;
        return last;
    }
};

Model::Model(const Weights& weights, int capacity) : impl_(std::make_unique<Impl>(weights, capacity)) {}
Model::~Model() = default;
void Model::reset(int position_offset) {
    if (position_offset < 0 || position_offset >= MaxPosition) throw std::invalid_argument("position offset out of range");
    impl_->past = 0;
    impl_->offset = position_offset;
}
int Model::length() const { return impl_->past; }
std::vector<float> Model::forward(const std::vector<int>& ids, const Trace& trace) {
    return impl_->forward(ids, trace);
}
}
