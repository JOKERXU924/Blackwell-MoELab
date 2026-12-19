#pragma once

#include <cuda_runtime.h>
#include <atomic>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <string>
#include <vector>

namespace qwen {
constexpr int Hidden = 1024, Heads = 16, KvHeads = 8, Dim = 128;
constexpr int Query = 2048, Kv = 1024, Mlp = 3072, Layers = 28, Vocab = 151936;
constexpr int MaxPosition = 40960;
constexpr float Epsilon = 1e-6f;
inline constexpr char Revision[] = "c1899de289a04d12100db370d81485cdf75e47ca";

void check_cuda(cudaError_t result);

class DeviceBuffer {
public:
    explicit DeviceBuffer(std::size_t count);
    ~DeviceBuffer();
    DeviceBuffer(const DeviceBuffer&) = delete;
    DeviceBuffer& operator=(const DeviceBuffer&) = delete;
    float* data() const { return data_; }
    static std::size_t live_bytes() {return bytes_.load();}
    static std::size_t live_count() {return count_.load();}
private:
    float* data_ = nullptr;
    std::size_t size_;
    inline static std::atomic<std::size_t> bytes_{0}, count_{0};
};

class Weights {
public:
    explicit Weights(const std::filesystem::path& path);
    const float* operator[](const std::string& name) const;
private:
    std::map<std::string, std::unique_ptr<DeviceBuffer>> data_;
};

using Trace = std::function<void(const std::string&, const float*, const std::vector<int>&)>;

enum class Path {Sequence, Rows, Online, Commit, Both, DecodeGemv, Final, Strict, Prefix128, Prefix256};
void mask_test();
class Model {
public:
    Model(const Weights& weights, int capacity);
    ~Model();
    Model(const Model&) = delete;
    Model& operator=(const Model&) = delete;
    void reset(int position_offset);
    void configure(Path p, std::function<void()> after_norm={});
    std::vector<float> padded(const std::vector<int>& ids,const std::vector<unsigned char>& mask,const Trace& trace={});
    std::vector<float> forward(const std::vector<int>& ids, const Trace& trace = {});
    int length() const;
    void enqueue_snapshot(float* pinned, cudaStream_t stream) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
