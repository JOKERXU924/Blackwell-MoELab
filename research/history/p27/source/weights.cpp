#include "model.hpp"

#include <json.hpp>
#include <openssl/sha.h>
#include <array>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <sstream>
#include <stdexcept>

namespace qwen {
using nlohmann::json;
namespace {
std::uint64_t little(const unsigned char* bytes, int n) {
    std::uint64_t value = 0;
    for (int i = 0; i < n; ++i) value |= std::uint64_t(bytes[i]) << (8 * i);
    return value;
}

std::string digest(const std::vector<float>& payload) {
    std::array<unsigned char, SHA256_DIGEST_LENGTH> hash{};
    SHA256(reinterpret_cast<const unsigned char*>(payload.data()), payload.size() * sizeof(float), hash.data());
    std::ostringstream hex;
    hex << std::hex << std::setfill('0');
    for (unsigned char byte : hash) hex << std::setw(2) << int(byte);
    return hex.str();
}

std::map<std::string, std::vector<int>> shapes() {
    std::map<std::string, std::vector<int>> result{
        {"model.embed_tokens.weight", {Vocab, Hidden}}, {"model.norm.weight", {Hidden}}};
    const std::map<std::string, std::vector<int>> layer{
        {"input_layernorm", {Hidden}}, {"post_attention_layernorm", {Hidden}},
        {"self_attn.q_proj", {Query, Hidden}}, {"self_attn.k_proj", {Kv, Hidden}},
        {"self_attn.v_proj", {Kv, Hidden}}, {"self_attn.o_proj", {Hidden, Query}},
        {"self_attn.q_norm", {Dim}}, {"self_attn.k_norm", {Dim}},
        {"mlp.gate_proj", {Mlp, Hidden}}, {"mlp.up_proj", {Mlp, Hidden}},
        {"mlp.down_proj", {Hidden, Mlp}}};
    for (int i = 0; i < Layers; ++i) {
        for (const auto& [name, shape] : layer)
            result.emplace("model.layers." + std::to_string(i) + "." + name + ".weight", shape);
    }
    return result;
}

std::uint64_t verify_padding(std::ifstream& file, std::uint64_t end) {
    const auto next = (end + 63) & ~std::uint64_t(63);
    for (auto i = end; i < next; ++i)
        if (file.get() != 0) throw std::runtime_error("invalid alignment padding");
    return next;
}
}

Weights::Weights(const std::filesystem::path& path) {
    static_assert(sizeof(float) == 4);
    const unsigned int endian = 1;
    if (*reinterpret_cast<const unsigned char*>(&endian) != 1)
        throw std::runtime_error("little-endian host required");
    std::ifstream file(path, std::ios::binary);
    if (!file) throw std::runtime_error("cannot open weights");
    const auto file_size = std::filesystem::file_size(path);
    std::array<unsigned char, 32> header{};
    file.read(reinterpret_cast<char*>(header.data()), header.size());
    if (!file || std::string(reinterpret_cast<char*>(header.data()), 8) != std::string("QWFP32\0\0", 8) ||
        little(header.data() + 8, 4) != 1 || little(header.data() + 12, 4) != 0x01020304)
        throw std::runtime_error("invalid QWFP32 v1 header");
    const auto offset = little(header.data() + 16, 8), bytes = little(header.data() + 24, 8);
    if (offset < 64 || offset % 64 || offset > file_size || bytes == 0 ||
        bytes > (16 << 20) || bytes != file_size - offset)
        throw std::runtime_error("invalid manifest bounds");
    file.seekg(offset);
    std::string raw(bytes, '\0');
    file.read(raw.data(), raw.size());
    const auto manifest = json::parse(raw);
    if (manifest.at("format") != "QWFP32" || manifest.at("endianness") != "little" ||
        manifest.at("version") != 1 || manifest.at("provenance").at("revision") != Revision ||
        manifest.at("aliases") != json{{"lm_head.weight", "model.embed_tokens.weight"}})
        throw std::runtime_error("unexpected format, revision or tied weight");
    const auto expected = shapes();
    const auto& tensors = manifest.at("tensors");
    if (tensors.size() != expected.size()) throw std::runtime_error("unexpected tensor count");
    file.seekg(header.size());
    std::uint64_t end = header.size();
    for (const auto& [name, shape] : expected) {
        const auto& entry = tensors.at(name);
        const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
        const auto start = verify_padding(file, end);
        if (entry.at("shape") != shape || entry.at("dtype") != "F32" || entry.at("layout") != "C" ||
            entry.at("offset") != start || entry.at("nbytes") != count * sizeof(float) ||
            start > offset || count * sizeof(float) > offset - start)
            throw std::runtime_error("invalid tensor metadata: " + name);
        std::vector<float> payload(count);
        file.read(reinterpret_cast<char*>(payload.data()), count * sizeof(float));
        if (!file || entry.at("sha256") != digest(payload))
            throw std::runtime_error("SHA256 mismatch: " + name);
        if (!std::all_of(payload.begin(), payload.end(), [](float f){return std::isfinite(f);}))
            throw std::runtime_error("invalid weight: " + name);
        // Convert only the device layout. Original hashes and tied weight still checked.
        std::string allocation=name;
        size_t total=count, shift=0;
        auto layer=name.rfind('.',name.size()-8);
        auto prefix=name.substr(0,layer+1);
        auto tail=name.substr(layer+1);
        if (tail=="q_proj.weight" || tail=="k_proj.weight" || tail=="v_proj.weight"){
            allocation=prefix+"qkv";
            total=(Query+2*Kv)*Hidden;
            shift=(tail=="q_proj.weight" ? 0 : tail=="k_proj.weight" ? Query : Query+Kv)*Hidden;
        } else if (tail=="up_proj.weight" || tail=="gate_proj.weight"){
            allocation=prefix+"upgate";
            total=2*Mlp*Hidden;
            shift=tail=="up_proj.weight"?0:Mlp*Hidden;
        }
        auto& device=data_[allocation];
        if(!device)device=std::make_unique<DeviceBuffer>(total);
        if (shift+count>total)throw std::runtime_error("packing overflow");
        check_cuda(cudaMemcpy(device->data()+shift, payload.data(), count * sizeof(float), cudaMemcpyHostToDevice));
        views_.emplace(name,device->data()+shift);
        end = start + count * sizeof(float);
    }
    if (verify_padding(file, end) != offset) throw std::runtime_error("unexpected payload extent");
}

const float* Weights::operator[](const std::string& name) const {
    return views_.at(name == "lm_head.weight" ? "model.embed_tokens.weight" : name);
}
}
