#include "model.hpp"

#include <json.hpp>
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <numeric>
#include <stdexcept>

namespace {
using nlohmann::json;
namespace fs = std::filesystem;
using qwen::Model;

json read_json(const fs::path& path) {
    std::ifstream stream(path);
    if (!stream) throw std::runtime_error("cannot read " + path.string());
    return json::parse(stream);
}

void write_json(const fs::path& path, const json& value) {
    std::ofstream stream(path);
    stream << value.dump(2) << '\n';
    if (!stream) throw std::runtime_error("cannot write " + path.string());
}

int integer(const char* value) {
    std::size_t consumed = 0;
    const int result = std::stoi(value, &consumed);
    if (value[consumed] != '\0') throw std::invalid_argument("invalid integer argument");
    return result;
}

int strict_int(const json& value) {
    if (!value.is_number_integer() || value < 0 || value > 2147483647)
        throw std::invalid_argument("expected a nonnegative int32");
    return value.get<int>();
}

std::vector<int> read_list(const json& values) {
    if (!values.is_array() || values.empty() || values.size()>qwen::MaxPosition)
        throw std::invalid_argument("invalid sequence length");
    std::vector<int> ids;
    for (const auto& value : values) ids.push_back(strict_int(value));
    return ids;
}

int capacity_for(std::size_t prompt, int extra, int offset) {
    if (offset < 0 || offset >= qwen::MaxPosition || prompt == 0 || extra < 0 ||
        prompt > std::size_t(qwen::MaxPosition - offset) ||
        std::max(0, extra - 1) > qwen::MaxPosition - offset - static_cast<int>(prompt))
        throw std::invalid_argument("invalid prompt, offset or generation length");
    return static_cast<int>(prompt) + std::max(0,extra - 1);
}

json generate(Model& model, const std::vector<int>& ids, int limit, int offset, std::size_t chunk=128) {
    model.reset(offset);
    // Bound the quadratic attention scratch on large prompts.
    std::vector<float> logits;
    for (std::size_t begin=0; begin<ids.size(); begin+=chunk) {
        const auto end=std::min(ids.size(),begin+chunk);
        logits=model.forward(std::vector<int>(ids.begin()+begin,ids.begin()+end));
    }
    std::vector<int> tokens;
    std::string reason = "length";
    for (int i = 0; i < limit; ++i) {
        const int next = std::max_element(logits.begin(), logits.end()) - logits.begin();
        tokens.push_back(next);
        if (next == 151643 || next == 151645) {
            reason = "eos";
            break;
        }
        if (i + 1 < limit) logits = model.forward({next});
    }
    return {{"generated_ids", tokens}, {"stop_reason", reason}, {"cached_tokens", model.length()}};
}

template<class F>
void expect_invalid(F test) {
    try { test(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid input was accepted");
}

void edge_tests(Model& model, int capacity) {
    model.reset(0);
    expect_invalid([&] { model.forward({}); });
    expect_invalid([&] { model.forward({-1}); });
    expect_invalid([&] { model.forward({qwen::Vocab}); });
    expect_invalid([&] { model.forward(std::vector<int>(capacity + 1, 1)); });
    expect_invalid([&] { model.reset(-1); });
    expect_invalid([&] { model.reset(qwen::MaxPosition); });
    if (model.length() != 0) throw std::runtime_error("rejected input changed cache length");
    if (generate(model,{1},0,0).at("generated_ids").size()!=0 || model.length()!=1)
        throw std::runtime_error("zero generation");
    expect_invalid([&] { read_list(json::array({0.5})); });
    expect_invalid([&] { read_list(json::array({4294967297LL})); });
    expect_invalid([&] { capacity_for(1,2,qwen::MaxPosition-1); });
    if (capacity_for(1,1,qwen::MaxPosition-1)!=1) throw std::runtime_error("final legal position");
    model.reset(qwen::MaxPosition - 1);
    model.forward({1});
    expect_invalid([&] { model.forward({1}); });
    if (model.length() != 1) throw std::runtime_error("position overflow changed cache length");
    model.reset(0);
}

json trace_case(Model& model, const json& test, const fs::path& dir) {
    if (!fs::create_directory(dir)) throw std::invalid_argument("duplicate case");
    const auto ids = read_list(test.at("input_ids"));
    const auto offset = strict_int(test.at("offset"));
    model.reset(offset);
    json records = json::object(), segments = json::array();
    for (const auto& segment : test.at("segments")) {
        const auto start = strict_int(segment.at("start")), end = strict_int(segment.at("end"));
        if (start != model.length() || end <= start || end-start>512 || end > static_cast<int>(ids.size()))
            throw std::invalid_argument("invalid teacher-forced segment");
        auto positions = read_list(segment.at("position_ids"));
        if (positions.size() != std::size_t(end - start))
            throw std::invalid_argument("position count differs from segment length");
        for (int i = start; i < end; ++i)
            if (positions[i - start] != offset + i) throw std::invalid_argument("nonconsecutive positions");
        const auto key = std::to_string(start);
        model.forward(std::vector<int>(ids.begin() + start, ids.begin() + end),
            [&](const std::string& name, const float* device, const std::vector<int>& shape) {
                const auto count = std::accumulate(shape.begin(), shape.end(), std::size_t{1}, std::multiplies<>());
                std::vector<float> data(count);
                qwen::check_cuda(cudaMemcpy(data.data(), device, count * sizeof(float), cudaMemcpyDeviceToHost));
                if (std::any_of(data.begin(), data.end(), [](float x) { return !std::isfinite(x); }))
                    throw std::runtime_error("nonfinite tensor: " + key + "/" + name);
                auto file = key + "." + name + ".f32";
                std::ofstream out(dir / file, std::ios::binary);
                out.write(reinterpret_cast<const char*>(data.data()), count * sizeof(float));
                if (!out) throw std::runtime_error("cannot write " + file);
                records[key][name] = {{"file", file}, {"shape", shape}};
            });
        if (model.length() != end) throw std::runtime_error("cache length mismatch");
        segments.push_back({{"start", start}, {"end", end}, {"cached_tokens", model.length()}});
    }
    if (model.length() != static_cast<int>(ids.size())) throw std::runtime_error("trace did not consume prompt");
    return {{"input_ids", ids}, {"offset", offset}, {"segments", segments}, {"tensors", records}};
}
}

int main(int argc, char** argv) {
    try {
        if (argc < 6)
            throw std::invalid_argument("usage: qwen3 WEIGHTS DEVICE trace PLAN OUT | {generate|prefix256} IDS_JSON MAX_NEW [OFFSET]");
        qwen::check_cuda(cudaSetDevice(integer(argv[2])));
        qwen::Weights weights(argv[1]);
        const std::string mode(argv[3]);
        if (mode == "trace" && argc == 6) {
            const auto plan = read_json(argv[4]);
            const fs::path output = argv[5];
            if (!fs::create_directory(output)) throw std::runtime_error("output already exists");
            int capacity = 1;
            for (const auto& test : plan.at("teachers"))
                capacity = std::max(capacity, capacity_for(test.at("input_ids").size(), 0, strict_int(test.at("offset"))));
            const auto& greedy = plan.at("greedy");
            const auto ids = read_list(greedy.at("input_ids"));
            const int limit = strict_int(greedy.at("max_new_tokens"));
            capacity = std::max(capacity, capacity_for(ids.size(), limit, 0));
            Model model(weights, capacity);
            edge_tests(model, capacity);
            json results = {{"revision", qwen::Revision}, {"edges", "PASS"}, {"teachers", json::object()}};
            for (const auto& test : plan.at("teachers")) {
                const auto name = test.at("name").get<std::string>();
                if (name.empty() || name.find_first_not_of("0123456789abcdefghijklmnopqrstuvwxyz_") != std::string::npos)
                    throw std::invalid_argument("invalid case name");
                results["teachers"][name] = trace_case(model, test, output / name);
                std::cout << "traced " << name << std::endl;
            }
            results["greedy"] = generate(model, ids, limit, 0);
            write_json(output / "results.json", results);
        } else if ((mode == "generate" || mode == "prefix256") && (argc == 6 || argc == 7)) {
            const auto ids = read_list(read_json(argv[4]));
            const int limit = integer(argv[5]), offset = argc == 7 ? integer(argv[6]) : 0;
            Model model(weights, capacity_for(ids.size(), limit, offset));
            if (mode == "prefix256") model.configure(qwen::Path::Prefix256);
            std::cout << generate(model, ids, limit, offset, mode == "prefix256" ? 1025 : 128).dump() << '\n';
        } else {
            throw std::invalid_argument("invalid command or argument count");
        }
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "qwen3: " << error.what() << '\n';
        return 1;
    }
}
