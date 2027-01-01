// SPDX-License-Identifier: Apache-2.0
// Native translation of upstream src/onnx.rs, dkaraush/tinyasr 82df8aa.
#pragma once
#include <cstdint>
#include <map>
#include <span>
#include <string>
#include <variant>
#include <vector>
namespace TinyASR::Onnx {
struct Tensor {
    using Data = std::variant<std::vector<float>, std::vector<std::uint8_t>, std::vector<std::int8_t>,
                              std::vector<std::int32_t>, std::vector<std::int64_t>>;
    Data data;
    std::vector<float> Floats() const;
};
class Graph {
public:
    static Graph Parse(std::span<const std::uint8_t> bytes);
    const Tensor& Get(const std::string& name) const;
    bool Contains(const std::string& name) const;
    std::size_t Size() const noexcept;
private:
    void ReadGraph(std::span<const std::uint8_t> bytes, std::size_t depth);
    void ReadNode(std::span<const std::uint8_t> bytes, std::size_t depth);
    std::map<std::string, Tensor> m_tensors;
};
}
