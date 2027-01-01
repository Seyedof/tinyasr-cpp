// SPDX-License-Identifier: Apache-2.0
// Native translation of upstream src/vad.rs, dkaraush/tinyasr 82df8aa.
#pragma once
#include <array>
#include <cstdint>
#include <span>
#include <vector>
namespace TinyASR {
struct VadState {
    std::array<float,128> h{}, c{};
    std::array<float,64> context{};
};
// Native CPU-only Silero VAD v5/v6; no ONNX runtime needed.
class Vad {
public:
    static constexpr std::size_t Chunk = 512;
    static Vad FromOnnx(std::span<const std::uint8_t> model);
    float Predict(VadState& state,std::span<const float,Chunk> audio) const;
private:
    struct Conv {std::vector<float> weights,bias;std::size_t channels,stride;};
    std::vector<float> m_basis,m_wih,m_whh,m_bias,m_outWeights;
    std::vector<Conv> m_convs;
    float m_outBias=0;
};
}
