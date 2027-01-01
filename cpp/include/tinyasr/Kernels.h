// SPDX-License-Identifier: Apache-2.0
// Portable arithmetic for upstream src/kernels.rs (82df8aa).
#pragma once
#include "tinyasr/Tzf.h"
#include <span>
#include <memory>
#include <vector>
namespace TinyASR {
enum class Precision { Float, Integer8, Integer16 };
class Linear {
public:
    // Weights are PyTorch layout n outputs x k inputs, stored without widening quantized codes.
    Linear(TensorWeights weights, std::vector<float> bias = {});
    static Linear Load(Tzf& model,const std::string& name,bool bias,std::size_t outputs,std::size_t inputs);
    std::size_t Outputs() const noexcept;
    std::size_t Inputs() const noexcept;
    std::vector<float> Apply(std::span<const float> activations,std::size_t rows,Precision precision=Precision::Integer8) const;
private:
    std::shared_ptr<const TensorWeights> m_weights;
    std::vector<float> m_bias;
    std::size_t m_outputs{},m_inputs{};
};
}
