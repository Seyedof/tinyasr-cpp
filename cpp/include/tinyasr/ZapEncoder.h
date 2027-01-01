// SPDX-License-Identifier: Apache-2.0
// Native translation of full-context/causal Zapformer v10 encoder (src/zapformer.rs).
#pragma once
#include "tinyasr/Tzf.h"
#include <memory>
#include <span>
#include <utility>
#include <vector>
namespace TinyASR {
class ZapEncoder {
public:
    static ZapEncoder Load(Tzf& model);
    ZapEncoder(ZapEncoder&&) noexcept;
    ZapEncoder& operator=(ZapEncoder&&) noexcept;
    ~ZapEncoder();
    std::size_t InputDimension() const noexcept;
    std::size_t OutputDimension() const noexcept;
    std::pair<std::vector<float>,std::size_t> Encode(std::span<const float> features,std::size_t frames,
        std::span<const float> language,std::size_t chunkSize=0,std::size_t leftFrames=0) const;
private:
    struct Impl;
    explicit ZapEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};
}
