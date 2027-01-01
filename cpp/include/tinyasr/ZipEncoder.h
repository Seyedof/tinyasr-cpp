// SPDX-License-Identifier: Apache-2.0
// Native Zipformer2 encoder from upstream src/model.rs.
#pragma once
#include "tinyasr/Tzf.h"
#include <memory>
#include <span>
#include <utility>
#include <vector>
namespace TinyASR {
class ZipEncoderState {
public:
    ZipEncoderState(ZipEncoderState&&) noexcept;
    ZipEncoderState& operator=(ZipEncoderState&&) noexcept;
    ~ZipEncoderState();
private:
    struct Impl;
    explicit ZipEncoderState(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
    friend class ZipEncoder;
};
class ZipEncoder {
public:
    static ZipEncoder Load(Tzf& model);
    ZipEncoder(ZipEncoder&&) noexcept;
    ZipEncoder& operator=(ZipEncoder&&) noexcept;
    ~ZipEncoder();
    std::size_t InputDimension() const noexcept;
    std::size_t OutputDimension() const noexcept;
    std::pair<std::vector<float>,std::size_t> Encode(std::span<const float> features,std::size_t frames,std::span<const float> lang)const;
    ZipEncoderState Start()const;
    std::pair<std::vector<float>,std::size_t> EncodeChunk(ZipEncoderState& state,std::span<const float> features,std::span<const float> lang)const;
private:
    struct Impl;
    explicit ZipEncoder(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};
}
