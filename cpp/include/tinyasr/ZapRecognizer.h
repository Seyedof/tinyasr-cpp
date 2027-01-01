// SPDX-License-Identifier: Apache-2.0
// Native Zipformer2/Zapformer greedy recognizer: migration subset.
#pragma once
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace TinyASR {
struct Token {
    std::uint32_t id,frame;
    float logProbability;
};
class ZapStream;
class ZapRecognizer {
public:
    static ZapRecognizer Load(const std::filesystem::path& model,const std::string& language = {});
    ZapRecognizer(ZapRecognizer&&) noexcept;
    ZapRecognizer& operator=(ZapRecognizer&&) noexcept;
    ~ZapRecognizer();
    const std::string& Language() const noexcept;
    std::vector<Token> Recognize(std::span<const float> mono16k) const;
    std::string JoinPieces(std::span<const Token> tokens) const;
    ZapStream StartStream() const;
private:
    struct Impl;
    explicit ZapRecognizer(std::shared_ptr<Impl> impl);
    std::shared_ptr<Impl> m_impl;
    friend class ZapStream;
};
using Recognizer = ZapRecognizer;
// Raw streaming greedy tokens, bounded audio/feature history. Not the high-level VAD Session events.
class ZapStream {
public:
    ZapStream(ZapStream&&) noexcept;
    ZapStream& operator=(ZapStream&&) noexcept;
    ~ZapStream();
    std::vector<Token> Push(std::span<const float> mono16k);
    std::vector<Token> Finish();
    std::size_t BufferedSamples() const noexcept;
    std::size_t BufferedFeatureFrames() const noexcept;
private:
    struct Impl;
    explicit ZapStream(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
    friend class ZapRecognizer;
};
}
