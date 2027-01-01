// SPDX-License-Identifier: Apache-2.0
// Native single-language Zapformer greedy recognizer: migration subset.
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
class ZapRecognizer {
public:
    static ZapRecognizer Load(const std::filesystem::path& model);
    ZapRecognizer(ZapRecognizer&&) noexcept;
    ZapRecognizer& operator=(ZapRecognizer&&) noexcept;
    ~ZapRecognizer();
    const std::string& Language() const noexcept;
    std::vector<Token> Recognize(std::span<const float> mono16k) const;
    std::string JoinPieces(std::span<const Token> tokens) const;
private:
    struct Impl;
    explicit ZapRecognizer(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
};
}
