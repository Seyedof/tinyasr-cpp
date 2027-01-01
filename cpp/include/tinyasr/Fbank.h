// SPDX-License-Identifier: Apache-2.0
// Native C++ translation of upstream src/fbank.rs, dkaraush/tinyasr 82df8aa.
#pragma once
#include <array>
#include <cstddef>
#include <span>
#include <utility>
#include <vector>

namespace TinyASR {
class Fbank {
public:
    static constexpr std::size_t Bins = 80;
    static constexpr std::size_t Length = 400;
    static constexpr std::size_t Shift = 160;
    static constexpr std::size_t Fft = 512;
    Fbank();
    static std::size_t NumFrames(std::size_t samples) noexcept;
    static std::size_t NumReady(std::size_t samples) noexcept;
    void Frame(std::span<const float> audio, std::size_t offset, std::size_t index,
               std::span<float, Bins> output) const;
    std::vector<float> Frames(std::span<const float> audio, std::size_t first, std::size_t last,
                              std::size_t offset = 0) const;
private:
    struct Mel { std::size_t first; std::vector<float> weights; };
    void FftHalf(std::array<float, Fft / 2>& re, std::array<float, Fft / 2>& im) const;
    std::array<float, Length> m_window{};
    std::array<Mel, Bins> m_mel{};
    std::array<std::pair<float, float>, Fft / 2> m_twiddle{};
};
}
