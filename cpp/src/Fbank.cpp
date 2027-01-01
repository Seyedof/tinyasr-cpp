// SPDX-License-Identifier: Apache-2.0
// Native C++ translation of upstream src/fbank.rs, dkaraush/tinyasr 82df8aa.
#include "tinyasr/Fbank.h"
#include <algorithm>
#include <cmath>
#include <limits>
#include <numbers>
#include <numeric>
#include <stdexcept>

namespace TinyASR {
namespace {
double MelScale(double frequency) { return 1127.0 * std::log(1.0 + frequency / 700.0); }
}
Fbank::Fbank() {
    for (std::size_t i = 0; i < Length; ++i) {
        m_window[i] = static_cast<float>(std::pow(0.5 - 0.5 * std::cos(2.0 * std::numbers::pi * i / (Length - 1)), 0.85));
    }
    const auto lo = MelScale(20.0), hi = MelScale(7600.0);
    const auto delta = (hi - lo) / (Bins + 1);
    for (std::size_t b = 0; b < Bins; ++b) {
        const auto l = lo + b * delta, c = lo + (b + 1) * delta, r = lo + (b + 2) * delta;
        auto& mel = m_mel[b];
        mel.first = std::numeric_limits<std::size_t>::max();
        for (std::size_t i = 0; i < Fft / 2; ++i) {
            const auto m = MelScale(i * 16000.0 / Fft);
            if (m > l && m < r) {
                if (mel.weights.empty()) { mel.first = i; }
                mel.weights.push_back(static_cast<float>(m <= c ? (m-l)/(c-l) : (r-m)/(r-c)));
            }
        }
    }
    for (std::size_t k = 0; k < Fft / 2; ++k) {
        const auto a = -2.0 * std::numbers::pi * k / Fft;
        m_twiddle[k] = {static_cast<float>(std::cos(a)), static_cast<float>(std::sin(a))};
    }
}
std::size_t Fbank::NumFrames(std::size_t samples) noexcept { return samples / Shift + (samples % Shift >= Shift / 2); }
std::size_t Fbank::NumReady(std::size_t samples) noexcept { return samples < 280 ? 0 : (samples - 280) / Shift + 1; }
void Fbank::Frame(std::span<const float> audio, std::size_t offset, std::size_t index, std::span<float, Bins> out) const {
    if (audio.empty() || offset > static_cast<std::size_t>(std::numeric_limits<std::ptrdiff_t>::max()) - audio.size()) {
        throw std::invalid_argument("Invalid audio window");
    }
    const auto n = static_cast<std::ptrdiff_t>(offset + audio.size());
    if (index >= NumFrames(static_cast<std::size_t>(n))) { throw std::out_of_range("Filterbank frame"); }
    const auto start = static_cast<std::ptrdiff_t>(index * Shift) - 120;
    std::array<float, Length> w{};
    for (std::size_t j = 0; j < Length; ++j) {
        auto s = start + static_cast<std::ptrdiff_t>(j);
        while (s < 0 || s >= n) { s = s < 0 ? -s - 1 : n - 1 - (s - n); }
        if (static_cast<std::size_t>(s) < offset) { throw std::out_of_range("Audio history discarded"); }
        w[j] = audio[static_cast<std::size_t>(s) - offset];
    }
    const float mean = std::accumulate(w.begin(), w.end(), 0.0F) / Length;
    for (auto& v : w) { v -= mean; }
    for (std::size_t j = Length - 1; j > 0; --j) { w[j] -= 0.97F * w[j - 1]; }
    w[0] -= 0.97F * w[0];
    constexpr auto H = Fft / 2;
    std::array<float, H> re{}, im{}, power{};
    for (std::size_t k = 0; k < Length / 2; ++k) {
        re[k] = w[2*k] * m_window[2*k];
        im[k] = w[2*k+1] * m_window[2*k+1];
    }
    FftHalf(re, im);
    const float x0 = re[0] + im[0];
    power[0] = x0 * x0;
    for (std::size_t k = 1; k < H / 2; ++k) {
        const auto nk = H-k;
        const float zr = re[k], zi = im[k], znr = re[nk], zni = im[nk];
        const float er = 0.5F*(zr+znr), ei = 0.5F*(zi-zni), orr = 0.5F*(zi+zni), oi = 0.5F*(znr-zr);
        const auto [c,s] = m_twiddle[k];
        const float tr = orr*c-oi*s, ti = orr*s+oi*c;
        const float ar = er+tr, ai = ei+ti, br = er-tr, bi = ti-ei;
        power[k] = ar*ar+ai*ai;
        power[nk] = br*br+bi*bi;
    }
    constexpr auto q = H / 2;
    power[q] = re[q]*re[q]+im[q]*im[q];
    for (std::size_t b = 0; b < Bins; ++b) {
        float e = 0;
        const auto& m = m_mel[b];
        for (std::size_t j = 0; j < m.weights.size(); ++j) { e += m.weights[j] * power[m.first+j]; }
        out[b] = std::log(std::max(e, std::numeric_limits<float>::epsilon()));
    }
}
std::vector<float> Fbank::Frames(std::span<const float> audio, std::size_t first, std::size_t last, std::size_t offset) const {
    if (last < first || last-first > std::numeric_limits<std::size_t>::max()/Bins) { throw std::invalid_argument("Invalid frame range"); }
    std::vector<float> out((last-first)*Bins);
    for (std::size_t i = first; i < last; ++i) {
        Frame(audio, offset, i, std::span<float, Bins>(out.data()+(i-first)*Bins, Bins));
    }
    return out;
}
void Fbank::FftHalf(std::array<float,Fft/2>& re, std::array<float,Fft/2>& im) const {
    constexpr auto H = Fft / 2;
    std::size_t j = 0;
    for (std::size_t i = 1; i < H; ++i) {
        auto bit = H >> 1;
        while (j & bit) { j ^= bit; bit >>= 1; }
        j |= bit;
        if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
    }
    for (std::size_t length = 2; length <= H; length <<= 1) {
        const auto step = Fft / length;
        for (std::size_t s = 0; s < H; s += length) {
            for (std::size_t k = 0; k < length/2; ++k) {
                const auto [c,d] = m_twiddle[k*step];
                const auto a = s+k, b = a+length/2;
                const float xr = re[b]*c-im[b]*d, xi = re[b]*d+im[b]*c;
                re[b] = re[a]-xr; im[b] = im[a]-xi; re[a] += xr; im[a] += xi;
            }
        }
    }
}
} // namespace TinyASR
