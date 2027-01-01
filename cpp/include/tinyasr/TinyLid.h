// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <span>
#include <vector>
#include <string>
#include <memory>
#include <optional>
#include <filesystem>
namespace TinyASR {
class Executor;
enum class LidMode { Fast, Exact };
class TinyLid {
public:
    static TinyLid Load(const std::filesystem::path& path);
    static TinyLid Parse(std::span<const std::uint8_t> bytes);
    const std::vector<std::string>& Languages()const;
    std::vector<float> Predict(std::span<const float> audio,LidMode mode=LidMode::Fast,bool parallel=true)const;
    std::vector<float> PredictResampled(std::span<const float> audio,unsigned rate,LidMode mode=LidMode::Fast,bool parallel=true)const;
    std::vector<float> Restrict(std::span<const float> probs,std::span<const std::string> allowed)const;
    std::optional<std::pair<std::string,float>> Detect(std::span<const float> audio,std::span<const std::string> candidates={})const;
    std::vector<float> LogMel30s(std::span<const float> audio)const;
    std::size_t MelBins()const noexcept;
    void SetExecutor(std::shared_ptr<Executor> exec);
    void SetVad(std::span<const std::uint8_t> model);
    std::optional<std::vector<std::pair<std::size_t,std::size_t>>> SpeechRanges(std::span<const float> audio)const;
    static std::vector<float> Resample(std::span<const float> input,unsigned from,unsigned to);
private:
    struct Impl;
    explicit TinyLid(std::shared_ptr<Impl> impl):m_impl(std::move(impl)){}
    std::shared_ptr<Impl> m_impl;
};
}
