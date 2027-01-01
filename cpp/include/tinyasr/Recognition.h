// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <tinyasr.h>
#include <tinylid.h>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace TinyASR {

class Error : public std::runtime_error {
public:
    using std::runtime_error::runtime_error;
};

struct Context {
    std::string title;
    std::string description;
    std::string caption;
    float score = 0;
};

class Session;
class Transcription;

// Model ownership extends through all sessions/transcriptions. Configure only before
// starting recognition. Calls on a single session/file must be serialized.
class Models {
public:
    static Models Load(const std::filesystem::path& asr, const std::filesystem::path& vad);
    static Models Load(std::span<const std::uint8_t> asr, std::span<const std::uint8_t> vad);
    static std::uint32_t Version() noexcept;
    std::uint32_t ChunkMs() const noexcept;
    std::vector<std::string> Languages() const;
    void SetThreads(std::uint32_t threads);
    void SetParallelFor(tinyasr_parallel_for callback, void* user, std::uint32_t threads);
    void SetParagraph(std::span<const std::uint8_t> paragraph);
    void SetParagraph(const std::filesystem::path& paragraph);
    void ClearParagraph();
    Session StartSession(const std::string& language, std::uint32_t beam = 0,
                         bool lowCpu = false, double (*clock)() = nullptr) const;
    Transcription StartFile(const std::string& language, std::uint32_t beam = 0) const;
private:
    explicit Models(tinyasr_models* model);
    std::shared_ptr<tinyasr_models> m_model;
    friend class Session;
    friend class Transcription;
};

class Session {
public:
    Session(Session&&) noexcept = default;
    Session& operator=(Session&&) noexcept = delete;
    Session(const Session&) = delete;
    Session& operator=(const Session&) = delete;
    std::string Push(std::span<const float> pcm);
    std::string Finish();
    std::string Language() const;
    void SetContext(const Context& context);
private:
    friend class Models;
    Session(std::shared_ptr<tinyasr_models> model, tinyasr_session* session);
    std::shared_ptr<tinyasr_models> m_model;
    std::unique_ptr<tinyasr_session, decltype(&tinyasr_session_free)> m_session;
};

class Transcription {
public:
    Transcription(Transcription&&) noexcept = default;
    Transcription& operator=(Transcription&&) noexcept = delete;
    Transcription(const Transcription&) = delete;
    Transcription& operator=(const Transcription&) = delete;
    void Push(std::span<const float> pcm);
    void Finish();
    std::optional<std::string> Next();
    std::string Language() const;
    float Progress() const noexcept;
    float Position() const noexcept;
    void SetContext(const Context& context);
private:
    friend class Models;
    Transcription(std::shared_ptr<tinyasr_models> model, tinyasr_file* file);
    std::shared_ptr<tinyasr_models> m_model;
    std::unique_ptr<tinyasr_file, decltype(&tinyasr_file_free)> m_file;
};

struct Detection {
    std::string language;
    float probability;
};

class LanguageIdentifier {
public:
    explicit LanguageIdentifier(std::span<const std::uint8_t> model);
    std::vector<std::string> Languages() const;
    void SetThreads(std::uint32_t threads);
    void SetParallelFor(tinylid_parallel_for callback, void* user, std::uint32_t threads);
    void SetVad(std::span<const std::uint8_t> vad);
    std::vector<float> Predict(std::span<const float> pcm, std::uint32_t sampleRate,
                               bool exact = false, bool parallel = true) const;
    std::optional<Detection> Detect(std::span<const float> pcm, const std::string& candidates = {}) const;
    std::vector<float> Restrict(std::span<const float> probabilities, const std::string& languages) const;
    std::vector<float> Speech(std::span<const float> pcm) const;
    std::vector<float> LogMel(std::span<const float> pcm, std::uint32_t sampleRate) const;
private:
    std::unique_ptr<TinylidModel, decltype(&tinylid_free)> m_model;
};

} // namespace TinyASR
