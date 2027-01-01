// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Recognition.h"
#include <array>
#include <algorithm>

namespace TinyASR {
namespace {
using ErrorBuffer = std::array<char, 1024>;
void Check(bool ok, const ErrorBuffer& error) {
    if (!ok) { throw Error(error[0] ? error.data() : "TinyASR operation failed"); }
}
std::string Copy(const char* value) {
    return value ? std::string(value) : std::string();
}
const float* Audio(std::span<const float> pcm) {
    static constexpr float zero = 0;
    return pcm.empty() ? &zero : pcm.data();
}
std::vector<std::string> ReadLanguages(std::uint32_t count, auto get) {
    std::vector<std::string> languages;
    languages.reserve(count);
    for (std::uint32_t i = 0; i < count; ++i) {
        languages.emplace_back(Copy(get(i)));
    }
    return languages;
}
}

Models::Models(tinyasr_models* model) : m_model(model, tinyasr_free) {}
Models Models::Load(const std::filesystem::path& asr, const std::filesystem::path& vad) {
    ErrorBuffer error{};
    auto asrUtf8 = asr.u8string();
    auto vadUtf8 = vad.u8string();
    auto* model = tinyasr_load_file(reinterpret_cast<const char*>(asrUtf8.c_str()),
                                    reinterpret_cast<const char*>(vadUtf8.c_str()),
                                    error.data(), error.size());
    Check(model != nullptr, error);
    return Models(model);
}
Models Models::Load(std::span<const std::uint8_t> asr, std::span<const std::uint8_t> vad) {
    ErrorBuffer error{};
    auto* model = tinyasr_load(asr.data(), asr.size(), vad.data(), vad.size(), error.data(), error.size());
    Check(model != nullptr, error);
    return Models(model);
}
std::uint32_t Models::Version() noexcept { return tinyasr_version(); }
std::uint32_t Models::ChunkMs() const noexcept { return tinyasr_chunk_ms(m_model.get()); }
std::vector<std::string> Models::Languages() const {
    return ReadLanguages(tinyasr_lang_count(m_model.get()), [&](auto i) { return tinyasr_lang(m_model.get(), i); });
}
void Models::SetThreads(std::uint32_t threads) { tinyasr_set_threads(m_model.get(), threads); }
void Models::SetParallelFor(tinyasr_parallel_for callback, void* user, std::uint32_t threads) {
    tinyasr_set_parallel_for(m_model.get(), callback, user, threads);
}
void Models::SetParagraph(std::span<const std::uint8_t> paragraph) {
    ErrorBuffer error{};
    Check(tinyasr_set_para(m_model.get(), paragraph.data(), paragraph.size(), error.data(), error.size()) == 1, error);
}
void Models::SetParagraph(const std::filesystem::path& paragraph) {
    ErrorBuffer error{};
    const auto uri = paragraph.u8string();
    Check(tinyasr_set_para_file(m_model.get(), reinterpret_cast<const char*>(uri.c_str()), error.data(), error.size()) == 1, error);
}
void Models::ClearParagraph() {
    ErrorBuffer error{};
    Check(tinyasr_set_para(m_model.get(), nullptr, 0, error.data(), error.size()) == 1, error);
}
Session Models::StartSession(const std::string& language, std::uint32_t beam, bool lowCpu, double (*clock)()) const {
    ErrorBuffer error{};
    auto* session = tinyasr_session_new(m_model.get(), language.c_str(), clock, beam, lowCpu ? 1 : 0, error.data(), error.size());
    Check(session != nullptr, error);
    return Session(m_model, session);
}
Transcription Models::StartFile(const std::string& language, std::uint32_t beam) const {
    ErrorBuffer error{};
    auto* file = tinyasr_file_new(m_model.get(), language.c_str(), beam, error.data(), error.size());
    Check(file != nullptr, error);
    return Transcription(m_model, file);
}
Session::Session(std::shared_ptr<tinyasr_models> model, tinyasr_session* session)
    : m_model(std::move(model)), m_session(session, tinyasr_session_free) {}
std::string Session::Push(std::span<const float> pcm) { return Copy(tinyasr_session_push(m_session.get(), Audio(pcm), pcm.size())); }
std::string Session::Finish() { return Copy(tinyasr_session_finish(m_session.get())); }
std::string Session::Language() const { return Copy(tinyasr_session_lang(m_session.get())); }
void Session::SetContext(const Context& context) {
    tinyasr_session_set_context(m_session.get(), context.title.c_str(), context.description.c_str(), context.caption.c_str(), context.score);
}
Transcription::Transcription(std::shared_ptr<tinyasr_models> model, tinyasr_file* file)
    : m_model(std::move(model)), m_file(file, tinyasr_file_free) {}
void Transcription::Push(std::span<const float> pcm) { tinyasr_file_push(m_file.get(), Audio(pcm), pcm.size()); }
void Transcription::Finish() { tinyasr_file_finish(m_file.get()); }
std::optional<std::string> Transcription::Next() {
    auto* piece = tinyasr_file_next(m_file.get());
    if (!piece) { return std::nullopt; }
    return std::string(piece);
}
std::string Transcription::Language() const { return Copy(tinyasr_file_lang(m_file.get())); }
float Transcription::Progress() const noexcept { return tinyasr_file_progress(m_file.get()); }
float Transcription::Position() const noexcept { return tinyasr_file_position(m_file.get()); }
void Transcription::SetContext(const Context& context) {
    tinyasr_file_set_context(m_file.get(), context.title.c_str(), context.description.c_str(), context.caption.c_str(), context.score);
}
LanguageIdentifier::LanguageIdentifier(std::span<const std::uint8_t> model)
    : m_model(tinylid_load(model.data(), model.size()), tinylid_free) {
    if (!m_model) { throw Error("Invalid TinyLID model"); }
}
std::vector<std::string> LanguageIdentifier::Languages() const {
    return ReadLanguages(tinylid_num_languages(m_model.get()), [&](auto i) { return tinylid_language(m_model.get(), i); });
}
void LanguageIdentifier::SetThreads(std::uint32_t threads) { tinylid_set_threads(m_model.get(), threads); }
void LanguageIdentifier::SetParallelFor(tinylid_parallel_for callback, void* user, std::uint32_t threads) {
    tinylid_set_parallel_for(m_model.get(), callback, user, threads);
}
void LanguageIdentifier::SetVad(std::span<const std::uint8_t> vad) {
    if (tinylid_set_vad(m_model.get(), vad.data(), vad.size()) != 0) { throw Error("Invalid TinyLID VAD"); }
}
std::vector<float> LanguageIdentifier::Predict(std::span<const float> pcm, std::uint32_t sampleRate, bool exact, bool parallel) const {
    std::vector<float> result(tinylid_num_languages(m_model.get()));
    auto predict = parallel ? tinylid_predict_parallel : tinylid_predict;
    if (predict(m_model.get(), Audio(pcm), pcm.size(), sampleRate, exact ? 1 : 0, result.data()) != 0) {
        throw Error("TinyLID prediction failed");
    }
    return result;
}
std::optional<Detection> LanguageIdentifier::Detect(std::span<const float> pcm, const std::string& candidates) const {
    std::array<char, 128> language{};
    float p = 0;
    const auto status = tinylid_detect(m_model.get(), Audio(pcm), pcm.size(), candidates.c_str(), language.data(), language.size(), &p);
    if (status < 0) { throw Error("TinyLID detection failed"); }
    if (status == 0) { return std::nullopt; }
    return Detection{language.data(), p};
}
std::vector<float> LanguageIdentifier::Restrict(std::span<const float> probabilities, const std::string& languages) const {
    if (probabilities.size() != tinylid_num_languages(m_model.get())) { throw Error("Incorrect probability array length"); }
    std::vector<float> result(probabilities.size());
    if (tinylid_restrict(m_model.get(), probabilities.data(), languages.c_str(), result.data()) != 0) {
        throw Error("TinyLID restriction failed");
    }
    return result;
}
std::vector<float> LanguageIdentifier::Speech(std::span<const float> pcm) const {
    std::vector<float> result(std::max<std::size_t>(1, pcm.size()));
    const auto n = tinylid_speech(m_model.get(), Audio(pcm), pcm.size(), result.data());
    if (n < 0 || static_cast<std::uint64_t>(n) > pcm.size()) { throw Error("TinyLID VAD failed"); }
    result.resize(static_cast<std::size_t>(n));
    return result;
}
std::vector<float> LanguageIdentifier::LogMel(std::span<const float> pcm, std::uint32_t sampleRate) const {
    std::vector<float> result(80 * 3000);
    if (tinylid_log_mel(m_model.get(), Audio(pcm), pcm.size(), sampleRate, result.data()) != 0) {
        throw Error("TinyLID log-mel failed");
    }
    return result;
}
} // namespace TinyASR
