// SPDX-License-Identifier: Apache-2.0
// Native Zipformer2/Zapformer greedy recognizer: migration subset.
#pragma once
#include "tinyasr/Token.h"
#include "tinyasr/Context.h"
#include "tinyasr/Text.h"
#include <optional>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>
namespace TinyASR {
class Tzf;
class TinyPar;
class Executor;
class ZapStream;
class FileTranscription;
class LiveSession;
struct SessionOptions;
class ZapRecognizer {
public:
    static ZapRecognizer Load(const std::filesystem::path& model,const std::string& language = {});
    static ZapRecognizer Parse(std::span<const std::uint8_t> model,const std::string& language={});
    static std::vector<std::string> ModelLanguages(Tzf& model);
    std::uint32_t ChunkMs()const noexcept;
    ZapRecognizer WithLanguage(const std::string& language)const;
    void SetExecutor(std::shared_ptr<Executor> exec);
    ZapRecognizer(ZapRecognizer&&) noexcept;
    ZapRecognizer& operator=(ZapRecognizer&&) noexcept;
    ~ZapRecognizer();
    const std::string& Language() const noexcept;
    std::vector<Token> Recognize(std::span<const float> mono16k,std::size_t beam=1,const ContextGraph* context=nullptr) const;
    std::optional<ContextGraph> BuildContext(std::span<const ContextSource> sources,float score=0) const;
    std::optional<ContextGraph> BuildContextPhrases(std::span<const std::string> phrases,float score=0) const;
    std::string JoinPieces(std::span<const Token> tokens) const;
    ZapStream StartStream() const;
    FileTranscription StartFile(std::span<const std::uint8_t> vadModel,std::size_t beam=4) const;
    std::optional<float> EndOfTurn(std::span<const float> pcm) const;
    LiveSession StartSession(std::span<const std::uint8_t> vadModel,const SessionOptions& options) const;
private:
    static ZapRecognizer LoadWeights(Tzf model,const std::string& language);
    struct Impl;
    explicit ZapRecognizer(std::shared_ptr<Impl> impl);
    std::shared_ptr<Impl> m_impl;
    friend class ZapStream;
    friend class FileTranscription;
    friend class LiveSession;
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
// Native file path: incremental VAD, full-context greedy, sentence boundaries and timed words.
class FileTranscription {
public:
    FileTranscription(FileTranscription&&) noexcept;
    FileTranscription& operator=(FileTranscription&&) noexcept;
    ~FileTranscription();
    void Push(std::span<const float> pcm);
    void Finish();
    void SetExecutor(std::shared_ptr<Executor> exec);
    void SetParagraph(std::shared_ptr<const TinyPar> para);
    void SetContext(std::span<const ContextSource> sources,float score=0);
    void SetContextPhrases(std::span<const std::string> phrases,float score=0);
    std::optional<std::vector<Text::Word>> Next();
    float Position() const noexcept;
    float Duration() const noexcept;
    std::size_t BufferedSamples() const noexcept;
private:
    struct Impl;
    explicit FileTranscription(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
    friend class ZapRecognizer;
};

struct SessionOptions{
    std::function<double()> clock;
    float decodeRtf=0.16F;
    std::size_t beam=4;
    bool lowCpu=false;
};
enum class SessionEventType {Commit,Partial,Eou,Replace};
struct SessionEvent{
    SessionEventType type;
    std::vector<Text::Word> words,open,tail;
    float at=0,probability=0;
};
class LiveSession{
public:
    LiveSession(LiveSession&&) noexcept;
    LiveSession& operator=(LiveSession&&) noexcept;
    ~LiveSession();
    std::vector<SessionEvent> Push(std::span<const float> pcm);
    std::vector<SessionEvent> Finish();
    void SetExecutor(std::shared_ptr<Executor> exec);
    void SetParagraph(std::shared_ptr<const TinyPar> para);
    void SetContext(std::span<const ContextSource> sources,float score=0);
    void SetContextPhrases(std::span<const std::string> phrases,float score=0);
    std::size_t BufferedSamples() const noexcept;
private:
    struct Impl;
    explicit LiveSession(std::unique_ptr<Impl> impl);
    std::unique_ptr<Impl> m_impl;
    friend class ZapRecognizer;
};

}
