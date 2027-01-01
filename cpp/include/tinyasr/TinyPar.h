// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "tinyasr/Text.h"
#include <array>
#include <memory>
#include <filesystem>
namespace TinyASR {
class TinyPar{
public:
    static TinyPar Parse(std::span<const std::uint8_t> bytes);
    static TinyPar Load(const std::filesystem::path& path);
    std::vector<std::array<float,3>> Predict(std::span<const std::string> sentences,std::span<const std::optional<float>> pauses,const std::string& lang)const;
    std::vector<Text::Word> FormatAll(std::vector<std::vector<Text::Word>> pieces,const std::string& lang)const;
    float ParagraphThreshold()const;
    float LineThreshold()const;
private:
    struct Impl;explicit TinyPar(std::shared_ptr<Impl> impl):m_impl(std::move(impl)){}
    std::shared_ptr<Impl> m_impl;
};
class ParaState{
public:
    static std::vector<std::string> SplitTexts(std::span<const Text::Word> words);
    bool ReadsLookahead(std::span<const Text::Word> words)const;
    std::vector<Text::Word> FormatPiece(const TinyPar& para,std::vector<Text::Word> words,std::span<const std::string> lookahead,const std::string& lang);
private:
    std::vector<std::string> m_history;
    std::size_t m_paraSents=0,m_paraChars=0,m_totalChars=0;
    bool m_prevEnded=true;
};
}
