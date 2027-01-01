// SPDX-License-Identifier: Apache-2.0
// Native timed words and Unicode formatting from upstream src/text.rs.
#pragma once
#include "tinyasr/Token.h"
#include <functional>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
namespace TinyASR::Text {
enum class Units {Word,Character,Khmer};
struct Rules{
    std::string code;
    char32_t fullStop=U'.';
    std::optional<std::pair<char32_t,char32_t>> quotes;
    Units units=Units::Word;
    std::string ends,trim;
};
struct TimedPiece{
    std::string text;
    double start=0,end=0,lastSpoken=0;
    float logProbability=0;
    std::vector<std::pair<std::size_t,double>> timings;
    bool join=false;
};
struct Word{
    std::string text;
    float start,end;
    bool join=false;
};
std::vector<TimedPiece> Words(std::span<const std::string> pieces,std::span<const Token> tokens,double time0=0);
std::vector<TimedPiece> Since(std::vector<TimedPiece> words,double time0);
std::vector<TimedPiece> Split(std::vector<TimedPiece> words,Units units);
std::vector<std::pair<float,float>> Spans(std::span<const TimedPiece> words,double from,
    const std::function<std::optional<bool>(std::int64_t)>& voiced,double lag=0.32,bool noTrim=false);
void HeardUntil(TimedPiece& word,double time,double lag=0.32);
bool IsEnd(const std::string& word,const Rules& rules);
std::string AppendFullStop(const std::string& word,const Rules& rules);
std::string ShowQuotes(const std::string& word,const Rules& rules);
std::string TrimTrail(const std::string& word,const Rules& rules);
std::string Cap(const std::string& word);
std::string Norm(const std::string& word);
std::vector<TimedPiece> BalanceQuotes(std::vector<TimedPiece> words);
bool OpenEnd(const std::string& word,const Rules& rules);
std::string Close(const std::string& word,bool completed,const Rules& rules);
std::string Utf8(char32_t c);
bool IsAlphabetic(char32_t c);
bool IsAlphanumeric(char32_t c);
bool IsNumeric(char32_t c);
bool IsWhitespace(char32_t c);
bool IsUppercase(char32_t c);
bool IsLowercase(char32_t c);
std::string Uppercase(char32_t c);
std::string Lowercase(char32_t c);
std::vector<std::pair<std::size_t,char32_t>> Codepoints(const std::string& text);
}
