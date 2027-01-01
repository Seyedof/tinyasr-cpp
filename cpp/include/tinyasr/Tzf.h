// SPDX-License-Identifier: Apache-2.0
// Native translation of TZF1–TZF7 weight storage from src/model.rs (82df8aa).
#pragma once
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <span>
#include <string>
#include <variant>
#include <vector>
namespace TinyASR {
struct QuantizedWeights {
    unsigned bits{};
    std::size_t group{}, row{};
    std::vector<float> scales;
    std::vector<std::uint8_t> codes;
    std::int8_t Code(std::size_t r,std::size_t c) const;
    float Scale(std::size_t r,std::size_t c) const;
    float Value(std::size_t r,std::size_t c) const;
    bool PerRow(std::size_t k) const noexcept;
};
struct TensorWeights {
    std::vector<std::size_t> dimensions;
    std::variant<std::vector<float>,QuantizedWeights> data;
    std::vector<float> Floats() const;
};
class Tzf {
public:
    static Tzf Parse(std::span<const std::uint8_t> bytes);
    static Tzf ParseFile(const std::filesystem::path& path);
    Tzf(Tzf&&)=default;
    Tzf& operator=(Tzf&&)=default;
    Tzf(const Tzf&)=delete;
    Tzf& operator=(const Tzf&)=delete;
    const std::map<std::string,std::int32_t>& Config() const noexcept;
    const std::map<std::string,std::string>& Text() const noexcept;
    const std::vector<std::string>& Pieces() const noexcept;
    std::vector<std::string> TensorNames() const;
    std::size_t Setting(const std::string& key,std::size_t low,std::size_t high) const;
    bool Has(const std::string& key) const;
    TensorWeights Take(const std::string& key);
    std::vector<float> Vector(const std::string& key,std::size_t size);
    float Scalar(const std::string& key);
private:
    Tzf()=default;
    struct Metadata {
        std::vector<std::size_t> dims;
        unsigned bits{},scaleType{};
        std::size_t group{},row{},rawOffset{},rawLength{},scaleOffset{},scaleLength{};
    };
    void ParseHeaders();
    std::size_t Skip(std::size_t size);
    void Align();
    std::uint8_t U8();
    std::uint16_t U16();
    std::uint32_t U32();
    std::string String();
    std::vector<std::uint8_t> Read(std::size_t offset,std::size_t size);
    std::vector<std::uint8_t> Sequential(std::size_t size);
    std::variant<std::vector<std::uint8_t>,std::ifstream> m_source;
    std::size_t m_pos{},m_size{};
    std::map<std::string,std::int32_t> m_config;
    std::map<std::string,std::string> m_text;
    std::map<std::string,Metadata> m_tensors;
    std::vector<std::string> m_pieces;
};
}
