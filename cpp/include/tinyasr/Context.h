// SPDX-License-Identifier: Apache-2.0
// Native context biasing from upstream src/context.rs.
#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>
namespace TinyASR {
inline constexpr float DefaultContextScore=1.3F;
using ContextSource=std::pair<std::string,float>;
class ContextGraph {
public:
    static std::optional<ContextGraph> FromSources(std::span<const std::string> pieces,std::span<const std::uint32_t> allowed,
        std::span<const ContextSource> sources,float score=0);
    static std::optional<ContextGraph> FromPhrases(std::span<const std::string> pieces,std::span<const std::uint32_t> allowed,
        std::span<const std::string> phrases,float score=0);
    static ContextGraph FromTokenSequences(std::span<const std::vector<std::uint32_t>> seqs,std::size_t vocab,float score);
    std::pair<std::uint16_t,float> Step(std::uint16_t state,std::uint32_t token)const;
    float Delta(std::uint16_t state,std::uint32_t token)const{return Step(state,token).second;}
    float Finalize(std::uint16_t state)const noexcept;
private:
    struct Node{std::vector<std::pair<std::uint32_t,std::uint16_t>> edges;std::uint16_t fail=0;float pending=0,output=0;};
    std::vector<Node> m_nodes;
    std::vector<std::uint16_t> m_root;
};
std::vector<std::string> ExtractPhrases(std::span<const std::string> pieces,std::span<const std::uint32_t> allowed,
    std::span<const ContextSource> sources,std::size_t maxPhrases=32);
}
