// SPDX-License-Identifier: Apache-2.0
// Native BPE context extraction, ranking and Aho-Corasick graph from upstream src/context.rs.
#include "tinyasr/Context.h"
#include "tinyasr/Text.h"
#include <algorithm>
#include <cmath>
#include <deque>
#include <limits>
#include <tuple>
namespace TinyASR {
namespace {
constexpr std::size_t MaxPhrases=32;
std::string Lower(const std::string& s){std::string out;for(auto [i,c]:Text::Codepoints(s)){(void)i;out+=Text::Lowercase(c);}return out;}
std::string Title(const std::string& s){std::string out;bool cap=true;for(auto [i,c]:Text::Codepoints(s)){(void)i;if(Text::IsWhitespace(c)){out+=Text::Utf8(c);cap=true;}else if(cap){out+=Text::Uppercase(c);cap=false;}else{out+=Text::Utf8(c);}}return out;}
std::vector<std::string> Split(const std::string& s){
    std::vector<std::string> out;std::size_t start=0;bool in=false;
    for(auto [i,c]:Text::Codepoints(s)){if(Text::IsWhitespace(c)){if(in){out.push_back(s.substr(start,i-start));in=false;}}else if(!in){start=i;in=true;}}
    if(in){out.push_back(s.substr(start));}return out;
}
std::string Trim(const std::string& s){
    const auto ch=Text::Codepoints(s);std::size_t a=0,b=ch.size();
    while(a<b&&Text::IsWhitespace(ch[a].second)){++a;}while(b>a&&Text::IsWhitespace(ch[b-1].second)){--b;}
    if(a==b){return{};}const auto first=ch[a].first,end=b<ch.size()?ch[b].first:s.size();return s.substr(first,end-first);
}
std::string Clean(const std::string& s){
    const auto ch=Text::Codepoints(s);std::size_t a=0,b=ch.size();
    while(a<b&&std::u32string_view(U"@#([{\"'\u00ab\u201c\u2014\u2013-").find(ch[a].second)!=std::u32string_view::npos){++a;}
    while(b>a&&!Text::IsAlphanumeric(ch[b-1].second)){--b;}if(a==b){return{};}
    const auto first=ch[a].first,end=b<ch.size()?ch[b].first:s.size();return s.substr(first,end-first);
}
bool Pronounceable(const std::string& s){
    std::size_t letters=0,digits=0;
    for(auto [i,c]:Text::Codepoints(s)){(void)i;
        if(std::u32string_view(U"_/=\\").find(c)!=std::u32string_view::npos){return false;}
        if(Text::IsAlphabetic(c)){++letters;}else if(Text::IsNumeric(c)){++digits;}
        else if(c!='-'&&c!='\''&&c!=0x2019){return false;}
    }
    return letters>=2&&digits<=2;
}
std::tuple<bool,bool,bool> Ortho(const std::string& s,bool mid){
    auto ch=Text::Codepoints(s);auto first=ch.empty()?U'a':ch.front().second;
    bool firstUpper=Text::IsUppercase(first),hasLower=Text::IsLowercase(first),internalUpper=false,allUpper=firstUpper,anyUpperAfter=false;
    std::size_t letters=Text::IsAlphabetic(first)?1:0;
    for(std::size_t i=1;i<ch.size();++i){auto c=ch[i].second;anyUpperAfter|=Text::IsUppercase(c);
        if(Text::IsAlphabetic(c)){++letters;if(Text::IsUppercase(c)){if(hasLower){internalUpper=true;}}else{allUpper=false;if(Text::IsLowercase(c)){hasLower=true;}}}}
    return{mid&&firstUpper&&hasLower,internalUpper||(firstUpper&&hasLower&&anyUpperAfter),allUpper&&letters>=3&&letters<=6};
}
class Bpe{
public:
    Bpe(std::span<const std::string> pieces,std::span<const std::uint32_t> ids):m_pieces(pieces){
        for(auto id:ids){if(id!=0&&id!=12&&id<pieces.size()&&!pieces[id].empty()&&!pieces[id].starts_with('<')){m_allowed.push_back(id);}}
        std::sort(m_allowed.begin(),m_allowed.end());m_allowed.erase(std::unique(m_allowed.begin(),m_allowed.end()),m_allowed.end());
    }
    std::optional<std::vector<std::uint32_t>> Word(const std::string& word)const{
        if(word.empty()){return std::nullopt;}auto s=Text::Utf8(0x2581)+word;
        struct Dp{std::size_t cnt=std::numeric_limits<std::size_t>::max();std::uint64_t sum=std::numeric_limits<std::uint64_t>::max();std::size_t prev=0;std::uint32_t id=0;};
        std::vector<Dp> dp(s.size()+1);dp[0]={0,0,0,0};
        for(std::size_t pos=0;pos<s.size();++pos){
            const auto current=dp[pos];if(current.cnt==std::numeric_limits<std::size_t>::max()){continue;}
            for(auto id:m_allowed){const auto& piece=m_pieces[id];if(!std::string_view(s).substr(pos).starts_with(piece)){continue;}
                const auto next=pos+piece.size(),count=current.cnt+1,sum=current.sum+id;
                if(count<dp[next].cnt||(count==dp[next].cnt&&sum<dp[next].sum)){dp[next]={count,sum,pos,id};}
            }
        }
        if(dp.back().cnt==std::numeric_limits<std::size_t>::max()){return std::nullopt;}
        std::vector<std::uint32_t> out;for(std::size_t cur=s.size();cur;){const auto d=dp[cur];out.push_back(d.id);if(d.prev>=cur){return std::nullopt;}cur=d.prev;}
        std::reverse(out.begin(),out.end());return out;
    }
    std::optional<std::vector<std::uint32_t>> Phrase(const std::string& phrase)const{
        std::vector<std::uint32_t> out;for(const auto& w:Split(phrase)){auto ids=Word(w);if(!ids){return std::nullopt;}out.insert(out.end(),ids->begin(),ids->end());}
        if(out.empty()){return std::nullopt;}return out;
    }
private:
    std::span<const std::string> m_pieces;std::vector<std::uint32_t> m_allowed;
};
std::optional<std::uint16_t> Edge(std::span<const std::pair<std::uint32_t,std::uint16_t>> edges,std::uint32_t token){
    auto i=std::lower_bound(edges.begin(),edges.end(),token,[](const auto& e,auto t){return e.first<t;});
    if(i==edges.end()||i->first!=token){return std::nullopt;}return i->second;
}
}
std::vector<std::string> ExtractPhrases(std::span<const std::string> pieces,std::span<const std::uint32_t> allowed,
    std::span<const ContextSource> sources,std::size_t maxPhrases){
    if(!maxPhrases||sources.empty()||pieces.empty()){return{};}
    Bpe bpe(pieces,allowed);struct Candidate{std::string key,display;float score;};std::vector<Candidate> best;
    auto add=[&](std::string key,std::string display,float score){
        auto i=std::find_if(best.begin(),best.end(),[&](const auto& e){return e.key==key;});
        if(i!=best.end()){if(score>i->score){i->display=std::move(display);i->score=score;}}
        else{best.push_back({std::move(key),std::move(display),score});}
    };
    for(auto& [text,weight]:sources){
        if(text.empty()||weight<=0){continue;}const bool title=weight>=1.8F;bool prevSentEnd=true;std::optional<std::pair<std::string,std::size_t>> prevTitle;
        for(auto& raw:Split(text)){
            const auto chars=Text::Codepoints(raw);const bool ends=std::u32string_view(U".!?\u2026\n").find(chars.back().second)!=std::u32string_view::npos;
            auto cleaned=Clean(raw);const auto n=Text::Codepoints(cleaned).size();
            if(n<3||n>32||!Pronounceable(cleaned)){prevSentEnd=ends;prevTitle.reset();continue;}
            auto lower=Lower(cleaned);auto ids=bpe.Word(lower);if(!ids){prevSentEnd=ends;prevTitle.reset();continue;}
            auto [mid,camel,acronym]=Ortho(cleaned,!prevSentEnd);const auto count=ids->size();
            const bool keep=count<=1?(title&&(camel||acronym)&&n>=3):count<=8;
            if(keep){float sum=0;for(auto id:*ids){sum+=static_cast<float>(id);}const auto rank=sum/(static_cast<float>(count)*static_cast<float>(pieces.size()));
                const auto ortho=(camel?1.5F:0)+(mid?1.0F:0)+(acronym?1.2F:0);add(lower,cleaned,weight*(static_cast<float>(count)+rank+ortho));}
            if(title&&count<=6){if(prevTitle){auto [prev,num]=*prevTitle;if(num+count>=3&&num+count<=9){auto bigram=prev+" "+cleaned;add(Lower(bigram),bigram,weight*(static_cast<float>(num+count)+1.5F));}}prevTitle=std::pair(cleaned,count);}
            else{prevTitle.reset();}prevSentEnd=ends;
        }
    }
    std::stable_sort(best.begin(),best.end(),[](const auto& a,const auto& b){return a.score>b.score;});if(best.size()>maxPhrases){best.resize(maxPhrases);}
    std::vector<std::string> out;for(auto& c:best){out.push_back(std::move(c.display));}return out;
}
std::optional<ContextGraph> ContextGraph::FromSources(std::span<const std::string> pieces,std::span<const std::uint32_t> allowed,
    std::span<const ContextSource> sources,float score){auto phrases=ExtractPhrases(pieces,allowed,sources,MaxPhrases);return FromPhrases(pieces,allowed,phrases,score);}
std::optional<ContextGraph> ContextGraph::FromPhrases(std::span<const std::string> pieces,std::span<const std::uint32_t> allowed,
    std::span<const std::string> phrases,float score){
    if(!(score>0)||!std::isfinite(score)){score=DefaultContextScore;}Bpe bpe(pieces,allowed);std::vector<std::vector<std::uint32_t>> seqs;
    for(const auto& raw:phrases.first(std::min(phrases.size(),2*MaxPhrases))){
        auto trimmed=Trim(raw);if(trimmed.empty()){continue;}std::vector<std::string> variants{trimmed};auto lower=Lower(trimmed),title=Title(lower);
        if(lower!=trimmed){variants.push_back(lower);}if(title!=trimmed&&title!=lower){variants.push_back(title);}
        for(auto& variant:variants){if(auto ids=bpe.Phrase(variant);ids&&ids->size()>=2&&ids->size()<=12&&std::find(seqs.begin(),seqs.end(),*ids)==seqs.end()){seqs.push_back(std::move(*ids));}}
    }
    if(seqs.empty()){return std::nullopt;}return FromTokenSequences(seqs,pieces.size(),score);
}
ContextGraph ContextGraph::FromTokenSequences(std::span<const std::vector<std::uint32_t>> seqs,std::size_t vocab,float score){
    ContextGraph g;g.m_nodes.resize(1);std::vector<bool> end(1,false);
    for(const auto& seq:seqs){if(seq.empty()){continue;}std::uint16_t cur=0;
        for(auto token:seq){
            const auto& edges=g.m_nodes[cur].edges;auto i=std::find_if(edges.begin(),edges.end(),[&](auto e){return e.first==token;});
            if(i!=edges.end()){cur=i->second;}
            else{if(g.m_nodes.size()>=std::numeric_limits<std::uint16_t>::max()){break;}
                const auto next=static_cast<std::uint16_t>(g.m_nodes.size());g.m_nodes[cur].edges.emplace_back(token,next);g.m_nodes.emplace_back();end.push_back(false);cur=next;}
        }end[cur]=true;
    }
    for(auto& node:g.m_nodes){std::sort(node.edges.begin(),node.edges.end());}
    std::deque<std::uint16_t> q;
    for(auto [tok,child]:g.m_nodes[0].edges){(void)tok;auto& c=g.m_nodes[child];if(end[child]){c.output=score;}else{c.pending=score;}q.push_back(child);}
    while(!q.empty()){
        const auto u=q.front();q.pop_front();const auto pending=g.m_nodes[u].pending;
        for(auto [tok,child]:g.m_nodes[u].edges){auto& c=g.m_nodes[child];if(end[child]){c.output=pending+score;c.pending=0;}else{c.pending=pending+score;}
            auto f=g.m_nodes[u].fail;while(f&&!Edge(g.m_nodes[f].edges,tok)){f=g.m_nodes[f].fail;}c.fail=Edge(g.m_nodes[f].edges,tok).value_or(0);q.push_back(child);}
    }
    g.m_root.resize(std::max<std::size_t>(vocab,1));for(auto [tok,child]:g.m_nodes[0].edges){if(tok<g.m_root.size()){g.m_root[tok]=child;}}
    return g;
}
std::pair<std::uint16_t,float> ContextGraph::Step(std::uint16_t state,std::uint32_t token)const{
    const auto root=[&](){return token<m_root.size()?m_root[token]:std::uint16_t{};};
    if(!state){const auto next=root();if(!next){return{0,0};}const auto& n=m_nodes[next];return{next,n.pending+n.output};}
    if(state>=m_nodes.size()){return{0,0};}const auto previous=m_nodes[state].pending;auto cur=state;std::uint16_t next=0;
    for(;;){if(auto n=Edge(m_nodes[cur].edges,token)){next=*n;break;}if(!cur){break;}cur=m_nodes[cur].fail;if(!cur){next=root();break;}}
    const auto& node=m_nodes[next];return{next,node.pending+node.output-previous};
}
float ContextGraph::Finalize(std::uint16_t state)const noexcept{return state<m_nodes.size()?-m_nodes[state].pending:0;}
}
