// SPDX-License-Identifier: Apache-2.0
// Native timed word conversion, Unicode rules and formatting from upstream src/text.rs.
#include "tinyasr/Text.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
namespace TinyASR::Text {
namespace {
struct Range{char32_t start,end;};
struct Mapping{char32_t source;std::array<char32_t,3> values;std::size_t count;};
#include "UnicodeData.inc"
template<std::size_t N> bool Contains(const Range(&ranges)[N],char32_t c){
    const auto found=std::upper_bound(std::begin(ranges),std::end(ranges),c,[](auto v,const Range& r){return v<r.start;});
    return found!=std::begin(ranges)&&c<=(found-1)->end;
}
bool AlphaChar(char32_t c){return Contains(Alpha,c);}
bool AlphaNum(char32_t c){return Contains(Alnum,c);}
bool In(char32_t c,char32_t lo,char32_t hi){return c>=lo&&c<=hi;}
bool IsOneOf(char32_t c,std::u32string_view v){return v.find(c)!=std::u32string_view::npos;}
bool Wide(char32_t c){return c>=0x2e80&&AlphaChar(c);}
bool Unspaced(char32_t c){
    const bool spaced=In(c,0x3130,0x318f)||In(c,0xa960,0xa97f)||In(c,0xac00,0xd7ff);
    return AlphaChar(c)&&(In(c,0xe00,0xeff)||In(c,0x1000,0x109f)||In(c,0x1780,0x17ff)||(Wide(c)&&!spaced));
}
bool Sign(char32_t c){
    return In(c,0xe30,0xe3a)||In(c,0xe45,0xe4e)||In(c,0xeb0,0xebd)||In(c,0xec6,0xece)||In(c,0x102b,0x103e)||
        In(c,0x1056,0x1059)||In(c,0x105e,0x1060)||In(c,0x1062,0x1064)||In(c,0x1067,0x106d)||In(c,0x1071,0x1074)||
        In(c,0x1082,0x108d)||In(c,0x17b4,0x17d3);
}
template<std::size_t N> std::u32string Map(const Mapping(&mapping)[N],char32_t c){
    auto found=std::lower_bound(std::begin(mapping),std::end(mapping),c,[](const Mapping& m,auto c){return m.source<c;});
    if(found==std::end(mapping)||found->source!=c){return{c};}
    return{found->values.begin(),found->values.begin()+found->count};
}
bool Has(std::string_view text,char32_t c){return text.find(Utf8(c))!=std::string_view::npos;}
double Time(const TimedPiece& w,std::size_t offset){for(auto i=w.timings.rbegin();i!=w.timings.rend();++i){if(i->first<=offset){return i->second;}}return w.start;}
using Cluster=std::pair<std::size_t,std::size_t>;
using Characters=std::vector<std::pair<std::size_t,char32_t>>;
TimedPiece ClusterWord(const TimedPiece& w,const Characters& ch,Cluster cluster,bool join){
    const auto [x,y]=cluster;const auto b0=ch[x].first,b1=ch[y-1].first,end=y<ch.size()?ch[y].first:w.text.size();
    const auto t=Time(w,b0),te=Time(w,b1);return{w.text.substr(b0,end-b0),t,te,te,w.logProbability,{{0,t}},join};
}
void SplitChar(const TimedPiece& w,std::vector<TimedPiece>& out){
    const auto ch=Codepoints(w.text);
    auto run=[](char32_t c){return AlphaNum(c)&&!Wide(c);};
    auto opening=[](char32_t c){return IsOneOf(c,U"\u00ab\u201c\u300c\u300e\u300a(\uff08\"");};
    std::vector<Cluster> cl;std::size_t a=0;
    for(std::size_t i=1;i<=ch.size();++i){
        bool next=i==ch.size();
        if(!next){const auto c=ch[i].second,p=ch[i-1].second;next=!opening(p)&&(Wide(c)||opening(c)||(run(c)&&!(run(p)||IsOneOf(p,U".,:'-%"))));}
        if(next){cl.emplace_back(a,i);a=i;}
    }
    for(std::size_t k=0;k<cl.size();++k){out.push_back(ClusterWord(w,ch,cl[k],k>0||w.join));}
}
void SplitKhmer(const TimedPiece& w,std::vector<TimedPiece>& out){
    const auto khmer=[](char32_t c){return In(c,0x1780,0x17ff);};
    const auto latin=[&](char32_t c){return (c<128&&AlphaNum(c))||(AlphaChar(c)&&!khmer(c));};
    const auto ch=Codepoints(w.text);std::vector<Cluster> cl;std::size_t a=0;
    for(std::size_t i=1;i<=ch.size();++i){
        bool next=i==ch.size();
        if(!next){const auto c=ch[i].second,p=ch[i-1].second;
            next=p!=0x17d2&&(In(c,0x1780,0x17b3)||(latin(c)&&!(latin(p)||IsOneOf(p,U".,:'-")))||IsOneOf(c,U"\u00ab(\"\u201c"));
        }
        if(next){cl.emplace_back(a,i);a=i;}
    }
    auto bare=[&](Cluster r){if(!In(ch[r.first].second,0x1780,0x17a2)){return false;}
        for(auto i=r.first+1;i<r.second;++i){const auto c=ch[i].second;if(!In(c,0x17c9,0x17d1)&&c!=0x17d3&&c!=0x17dd){return false;}}return true;};
    auto has=[&](Cluster r,char32_t c){for(auto i=r.first;i<r.second;++i){if(ch[i].second==c){return true;}}return false;};
    std::vector<bool> fin(cl.size()),keep(cl.size(),true);for(std::size_t i=0;i<cl.size();++i){fin[i]=has(cl[i],0x17cb);}
    for(std::size_t i=cl.size();i>1;){--i;const bool beforeSub=i+1<cl.size()&&keep[i+1]&&has(cl[i+1],0x17d2),own=beforeSub&&bare(cl[i-1])&&!has(cl[i],0x17cb);
        const auto prev=ch[cl[i-1].second-1].second;
        if(keep[i]&&bare(cl[i])&&!own&&!fin[i-1]&&khmer(prev)&&!In(prev,0x17d4,0x17dc)){cl[i-1].second=cl[i].second;fin[i-1]=true;keep[i]=false;}
    }
    for(std::size_t k=0;k<cl.size();++k){if(keep[k]){out.push_back(ClusterWord(w,ch,cl[k],k>0||w.join));}}
}
}
bool IsAlphabetic(char32_t c){return AlphaChar(c);}
bool IsAlphanumeric(char32_t c){return AlphaNum(c);}
bool IsNumeric(char32_t c){return Contains(Numeric,c);}
bool IsWhitespace(char32_t c){return Contains(Whitespace,c);}
bool IsUppercase(char32_t c){return Contains(IsUpper,c);}
bool IsLowercase(char32_t c){return Contains(IsLower,c);}
std::string Uppercase(char32_t c){std::string out;for(auto v:Map(Upper,c)){out+=Utf8(v);}return out;}
std::string Lowercase(char32_t c){std::string out;for(auto v:Map(Lower,c)){out+=Utf8(v);}return out;}
std::string Utf8(char32_t c){
    if(c>0x10ffff||In(c,0xd800,0xdfff)){throw std::invalid_argument("Invalid Unicode scalar");}
    std::string s;if(c<0x80){s.push_back(static_cast<char>(c));}
    else if(c<0x800){s.push_back(static_cast<char>(0xc0|(c>>6)));s.push_back(static_cast<char>(0x80|(c&63)));}
    else if(c<0x10000){s.push_back(static_cast<char>(0xe0|(c>>12)));s.push_back(static_cast<char>(0x80|((c>>6)&63)));s.push_back(static_cast<char>(0x80|(c&63)));}
    else{s.push_back(static_cast<char>(0xf0|(c>>18)));s.push_back(static_cast<char>(0x80|((c>>12)&63)));s.push_back(static_cast<char>(0x80|((c>>6)&63)));s.push_back(static_cast<char>(0x80|(c&63)));}return s;
}
Characters Codepoints(const std::string& s){
    Characters result;
    for(std::size_t i=0;i<s.size();){
        const auto offset=i;unsigned c=static_cast<unsigned char>(s[i++]),count=0;char32_t code=c,min=0;
        if(c<128){result.emplace_back(offset,c);continue;}
        if(c>=0xc2&&c<=0xdf){count=1;code=c&31;min=0x80;}
        else if(c>=0xe0&&c<=0xef){count=2;code=c&15;min=0x800;}
        else if(c>=0xf0&&c<=0xf4){count=3;code=c&7;min=0x10000;}
        else{throw std::invalid_argument("Invalid UTF-8");}
        if(i+count>s.size()){throw std::invalid_argument("Truncated UTF-8");}
        while(count--){c=static_cast<unsigned char>(s[i++]);if((c&0xc0)!=0x80){throw std::invalid_argument("Invalid UTF-8");}code=(code<<6)|(c&63);}
        if(code<min||code>0x10ffff||In(code,0xd800,0xdfff)){throw std::invalid_argument("Invalid Unicode scalar");}result.emplace_back(offset,code);
    }
    return result;
}
std::vector<TimedPiece> Words(std::span<const std::string> pieces,std::span<const Token> tokens,double time0){
    std::vector<TimedPiece> out;const auto marker=Utf8(0x2581);
    for(auto k:tokens){
        if(k.id==12){continue;}auto p=k.id<pieces.size()?pieces[k.id]:std::string();const auto t=time0+k.frame*0.04;
        if(!out.empty()&&!p.starts_with(marker)){
            auto& last=out.back();last.timings.emplace_back(last.text.size(),t);last.text+=p;last.end=t;
            for(auto [offset,c]:Codepoints(p)){(void)offset;if(AlphaNum(c)){last.lastSpoken=t;break;}}last.logProbability=k.logProbability;
        }else{
            for(auto i=p.find(marker);i!=std::string::npos;i=p.find(marker,i)){p.erase(i,marker.size());}
            out.push_back({p,t,t,t,k.logProbability,{{0,t}},false});
        }
    }
    std::erase_if(out,[](const auto& w){return w.text.empty();});return out;
}
std::vector<TimedPiece> Since(std::vector<TimedPiece> words,double time0){
    std::vector<TimedPiece> out;
    for(auto& w:words){
        if(w.start>=time0){out.push_back(std::move(w));continue;}
        auto ch=Codepoints(w.text);
        for(auto [b,t]:w.timings){
            if(t<time0){continue;}auto i=std::lower_bound(ch.begin(),ch.end(),b,[](auto c,auto b){return c.first<b;});
            if(i==ch.end()||i->first!=b){continue;}
            const char32_t c=i->second,p=i==ch.begin()?char32_t{}:(i-1)->second;
            if(AlphaNum(c)&&!Sign(c)&&(Unspaced(c)||Unspaced(p))&&p!=0x17d2){
                std::vector<std::pair<std::size_t,double>> ts;for(auto [o,tm]:w.timings){if(o>=b){ts.emplace_back(o-b,tm);}}
                w.text=w.text.substr(b);w.start=t;w.timings=std::move(ts);w.join=true;out.push_back(std::move(w));break;
            }
        }
    }return out;
}
std::vector<TimedPiece> Split(std::vector<TimedPiece> words,Units units){
    if(units==Units::Word){return words;}std::vector<TimedPiece> out;
    for(auto& w:words){
        const auto ch=Codepoints(w.text);const auto pred=units==Units::Character?Wide:+[](char32_t c){return In(c,0x1780,0x17ff);};
        if(!std::any_of(ch.begin(),ch.end(),[&](auto p){return pred(p.second);})){out.push_back(std::move(w));continue;}
        if(units==Units::Character){SplitChar(w,out);}else{SplitKhmer(w,out);}
    }return out;
}
std::vector<std::pair<float,float>> Spans(std::span<const TimedPiece> words,double from,const std::function<std::optional<bool>(std::int64_t)>& voiced,double lag,bool noTrim){
    std::vector<std::pair<std::int64_t,std::int64_t>> points;
    for(const auto& w:words){
        auto a=static_cast<std::int64_t>(std::max(std::round((w.start-lag)/0.04),std::round(from/0.04)));
        auto b=std::max(a+1,static_cast<std::int64_t>(std::round((std::max(w.lastSpoken,w.start)+0.04-lag)/0.04)));
        if(!noTrim){while(b-a>1&&voiced(a)==false){++a;}while(b-a>1&&voiced(b-1)==false){--b;}}
        points.emplace_back(a,b);from=b*0.04;
    }
    for(std::size_t i=1;i<points.size();++i){if(points[i].first-points[i-1].second<=3){points[i-1].second=points[i].first;}}
    std::vector<std::pair<float,float>> out;for(auto [a,b]:points){out.emplace_back(static_cast<float>(a*0.04),static_cast<float>(b*0.04));}return out;
}
void HeardUntil(TimedPiece& word,double time,double lag){word.lastSpoken=std::max(word.lastSpoken,time+lag-0.04);}
bool IsEnd(const std::string& word,const Rules& rules){
    auto ch=Codepoints(word);if(!ch.empty()&&IsOneOf(ch.back().second,U"\"\u00bb")){ch.pop_back();}if(ch.empty()){return false;}
    auto c=ch.back().second;return IsOneOf(c,U".?!\u2026\u17d4\u061f")||Has(rules.ends,c);
}
std::string ShowQuotes(const std::string& word,const Rules& rules){
    if(!rules.quotes){return word;}std::string out;
    for(auto [offset,c]:Codepoints(word)){(void)offset;out+=Utf8(c==0xab?rules.quotes->first:c==0xbb?rules.quotes->second:c);}return out;
}
std::string TrimTrail(const std::string& word,const Rules& rules){
    auto ch=Codepoints(word);auto end=word.size();
    while(!ch.empty()&&(IsOneOf(ch.back().second,U",;:\u2014\u2013-\u060c\u061b")||Has(rules.trim,ch.back().second))){end=ch.back().first;ch.pop_back();}
    return word.substr(0,end);
}
std::string AppendFullStop(const std::string& word,const Rules& rules){return TrimTrail(word,rules)+Utf8(rules.fullStop);}
std::string Cap(const std::string& word){
    auto ch=Codepoints(word);for(std::size_t i=0;i<ch.size();++i){const auto [pos,c]=ch[i];if(AlphaNum(c)){
        if(!AlphaChar(c)){return word;}auto out=word.substr(0,pos);for(auto v:Map(Upper,c)){out+=Utf8(v);}const auto next=i+1<ch.size()?ch[i+1].first:word.size();return out+word.substr(next);}}
    return word;
}
std::string Norm(const std::string& word){
    const auto ch=Codepoints(word);std::string out;
    for(std::size_t i=0;i<ch.size();++i){const auto c=ch[i].second;auto lower=Map(Lower,c);
        if(c==0x3a3){
            bool before=false,after=false;
            for(std::size_t j=i;j>0;){--j;auto p=ch[j].second;if(Contains(CaseIgnorable,p)){continue;}before=Contains(Cased,p);break;}
            for(std::size_t j=i+1;j<ch.size();++j){auto p=ch[j].second;if(Contains(CaseIgnorable,p)){continue;}after=Contains(Cased,p);break;}
            if(before&&!after){lower=U"\u03c2";}
        }
        for(auto v:lower){if(AlphaNum(v)){out+=Utf8(v);}}
    }return out;
}
std::vector<TimedPiece> BalanceQuotes(std::vector<TimedPiece> words){
    for(auto& w:words){
        auto ch=Codepoints(w.text);std::size_t first=ch.size(),last=0;
        for(std::size_t i=0;i<ch.size();++i){if(AlphaNum(ch[i].second)){first=std::min(first,i);last=i+1;}}
        std::string out;for(std::size_t i=0;i<ch.size();++i){auto c=ch[i].second;if(i<first&&c==0xbb){c=0xab;}if(i>=last&&c==0xab){c=0xbb;}out+=Utf8(c);}w.text=std::move(out);
    }
    std::vector<std::size_t> open;
    for(std::size_t i=0;i<words.size();++i){
        auto& w=words[i];std::string out;
        for(auto [offset,c]:Codepoints(w.text)){(void)offset;if(c==0xab){open.push_back(i);out+=Utf8(c);}else if(c==0xbb){if(!open.empty()){open.pop_back();out+=Utf8(c);}}else{out+=Utf8(c);}}w.text=std::move(out);
    }
    for(auto i:open){auto mark=Utf8(0xab);auto at=words[i].text.rfind(mark);if(at!=std::string::npos){words[i].text.erase(at,mark.size());}}
    std::erase_if(words,[](const auto& w){return w.text.empty();});return words;
}
bool OpenEnd(const std::string& word,const Rules& rules){return rules.code!="km"&&(!IsEnd(word,rules)||(word.ends_with(Utf8(rules.fullStop))&&!word.ends_with("...")));}
std::string Close(const std::string& word,bool completed,const Rules& rules){
    auto base=word,mark=Utf8(rules.fullStop);while(base.ends_with(mark)){base.resize(base.size()-mark.size());}
    base=TrimTrail(base,rules);return base+(completed?mark:"...");
}
}
