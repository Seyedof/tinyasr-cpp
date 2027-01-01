// SPDX-License-Identifier: Apache-2.0
// Translation of src/tinypar.rs, TPAR4.
#include "tinyasr/TinyPar.h"
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cctype>
#include <fstream>
#include <iterator>
#include <map>
#include <numbers>
#include <numeric>
#include <set>
#include <stdexcept>
namespace TinyASR {
namespace{
using F=std::vector<float>;using Words=std::vector<Text::Word>;using Set=std::set<std::string>;
constexpr std::size_t D=160,E=64,IN=223,HD=40;
float Exp(float x){const float t=std::clamp(x*std::numbers::log2e_v<float>,-126.0F,126.0F),i=std::floor(t),f=t-i;return std::bit_cast<float>(static_cast<std::uint32_t>(i+127)<<23)*(1+f*(0.6931472F+f*(0.2402265F+f*(0.05550411F+f*(0.009618129F+f*0.001333355F)))));}
float Gelu(float x){return .5F*x*(1+(1-2/(Exp(2*0.7978845608F*(x+.044715F*x*x*x))+1)));}
float Half(std::uint16_t h){const auto s=(static_cast<std::uint32_t>(h)>>15)<<31;auto e=(h>>10)&31;std::uint32_t m=h&1023;if(e==0){if(!m){return std::bit_cast<float>(s);}e=113;while(!(m&1024)){m<<=1;--e;}}else if(e==31){e=255;}else{e+=112;}return std::bit_cast<float>(s|(static_cast<std::uint32_t>(e)<<23)|((m&1023)<<13));}
std::string Lower(const std::string& s){std::string v;for(auto [at,c]:Text::Codepoints(s)){v+=Text::Lowercase(c);}return v;}
std::u32string Chars(const std::string& s){std::u32string out;for(auto [at,c]:Text::Codepoints(s)){out.push_back(c);}return out;}
std::string Utf(std::u32string_view s){std::string out;for(auto c:s){out+=Text::Utf8(c);}return out;}
std::u32string Trim(std::u32string s){while(!s.empty()&&Text::IsWhitespace(s.front())){s.erase(s.begin());}while(!s.empty()&&Text::IsWhitespace(s.back())){s.pop_back();}return s;}
std::size_t Len(const std::string& s){return Text::Codepoints(s).size();}
bool Cjk(char32_t c){return(c>=0x3040&&c<=0x30ff)||(c>=0x3400&&c<=0x4dbf)||(c>=0x4e00&&c<=0x9fff)||(c>=0xac00&&c<=0xd7af);}
std::uint32_t Hash(const std::string& s){std::uint32_t h=2166136261U;for(unsigned char b:s){h=(h^b)*16777619U;}return h;}
Set Lexical(const std::string& s){auto a=Trim(Chars(Lower(s)));if(a.size()>220){a.resize(220);}auto n=std::any_of(a.begin(),a.end(),Cjk)?2U:4U;Set out;if(a.size()<n){if(!a.empty()){out.insert(Utf(a));}return out;}for(std::size_t i=0;i+n<=a.size();++i){out.insert(Utf(std::u32string_view(a).substr(i,n)));}return out;}
Set WordSet(const std::string& s){Set out;std::u32string cur;for(auto c:Chars(Lower(s))){if(Text::IsAlphanumeric(c)||c==U'_'){cur+=c;}else{if(cur.size()>=3){out.insert(Utf(cur));}cur.clear();}}if(cur.size()>=3){out.insert(Utf(cur));}return out;}
float Jac(const Set& a,const Set& b){if(a.empty()||b.empty()){return 0;}std::size_t n=0;for(auto& x:a){if(b.contains(x)){++n;}}return static_cast<float>(n)/static_cast<float>(a.size()+b.size()-n);}
bool StartsLower(const std::string& s){for(auto c:Chars(s)){if(Text::IsAlphabetic(c)){return Text::IsLowercase(c);}}return false;}
bool Ends(const std::string& s){auto a=Chars(s);while(!a.empty()&&std::u32string_view(U"\"'\u00bb\u201d)]").find(a.back())!=std::u32string::npos){a.pop_back();}if(a.empty()||a.ends_with(U"...")||a.ends_with(U"\u2026")){return false;}return std::u32string_view(U".!?\u3002\uff1f\uff01\u061f\u0964\u0965\u17d4\u17d5\u104b\u1362\u0589\u06d4\u0f0d").find(a.back())!=std::u32string::npos;}
std::vector<Words> Sentences(Words ws){std::erase_if(ws,[](const auto& w){return w.text=="\n"||w.text=="\n\n";});std::vector<Words> out;Words cur;for(std::size_t i=0;i<ws.size();++i){bool end=Ends(ws[i].text),lower=i+1<ws.size()&&StartsLower(ws[i+1].text);cur.push_back(std::move(ws[i]));if(end&&!lower){out.push_back(std::move(cur));cur.clear();}}if(!cur.empty()){out.push_back(std::move(cur));}return out;}
std::string Join(const Words& ws){std::string out;for(auto& w:ws){if(w.text=="\n"||w.text=="\n\n"){continue;}if(!out.empty()&&!w.join){out+=' ';}out+=w.text;}return out;}
void Append(Words& out,Words ws,unsigned brk=0){if(brk&&!ws.empty()){out.push_back({brk==2?"\n\n":"\n",ws.front().start,ws.front().start,true});ws.front().join=true;}out.insert(out.end(),std::make_move_iterator(ws.begin()),std::make_move_iterator(ws.end()));}
struct Norm{F w,b;void Apply(F& x)const{auto d=w.size();for(std::size_t j=0;j<x.size();j+=d){auto r=std::span<float>(x).subspan(j,d);float invd=1/static_cast<float>(d),m=std::accumulate(r.begin(),r.end(),0.F)*invd,v=0;for(auto a:r){v+=(a-m)*(a-m);}auto k=1/std::sqrt(v*invd+1e-5F);for(std::size_t i=0;i<d;++i){r[i]=(r[i]-m)*k*w[i]+b[i];}}}};
struct Layer{Linear qkv,out,ff1,ff2;Norm n1,n2;};
std::string_view Field(std::string_view s,std::string_view key){auto n=std::string("\"")+std::string(key)+"\":";auto p=s.find(n);if(p==std::string::npos){throw std::runtime_error("Missing TPAR4 field");}auto v=s.substr(p+n.size());while(!v.empty()&&std::isspace(static_cast<unsigned char>(v.front()))){v.remove_prefix(1);}return v;}
std::string Str(std::string_view s,std::string_view k){auto v=Field(s,k);if(v.empty()||v.front()!='"'){throw std::runtime_error("Bad TPAR4 string");}v.remove_prefix(1);auto n=v.find('"');if(n==std::string::npos){throw std::runtime_error("Bad TPAR4 string");}return std::string(v.substr(0,n));}
std::size_t Num(std::string_view s,std::string_view k){auto v=Field(s,k);return std::stoull(std::string(v.substr(0,v.find_first_not_of("0123456789"))));}
float Prob(std::string_view s,const char* k,float fallback){try{auto v=Field(s,k);return std::clamp(std::stof(std::string(v.substr(0,v.find_first_not_of("0123456789.+-Ee")))),.05F,.95F);}catch(...){return fallback;}}
}
struct TinyPar::Impl{
 std::vector<std::string> langs;float pp,nl;std::vector<std::uint8_t> emb;F scales,lang,pos;Linear in;Norm inNorm;std::vector<Layer> layers;Norm hNorm;Linear h1,h3;
 void Embed(const std::string& s,std::span<float> row)const{auto a=Trim(Chars(Lower(s)));a.insert(a.begin(),U' ');a.push_back(U' ');auto n=std::any_of(a.begin(),a.end(),Cjk)?2U:3U;auto add=[&](std::uint32_t h){auto b=h%8192;for(std::size_t i=0;i<E;++i){auto v=(emb[b*32+i/2]>>(4*(i%2)))&15;row[i]+=(static_cast<float>(v)-8)*scales[b];}};if(a.size()<n){add(Hash(Utf(a)));return;}auto count=a.size()-n+1;for(std::size_t i=0;i<count;++i){add(Hash(Utf(std::u32string_view(a).substr(i,n))));}for(auto& v:row){v*=1/static_cast<float>(count);}}
};
TinyPar TinyPar::Load(const std::filesystem::path& path){std::ifstream f(path,std::ios::binary);if(!f){throw std::runtime_error("Cannot open TPAR4");}std::vector<std::uint8_t> b((std::istreambuf_iterator<char>(f)),{});return Parse(b);}
TinyPar TinyPar::Parse(std::span<const std::uint8_t> b){
 if(b.size()<12||std::string(b.begin(),b.begin()+8)!=std::string("TPAR4\0\0\0",8)){throw std::runtime_error("Invalid TPAR4");}
 auto hlen=std::uint32_t(b[8])|(std::uint32_t(b[9])<<8)|(std::uint32_t(b[10])<<16)|(std::uint32_t(b[11])<<24);if(hlen>1024*1024||hlen>b.size()-12){throw std::runtime_error("Bad TPAR4 header");}
 std::string h(b.begin()+12,b.begin()+12+hlen);auto ls=Field(h,"lang_list");auto end=ls.find(']');if(end==std::string::npos){throw std::runtime_error("Bad TPAR4 language list");}ls=ls.substr(0,end);std::vector<std::string> langs;while(ls.find('"')!=std::string::npos){ls.remove_prefix(ls.find('"')+1);auto q=ls.find('"');if(q==std::string::npos){throw std::runtime_error("Bad TPAR4 language");}langs.emplace_back(ls.substr(0,q));ls.remove_prefix(q+1);}if(langs.empty()||langs.size()>512){throw std::runtime_error("Bad TPAR4 language count");}
 float pp=Prob(h,"tau_pp",.34F),nl=Prob(h,"tau_nl",.45F);auto ts=Field(h,"tensors");std::size_t off=12+hlen,num=0;std::map<std::string,F> map;std::vector<std::uint8_t> emb;F scales;
 auto take=[&](std::size_t n){if(n>b.size()-off){throw std::runtime_error("Truncated TPAR4");}auto s=b.subspan(off,n);off+=n;return s;};
 auto fp16=[](std::span<const std::uint8_t> raw){if(raw.size()%2){throw std::runtime_error("Bad TPAR4 f16");}F f(raw.size()/2);for(std::size_t i=0;i<f.size();++i){f[i]=Half(static_cast<std::uint16_t>(raw[2*i]|(raw[2*i+1]<<8)));if(!std::isfinite(f[i])){throw std::runtime_error("Bad TPAR4 scale");}}return f;};
 while(ts.find('{')!=std::string::npos){ts.remove_prefix(ts.find('{')+1);auto close=ts.find('}');if(close==std::string::npos||++num>256){throw std::runtime_error("Bad TPAR4 tensors");}auto o=ts.substr(0,close);ts.remove_prefix(close+1);
  auto name=Str(o,"name"),dt=Str(o,"dtype");auto shape=Field(o,"shape");auto closeShape=shape.find(']');if(shape.empty()||shape[0]!='['||closeShape==std::string::npos){throw std::runtime_error("Bad TPAR4 shape");}shape=shape.substr(1,closeShape-1);std::size_t n=1;while(!shape.empty()){auto comma=shape.find(',');auto v=std::stoull(std::string(shape.substr(0,comma)));if(!v||v>2000000/n){throw std::runtime_error("Bad TPAR4 dimension");}n*=v;if(comma==std::string::npos){break;}shape.remove_prefix(comma+1);}
  if(dt=="q4g64"){auto pk=take(Num(o,"n_packed"));auto sc=fp16(take(Num(o,"n_scales")));if(pk.size()<(n+1)/2||sc.size()<(n+63)/64){throw std::runtime_error("Bad TPAR4 quantization");}
   if(name=="emb.weight"&&n==8192*E){emb.assign(pk.begin(),pk.end());scales=std::move(sc);if(emb.size()!=8192*32||scales.size()!=8192){throw std::runtime_error("Bad TPAR4 embedding");}}
   else{F f(n);for(std::size_t i=0;i<n;++i){f[i]=(static_cast<float>((pk[i/2]>>(4*(i%2)))&15)-8)*sc[i/64];}map.emplace(name,std::move(f));}}
  else{auto f=fp16(take(Num(o,"n_bytes")));if(f.size()!=n){throw std::runtime_error("Bad TPAR4 size");}map.emplace(name,std::move(f));}}
 if(emb.empty()||scales.empty()){throw std::runtime_error("Missing TPAR4 embeddings");}
 auto vec=[&](const std::string& name,std::size_t n){auto it=map.find(name);if(it==map.end()||it->second.size()!=n){throw std::runtime_error("Missing/invalid TPAR4 tensor: "+name);}auto f=std::move(it->second);map.erase(it);return f;};
 auto lin=[&](const std::string& w,const std::string& b,std::size_t r,std::size_t c){return Linear(TensorWeights{{r,c},vec(w,r*c)},vec(b,r));};
 auto norm=[&](const std::string& name,std::size_t n){return Norm{vec(name+".weight",n),vec(name+".bias",n)};};
 auto lang=vec("lang_emb.weight",langs.size()*16),pos=vec("pos_emb.weight",64*D);auto in=lin("in_proj.0.weight","in_proj.0.bias",D,IN);auto inNorm=norm("in_proj.1",D);std::vector<Layer> layers;
 for(std::size_t i=0;i<4;++i){auto p="encoder.layers."+std::to_string(i);layers.push_back({lin(p+".self_attn.in_proj_weight",p+".self_attn.in_proj_bias",3*D,D),lin(p+".self_attn.out_proj.weight",p+".self_attn.out_proj.bias",D,D),lin(p+".linear1.weight",p+".linear1.bias",320,D),lin(p+".linear2.weight",p+".linear2.bias",D,320),norm(p+".norm1",D),norm(p+".norm2",D)});}
 auto hn=norm("head.0",320);auto h1=lin("head.1.weight","head.1.bias",D,320),h3=lin("head.3.weight","head.3.bias",3,D);
 return TinyPar(std::make_shared<Impl>(Impl{std::move(langs),pp,nl,std::move(emb),std::move(scales),std::move(lang),std::move(pos),std::move(in),std::move(inNorm),std::move(layers),std::move(hn),std::move(h1),std::move(h3)}));
}
float TinyPar::ParagraphThreshold()const{return m_impl->pp;}
float TinyPar::LineThreshold()const{return m_impl->nl;}
std::vector<std::array<float,3>> TinyPar::Predict(std::span<const std::string> ss,std::span<const std::optional<float>> pauses,const std::string& lang)const{
 const auto n=ss.size();if(!n){return{};}auto& m=*m_impl;std::size_t lid=0;auto base=Lower(lang.substr(0,lang.find_first_of("-_")));for(std::size_t i=0;i<m.langs.size();++i){if(Lower(m.langs[i])==base){lid=i;break;}}
 F features(n*IN);std::vector<Set> cs,ws;for(auto& s:ss){cs.push_back(Lexical(s));ws.push_back(WordSet(s));}
 for(std::size_t i=0;i<n;++i){auto c=Chars(ss[i]);auto row=std::span<float>(features).subspan(i*IN,IN);m.Embed(Utf(std::u32string_view(c).substr(0,24)),row.subspan(0,E));m.Embed(Utf(std::u32string_view(c).substr(0,220)),row.subspan(E,E));m.Embed(Utf(std::u32string_view(c).substr(c.size()>20?c.size()-20:0)),row.subspan(2*E,E));auto sc=row.subspan(3*E,15);auto last=c.empty()?U' ':c.back(),first=c.empty()?U' ':c.front();
  std::size_t wc=0;bool word=false;for(auto a:c){if(Text::IsWhitespace(a)){word=false;}else if(!word){++wc;word=true;}}
  sc[0]=std::log(1+static_cast<float>(c.size()))/5;sc[1]=std::log(1+static_cast<float>(wc))/4;sc[2]=last==U'?'||last==0x061f||last==0xff1f;sc[3]=last==U'!'||last==0xff01;sc[4]=last==U':';sc[5]=ss[i].ends_with("...")||last==0x2026;sc[6]=std::any_of(c.begin(),c.end(),[](auto a){return a>=U'0'&&a<=U'9';});sc[7]=std::u32string_view(U"\"'\u00ab\u201c\u2014-").find(first)!=std::u32string::npos;
  if(i){sc[8]=Jac(cs[i-1],cs[i]);Set prev=cs[i-1];if(i>=2){prev.insert(cs[i-2].begin(),cs[i-2].end());}sc[9]=Jac(prev,cs[i]);if(i>=3){prev.insert(cs[i-3].begin(),cs[i-3].end());}sc[10]=Jac(prev,cs[i]);sc[12]=Jac(ws[i-1],ws[i]);}
  if(i+1<n){sc[11]=Jac(cs[i],cs[i+1]);}if(i&&i<pauses.size()&&pauses[i]){sc[13]=std::clamp(*pauses[i],0.F,4.F)/4;sc[14]=1;}std::copy_n(m.lang.begin()+lid*16,16,row.begin()+3*E+15);
 }
 auto h=m.in.Apply(features,n);m.inNorm.Apply(h);for(std::size_t i=0;i<n;++i){for(std::size_t j=0;j<D;++j){h[i*D+j]=Gelu(h[i*D+j])+m.pos[std::min<std::size_t>(i,63)*D+j];}}
 for(auto& l:m.layers){auto a=h;l.n1.Apply(a);auto qkv=l.qkv.Apply(a,n);F ctx(n*D),score(n);
  for(std::size_t hd=0;hd<4;++hd){auto o=hd*HD;for(std::size_t i=0;i<n;++i){float mx=-std::numeric_limits<float>::infinity();for(std::size_t j=0;j<n;++j){float dot=0;for(std::size_t k=0;k<HD;++k){dot+=qkv[i*3*D+o+k]*qkv[j*3*D+D+o+k];}score[j]=dot*(1/std::sqrt(static_cast<float>(HD)));mx=std::max(mx,score[j]);}float sum=0;for(auto& v:score){v=Exp(v-mx);sum+=v;}float inv=1/sum;for(std::size_t j=0;j<n;++j){auto w=score[j]*inv;for(std::size_t k=0;k<HD;++k){ctx[i*D+o+k]+=w*qkv[j*3*D+2*D+o+k];}}}}
  auto p=l.out.Apply(ctx,n);for(std::size_t j=0;j<h.size();++j){h[j]+=p[j];}a=h;l.n2.Apply(a);a=l.ff1.Apply(a,n);for(auto& v:a){v=Gelu(v);}p=l.ff2.Apply(a,n);for(std::size_t j=0;j<h.size();++j){h[j]+=p[j];}}
 F pairs(n*2*D);for(std::size_t i=0;i<n;++i){std::copy_n(h.begin()+(i?i-1:0)*D,D,pairs.begin()+i*2*D);std::copy_n(h.begin()+i*D,D,pairs.begin()+i*2*D+D);}m.hNorm.Apply(pairs);auto a=m.h1.Apply(pairs,n);for(auto& x:a){x=Gelu(x);}a=m.h3.Apply(a,n);std::vector<std::array<float,3>> out(n);
 for(std::size_t i=0;i<n;++i){auto p=std::span<float>(a).subspan(i*3,3);auto max=*std::max_element(p.begin(),p.end());float sum=0;for(auto& x:p){x=Exp(x-max);sum+=x;}for(std::size_t j=0;j<3;++j){out[i][j]=p[j]*(1/sum);}}return out;
}
std::vector<std::string> ParaState::SplitTexts(std::span<const Text::Word> ws){std::vector<std::string> out;for(auto& p:Sentences(Words(ws.begin(),ws.end()))){auto t=Join(p);if(!t.empty()){out.push_back(t);}}return out;}
bool ParaState::ReadsLookahead(std::span<const Text::Word> ws)const{bool first=m_history.empty(),ended=m_prevEnded;auto total=m_totalChars;for(auto& p:Sentences(Words(ws.begin(),ws.end()))){auto t=Join(p);if(t.empty()){continue;}total+=Len(t);bool merged=!first&&(!ended||StartsLower(t));first=false;ended=!p.empty()&&Ends(p.back().text);if(!merged&&total>=300){return true;}}return false;}
Words ParaState::FormatPiece(const TinyPar& para,Words w,std::span<const std::string> lookahead,const std::string& lang){
 auto ps=Sentences(std::move(w));std::vector<std::string> texts;for(auto& p:ps){texts.push_back(Join(p));}Words out;
 for(std::size_t i=0;i<ps.size();++i){auto& p=ps[i];auto& text=texts[i];if(text.empty()){Append(out,std::move(p));continue;}bool ended=Ends(p.back().text);auto chars=Len(text);m_totalChars+=chars;
 if(m_history.empty()){m_history.push_back(text);m_paraSents=1;m_paraChars=chars;m_prevEnded=ended;Append(out,std::move(p));continue;}
 if(!m_prevEnded||StartsLower(text)){if(!p.front().join&&!m_history.back().empty()){m_history.back()+=' ';}m_history.back()+=text;m_paraChars+=chars;m_prevEnded=ended;Append(out,std::move(p));continue;}
 while(m_history.size()>=44){m_history.erase(m_history.begin());}auto at=m_history.size();m_history.push_back(text);m_prevEnded=ended;unsigned brk=0;
 if(m_totalChars>=300){auto refs=m_history;for(std::size_t j=i+1;j<texts.size()&&refs.size()<64;++j){if(!texts[j].empty()){refs.push_back(texts[j]);}}for(auto& la:lookahead){if(!la.empty()&&refs.size()<64){refs.push_back(la);}}auto p=para.Predict(refs,{},lang)[at];brk=p[1]>=para.LineThreshold()&&p[1]>=p[2]?1:p[2]>=std::max(.5F,para.ParagraphThreshold())?2:0;if(brk==2&&(m_paraSents<2||m_paraChars<180)){brk=0;}if(!brk&&m_paraSents>=8&&p[2]>=.22F){brk=2;}}
 if(brk){m_paraSents=1;m_paraChars=chars;}else{++m_paraSents;m_paraChars+=chars;}Append(out,std::move(p),brk);}return out;
}
Words TinyPar::FormatAll(std::vector<Words> pieces,const std::string& lang)const{
 Words all;for(auto& p:pieces){Append(all,std::move(p));}auto ps=Sentences(std::move(all));std::vector<std::string> s;for(auto& p:ps){s.push_back(Join(p));}auto n=s.size();Words out;std::size_t total=0;for(auto& x:s){total+=Len(x);}if(n<=1||total<300){for(auto& p:ps){Append(out,std::move(p));}return out;}
 std::vector<std::array<float,3>> probs(n,{1,0,0});for(std::size_t at=0;at<n;at+=56){auto count=std::min<std::size_t>(60,n-at);auto p=Predict(std::span<const std::string>(s).subspan(at,count),{},lang);for(std::size_t j=at?std::min<std::size_t>(4,p.size()):1;j<p.size();++j){probs[at+j]=p[j];}if(at+count==n){break;}}
 std::vector<unsigned> brk(n);std::size_t last=0;for(std::size_t i=1;i<n;++i){auto p=probs[i];brk[i]=p[1]>=LineThreshold()&&p[1]>=p[2]?1:p[2]>=std::max(.5F,ParagraphThreshold())?2:0;if(brk[i]==2){std::size_t chars=0;for(auto j=last;j<i;++j){chars+=Len(s[j]);}if(i-last<2||chars<180){brk[i]=0;}}if(brk[i]){last=i;}}
 last=0;for(std::size_t i=1;i<n;){if(brk[i]){last=i;++i;continue;}if(i-last>=8){auto best=last+3;for(auto j=best;j<=i;++j){if(probs[j][2]>probs[best][2]){best=j;}}if(probs[best][2]>=.22F){brk[best]=2;last=best;i=best+1;continue;}}++i;}
 for(std::size_t i=0;i<n;++i){Append(out,std::move(ps[i]),brk[i]);}return out;
}
}
