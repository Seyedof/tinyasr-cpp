// SPDX-License-Identifier: Apache-2.0
// Native single-language Zapformer greedy recognition from upstream src/model.rs.
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/TinyPar.h"
#include "tinyasr/Parallel.h"
#include <deque>
#include "tinyasr/ZapEncoder.h"
#include "tinyasr/ZipEncoder.h"
#include "tinyasr/Fbank.h"
#include "tinyasr/SpeechTimeline.h"
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <variant>
#include <set>
#include <array>
#include <cctype>
#include <chrono>
#include <utility>
#include <iterator>
#include <stdexcept>
namespace TinyASR {
namespace {
using Floats=std::vector<float>;
using Encoder=std::variant<ZapEncoder,ZipEncoder>;
std::size_t InputDim(const Encoder& e){return std::visit([](const auto& v){return v.InputDimension();},e);}
std::size_t OutputDim(const Encoder& e){return std::visit([](const auto& v){return v.OutputDimension();},e);}
std::string NormalizeCode(std::string code){for(auto& c:code){if(c=='_'){c='-';}else if(c>='A'&&c<='Z'){c=static_cast<char>(c-'A'+'a');}}return code;}
std::vector<std::string> Chars(const std::string& s){
    std::vector<std::string> chars;for(std::size_t i=0;i<s.size();){const auto c=static_cast<unsigned char>(s[i]);
        const auto n=c<128?1:c<224?2:c<240?3:4;chars.push_back(s.substr(i,n));i+=n;}return chars;
}
std::pair<std::vector<std::string>,std::vector<std::string>> Languages(Tzf& w,std::size_t n){
    std::vector<std::string> codes,own;
    if(w.Text().empty()){
        constexpr std::array<const char*,9> v2={"en","ru","uk","es","it","pt","uz","fa","km"};
        if(w.Config().contains("lang.0")){for(std::size_t i=0;i<n;++i){codes.emplace_back(v2[w.Setting("lang."+std::to_string(i),0,v2.size()-1)]);}}
        else if(n==3){codes={"en","ru","uk"};}else if(n==4){codes={"en","es","it","pt"};}else{throw std::runtime_error("Unknown legacy languages");}
        for(const auto& code:codes){own.push_back(code=="uk"?"\xD2\x91\xD2\x90":"");}
    }else{
        for(std::size_t i=0;i<n;++i){const auto key="lang."+std::to_string(i);codes.push_back(w.Text().at(key));auto it=w.Text().find(key+".own");own.push_back(it==w.Text().end()?std::string():it->second);}
    }
    return{std::move(codes),std::move(own)};
}
std::size_t SelectLanguage(const std::vector<std::string>& codes,std::string requested){
    while(!requested.empty()&&std::isspace(static_cast<unsigned char>(requested.front()))){requested.erase(requested.begin());}
    while(!requested.empty()&&std::isspace(static_cast<unsigned char>(requested.back()))){requested.pop_back();}
    if(requested.empty()){if(codes.size()==1){return 0;}throw std::runtime_error("Select one language for a multilingual model");}
    requested=NormalizeCode(requested);
    for(std::size_t i=0;i<codes.size();++i){if(NormalizeCode(codes[i])==requested){return i;}}
    for(std::size_t i=0;i<codes.size();++i){auto code=NormalizeCode(codes[i]);if(code.substr(0,code.find('-'))==requested){return i;}}
    throw std::runtime_error("Requested language is not in the model");
}

constexpr auto NoToken=std::numeric_limits<std::uint32_t>::max();
float Exp(float x) {
    const float t=std::clamp(x*std::numbers::log2e_v<float>,-126.0F,126.0F),i=std::floor(t),f=t-i;
    const float p=1+f*(0.6931472F+f*(0.2402265F+f*(0.05550411F+f*(0.009618129F+f*0.001333355F))));
    return std::bit_cast<float>(static_cast<std::uint32_t>(i+127)<<23)*p;
}
float Sigmoid(float x){return 1/(1+Exp(-x));}
float Tanh(float x){return 1-2/(Exp(2*x)+1);}
std::size_t Argmax(std::span<const float> x,std::size_t first=0){
    if(first>=x.size()){throw std::runtime_error("Empty logits");}
    auto best=first;for(auto i=first+1;i<x.size();++i){if(x[i]>x[best]){best=i;}}return best;
}
float Logp(std::span<const float> x,std::size_t best){float sum=0;const auto m=x[best];for(auto v:x){sum+=Exp(v-m);}return m-(m+std::log(sum));}
Linear Named(Tzf& w,const std::string& name,std::size_t inputs,std::size_t outputs,Floats bias={}){
    auto v=w.Take(name);Linear l(std::move(v),std::move(bias));if(l.Inputs()!=inputs||(outputs&&l.Outputs()!=outputs)){throw std::runtime_error("Invalid decoder matrix");}return l;
}
Linear LoadLinear(Tzf& w,const std::string& name,bool bias,std::size_t inputs,std::size_t outputs=0){
    auto v=w.Take(name+".weight");if(v.dimensions.empty()){throw std::runtime_error("Invalid decoder matrix");}
    auto b=bias?w.Vector(name+".bias",v.dimensions[0]):Floats();Linear l(std::move(v),std::move(b));if(l.Inputs()!=inputs||(outputs&&l.Outputs()!=outputs)){throw std::runtime_error("Invalid decoder matrix");}return l;
}

void Gelu(Floats& x){
    for(auto& v:x){
        const float a=v*std::numbers::sqrt2_v<float>/2;
        const float t=1/(1+0.3275911F*std::abs(a));
        const float y=1-(((((1.0614054F*t-1.4531521F)*t)+1.4214137F)*t-0.28449674F)*t+0.2548296F)*t*Exp(-a*a);
        v=0.5F*v*(1+(a<0?-y:y));
    }
}
struct Head{
    Linear e,att,d,out0,out2;
    Floats pos;
    static std::optional<Head> Load(Tzf& w,std::size_t encDim,std::size_t decDim){
        if(!w.Has("eou_head.e.0.weight")){return std::nullopt;}
        auto e=LoadLinear(w,"eou_head.e.0",true,encDim);const auto hd=e.Outputs();
        auto d=LoadLinear(w,"eou_head.d.0",true,decDim);
        auto out0=LoadLinear(w,"eou_head.out.0",true,2*hd+d.Outputs()),out2=LoadLinear(w,"eou_head.out.2",true,out0.Outputs());
        auto att=LoadLinear(w,"eou_head.att",true,hd,1);auto pos=w.Vector("eou_head.pos",50*hd);
        return Head{std::move(e),std::move(att),std::move(d),std::move(out0),std::move(out2),std::move(pos)};
    }
    float Probability(std::span<const float> enc,std::size_t frames,std::span<const float> dec)const{
        const auto count=std::min<std::size_t>(50,frames),dim=enc.size()/frames,hd=e.Outputs();
        auto h=e.Apply(enc.last(count*dim),count);Gelu(h);
        for(std::size_t i=0;i<h.size();++i){h[i]+=pos[(50-count)*hd+i];}
        auto sc=att.Apply(h,count);const auto m=*std::max_element(sc.begin(),sc.end());float z=0;
        for(auto& v:sc){v=Exp(v-m);z+=v;}
        Floats x(2*hd);for(std::size_t i=0;i<count;++i){for(std::size_t j=0;j<hd;++j){x[j]+=sc[i]/z*h[i*hd+j];}}
        std::copy_n(h.end()-hd,hd,x.begin()+hd);auto dd=d.Apply(dec,1);Gelu(dd);x.insert(x.end(),dd.begin(),dd.end());
        auto y=out0.Apply(x,1);Gelu(y);return Sigmoid(out2.Apply(y,1)[0]);
    }
};
struct Conv2{
    std::size_t k2;Floats weight,bias;Linear in,out;float gate;
};
struct Recurrent {
    Linear ih,hh,projection;float gate;std::size_t hidden;
    void Step(std::span<const float> x,Floats& h,Floats& c)const{
        auto g=ih.Apply(x,1),r=hh.Apply(h,1);for(std::size_t j=0;j<g.size();++j){g[j]+=r[j];}
        for(std::size_t j=0;j<hidden;++j){const auto i=Sigmoid(g[j]),f=Sigmoid(g[hidden+j]),gg=Tanh(g[2*hidden+j]),o=Sigmoid(g[3*hidden+j]);
            c[j]=f*c[j]+i*gg;h[j]=o*Tanh(c[j]);}
    }
};
}
struct LanguageVariant{Floats enc,dec;std::string code;std::vector<std::uint32_t> ids;Linear joiner;Text::Rules rules;};
struct ZapRecognizer::Impl {
    std::shared_ptr<const Encoder> encoder;Floats langEnc,langDec;
    std::string language;std::vector<std::string> pieces;
    std::shared_ptr<const Floats> embeddings,conv;std::size_t dim,context,k1,chunk,left;
    std::optional<Conv2> conv2;std::optional<Recurrent> lstm;
    Linear encProj,decProj,joiner;std::vector<std::uint32_t> ids;
    std::optional<Linear> duration;std::optional<Head> head;Text::Rules rules;float vadOn=0.5F,vadOff=0.35F;
    std::shared_ptr<Executor> executor;
    std::shared_ptr<const std::vector<LanguageVariant>> variants;
    struct State{
        std::vector<std::uint32_t> context;Floats h,c,out;std::size_t skip=0,run=0;
    };
    Floats Emb(std::uint32_t id)const{
        if(id==NoToken){return Floats(dim);}
        const std::size_t pos=static_cast<std::size_t>(id)*dim;if(pos+dim>embeddings->size()){throw std::runtime_error("Invalid token embedding");}
        return Floats(embeddings->begin()+pos,embeddings->begin()+pos+dim);
    }
    Floats Conv1(std::span<const float> rows)const{
        Floats out(dim);
        for(std::size_t g=0;g<dim/4;++g){
            for(std::size_t k=0;k<k1;++k){for(std::size_t i=0;i<4;++i){for(std::size_t l=0;l<4;++l){
                const auto o=g*4+l;out[o]+=(*conv)[(o*4+i)*k1+k]*rows[k*dim+g*4+i];
            }}}
        }
        for(auto& v:out){v=std::max(v,0.0F);}return out;
    }
    Floats DecoderY(std::span<const std::uint32_t> contextIds)const{
        Floats rows;rows.reserve(context*dim);
        for(auto id:contextIds.last(context)){auto r=Emb(id);rows.insert(rows.end(),r.begin(),r.end());}
        if(!conv2){return Conv1(rows);}
        const auto& c2=*conv2;Floats h1(c2.k2*dim);
        for(std::size_t t=0;t<c2.k2;++t){auto x=Conv1(std::span<const float>(rows).subspan(t*dim,k1*dim));std::copy(x.begin(),x.end(),h1.begin()+t*dim);}
        Floats dw=c2.bias;
        for(std::size_t o=0;o<dim;++o){for(std::size_t t=0;t<c2.k2;++t){dw[o]+=c2.weight[o*c2.k2+t]*h1[t*dim+o];}}
        auto vg=c2.in.Apply(dw,1);Floats mid(dim/2);
        for(std::size_t j=0;j<mid.size();++j){auto g=vg[mid.size()+j];mid[j]=vg[j]*(g*Sigmoid(g));}
        auto res=c2.out.Apply(mid,1);Floats y(h1.end()-dim,h1.end());
        for(std::size_t o=0;o<dim;++o){y[o]+=c2.gate*res[o];}return y;
    }
    Floats DecoderBeforeJoiner(const State& state)const{
        auto y=DecoderY(state.context);
        if(lstm){auto p=lstm->projection.Apply(state.h,1);for(std::size_t j=0;j<dim;++j){y[j]+=lstm->gate*p[j];}}
        return y;
    }
    Floats DecoderOut(const State& state)const{
        auto y=DecoderBeforeJoiner(state);
        if(!langDec.empty()){for(std::size_t j=0;j<dim;++j){y[j]+=langDec[j];}}
        return decProj.Apply(y,1);
    }
    State Begin()const{
        State state;state.context.assign(context,NoToken);state.context.back()=0;
        if(lstm){state.h.resize(lstm->hidden);state.c.resize(lstm->hidden);lstm->Step(Emb(0),state.h,state.c);}
        state.out=DecoderOut(state);return state;
    }
    void Advance(State& state,std::uint32_t id)const{
        state.context.erase(state.context.begin());state.context.push_back(id);
        if(lstm){lstm->Step(Emb(id),state.h,state.c);}state.out=DecoderOut(state);
    }
    std::vector<Token> Greedy(std::span<const float> enc,std::size_t frames,State& state,std::uint32_t frame0)const{
        if(!frames){return{};}
        auto ep=encProj.Apply(enc,frames);const auto jd=encProj.Outputs();Floats h(jd);std::vector<Token> result;
        auto logits=[&](std::size_t i){for(std::size_t j=0;j<jd;++j){h[j]=Tanh(ep[i*jd+j]+state.out[j]);}return joiner.Apply(h,1,Precision::Float);};
        if(duration){
            std::size_t i=state.skip;
            while(i<frames){
                const auto logit=logits(i),dur=duration->Apply(h,1);const auto best=Argmax(logit);std::size_t step;
                if(!best){step=Argmax(dur,1);state.run=0;}
                else{
                    step=Argmax(dur);result.push_back({ids[best],frame0+static_cast<std::uint32_t>(i),Logp(logit,best)});
                    Advance(state,ids[best]);state.run=step?0:state.run+1;if(state.run>=5){step=1;state.run=0;}
                }
                i+=step;
            }
            state.skip=i-frames;
        }else{
            for(std::size_t i=0;i<frames;++i){for(std::size_t j=0;j<3;++j){
                auto logit=logits(i);auto best=Argmax(logit);if(!best){break;}
                result.push_back({ids[best],frame0+static_cast<std::uint32_t>(i),Logp(logit,best)});Advance(state,ids[best]);
            }}
        }
        return result;
    }

    struct Hyp{State state;float logp=0;std::vector<Token> tokens;bool pending=false;std::uint16_t context=0;};
    static void Merge(std::vector<Hyp>& list,Hyp hyp){
        for(auto& candidate:list){
            if(candidate.tokens.size()!=hyp.tokens.size()){continue;}
            if(std::equal(candidate.tokens.begin(),candidate.tokens.end(),hyp.tokens.begin(),[](const Token& a,const Token& b){return a.id==b.id;})){
                const auto a=std::max(candidate.logp,hyp.logp),b=std::min(candidate.logp,hyp.logp);candidate.logp=a+std::log(1+Exp(b-a));return;
            }
        }
        list.push_back(std::move(hyp));
    }
    template<class T> static void InsertBest(std::vector<T>& list,T value,std::size_t beam){
        if(list.size()>=beam&&!(value.score>list.back().score)){return;}
        auto at=std::find_if(list.begin(),list.end(),[&](const auto& c){return value.score>c.score;});
        list.insert(at,std::move(value));if(list.size()>beam){list.pop_back();}
    }
    static Floats LogSoftmax(std::span<const float> x){
        const auto m=*std::max_element(x.begin(),x.end());float sum=0;for(auto v:x){sum+=Exp(v-m);}
        const auto lse=m+std::log(sum);Floats out;out.reserve(x.size());for(auto v:x){out.push_back(v-lse);}return out;
    }
    void AdvancePending(std::vector<Hyp>& hyps)const{
        // Scalar row-wise decoder. Upstream batches survivors for speed; state values use the same operations.
        for(auto& h:hyps){if(h.pending){Advance(h.state,h.tokens.back().id);h.pending=false;}}
    }
    Floats Joint(std::span<const float> ep,std::size_t frame,std::span<const Hyp> hyps)const{
        const auto jd=encProj.Outputs();Floats y(hyps.size()*jd);
        for(std::size_t i=0;i<hyps.size();++i){for(std::size_t j=0;j<jd;++j){y[i*jd+j]=Tanh(ep[frame*jd+j]+hyps[i].state.out[j]);}}return y;
    }
    static std::vector<Token> Best(const std::vector<Hyp>& hyps){
        const Hyp* best=nullptr;for(const auto& h:hyps){if(!best||h.logp>=best->logp){best=&h;}}
        return best?best->tokens:std::vector<Token>{};
    }
    std::vector<Token> BeamRnnt(std::span<const float> enc,std::size_t t,std::size_t beam,const ContextGraph* ctx)const{
        struct Candidate{float score;std::size_t hyp,index;float lp;};
        auto ep=encProj.Apply(enc,t);std::vector<Hyp> hyps{{Begin(),0,{},false}};
        for(std::size_t i=0;i<t;++i){
            const auto nh=hyps.size();auto h=Joint(ep,i,hyps),lg=joiner.Apply(h,nh,Precision::Float);const auto vn=lg.size()/nh;
            std::vector<Candidate> candidates;
            for(std::size_t hi=0;hi<nh;++hi){
                const auto logit=std::span<const float>(lg).subspan(hi*vn,vn);const auto m=*std::max_element(logit.begin(),logit.end());float sum=0;
                for(auto v:logit){sum+=Exp(v-m);}const auto lse=m+std::log(sum);
                for(std::size_t k=0;k<vn;++k){auto score=hyps[hi].logp+logit[k]-lse;if(ctx&&ids[k]){score+=ctx->Delta(hyps[hi].context,ids[k]);}InsertBest(candidates,{score,hi,k,logit[k]-lse},beam);}
            }
            std::vector<Hyp> next;
            for(auto c:candidates){auto hy=hyps[c.hyp];hy.logp=c.score;if(auto id=ids[c.index]){if(ctx){hy.context=ctx->Step(hy.context,id).first;}hy.tokens.push_back({id,static_cast<std::uint32_t>(i),c.lp});hy.pending=true;}Merge(next,std::move(hy));}
            AdvancePending(next);hyps=std::move(next);
        }
        if(ctx){for(auto& h:hyps){h.logp+=ctx->Finalize(h.context);}}return Best(hyps);
    }
    std::vector<Token> BeamTdt(std::span<const float> enc,std::size_t t,std::size_t beam,const ContextGraph* ctx)const{
        if(!t){return{};}
        struct Top{float score;std::size_t index;};
        struct Candidate{float score;std::size_t index,duration;};
        auto ep=encProj.Apply(enc,t);std::vector<std::vector<Hyp>> buckets(t);std::vector<Hyp> done;buckets[0].push_back({Begin(),0,{},false});
        for(std::size_t i=0;i<t;++i){
            auto cur=std::move(buckets[i]);buckets[i].clear();
            for(std::size_t round=0;round<=5;++round){
                if(cur.empty()){break;}
                const auto keep=std::min(beam,cur.size());
                for(std::size_t j=0;j<keep;++j){auto best=j;for(auto m=j+1;m<cur.size();++m){if(cur[m].logp>cur[best].logp){best=m;}}std::swap(cur[j],cur[best]);}
                cur.resize(keep);AdvancePending(cur);
                std::vector<Hyp> stay;auto h=Joint(ep,i,cur);auto lg=joiner.Apply(h,cur.size(),Precision::Float),ldall=duration->Apply(h,cur.size());
                const auto vn=lg.size()/cur.size(),dn=ldall.size()/cur.size();
                for(std::size_t hi=0;hi<cur.size();++hi){
                    const auto lt=LogSoftmax(std::span<const float>(lg).subspan(hi*vn,vn)),ld=LogSoftmax(std::span<const float>(ldall).subspan(hi*dn,dn));
                    std::vector<Top> top;for(std::size_t k=0;k<lt.size();++k){auto biased=lt[k];if(ctx&&ids[k]){biased+=ctx->Delta(cur[hi].context,ids[k]);}InsertBest(top,{biased,k},std::min(beam,lt.size()));}
                    std::vector<Candidate> candidates;for(auto p:top){for(std::size_t d=0;d<ld.size();++d){if(!ids[p.index]&&!d){continue;}
                        InsertBest(candidates,{cur[hi].logp+p.score+ld[d],p.index,d},beam);}}
                    for(auto c:candidates){auto nh=cur[hi];nh.logp=c.score;if(auto id=ids[c.index]){if(ctx){nh.context=ctx->Step(nh.context,id).first;}nh.tokens.push_back({id,static_cast<std::uint32_t>(i),lt[c.index]});nh.pending=true;}
                        if(!c.duration){Merge(stay,std::move(nh));}else if(i+c.duration>=t){Merge(done,std::move(nh));}else{Merge(buckets[i+c.duration],std::move(nh));}}
                }
                cur=std::move(stay);
            }
            for(auto& h:cur){if(h.pending){Advance(h.state,h.tokens.back().id);h.pending=false;}if(i+1>=t){Merge(done,std::move(h));}else{Merge(buckets[i+1],std::move(h));}}
        }
        if(ctx){for(auto& h:done){h.logp+=ctx->Finalize(h.context);}}return Best(done);
    }
    std::vector<Token> Search(std::span<const float> enc,std::size_t n,std::size_t beam,const ContextGraph* context=nullptr)const{
        if(!n){return{};}auto state=Begin();auto greedy=Greedy(enc,n,state,0);
        if(beam<=1){return greedy;}
        auto best=duration?BeamTdt(enc,n,beam,context):BeamRnnt(enc,n,beam,context);
        return best.size()*2<greedy.size()?greedy:best;
    }
    std::pair<Floats,std::size_t> EncodeAudio(std::span<const float> pcm)const{
        const auto frames=Fbank::NumFrames(pcm.size());if(frames<16){return{{},0};}
        Fbank fbank;auto feat=fbank.Frames(pcm,0,frames);return std::visit([&](const auto& e){return e.Encode(feat,frames,langEnc);},*encoder);
    }
    std::vector<Token> Full(std::span<const float> pcm,std::size_t beam=1,const ContextGraph* context=nullptr)const{auto [enc,n]=EncodeAudio(pcm);return Search(enc,n,beam,context);}
    std::optional<float> HeadOn(std::span<const float> enc,std::size_t n,std::vector<Token>* result=nullptr)const{
        if(!n){if(result){result->clear();}return std::nullopt;}
        auto state=Begin();auto tokens=Greedy(enc,n,state,0);if(result){*result=tokens;}
        if(!head){return std::nullopt;}
        auto clean=Begin();for(auto token:tokens){if(token.id!=12){Advance(clean,token.id);}}
        return head->Probability(enc,n,DecoderBeforeJoiner(clean));
    }
    std::optional<float> Eou(std::span<const float> pcm)const{
        if(!head){return std::nullopt;}auto [enc,n]=EncodeAudio(pcm);return HeadOn(enc,n);
    }

};
ZapRecognizer::ZapRecognizer(std::shared_ptr<Impl> impl):m_impl(std::move(impl)){}
ZapRecognizer::ZapRecognizer(ZapRecognizer&&) noexcept=default;
ZapRecognizer& ZapRecognizer::operator=(ZapRecognizer&&) noexcept=default;
ZapRecognizer::~ZapRecognizer()=default;
ZapRecognizer ZapRecognizer::Load(const std::filesystem::path& path,const std::string& requested){
    return LoadWeights(Tzf::ParseFile(path),requested);
}
ZapRecognizer ZapRecognizer::Parse(std::span<const std::uint8_t> bytes,const std::string& requested){return LoadWeights(Tzf::Parse(bytes),requested);}
std::vector<std::string> ZapRecognizer::ModelLanguages(Tzf& w){return Languages(w,w.Setting("n_langs",1,256)).first;}
void ZapRecognizer::SetExecutor(std::shared_ptr<Executor> exec){m_impl->executor=std::move(exec);}
std::uint32_t ZapRecognizer::ChunkMs()const noexcept{return static_cast<std::uint32_t>(m_impl->chunk*20);}
ZapRecognizer ZapRecognizer::LoadWeights(Tzf w,const std::string& requested){
    const auto n=w.Setting("n_langs",1,256);auto [codes,own]=Languages(w,n);const auto lang=SelectLanguage(codes,requested);
    const bool zap=(w.Config().contains("arch")&&w.Config().at("arch")==1)||(w.Text().contains("arch")&&w.Text().at("arch")=="zapformer");
    Encoder enc=zap?Encoder(ZapEncoder::Load(w)):Encoder(ZipEncoder::Load(w));
    auto le=w.Take("lang_embed.weight").Floats();const auto d0=InputDim(enc);
    if(le.size()<n*d0){throw std::runtime_error("Invalid encoder language vector");}

    auto emb=w.Take("decoder.embedding.weight");if(emb.dimensions.size()<2||!emb.dimensions[0]){throw std::runtime_error("Invalid embedding");}
    auto embeddings=emb.Floats();const auto dim=embeddings.size()/emb.dimensions[0];if(!dim||dim%4){throw std::runtime_error("Invalid embedding dimension");}
    const auto context=w.Setting("context",1,16),k2=w.Config().contains("dec_conv2_k")?w.Setting("dec_conv2_k",0,16):0;
    if(k2>context){throw std::runtime_error("Invalid decoder convolution context");}
    const auto k1=k2>1?context+1-k2:context;
    auto conv=w.Vector("decoder.conv.weight",dim*4*k1);std::optional<Conv2> conv2;
    if(k2>1){conv2=Conv2{k2,w.Vector("decoder.conv2_dw.weight",dim*k2),w.Vector("decoder.conv2_dw.bias",dim),
        LoadLinear(w,"decoder.conv2_in",true,dim,dim),LoadLinear(w,"decoder.conv2_out",false,dim/2,dim),w.Scalar("decoder.conv2_gate.g")};}
    Floats ld;if(w.Has("lang_dec.weight")){ld=w.Take("lang_dec.weight").Floats();if(ld.size()<n*dim){throw std::runtime_error("Invalid decoder language vector");}}
    auto encProj=LoadLinear(w,"joiner.encoder_proj",true,OutputDim(enc));const auto jd=encProj.Outputs();
    auto decProj=LoadLinear(w,"joiner.decoder_proj",true,dim,jd);
    const auto shared=w.Setting("shared",0,1<<16),size=w.Setting("lang_size",0,1<<16);
    auto jw=w.Take("joiner.output_linear.weight");if(jw.dimensions.empty()){throw std::runtime_error("Invalid joiner weights");}
    const auto vocab=jw.dimensions[0];
    if(shared+size==0||shared+n*size>vocab||vocab>emb.dimensions[0]||vocab>w.Pieces().size()){throw std::runtime_error("Invalid vocabulary");}
    auto jb=w.Vector("joiner.output_linear.bias",vocab);
    std::optional<Linear> duration;if(w.Has("joiner.duration_linear.weight")){duration=LoadLinear(w,"joiner.duration_linear",true,jd);if(duration->Outputs()<2){throw std::runtime_error("Invalid duration head");}}
    std::optional<Recurrent> recurrent;
    if(w.Has("decoder.lstm.weight_ih_l0")){
        auto bias=w.Take("decoder.lstm.bias_hh_l0").Floats();if(bias.empty()||bias.size()%4){throw std::runtime_error("Invalid LSTM");}
        auto other=w.Vector("decoder.lstm.bias_ih_l0",bias.size());for(std::size_t j=0;j<bias.size();++j){bias[j]+=other[j];}
        const auto hidden=bias.size()/4;
        recurrent=Recurrent{Named(w,"decoder.lstm.weight_ih_l0",dim,4*hidden,std::move(bias)),Named(w,"decoder.lstm.weight_hh_l0",hidden,4*hidden),
            Named(w,"decoder.lstm_proj.weight",hidden,dim),w.Scalar("decoder.lstm_gate_m.g"),hidden};
    }
    auto head=Head::Load(w,OutputDim(enc),dim);
    std::vector<LanguageVariant> variants;variants.reserve(n);
    for(std::size_t variant=0;variant<n;++variant){
    std::set<std::string> mine,theirs;for(auto& c:Chars(own[variant])){mine.insert(c);}
    for(auto& letters:own){for(auto& c:Chars(letters)){if(!mine.contains(c)){theirs.insert(c);}}}
    const bool firstAll=!w.Config().contains("first_block_all")||w.Config().at("first_block_all")!=0;
    std::vector<std::uint32_t> ids;const auto first=(firstAll||variant==0)?shared+size:shared;
    for(std::size_t i=0;i<first;++i){ids.push_back(static_cast<std::uint32_t>(i));}
    if(variant!=0){for(std::size_t i=shared+variant*size;i<shared+(variant+1)*size;++i){ids.push_back(static_cast<std::uint32_t>(i));}}
    if(!theirs.empty()){std::erase_if(ids,[&](auto id){for(const auto& c:Chars(w.Pieces()[id])){if(theirs.contains(c)){return true;}}return false;});}
    if(ids.empty()||ids.front()!=0){throw std::runtime_error("No blank output");}
    Floats selectedBias;for(auto id:ids){selectedBias.push_back(jb[id]);}
    TensorWeights selected;selected.dimensions={ids.size(),jd};
    if(auto q=std::get_if<QuantizedWeights>(&jw.data);q&&q->PerRow(jd)){
        QuantizedWeights rows{8,jd,jd,{},{}};
        for(auto id:ids){rows.scales.push_back(q->Scale(id,0));rows.codes.insert(rows.codes.end(),q->codes.begin()+id*jd,q->codes.begin()+(id+1)*jd);}
        selected.data=std::move(rows);
    }else{auto all=jw.Floats();if(all.size()!=vocab*jd){throw std::runtime_error("Invalid joiner weights");}Floats values;for(auto id:ids){values.insert(values.end(),all.begin()+id*jd,all.begin()+(id+1)*jd);}selected.data=std::move(values);}
    Linear joiner(std::move(selected),std::move(selectedBias));
    Text::Rules rules;rules.code=codes[variant];auto key="lang."+std::to_string(variant)+".";
    auto get=[&](const std::string& name){auto it=w.Text().find(key+name);return it==w.Text().end()?std::string():it->second;};
    if(auto stop=Text::Codepoints(get("full_stop"));!stop.empty()){rules.fullStop=stop.front().second;}
    if(auto quotes=Text::Codepoints(get("quotes"));quotes.size()>=2){rules.quotes=std::pair{quotes[0].second,quotes[1].second};}
    if(w.Config().contains(key+"syllables")&&w.Config().at(key+"syllables")!=0){rules.units=Text::Units::Khmer;}
    auto unit=get("units");if(unit=="char"){rules.units=Text::Units::Character;}else if(unit=="khmer"){rules.units=Text::Units::Khmer;}else if(unit=="word"){rules.units=Text::Units::Word;}
    else if(!unit.empty()){throw std::runtime_error("Unknown timed units");}
    if(w.Text().empty()&&rules.code=="km"){rules.fullStop=0x17d4;rules.quotes=std::pair{char32_t(0x201c),char32_t(0x201d)};rules.units=Text::Units::Khmer;}
    rules.ends=get("ends");rules.trim=get("trim");
        Floats langEnc(le.begin()+variant*d0,le.begin()+(variant+1)*d0),langDec;
        if(!ld.empty()){langDec.assign(ld.begin()+variant*dim,ld.begin()+(variant+1)*dim);}
        variants.push_back({std::move(langEnc),std::move(langDec),codes[variant],std::move(ids),std::move(joiner),std::move(rules)});
    }
    const auto prob=[&](const char* k,float def){auto i=w.Text().find(k);if(i==w.Text().end()){return def;}
        std::size_t end=0;auto v=std::stof(i->second,&end);if(end!=i->second.size()||!std::isfinite(v)||v<0||v>1){throw std::runtime_error("Invalid VAD threshold");}return v;};
    auto vadOn=prob("vad_on",0.5F),vadOff=prob("vad_off",0.35F);if(vadOff>vadOn){throw std::runtime_error("Invalid VAD hysteresis");}
    auto all=std::make_shared<std::vector<LanguageVariant>>(std::move(variants));const auto& selected=(*all)[lang];auto pieces=w.Pieces();
    return ZapRecognizer(std::make_shared<Impl>(Impl{std::make_shared<Encoder>(std::move(enc)),selected.enc,selected.dec,selected.code,std::move(pieces),
        std::make_shared<Floats>(std::move(embeddings)),std::make_shared<Floats>(std::move(conv)),dim,context,k1,w.Setting("chunk",1,512),w.Setting("left_context",0,1024),std::move(conv2),std::move(recurrent),std::move(encProj),std::move(decProj),selected.joiner,selected.ids,std::move(duration),std::move(head),selected.rules,vadOn,vadOff,{},all}));

}
ZapRecognizer ZapRecognizer::WithLanguage(const std::string& lang)const{std::vector<std::string> codes;for(auto& v:*m_impl->variants){codes.push_back(v.code);}const auto& v=(*m_impl->variants)[SelectLanguage(codes,lang)];auto copy=std::make_shared<Impl>(*m_impl);copy->langEnc=v.enc;copy->langDec=v.dec;copy->language=v.code;copy->ids=v.ids;copy->joiner=v.joiner;copy->rules=v.rules;return ZapRecognizer(std::move(copy));}
const std::string& ZapRecognizer::Language() const noexcept{return m_impl->language;}
std::optional<ContextGraph> ZapRecognizer::BuildContext(std::span<const ContextSource> sources,float score)const{return ContextGraph::FromSources(m_impl->pieces,m_impl->ids,sources,score);}
std::optional<ContextGraph> ZapRecognizer::BuildContextPhrases(std::span<const std::string> phrases,float score)const{return ContextGraph::FromPhrases(m_impl->pieces,m_impl->ids,phrases,score);}
std::optional<float> ZapRecognizer::EndOfTurn(std::span<const float> pcm)const{ParallelScope scope(m_impl->executor);return m_impl->Eou(pcm);}
std::vector<Token> ZapRecognizer::Recognize(std::span<const float> pcm,std::size_t beam,const ContextGraph* context)const{
    ParallelScope scope(m_impl->executor);return m_impl->Full(pcm,beam,context);
}
std::string ZapRecognizer::JoinPieces(std::span<const Token> tokens)const{
    std::string text;constexpr std::string_view marker="\xE2\x96\x81";
    for(const auto& tok:tokens){
        if(tok.id==12||tok.id>=m_impl->pieces.size()){continue;}
        auto piece=m_impl->pieces[tok.id];auto pos=piece.find(marker);
        while(pos!=std::string::npos){piece.replace(pos,marker.size()," ");pos=piece.find(marker,pos+1);}
        text+=piece;
    }
    if(!text.empty()&&text.front()==' '){text.erase(text.begin());}return text;
}
struct ZapStream::Impl{
    std::shared_ptr<ZapRecognizer::Impl> model;
    Fbank fbank;
    Floats audio,features,zapFeatures;std::optional<ZipEncoderState> zipState;
    std::size_t audio0=0,feat0=0,nfeat=0,chunks=0;
    ZapRecognizer::Impl::State state;
    bool finished=false;
    explicit Impl(std::shared_ptr<ZapRecognizer::Impl> m):model(std::move(m)),state(model->Begin()){if(auto zip=std::get_if<ZipEncoder>(model->encoder.get())){zipState=zip->Start();}}
    std::size_t Window()const noexcept{return 2*model->chunk+13;}
    std::vector<Token> Chunk(std::span<const float> feat){
        if(auto zip=std::get_if<ZipEncoder>(model->encoder.get())){
            auto [enc,frames]=zip->EncodeChunk(*zipState,feat,model->langEnc);
            return model->Greedy(enc,frames,state,static_cast<std::uint32_t>(chunks*model->chunk/2));
        }
        const auto& zap=std::get<ZapEncoder>(*model->encoder);
        const auto win=Window(),step=2*model->chunk,maxF=2*(model->left+model->chunk)+13;
        if(zapFeatures.empty()){zapFeatures.assign(feat.begin(),feat.end());}
        else{
            zapFeatures.insert(zapFeatures.end(),feat.begin()+(win-step)*Fbank::Bins,feat.end());
            const auto cur=zapFeatures.size()/Fbank::Bins;
            if(cur>maxF){zapFeatures.erase(zapFeatures.begin(),zapFeatures.begin()+(cur-maxF)*Fbank::Bins);}
        }
        auto [enc,frames]=zap.Encode(zapFeatures,zapFeatures.size()/Fbank::Bins,model->langEnc,model->chunk,model->left);
        const auto outStep=std::max<std::size_t>(1,model->chunk/2),take=std::min(outStep,frames);
        if(!take){return{};}
        const auto end=std::max(take,frames>=2?frames-2:0),start=end-take,d=zap.OutputDimension();
        return model->Greedy(std::span<const float>(enc).subspan(start*d,take*d),take,state,static_cast<std::uint32_t>(chunks*outStep));
    }
    std::vector<Token> Push(std::span<const float> pcm){
        audio.insert(audio.end(),pcm.begin(),pcm.end());
        const auto n=audio0+audio.size(),ready=finished?Fbank::NumFrames(n):Fbank::NumReady(n);
        if(ready>nfeat){auto f=fbank.Frames(audio,nfeat,ready,audio0);features.insert(features.end(),f.begin(),f.end());nfeat=ready;}
        std::vector<Token> out;
        const auto win=Window(),step=2*model->chunk;
        while(chunks*step+win<=nfeat){
            auto s=chunks*step-feat0;auto tokens=Chunk(std::span<const float>(features).subspan(s*Fbank::Bins,win*Fbank::Bins));
            out.insert(out.end(),tokens.begin(),tokens.end());++chunks;
        }
        const auto f0=chunks*step;
        if(f0>feat0){features.erase(features.begin(),features.begin()+(f0-feat0)*Fbank::Bins);feat0=f0;}
        const auto a0=std::max(audio0,nfeat*160>=120?nfeat*160-120:0);
        if(nfeat&&a0>audio0){audio.erase(audio.begin(),audio.begin()+a0-audio0);audio0=a0;}
        return out;
    }
};
ZapStream::ZapStream(std::unique_ptr<Impl> impl):m_impl(std::move(impl)){}
ZapStream::ZapStream(ZapStream&&) noexcept=default;
ZapStream& ZapStream::operator=(ZapStream&&) noexcept=default;
ZapStream::~ZapStream()=default;
ZapStream ZapRecognizer::StartStream()const{return ZapStream(std::make_unique<ZapStream::Impl>(m_impl));}
std::vector<Token> ZapStream::Push(std::span<const float> pcm){
    ParallelScope scope(m_impl->model->executor);
    if(m_impl->finished){throw std::logic_error("Cannot push after stream finish");}
    return m_impl->Push(pcm);
}
std::vector<Token> ZapStream::Finish(){
    ParallelScope scope(m_impl->model->executor);
    if(m_impl->finished){return{};}
    Floats padding(std::max<std::size_t>(m_impl->Window()*160,16000));
    auto out=m_impl->Push(padding);m_impl->finished=true;auto tail=m_impl->Push({});
    out.insert(out.end(),tail.begin(),tail.end());return out;
}
std::size_t ZapStream::BufferedSamples()const noexcept{return m_impl->audio.size();}
std::size_t ZapStream::BufferedFeatureFrames()const noexcept{return (m_impl->features.size()+m_impl->zapFeatures.size())/Fbank::Bins;}

struct FileTranscription::Impl {
    static constexpr std::size_t FR=640,LONG=75,LEAD=25,MAXCTX=100,CAP=500,PAD=6;
    std::shared_ptr<ZapRecognizer::Impl> model;
    SpeechTimeline timeline;
    Floats audio;std::vector<std::uint8_t> flags;
    std::size_t base=0,totalSamples=0,open0=0,ctx=0,eouTriedTo=0,beam=1;
    bool eof=false,ended=true;double lastEnd=0;std::optional<ContextGraph> graph;
    std::shared_ptr<const TinyPar> para;ParaState paraState;std::deque<std::vector<Text::Word>> paraPending;bool paraEof=false;
    Impl(std::shared_ptr<ZapRecognizer::Impl> m,Vad vad,std::size_t width):model(std::move(m)),timeline(std::move(vad),model->vadOn,model->vadOff),beam(std::max<std::size_t>(1,width)){}
    std::size_t TotalFrames()const noexcept{return base+audio.size()/FR;}
    std::span<const float> Audio(std::size_t a,std::size_t b)const{
        const auto start=std::min(audio.size(),(a>base?a-base:0)*FR),end=std::min(audio.size(),(b>base?b-base:0)*FR);
        return std::span<const float>(audio).subspan(std::min(start,end),end-std::min(start,end));
    }
    std::span<const std::uint8_t> Flags(std::size_t a,std::size_t b)const{
        const auto start=std::min(flags.size(),a>base?a-base:0),end=std::min(flags.size(),b>base?b-base:0);
        return std::span<const std::uint8_t>(flags).subspan(std::min(start,end),end-std::min(start,end));
    }
    bool Voiced(std::size_t i)const noexcept{return i>=base&&i-base<flags.size()&&flags[i-base]!=0;}
    void Drain(){
        const auto context=std::max(ctx,MAXCTX),keep=open0>context?open0-context:0;
        if(keep>base){auto drop=std::min({keep-base,flags.size(),audio.size()/FR});
            audio.erase(audio.begin(),audio.begin()+drop*FR);flags.erase(flags.begin(),flags.begin()+drop);base+=drop;}
    }
    void Push(std::span<const float> pcm){
        if(eof||pcm.empty()){return;}
        audio.insert(audio.end(),pcm.begin(),pcm.end());totalSamples+=pcm.size();auto next=timeline.Push(pcm);flags.insert(flags.end(),next.begin(),next.end());
    }
    void Finish(){
        if(eof){return;}eof=true;const auto rem=audio.size()%FR;if(rem){audio.resize(audio.size()+FR-rem);}
        auto next=timeline.Finish();flags.insert(flags.end(),next.begin(),next.end());
    }
    std::vector<Text::Word> Output(std::vector<Text::TimedPiece> words){
        words=Text::Split(std::move(words),model->rules.units);
        auto sp=Text::Spans(words,lastEnd,[&](std::int64_t f)->std::optional<bool>{
            if(f<0||static_cast<std::size_t>(f)<base||static_cast<std::size_t>(f)-base>=flags.size()){return std::nullopt;}
            return flags[static_cast<std::size_t>(f)-base]!=0;
        });
        if(!sp.empty()){lastEnd=sp.back().second;}
        std::vector<Text::Word> out;
        for(std::size_t i=0;i<words.size();++i){out.push_back({Text::ShowQuotes(words[i].text,model->rules),sp[i].first,sp[i].second,words[i].join});}
        return out;
    }
    std::optional<std::vector<Text::Word>> NextRaw(){
        const auto n=TotalFrames();const bool hasHead=model->head.has_value();
        for(;;){
            auto first=open0;while(first<n&&!Voiced(first)){++first;}
            if(first==n){
                if(eof){open0=n;}
                else if(ctx==0){open0=std::max(open0,n>LEAD?n-LEAD:0);eouTriedTo=0;Drain();}
                return std::nullopt;
            }
            const auto capEnd=first+CAP;std::size_t b=first,quiet=0;bool eou=false;
            struct Pre{std::vector<std::int64_t> map;Floats enc;std::size_t frames;};
            std::optional<Pre> pre;std::optional<double> heard;
            while(b<n&&b<capEnd&&quiet<LONG){
                quiet=Voiced(b)?0:quiet+1;++b;
                if(quiet==PAD&&hasHead){
                    if(!eof&&b+PAD+LEAD>n){return std::nullopt;}
                    auto look=Flags(b,std::min(b+PAD,n));
                    if(b>eouTriedTo&&std::none_of(look.begin(),look.end(),[](auto v){return v!=0;})){
                        eouTriedTo=b;std::optional<float> p;
                        if(ctx==0){
                            auto compressed=CompressSpeech(Audio(open0,b),Flags(open0,b),static_cast<std::int64_t>(open0));
                            compressed.audio.resize(compressed.frameMap.size()*FR);
                            auto [enc,te]=model->EncodeAudio(compressed.audio);
                            p=model->HeadOn(enc,te);
                            if(p&&*p>0.5F){pre=Pre{std::move(compressed.frameMap),std::move(enc),te};heard=b*0.04;}
                        }else{p=model->Eou(Audio(std::max(open0,b>750?b-750:0),b));}
                        if(p&&*p>0.5F){b=std::min(b+PAD,n);eou=true;break;}
                    }
                }
            }
            const bool end=eou||quiet>=LONG;
            if(!eof&&((!end&&b<capEnd)||b+LEAD>n)){return std::nullopt;}
            const bool full=!end&&b>=capEnd&&(b<n||!eof),last=!end&&eof&&b>=n;
            std::vector<Token> tk;std::vector<std::int64_t> map;
            if(pre){tk=model->Search(pre->enc,pre->frames,beam,graph?&*graph:nullptr);map=std::move(pre->map);}
            else{
                const auto a=std::max(base,open0>ctx?open0-ctx:0);
                auto x=CompressSpeech(Audio(a,b),Flags(a,b),static_cast<std::int64_t>(a));
                tk=model->Full(x.audio,beam,graph?&*graph:nullptr);map=std::move(x.frameMap);
            }
            if(map.empty()){tk.clear();}else{for(auto& t:tk){t.frame=static_cast<std::uint32_t>(map[std::min<std::size_t>(t.frame,map.size()-1)]);}}
            auto ws=Text::Since(Text::Words(model->pieces,tk),open0*0.04-0.02);
            if(heard&&!ws.empty()){Text::HeardUntil(ws.back(),*heard);}
            std::size_t keep=ws.size(),next=b,nextCtx=0;
            if(!full||ws.size()<2){
                if(end&&!ws.empty()&&!Text::IsEnd(ws.back().text,model->rules)){ws.back().text=Text::AppendFullStop(ws.back().text,model->rules);}
                else if(last&&!ws.empty()&&Text::OpenEnd(ws.back().text,model->rules)){
                    auto span=Audio(std::max(open0,b>750?b-750:0),b);Floats turn(span.begin(),span.end());
                    turn.resize(turn.size()+(PAD-std::min(quiet,PAD))*FR);
                    if(auto p=model->Eou(turn)){ws.back().text=Text::Close(ws.back().text,*p>0.5F,model->rules);}
                }
            }else{
                std::optional<std::size_t> cut;for(std::size_t j=ws.size()-1;j>0;){--j;if(Text::IsEnd(ws[j].text,model->rules)){cut=j;break;}}
                if(cut){nextCtx=LEAD;}else{
                    double gap=0;for(std::size_t j=0;j+1<ws.size();++j){const auto d=ws[j+1].start-ws[j].end;if(d>gap){gap=d;cut=j;}}
                    if(!cut){cut=ws.size()-2;}nextCtx=MAXCTX;
                }
                keep=*cut+1;next=static_cast<std::size_t>((ws[*cut].end+ws[*cut+1].start)/2/0.04+0.5);
            }
            next=std::max(next,open0+1);ws.resize(keep);
            if(ws.empty()){open0=next;ctx=nextCtx;eouTriedTo=0;Drain();continue;}
            const bool nowEnded=Text::IsEnd(ws.back().text,model->rules);
            if(ended){ws.front().text=Text::Cap(ws.front().text);}
            auto out=Output(Text::BalanceQuotes(std::move(ws)));
            open0=next;ctx=nextCtx;eouTriedTo=0;Drain();ended=nowEnded;return out;
        }
    }
    std::optional<std::vector<Text::Word>> Next(){
        if(!para){return NextRaw();}
        if(paraPending.empty()&&!paraEof){if(auto words=NextRaw()){paraPending.push_back(std::move(*words));}else if(eof){paraEof=true;}else{return std::nullopt;}}
        const bool ready=!paraPending.empty()&&!paraState.ReadsLookahead(paraPending.front());
        while(!ready&&!paraEof&&paraPending.size()<5){if(auto words=NextRaw()){paraPending.push_back(std::move(*words));}else if(eof){paraEof=true;}else{return std::nullopt;}}
        if(paraPending.empty()){return std::nullopt;}auto cur=std::move(paraPending.front());paraPending.pop_front();
        std::vector<Text::Word> la;for(auto& words:paraPending){la.insert(la.end(),words.begin(),words.end());}
        return paraState.FormatPiece(*para,std::move(cur),ParaState::SplitTexts(la),model->language);
    }
};
FileTranscription::FileTranscription(std::unique_ptr<Impl> impl):m_impl(std::move(impl)){}
FileTranscription::FileTranscription(FileTranscription&&)noexcept=default;
FileTranscription& FileTranscription::operator=(FileTranscription&&)noexcept=default;
FileTranscription::~FileTranscription()=default;
FileTranscription ZapRecognizer::StartFile(std::span<const std::uint8_t> vadModel,std::size_t beam)const{return FileTranscription(std::make_unique<FileTranscription::Impl>(m_impl,Vad::FromOnnx(vadModel),beam));}
void FileTranscription::Push(std::span<const float> pcm){m_impl->Push(pcm);}
void FileTranscription::Finish(){m_impl->Finish();}
void FileTranscription::SetExecutor(std::shared_ptr<Executor> exec){m_impl->model->executor=std::move(exec);}
void FileTranscription::SetParagraph(std::shared_ptr<const TinyPar> para){m_impl->para=std::move(para);}
void FileTranscription::SetContext(std::span<const ContextSource> sources,float score){m_impl->graph=ContextGraph::FromSources(m_impl->model->pieces,m_impl->model->ids,sources,score);}
void FileTranscription::SetContextPhrases(std::span<const std::string> phrases,float score){m_impl->graph=ContextGraph::FromPhrases(m_impl->model->pieces,m_impl->model->ids,phrases,score);}
std::optional<std::vector<Text::Word>> FileTranscription::Next(){ParallelScope scope(m_impl->model->executor);return m_impl->Next();}
float FileTranscription::Position()const noexcept{return static_cast<float>(m_impl->open0)*0.04F;}
float FileTranscription::Duration()const noexcept{return static_cast<float>((m_impl->totalSamples+639)/640)*0.04F;}
std::size_t FileTranscription::BufferedSamples()const noexcept{return m_impl->audio.size();}

struct LiveSession::Impl{
    static constexpr std::int64_t SR=16000,FR=640,CTX=4*SR,PAUSE=8,PAD=6,REFRESH=5120,CAP=20*SR;
    std::shared_ptr<ZapRecognizer::Impl> model;
    SessionOptions options;std::chrono::steady_clock::time_point start=std::chrono::steady_clock::now();
    ZapStream stream;SpeechTimeline timeline;
    std::vector<Token> stoks;Floats pending,aud;std::vector<std::uint8_t> vf;
    double lastEnd=0;
    std::int64_t aud0=0,pos=0,open0=0,fullAt=0,quiet=0,turn0=0,ctxLen=0,decLen=0,streamAud=0;
    std::vector<Text::TimedPiece> open,sure;
    std::size_t heard=0,ntok=0;
    bool fullDirty=false,spoke=false,eou=false,ended=true,finished=false,unfinished=false,skipStream=false;
    double gap=0,streamSecs=0;
    std::string lastShown;
    std::vector<SessionEvent> events;
    std::vector<std::pair<double,std::string>> openEnds,prevEnds,lastFrozen;
    std::optional<ContextGraph> graph;
    std::shared_ptr<const TinyPar> para;std::vector<std::vector<Text::Word>> committed;
    Impl(std::shared_ptr<ZapRecognizer::Impl> m,Vad vad,const SessionOptions& opt)
        :model(std::move(m)),options(opt),stream(ZapRecognizer(model).StartStream()),timeline(std::move(vad),model->vadOn,model->vadOff){}
    double Now()const{if(options.clock){return options.clock();}return std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();}
    std::pair<std::span<const float>,std::span<const std::uint8_t>> Frames(std::int64_t a,std::int64_t b)const{
        const auto f0=aud0/FR,na=static_cast<std::int64_t>(aud.size()/FR);const auto nv=vf.size();
        const auto i=static_cast<std::size_t>(std::clamp(a-f0,std::int64_t{},na)),j=static_cast<std::size_t>(std::clamp(b-f0,static_cast<std::int64_t>(i),na));
        return{std::span<const float>(aud).subspan(i*FR,(j-i)*FR),std::span<const std::uint8_t>(vf).subspan(std::min(i,nv),std::min(j,nv)-std::min(i,nv))};
    }
    std::span<const float> Audio(std::int64_t a,std::int64_t b)const{
        auto lo=std::clamp(a-aud0,std::int64_t{},static_cast<std::int64_t>(aud.size())),hi=std::clamp(b-aud0,lo,static_cast<std::int64_t>(aud.size()));
        return std::span<const float>(aud).subspan(static_cast<std::size_t>(lo),static_cast<std::size_t>(hi-lo));
    }
    std::vector<Text::TimedPiece> StreamWords()const{return Text::Words(model->pieces,stoks);}
    std::vector<Text::Word> Out(std::vector<Text::TimedPiece> words,double from)const{
        words=Text::Split(std::move(words),model->rules.units);const auto f0=aud0/FR;
        auto spans=Text::Spans(words,from,[&](auto frame)->std::optional<bool>{
            const auto j=frame-f0;if(j<0||static_cast<std::size_t>(j)>=vf.size()){return std::nullopt;}return vf[static_cast<std::size_t>(j)]!=0;});
        std::vector<Text::Word> result;for(std::size_t i=0;i<words.size();++i){result.push_back({Text::ShowQuotes(words[i].text,model->rules),spans[i].first,spans[i].second,words[i].join});}
        return result;
    }
    std::vector<Text::Word> CapFirst(std::vector<Text::TimedPiece> ws)const{
        if(!ws.empty()&&ended){ws.front().text=Text::Cap(ws.front().text);}return Out(std::move(ws),lastEnd);
    }
    void Trim(){
        const auto keep=std::max<std::int64_t>(0,open0-CTX);
        auto k=static_cast<std::size_t>(std::max<std::int64_t>(0,(keep-aud0)/FR));k=std::min(k,aud.size()/FR);
        aud.erase(aud.begin(),aud.begin()+k*FR);vf.erase(vf.begin(),vf.begin()+std::min(k,vf.size()));aud0+=k*FR;
        auto first=std::find_if(stoks.begin(),stoks.end(),[&](auto t){return static_cast<std::int64_t>(t.frame)*FR>=keep;});
        if(first!=stoks.end()){
            for(auto j=static_cast<std::size_t>(first-stoks.begin());j>0;--j){
                const auto id=stoks[j].id;if(id<model->pieces.size()&&model->pieces[id].starts_with(Text::Utf8(0x2581))){
                    stoks.erase(stoks.begin(),stoks.begin()+j);ntok=ntok>j?ntok-j:0;break;
                }
            }
        }
    }
    void Display(){
        const auto o0=open0/static_cast<double>(SR),after=open.empty()?o0:open.back().end+0.04;
        auto tw=StreamWords();std::erase_if(tw,[&](const auto& w){return w.start<after||w.start<o0;});
        std::optional<double> lw;std::vector<std::string> last;
        if(!open.empty()){lw=open.back().end;for(std::size_t j=open.size()>3?open.size()-3:0;j<open.size();++j){last.push_back(Text::Norm(open[j].text));}}
        else if(!lastFrozen.empty()){lw=lastFrozen.back().first;for(const auto& p:lastFrozen){last.push_back(p.second);}}
        if(lw){
            std::size_t k=0,j=0;
            while(k<tw.size()&&tw[k].start<*lw+0.8){
                auto nt=Text::Norm(tw[k].text);auto found=std::find_if(last.begin()+std::min(j,last.size()),last.end(),[&](const auto& w){
                    return w==nt||(!w.empty()&&Text::Codepoints(nt).size()>=2&&(w.starts_with(nt)||nt.starts_with(w)));});
                if(found==last.end()){break;}j=static_cast<std::size_t>(found-last.begin())+1;++k;
            }
            tw.erase(tw.begin(),tw.begin()+k);
        }
        auto shown=CapFirst(open);const auto from=shown.empty()?lastEnd:shown.back().end;auto tail=Out(tw,from);
        if(open.empty()&&ended){
            for(auto& word:tail){auto cp=Text::Codepoints(word.text);if(std::any_of(cp.begin(),cp.end(),[](auto p){return Text::IsAlphanumeric(p.second);})){word.text=Text::Cap(word.text);break;}}
        }
        if(unfinished){
            Text::Word* w=tail.empty()?(shown.empty()?nullptr:&shown.back()):&tail.back();
            if(w&&Text::OpenEnd(w->text,model->rules)){w->text=Text::Close(w->text,false,model->rules);}
        }
        std::string key;for(auto& w:shown){key+=w.text;key+=' ';}key.push_back('\0');key+=' ';for(auto& w:tail){key+=w.text;key+=' ';}
        if(key!=lastShown){lastShown=std::move(key);SessionEvent event{SessionEventType::Partial};event.open=std::move(shown);event.tail=std::move(tail);events.push_back(std::move(event));}
    }
    void Freeze(std::size_t n,std::int64_t cut,std::int64_t context){
        if(!n){return;}std::vector<Text::TimedPiece> ws(open.begin(),open.begin()+n);if(ended){ws.front().text=Text::Cap(ws.front().text);}
        ws=Text::BalanceQuotes(std::move(ws));auto words=Out(std::move(ws),lastEnd);if(!words.empty()){lastEnd=words.back().end;}
        if(para){committed.push_back(words);}
        SessionEvent event{SessionEventType::Commit};event.words=std::move(words);events.push_back(std::move(event));
        ended=Text::IsEnd(open[n-1].text,model->rules);lastFrozen.clear();
        for(std::size_t j=n>3?n-3:0;j<n;++j){lastFrozen.emplace_back(open[j].end,Text::Norm(open[j].text));}
        const auto b=static_cast<std::int64_t>(std::round(cut/static_cast<double>(FR)))*FR;
        open.erase(open.begin(),open.begin()+n);open0=b;ctxLen=context;Trim();
    }
    void Commit(bool all){
        const auto n=open.size();if(all){Freeze(n,pos,0);return;}
        auto at=[&](std::size_t j){return static_cast<std::int64_t>(std::round((open[j].end+open[j+1].start)/2*SR));};
        const bool past=decLen>CAP;std::optional<std::size_t> sentence;
        if(n>1){for(std::size_t j=n-1;j>0;){--j;if(!Text::IsEnd(open[j].text,model->rules)){continue;}
            bool sureEnd=fullAt/static_cast<double>(SR)-open[j].end>=1.5&&std::any_of(prevEnds.begin(),prevEnds.end(),[&](const auto& e){return std::abs(e.first-open[j].end)<0.12&&e.second==Text::Norm(open[j].text);});
            if(sureEnd){sentence=j;break;}if(!past){break;}
        }}
        if(sentence){Freeze(*sentence+1,at(*sentence),SR);return;}
        if(past&&n>1){std::optional<std::size_t> best;double g=0;for(std::size_t j=0;j+1<n;++j){const auto d=open[j+1].start-open[j].end;if(d>g){g=d;best=j;}}
            if(best){Freeze(*best+1,at(*best),CTX);}}
        if(past&&!n){open0=pos-FR;ctxLen=0;Trim();}
    }
    void Redecode(bool finalPass){
        const auto a=std::max(aud0,open0-ctxLen)/FR,b=pos/FR;if(b*FR-open0<SR/5){return;}
        auto [frames,flags]=Frames(a,b);auto compressed=CompressSpeech(frames,flags,a);decLen=static_cast<std::int64_t>(compressed.frameMap.size())*FR;
        if(compressed.frameMap.empty()){return;}const auto t0=Now();
        auto tk=model->Full(compressed.audio,options.lowCpu&&!finalPass?1:options.beam,graph?&*graph:nullptr);
                const auto secs=Now()-t0;if(!skipStream&&compressed.audio.size()>=SR&&secs/(static_cast<double>(compressed.audio.size())/SR)>0.45){skipStream=true;stoks.clear();}
        const double mult=skipStream?1.5:options.lowCpu?3.0:2.0;gap=mult*secs*SR;
        for(auto& t:tk){t.frame=static_cast<std::uint32_t>(compressed.frameMap[std::min<std::size_t>(t.frame,compressed.frameMap.size()-1)]);}
        auto all=Text::Words(model->pieces,tk),prev=std::move(open);open.clear();const auto o0=open0/static_cast<double>(SR)-0.02;
        for(auto& w:all){
            const bool keep=w.start>=o0||(w.start>=o0-0.25&&std::none_of(lastFrozen.begin(),lastFrozen.end(),[&](const auto& f){return f.second==Text::Norm(w.text);}));
            if(keep){open.push_back(std::move(w));}else{auto x=Text::Since({std::move(w)},o0);open.insert(open.end(),std::make_move_iterator(x.begin()),std::make_move_iterator(x.end()));}
        }
        const bool wrote=!open.empty();
        auto near=[](const Text::TimedPiece& w,std::span<const Text::TimedPiece> other){return std::any_of(other.begin(),other.end(),[&](const auto& o){return std::abs(o.end-w.end)<0.5&&Text::Norm(o.text)==Text::Norm(w.text);});};
        if(open.size()<prev.size()){
            const auto t1=open.empty()?std::numeric_limits<double>::infinity():open.front().start-0.1;std::vector<Text::TimedPiece> keep;
            for(auto& w:prev){if(w.end<t1&&(near(w,sure)||(open.empty()&&heard>=10))){keep.push_back(w);}}
            keep.insert(keep.end(),open.begin(),open.end());open=std::move(keep);
        }
        if(wrote){auto vf2=Frames(a,b).second;heard=static_cast<std::size_t>(std::count(vf2.begin(),vf2.end(),1));}
        sure.clear();for(auto& w:open){if(near(w,prev)){sure.push_back(w);}}
        prevEnds=std::move(openEnds);openEnds.clear();
        for(auto& w:open){if(Text::IsEnd(w.text,model->rules)){openEnds.emplace_back(w.end,Text::Norm(w.text));}}
        fullAt=b*FR;fullDirty=false;ntok=stoks.size();Commit(false);
    }
    void EndSentence(){
        const auto p0=pos-quiet*FR;if(fullDirty||fullAt<pos-FR){Redecode(true);}
        const auto o0=open0/static_cast<double>(SR),after=open.empty()?o0:open.back().end+0.04,lim=p0/static_cast<double>(SR)+0.5;
        for(auto& w:StreamWords()){if(w.start>=after&&w.start>=o0&&w.start<lim){open.push_back(std::move(w));}}
        spoke=false;unfinished=false;turn0=pos;
        if(open.empty()){open0=pos-FR;ctxLen=0;Trim();return;}
        if(!Text::IsEnd(open.back().text,model->rules)){open.back().text=Text::AppendFullStop(open.back().text,model->rules);}Freeze(open.size(),pos-FR,0);
    }
    void EouEvent(float p){SessionEvent e{SessionEventType::Eou};e.at=static_cast<float>(pos)/SR;e.probability=p;events.push_back(std::move(e));}
    void CloseLast(){
        if(open.empty()||!Text::OpenEnd(open.back().text,model->rules)){return;}
        const auto win=options.lowCpu?10*SR:30*SR,from=std::max({aud0,turn0,pos-win});auto a=Audio(from,pos);Floats turn(a.begin(),a.end());turn.resize(turn.size()+static_cast<std::size_t>(PAD-std::min(PAD,quiet))*FR);
        if(auto p=model->Eou(turn)){EouEvent(*p);if(!open.empty()){open.back().text=Text::Close(open.back().text,*p>0.5F,model->rules);}}
    }
    void Frame(std::span<const float> fr){
        Floats f(FR);std::copy(fr.begin(),fr.end(),f.begin());aud.insert(aud.end(),f.begin(),f.end());pos+=FR;
        if(!skipStream){
            const auto t0=Now();auto tokens=stream.Push(fr);stoks.insert(stoks.end(),tokens.begin(),tokens.end());streamSecs+=Now()-t0;streamAud+=FR;
            if(streamAud>=SR&&streamSecs/(streamAud/static_cast<double>(SR))>0.55){skipStream=true;stoks.clear();}
        }
        const auto flags=timeline.Push(f);const bool voiced=!flags.empty()&&flags.back();
        if(voiced){spoke=true;eou=false;unfinished=false;}
        else if(spoke){
            const auto q=quiet+1;quiet=q;const bool head=model->head.has_value();const auto win=options.lowCpu?10*SR:30*SR;
            if(head&&!options.lowCpu&&q==6){
                auto from=std::max({aud0,turn0,pos-win});if(auto p=model->Eou(Audio(from,pos))){EouEvent(*p);if(*p>0.5F){eou=true;}else{unfinished=true;}}
            }else if(head&&q==12){
                bool end=eou;if(!end){const auto from=std::max({aud0,turn0,pos-win});const auto t0=Now();auto x=Audio(from,pos);
                    if(auto p=model->Eou(x)){if(options.lowCpu){gap+=3*(Now()-t0)*SR;}EouEvent(*p);end=*p>0.5F;unfinished=!end;}}
                eou=false;if(end){EndSentence();}
            }else if(q==(head?75:40)){EndSentence();}
            quiet=q-1;
        }
        quiet=voiced?0:quiet+1;vf.push_back(voiced?1:0);
        if(voiced||stoks.size()>ntok){fullDirty=true;}
        const auto refresh=options.lowCpu?REFRESH*2:REFRESH;
        const bool onset=voiced&&std::any_of(vf.end()-std::min<std::size_t>(5,vf.size()),vf.end(),[](auto v){return !v;});
        const auto since=pos-fullAt;const bool overdue=pos-open0>=CAP&&since>=CAP/4;
        if(fullDirty&&!onset&&(overdue||static_cast<double>(since)>=gap)&&(quiet>=PAUSE||since>=refresh)){Redecode(false);}
        Display();
    }
    std::vector<SessionEvent> Push(std::span<const float> pcm){
        if(finished){return{};}pending.insert(pending.end(),pcm.begin(),pcm.end());const auto n=pending.size()/FR*FR;
        for(std::size_t i=0;i<n;i+=FR){Frame(std::span<const float>(pending).subspan(i,FR));}
        pending.erase(pending.begin(),pending.begin()+n);return std::exchange(events,{});
    }
    std::vector<SessionEvent> Finish(){
        if(finished){return{};}if(!pending.empty()){Frame(pending);pending.clear();}finished=true;
        if(!skipStream){stream.Finish();}Redecode(true);CloseLast();Commit(true);stoks.clear();Display();
        if(para){std::size_t total=0;for(auto& p:committed){for(auto& t:ParaState::SplitTexts(p)){total+=Text::Codepoints(t).size();}}if(committed.size()>=2&&total>=300){SessionEvent ev{SessionEventType::Replace};ev.words=para->FormatAll(std::move(committed),model->language);events.push_back(std::move(ev));}}
        return std::exchange(events,{});
    }
};
LiveSession::LiveSession(std::unique_ptr<Impl> impl):m_impl(std::move(impl)){}
LiveSession::LiveSession(LiveSession&&)noexcept=default;
LiveSession& LiveSession::operator=(LiveSession&&)noexcept=default;
LiveSession::~LiveSession()=default;
LiveSession ZapRecognizer::StartSession(std::span<const std::uint8_t> vadModel,const SessionOptions& options)const{return LiveSession(std::make_unique<LiveSession::Impl>(m_impl,Vad::FromOnnx(vadModel),options));}
std::vector<SessionEvent> LiveSession::Push(std::span<const float> pcm){ParallelScope scope(m_impl->model->executor);return m_impl->Push(pcm);}
std::vector<SessionEvent> LiveSession::Finish(){ParallelScope scope(m_impl->model->executor);return m_impl->Finish();}
void LiveSession::SetExecutor(std::shared_ptr<Executor> exec){m_impl->model->executor=std::move(exec);}
void LiveSession::SetParagraph(std::shared_ptr<const TinyPar> para){m_impl->para=std::move(para);}
void LiveSession::SetContext(std::span<const ContextSource> sources,float score){m_impl->graph=ContextGraph::FromSources(m_impl->model->pieces,m_impl->model->ids,sources,score);}
void LiveSession::SetContextPhrases(std::span<const std::string> phrases,float score){m_impl->graph=ContextGraph::FromPhrases(m_impl->model->pieces,m_impl->model->ids,phrases,score);}
std::size_t LiveSession::BufferedSamples()const noexcept{return m_impl->aud.size()+m_impl->pending.size();}

}
