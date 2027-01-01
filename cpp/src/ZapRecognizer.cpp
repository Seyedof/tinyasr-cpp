// SPDX-License-Identifier: Apache-2.0
// Native single-language Zapformer greedy recognition from upstream src/model.rs.
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/ZapEncoder.h"
#include "tinyasr/Fbank.h"
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
namespace TinyASR {
namespace {
using Floats=std::vector<float>;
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
struct ZapRecognizer::Impl {
    ZapEncoder encoder;Floats langEnc,langDec;
    std::string language;std::vector<std::string> pieces;
    Floats embeddings,conv;std::size_t dim,context,k1;
    std::optional<Conv2> conv2;std::optional<Recurrent> lstm;
    Linear encProj,decProj,joiner;
    std::optional<Linear> duration;
    struct State{
        std::vector<std::uint32_t> context;Floats h,c,out;
    };
    Floats Emb(std::uint32_t id)const{
        if(id==NoToken){return Floats(dim);}
        const std::size_t pos=static_cast<std::size_t>(id)*dim;if(pos+dim>embeddings.size()){throw std::runtime_error("Invalid token embedding");}
        return Floats(embeddings.begin()+pos,embeddings.begin()+pos+dim);
    }
    Floats Conv1(std::span<const float> rows)const{
        Floats out(dim);
        for(std::size_t g=0;g<dim/4;++g){
            for(std::size_t k=0;k<k1;++k){for(std::size_t i=0;i<4;++i){for(std::size_t l=0;l<4;++l){
                const auto o=g*4+l;out[o]+=conv[(o*4+i)*k1+k]*rows[k*dim+g*4+i];
            }}}
        }
        for(auto& v:out){v=std::max(v,0.0F);}return out;
    }
    Floats DecoderY(std::span<const std::uint32_t> ids)const{
        Floats rows;rows.reserve(context*dim);
        for(auto id:ids.last(context)){auto r=Emb(id);rows.insert(rows.end(),r.begin(),r.end());}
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
    Floats DecoderOut(const State& state)const{
        auto y=DecoderY(state.context);
        if(lstm){auto p=lstm->projection.Apply(state.h,1);for(std::size_t j=0;j<dim;++j){y[j]+=lstm->gate*p[j];}}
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
    std::vector<Token> Greedy(std::span<const float> enc,std::size_t frames)const{
        if(!frames){return{};}
        auto ep=encProj.Apply(enc,frames);const auto jd=encProj.Outputs();auto state=Begin();Floats h(jd);std::vector<Token> result;
        auto logits=[&](std::size_t i){for(std::size_t j=0;j<jd;++j){h[j]=Tanh(ep[i*jd+j]+state.out[j]);}return joiner.Apply(h,1,Precision::Float);};
        if(duration){
            std::size_t i=0,run=0;
            while(i<frames){
                const auto logit=logits(i),dur=duration->Apply(h,1);const auto best=Argmax(logit);std::size_t step;
                if(!best){step=Argmax(dur,1);run=0;}
                else{
                    step=Argmax(dur);result.push_back({static_cast<std::uint32_t>(best),static_cast<std::uint32_t>(i),Logp(logit,best)});
                    Advance(state,static_cast<std::uint32_t>(best));run=step?0:run+1;if(run>=5){step=1;run=0;}
                }
                i+=step;
            }
        }else{
            for(std::size_t i=0;i<frames;++i){for(std::size_t j=0;j<3;++j){
                auto logit=logits(i);auto best=Argmax(logit);if(!best){break;}
                result.push_back({static_cast<std::uint32_t>(best),static_cast<std::uint32_t>(i),Logp(logit,best)});Advance(state,static_cast<std::uint32_t>(best));
            }}
        }
        return result;
    }
};
ZapRecognizer::ZapRecognizer(std::unique_ptr<Impl> impl):m_impl(std::move(impl)){}
ZapRecognizer::ZapRecognizer(ZapRecognizer&&) noexcept=default;
ZapRecognizer& ZapRecognizer::operator=(ZapRecognizer&&) noexcept=default;
ZapRecognizer::~ZapRecognizer()=default;
ZapRecognizer ZapRecognizer::Load(const std::filesystem::path& path){
    auto w=Tzf::ParseFile(path);
    if(w.Setting("n_langs",1,256)!=1){throw std::runtime_error("Native prototype supports only single-language models");}
    if(!w.Config().contains("arch")||w.Setting("arch",1,1)!=1){throw std::runtime_error("Native prototype supports Zapformer only");}
    auto enc=ZapEncoder::Load(w);auto langEnc=w.Take("lang_embed.weight").Floats();
    if(langEnc.size()<enc.InputDimension()){throw std::runtime_error("Invalid encoder language vector");}langEnc.resize(enc.InputDimension());
    auto emb=w.Take("decoder.embedding.weight");if(emb.dimensions.size()<2||!emb.dimensions[0]){throw std::runtime_error("Invalid embedding");}
    auto embeddings=emb.Floats();const auto dim=embeddings.size()/emb.dimensions[0];if(!dim||dim%4){throw std::runtime_error("Invalid embedding dimension");}
    const auto context=w.Setting("context",1,16),k2=w.Config().contains("dec_conv2_k")?w.Setting("dec_conv2_k",0,16):0;
    if(k2>context){throw std::runtime_error("Invalid decoder convolution context");}
    const auto k1=k2>1?context+1-k2:context;
    auto conv=w.Vector("decoder.conv.weight",dim*4*k1);std::optional<Conv2> conv2;
    if(k2>1){conv2=Conv2{k2,w.Vector("decoder.conv2_dw.weight",dim*k2),w.Vector("decoder.conv2_dw.bias",dim),
        LoadLinear(w,"decoder.conv2_in",true,dim,dim),LoadLinear(w,"decoder.conv2_out",false,dim/2,dim),w.Scalar("decoder.conv2_gate.g")};}
    Floats langDec;if(w.Has("lang_dec.weight")){langDec=w.Take("lang_dec.weight").Floats();if(langDec.size()<dim){throw std::runtime_error("Invalid decoder language vector");}langDec.resize(dim);}
    auto encProj=LoadLinear(w,"joiner.encoder_proj",true,enc.OutputDimension());const auto jd=encProj.Outputs();
    auto decProj=LoadLinear(w,"joiner.decoder_proj",true,dim,jd);
    const auto vocab=w.Setting("shared",0,1<<16)+w.Setting("lang_size",0,1<<16);
    auto joiner=LoadLinear(w,"joiner.output_linear",true,jd,vocab);
    if(vocab>emb.dimensions[0]||vocab>w.Pieces().size()){throw std::runtime_error("Invalid vocabulary");}
    std::optional<Linear> duration;if(w.Has("joiner.duration_linear.weight")){duration=LoadLinear(w,"joiner.duration_linear",true,jd);if(duration->Outputs()<2){throw std::runtime_error("Invalid duration head");}}
    std::optional<Recurrent> recurrent;
    if(w.Has("decoder.lstm.weight_ih_l0")){
        auto bias=w.Take("decoder.lstm.bias_hh_l0").Floats();if(bias.empty()||bias.size()%4){throw std::runtime_error("Invalid LSTM");}
        auto other=w.Vector("decoder.lstm.bias_ih_l0",bias.size());for(std::size_t j=0;j<bias.size();++j){bias[j]+=other[j];}
        const auto hidden=bias.size()/4;
        recurrent=Recurrent{Named(w,"decoder.lstm.weight_ih_l0",dim,4*hidden,std::move(bias)),Named(w,"decoder.lstm.weight_hh_l0",hidden,4*hidden),
            Named(w,"decoder.lstm_proj.weight",hidden,dim),w.Scalar("decoder.lstm_gate_m.g"),hidden};
    }
    const auto language=w.Text().at("lang.0");auto pieces=w.Pieces();
    return ZapRecognizer(std::make_unique<Impl>(Impl{std::move(enc),std::move(langEnc),std::move(langDec),language,std::move(pieces),
        std::move(embeddings),std::move(conv),dim,context,k1,std::move(conv2),std::move(recurrent),std::move(encProj),std::move(decProj),std::move(joiner),std::move(duration)}));
}
const std::string& ZapRecognizer::Language() const noexcept{return m_impl->language;}
std::vector<Token> ZapRecognizer::Recognize(std::span<const float> pcm)const{
    const auto frames=Fbank::NumFrames(pcm.size());if(frames<16){return{};}
    Fbank fbank;auto feat=fbank.Frames(pcm,0,frames);auto [enc,n]=m_impl->encoder.Encode(feat,frames,m_impl->langEnc);
    return m_impl->Greedy(enc,n);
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
}
