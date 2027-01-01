// SPDX-License-Identifier: Apache-2.0
// Native single-language Zapformer greedy recognition from upstream src/model.rs.
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/ZapEncoder.h"
#include "tinyasr/ZipEncoder.h"
#include "tinyasr/Fbank.h"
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
    Encoder encoder;Floats langEnc,langDec;
    std::string language;std::vector<std::string> pieces;
    Floats embeddings,conv;std::size_t dim,context,k1,chunk,left;
    std::optional<Conv2> conv2;std::optional<Recurrent> lstm;
    Linear encProj,decProj,joiner;std::vector<std::uint32_t> ids;
    std::optional<Linear> duration;
    struct State{
        std::vector<std::uint32_t> context;Floats h,c,out;std::size_t skip=0,run=0;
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
};
ZapRecognizer::ZapRecognizer(std::shared_ptr<Impl> impl):m_impl(std::move(impl)){}
ZapRecognizer::ZapRecognizer(ZapRecognizer&&) noexcept=default;
ZapRecognizer& ZapRecognizer::operator=(ZapRecognizer&&) noexcept=default;
ZapRecognizer::~ZapRecognizer()=default;
ZapRecognizer ZapRecognizer::Load(const std::filesystem::path& path,const std::string& requested){
    auto w=Tzf::ParseFile(path);
    const auto n=w.Setting("n_langs",1,256);auto [codes,own]=Languages(w,n);const auto lang=SelectLanguage(codes,requested);
    const bool zap=(w.Config().contains("arch")&&w.Config().at("arch")==1)||(w.Text().contains("arch")&&w.Text().at("arch")=="zapformer");
    Encoder enc=zap?Encoder(ZapEncoder::Load(w)):Encoder(ZipEncoder::Load(w));
    auto le=w.Take("lang_embed.weight").Floats();const auto d0=InputDim(enc);
    if(le.size()<n*d0){throw std::runtime_error("Invalid encoder language vector");}
    Floats langEnc(le.begin()+lang*d0,le.begin()+(lang+1)*d0);
    auto emb=w.Take("decoder.embedding.weight");if(emb.dimensions.size()<2||!emb.dimensions[0]){throw std::runtime_error("Invalid embedding");}
    auto embeddings=emb.Floats();const auto dim=embeddings.size()/emb.dimensions[0];if(!dim||dim%4){throw std::runtime_error("Invalid embedding dimension");}
    const auto context=w.Setting("context",1,16),k2=w.Config().contains("dec_conv2_k")?w.Setting("dec_conv2_k",0,16):0;
    if(k2>context){throw std::runtime_error("Invalid decoder convolution context");}
    const auto k1=k2>1?context+1-k2:context;
    auto conv=w.Vector("decoder.conv.weight",dim*4*k1);std::optional<Conv2> conv2;
    if(k2>1){conv2=Conv2{k2,w.Vector("decoder.conv2_dw.weight",dim*k2),w.Vector("decoder.conv2_dw.bias",dim),
        LoadLinear(w,"decoder.conv2_in",true,dim,dim),LoadLinear(w,"decoder.conv2_out",false,dim/2,dim),w.Scalar("decoder.conv2_gate.g")};}
    Floats langDec;if(w.Has("lang_dec.weight")){auto ld=w.Take("lang_dec.weight").Floats();if(ld.size()<n*dim){throw std::runtime_error("Invalid decoder language vector");}langDec.assign(ld.begin()+lang*dim,ld.begin()+(lang+1)*dim);}
    auto encProj=LoadLinear(w,"joiner.encoder_proj",true,OutputDim(enc));const auto jd=encProj.Outputs();
    auto decProj=LoadLinear(w,"joiner.decoder_proj",true,dim,jd);
    const auto shared=w.Setting("shared",0,1<<16),size=w.Setting("lang_size",0,1<<16);
    auto jw=w.Take("joiner.output_linear.weight");if(jw.dimensions.empty()){throw std::runtime_error("Invalid joiner weights");}
    const auto vocab=jw.dimensions[0];
    if(shared+size==0||shared+n*size>vocab||vocab>emb.dimensions[0]||vocab>w.Pieces().size()){throw std::runtime_error("Invalid vocabulary");}
    auto jb=w.Vector("joiner.output_linear.bias",vocab);
    std::set<std::string> mine,theirs;for(auto& c:Chars(own[lang])){mine.insert(c);}
    for(auto& letters:own){for(auto& c:Chars(letters)){if(!mine.contains(c)){theirs.insert(c);}}}
    const bool firstAll=!w.Config().contains("first_block_all")||w.Config().at("first_block_all")!=0;
    std::vector<std::uint32_t> ids;const auto first=(firstAll||lang==0)?shared+size:shared;
    for(std::size_t i=0;i<first;++i){ids.push_back(static_cast<std::uint32_t>(i));}
    if(lang!=0){for(std::size_t i=shared+lang*size;i<shared+(lang+1)*size;++i){ids.push_back(static_cast<std::uint32_t>(i));}}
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
    std::optional<Linear> duration;if(w.Has("joiner.duration_linear.weight")){duration=LoadLinear(w,"joiner.duration_linear",true,jd);if(duration->Outputs()<2){throw std::runtime_error("Invalid duration head");}}
    std::optional<Recurrent> recurrent;
    if(w.Has("decoder.lstm.weight_ih_l0")){
        auto bias=w.Take("decoder.lstm.bias_hh_l0").Floats();if(bias.empty()||bias.size()%4){throw std::runtime_error("Invalid LSTM");}
        auto other=w.Vector("decoder.lstm.bias_ih_l0",bias.size());for(std::size_t j=0;j<bias.size();++j){bias[j]+=other[j];}
        const auto hidden=bias.size()/4;
        recurrent=Recurrent{Named(w,"decoder.lstm.weight_ih_l0",dim,4*hidden,std::move(bias)),Named(w,"decoder.lstm.weight_hh_l0",hidden,4*hidden),
            Named(w,"decoder.lstm_proj.weight",hidden,dim),w.Scalar("decoder.lstm_gate_m.g"),hidden};
    }
    const auto language=codes[lang];auto pieces=w.Pieces();
    return ZapRecognizer(std::make_shared<Impl>(Impl{std::move(enc),std::move(langEnc),std::move(langDec),language,std::move(pieces),
        std::move(embeddings),std::move(conv),dim,context,k1,w.Setting("chunk",1,512),w.Setting("left_context",0,1024),std::move(conv2),std::move(recurrent),std::move(encProj),std::move(decProj),std::move(joiner),std::move(ids),std::move(duration)}));
}
const std::string& ZapRecognizer::Language() const noexcept{return m_impl->language;}
std::vector<Token> ZapRecognizer::Recognize(std::span<const float> pcm)const{
    const auto frames=Fbank::NumFrames(pcm.size());if(frames<16){return{};}
    Fbank fbank;auto feat=fbank.Frames(pcm,0,frames);auto [enc,n]=std::visit([&](const auto& e){return e.Encode(feat,frames,m_impl->langEnc);},m_impl->encoder);
    auto state=m_impl->Begin();return m_impl->Greedy(enc,n,state,0);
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
    explicit Impl(std::shared_ptr<ZapRecognizer::Impl> m):model(std::move(m)),state(model->Begin()){if(auto zip=std::get_if<ZipEncoder>(&model->encoder)){zipState=zip->Start();}}
    std::size_t Window()const noexcept{return 2*model->chunk+13;}
    std::vector<Token> Chunk(std::span<const float> feat){
        if(auto zip=std::get_if<ZipEncoder>(&model->encoder)){
            auto [enc,frames]=zip->EncodeChunk(*zipState,feat,model->langEnc);
            return model->Greedy(enc,frames,state,static_cast<std::uint32_t>(chunks*model->chunk/2));
        }
        const auto& zap=std::get<ZapEncoder>(model->encoder);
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
    if(m_impl->finished){throw std::logic_error("Cannot push after stream finish");}
    return m_impl->Push(pcm);
}
std::vector<Token> ZapStream::Finish(){
    if(m_impl->finished){return{};}
    Floats padding(std::max<std::size_t>(m_impl->Window()*160,16000));
    auto out=m_impl->Push(padding);m_impl->finished=true;auto tail=m_impl->Push({});
    out.insert(out.end(),tail.begin(),tail.end());return out;
}
std::size_t ZapStream::BufferedSamples()const noexcept{return m_impl->audio.size();}
std::size_t ZapStream::BufferedFeatureFrames()const noexcept{return (m_impl->features.size()+m_impl->zapFeatures.size())/Fbank::Bins;}

}
