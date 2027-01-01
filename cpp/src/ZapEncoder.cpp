// SPDX-License-Identifier: Apache-2.0
// Native translation of full-context/causal Zapformer v10 encoder (src/zapformer.rs).
#include "tinyasr/ZapEncoder.h"
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <numbers>
#include <optional>
#include <stdexcept>
namespace TinyASR {
namespace {
using Floats=std::vector<float>;
constexpr std::size_t FW=19,C3=128,NF=64;
float Exp(float x) {
    const float t=std::clamp(x*std::numbers::log2e_v<float>,-126.0F,126.0F),i=std::floor(t),f=t-i;
    const float p=1+f*(0.6931472F+f*(0.2402265F+f*(0.05550411F+f*(0.009618129F+f*0.001333355F))));
    return std::bit_cast<float>(static_cast<std::uint32_t>(i+127)<<23)*p;
}
float Ln(float x) {
    const auto b=std::bit_cast<std::uint32_t>(x);
    const auto e=std::bit_cast<std::int32_t>(b-0x3f3504f3U)>>23;
    const float m=std::bit_cast<float>(b-(static_cast<std::uint32_t>(e)<<23));
    const float s=(m-1)/(m+1),z=s*s,p=2+z*(0.6666667F+z*(0.4F+z*(0.2857143F+z*(0.2222222F+z*0.1818182F))));
    return static_cast<float>(e)*std::numbers::ln2_v<float>+s*p;
}
float Sigmoid(float x){return 1/(1+Exp(-x));}
void Swash(Floats& x){for(auto& v:x){const float a=4*v-1;v=0.25F*(std::max(0.0F,a)+Ln(1+Exp(-std::abs(a))))-0.08F*v-0.07831542F;}}
void Silu(Floats& x){for(auto& v:x){v*=Sigmoid(v);}}
void Add(std::span<float> a,std::span<const float> b){for(std::size_t i=0;i<a.size();++i){a[i]+=b[i];}}
std::size_t Ceil(std::size_t n,std::size_t d){return n/d+(n%d!=0);}
Floats Transpose(std::span<const float> x,std::size_t rows,std::size_t cols){
    Floats y(rows*cols);for(std::size_t r=0;r<rows;++r){for(std::size_t c=0;c<cols;++c){y[c*rows+r]=x[r*cols+c];}}return y;
}
Linear LoadLinear(Tzf& w,const std::string& name,bool bias,std::size_t in,std::size_t out=0){
    auto weight=w.Take(name+".weight");
    if(weight.dimensions.empty()){throw std::runtime_error("Invalid weight shape");}
    auto n=weight.dimensions[0];auto b=bias?w.Vector(name+".bias",n):Floats();
    Linear l(std::move(weight),std::move(b));if((out&&l.Outputs()!=out)||l.Inputs()!=in){throw std::runtime_error("Invalid weight shape");}return l;
}
template<class Permute> Linear Reorder(Tzf& w,const std::string& name,std::size_t n,std::size_t k,Permute permute,bool perRow){
    auto weight=w.Take(name+".weight");auto bias=w.Vector(name+".bias",n);
    Linear check(weight);if(check.Outputs()!=n||check.Inputs()!=k){throw std::runtime_error("Invalid reordered matrix shape");}
    auto q=std::get_if<QuantizedWeights>(&weight.data);
    if(q&&q->row==k&&q->group==k&&((perRow&&q->bits==8)||(!perRow&&k%16==0))){
        QuantizedWeights reordered{q->bits,q->group,q->row,q->scales,std::vector<std::uint8_t>(q->codes.size())};
        for(std::size_t j=0;j<n;++j){
            for(std::size_t p=0;p<k;++p){
                const auto code=q->Code(j,permute(p));const auto i=j*k+p;
                if(q->bits==8){reordered.codes[i]=static_cast<std::uint8_t>(code);}
                else{reordered.codes[i/2]|=static_cast<std::uint8_t>((code+8)<<(4*(i%2)));}
            }
        }
        return Linear(TensorWeights{{n,k},std::move(reordered)},std::move(bias));
    }
    auto values=weight.Floats();Floats reordered(n*k);
    for(std::size_t j=0;j<n;++j){for(std::size_t p=0;p<k;++p){reordered[j*k+p]=values[j*k+permute(p)];}}
    return Linear(TensorWeights{{n,k},std::move(reordered)},std::move(bias));
}
Linear LoadConv(Tzf& w,const std::string& name,std::size_t out,std::size_t in){
    return Reorder(w,name,out,in*9,[=](std::size_t p){return p%in*9+p/in;},false);
}
float SumSq(std::span<const float> x){std::array<float,8> lanes{};for(std::size_t i=0;i<x.size();++i){lanes[i%8]+=x[i]*x[i];}float sum=0;for(auto v:lanes){sum+=v;}return sum;}
struct RmsNorm{
    float scale,eps2;
    static RmsNorm Load(Tzf& w,const std::string& k){
        float s=w.Scalar(k+".scale"),e=w.Scalar(k+".eps");
        if(!std::isfinite(s)||!std::isfinite(e)){throw std::runtime_error("Invalid RMS norm");}
        return {s,std::max(e*e,1e-12F)};
    }
    void Apply(std::span<float> x,std::size_t d) const{
        for(std::size_t r=0;r<x.size()/d;++r){auto row=x.subspan(r*d,d);const float mult=scale/std::sqrt(SumSq(row)*(1.0F/static_cast<float>(d))+eps2);for(auto& v:row){v*=mult;}}
    }
};
struct CausalNorm{
    float scale,offset,ballastFrames,ballastSum;
    static CausalNorm Load(Tzf& w,const std::string& k){
        const float s=w.Scalar(k+".scale"),o=w.Scalar(k+".offset"),r=w.Scalar(k+".ballast_rms"),bf=w.Scalar(k+".ballast_frames");
        if(!std::isfinite(s)||!std::isfinite(o)||!std::isfinite(r)||!std::isfinite(bf)){throw std::runtime_error("Invalid sequence norm");}
        const float frames=100*std::abs(bf);return{s,o,frames,frames*r*r};
    }
    void Apply(std::span<float> x,std::size_t d) const{
        float run=ballastSum;const float inv=1.0F/static_cast<float>(d);
        for(std::size_t i=0;i<x.size()/d;++i){
            auto row=x.subspan(i*d,d);run+=SumSq(row)*inv;
            const float mult=scale*std::sqrt((ballastFrames+static_cast<float>(i+1))/std::max(run,1e-12F))+offset;
            for(auto& v:row){v*=mult;}
        }
    }
};
struct ConvOutput{Floats values;std::size_t time,freq;};
ConvOutput Conv3(std::span<const float> x,std::size_t t,std::size_t f,std::size_t cin,const Linear& lin,std::size_t st,std::size_t sf,std::size_t pf,std::size_t pad){
    const auto to=(t-3)/st+1,fo=(f+2*pf-3)/sf+1,n=lin.Outputs(),cols=9*cin;
    const auto block=std::max<std::size_t>(1,(1<<18)/(fo*cols));
    Floats y((to+2*pad)*fo*n);
    for(std::size_t i0=0;i0<to;i0+=block){
        const auto nb=std::min(block,to-i0);Floats col(nb*fo*cols);
        for(std::size_t i=i0;i<i0+nb;++i){for(std::size_t j=0;j<fo;++j){
            auto* row=col.data()+((i-i0)*fo+j)*cols;
            for(std::size_t a=0;a<3;++a){for(std::size_t b=0;b<3;++b){
                const auto tt=i*st+a;const auto ff=static_cast<std::ptrdiff_t>(j*sf+b)-static_cast<std::ptrdiff_t>(pf);
                if(ff>=0&&static_cast<std::size_t>(ff)<f){std::copy_n(x.data()+(tt*f+ff)*cin,cin,row+(a*3+b)*cin);}
            }}
        }}
        auto z=lin.Apply(col,nb*fo);Swash(z);std::copy(z.begin(),z.end(),y.begin()+(pad+i0)*fo*n);
    }
    return{std::move(y),to,fo};
}
struct Embed{
    Linear c0,c1,c2;Floats dw,db;Linear pw1,pw2,out;
    static Embed Load(Tzf& w,std::size_t d0){
        auto output=Reorder(w,"encoder_embed.out",d0,FW*C3,[](std::size_t p){return p%C3*FW+p/C3;},true);
        auto pw1=LoadLinear(w,"encoder_embed.convnext.pointwise_conv1",true,C3);auto pw2=LoadLinear(w,"encoder_embed.convnext.pointwise_conv2",true,pw1.Outputs(),C3);
        return{LoadConv(w,"encoder_embed.conv.0",16,1),LoadConv(w,"encoder_embed.conv.3",64,16),LoadConv(w,"encoder_embed.conv.5",C3,64),
            Transpose(w.Vector("encoder_embed.convnext.depthwise_conv.weight",C3*49),C3,49),w.Vector("encoder_embed.convnext.depthwise_conv.bias",C3),
            std::move(pw1),std::move(pw2),std::move(output)};
    }
    std::pair<Floats,std::size_t> Forward(std::span<const float> features,std::size_t t) const{
        auto x0=Conv3(features,t,80,1,c0,1,1,1,0),x1=Conv3(x0.values,x0.time,x0.freq,16,c1,2,2,0,0);
        auto rows=Conv3(x1.values,x1.time,x1.freq,64,c2,1,2,0,3);
        const auto tc=rows.time,stride=FW*C3;Floats y(tc*stride);
        for(std::size_t i=0;i<tc;++i){for(std::size_t f=0;f<FW;++f){
            auto* dest=y.data()+i*stride+f*C3;std::copy(db.begin(),db.end(),dest);
            const auto f0=f<3?3-f:0,f1=std::min<std::size_t>(7,FW+3-f);
            for(std::size_t dt=0;dt<7;++dt){for(std::size_t df=f0;df<f1;++df){
                auto* weight=dw.data()+(dt*7+df)*C3;auto* x=rows.values.data()+(i+dt)*stride+(f+df-3)*C3;
                for(std::size_t c=0;c<C3;++c){dest[c]+=weight[c]*x[c];}
            }}
        }}
        auto h=pw1.Apply(y,tc*FW);Swash(h);auto z=pw2.Apply(h,tc*FW);
        Add(z,std::span<const float>(rows.values).subspan(3*stride,tc*stride));
        auto output=out.Apply(z,tc,Precision::Float);for(auto& v:output){v*=0.15F;}
        return{std::move(output),tc};
    }
};
Floats Basis(std::size_t t){
    constexpr double low=0.001;const double lo=std::log(low),hi=std::log(1+low);
    std::array<double,NF> freq{},wl{},wr{},sf{};
    for(std::size_t k=1;k<NF;++k){freq[k]=std::numbers::pi*(std::pow(std::numbers::e,lo+(hi-lo)*static_cast<double>(k)/(NF-1))-low);}
    for(std::size_t k=0;k<NF;++k){wl[k]=k?freq[k]-freq[k-1]:freq[1]-freq[0];wr[k]=k+1==NF?freq[NF-1]-freq[NF-2]:freq[k+1]-freq[k];sf[k]=0.5*(wl[k]+wr[k]);}
    Floats basis((2*t-1)*2*NF);const auto zero=t-1;
    std::fill_n(basis.begin()+zero*2*NF,NF,1.0F);
    for(std::size_t d=1;d<t;++d){const double dt=static_cast<double>(d),t2=dt*dt;const auto pos=(zero+d)*2*NF,neg=(zero-d)*2*NF;
        for(std::size_t k=0;k<NF;++k){
            const double c=freq[k],ang=c*dt,ar=(c-wr[k])*dt,al=(c+wl[k])*dt,inv=1/sf[k];
            const auto re=static_cast<float>(((std::cos(ang)-std::cos(ar))/(wr[k]*t2)+(std::cos(ang)-std::cos(al))/(wl[k]*t2))*inv);
            const auto im=static_cast<float>(((std::sin(ang)-std::sin(ar))/(wr[k]*t2)+(std::sin(ang)-std::sin(al))/(wl[k]*t2))*inv);
            basis[pos+k]=re;basis[pos+NF+k]=im;basis[neg+k]=re;basis[neg+NF+k]=-im;
        }
    }
    return basis;
}
struct Ffn{
    Linear in,out;
    static Ffn Load(Tzf& w,const std::string& p,std::size_t d){auto in=LoadLinear(w,p+".in_proj",true,d);auto out=LoadLinear(w,p+".out_proj",true,in.Outputs(),d);return{std::move(in),std::move(out)};}
    Floats Forward(std::span<const float> x,std::size_t t) const{auto h=in.Apply(x,t);Silu(h);return out.Apply(h,t);}
};
struct Conv{
    Linear in;Floats dw,wm;Linear out;std::size_t dim,kernel;
    static Conv Load(Tzf& w,const std::string& p,std::size_t d,std::size_t k){
        return{LoadLinear(w,p+".in_proj",true,d,2*d),Transpose(w.Vector(p+".depthwise_conv.weight",d*k),d,k),w.Vector(p+".weighted_mean.weights",d),LoadLinear(w,p+".out_proj",true,d,d),d,k};
    }
    Floats Forward(std::span<const float> x,std::size_t t) const{
        const auto d=dim,k=kernel,left=k-1;
        Floats xs(x.begin(),x.end());for(auto& v:xs){v*=3;}
        auto xy=in.Apply(xs,t);Floats h(t*d),sum(d);
        for(std::size_t i=0;i<t;++i){
            const auto j0=left>i?left-i:0;const float inv=1.0F/static_cast<float>(i+1);
            for(std::size_t c=0;c<d;++c){
                sum[c]+=xy[i*2*d+c];float dest=0;
                for(std::size_t j=j0;j<k;++j){dest+=dw[j*d+c]*xy[(i+j-left)*2*d+c];}
                h[i*d+c]=(dest+sum[c]*inv*wm[c])*Sigmoid(xy[i*2*d+d+c]);
            }
        }
        Silu(h);return out.Apply(h,t);
    }
};
struct Attention{
    RmsNorm norm;Linear qkp;Floats rel;Linear vg;Floats wm;Linear out;
    std::size_t heads,qd,pd,vd;
    static Attention Load(Tzf&w,const std::string& p,std::size_t dim,std::size_t heads,std::size_t qd,std::size_t pd,std::size_t vd){
        return{RmsNorm::Load(w,p+".in_norm"),LoadLinear(w,p+".qkp_in_proj",true,dim,heads*(2*qd+pd)),
            w.Vector(p+".rel_pos.weight",heads*pd*2*NF),LoadLinear(w,p+".vg_in_proj",true,dim,3*heads*vd),
            w.Vector(p+".weighted_mean.weights",heads*vd),LoadLinear(w,p+".out_proj",true,heads*vd,dim),heads,qd,pd,vd};
    }
    Floats Forward(std::span<const float> xOrig,std::span<const float> x,std::size_t t,std::size_t dim,std::span<const float> basis,std::size_t chunk,std::size_t leftChunks)const{
        const auto qdim=heads*qd,vdim=heads*vd,qkpd=2*qdim+heads*pd,lags=2*t-1;
        Floats xq(xOrig.begin(),xOrig.end());norm.Apply(xq,dim);auto qk=qkp.Apply(xq,t);
        Floats rwb(heads*pd*lags);
        for(std::size_t h=0;h<heads*pd;++h){for(std::size_t r=0;r<lags;++r){
            float score=0;for(std::size_t c=0;c<2*NF;++c){score+=rel[h*2*NF+c]*basis[r*2*NF+c];}rwb[h*lags+r]=score;
        }}
        auto g=vg.Apply(x,t);Floats v(t*vdim),go(t*vdim),weighted(t*vdim),sum(vdim);
        for(std::size_t i=0;i<t;++i){const float inv=1.0F/static_cast<float>(i+1);
            for(std::size_t c=0;c<vdim;++c){const auto k=i*3*vdim+c;v[i*vdim+c]=g[k]*Sigmoid(g[k+vdim]);go[i*vdim+c]=Sigmoid(g[k+2*vdim]);sum[c]+=v[i*vdim+c];weighted[i*vdim+c]=sum[c]*inv*wm[c];}
        }
        Floats result(t*vdim);const float qScale=1.0F/std::sqrt(static_cast<float>(qd));
        Floats score(t);
        for(std::size_t h=0;h<heads;++h){
            for(std::size_t i=0;i<t;++i){
                const auto tc=chunk?i/chunk:0,lo=chunk&&tc>leftChunks?(tc-leftChunks)*chunk:0,hi=chunk?std::min((tc+1)*chunk,t):t;
                float max=-std::numeric_limits<float>::infinity();
                for(std::size_t j=0;j<t;++j){
                    float s=0,pos=0;
                    if(j<lo||j>=hi){s=-1000;}
                    else{
                        for(std::size_t c=0;c<qd;++c){s+=(qk[i*qkpd+h*qd+c]*qScale)*qk[j*qkpd+qdim+h*qd+c];}
                        for(std::size_t c=0;c<pd;++c){pos+=qk[i*qkpd+2*qdim+h*pd+c]*rwb[(h*pd+c)*lags+t-1-i+j];}s+=pos;
                    }
                    score[j]=s;max=std::max(max,s);
                }
                std::array<float,8> lanes{};for(std::size_t j=0;j<score.size();++j){score[j]=Exp(score[j]-max);lanes[j%8]+=score[j];}float normScore=0;for(auto lane:lanes){normScore+=lane;}
                const float inv=1.0F/normScore;for(auto& sv:score){sv*=inv;}
                for(std::size_t c=0;c<vd;++c){
                    float s=0;for(std::size_t j=0;j<t;++j){s+=score[j]*v[j*vdim+h*vd+c];}
                    const auto k=i*vdim+h*vd+c;result[k]=(s+weighted[k])*go[k];
                }
            }
        }
        return out.Apply(result,t);
    }
};
struct Layer{
    Ffn ff1;Attention attn;std::optional<Conv> conv;std::optional<Ffn> ff2;CausalNorm norm;
    void Forward(std::span<float> src,std::size_t t,std::size_t d,std::span<const float> basis,std::size_t chunk,std::size_t left) const{
        Floats orig(src.begin(),src.end());Add(src,ff1.Forward(src,t));Add(src,attn.Forward(orig,src,t,d,basis,chunk,left));
        if(conv){Add(src,conv->Forward(src,t));if(ff2){Add(src,ff2->Forward(src,t));}}
        for(std::size_t i=0;i<src.size();++i){src[i]=orig[i]+0.25F*(src[i]-orig[i]);}norm.Apply(src,d);
        for(auto& v:src){v=std::clamp(v,-5.0F,5.0F);}
    }
};
struct Stack{
    std::size_t ds,dim;Linear proj,projT;float scale;Floats residual;std::vector<Layer> layers;
    void Forward(std::span<float> full,std::size_t tPad,std::size_t chunk,std::size_t left)const{
        const auto t=tPad/ds,chunkS=chunk>=ds?chunk/ds:0;auto src=proj.Apply(full,t);Floats bypass(t*dim);
        for(std::size_t i=0;i<src.size();++i){bypass[i]=residual[0]*src[i];src[i]*=scale;}
        auto basis=Basis(t);
        for(std::size_t l=0;l<layers.size();++l){layers[l].Forward(src,t,dim,basis,chunkS,left);for(std::size_t i=0;i<bypass.size();++i){bypass[i]+=residual[l+1]*src[i];}}
        Add(full,projT.Apply(bypass,t,Precision::Float));
    }
};
}
struct ZapEncoder::Impl{
    Embed embed;std::vector<Stack> stacks;RmsNorm norm;std::size_t d0,outDim,dsMax,outDs;
};
ZapEncoder::ZapEncoder(std::unique_ptr<Impl> impl):m_impl(std::move(impl)){}
ZapEncoder::ZapEncoder(ZapEncoder&&) noexcept=default;
ZapEncoder& ZapEncoder::operator=(ZapEncoder&&) noexcept=default;
ZapEncoder::~ZapEncoder()=default;
ZapEncoder ZapEncoder::Load(Tzf& w){
    const auto ns=w.Setting("n_stacks",1,16),d0=w.Setting("encoder_dim.0",4,4096);
    const auto outDs=w.Config().contains("output_downsampling_factor")?w.Setting("output_downsampling_factor",1,16):2;
    std::vector<Stack> stacks;std::size_t dsMax=1;
    for(std::size_t s=0;s<ns;++s){
        auto g=[&](const std::string& k,std::size_t lo,std::size_t hi){return w.Setting(k+"."+std::to_string(s),lo,hi);};
        const auto d=g("encoder_dim",4,4096),nl=g("num_encoder_layers",1,64),ds=g("downsampling_factor",1,64),heads=g("num_heads",1,64),
            qd=g("query_head_dim",1,1024),vd=g("value_head_dim",1,1024),pd=g("pos_head_dim",1,1024),k=g("cnn_module_kernel",0,255);
        dsMax=std::max(dsMax,ds);const auto base="encoder.encoders."+std::to_string(s);auto pw=w.Take(base+".proj.weight");
        Linear projCheck(pw); if(projCheck.Inputs()!=d0*ds||projCheck.Outputs()!=d){throw std::runtime_error("Invalid projection shape");}
        auto pwT=Transpose(pw.Floats(),d,d0*ds);Linear proj(std::move(pw));
        if(proj.Inputs()!=d0*ds||proj.Outputs()!=d){throw std::runtime_error("Invalid projection shape");}
        const auto scale=w.Scalar(base+".input_scale");if(!std::isfinite(scale)){throw std::runtime_error("Invalid scale");}
        auto residual=w.Vector(base+".residual_scales",nl+1);std::vector<Layer> layers;
        for(std::size_t l=0;l<nl;++l){
            auto p=base+".layers."+std::to_string(l);
            auto ff1=Ffn::Load(w,p+".feed_forward1",d);auto attn=Attention::Load(w,p+".self_attn",d,heads,qd,pd,vd);
            std::optional<Conv> conv;std::optional<Ffn> ff2;if(k){conv=Conv::Load(w,p+".conv_module",d,k);ff2=Ffn::Load(w,p+".feed_forward2",d);}
            layers.push_back({std::move(ff1),std::move(attn),std::move(conv),std::move(ff2),CausalNorm::Load(w,p+".norm")});
        }
        stacks.push_back({ds,d,std::move(proj),Linear(TensorWeights{{d0*ds,d},std::move(pwT)}),scale,std::move(residual),std::move(layers)});
    }
    if(dsMax%outDs){throw std::runtime_error("Invalid downsample");}
    auto norm=RmsNorm::Load(w,"encoder.out_norm");auto embed=Embed::Load(w,d0);
    return ZapEncoder(std::make_unique<Impl>(Impl{std::move(embed),std::move(stacks),norm,d0,d0*outDs,dsMax,outDs}));
}
std::size_t ZapEncoder::InputDimension() const noexcept{return m_impl->d0;}
std::size_t ZapEncoder::OutputDimension() const noexcept{return m_impl->outDim;}
std::pair<Floats,std::size_t> ZapEncoder::Encode(std::span<const float> features,std::size_t frames,std::span<const float> language,std::size_t chunk,std::size_t left)const{
    const auto& p=*m_impl;if(frames<7||frames>features.size()/80||language.size()!=p.d0){return{{},0};}
    // Minimum valid shape for three frontend convs is 9 frames; Rust caller pads model features.
    if(frames<9){return{{},0};}
    auto [e,tc]=p.embed.Forward(features,frames);if(!tc){return{{},0};}
    for(std::size_t r=0;r<tc;++r){Add(std::span<float>(e).subspan(r*p.d0,p.d0),language);}
    const auto padded=Ceil(tc,p.dsMax)*p.dsMax;
    if(padded>tc){Floats last(e.end()-p.d0,e.end());e.resize(padded*p.d0);for(std::size_t i=tc;i<padded;++i){std::copy(last.begin(),last.end(),e.begin()+i*p.d0);}}
    const auto leftChunks=chunk?left/chunk:0;for(const auto& stack:p.stacks){stack.Forward(e,padded,chunk,leftChunks);}
    const auto outFrames=Ceil(tc,p.outDs);e.resize(outFrames*p.outDim);p.norm.Apply(e,p.outDim);return{std::move(e),outFrames};
}
} // namespace TinyASR
