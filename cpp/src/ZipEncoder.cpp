// SPDX-License-Identifier: Apache-2.0
// Native scalar Zipformer2 encoder (src/model.rs).
#include "tinyasr/ZipEncoder.h"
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
float Tanh(float x){return 1-2/(Exp(2*x)+1);}
void Swoosh(Floats& x,float shift,float c){for(auto& v:x){const float a=v-shift;v=std::max(0.0F,a)+Ln(1+Exp(-std::abs(a)))-0.08F*v-c;}}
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
struct BiasNorm{
    Floats bias;float scale;
    static BiasNorm Load(Tzf& w,const std::string& p,std::size_t d){return{w.Vector(p+".bias",d),Exp(w.Scalar(p+".log_scale"))};}
    void Apply(std::span<float> x)const{const auto d=bias.size();const auto inv=1.0F/static_cast<float>(d);for(std::size_t i=0;i<x.size()/d;++i){std::array<float,8> lanes{};for(std::size_t c=0;c<d;++c){const auto delta=x[i*d+c]-bias[c];lanes[c%8]+=delta*delta;}float sum=0;for(auto v:lanes){sum+=v;}const float mult=scale/std::sqrt(sum*inv);for(std::size_t c=0;c<d;++c){x[i*d+c]*=mult;}}}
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
        auto z=lin.Apply(col,nb*fo);Swoosh(z,1,0.3132617F);std::copy(z.begin(),z.end(),y.begin()+(pad+i0)*fo*n);
    }
    return{std::move(y),to,fo};
}
struct Embed{
    Linear c0,c1,c2;Floats dw,db;Linear pw1,pw2,out;BiasNorm norm;
    static Embed Load(Tzf& w,std::size_t d0){
        auto output=Reorder(w,"encoder_embed.out",d0,FW*C3,[](std::size_t p){return p%C3*FW+p/C3;},true);
        auto pw1=LoadLinear(w,"encoder_embed.convnext.pointwise_conv1",true,C3);auto pw2=LoadLinear(w,"encoder_embed.convnext.pointwise_conv2",true,pw1.Outputs(),C3);
        return{LoadConv(w,"encoder_embed.conv.0",8,1),LoadConv(w,"encoder_embed.conv.4",32,8),LoadConv(w,"encoder_embed.conv.7",C3,32),
            Transpose(w.Vector("encoder_embed.convnext.depthwise_conv.weight",C3*49),C3,49),w.Vector("encoder_embed.convnext.depthwise_conv.bias",C3),
            std::move(pw1),std::move(pw2),std::move(output),BiasNorm::Load(w,"encoder_embed.out_norm",d0)};
    }
    std::pair<Floats,std::size_t> Convs(std::span<const float> features,std::size_t t,std::size_t pad)const{
        auto x0=Conv3(features,t,80,1,c0,1,1,1,0),x1=Conv3(x0.values,x0.time,x0.freq,8,c1,2,2,0,0);
        auto rows=Conv3(x1.values,x1.time,x1.freq,32,c2,1,2,0,pad);return{std::move(rows.values),rows.time};
    }
    Floats ConvNext(std::span<const float> rows,std::size_t tIn)const{
        const auto tc=tIn-6,stride=FW*C3;Floats y(tc*stride);
        for(std::size_t i=0;i<tc;++i){for(std::size_t f=0;f<FW;++f){
            auto* dest=y.data()+i*stride+f*C3;std::copy(db.begin(),db.end(),dest);
            const auto f0=f<3?3-f:0,f1=std::min<std::size_t>(7,FW+3-f);
            for(std::size_t dt=0;dt<7;++dt){for(std::size_t df=f0;df<f1;++df){
                auto* weight=dw.data()+(dt*7+df)*C3;auto* x=rows.data()+(i+dt)*stride+(f+df-3)*C3;
                for(std::size_t c=0;c<C3;++c){dest[c]+=weight[c]*x[c];}
            }}
        }}
        auto h=pw1.Apply(y,tc*FW);Swoosh(h,4,0.035F);auto z=pw2.Apply(h,tc*FW);
        Add(z,rows.subspan(3*stride,tc*stride));
        return z;
    }
    Floats Finish(std::span<const float> z,std::size_t tc)const{auto y=out.Apply(z,tc,Precision::Float);norm.Apply(y);return y;
    }
};

// ---- full-context and cached Zipformer2 encoder ----
Floats CatCache(Floats* cache,Floats next){
    if(!cache){return next;}const auto keep=cache->size();Floats all=*cache;all.insert(all.end(),next.begin(),next.end());cache->assign(all.end()-keep,all.end());return all;
}
Floats Softmax(std::span<const float> x){const auto m=*std::max_element(x.begin(),x.end());Floats o;float sum=0;for(auto v:x){o.push_back(Exp(v-m));sum+=o.back();}for(auto& v:o){v/=sum;}return o;}
Floats Pe(std::size_t t,std::size_t left,std::size_t dim){
    const auto n=left+2*t-1;Floats out(n*dim);const auto cl=std::sqrt(static_cast<float>(dim)),ls=static_cast<float>(dim)/(2*std::numbers::pi_v<float>);
    for(std::size_t i=0;i<n;++i){auto v=static_cast<float>(i)-static_cast<float>(left+t-1),xc=cl*(v<0?-1.0F:1.0F)*(std::log(std::abs(v)+cl)-std::log(cl)),a=std::atan(xc/ls);
        for(std::size_t f=0;f<dim/2;++f){out[i*dim+2*f]=std::cos(a*static_cast<float>(f+1));out[i*dim+2*f+1]=std::sin(a*static_cast<float>(f+1));}out[i*dim+dim-1]=1;}
    return out;
}
void Bypass(std::span<const float> orig,std::span<float> x,std::span<const float> scale){for(std::size_t i=0;i<x.size();++i){x[i]=orig[i]+(x[i]-orig[i])*scale[i%scale.size()];}}
struct Ff{
    Linear in,out;
    static Ff Load(Tzf& w,const std::string& p,std::size_t d){auto in=LoadLinear(w,p+".in_proj",true,d);auto out=LoadLinear(w,p+".out_proj",true,in.Outputs(),d);return{std::move(in),std::move(out)};}
    void AddTo(std::span<float> x,std::size_t t)const{auto h=in.Apply(x,t);Swoosh(h,4.0F,0.035F);Add(x,out.Apply(h,t));}
};
struct Attn{
    Linear in,pos;std::size_t heads,qd,pd;
    static Attn Load(Tzf&w,const std::string& p,std::size_t dim,std::size_t heads,std::size_t qd,std::size_t pd,std::size_t posDim){
        return{LoadLinear(w,p+".in_proj",true,dim,heads*(2*qd+pd)),LoadLinear(w,p+".linear_pos",false,posDim,heads*pd),heads,qd,pd};
    }
    Floats Apply(std::span<const float> x,std::size_t t,Floats* keys,std::size_t left,std::span<const std::uint8_t> mask,std::span<const float> pe)const{
        auto y=in.Apply(x,t);const auto width=y.size()/t,qdim=heads*qd;Floats key(t*qdim);
        for(std::size_t i=0;i<t;++i){std::copy_n(y.begin()+i*width+qdim,qdim,key.begin()+i*qdim);}
        auto k=CatCache(keys,std::move(key));const auto tk=left+t,np=left+2*t-1;auto p=pos.Apply(pe,np);
        Floats out(heads*t*tk),row(tk);
        for(std::size_t h=0;h<heads;++h){for(std::size_t i=0;i<t;++i){
            for(std::size_t j=0;j<tk;++j){float score=0;
                for(std::size_t c=0;c<qd;++c){score+=y[i*width+h*qd+c]*k[j*qdim+h*qd+c];}
                for(std::size_t c=0;c<pd;++c){score+=y[i*width+2*qdim+h*pd+c]*p[(t-1-i+j)*heads*pd+h*pd+c];}
                row[j]=mask[j]?-1000.0F:score;
            }
            const auto m=*std::max_element(row.begin(),row.end());std::array<float,8> lanes{};for(std::size_t j=0;j<row.size();++j){row[j]=Exp(row[j]-m);lanes[j%8]+=row[j];}float sum=0;for(auto v:lanes){sum+=v;}const auto inv=1.0F/sum;for(auto& v:row){v*=inv;}std::copy(row.begin(),row.end(),out.begin()+(h*t+i)*tk);
        }}
        return out;
    }
};
Floats Weighted(std::span<const float> wts,std::size_t heads,std::size_t t,std::size_t tk,std::span<const float> v,std::size_t d){
    Floats out(t*heads*d);for(std::size_t h=0;h<heads;++h){for(std::size_t i=0;i<t;++i){for(std::size_t c=0;c<d;++c){
        float sum=0;for(std::size_t j=0;j<tk;++j){sum+=wts[(h*t+i)*tk+j]*v[j*heads*d+h*d+c];}out[i*heads*d+h*d+c]=sum;
    }}}
    return out;
}
struct Sa{
    Linear in,out;std::size_t heads;
    static Sa Load(Tzf&w,const std::string& p,std::size_t dim,std::size_t h){auto in=LoadLinear(w,p+".in_proj",true,dim);if(in.Outputs()%h){throw std::runtime_error("Invalid attention width");}auto out=LoadLinear(w,p+".out_proj",true,in.Outputs(),dim);return{std::move(in),std::move(out),h};}
    void AddTo(std::span<float> x,std::size_t t,std::span<const float> w,std::size_t tk,Floats* cache)const{auto v=CatCache(cache,in.Apply(x,t));auto o=Weighted(w,heads,t,tk,v,in.Outputs()/heads);Add(x,out.Apply(o,t));}
};
struct Nonlin{
    Linear in,out;std::size_t hidden;
    static Nonlin Load(Tzf&w,const std::string& p,std::size_t dim,std::size_t hidden){return{LoadLinear(w,p+".in_proj",true,dim,3*hidden),LoadLinear(w,p+".out_proj",true,hidden,dim),hidden};}
    void AddTo(std::span<float> x,std::size_t t,std::span<const float> w,std::size_t tk,Floats* cache)const{
        auto z=in.Apply(x,t);Floats xs(t*hidden);
        for(std::size_t i=0;i<t;++i){for(std::size_t c=0;c<hidden;++c){xs[i*hidden+c]=z[i*3*hidden+hidden+c]*Tanh(z[i*3*hidden+c]);}}
        xs=CatCache(cache,std::move(xs));auto o=Weighted(w.first(t*tk),1,t,tk,xs,hidden);
        for(std::size_t i=0;i<t;++i){for(std::size_t c=0;c<hidden;++c){o[i*hidden+c]*=z[i*3*hidden+2*hidden+c];}}
        Add(x,out.Apply(o,t));
    }
};
struct Conv{
    Linear in;Floats cw,cb,chW,chB,scale;Linear out;std::size_t d,k;
    static Conv Load(Tzf&w,const std::string& p,std::size_t d,std::size_t k){
        auto sc=w.Vector(p+".depthwise_conv.chunkwise_conv_scale",2*d*k),scale=Transpose(std::span<const float>(sc).first(d*k),d,k),right=Transpose(std::span<const float>(sc).last(d*k),d,k);
        scale.insert(scale.end(),right.begin(),right.end());const auto half=k/2+1;
        return{LoadLinear(w,p+".in_proj",true,d,2*d),Transpose(w.Vector(p+".depthwise_conv.causal_conv.weight",d*half),d,half),
            w.Vector(p+".depthwise_conv.causal_conv.bias",d),Transpose(w.Vector(p+".depthwise_conv.chunkwise_conv.weight",d*k),d,k),w.Vector(p+".depthwise_conv.chunkwise_conv.bias",d),
            std::move(scale),LoadLinear(w,p+".out_proj",true,d,d),d,k};
    }
    void AddTo(std::span<float> x,std::size_t t,Floats* cache)const{
        const auto lp=k/2,half=lp+1;auto z=in.Apply(x,t);Floats g(t*d);
        for(std::size_t i=0;i<t;++i){for(std::size_t c=0;c<d;++c){g[i*d+c]=z[i*2*d+c]*Sigmoid(z[i*2*d+d+c]);}}
        Floats pad=cache?*cache:Floats(lp*d);pad.insert(pad.end(),g.begin(),g.end());if(cache){cache->assign(pad.end()-lp*d,pad.end());}
        Floats y(t*d);
        for(std::size_t i=0;i<t;++i){
            const auto u0=lp>i?lp-i:0,u1=std::min(k,t+lp-i);
            const bool l=t<k||i<k,r=t<k||i>=t-k;const auto li=i,ri=t<k?k-t+i:(r?i-(t-k):0);
            for(std::size_t c=0;c<d;++c){
                float a=cb[c],b=chB[c];for(std::size_t u=0;u<half;++u){a+=cw[u*d+c]*pad[(i+u)*d+c];}
                for(std::size_t u=u0;u<u1;++u){b+=chW[u*d+c]*g[(i+u-lp)*d+c];}
                float s=1;if(l){s+=scale[li*d+c];}if(r){s+=scale[(k+ri)*d+c];}y[i*d+c]=a+b*s;
            }
        }
        Swoosh(y,1,0.3132617F);Add(x,out.Apply(y,t));
    }
};
struct LayerCache{Floats key,nonlin,val1,val2,conv1,conv2;};
struct Layer{
    Attn attn;Ff ff1,ff2,ff3;Nonlin nonlin;Sa sa1,sa2;Conv conv1,conv2;BiasNorm norm;Floats bypass,bypassMid;
    void Forward(Floats& x,std::size_t t,LayerCache* state,std::size_t left,std::span<const std::uint8_t> mask,std::span<const float> pe)const{
        const auto orig=x,weights=attn.Apply(x,t,state?&state->key:nullptr,left,mask,pe);const auto tk=t+left;
        ff1.AddTo(x,t);nonlin.AddTo(x,t,weights,tk,state?&state->nonlin:nullptr);sa1.AddTo(x,t,weights,tk,state?&state->val1:nullptr);
        conv1.AddTo(x,t,state?&state->conv1:nullptr);ff2.AddTo(x,t);Bypass(orig,x,bypassMid);
        sa2.AddTo(x,t,weights,tk,state?&state->val2:nullptr);conv2.AddTo(x,t,state?&state->conv2:nullptr);ff3.AddTo(x,t);norm.Apply(x);Bypass(orig,x,bypass);
    }
};
std::pair<Floats,std::size_t> Downsample(std::span<const float>x,std::size_t t,std::size_t d,std::span<const float> w){
    const auto outT=Ceil(t,w.size());Floats out(outT*d);
    for(std::size_t i=0;i<outT;++i){for(std::size_t k=0;k<w.size();++k){auto src=std::min(t-1,i*w.size()+k);for(std::size_t c=0;c<d;++c){out[i*d+c]+=w[k]*x[src*d+c];}}}return{std::move(out),outT};
}
struct Stack{
    std::vector<Layer> layers;std::size_t dim,ds;Floats down,combine;
    void Forward(Floats& x,std::size_t t,std::vector<LayerCache>* states,std::size_t leftFull,std::span<const std::uint8_t> fullMask,std::size_t posDim)const{
        const auto left=leftFull/ds;std::vector<std::uint8_t> masked(left);
        for(std::size_t j=0;j<left;++j){masked[j]=j*ds<fullMask.size()?fullMask[j*ds]:0;}
        auto run=[&](Floats& a,std::size_t dt){masked.resize(left+dt);auto pe=Pe(dt,left,posDim);
            for(std::size_t i=0;i<layers.size();++i){layers[i].Forward(a,dt,states?&(*states)[i]:nullptr,left,masked,pe);}};
        if(ds==1){run(x,t);return;}
        auto [y,dt]=Downsample(x,t,dim,down);run(y,dt);Floats up(t*dim);
        for(std::size_t i=0;i<t;++i){std::copy_n(y.begin()+i/ds*dim,dim,up.begin()+i*dim);}Bypass(x,up,combine);x=std::move(up);
    }
};
} // namespace
struct ZipEncoderState::Impl{Floats embedCache;std::vector<std::vector<LayerCache>> layers;std::size_t processed=0;};
struct ZipEncoder::Impl{
    Embed embed;std::vector<Stack> stacks;Floats outDown;std::size_t d0,outDim,posDim,left,chunk;
    std::pair<Floats,std::size_t> Encode(Floats cur,std::size_t t,ZipEncoderState::Impl* state,std::span<const std::uint8_t> mask)const{
        std::size_t cd=d0;std::vector<Floats> outs;
        for(std::size_t s=0;s<stacks.size();++s){const auto& st=stacks[s];if(st.dim!=cd){Floats y(t*st.dim);const auto m=std::min(cd,st.dim);for(std::size_t i=0;i<t;++i){std::copy_n(cur.begin()+i*cd,m,y.begin()+i*st.dim);}cur=std::move(y);cd=st.dim;}
            st.Forward(cur,t,state?&state->layers[s]:nullptr,state?left:0,mask,posDim);outs.push_back(cur);
        }
        const auto last=stacks.size()-1;std::size_t od=stacks[last].dim;std::vector<std::array<std::size_t,3>> pieces{{last,0,od}};
        for(std::size_t i=last;i>0;){--i;auto d=stacks[i].dim;if(d>od){pieces.push_back({i,od,d});od=d;}}
        Floats full(t*od);
        for(std::size_t i=0;i<t;++i){std::size_t o=0;for(auto [s,a,b]:pieces){std::copy_n(outs[s].begin()+i*stacks[s].dim+a,b-a,full.begin()+i*od+o);o+=b-a;}}
        return Downsample(full,t,od,outDown);
    }
};
ZipEncoderState::ZipEncoderState(std::unique_ptr<Impl>impl):m_impl(std::move(impl)){}
ZipEncoderState::ZipEncoderState(ZipEncoderState&&)noexcept=default;
ZipEncoderState& ZipEncoderState::operator=(ZipEncoderState&&)noexcept=default;
ZipEncoderState::~ZipEncoderState()=default;
ZipEncoder::ZipEncoder(std::unique_ptr<Impl>impl):m_impl(std::move(impl)){}
ZipEncoder::ZipEncoder(ZipEncoder&&)noexcept=default;
ZipEncoder& ZipEncoder::operator=(ZipEncoder&&)noexcept=default;
ZipEncoder::~ZipEncoder()=default;
ZipEncoder ZipEncoder::Load(Tzf&w){
    const auto ns=w.Setting("n_stacks",1,16),posDim=w.Setting("pos_dim",2,1024),left=w.Setting("left_context",0,1024),chunk=w.Setting("chunk",1,512);
    std::vector<Stack> stacks;std::size_t outDim=0;
    for(std::size_t s=0;s<ns;++s){
        auto g=[&](const std::string& k,std::size_t lo,std::size_t hi){return w.Setting(k+"."+std::to_string(s),lo,hi);};
        const auto d=g("encoder_dim",4,4096),nl=g("num_encoder_layers",1,64),ds=g("downsampling_factor",1,64),heads=g("num_heads",1,64),
            qd=g("query_head_dim",1,1024),pd=g("pos_head_dim",1,1024),kernel=g("cnn_module_kernel",1,255),hidden=3*d/4;
        outDim=std::max(outDim,d);const auto outer="encoder.encoders."+std::to_string(s),base=outer+(ds==1?"":".encoder");
        std::vector<Layer> layers;
        for(std::size_t l=0;l<nl;++l){const auto p=base+".layers."+std::to_string(l);
            layers.push_back({Attn::Load(w,p+".self_attn_weights",d,heads,qd,pd,posDim),
                Ff::Load(w,p+".feed_forward1",d),Ff::Load(w,p+".feed_forward2",d),Ff::Load(w,p+".feed_forward3",d),
                Nonlin::Load(w,p+".nonlin_attention",d,hidden),Sa::Load(w,p+".self_attn1",d,heads),Sa::Load(w,p+".self_attn2",d,heads),
                Conv::Load(w,p+".conv_module1",d,kernel),Conv::Load(w,p+".conv_module2",d,kernel),BiasNorm::Load(w,p+".norm",d),
                w.Vector(p+".bypass.bypass_scale",d),w.Vector(p+".bypass_mid.bypass_scale",d)});
        }
        Floats down,combine;if(ds!=1){down=Softmax(w.Vector(outer+".downsample.bias",ds));combine=w.Vector(outer+".out_combiner.bypass_scale",d);}
        stacks.push_back({std::move(layers),d,ds,std::move(down),std::move(combine)});
    }
    auto outDown=Softmax(w.Take("encoder.downsample_output.bias").Floats());if(outDown.empty()||outDown.size()>64){throw std::runtime_error("Invalid output downsampling");}
    const auto d0=stacks.front().dim;auto embed=Embed::Load(w,d0);
    return ZipEncoder(std::make_unique<Impl>(Impl{std::move(embed),std::move(stacks),std::move(outDown),d0,outDim,posDim,left,chunk}));
}
std::size_t ZipEncoder::InputDimension()const noexcept{return m_impl->d0;}
std::size_t ZipEncoder::OutputDimension()const noexcept{return m_impl->outDim;}
std::pair<Floats,std::size_t> ZipEncoder::Encode(std::span<const float> feat,std::size_t t,std::span<const float> lang)const{
    const auto& p=*m_impl;if(t<16||t>feat.size()/80||lang.size()!=p.d0){return{{},0};}
    auto [rows,tc]=p.embed.Convs(feat,t,3);auto e=p.embed.Finish(p.embed.ConvNext(rows,tc+6),tc);
    for(std::size_t i=0;i<tc;++i){Add(std::span<float>(e).subspan(i*p.d0,p.d0),lang);}return p.Encode(std::move(e),tc,nullptr,{});
}
ZipEncoderState ZipEncoder::Start()const{
    auto state=std::make_unique<ZipEncoderState::Impl>();state->embedCache.resize(3*FW*C3);
    for(const auto& st:m_impl->stacks){
        const auto left=m_impl->left/st.ds,d=st.dim;const auto& l=st.layers.front();
        LayerCache cache{Floats(left*l.attn.heads*l.attn.qd),Floats(left*l.nonlin.hidden),Floats(left*l.sa1.in.Outputs()),Floats(left*l.sa2.in.Outputs()),Floats(l.conv1.k/2*d),Floats(l.conv2.k/2*d)};
        state->layers.emplace_back(st.layers.size(),cache);
    }
    return ZipEncoderState(std::move(state));
}
std::pair<Floats,std::size_t> ZipEncoder::EncodeChunk(ZipEncoderState& state,std::span<const float> feat,std::span<const float> lang)const{
    const auto& p=*m_impl;const auto win=2*p.chunk+13,stride=FW*C3;
    if(feat.size()!=win*80||lang.size()!=p.d0){throw std::invalid_argument("Invalid stream chunk");}
    auto [x,tc]=p.embed.Convs(feat,win,0);auto rows=state.m_impl->embedCache;rows.insert(rows.end(),x.begin(),x.end());
    const auto t=tc-3;auto e=p.embed.Finish(p.embed.ConvNext(rows,tc+3),t);
    state.m_impl->embedCache.assign(rows.begin()+t*stride,rows.begin()+(t+3)*stride);
    for(std::size_t i=0;i<t;++i){Add(std::span<float>(e).subspan(i*p.d0,p.d0),lang);}
    std::vector<std::uint8_t> mask(p.left);for(std::size_t j=0;j<p.left;++j){mask[j]=j+state.m_impl->processed<p.left;}state.m_impl->processed+=t;
    return p.Encode(std::move(e),t,state.m_impl.get(),mask);
}
}
