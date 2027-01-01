// SPDX-License-Identifier: Apache-2.0
// Portable arithmetic for upstream src/kernels.rs (82df8aa).
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
namespace TinyASR {
namespace {
std::size_t Mul(std::size_t a,std::size_t b) {
    if(b&&a>std::numeric_limits<std::size_t>::max()/b){throw std::length_error("Matrix too large");}
    return a*b;
}
std::size_t Product(std::span<const std::size_t> dimensions) {
    std::size_t n=1;for(auto d:dimensions){n=Mul(n,d);}return n;
}
std::int8_t Code(float value) {
    if(!std::isfinite(value)){throw std::invalid_argument("Nonfinite activation");}
    return static_cast<std::int8_t>(std::clamp(value,-127.0F,127.0F));
}
}
Linear::Linear(TensorWeights weights,std::vector<float> bias)
    :m_weights(std::move(weights)),m_bias(std::move(bias)) {
    if(m_weights.dimensions.empty()){throw std::invalid_argument("Matrix requires row dimension");}
    m_outputs=m_weights.dimensions[0];m_inputs=Product(std::span<const std::size_t>(m_weights.dimensions).subspan(1));
    if(!m_outputs||!m_inputs||(!m_bias.empty()&&m_bias.size()!=m_outputs)){throw std::invalid_argument("Invalid matrix shape");}
    if(auto q=std::get_if<QuantizedWeights>(&m_weights.data)){
        if(q->row<m_inputs||!q->group||q->row%q->group||(q->bits!=4&&q->bits!=8)){throw std::invalid_argument("Invalid integer matrix shape");}
        auto total=Mul(m_outputs,q->row);
        if(q->scales.size()!=total/q->group||q->codes.size()!=(q->bits==4?total/2+total%2:total)){
            throw std::invalid_argument("Invalid integer matrix storage");
        }
    }else if(std::get<std::vector<float>>(m_weights.data).size()!=Mul(m_outputs,m_inputs)){throw std::invalid_argument("Invalid float matrix storage");}
}
Linear Linear::Load(Tzf& model,const std::string& name,bool bias,std::size_t outputs,std::size_t inputs){
    auto w=model.Take(name+".weight");auto b=bias?model.Vector(name+".bias",outputs):std::vector<float>();
    Linear linear(std::move(w),std::move(b));if(linear.Outputs()!=outputs||linear.Inputs()!=inputs){throw std::invalid_argument("Unexpected matrix shape");}
    return linear;
}
std::size_t Linear::Outputs() const noexcept{return m_outputs;}
std::size_t Linear::Inputs() const noexcept{return m_inputs;}
std::vector<float> Linear::Apply(std::span<const float> a,std::size_t rows,Precision precision) const {
    const auto n=m_outputs,k=m_inputs;
    if(a.size()<Mul(rows,k)){throw std::invalid_argument("Activation shape mismatch");}
    std::vector<float> out(Mul(rows,n));
    const auto q=std::get_if<QuantizedWeights>(&m_weights.data);
    // Match upstream: only groups exactly tiling the row in steps of 16 use integer kernels.
    const bool integer=q&&q->row==k&&q->group%16==0&&precision!=Precision::Float;
    if(!integer){
        const auto* f=std::get_if<std::vector<float>>(&m_weights.data);
        for(std::size_t r=0;r<rows;++r){
            for(std::size_t j=0;j<n;++j){
                float sum=m_bias.empty()?0:m_bias[j];
                for(std::size_t p=0;p<k;++p){sum+=a[r*k+p]*(f?(*f)[j*k+p]:q->Value(j,p));}
                out[r*n+j]=sum;
            }
        }
        return out;
    }
    const auto g=q->group,ng=k/g;
    const bool wide=precision==Precision::Integer16;
    std::vector<std::int8_t> hi(k),lo(wide?k:0);
    std::vector<float> scalesHi(ng),scalesLo(wide?ng:0);
    const int codeFactor=q->bits==4?16:1;
    for(std::size_t r=0;r<rows;++r){
        for(std::size_t c=0;c<ng;++c){
            const auto x=a.subspan(r*k+c*g,g);
            float max=0;
            for(auto v:x){if(!std::isfinite(v)){throw std::invalid_argument("Nonfinite activation");}max=std::max(max,std::abs(v));}
            const float inverse=max>0?(wide?32512.0F:127.0F)/max:0;
            scalesHi[c]=wide?255.0F*max/32512.0F:max/127.0F;
            if(wide){scalesLo[c]=max/32512.0F;}
            for(std::size_t p=0;p<g;++p){
                const float v=x[p]*inverse;
                if(wide){
                    const float h=std::round(v*(1.0F/255.0F));
                    hi[c*g+p]=Code(h);
                    lo[c*g+p]=Code(std::round(v-255.0F*h));
                }else{
                    hi[c*g+p]=Code(v+(v>=0?0.5F:-0.5F));
                }
            }
        }
        for(std::size_t j=0;j<n;++j){
            float high=0,low=0;
            for(std::size_t c=0;c<ng;++c){
                std::int64_t dHi=0,dLo=0;
                for(std::size_t p=c*g;p<(c+1)*g;++p){
                    const auto codeIndex=j*k+p;
                    const unsigned byte=q->codes[q->bits==4?codeIndex/2:codeIndex];
                    const int code=q->bits==4?static_cast<int>((byte>>(4*(codeIndex%2)))&15)-8:static_cast<int>(std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(byte)));
                    const int w=code*codeFactor;
                    dHi+=hi[p]*w;if(wide){dLo+=lo[p]*w;}
                }
                const auto sw=q->Scale(j,c*g)/static_cast<float>(codeFactor);
                high+=static_cast<float>(dHi)*(scalesHi[c]*sw);
                if(wide){low+=static_cast<float>(dLo)*(scalesLo[c]*sw);}
            }
            out[r*n+j]=high+low+(m_bias.empty()?0:m_bias[j]);
        }
    }
    return out;
}
}
