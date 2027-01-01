// SPDX-License-Identifier: Apache-2.0
// Portable arithmetic for upstream src/kernels.rs (82df8aa).
#include "tinyasr/Kernels.h"
#include "tinyasr/Parallel.h"
#include <algorithm>
#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif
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
std::int64_t DotInteger(const std::int8_t* a,const std::uint8_t* w,std::size_t count,unsigned bits){
#if defined(__x86_64__) || defined(_M_X64)
    const auto zero=_mm_setzero_si128();const auto mask=_mm_set1_epi8(15),bias=_mm_set1_epi8(8);
    // Independent 16-byte groups. Accumulator lanes cannot overflow for supported model dimensions;
    // flush in blocks so malformed oversized groups cannot wrap.
    std::int64_t sum=0;for(std::size_t at=0;at<count;){
        auto acc=_mm_setzero_si128();const auto end=std::min(count,at+65536);
        for(;at<end;at+=16){auto x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(a+at));__m128i y;
            if(bits==4){auto p=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(w+at/2));auto lo=_mm_and_si128(p,mask),hi=_mm_and_si128(_mm_srli_epi16(p,4),mask);y=_mm_sub_epi8(_mm_unpacklo_epi8(lo,hi),bias);}
            else{y=_mm_loadu_si128(reinterpret_cast<const __m128i*>(w+at));}
            auto sx=_mm_cmpgt_epi8(zero,x),sy=_mm_cmpgt_epi8(zero,y);
            acc=_mm_add_epi32(acc,_mm_madd_epi16(_mm_unpacklo_epi8(x,sx),_mm_unpacklo_epi8(y,sy)));
            acc=_mm_add_epi32(acc,_mm_madd_epi16(_mm_unpackhi_epi8(x,sx),_mm_unpackhi_epi8(y,sy)));
        }
        alignas(16) std::int32_t lanes[4];_mm_store_si128(reinterpret_cast<__m128i*>(lanes),acc);
        for(auto v:lanes){sum+=v;}
    }return bits==4?sum*16:sum;
#elif defined(__aarch64__) || defined(_M_ARM64)
    std::int64_t sum=0;for(std::size_t at=0;at<count;){auto acc=vdupq_n_s32(0);auto end=std::min(count,at+65536);
        for(;at<end;at+=16){auto x=vld1q_s8(a+at);int8x16_t y;
            if(bits==4){auto p=vld1_u8(w+at/2);auto lo=vand_u8(p,vdup_n_u8(15)),hi=vshr_n_u8(p,4);auto zip=vzip_u8(lo,hi);y=vsubq_s8(vreinterpretq_s8_u8(vcombine_u8(zip.val[0],zip.val[1])),vdupq_n_s8(8));}
            else{y=vreinterpretq_s8_u8(vld1q_u8(w+at));}
            acc=vpadalq_s16(acc,vmull_s8(vget_low_s8(x),vget_low_s8(y)));acc=vpadalq_s16(acc,vmull_s8(vget_high_s8(x),vget_high_s8(y)));
        }std::int32_t lanes[4];vst1q_s32(lanes,acc);for(auto v:lanes){sum+=v;}
    }return bits==4?sum*16:sum;
#else
    std::int64_t sum=0;for(std::size_t j=0;j<count;++j){const unsigned b=w[bits==4?j/2:j];const int v=bits==4?static_cast<int>((b>>(4*(j%2)))&15)-8:static_cast<int>(std::bit_cast<std::int8_t>(static_cast<std::uint8_t>(b)));sum+=a[j]*v;}return bits==4?sum*16:sum;
#endif
}

}
Linear::Linear(TensorWeights weights,std::vector<float> bias)
    :m_weights(std::make_shared<TensorWeights>(std::move(weights))),m_bias(std::move(bias)) {
    if(m_weights->dimensions.empty()){throw std::invalid_argument("Matrix requires row dimension");}
    m_outputs=m_weights->dimensions[0];m_inputs=Product(std::span<const std::size_t>(m_weights->dimensions).subspan(1));
    if(!m_outputs||!m_inputs||(!m_bias.empty()&&m_bias.size()!=m_outputs)){throw std::invalid_argument("Invalid matrix shape");}
    if(auto q=std::get_if<QuantizedWeights>(&m_weights->data)){
        if(q->row<m_inputs||!q->group||q->row%q->group||(q->bits!=4&&q->bits!=8)){throw std::invalid_argument("Invalid integer matrix shape");}
        auto total=Mul(m_outputs,q->row);
        if(q->scales.size()!=total/q->group||q->codes.size()!=(q->bits==4?total/2+total%2:total)){
            throw std::invalid_argument("Invalid integer matrix storage");
        }
    }else if(std::get<std::vector<float>>(m_weights->data).size()!=Mul(m_outputs,m_inputs)){throw std::invalid_argument("Invalid float matrix storage");}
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
    const auto q=std::get_if<QuantizedWeights>(&m_weights->data);
    // Match upstream: only groups exactly tiling the row in steps of 16 use integer kernels.
    const bool integer=q&&q->row==k&&q->group%16==0&&precision!=Precision::Float;
    if(!integer){
        const auto* f=std::get_if<std::vector<float>>(&m_weights->data);
        ParallelFor(rows,rows*n*k,[&](std::size_t r){
            for(std::size_t j=0;j<n;++j){
                float sum=m_bias.empty()?0:m_bias[j];
                for(std::size_t p=0;p<k;++p){sum+=a[r*k+p]*(f?(*f)[j*k+p]:q->Value(j,p));}
                out[r*n+j]=sum;
            }
        });
        return out;
    }
    const auto g=q->group,ng=k/g;
    const bool wide=precision==Precision::Integer16;
    const int codeFactor=q->bits==4?16:1;
    ParallelFor(rows,rows*n*k,[&](std::size_t r){
        std::vector<std::int8_t> hi(k),lo(wide?k:0);
        std::vector<float> scalesHi(ng),scalesLo(wide?ng:0);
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
                const auto offset=j*k+c*g;const auto* weights=q->codes.data()+(q->bits==4?offset/2:offset);
                const auto dHi=DotInteger(hi.data()+c*g,weights,g,q->bits);
                const auto dLo=wide?DotInteger(lo.data()+c*g,weights,g,q->bits):0;
                const auto sw=q->Scale(j,c*g)/static_cast<float>(codeFactor);
                high+=static_cast<float>(dHi)*(scalesHi[c]*sw);
                if(wide){low+=static_cast<float>(dLo)*(scalesLo[c]*sw);}
            }
            out[r*n+j]=high+low+(m_bias.empty()?0:m_bias[j]);
        }
    });
    return out;
}
}
