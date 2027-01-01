// SPDX-License-Identifier: Apache-2.0
// Native translation of upstream src/vad.rs, dkaraush/tinyasr 82df8aa.
#include "tinyasr/Vad.h"
#include "tinyasr/Onnx.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <string>
#include <tuple>
namespace TinyASR {
namespace {
float Sigmoid(float x) { return 1.0F/(1.0F+std::exp(-x)); }
std::vector<float> Gemm(std::span<const float> a,std::size_t rows,std::span<const float> weight,
                        std::size_t columns,std::span<const float> bias={}) {
    const auto inner=a.size()/rows;
    std::vector<float> out(rows*columns);
    for(std::size_t i=0;i<rows;++i) {
        for(std::size_t j=0;j<columns;++j) {
            float v=0;
            for(std::size_t k=0;k<inner;++k) { v+=a[i*inner+k]*weight[j*inner+k]; }
            out[i*columns+j]=v+(bias.empty()?0:bias[j]);
        }
    }
    return out;
}
std::vector<float> Im2Col(std::span<const float> x,std::size_t frames,std::size_t channels,
                           std::size_t outFrames,std::size_t stride) {
    std::vector<float> result(outFrames*channels*3);
    for(std::size_t t=0;t<outFrames;++t) {
        for(std::size_t j=0;j<3;++j) {
            auto src=static_cast<std::ptrdiff_t>(t*stride+j)-1;
            if(src<0 || static_cast<std::size_t>(src)>=frames) { continue; }
            for(std::size_t i=0;i<channels;++i) {
                result[t*channels*3+i*3+j]=x[src*channels+i];
            }
        }
    }
    return result;
}
}
Vad Vad::FromOnnx(std::span<const std::uint8_t> model) {
    const auto graph=Onnx::Graph::Parse(model);
    const std::string prefix=graph.Contains("16k/stft.forward_basis_buffer")?"16k/":"If_0_then_branch__Inline_0__";
    auto weights=[&](const std::string& name,std::size_t n) {
        auto v=graph.Get(prefix+name).Floats();
        if(v.size()!=n) { throw std::runtime_error("Silero VAD: unexpected weight size"); }
        return v;
    };
    Vad vad;
    vad.m_basis=weights("stft.forward_basis_buffer",258*256);
    std::size_t i=0;
    for(auto [cin,cout,stride]:std::array<std::tuple<std::size_t,std::size_t,std::size_t>,4>{{{129,128,1},{128,64,2},{64,64,2},{64,128,1}}}) {
        std::string name="encoder."+std::to_string(i++)+".reparam_conv.";
        vad.m_convs.push_back({weights(name+"weight",cout*cin*3),weights(name+"bias",cout),cout,stride});
    }
    vad.m_wih=weights("decoder.rnn.weight_ih",4*128*128);
    vad.m_whh=weights("decoder.rnn.weight_hh",4*128*128);
    vad.m_bias=weights("decoder.rnn.bias_ih",4*128);
    auto bh=weights("decoder.rnn.bias_hh",4*128);
    for(std::size_t j=0;j<bh.size();++j) { vad.m_bias[j]+=bh[j]; }
    vad.m_outWeights=weights("decoder.decoder.2.weight",128);
    vad.m_outBias=weights("decoder.decoder.2.bias",1)[0];
    return vad;
}
float Vad::Predict(VadState& state,std::span<const float,Chunk> audio) const {
    constexpr std::size_t Ctx=64, Hidden=128, N=Ctx+Chunk;
    std::array<float,N+64> a{};
    std::copy(state.context.begin(),state.context.end(),a.begin());
    std::copy(audio.begin(),audio.end(),a.begin()+Ctx);
    for(std::size_t i=0;i<64;++i) { a[N+i]=a[N-2-i]; }
    std::copy(audio.end()-Ctx,audio.end(),state.context.begin());
    constexpr std::size_t T=(N+64-256)/128+1;
    std::array<float,T*256> framed{};
    for(std::size_t i=0;i<T;++i) { std::copy_n(a.begin()+i*128,256,framed.begin()+i*256); }
    const auto spectrum=Gemm(framed,T,m_basis,258);
    std::vector<float> h(T*129);
    for(std::size_t i=0;i<T;++i) {
        for(std::size_t k=0;k<129;++k) {
            const auto r=spectrum[i*258+k],im=spectrum[i*258+129+k];
            h[i*129+k]=std::sqrt(r*r+im*im);
        }
    }
    std::size_t frames=T,ch=129;
    for(const auto& conv:m_convs) {
        const auto outFrames=(frames-1)/conv.stride+1;
        h=Gemm(Im2Col(h,frames,ch,outFrames,conv.stride),outFrames,conv.weights,conv.channels,conv.bias);
        for(auto& v:h) { v=std::max(v,0.0F); }
        frames=outFrames;ch=conv.channels;
    }
    auto gi=Gemm(std::span<const float>(h).first(Hidden),1,m_wih,4*Hidden,m_bias);
    auto gh=Gemm(state.h,1,m_whh,4*Hidden);
    for(std::size_t j=0;j<Hidden;++j) {
        auto g=[&](std::size_t k){return gi[k*Hidden+j]+gh[k*Hidden+j];};
        const auto i=Sigmoid(g(0)),f=Sigmoid(g(1)),c=std::tanh(g(2)),o=Sigmoid(g(3));
        state.c[j]=f*state.c[j]+i*c;
        state.h[j]=o*std::tanh(state.c[j]);
    }
    float z=0;
    for(std::size_t j=0;j<Hidden;++j) { z+=std::max(state.h[j],0.0F)*m_outWeights[j]; }
    return Sigmoid(z+m_outBias);
}
}
