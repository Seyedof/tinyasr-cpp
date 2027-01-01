// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Fbank.h"
#include "tinyasr/Onnx.h"
#include "tinyasr/Vad.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <iostream>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
using namespace TinyASR;
void Check(bool ok,const char* reason) { if(!ok) { throw std::runtime_error(reason); } }
std::vector<float> ReadFloats(const char* path) {
    std::ifstream input(path,std::ios::binary);
    Check(bool(input),"Cannot open reference");
    std::vector<float> values;float f;
    while(input.read(reinterpret_cast<char*>(&f),4)) { values.push_back(f); }
    Check(input.eof()&&input.gcount()==0,"Invalid float32 reference");
    return values;
}
void Compare(std::span<const float> a,std::span<const float> b,float tolerance,const char* label) {
    Check(a.size()==b.size(),"Reference length mismatch");
    float maxError=0;
    for(std::size_t i=0;i<a.size();++i) {
        Check(std::isfinite(a[i])&&std::isfinite(b[i]),"Non-finite result");
        maxError=std::max(maxError,std::abs(a[i]-b[i]));
    }
    std::cout<<label<<": "<<a.size()<<" values, max absolute error "<<maxError<<'\n';
    Check(maxError<=tolerance,"Reference mismatch");
}
int main(int argc,char** argv) {
    try {
        Fbank fbank;
        Check(Fbank::NumFrames(79)==0&&Fbank::NumFrames(80)==1&&Fbank::NumReady(279)==0&&Fbank::NumReady(280)==1,"Frame counts");
        std::array<float,512> zero{};
        auto features=fbank.Frames(zero,0,Fbank::NumFrames(zero.size()));
        for(auto value:features) { Check(std::abs(value-std::log(std::numeric_limits<float>::epsilon()))<1e-6F,"Silence floor"); }
        try { auto graph=Onnx::Graph::Parse(std::array<std::uint8_t,1>{0xff});(void)graph;throw std::logic_error("Malformed ONNX accepted"); }
        catch(const std::runtime_error&) {}
        if(argc==5) {
            auto pcm=ReadFloats(argv[1]);
            auto result=fbank.Frames(pcm,0,Fbank::NumFrames(pcm.size()));
            Compare(result,ReadFloats(argv[2]),0.0003F,"Native filterbank vs upstream Rust");
            std::ifstream input(argv[3],std::ios::binary);
            Check(bool(input),"Cannot open VAD model");
            std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)),{});
            auto vad=Vad::FromOnnx(bytes);
            VadState state;
            std::vector<float> probabilities;
            for(std::size_t i=0;i+Vad::Chunk<=pcm.size();i+=Vad::Chunk) {
                probabilities.push_back(vad.Predict(state,std::span<const float,Vad::Chunk>(pcm.data()+i,Vad::Chunk)));
            }
            Compare(probabilities,ReadFloats(argv[4]),0.0005F,"Native Silero VAD vs upstream Rust");
        }
        std::cout<<"Native tests passed\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
