// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/ZapEncoder.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
std::vector<float> Read(const char* path){
    std::ifstream f(path,std::ios::binary);if(!f){throw std::runtime_error("Cannot open feature fixture");}
    std::vector<float> result;float v;while(f.read(reinterpret_cast<char*>(&v),4)){result.push_back(v);}
    if(!f.eof()||f.gcount()){throw std::runtime_error("Invalid feature fixture");}
    return result;
}
int main(int argc,char** argv){
    if(argc!=7){std::cerr<<"Usage: zap_test model.tzf features.f32 expected.f32 frames chunk left\n";return 2;}
    try{
        auto m=TinyASR::Tzf::ParseFile(argv[1]);auto lang=m.Take("lang_embed.weight").Floats();auto enc=TinyASR::ZapEncoder::Load(m);
        auto feat=Read(argv[2]);auto ref=Read(argv[3]);const auto frames=std::stoul(argv[4]);
        auto [values,n]=enc.Encode(std::span<const float>(feat).first(frames*80),frames,std::span<const float>(lang).first(enc.InputDimension()),std::stoul(argv[5]),std::stoul(argv[6]));
        if(values.size()!=ref.size()){throw std::runtime_error("Encoder shape mismatch");}
        float max=0;double sq=0,refSq=0;
        for(std::size_t i=0;i<ref.size();++i){
            if(!std::isfinite(values[i])){throw std::runtime_error("Nonfinite encoder value");}
            const float err=std::abs(values[i]-ref[i]);max=std::max(max,err);sq+=err*err;refSq+=ref[i]*ref[i];
        }
        const auto relative=std::sqrt(sq/refSq);
        std::cout<<"Native Zapformer "<<n<<" frames x "<<enc.OutputDimension()<<"; max absolute error "<<max<<"; relative L2 "<<relative<<'\n';
        if(relative>0.025||max>0.25F){throw std::runtime_error("Encoder parity deviation");}
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
