// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/TinyLid.h"
#include <array>
#include <cmath>
#include <iostream>
int main(){
    try{
        const std::array<std::uint8_t,4> bad={'T','L','I','D'};
        bool rejected=false;try{TinyASR::TinyLid::Parse(bad);}catch(const std::runtime_error&){rejected=true;}if(!rejected){return 1;}
        std::vector<float> constant(48000,0.25F);auto x=TinyASR::TinyLid::Resample(constant,48000,16000);
        if(x.size()!=16000){return 2;}for(float v:x){if(std::abs(v-.25F)>.00001F){return 3;}}
        if(!TinyASR::TinyLid::Resample(constant,10,16000).empty()){return 4;}
        return 0;
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 5;}
}
