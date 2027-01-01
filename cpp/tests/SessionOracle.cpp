// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Recognition.h"
#include <array>
#include <fstream>
#include <iostream>
double Clock(){return 0.0;}
int main(int argc,char** argv){
    if(argc!=5){return 2;}
    try{
        auto model=TinyASR::Models::Load(argv[1],argv[2]);auto session=model.StartSession(argv[3],4,true,Clock);
        std::ifstream input(argv[4],std::ios::binary);if(!input){throw std::runtime_error("Cannot open PCM");}
        std::array<float,1600> data;
        while(input){input.read(reinterpret_cast<char*>(data.data()),sizeof(data));auto n=input.gcount();
            if(n){std::cout<<session.Push(std::span<const float>(data.data(),static_cast<std::size_t>(n)/sizeof(float)))<<'\n';}}
        const auto first=session.Finish();std::cout<<first<<'\n';
        const auto again=session.Finish();std::cout<<again<<'\n';
        const auto after=session.Push(data);std::cout<<after<<'\n';
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
