// SPDX-License-Identifier: Apache-2.0
// Reference CLI: uses the upstream static engine through the C++ migration adapter.
#include "tinyasr/Recognition.h"
#include <fstream>
#include <iostream>
#include <array>
int main(int argc,char** argv) {
    if(argc<5||argc>7) {
        std::cerr<<"Usage: tinyasr_oracle_cli model.tzf silero_vad.onnx language mono16k.f32 [beam] [context-title]\n";
        return 2;
    }
    try {
        auto models=TinyASR::Models::Load(argv[1],argv[2]);
        auto file=models.StartFile(argv[3],argc>=6?static_cast<std::uint32_t>(std::stoul(argv[5])):0);
        if(argc==7){file.SetContext(TinyASR::Context{argv[6],"","",0});}
        std::ifstream input(argv[4],std::ios::binary);
        if(!input) { throw std::runtime_error("Cannot open audio"); }
        std::array<float,16000> buffer{};
        auto drain=[&](){while(auto result=file.Next()){std::cout<<*result<<'\n';}};
        while(input) {
            input.read(reinterpret_cast<char*>(buffer.data()),sizeof(buffer));
            auto bytes=input.gcount();
            if(bytes%sizeof(float)) { throw std::runtime_error("Truncated float32 audio"); }
            file.Push(std::span<const float>(buffer.data(),static_cast<std::size_t>(bytes)/sizeof(float)));
            drain();
        }
        if(!input.eof()) { throw std::runtime_error("Audio read failed"); }
        file.Finish();drain();
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n';return 1; }
}
