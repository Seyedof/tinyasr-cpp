// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/ZapRecognizer.h"
#include <fstream>
#include <iostream>
#include <chrono>
int main(int argc,char** argv){
    if(argc!=3){std::cerr<<"Usage: tinyasr_native_cli model.tzf mono16k.f32\n";return 2;}
    try{
        auto recognizer=TinyASR::ZapRecognizer::Load(argv[1]);
        std::ifstream in(argv[2],std::ios::binary);if(!in){throw std::runtime_error("Cannot read PCM");}
        std::vector<float> audio;float v;while(in.read(reinterpret_cast<char*>(&v),4)){audio.push_back(v);}
        if(!in.eof()||in.gcount()){throw std::runtime_error("Invalid PCM");}
        const auto start=std::chrono::steady_clock::now();auto result=recognizer.Recognize(audio);
        for(auto token:result){std::cout<<token.id<<" "<<token.frame<<" "<<token.logProbability<<"\n";}
        std::cout<<recognizer.JoinPieces(result)<<"\n";
        std::cerr<<"Native greedy "<<recognizer.Language()<<": "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"s\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
