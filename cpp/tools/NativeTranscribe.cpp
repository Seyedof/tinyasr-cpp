// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/Parallel.h"
#include <cstdlib>
#include <fstream>
#include <algorithm>
#include <iostream>
#include <chrono>
int main(int argc,char** argv){
    if(argc<3||argc>5){std::cerr<<"Usage: tinyasr_native_cli model.tzf mono16k.f32 [language] [stream]\n";return 2;}
    try{
        std::string language;bool streaming=false;for(int i=3;i<argc;++i){if(std::string(argv[i])=="stream"){streaming=true;}else{language=argv[i];}}
        auto recognizer=TinyASR::Recognizer::Load(argv[1],language);if(const auto* t=std::getenv("TINYASR_NATIVE_THREADS")){recognizer.SetExecutor(std::make_shared<TinyASR::Executor>(std::stoul(t)));}
        std::ifstream in(argv[2],std::ios::binary);if(!in){throw std::runtime_error("Cannot read PCM");}
        std::vector<float> audio;float v;while(in.read(reinterpret_cast<char*>(&v),4)){audio.push_back(v);}
        if(!in.eof()||in.gcount()){throw std::runtime_error("Invalid PCM");}
        const auto start=std::chrono::steady_clock::now();std::vector<TinyASR::Token> result;
        if(streaming){
            auto stream=recognizer.StartStream();
            for(std::size_t p=0;p<audio.size();p+=1600){auto tokens=stream.Push(std::span<const float>(audio).subspan(p,std::min<std::size_t>(1600,audio.size()-p)));result.insert(result.end(),tokens.begin(),tokens.end());}
            auto tail=stream.Finish();result.insert(result.end(),tail.begin(),tail.end());
            std::cerr<<"Retained samples "<<stream.BufferedSamples()<<"; feature frames "<<stream.BufferedFeatureFrames()<<"\n";
        }else{result=recognizer.Recognize(audio);}
        for(auto token:result){std::cout<<token.id<<" "<<token.frame<<" "<<token.logProbability<<"\n";}
        std::cout<<recognizer.JoinPieces(result)<<"\n";
        std::cerr<<"Native greedy "<<recognizer.Language()<<": "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"s\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<"\n";return 1;}
}
