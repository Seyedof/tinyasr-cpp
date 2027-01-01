// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/Parallel.h"
#include <cstdlib>
#include <fstream>
#include <array>
#include <iostream>
#include <iomanip>
#include <iterator>
#include <algorithm>
#include <chrono>
std::string Quote(const std::string& text){
    std::string out="\"";constexpr char hex[]="0123456789abcdef";
    for(unsigned char c:text){
        if(c=='"'||c=='\\'){out+='\\';out+=static_cast<char>(c);}
        else if(c<32){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}
        else{out+=static_cast<char>(c);}
    }
    return out+'"';
}
int main(int argc,char** argv){
    if(argc<5||argc>7){std::cerr<<"Usage: tinyasr_file_cli model.tzf silero_vad.onnx language mono16k.f32 [beam] [context-title]\n";return 2;}
    try{
        auto model=TinyASR::Recognizer::Load(argv[1],argv[3]);if(const auto* t=std::getenv("TINYASR_NATIVE_THREADS")){model.SetExecutor(std::make_shared<TinyASR::Executor>(std::stoul(t)));}std::ifstream vad(argv[2],std::ios::binary);
        if(!vad){throw std::runtime_error("Cannot read VAD model");}std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(vad)),{});
        auto file=model.StartFile(bytes,argc>=6?std::stoul(argv[5]):4);if(argc==7){std::array<TinyASR::ContextSource,1> sources{{{argv[6],2.0F}}};file.SetContext(sources); }std::ifstream pcm(argv[4],std::ios::binary);if(!pcm){throw std::runtime_error("Cannot read PCM");}
        auto drain=[&](){while(auto piece=file.Next()){
            std::cout<<'[';bool first=true;
            for(const auto& word:*piece){if(!first){std::cout<<',';}first=false;
                std::cout<<"{\"text\":"<<Quote(word.text)<<",\"start\":"<<std::setprecision(9)<<word.start<<",\"end\":"<<word.end;
                if(word.join){std::cout<<",\"join\":true";}std::cout<<'}';}
            std::cout<<"]\n";
        }};
        std::array<float,16000> buffer;
        const auto start=std::chrono::steady_clock::now();
        while(pcm){pcm.read(reinterpret_cast<char*>(buffer.data()),sizeof(buffer));auto n=pcm.gcount();
            if(n%sizeof(float)){throw std::runtime_error("Invalid PCM");}
            file.Push(std::span<const float>(buffer.data(),static_cast<std::size_t>(n)/sizeof(float)));drain();}
        if(!pcm.eof()){throw std::runtime_error("PCM read failed");}
        file.Finish();drain();
        std::cerr<<"Native file: "<<std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count()<<"s; position "<<file.Position()<<", duration "<<file.Duration()<<"\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
