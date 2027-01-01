// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/Parallel.h"
#include <cstdlib>
#include <algorithm>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <array>
std::string Q(const std::string& text){
    std::string out="\"";constexpr char hex[]="0123456789abcdef";for(unsigned char c:text){
        if(c=='"'||c=='\\'){out+='\\';out+=static_cast<char>(c);}else if(c<32){out+="\\u00";out+=hex[c>>4];out+=hex[c&15];}else{out+=static_cast<char>(c);}}
    return out+'"';
}
void Words(std::span<const TinyASR::Text::Word> words){
    std::cout<<'[';bool first=true;for(auto& w:words){if(!first){std::cout<<',';}first=false;
        std::cout<<"{\"text\":"<<Q(w.text)<<",\"start\":"<<std::setprecision(9)<<w.start<<",\"end\":"<<w.end;
        if(w.join){std::cout<<",\"join\":true";}std::cout<<'}';}
    std::cout<<']';
}
void Events(const std::vector<TinyASR::SessionEvent>& events){
    std::cout<<'[';bool first=true;
    for(auto& e:events){if(!first){std::cout<<',';}first=false;
        switch(e.type){
            case TinyASR::SessionEventType::Commit:std::cout<<"{\"type\":\"commit\",\"words\":";Words(e.words);break;
            case TinyASR::SessionEventType::Replace:std::cout<<"{\"type\":\"replace\",\"words\":";Words(e.words);break;
            case TinyASR::SessionEventType::Partial:std::cout<<"{\"type\":\"partial\",\"open\":";Words(e.open);std::cout<<",\"tail\":";Words(e.tail);break;
            case TinyASR::SessionEventType::Eou:std::cout<<"{\"type\":\"eou\",\"at\":"<<std::setprecision(9)<<e.at<<",\"p\":"<<e.probability;break;
        }std::cout<<'}';
    }std::cout<<"]\n";
}
int main(int argc,char** argv){
    if(argc!=5){std::cerr<<"Usage: tinyasr_session_cli model vad language mono16k.f32\n";return 2;}
    try{
        auto model=TinyASR::Recognizer::Load(argv[1],argv[3]);if(const auto* t=std::getenv("TINYASR_NATIVE_THREADS")){model.SetExecutor(std::make_shared<TinyASR::Executor>(std::stoul(t)));}std::ifstream vad(argv[2],std::ios::binary);if(!vad){throw std::runtime_error("Cannot open VAD");}
        std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(vad)),{});TinyASR::SessionOptions options;
        // Deterministic comparison mode: no wall-clock based CPU fallback.
        options.clock=[](){return 0.0;};options.lowCpu=true;options.beam=4;
        auto session=model.StartSession(bytes,options);std::ifstream input(argv[4],std::ios::binary);if(!input){throw std::runtime_error("Cannot open PCM");}
        std::array<float,1600> data;
        while(input){input.read(reinterpret_cast<char*>(data.data()),sizeof(data));auto n=input.gcount();if(n%sizeof(float)){throw std::runtime_error("Invalid PCM");}
            if(n){Events(session.Push(std::span<const float>(data.data(),static_cast<std::size_t>(n)/sizeof(float))));}}
        Events(session.Finish());Events(session.Finish());Events(session.Push(data));
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
