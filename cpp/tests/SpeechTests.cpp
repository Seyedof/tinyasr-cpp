// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/SpeechTimeline.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <algorithm>
#include <array>
void Check(bool b,const char* what){if(!b){throw std::runtime_error(what);}}
int main(int argc,char** argv){
    try{
        std::vector<float> pcm(125*640,1);
        std::vector<std::uint8_t> voice(125,0);
        std::fill(voice.begin()+35,voice.begin()+45,1);
        std::fill(voice.begin()+100,voice.begin()+110,1);
        auto result=TinyASR::CompressSpeech(pcm,voice,7);
        Check(result.frameMap.front()==17&&result.frameMap.back()==131,"Long silence trimming");
        Check(result.audio.size()==result.frameMap.size()*640+12800,"Tail padding");
        auto minimal=TinyASR::CompressSpeech(std::vector<float>(640,1),std::array<std::uint8_t,1>{1},4);
        Check(minimal.frameMap.size()==9&&minimal.frameMap[0]==4&&minimal.audio[0]==0&&minimal.audio[8*640]==1,"Leading pad");
        if(argc==4){
            std::ifstream f(argv[1],std::ios::binary);std::vector<std::uint8_t> model((std::istreambuf_iterator<char>(f)),{});
            std::ifstream a(argv[2],std::ios::binary);std::vector<float> audio;float v;while(a.read(reinterpret_cast<char*>(&v),4)){audio.push_back(v);}
            std::ifstream r(argv[3],std::ios::binary);std::vector<std::uint8_t> expected((std::istreambuf_iterator<char>(r)),{});
            auto vad=TinyASR::Vad::FromOnnx(model);TinyASR::SpeechTimeline timeline(std::move(vad));std::vector<std::uint8_t> flags;
            for(std::size_t p=0;p<audio.size();p+=1013){auto next=timeline.Push(std::span<const float>(audio).subspan(p,std::min<std::size_t>(1013,audio.size()-p)));flags.insert(flags.end(),next.begin(),next.end());}
            auto tail=timeline.Finish();flags.insert(flags.end(),tail.begin(),tail.end());
            Check(flags==expected,"Incremental native VAD flags differ");Check(timeline.BufferedSamples()<512,"Timeline buffer not bounded");
            std::cout<<flags.size()<<" VAD frame flags match upstream\n";
        }
        std::cout<<"Speech timeline tests passed\n";
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
