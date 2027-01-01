// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Recognition.h"
#include <algorithm>
#include <array>
#include <fstream>
#include <iostream>
#include <iterator>
void Check(bool ok,const char* message) { if(!ok){throw std::runtime_error(message);} }
int main(int argc,char** argv) {
    try {
        Check(TinyASR::Models::Version()==10,"Unexpected upstream version");
        bool rejected=false;
        try { auto model=TinyASR::Models::Load(std::span<const std::uint8_t>{},std::span<const std::uint8_t>{}); }
        catch(const TinyASR::Error&) { rejected=true; }
        Check(rejected,"Invalid model accepted");
        if(argc==5) {
            auto model=TinyASR::Models::Load(argv[1],argv[2]);
            std::ifstream input(argv[4],std::ios::binary);
            Check(bool(input),"Cannot open PCM");
            std::vector<float> audio;float value;
            while(input.read(reinterpret_cast<char*>(&value),4)) { audio.push_back(value); }
            auto file=model.StartFile(argv[3]);
            std::array<char,1024> error{};
            std::unique_ptr<tinyasr_models,decltype(&tinyasr_free)> rawModel(tinyasr_load_file(argv[1],argv[2],error.data(),error.size()),tinyasr_free);
            Check(bool(rawModel),error.data());
            std::unique_ptr<tinyasr_file,decltype(&tinyasr_file_free)> raw(tinyasr_file_new(rawModel.get(),argv[3],0,error.data(),error.size()),tinyasr_file_free);
            Check(bool(raw),error.data());
            auto drain=[&](){
                for(;;) {
                    auto a=file.Next();auto* b=tinyasr_file_next(raw.get());
                    Check(bool(a)==bool(b),"Piece count mismatch");
                    if(!a){break;}
                    Check(*a==b,"Transcript mismatch");
                    std::cout<<*a<<'\n';
                }
            };
            for(std::size_t pos=0;pos<audio.size();pos+=1600) {
                auto n=std::min<std::size_t>(1600,audio.size()-pos);
                file.Push(std::span<const float>(audio.data()+pos,n));tinyasr_file_push(raw.get(),audio.data()+pos,n);
                drain();
            }
            file.Finish();tinyasr_file_finish(raw.get());drain();
            auto session=model.StartSession(argv[3]);
            std::unique_ptr<tinyasr_session,decltype(&tinyasr_session_free)> rawSession(tinyasr_session_new(rawModel.get(),argv[3],nullptr,0,0,error.data(),error.size()),tinyasr_session_free);
            Check(bool(rawSession),error.data());
            for(std::size_t pos=0;pos<audio.size();pos+=1600) {
                auto n=std::min<std::size_t>(1600,audio.size()-pos);
                auto result=session.Push(std::span<const float>(audio.data()+pos,n));
                auto* expected=tinyasr_session_push(rawSession.get(),audio.data()+pos,n);
                Check(result==(expected?expected:""),"Streaming parity mismatch");
            }
            auto result=session.Finish();auto* expected=tinyasr_session_finish(rawSession.get());
            Check(result==(expected?expected:""),"Streaming finish mismatch");
            bool invalidLanguage=false;
            try {auto invalid=model.StartFile("fa,en");}
            catch(const TinyASR::Error&) {invalidLanguage=true;}
            Check(invalidLanguage,"Multiple languages accepted");
            std::cout<<"File and streaming C++ adapter vs direct upstream C ABI: exact JSON parity\n";
        }
        std::cout<<"Oracle tests passed\n";
    } catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
