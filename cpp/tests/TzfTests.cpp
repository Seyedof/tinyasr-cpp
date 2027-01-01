// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Tzf.h"
#include <algorithm>
#include <array>
#include <bit>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <iterator>
#include <numeric>
#include <stdexcept>
using namespace TinyASR;
void Check(bool ok,const char* message){if(!ok){throw std::runtime_error(message);}}
struct Hash {
    std::uint64_t value=14695981039346656037ULL;
    void AddByte(std::uint8_t b){value=(value^b)*1099511628211ULL;}
    template<class T> void Add(T v){for(std::size_t i=0;i<sizeof(T);++i){AddByte(static_cast<std::uint8_t>(v>>(8*i)));}}
    void String(const std::string& s){Add<std::uint64_t>(s.size());for(unsigned char c:s){AddByte(c);}}
};
std::uint64_t Digest(Tzf model) {
    Hash h;
    for(const auto& [key,value]:model.Config()){h.String(key);h.Add(std::bit_cast<std::uint32_t>(value));}
    for(const auto& [key,value]:model.Text()){h.String(key);h.String(value);}
    for(const auto& p:model.Pieces()){h.String(p);}
    auto names=model.TensorNames();
    for(const auto& key:names) {
        auto t=model.Take(key);
        h.String(key);h.Add<std::uint64_t>(t.dimensions.size());
        std::size_t n=1;
        for(auto d:t.dimensions){h.Add<std::uint64_t>(d);n*=d;}
        if(!n){continue;}
        std::vector<std::size_t> samples={0,n/2,n-1};
        samples.erase(std::unique(samples.begin(),samples.end()),samples.end());
        for(auto p:samples){
            float v;
            if(auto q=std::get_if<QuantizedWeights>(&t.data)){const auto k=n/t.dimensions[0];v=q->Value(p/k,p%k);}
            else{v=std::get<std::vector<float>>(t.data).at(p);}
            h.Add(std::bit_cast<std::uint32_t>(v));
        }
    }
    return h.value;
}
int main(int argc,char** argv){
    try{
        bool rejected=false;
        try{auto t=Tzf::Parse(std::array<std::uint8_t,4>{'T','Z','F','7'});}
        catch(const std::runtime_error&){rejected=true;}
        Check(rejected,"Truncated model accepted");
        if(argc==3){
            auto model=Tzf::ParseFile(argv[1]);
            const auto names=model.TensorNames();
            std::cout<<names.size()<<" tensors, "<<model.Pieces().size()<<" pieces\n";
            const auto disk=Digest(std::move(model));
            std::ifstream input(argv[1],std::ios::binary);
            std::vector<std::uint8_t> bytes((std::istreambuf_iterator<char>(input)),{});
            const auto memory=Digest(Tzf::Parse(bytes));
            const auto expected=std::stoull(argv[2],nullptr,16);
            std::cout<<"Disk: "<<std::hex<<disk<<"; memory: "<<memory<<"; oracle: "<<expected<<'\n';
            Check(memory==disk&&disk==expected,"TZF parity mismatch");
            bytes.resize(bytes.size()/2);rejected=false;
            try{auto t=Tzf::Parse(bytes);}catch(const std::runtime_error&){rejected=true;}
            Check(rejected,"Truncated real model accepted");
        }
        std::cout<<"TZF tests passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
