// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Kernels.h"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>
void Check(bool b,const char* message){if(!b){throw std::runtime_error(message);}}
int main(int argc,char** argv){
    try{
        using namespace TinyASR;
        constexpr std::size_t n=13,k=48,m=5,g=16;
        std::vector<float> a(m*k),bias(n);
        for(std::size_t i=16;i<a.size();++i){a[i]=(static_cast<float>(i*17%113)-56.0F)/23.0F;}
        for(std::size_t j=0;j<n;++j){bias[j]=static_cast<float>(j)/31.0F;}
        std::vector<float> results;
        for(unsigned bits:{4,8}){
            QuantizedWeights q{bits,g,k};
            q.codes.resize(bits==4?n*k/2:n*k);
            q.scales.resize(n*k/g);
            for(std::size_t j=0;j<n;++j){
                for(std::size_t p=0;p<k;++p){
                    auto i=j*k+p;
                    if(bits==4){
                        unsigned code=(j*7+p*3)%16;
                        q.codes[i/2]|=static_cast<std::uint8_t>(code<<(4*(i%2)));
                    }else{q.codes[i]=static_cast<std::uint8_t>((j*19+p*11)%255);}
                }
                for(std::size_t c=0;c<k/g;++c){q.scales[j*k/g+c]=static_cast<float>((j*3+c*2)%11+1)/43.0F;}
            }
            Linear matrix(TensorWeights{{n,k},q},bias);
            auto v=matrix.Apply(a,m);
            auto wide=matrix.Apply(a,m,Precision::Integer16);
            auto f=matrix.Apply(a,m,Precision::Float);
            float narrowError=0,wideError=0;
            for(std::size_t i=0;i<v.size();++i){
                narrowError=std::max(narrowError,std::abs(v[i]-f[i]));
                wideError=std::max(wideError,std::abs(wide[i]-f[i]));
            }
            Check(wideError<narrowError,"16-bit activation should improve approximation on fixture");
            results.insert(results.end(),v.begin(),v.end());
        }
        if(argc==2){
            std::ifstream input(argv[1],std::ios::binary);Check(bool(input),"Cannot open upstream reference");
            float error=0;
            for(auto result:results){
                float expected;
                Check(bool(input.read(reinterpret_cast<char*>(&expected),4)),"Reference truncated");
                error=std::max(error,std::abs(result-expected));
            }
            Check(input.peek()==EOF,"Extra reference values");
            std::cout<<"Integer GEMM scalar parity "<<results.size()<<" outputs, max abs error "<<error<<'\n';
            Check(error<=0.0001F,"Upstream GEMM mismatch");
        }
        std::cout<<"Kernel tests passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
