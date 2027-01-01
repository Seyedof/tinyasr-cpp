// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/TinyLid.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <iomanip>
#ifdef TINYASR_LID_ORACLE
#include "tinyasr/Recognition.h"
#endif
int main(int argc,char** argv){
 if(argc!=3){return 2;}
 try{
  std::ifstream f(argv[2],std::ios::binary|std::ios::ate);auto n=f.tellg();if(n<0||n%4){return 2;}std::vector<float>a(static_cast<std::size_t>(n)/4);f.seekg(0);f.read(reinterpret_cast<char*>(a.data()),n);
#ifdef TINYASR_LID_ORACLE
  std::ifstream m(argv[1],std::ios::binary);std::vector<std::uint8_t>bytes((std::istreambuf_iterator<char>(m)),{});TinyASR::LanguageIdentifier model(bytes);auto p=model.Predict(a,16000,false,false);
#else
  auto model=TinyASR::TinyLid::Load(argv[1]);auto p=model.Predict(a);
#endif
  auto langs=model.Languages();for(std::size_t i=0;i<p.size();++i){std::cout<<langs[i]<<" "<<std::setprecision(9)<<p[i]<<'\n';}
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
