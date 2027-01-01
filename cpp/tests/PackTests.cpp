// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/Tzf.h"
#include "tinyasr/Parallel.h"
#include <iostream>
#include <fstream>
#include <chrono>
#include <iomanip>
int main(int argc,char** argv){
 if(argc<2||argc>3){return 2;}
 try{
  auto tzf=TinyASR::Tzf::ParseFile(argv[1]);auto langs=TinyASR::Recognizer::ModelLanguages(tzf);
  auto model=TinyASR::Recognizer::Load(argv[1],langs.at(0));model.SetExecutor(std::make_shared<TinyASR::Executor>(4));
  std::vector<float> pcm;if(argc==3){std::ifstream f(argv[2],std::ios::binary);float a;while(f.read(reinterpret_cast<char*>(&a),sizeof(a))){pcm.push_back(a);}}
  for(auto& lang:langs){auto variant=model.WithLanguage(lang);if(variant.Language()!=lang){return 3;}std::cout<<lang;
   if(!pcm.empty()){auto tokens=variant.Recognize(pcm);std::cout<<" "<<tokens.size()<<" "<<variant.JoinPieces(tokens);}
   std::cout<<'\n';}
  return 0;
 }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
