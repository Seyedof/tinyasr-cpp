// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/TinyPar.h"
#include <array>
#include <fstream>
#include <iomanip>
#include <iostream>
int main(int argc,char** argv){
 try{
  bool rejected=false;try{TinyASR::TinyPar::Parse({});}catch(const std::runtime_error&){rejected=true;}if(!rejected){return 1;}
  if(argc==1){return 0;}if(argc!=4){return 2;}
  auto model=TinyASR::TinyPar::Load(argv[1]);std::ifstream f(argv[2]);std::vector<std::string> s;std::string line;while(std::getline(f,line)){s.push_back(line);}
  auto p=model.Predict(s,{},argv[3]);for(auto a:p){std::cout<<std::setprecision(9)<<a[0]<<" "<<a[1]<<" "<<a[2]<<'\n';}
  std::vector<std::vector<TinyASR::Text::Word>> pieces;for(auto& text:s){pieces.push_back({{text,0,1,false}});}
  auto out=model.FormatAll(std::move(pieces),argv[3]);for(auto& w:out){std::cout<<(w.text=="\n"?"1":w.text=="\n\n"?"2":"0");}std::cout<<'\n';
  return 0;
 }catch(const std::exception& e){std::cerr<<e.what();return 3;}
}
