// SPDX-License-Identifier: Apache-2.0
#include "tinyasr.h"
#include "tinylid.h"
#include <fstream>
#include <iostream>
#include <iterator>
#include <string>
#include <vector>
#include <array>
#include <memory>
int main(int argc,char** argv){
 if(tinyasr_version()!=10||tinyasr_lang_count(nullptr)||tinyasr_chunk_ms(nullptr)||tinyasr_file_progress(nullptr)!=-1||tinylid_num_languages(nullptr)){return 1;}
 std::array<char,512> err{};std::array<uint8_t,4> bad{};
 if(tinyasr_load(bad.data(),bad.size(),bad.data(),bad.size(),err.data(),err.size())||!err[0]||tinylid_load(bad.data(),bad.size())){return 2;}
 if(argc==1){return 0;}if(argc!=5&&argc!=6){return 3;}
 auto model=std::unique_ptr<tinyasr_models,decltype(&tinyasr_free)>(tinyasr_load_file(argv[1],argv[2],err.data(),err.size()),tinyasr_free);
 if(!model){std::cerr<<err.data();return 4;}
 if(!tinyasr_lang_count(model.get())||!tinyasr_chunk_ms(model.get())||tinyasr_session_new(model.get(),nullptr,nullptr,0,0,err.data(),err.size())||tinyasr_file_new(model.get(),"x,y",4,err.data(),err.size())){return 5;}
 if(argc==6&&!tinyasr_set_para_file(model.get(),argv[5],err.data(),err.size())){std::cerr<<err.data();return 9;}
 auto f=std::unique_ptr<tinyasr_file,decltype(&tinyasr_file_free)>(tinyasr_file_new(model.get(),argv[3],4,err.data(),err.size()),tinyasr_file_free);
 if(!f){std::cerr<<err.data();return 6;}
 if(std::string(tinyasr_file_lang(f.get()))!=argv[3]){return 7;}
 std::ifstream input(argv[4],std::ios::binary);std::array<float,9600> buf{};
 // A file/session retains native weights independently of model handle lifetime.
 model.reset();
 while(input){input.read(reinterpret_cast<char*>(buf.data()),sizeof(buf));auto n=input.gcount();if(n){tinyasr_file_push(f.get(),buf.data(),static_cast<size_t>(n)/sizeof(float));while(auto p=tinyasr_file_next(f.get())){std::cout<<p<<'\n';}}}
 tinyasr_file_finish(f.get());while(auto p=tinyasr_file_next(f.get())){std::cout<<p<<'\n';}
 return tinyasr_file_progress(f.get())==1?0:8;
}
