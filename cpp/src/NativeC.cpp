// SPDX-License-Identifier: Apache-2.0
// Native implementation of upstream C ABI; no Rust linkage.
#include "tinyasr.h"
#include "tinylid.h"
#include "tinyasr/ZapRecognizer.h"
#include "tinyasr/TinyLid.h"
#include "tinyasr/TinyPar.h"
#include "tinyasr/Parallel.h"
#include "tinyasr/Tzf.h"
#include "tinyasr/Vad.h"
#include <algorithm>
#include <array>
#include <cstdlib>
#include <cmath>
#include <cctype>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iterator>
#include <locale>
#include <map>
#include <mutex>
#include <sstream>
#include <variant>
namespace {
using namespace TinyASR;
using Bytes=std::vector<std::uint8_t>;
using Src=std::variant<Bytes,std::filesystem::path>;
std::string Str(const char* s){return s?s:"";}
std::string Trim(std::string s){while(!s.empty()&&std::isspace(static_cast<unsigned char>(s.front()))){s.erase(s.begin());}while(!s.empty()&&std::isspace(static_cast<unsigned char>(s.back()))){s.pop_back();}return s;}
void Err(char* o,size_t n,std::string_view s){if(o&&n){auto l=std::min(n-1,s.size());std::memcpy(o,s.data(),l);o[l]=0;}}
Bytes Read(const char* p){if(!p){throw std::runtime_error("Missing file path");}std::ifstream f(std::filesystem::u8path(p),std::ios::binary);if(!f){throw std::runtime_error("Cannot open file");}return Bytes((std::istreambuf_iterator<char>(f)),{});}
std::span<const float> Audio(const float* p,size_t n){return p?std::span<const float>(p,n):std::span<const float>{};}
std::string Lower(std::string s){for(auto& c:s){if(c=='_'){c='-';}if(c>='A'&&c<='Z'){c=static_cast<char>(c-'A'+'a');}}return s;}
std::vector<std::string> Split(const char* c){std::vector<std::string> v;auto s=Str(c);while(!s.empty()){auto j=s.find(',');auto k=Trim(s.substr(0,j));if(!k.empty()){v.push_back(k);}if(j==std::string::npos){break;}s.erase(0,j+1);}return v;}
void Quote(std::ostream& o,std::string_view s){o<<'"';constexpr char hex[]="0123456789abcdef";for(unsigned char c:s){if(c=='"'||c=='\\'){o<<'\\'<<static_cast<char>(c);}else if(c==10){o<<"\\n";}else if(c<32){o<<"\\u00"<<hex[c>>4]<<hex[c&15];}else{o<<static_cast<char>(c);}}o<<'"';}
std::ostringstream Json(){std::ostringstream o;o.imbue(std::locale::classic());o<<std::fixed<<std::setprecision(2);return o;}
void Words(std::ostream& o,std::span<const Text::Word> w){o<<'[';bool first=true;for(auto& a:w){if(!first){o<<',';}first=false;o<<"{\"text\":";Quote(o,a.text);o<<",\"start\":"<<a.start<<",\"end\":"<<a.end;if(a.join){o<<",\"join\":true";}o<<'}';}o<<']';}
std::string Events(std::span<const SessionEvent> es){auto o=Json();o<<'[';bool first=true;for(auto& e:es){if(!first){o<<',';}first=false;o<<"{\"type\":";switch(e.type){
 case SessionEventType::Commit:o<<"\"commit\",\"words\":";Words(o,e.words);break;
 case SessionEventType::Replace:o<<"\"replace\",\"words\":";Words(o,e.words);break;
 case SessionEventType::Partial:o<<"\"partial\",\"open\":";Words(o,e.open);o<<",\"tail\":";Words(o,e.tail);break;
 case SessionEventType::Eou:o<<"\"eou\",\"at\":"<<std::setprecision(2)<<e.at<<",\"p\":"<<std::setprecision(3)<<e.probability<<std::setprecision(2);break;}o<<'}';}o<<']';return o.str();}
template<class S>void Context(S& s,const char* t,const char* d,const char* c,float score){std::array<ContextSource,3> src{{{Str(t),2.F},{Str(c),1.3F},{Str(d),1.F}}};s.SetContext(src,score);}
}
using namespace TinyASR;
struct tinyasr_models{
 Src source;Bytes vad;std::shared_ptr<const TinyPar> para;std::shared_ptr<Executor> executor;std::vector<std::string> langs;uint32_t chunk=0;mutable std::mutex mutex;mutable std::map<std::string,std::shared_ptr<Recognizer>> cache;
 tinyasr_models(Src s,Bytes v):source(std::move(s)),vad(std::move(v)){
  Vad::FromOnnx(vad);
  auto tzf=std::visit([](const auto& x){if constexpr(std::is_same_v<std::decay_t<decltype(x)>,Bytes>){return Tzf::Parse(x);}else{return Tzf::ParseFile(x);}},source);
  langs=Recognizer::ModelLanguages(tzf);if(langs.empty()){throw std::runtime_error("No model languages");}chunk=Model(langs.front().c_str())->ChunkMs();if(auto bytes=std::get_if<Bytes>(&source)){Bytes empty;bytes->swap(empty);}}
 std::shared_ptr<Recognizer> Model(const char* l)const{
  auto req=Lower(Trim(Str(l)));if(req.empty()||req.find(',')!=std::string::npos){throw std::runtime_error("Exactly one language required");}
  auto i=std::find_if(langs.begin(),langs.end(),[&](auto& s){return Lower(s)==req;});
  if(i==langs.end()){i=std::find_if(langs.begin(),langs.end(),[&](auto& l){auto s=Lower(l);return s.substr(0,s.find('-'))==req;});}
  if(i==langs.end()){throw std::runtime_error("Requested language is not in model");}
  std::lock_guard guard(mutex);auto j=cache.find(*i);if(j!=cache.end()){return j->second;}
  auto m=cache.empty()?std::make_shared<Recognizer>(std::visit([&](const auto& x){if constexpr(std::is_same_v<std::decay_t<decltype(x)>,Bytes>){return Recognizer::Parse(x,*i);}else{return Recognizer::Load(x,*i);}},source)):std::make_shared<Recognizer>(cache.begin()->second->WithLanguage(*i));m->SetExecutor(executor);cache.emplace(*i,m);return m;}
};
struct tinyasr_session{std::string lang,out;LiveSession value;};
struct tinyasr_file{std::string lang,out;FileTranscription value;};
struct TinylidModel{TinyLid value;std::shared_ptr<Executor> executor;};
extern "C" {
uint32_t tinyasr_version(){return 10;}
tinyasr_models* tinyasr_load(const uint8_t* a,size_t an,const uint8_t* v,size_t vn,char* err,size_t en){
 try{Err(err,en,"");if(!a||!v){throw std::runtime_error("Null model");}return new tinyasr_models(Bytes(a,a+an),Bytes(v,v+vn));}catch(const std::exception& e){Err(err,en,e.what());return nullptr;}catch(...){Err(err,en,"Model load error");return nullptr;}}
tinyasr_models* tinyasr_load_file(const char* a,const char* v,char* err,size_t en){
 try{Err(err,en,"");if(!a||!v){throw std::runtime_error("Null path");}return new tinyasr_models(std::filesystem::u8path(a),Read(v));}catch(const std::exception& e){Err(err,en,e.what());return nullptr;}catch(...){Err(err,en,"Model load error");return nullptr;}}
int tinyasr_set_para(tinyasr_models* m,const uint8_t* p,size_t n,char* err,size_t en){if(!m){return 0;}try{Err(err,en,"");if(!p){m->para.reset();}else{m->para=std::make_shared<TinyPar>(TinyPar::Parse({p,n}));}return 1;}catch(const std::exception& e){Err(err,en,e.what());return 0;}catch(...){Err(err,en,"Invalid TPAR4");return 0;}}
int tinyasr_set_para_file(tinyasr_models* m,const char* p,char* err,size_t en){if(!m){return 0;}try{Err(err,en,"");if(!p||!*p){m->para.reset();}else{m->para=std::make_shared<TinyPar>(TinyPar::Load(std::filesystem::u8path(p)));}return 1;}catch(const std::exception& e){Err(err,en,e.what());return 0;}catch(...){Err(err,en,"Invalid TPAR4");return 0;}}
void tinyasr_free(tinyasr_models* m){delete m;}
uint32_t tinyasr_chunk_ms(const tinyasr_models* m){return m?m->chunk:0;}
uint32_t tinyasr_lang_count(const tinyasr_models* m){return m?static_cast<uint32_t>(m->langs.size()):0;}
const char* tinyasr_lang(const tinyasr_models* m,uint32_t i){return m&&i<m->langs.size()?m->langs[i].c_str():nullptr;}
void tinyasr_set_threads(tinyasr_models* m,uint32_t n){if(!m){return;}try{std::lock_guard guard(m->mutex);m->executor=n>1?std::make_shared<Executor>(n):nullptr;for(auto& [lang,model]:m->cache){model->SetExecutor(m->executor);}}catch(...){}}
void tinyasr_set_parallel_for(tinyasr_models* m,tinyasr_parallel_for fn,void* user,uint32_t n){if(!m){return;}try{std::lock_guard guard(m->mutex);m->executor=fn&&n>1?std::make_shared<Executor>(n,[fn,user](size_t count,const ParallelTask& f){fn(user,count,[](void* ctx,size_t i){(*static_cast<const ParallelTask*>(ctx))(i);},const_cast<ParallelTask*>(&f));}):nullptr;for(auto& [lang,model]:m->cache){model->SetExecutor(m->executor);}}catch(...){}}

tinyasr_session* tinyasr_session_new(const tinyasr_models* m,const char* lang,double (*clock)(),uint32_t beam,int low,char* err,size_t en){
 if(!m){return nullptr;}try{Err(err,en,"");auto model=m->Model(lang);SessionOptions o;o.beam=beam?beam:4;o.lowCpu=low!=0;if(clock){o.clock=clock;}auto session=model->StartSession(m->vad,o);session.SetParagraph(m->para);return new tinyasr_session{model->Language(),{},std::move(session)};}catch(const std::exception& e){Err(err,en,e.what());return nullptr;}catch(...){Err(err,en,"Session error");return nullptr;}}
const char* tinyasr_session_push(tinyasr_session* s,const float* p,size_t n){if(!s){return nullptr;}try{s->out=Events(s->value.Push(Audio(p,n)));return s->out.c_str();}catch(...){return nullptr;}}
const char* tinyasr_session_finish(tinyasr_session* s){if(!s){return nullptr;}try{s->out=Events(s->value.Finish());return s->out.c_str();}catch(...){return nullptr;}}
const char* tinyasr_session_lang(const tinyasr_session* s){return s?s->lang.c_str():nullptr;}
void tinyasr_session_set_context(tinyasr_session* s,const char* t,const char* d,const char* c,float score){if(s){try{Context(s->value,t,d,c,score);}catch(...){}}}
void tinyasr_session_free(tinyasr_session* s){delete s;}
tinyasr_file* tinyasr_file_new(const tinyasr_models* m,const char* lang,uint32_t beam,char* err,size_t en){if(!m){return nullptr;}try{Err(err,en,"");auto model=m->Model(lang);auto file=model->StartFile(m->vad,beam?beam:4);file.SetParagraph(m->para);return new tinyasr_file{model->Language(),{},std::move(file)};}catch(const std::exception& e){Err(err,en,e.what());return nullptr;}catch(...){Err(err,en,"File error");return nullptr;}}
void tinyasr_file_set_context(tinyasr_file* f,const char* t,const char* d,const char* c,float score){if(f){try{Context(f->value,t,d,c,score);}catch(...){}}}
void tinyasr_file_push(tinyasr_file* f,const float* p,size_t n){if(f){try{f->value.Push(Audio(p,n));}catch(...){}}}
void tinyasr_file_finish(tinyasr_file* f){if(f){try{f->value.Finish();}catch(...){}}}
const char* tinyasr_file_lang(const tinyasr_file* f){return f?f->lang.c_str():nullptr;}
const char* tinyasr_file_next(tinyasr_file* f){if(!f){return nullptr;}try{auto w=f->value.Next();if(!w){return nullptr;}auto o=Json();Words(o,*w);f->out=o.str();return f->out.c_str();}catch(...){return nullptr;}}
float tinyasr_file_progress(const tinyasr_file* f){if(!f){return -1;}auto d=f->value.Duration();return d>0?std::min(1.0F,f->value.Position()/d):1;}
float tinyasr_file_position(const tinyasr_file* f){return f?f->value.Position():-1;}
void tinyasr_file_free(tinyasr_file* f){delete f;}
TinylidModel* tinylid_load(const uint8_t* m,size_t n){if(!m){return nullptr;}try{return new TinylidModel{TinyLid::Parse({m,n}),{}};}catch(...){return nullptr;}}
void tinylid_free(TinylidModel* m){delete m;}
uint32_t tinylid_num_languages(const TinylidModel* m){return m?static_cast<uint32_t>(m->value.Languages().size()):0;}
const char* tinylid_language(const TinylidModel* m,uint32_t i){return m&&i<m->value.Languages().size()?m->value.Languages()[i].c_str():nullptr;}
int32_t tinylid_predict(const TinylidModel* m,const float* a,size_t n,uint32_t rate,int32_t exact,float* out){if(!m||!a||!out){return -1;}try{auto p=m->value.PredictResampled({a,n},rate,exact?LidMode::Exact:LidMode::Fast,false);if(p.empty()){return -1;}std::copy(p.begin(),p.end(),out);return 0;}catch(...){return -1;}}
void tinylid_set_threads(TinylidModel* m,uint32_t n){if(!m){return;}try{m->executor=n>1?std::make_shared<Executor>(n):nullptr;m->value.SetExecutor(m->executor);}catch(...){}}
void tinylid_set_parallel_for(TinylidModel* m,tinylid_parallel_for fn,void* user,uint32_t n){if(!m){return;}try{m->executor=fn&&n>1?std::make_shared<Executor>(n,[fn,user](size_t count,const ParallelTask& f){fn(user,count,[](void* ctx,size_t i){(*static_cast<const ParallelTask*>(ctx))(i);},const_cast<ParallelTask*>(&f));}):nullptr;m->value.SetExecutor(m->executor);}catch(...){}}

int32_t tinylid_predict_parallel(const TinylidModel* m,const float* a,size_t n,uint32_t r,int32_t e,float* p){if(!m||!a||!p){return -1;}try{auto probs=m->value.PredictResampled({a,n},r,e?LidMode::Exact:LidMode::Fast,true);if(probs.empty()){return -1;}std::copy(probs.begin(),probs.end(),p);return 0;}catch(...){return -1;}}
int32_t tinylid_detect(const TinylidModel* m,const float* a,size_t n,const char* cand,char* out,size_t len,float* prob){if(out&&len){*out=0;}if(!m||!a||!out||!len){return -1;}try{auto d=m->value.Detect({a,n},Split(cand));if(!d){return 0;}if(d->first.size()>=len){return -1;}Err(out,len,d->first);if(prob){*prob=d->second;}return 1;}catch(...){return -1;}}
int32_t tinylid_restrict(const TinylidModel* m,const float* p,const char* langs,float* out){if(!m||!p||!out){return -1;}try{auto a=m->value.Restrict({p,m->value.Languages().size()},Split(langs));std::copy(a.begin(),a.end(),out);return 0;}catch(...){return -1;}}
int32_t tinylid_set_vad(TinylidModel* m,const uint8_t* v,size_t n){if(!m||!v){return -1;}try{m->value.SetVad({v,n});return 0;}catch(...){return -1;}}
int64_t tinylid_speech(const TinylidModel* m,const float* a,size_t n,float* out){if(!m||!a||!out){return -1;}try{auto ranges=m->value.SpeechRanges({a,n});if(!ranges){return -1;}std::size_t at=0;for(auto [s,e]:*ranges){std::memmove(out+at,a+s,(e-s)*sizeof(float));at+=e-s;}return static_cast<int64_t>(at);}catch(...){return -1;}}
int32_t tinylid_log_mel(const TinylidModel* m,const float* a,size_t n,uint32_t r,float* out){if(!m||!a||!out||r<1000||r>768000){return -1;}try{auto in=std::span<const float>(a,std::min<std::size_t>(n,30ULL*r+1024));auto resized=TinyLid::Resample(in,r,16000);auto mel=m->value.LogMel30s(resized);std::copy(mel.begin(),mel.end(),out);return 0;}catch(...){return -1;}}
#ifdef __wasm__
uint8_t* tinylid_alloc(size_t len){return static_cast<uint8_t*>(std::malloc(len));}
void tinylid_dealloc(uint8_t* p,size_t){std::free(p);}
#endif
}
