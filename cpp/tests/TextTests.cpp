// SPDX-License-Identifier: Apache-2.0
// Cases derived from upstream src/text.rs tests, plus native Unicode timing checks.
#include "tinyasr/Text.h"
#include <iostream>
#include <cmath>
#include <stdexcept>
using namespace TinyASR::Text;
std::string U(std::u8string_view x){return{reinterpret_cast<const char*>(x.data()),x.size()};}
void Check(bool b,const char* what){if(!b){throw std::runtime_error(what);}}
TimedPiece W(std::string text){TimedPiece p;p.text=std::move(text);return p;}
TimedPiece Three(std::u8string_view a,std::u8string_view b,std::u8string_view c){
    TimedPiece p;p.text=U(a)+U(b)+U(c);p.start=1;p.end=2;p.lastSpoken=2;
    p.timings={{0,1},{a.size(),1.6},{a.size()+b.size(),2}};return p;
}
std::string Join(const std::vector<TimedPiece>& ws){std::string out;for(auto& w:ws){if(!out.empty()){out+=' ';}out+=w.text;}return out;}
int main(){
    try{
        auto th=Since({Three(u8"แล้ว",u8"ลูก",u8"เห็บ")},1.5);Check(th.size()==1&&th[0].text==U(u8"ลูกเห็บ")&&th[0].join,"Thai context cut");
        auto zh=Since({Three(u8"我",u8"哋",u8"去")},1.5);auto result=Split(std::move(zh),Units::Character);Check(result.size()==2&&result[0].text==U(u8"哋")&&result[0].start==1.6&&result[1].text==U(u8"去"),"Chinese timed units");
        Check(Since({Three(u8"spa",u8"zier",u8"en")},1.5).empty(),"Spaced words drop");
        Check(Since({Three(u8"안",u8"녕",u8"하")},1.5).empty(),"Hangul words drop");
        Check(Since({Three(u8"ก",u8"ิน",u8"ข้าว")},1.5).front().text==U(u8"ข้าว"),"Thai vowel sign");
        Check(Join(BalanceQuotes({W(U(u8"фильм")),W(U(u8"»Одиссея«")),W(U(u8"собрал"))}))==U(u8"фильм «Одиссея» собрал"),"Quote correction");
        Check(Join(BalanceQuotes({W(U(u8"Проект")),W(U(u8"«Кто")),W(U(u8"сверху"))}))==U(u8"Проект Кто сверху"),"Quote dropping");
        Check(Cap("20th")=="20th"&&Cap(U(u8"«привет»"))==U(u8"«Привет»"),"Capitalization");
        Check(Norm(U(u8"ΟΣ!"))==U(u8"ος")&&Norm(U(u8"سلام، ۱۲"))==U(u8"سلام۱۲"),"Unicode normalization");
        Rules ru;ru.code="ru";Rules chinese;chinese.code="zh";chinese.ends=U(u8"。？！");chinese.trim=U(u8"，、；：");
        Check(IsEnd(U(u8"конец.»"),ru)&&IsEnd(U(u8"да?"),ru)&&!IsEnd(U(u8"так,"),ru),"Russian end");
        Check(IsEnd(U(u8"好的。"),chinese)&&!IsEnd(U(u8"好的。"),ru)&&TrimTrail(U(u8"然后，"),chinese)==U(u8"然后"),"Chinese marks");
        std::vector<std::string> pieces={U(u8"▁سلا"),U(u8"م"),"."};std::vector<TinyASR::Token> tokens={{0,24,0},{1,32,0},{2,40,0}};
        auto words=Words(pieces,tokens);Check(words.size()==1&&words[0].text==U(u8"سلام.")&&std::abs(words[0].lastSpoken-1.28)<1e-12,"Persian token join and punctuation time");
        auto spans=Spans(words,0,[](auto){return std::optional<bool>{};});Check(spans.size()==1&&std::abs(spans[0].first-0.64F)<1e-6F&&std::abs(spans[0].second-1.0F)<1e-6F,"Word spans");
        std::cout<<"Native multilingual text tests passed\n";
    }catch(const std::exception&e){std::cerr<<e.what()<<'\n';return 1;}
}
