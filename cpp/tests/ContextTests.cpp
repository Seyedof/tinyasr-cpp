// SPDX-License-Identifier: Apache-2.0
#include "tinyasr/Context.h"
#include "tinyasr/Text.h"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <stdexcept>
void Check(bool b,const char* message){if(!b){throw std::runtime_error(message);}}
int main(){
    try{
        using namespace TinyASR;
        auto graph=ContextGraph::FromTokenSequences(std::vector<std::vector<std::uint32_t>>{{10,20,30}},64,1.5F);
        auto [s1,d1]=graph.Step(0,10);auto [s2,d2]=graph.Step(s1,20);auto [s3,d3]=graph.Step(s2,30);auto [s4,d4]=graph.Step(s3,99);
        Check(std::abs(d1+d2+d3+d4+graph.Finalize(s4)-4.5F)<1e-6F,"Complete bonus");
        auto [p,d]=graph.Step(s2,99);Check(std::abs(d1+d2+d+graph.Finalize(p))<1e-6F,"Abandoned-prefix refund");
        Check(std::abs(d1+d2+graph.Finalize(s2))<1e-6F,"EOF refund");
        const auto marker=Text::Utf8(0x2581);
        std::vector<std::string> pieces={"<blk>",marker+"the",marker+"channel",marker+"official",marker+"hello",marker+"video",marker+"t","iny","as","r",marker+"z","ap","<eou>","form","er"};
        std::vector<std::uint32_t> ids(pieces.size());std::iota(ids.begin(),ids.end(),0);
        std::vector<ContextSource> sources={{"TinyASR",2.0F},{"hello the official channel video about Zapformer https://t.me/test",1.0F}};
        auto extracted=ExtractPhrases(pieces,ids,sources,10);
        Check(std::find(extracted.begin(),extracted.end(),"TinyASR")!=extracted.end(),"Keep rare title");
        Check(std::find(extracted.begin(),extracted.end(),"Zapformer")!=extracted.end(),"Keep rare name");
        Check(std::find(extracted.begin(),extracted.end(),"channel")==extracted.end(),"Drop common one-token words");
        Check(ContextGraph::FromSources(pieces,ids,sources,0).has_value(),"Construct context graph");
        std::cout<<"Context extraction and exact partial-prefix refund tests passed\n";
    }catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
