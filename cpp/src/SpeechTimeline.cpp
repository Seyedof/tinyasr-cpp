// SPDX-License-Identifier: Apache-2.0
// Native file/session VAD frame rules and pause compression from upstream src/file.rs and src/session.rs.
#include "tinyasr/SpeechTimeline.h"
#include <algorithm>
#include <cmath>
#include <stdexcept>
namespace TinyASR {
SpeechTimeline::SpeechTimeline(Vad vad,float on,float off):m_vad(std::move(vad)),m_on(on),m_off(off){
    if(!std::isfinite(on)||!std::isfinite(off)||off<0||on>1||off>on){throw std::invalid_argument("Invalid VAD thresholds");}
}
std::vector<std::uint8_t> SpeechTimeline::Push(std::span<const float> pcm){
    if(m_finished){return{};}
    m_pending.insert(m_pending.end(),pcm.begin(),pcm.end());
    const auto n=m_base+m_pending.size();std::vector<std::uint8_t> out;
    while((m_frame+1)*SpeechFrameSamples<=n){
        const auto end=(m_frame+1)*SpeechFrameSamples;
        while(m_vadDone+Vad::Chunk<=end){
            const auto offset=m_vadDone-m_base;const auto p=m_vad.Predict(m_state,std::span<const float,Vad::Chunk>(m_pending.data()+offset,Vad::Chunk));
            m_voiced=p>m_on||(m_voiced&&p>m_off);m_vadDone+=Vad::Chunk;
        }
        out.push_back(m_voiced?1:0);++m_frame;
    }
    const auto drop=m_vadDone-m_base;
    if(drop){m_pending.erase(m_pending.begin(),m_pending.begin()+drop);m_base=m_vadDone;}
    return out;
}
std::vector<std::uint8_t> SpeechTimeline::Finish(){
    if(m_finished){return{};}
    const auto remainder=(m_base+m_pending.size())%SpeechFrameSamples;
    std::vector<std::uint8_t> out;
    if(remainder){std::vector<float> pad(SpeechFrameSamples-remainder);out=Push(pad);}
    m_finished=true;return out;
}
std::size_t SpeechTimeline::BufferedSamples()const noexcept{return m_pending.size();}
CompressedSpeech CompressSpeech(std::span<const float> pcm,std::span<const std::uint8_t> voiced,std::int64_t firstFrame){
    const auto n=pcm.size()/SpeechFrameSamples;auto voice=[&](std::size_t i){return i<voiced.size()&&voiced[i]!=0;};
    std::size_t first=n;for(std::size_t i=0;i<n;++i){if(voice(i)){first=i;break;}}
    std::vector<std::size_t> keep;
    for(std::size_t i=0;i<n;){
        if(voice(i)){keep.push_back(i++);continue;}
        std::size_t j=i;while(j<n&&!voice(j)){++j;}
        const bool lead=first==n||i<first;
        for(std::size_t k=i;k<j;++k){
            const bool ok=lead?j-k<=25:(j-i<=40||k-i<20||j-k<=20);
            if(ok||(j==n&&k-i<20)){keep.push_back(k);}
        }
        i=j;
    }
    std::size_t pad=0;if(first!=n){const auto before=static_cast<std::size_t>(std::lower_bound(keep.begin(),keep.end(),first)-keep.begin());pad=before<8?8-before:0;}
    CompressedSpeech result;
    result.audio.resize(pad*SpeechFrameSamples);
    result.frameMap.resize(pad,firstFrame+static_cast<std::int64_t>(keep.empty()?0:keep.front()));
    for(auto k:keep){
        auto frame=pcm.subspan(k*SpeechFrameSamples,SpeechFrameSamples);
        result.audio.insert(result.audio.end(),frame.begin(),frame.end());
        result.frameMap.push_back(firstFrame+static_cast<std::int64_t>(k));
    }
    result.audio.resize(result.audio.size()+12800);return result;
}
}
