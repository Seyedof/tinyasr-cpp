// SPDX-License-Identifier: Apache-2.0
// Native file/session VAD frame rules and pause compression from upstream src/file.rs and src/session.rs.
#pragma once
#include "tinyasr/Vad.h"
#include <cstdint>
#include <span>
#include <vector>
namespace TinyASR {
inline constexpr std::size_t SpeechFrameSamples=640;
class SpeechTimeline {
public:
    SpeechTimeline(Vad vad,float on=0.5F,float off=0.35F);
    std::vector<std::uint8_t> Push(std::span<const float> pcm);
    std::vector<std::uint8_t> Finish();
    std::size_t BufferedSamples()const noexcept;
private:
    Vad m_vad;
    VadState m_state;
    float m_on,m_off;
    bool m_voiced=false,m_finished=false;
    std::vector<float> m_pending;
    std::size_t m_base=0,m_vadDone=0,m_frame=0;
};
struct CompressedSpeech {
    std::vector<float> audio;
    std::vector<std::int64_t> frameMap;
};
CompressedSpeech CompressSpeech(std::span<const float> pcm,std::span<const std::uint8_t> voiced,std::int64_t firstFrame=0);
}
