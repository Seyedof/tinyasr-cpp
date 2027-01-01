// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
namespace TinyASR {
struct Token {
    std::uint32_t id,frame;
    float logProbability;
};
}
