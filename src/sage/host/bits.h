#pragma once
// The one bit scan the run queue picks with: the highest set bit of a non-empty word. The compiler's own instruction
// lives in its adapter (bits_gnu.cpp, bits_msvc.cpp), chosen by sources.cmake; C++17 has no portable one.
#include <cstdint>

namespace llama_sage::host {

// The index of the highest set bit; `bits` is never 0 (every caller has excluded an empty bitmap).
int highest_bit(uint64_t bits);

} // namespace llama_sage::host
