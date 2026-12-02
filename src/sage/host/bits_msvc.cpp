// MSVC (THE-FORK-ON-SAGE.md, host adapters): bit scan reverse; 32-bit targets scan the high word, then the low.
// Codex's measured MSVC build of b902a87d failed C3861 on __builtin_clzll; this is his scan, moved into its adapter.
#include "bits.h"

#include <intrin.h>

namespace llama_sage::host {

int highest_bit(uint64_t bits) {
    unsigned long index;
#if defined(_M_X64) || defined(_M_ARM64)
    _BitScanReverse64(&index, bits);
    return static_cast<int>(index);
#else
    const auto high = static_cast<unsigned long>(bits >> 32);
    if (high != 0) {
        _BitScanReverse(&index, high);
        return static_cast<int>(index) + 32;
    }
    _BitScanReverse(&index, static_cast<unsigned long>(bits));
    return static_cast<int>(index);
#endif
}

} // namespace llama_sage::host
