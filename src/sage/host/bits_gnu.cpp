// GCC and Clang (THE-FORK-ON-SAGE.md, host adapters): count leading zeros.
#include "bits.h"

namespace llama_sage::host {

int highest_bit(uint64_t bits) {
    return 63 - __builtin_clzll(bits);
}

} // namespace llama_sage::host
