// kNoBound: class bounds that never fire, for tests that are not about the owed guarantee.
#pragma once
#include "../../src/sage/sage.h"
static const llama_sage::class_bounds kNoBound{~uint64_t(0), ~uint64_t(0), ~uint64_t(0)};
