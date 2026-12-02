#pragma once
// Continuum fork (THE-FORK-ON-SAGE.md lane 1): the host calls a virtual region needs, one adapter per OS holding only
// the calls (host_posix.cpp, host_windows.cpp; CMake selects one). The logic that uses them is region.cpp, once.
#include <cstddef>

namespace llama_paging::host {

// The host's page: the unit a region is rounded to and the OS commits on first write.
size_t page();

// `bytes` of anonymous memory, reserved and readable as zeros, committed page by page on first write; nullptr when the
// host refuses the reservation.
void * map_anonymous(size_t bytes);

// Whether the host commits an anonymous mapping page by page on first write (POSIX) or charges it in full at
// reservation (Windows' commit charge).
bool commits_on_write();

// Return a mapping made by map_anonymous.
void unmap(void * base, size_t bytes);

} // namespace llama_paging::host
