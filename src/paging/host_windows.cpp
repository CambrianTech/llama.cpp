// Continuum fork: host.h on Windows. VirtualAlloc'd pages are zero-filled and take physical memory on first touch
// (the commit is a charge against the page file, not a physical allocation).
#include "host.h"

#define WIN32_LEAN_AND_MEAN
#include <windows.h>

namespace llama_paging::host {

size_t page() {
    SYSTEM_INFO info;
    GetSystemInfo(&info);
    return static_cast<size_t>(info.dwAllocationGranularity);
}

void * map_anonymous(size_t bytes) {
    return VirtualAlloc(nullptr, bytes, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
}

bool commits_on_write() {
    return false;
}

void unmap(void * base, size_t) {
    VirtualFree(base, 0, MEM_RELEASE);
}

} // namespace llama_paging::host
