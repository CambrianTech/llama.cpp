// Continuum fork: host.h on POSIX (macOS, Linux). mmap(MAP_ANON) pages are zero-filled on first touch.
#include "host.h"

#include <sys/mman.h>
#include <unistd.h>

namespace llama_paging::host {

size_t page() {
    return static_cast<size_t>(sysconf(_SC_PAGESIZE));
}

void * map_anonymous(size_t bytes) {
    void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANON, -1, 0);
    return base == MAP_FAILED ? nullptr : base;
}

bool commits_on_write() {
    return true;
}

void unmap(void * base, size_t bytes) {
    munmap(base, bytes);
}

} // namespace llama_paging::host
