// host: what the machine is, and what the OS lets a thread ask for. The interface the worker set reads; one adapter per
// OS (apple.cpp, linux.cpp, windows.cpp) holds only the calls that differ, selected by CMake (sources.cmake), never by
// an #ifdef in logic. Nothing in continuum-sage mirrors this: Rust's tokio runtime hides the core classes from the
// engine, and the fork's workers must place work on them like an OS scheduler.
#pragma once

#include <cstddef>

namespace llama_sage {

// How many logical cores of each class. A host with one class reports everything as `performance`.
struct core_classes {
    size_t performance = 0;
    size_t efficiency  = 0;
};

// The thread quality of service a task's urgency asks for.
enum class qos { interactive, initiated, utility };

namespace host {

core_classes read_core_classes();   // the owner calls it ONCE and passes the result to the worker set
void         set_thread_qos(qos q); // the calling thread

} // namespace host
} // namespace llama_sage
