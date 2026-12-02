// qos: a unit of work's class floor, highest first: what it is, which decides where and when it runs.
// Mirrors continuum-flow `Qos` (core/continuum-flow/src/qos.rs: Background < Utility < Work < Interactive; GCD's model).
// A component declares its class; `urgency` (priority.h) is its need WITHIN the class. The host's thread QoS and the
// worker set's core-class routing both read this one enum.
#pragma once

#include <cstdint>

namespace llama_sage {

enum class qos : uint8_t {
    Background  = 0,   // work nobody waits on now: dreams, training, consolidation
    Utility     = 1,   // fills what the classes above leave: ambient thought, perception, exams
    Work        = 2,   // an owner's own work in progress: a resident's act on her card
    Interactive = 3,   // someone is waiting on the answer
};

} // namespace llama_sage
