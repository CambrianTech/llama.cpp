// CHECK: the one assertion of the llama_sage tests (fails the binary with file:line).
#pragma once
#include <cstdio>
#include <cstdlib>
#define CHECK(cond) do { if (!(cond)) { fprintf(stderr, "%s:%d: %s\n", __FILE__, __LINE__, #cond); exit(1); } } while (0)
