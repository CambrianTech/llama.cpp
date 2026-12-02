include(${PROJECT_SOURCE_DIR}/src/sage/sources.cmake)
llama_build_and_test(sage/test-sage.cpp sage/test-state.cpp sage/test-stream.cpp sage/test-intake.cpp sage/test-run_queue.cpp sage/test-workers.cpp sage/test-classes.cpp sage/test-component.cpp ${LLAMA_SAGE_SOURCES}  NAME test-sage  LABEL behavior  LINK Threads::Threads)
# The scaling measurement: built, not a test (a throughput number depends on the host).
add_executable(bench-sage sage/bench-sage.cpp ${LLAMA_SAGE_SOURCES})
target_compile_features(bench-sage PRIVATE cxx_std_17)
target_link_libraries(bench-sage PRIVATE Threads::Threads)
