cmake_minimum_required(VERSION 3.20)
project(EmmyMoEBench LANGUAGES C CXX)

include(CTest)
option(EMMY_BENCH_CUDA "Build the optional GPU residency cross-check" OFF)
set(EMMY_BENCH_SM "89" CACHE STRING "One CUDA architecture for the optional check")

add_library(emmy_bench_pager STATIC native/pager.c)
target_include_directories(emmy_bench_pager PUBLIC native)
target_compile_features(emmy_bench_pager PUBLIC c_std_11)
set_target_properties(emmy_bench_pager PROPERTIES C_EXTENSIONS OFF)

add_executable(sweep native/sweep.cpp)
target_link_libraries(sweep PRIVATE emmy_bench_pager)
target_compile_features(sweep PRIVATE cxx_std_17)
install(TARGETS sweep RUNTIME DESTINATION bin)

if(EMMY_BENCH_CUDA)
    if(NOT EMMY_BENCH_SM MATCHES "^(86|89|120)$")
        message(FATAL_ERROR "EMMY_BENCH_SM must be 86, 89 or 120")
    endif()
    enable_language(CUDA)
    set(cuda_target sweep-sm${EMMY_BENCH_SM})
    add_executable(${cuda_target} native/sweep.cpp native/coverage.cu)
    target_compile_definitions(${cuda_target} PRIVATE USE_CUDA)
    target_compile_features(${cuda_target} PRIVATE cxx_std_17 cuda_std_17)
    set_target_properties(${cuda_target} PROPERTIES CUDA_ARCHITECTURES "${EMMY_BENCH_SM}")
    target_link_libraries(${cuda_target} PRIVATE emmy_bench_pager)
    install(TARGETS ${cuda_target} RUNTIME DESTINATION bin)
endif()

if(BUILD_TESTING)
    add_executable(pager-test tests/native/pager_test.c)
    target_link_libraries(pager-test PRIVATE emmy_bench_pager)
    add_test(NAME pager-invariants COMMAND pager-test)
    add_test(NAME sweep-io COMMAND ${CMAKE_COMMAND}
        "-DSWEEP=$<TARGET_FILE:sweep>"
        -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/native/sweep_io.cmake")
endif()
