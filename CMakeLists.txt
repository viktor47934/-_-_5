cmake_minimum_required(VERSION 3.24)

project(work5 LANGUAGES CXX CUDA)

# Language standards

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(CMAKE_CUDA_STANDARD 20)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# CUDA architecture

set(CMAKE_CUDA_ARCHITECTURES 86)

# Dependencies

find_package(CUDAToolkit REQUIRED)
find_package(Eigen3 CONFIG REQUIRED)
find_package(GTest CONFIG REQUIRED)
find_package(benchmark CONFIG REQUIRED)

# Core library

add_library(core INTERFACE)

target_include_directories(core INTERFACE
    ${CMAKE_CURRENT_SOURCE_DIR}/core
)

target_link_libraries(core INTERFACE
    CUDA::cudart
)

# Unit tests

add_executable(tests
    tests/tests.cu
)

target_link_libraries(tests PRIVATE
    core
    Eigen3::Eigen
    GTest::gtest
)

# Benchmarks

add_executable(bench
    benchmarks/bench.cu
)

target_link_libraries(bench PRIVATE
    core
    Eigen3::Eigen
    benchmark::benchmark
)

# CTest

enable_testing()

add_test(
    NAME vector_tests
    COMMAND tests
)