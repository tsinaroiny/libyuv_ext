cmake_minimum_required(VERSION 3.16)
project(libyuv_ext_workspace LANGUAGES C CXX)

option(LYE_ENABLE_LIBYUV_UNLIMITED_DATA
       "Build libyuv with -DLIBYUV_UNLIMITED_DATA for exact limited-range UB coefficients"
       OFF)
option(LYE_BUILD_TESTS "Build libyuv_ext unit tests" ON)
option(LYE_BUILD_BENCHMARK "Build libyuv_ext 1080p benchmark" ON)

if(LYE_ENABLE_LIBYUV_UNLIMITED_DATA)
  add_compile_definitions(LIBYUV_UNLIMITED_DATA)
endif()

if(LYE_BUILD_TESTS)
  enable_testing()
endif()

# Upstream libyuv submodule (kept 100% unmodified).
set(UNIT_TEST OFF CACHE BOOL "Disable upstream libyuv gtest unit tests" FORCE)
add_subdirectory(libyuv)

# RGB24-centric 1-step conversion extension library.
add_subdirectory(libyuv_ext)
