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

# Upstream libyuv submodule (kept 100% unmodified; legacy AArch64 toolchains
# lacking I8MM/DotProd/SVE2 are bridged transparently in the build tree).
set(UNIT_TEST OFF CACHE BOOL "Disable upstream libyuv gtest unit tests" FORCE)
include("${CMAKE_CURRENT_SOURCE_DIR}/cmake/bridge_upstream_libyuv.cmake")
lye_add_upstream_libyuv()

# RGB24-centric 1-step conversion extension library.
add_subdirectory(libyuv_ext)
