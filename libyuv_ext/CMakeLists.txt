cmake_minimum_required(VERSION 3.16)
project(libyuv_ext LANGUAGES C CXX)

include(CheckCXXSourceCompiles)
include(CheckCXXSymbolExists)
include(CTest)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

set(lye_inc_dir ${CMAKE_CURRENT_SOURCE_DIR}/include)
set(lye_src_dir ${CMAKE_CURRENT_SOURCE_DIR}/src)
set(lye_tst_dir ${CMAKE_CURRENT_SOURCE_DIR}/test)

# Probe upstream libyuv public headers so future upstream native APIs are
# automatically adopted without modifying libyuv_ext caller code.
set(_lye_libyuv_inc_dir "${CMAKE_CURRENT_SOURCE_DIR}/../libyuv/include")
if(EXISTS "${_lye_libyuv_inc_dir}/libyuv/convert_argb.h")
  set(CMAKE_REQUIRED_INCLUDES "${_lye_libyuv_inc_dir}")
  check_cxx_symbol_exists(YUY2ToRGB24Matrix "libyuv/convert_argb.h"
                          LYE_HAS_UPSTREAM_YUY2TORGB24MATRIX)
  check_cxx_symbol_exists(UYVYToRGB24Matrix "libyuv/convert_argb.h"
                          LYE_HAS_UPSTREAM_UYVYTORGB24MATRIX)
  check_cxx_symbol_exists(I400ToRGB24Matrix "libyuv/convert_argb.h"
                          LYE_HAS_UPSTREAM_I400TORGB24MATRIX)
  check_cxx_symbol_exists(J400ToRGB24 "libyuv/convert_argb.h"
                          LYE_HAS_UPSTREAM_J400TORGB24)
  check_cxx_symbol_exists(RGB24ToI420Matrix "libyuv/convert.h"
                          LYE_HAS_UPSTREAM_RGB24TOI420MATRIX)
  check_cxx_symbol_exists(RGB24ToNV21Matrix "libyuv/convert_from_argb.h"
                          LYE_HAS_UPSTREAM_RGB24TONV21MATRIX)
  check_cxx_symbol_exists(I400ToNV12 "libyuv/convert.h"
                          LYE_HAS_UPSTREAM_I400TONV12)
  check_cxx_symbol_exists(RGB24ToYUY2Matrix "libyuv/convert_from_argb.h"
                          LYE_HAS_UPSTREAM_RGB24TOYUY2MATRIX)
  check_cxx_symbol_exists(RGB24ToUYVYMatrix "libyuv/convert_from_argb.h"
                          LYE_HAS_UPSTREAM_RGB24TOUYVYMATRIX)
  check_cxx_symbol_exists(RGB24ToI400Matrix "libyuv/convert.h"
                          LYE_HAS_UPSTREAM_RGB24TOI400MATRIX)
  unset(CMAKE_REQUIRED_INCLUDES)
endif()

set(lye_common_sources
  ${lye_src_dir}/convert_nv12.cc
  ${lye_src_dir}/convert_rgb24.cc
  ${lye_src_dir}/kernels_c.cc
)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" lye_arch_lower)
set(lye_arch_sources "")
set(lye_feature_defs "")

if(NOT MSVC)
  if(lye_arch_lower MATCHES "^(aarch64|arm64)")
    list(APPEND lye_arch_sources ${lye_src_dir}/kernels_neon64.cc)

    set(_old_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.2-a+dotprod")
    check_cxx_source_compiles("
int main() {
  asm volatile(\"udot v0.4s, v1.16b, v2.16b\" ::: \"v0\");
  return 0;
}
" LYE_CAN_COMPILE_NEON_DOTPROD)

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.5-a+sve2")
    check_cxx_source_compiles("
int main() {
  asm volatile(\"addhnb z0.b, z1.h, z2.h\" ::: \"z0\");
  return 0;
}
" LYE_CAN_COMPILE_SVE2)

    if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
      set(_lye_sme_flags "-march=armv8.5-a+i8mm+sve2+sme")
    else()
      set(_lye_sme_flags "-march=armv8.5-a+i8mm+sme")
    endif()
    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} ${_lye_sme_flags}")
    check_cxx_source_compiles("
__arm_locally_streaming void func(void) { }
int main() { return 0; }
" LYE_CAN_COMPILE_SME)

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")

    if(LYE_CAN_COMPILE_NEON_DOTPROD)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_neon64_dotprod.cc)
      set_source_files_properties(${lye_src_dir}/kernels_neon64_dotprod.cc
        PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
      list(APPEND lye_feature_defs LYE_HAS_NEON_DOTPROD_KERNELS=1)
    endif()

    if(LYE_CAN_COMPILE_SVE2)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_sve2.cc)
      set_source_files_properties(${lye_src_dir}/kernels_sve2.cc
        PROPERTIES COMPILE_OPTIONS "-march=armv8.5-a+sve2")
      list(APPEND lye_feature_defs LYE_HAS_SVE2_KERNELS=1)
    endif()

    if(LYE_CAN_COMPILE_SME)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_sme.cc)
      set_source_files_properties(${lye_src_dir}/kernels_sme.cc
        PROPERTIES COMPILE_OPTIONS "${_lye_sme_flags}")
      list(APPEND lye_feature_defs LYE_HAS_SME_KERNELS=1)
    endif()
  elseif(lye_arch_lower MATCHES "^arm")
    list(APPEND lye_arch_sources ${lye_src_dir}/kernels_neon32.cc)
    set_source_files_properties(${lye_src_dir}/kernels_neon32.cc
      PROPERTIES COMPILE_OPTIONS "-mfpu=neon")
    list(APPEND lye_feature_defs LYE_HAS_ARM32_NEON_KERNELS=1)
  elseif(lye_arch_lower MATCHES "^(x86_64|amd64|i[3-6]86|x86)$")
    list(APPEND lye_arch_sources ${lye_src_dir}/kernels_x86.cc)
  endif()
endif()

set(lye_strict_warnings "")
if(MSVC)
  list(APPEND lye_strict_warnings /W4 /WX)
else()
  list(APPEND lye_strict_warnings
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror)
endif()

function(lye_configure_target target_name libyuv_target)
  target_include_directories(${target_name}
    PUBLIC
      $<BUILD_INTERFACE:${lye_inc_dir}>
      $<INSTALL_INTERFACE:include>
    PRIVATE
      ${lye_src_dir}
  )
  target_include_directories(${target_name} SYSTEM PUBLIC
    $<BUILD_INTERFACE:${_lye_libyuv_inc_dir}>)
  target_link_libraries(${target_name} PUBLIC ${libyuv_target})
  target_compile_options(${target_name} PRIVATE ${lye_strict_warnings})
  if(lye_feature_defs)
    target_compile_definitions(${target_name} PRIVATE ${lye_feature_defs})
  endif()

  foreach(probe_var
      LYE_HAS_UPSTREAM_YUY2TORGB24MATRIX
      LYE_HAS_UPSTREAM_UYVYTORGB24MATRIX
      LYE_HAS_UPSTREAM_I400TORGB24MATRIX
      LYE_HAS_UPSTREAM_J400TORGB24
      LYE_HAS_UPSTREAM_RGB24TOI420MATRIX
      LYE_HAS_UPSTREAM_RGB24TONV21MATRIX
      LYE_HAS_UPSTREAM_I400TONV12
      LYE_HAS_UPSTREAM_RGB24TOYUY2MATRIX
      LYE_HAS_UPSTREAM_RGB24TOUYVYMATRIX
      LYE_HAS_UPSTREAM_RGB24TOI400MATRIX)
    if(${probe_var})
      target_compile_definitions(${target_name} PRIVATE ${probe_var}=1)
    endif()
  endforeach()
endfunction()

# Static library: links static upstream libyuv.
add_library(yuv_ext STATIC ${lye_common_sources} ${lye_arch_sources})
lye_configure_target(yuv_ext yuv)

# Shared library: links shared upstream libyuv.so (yuv_shared) rather than
# statically embedding a hidden duplicate libyuv.a, so host and libyuv_ext.so
# share a single libyuv::cpu_info_ state and zero ODR duplication, while hidden
# visibility guarantees libyuv_ext.so exports only its lye_* C ABI symbols.
add_library(yuv_ext_shared SHARED ${lye_common_sources} ${lye_arch_sources})
lye_configure_target(yuv_ext_shared yuv_shared)
set_target_properties(yuv_ext_shared PROPERTIES
  OUTPUT_NAME yuv_ext
  C_VISIBILITY_PRESET hidden
  CXX_VISIBILITY_PRESET hidden
  VISIBILITY_INLINES_HIDDEN ON
)
target_compile_definitions(yuv_ext_shared
  PRIVATE LYE_BUILDING_SHARED_LIBRARY
  INTERFACE LYE_USING_SHARED_LIBRARY
)

if(LYE_BUILD_TESTS)
  add_executable(libyuv_ext_test
    ${lye_tst_dir}/test_convert_rgb24.cc
    ${lye_tst_dir}/test_c_abi.c
  )
  target_link_libraries(libyuv_ext_test PRIVATE yuv_ext)
  if(NOT MSVC)
    set_source_files_properties(${lye_tst_dir}/test_c_abi.c
      PROPERTIES COMPILE_OPTIONS "-std=c11;-Wall;-Wextra;-Wpedantic;-Werror")
    set_source_files_properties(${lye_tst_dir}/test_convert_rgb24.cc
      PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wpedantic;-Werror")
  endif()
  add_test(NAME libyuv_ext_test COMMAND libyuv_ext_test)

  add_executable(libyuv_ext_nv12_test
    ${lye_tst_dir}/test_convert_nv12.cc
    ${lye_tst_dir}/test_c_abi.c
  )
  target_link_libraries(libyuv_ext_nv12_test PRIVATE yuv_ext)
  if(NOT MSVC)
    set_source_files_properties(${lye_tst_dir}/test_convert_nv12.cc
      PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wpedantic;-Werror")
  endif()
  add_test(NAME libyuv_ext_nv12_test COMMAND libyuv_ext_nv12_test)

  # Dynamic-library ODR / cpu_info_ sharing / custom-matrix verification.
  add_executable(libyuv_ext_shared_test
    ${lye_tst_dir}/test_convert_rgb24.cc
    ${lye_tst_dir}/test_c_abi.c
  )
  target_link_libraries(libyuv_ext_shared_test PRIVATE yuv_ext_shared)
  add_test(NAME libyuv_ext_shared_test COMMAND libyuv_ext_shared_test)
endif()

if(LYE_BUILD_BENCHMARK)
  add_executable(libyuv_ext_bench ${lye_tst_dir}/bench_convert_rgb24.cc)
  target_link_libraries(libyuv_ext_bench PRIVATE yuv_ext)
  if(NOT MSVC)
    target_compile_options(libyuv_ext_bench PRIVATE -Wall -Wextra -Werror)
  endif()

  add_executable(libyuv_ext_nv12_bench ${lye_tst_dir}/bench_convert_nv12.cc)
  target_link_libraries(libyuv_ext_nv12_bench PRIVATE yuv_ext)
  if(NOT MSVC)
    target_compile_options(libyuv_ext_nv12_bench PRIVATE -Wall -Wextra -Werror)
  endif()
endif()
