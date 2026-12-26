cmake_minimum_required(VERSION 3.16)
project(libyuv_ext LANGUAGES C CXX)

include(CheckCXXSourceCompiles)
include(CheckCXXSymbolExists)
include(CTest)

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 11)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
  set(CMAKE_CXX_EXTENSIONS OFF)
endif()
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
  check_cxx_symbol_exists(UYVYToI400 "libyuv/convert.h"
                          LYE_HAS_UPSTREAM_UYVYTOI400)
  check_cxx_symbol_exists(YUY2ToI400 "libyuv/convert.h"
                          LYE_HAS_UPSTREAM_YUY2TOI400)
  unset(CMAKE_REQUIRED_INCLUDES)
endif()

set(lye_common_sources
  ${lye_src_dir}/convert_i400.cc
  ${lye_src_dir}/convert_nv12.cc
  ${lye_src_dir}/convert_rgb24.cc
  ${lye_src_dir}/kernels_any.cc
  ${lye_src_dir}/kernels_c.cc
)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" lye_arch_lower)
set(lye_arch_sources "")
set(lye_feature_defs "")

if(lye_arch_lower MATCHES "^(x86_64|amd64|i[3-6]86|x86)$")
  list(APPEND lye_arch_sources
    ${lye_src_dir}/kernels_x86.cc
    ${lye_src_dir}/kernels_win.cc
  )
  if(NOT MSVC)
    set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    check_cxx_source_compiles("
__attribute__((target(\"avxvnni,avx2\")))
void lye_probe_avxvnni(void) {
  asm volatile(\"%{vex%} vpdpbusd %%ymm1,%%ymm2,%%ymm0\" ::: \"xmm0\");
}
int main() { return 0; }
" LYE_CAN_COMPILE_AVXVNNI)
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")
    if(LYE_CAN_COMPILE_AVXVNNI)
      list(APPEND lye_feature_defs LYE_HAS_AVXVNNI_KERNELS=1)
    endif()
  endif()
elseif(NOT MSVC)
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

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.2-a+i8mm")
    check_cxx_source_compiles("
int main() {
  asm volatile(\"usmmla v0.4s, v1.16b, v2.16b\" ::: \"v0\");
  asm volatile(\"sudot v0.4s, v1.16b, v2.4b[0]\" ::: \"v0\");
  return 0;
}
" LYE_CAN_COMPILE_NEON_I8MM)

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

    if(LYE_CAN_COMPILE_NEON_I8MM)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_neon64_i8mm.cc)
      set_source_files_properties(${lye_src_dir}/kernels_neon64_i8mm.cc
        PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+i8mm")
      list(APPEND lye_feature_defs LYE_HAS_NEON_I8MM_KERNELS=1)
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
  elseif(lye_arch_lower MATCHES "^riscv64")
    set(_old_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=rv64gcv")
    check_cxx_source_compiles("
#include <riscv_vector.h>
int main() {
  return (int)__riscv_vsetvl_e8m1(16);
}
" LYE_CAN_COMPILE_RVV)
    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")
    if(LYE_CAN_COMPILE_RVV)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_rvv.cc)
      set_source_files_properties(${lye_src_dir}/kernels_rvv.cc
        PROPERTIES COMPILE_OPTIONS "-march=rv64gcv")
      list(APPEND lye_feature_defs LYE_HAS_RVV_KERNELS=1)
    endif()
  elseif(lye_arch_lower MATCHES "^loongarch64")
    set(_old_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -mlsx")
    check_cxx_source_compiles("
int main() {
  __asm__ volatile(\"vadd.w \$vr0, \$vr1, \$vr1\" ::: \"\$vr0\");
  return 0;
}
" LYE_CAN_COMPILE_LSX)

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -mlasx")
    check_cxx_source_compiles("
int main() {
  __asm__ volatile(\"xvadd.w \$xr0, \$xr1, \$xr1\" ::: \"\$xr0\");
  return 0;
}
" LYE_CAN_COMPILE_LASX)

    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")

    if(LYE_CAN_COMPILE_LSX)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_lsx.cc)
      set_source_files_properties(${lye_src_dir}/kernels_lsx.cc
        PROPERTIES COMPILE_OPTIONS "-mlsx")
      list(APPEND lye_feature_defs LYE_HAS_LSX_KERNELS=1)
    endif()
    if(LYE_CAN_COMPILE_LASX)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_lasx.cc)
      set_source_files_properties(${lye_src_dir}/kernels_lasx.cc
        PROPERTIES COMPILE_OPTIONS "-mlasx")
      list(APPEND lye_feature_defs LYE_HAS_LASX_KERNELS=1)
    endif()
  elseif(lye_arch_lower MATCHES "^wasm")
    set(_old_req_flags "${CMAKE_REQUIRED_FLAGS}")
    set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -msimd128")
    check_cxx_source_compiles("
#include <wasm_simd128.h>
int main() {
  v128_t a = wasm_i8x16_splat(1);
  return wasm_i8x16_extract_lane(a, 0);
}
" LYE_CAN_COMPILE_WASMSIMD)
    set(CMAKE_REQUIRED_FLAGS "${_old_req_flags}")
    set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")
    if(LYE_CAN_COMPILE_WASMSIMD)
      list(APPEND lye_arch_sources ${lye_src_dir}/kernels_wasm.cc)
      set_source_files_properties(${lye_src_dir}/kernels_wasm.cc
        PROPERTIES COMPILE_OPTIONS "-msimd128")
      list(APPEND lye_feature_defs LYE_HAS_WASMSIMD_KERNELS=1)
    endif()
  endif()
endif()

foreach(_lye_disable_opt
    LIBYUV_DISABLE_LSX
    LIBYUV_DISABLE_LASX
    LIBYUV_DISABLE_WASMSIMD)
  if(${_lye_disable_opt})
    list(APPEND lye_feature_defs ${_lye_disable_opt}=1)
  endif()
endforeach()

set(lye_strict_warnings "")
if(MSVC)
  list(APPEND lye_strict_warnings /W4 /WX)
else()
  list(APPEND lye_strict_warnings
    -Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror)
endif()

if(DEFINED BUILD_SHARED_LIBS)
  if(BUILD_SHARED_LIBS)
    set(_lye_default_static OFF)
    set(_lye_default_shared ON)
  else()
    set(_lye_default_static ON)
    set(_lye_default_shared OFF)
  endif()
else()
  set(_lye_default_static ON)
  set(_lye_default_shared ON)
endif()

option(LYE_BUILD_STATIC "Build static libyuv_ext library (yuv_ext)"
       ${_lye_default_static})
option(LYE_BUILD_SHARED "Build shared libyuv_ext library (yuv_ext_shared)"
       ${_lye_default_shared})
set(LYE_LIBYUV_TARGET "" CACHE STRING
    "Optional external libyuv target (static for yuv_ext, shared for yuv_ext_shared)")

if(NOT LYE_BUILD_STATIC AND NOT LYE_BUILD_SHARED)
  message(FATAL_ERROR
    "At least one of LYE_BUILD_STATIC or LYE_BUILD_SHARED must be ON.")
endif()

function(lye_configure_target target_name libyuv_target)
  target_include_directories(${target_name}
    PUBLIC
      $<BUILD_INTERFACE:${lye_inc_dir}>
      $<INSTALL_INTERFACE:include>
    PRIVATE
      ${lye_src_dir}
  )
  if(EXISTS "${_lye_libyuv_inc_dir}/libyuv/convert_argb.h")
    target_include_directories(${target_name} SYSTEM PUBLIC
      $<BUILD_INTERFACE:${_lye_libyuv_inc_dir}>)
  endif()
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
      LYE_HAS_UPSTREAM_RGB24TOI400MATRIX
      LYE_HAS_UPSTREAM_UYVYTOI400
      LYE_HAS_UPSTREAM_YUY2TOI400)
    if(${probe_var})
      target_compile_definitions(${target_name} PRIVATE ${probe_var}=1)
    endif()
  endforeach()
endfunction()

# Static library: links static upstream libyuv (or caller-injected target).
if(LYE_BUILD_STATIC)
  if(LYE_LIBYUV_TARGET)
    set(_lye_static_libyuv "${LYE_LIBYUV_TARGET}")
  else()
    set(_lye_static_libyuv yuv)
  endif()
  add_library(yuv_ext STATIC ${lye_common_sources} ${lye_arch_sources})
  lye_configure_target(yuv_ext ${_lye_static_libyuv})
endif()

# Shared library: must link a shared upstream libyuv (yuv_shared or injected
# shared target), never statically embedding a hidden duplicate libyuv.a copy,
# so host and libyuv_ext.so share a single libyuv::cpu_info_ state with zero
# ODR duplication while hidden visibility exports only the 15 lye_* C symbols.
if(LYE_BUILD_SHARED)
  if(LYE_LIBYUV_TARGET)
    set(_lye_shared_libyuv "${LYE_LIBYUV_TARGET}")
  else()
    set(_lye_shared_libyuv yuv_shared)
  endif()
  if(TARGET ${_lye_shared_libyuv})
    get_target_property(_lye_libyuv_type ${_lye_shared_libyuv} TYPE)
    if(_lye_libyuv_type STREQUAL "STATIC_LIBRARY")
      message(FATAL_ERROR
        "LYE_BUILD_SHARED=ON cannot link static target '${_lye_shared_libyuv}' "
        "into libyuv_ext.so: statically bundling libyuv inside libyuv_ext.so "
        "duplicates libyuv::cpu_info_ and causes ODR hazards. Supply a SHARED "
        "libyuv target via LYE_LIBYUV_TARGET or set LYE_BUILD_SHARED=OFF.")
    endif()
  endif()
  add_library(yuv_ext_shared SHARED ${lye_common_sources} ${lye_arch_sources})
  lye_configure_target(yuv_ext_shared ${_lye_shared_libyuv})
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
  # On ELF toolchains (Linux / Android NDK / QNX), prevent static runtime
  # archives (e.g. Android libc++abi.a under ANDROID_STL=c++_static) from
  # leaking internal symbols into libyuv_ext.so, locking exports to lye_*.
  if(NOT APPLE AND NOT WIN32)
    target_link_options(yuv_ext_shared PRIVATE
      "-Wl,--exclude-libs,ALL"
      "-Wl,--version-script=${CMAKE_CURRENT_SOURCE_DIR}/libyuv_ext.map"
    )
    set_property(TARGET yuv_ext_shared APPEND PROPERTY LINK_DEPENDS
      "${CMAKE_CURRENT_SOURCE_DIR}/libyuv_ext.map")
  endif()
endif()

if(LYE_BUILD_STATIC)
  set(_lye_primary_target yuv_ext)
else()
  set(_lye_primary_target yuv_ext_shared)
endif()

if(LYE_BUILD_TESTS)
  add_executable(libyuv_ext_test
    ${lye_tst_dir}/test_convert_rgb24.cc
    ${lye_tst_dir}/test_c_abi.c
  )
  target_link_libraries(libyuv_ext_test PRIVATE ${_lye_primary_target})
  if(lye_feature_defs)
    target_compile_definitions(libyuv_ext_test PRIVATE ${lye_feature_defs})
  endif()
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
  target_link_libraries(libyuv_ext_nv12_test PRIVATE ${_lye_primary_target})
  if(lye_feature_defs)
    target_compile_definitions(libyuv_ext_nv12_test PRIVATE ${lye_feature_defs})
  endif()
  if(NOT MSVC)
    set_source_files_properties(${lye_tst_dir}/test_convert_nv12.cc
      PROPERTIES COMPILE_OPTIONS "-Wall;-Wextra;-Wpedantic;-Werror")
  endif()
  add_test(NAME libyuv_ext_nv12_test COMMAND libyuv_ext_nv12_test)

  if(LYE_BUILD_SHARED)
    # Dynamic-library ODR / cpu_info_ sharing / custom-matrix verification.
    add_executable(libyuv_ext_shared_test
      ${lye_tst_dir}/test_convert_rgb24.cc
      ${lye_tst_dir}/test_c_abi.c
    )
    target_link_libraries(libyuv_ext_shared_test PRIVATE yuv_ext_shared)
    if(lye_feature_defs)
      target_compile_definitions(libyuv_ext_shared_test PRIVATE ${lye_feature_defs})
    endif()
    add_test(NAME libyuv_ext_shared_test COMMAND libyuv_ext_shared_test)
  endif()
endif()

if(LYE_BUILD_BENCHMARK)
  add_executable(libyuv_ext_bench ${lye_tst_dir}/bench_convert_rgb24.cc)
  target_link_libraries(libyuv_ext_bench PRIVATE ${_lye_primary_target})
  if(lye_feature_defs)
    target_compile_definitions(libyuv_ext_bench PRIVATE ${lye_feature_defs})
  endif()
  if(NOT MSVC)
    target_compile_options(libyuv_ext_bench PRIVATE -Wall -Wextra -Werror)
  endif()

  add_executable(libyuv_ext_nv12_bench ${lye_tst_dir}/bench_convert_nv12.cc)
  target_link_libraries(libyuv_ext_nv12_bench PRIVATE ${_lye_primary_target})
  if(lye_feature_defs)
    target_compile_definitions(libyuv_ext_nv12_bench PRIVATE ${lye_feature_defs})
  endif()
  if(NOT MSVC)
    target_compile_options(libyuv_ext_nv12_bench PRIVATE -Wall -Wextra -Werror)
  endif()
endif()
