# Bridges upstream libyuv/ build-time incompatibilities on legacy AArch64
# toolchains (e.g. QNX 7.0 GCC 5.4, QNX 7.1 GCC 8.3, Android NDK r21e Clang 9,
# Linaro GCC 7.3) WITHOUT modifying a single byte in the libyuv/ submodule.
#
# Single-source-of-truth design:
# - All AArch64 extension probes (-march= + #pragma + asm) and target flag /
#   LIBYUV_DISABLE_* overrides live here, never duplicated in a CMakeLists patch.
# - patches/libyuv-arm64-legacy-toolchain.patch only adds minimal C/C++ #if
#   guards (6 files) and is applied with strict 0-fuzz inside the build tree.
# - A post-subdirectory audit verifies no upstream target retains an unsupported
#   -march= flag (catching future upstream extensions early with FATAL_ERROR).

include(CheckCXXSourceCompiles)

option(LYE_BRIDGE_UPSTREAM_LEGACY_ARM64
       "Stage and patch libyuv in the build tree when an AArch64 compiler lacks I8MM/DotProd (keeps libyuv/ unmodified)"
       ON)
option(LYE_ALLOW_UPSTREAM_SCALAR_FALLBACK
       "If the legacy ARM64 patch cannot apply to a newer libyuv revision, disable upstream NEON/SVE instead of failing (libyuv_ext still uses NEON/DotProd)"
       OFF)

function(_lye_strip_upstream_arch_flags target_name)
  if(NOT TARGET "${target_name}")
    return()
  endif()
  get_target_property(_opts "${target_name}" COMPILE_OPTIONS)
  if(_opts)
    set(_filtered "")
    foreach(_o IN LISTS _opts)
      if(NOT _o MATCHES "^-march=armv(8\\.[2-9]|9)")
        list(APPEND _filtered "${_o}")
      endif()
    endforeach()
    set_target_properties("${target_name}" PROPERTIES COMPILE_OPTIONS "${_filtered}")
  endif()
endfunction()

# Applies compile definitions to every buildsystem target registered inside
# up_src_dir. When scope is PUBLIC_ON_LIBS, STATIC/SHARED libraries receive
# PUBLIC (keeping external #include "libyuv/row.h" consistent with compiled
# symbols) while object/executable targets receive PRIVATE. When scope is
# PRIVATE, definitions never leak outside upstream libyuv targets.
function(_lye_apply_upstream_defs up_src_dir scope)
  get_directory_property(_targets DIRECTORY "${up_src_dir}" BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _targets)
    get_target_property(_ttype "${_t}" TYPE)
    if(_ttype STREQUAL "UTILITY" OR _ttype STREQUAL "INTERFACE_LIBRARY")
      continue()
    endif()
    if(scope STREQUAL "PUBLIC_ON_LIBS" AND
       (_ttype STREQUAL "STATIC_LIBRARY" OR _ttype STREQUAL "SHARED_LIBRARY"))
      target_compile_definitions("${_t}" PUBLIC ${ARGN})
    else()
      target_compile_definitions("${_t}" PRIVATE ${ARGN})
    endif()
  endforeach()
endfunction()

function(_lye_apply_upstream_arm64_overrides up_src_dir)
  if(NOT LYE_UPSTREAM_CAN_COMPILE_SVE2)
    _lye_strip_upstream_arch_flags(yuv_sve)
    _lye_apply_upstream_defs("${up_src_dir}" PRIVATE LIBYUV_DISABLE_SVE=1)
  endif()

  if(NOT LYE_UPSTREAM_CAN_COMPILE_I8MM)
    _lye_strip_upstream_arch_flags(yuv_neon64)
    if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD)
      if(TARGET yuv_neon64)
        target_compile_options(yuv_neon64 PRIVATE -march=armv8.2-a+dotprod)
      endif()
      _lye_apply_upstream_defs("${up_src_dir}" PUBLIC_ON_LIBS LIBYUV_DISABLE_I8MM=1)
    else()
      _lye_apply_upstream_defs("${up_src_dir}" PUBLIC_ON_LIBS
                               LIBYUV_DISABLE_DOTPROD=1 LIBYUV_DISABLE_I8MM=1)
    endif()
  endif()
endfunction()

# Audits every target registered by upstream libyuv for any remaining -march=
# flag not already verified by our probes. Zero cost when only known flags are
# present; fails loudly if a future libyuv revision adds an unprobed extension.
function(_lye_audit_upstream_arch_flags up_src_dir)
  set(_known_ok "")
  if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD)
    list(APPEND _known_ok "-march=armv8.2-a+dotprod")
  endif()
  if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD AND LYE_UPSTREAM_CAN_COMPILE_I8MM)
    list(APPEND _known_ok "-march=armv8.2-a+dotprod+i8mm")
  endif()
  if(LYE_UPSTREAM_CAN_COMPILE_SVE2)
    list(APPEND _known_ok "-march=armv8.5-a+i8mm+sve2")
  endif()
  if(CAN_COMPILE_SME)
    list(APPEND _known_ok "-march=armv8.5-a+i8mm+sme" "-march=armv8.5-a+i8mm+sve2+sme")
  endif()

  get_directory_property(_targets DIRECTORY "${up_src_dir}" BUILDSYSTEM_TARGETS)
  foreach(_t IN LISTS _targets)
    get_target_property(_ttype "${_t}" TYPE)
    if(_ttype STREQUAL "UTILITY" OR _ttype STREQUAL "INTERFACE_LIBRARY")
      continue()
    endif()
    get_target_property(_opts "${_t}" COMPILE_OPTIONS)
    if(NOT _opts)
      continue()
    endif()
    foreach(_o IN LISTS _opts)
      if(_o MATCHES "^-march=" AND NOT _o IN_LIST _known_ok)
        string(MAKE_C_IDENTIFIER "LYE_UPSTREAM_FLAG_${_o}" _var)
        set(_old_req "${CMAKE_REQUIRED_FLAGS}")
        set(_old_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
        set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)
        set(CMAKE_REQUIRED_FLAGS "${_old_req} ${_o}")
        check_cxx_source_compiles("int main(void) { return 0; }" ${_var})
        set(CMAKE_REQUIRED_FLAGS "${_old_req}")
        set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_type}")
        if(NOT ${_var})
          message(FATAL_ERROR
            "[libyuv_ext] Upstream libyuv target '${_t}' uses compiler flag '${_o}', "
            "which this toolchain rejects. Update cmake/bridge_upstream_libyuv.cmake "
            "(and patches/libyuv-arm64-legacy-toolchain.patch if needed) for this "
            "libyuv revision, or pass -DLYE_LIBYUV_TARGET=<prebuilt>.")
        endif()
        list(APPEND _known_ok "${_o}")
      endif()
    endforeach()
  endforeach()
endfunction()

function(lye_add_upstream_libyuv)
  # Ensure at least C++11 so GCC 5.4 (QNX 7.0, default C++98) compiles
  # upstream libyuv/source/row_any.cc static_assert cleanly.
  if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 11)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
  endif()

  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _lye_arch)
  if(MSVC OR NOT (_lye_arch STREQUAL "aarch64" OR _lye_arch STREQUAL "arm64"))
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/libyuv" "${CMAKE_BINARY_DIR}/libyuv")
    return()
  endif()

  # Probe command-line -march=, #pragma target, and asm instructions together
  # using the actual C++ compiler that builds *_neon64.cc / *_sve.cc.
  set(_old_req_flags "${CMAKE_REQUIRED_FLAGS}")
  set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.2-a+dotprod")
  check_cxx_source_compiles("
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target(\"dotprod\"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target(\"+dotprod\")
#endif
void lye_up_dp(void) { __asm__ volatile(\"udot v0.4s, v1.16b, v2.16b\" ::: \"v0\"); }
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
int main(void) { return 0; }
" LYE_UPSTREAM_CAN_COMPILE_DOTPROD)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.2-a+dotprod+i8mm")
  check_cxx_source_compiles("
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target(\"dotprod,i8mm\"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC push_options
#pragma GCC target(\"+dotprod+i8mm\")
#endif
void lye_up_i8mm(void) {
  __asm__ volatile(\"usdot v0.4s, v1.16b, v2.16b\" ::: \"v0\");
  __asm__ volatile(\"sudot v0.4s, v1.16b, v2.4b[0]\" ::: \"v0\");
}
#if defined(__clang__)
#pragma clang attribute pop
#elif defined(__GNUC__)
#pragma GCC pop_options
#endif
int main(void) { return 0; }
" LYE_UPSTREAM_CAN_COMPILE_I8MM)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.5-a+i8mm+sve2")
  check_cxx_source_compiles("
#if defined(__clang__)
#pragma clang attribute push(__attribute__((target(\"arch=armv8.5-a+i8mm+sve2\"))), apply_to = function)
#elif defined(__GNUC__)
#pragma GCC target(\"arch=armv8.5-a+i8mm+sve2\")
#endif
void lye_up_sve2(void) { __asm__ volatile(\"addhnb z0.b, z1.h, z2.h\" ::: \"z0\"); }
#if defined(__clang__)
#pragma clang attribute pop
#endif
int main(void) { return 0; }
" LYE_UPSTREAM_CAN_COMPILE_SVE2)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")

  set(_up_src "${CMAKE_CURRENT_SOURCE_DIR}/libyuv")

  # Fast path 1: modern compiler supports all upstream AArch64 flags natively.
  if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD AND LYE_UPSTREAM_CAN_COMPILE_I8MM AND
     LYE_UPSTREAM_CAN_COMPILE_SVE2)
    add_subdirectory("${_up_src}" "${CMAKE_BINARY_DIR}/libyuv")
    _lye_audit_upstream_arch_flags("${_up_src}")
    return()
  endif()

  # Fast path 2: DotProd + I8MM work, only SVE2 is unsupported (lossless).
  if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD AND LYE_UPSTREAM_CAN_COMPILE_I8MM)
    message(STATUS
      "[libyuv_ext] AArch64 compiler lacks SVE2; disabling upstream yuv_sve (libyuv/ unmodified).")
    add_subdirectory("${_up_src}" "${CMAKE_BINARY_DIR}/libyuv")
    _lye_apply_upstream_arm64_overrides("${_up_src}")
    _lye_audit_upstream_arch_flags("${_up_src}")
    return()
  endif()

  # Fast path 3: upstream headers natively support all disable macros needed by
  # this compiler (e.g. a future upstream revision adopted LIBYUV_DISABLE_*).
  # Target flags and macros are still reconciled via _lye_apply_upstream_arm64_overrides.
  set(_up_has_i8mm_guard FALSE)
  set(_up_has_dp_guard FALSE)
  if(EXISTS "${_up_src}/include/libyuv/row.h" AND
     EXISTS "${_up_src}/include/libyuv/compare_row.h" AND
     EXISTS "${_up_src}/include/libyuv/scale_row.h")
    file(READ "${_up_src}/include/libyuv/row.h" _row_h)
    file(READ "${_up_src}/include/libyuv/compare_row.h" _cmp_h)
    file(READ "${_up_src}/include/libyuv/scale_row.h" _scl_h)
    if(_row_h MATCHES "LIBYUV_DISABLE_I8MM")
      set(_up_has_i8mm_guard TRUE)
    endif()
    if(_row_h MATCHES "LIBYUV_DISABLE_DOTPROD" AND
       _cmp_h MATCHES "LIBYUV_DISABLE_DOTPROD" AND
       _scl_h MATCHES "LIBYUV_DISABLE_DOTPROD")
      set(_up_has_dp_guard TRUE)
    endif()
  endif()
  if(_up_has_i8mm_guard AND
     (LYE_UPSTREAM_CAN_COMPILE_DOTPROD OR _up_has_dp_guard))
    message(STATUS
      "[libyuv_ext] Upstream libyuv natively supports required LIBYUV_DISABLE_* "
      "guards; bridging target flags without staging patch (libyuv/ unmodified).")
    add_subdirectory("${_up_src}" "${CMAKE_BINARY_DIR}/libyuv")
    _lye_apply_upstream_arm64_overrides("${_up_src}")
    _lye_audit_upstream_arch_flags("${_up_src}")
    return()
  endif()

  # Legacy AArch64 path (missing I8MM and/or DotProd).
  set(_patch_file "${CMAKE_CURRENT_SOURCE_DIR}/patches/libyuv-arm64-legacy-toolchain.patch")
  if(LYE_BRIDGE_UPSTREAM_LEGACY_ARM64 AND EXISTS "${_patch_file}")
    set(_compat_dir "${CMAKE_BINARY_DIR}/_lye_libyuv_compat")
    set(_stamp_file "${_compat_dir}/.lye_stamp")

    # Hash the patch and the 6 patched C/C++ files so incremental re-runs do
    # not rewrite timestamps unless upstream libyuv or the patch changed.
    set(_fp "")
    foreach(_f
        "${_patch_file}"
        "${_up_src}/include/libyuv/row.h"
        "${_up_src}/include/libyuv/compare_row.h"
        "${_up_src}/include/libyuv/scale_row.h"
        "${_up_src}/source/row_neon64.cc"
        "${_up_src}/source/compare_neon64.cc"
        "${_up_src}/source/scale_neon64.cc")
      if(EXISTS "${_f}")
        file(SHA256 "${_f}" _h)
        string(APPEND _fp "${_h}\n")
      endif()
    endforeach()

    set(_need_stage TRUE)
    if(EXISTS "${_stamp_file}")
      file(READ "${_stamp_file}" _old_fp)
      if(_old_fp STREQUAL _fp)
        set(_need_stage FALSE)
      endif()
    endif()

    set(_bridge_ok TRUE)
    if(_need_stage)
      file(REMOVE_RECURSE "${_compat_dir}")
      file(MAKE_DIRECTORY "${_compat_dir}")
      foreach(_item CMakeLists.txt CM_linux_packages.cmake LICENSE include source util)
        if(EXISTS "${_up_src}/${_item}")
          file(COPY "${_up_src}/${_item}" DESTINATION "${_compat_dir}")
        endif()
      endforeach()

      # Strict 0-fuzz apply: prefer git apply (0-fuzz by default), fall back to
      # POSIX/BSD/GNU patch -F 0 so context drift fails loudly instead of misplacing #endif.
      find_program(_lye_git_exe git)
      find_program(_lye_patch_exe patch)
      set(_apply_rc 1)
      set(_apply_out "")
      if(_lye_git_exe)
        execute_process(
          COMMAND "${CMAKE_COMMAND}" -E env
                  "GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}"
                  "${_lye_git_exe}" apply "${_patch_file}"
          WORKING_DIRECTORY "${_compat_dir}"
          RESULT_VARIABLE _apply_rc
          OUTPUT_VARIABLE _apply_out
          ERROR_VARIABLE _apply_out
        )
      elseif(_lye_patch_exe)
        execute_process(
          COMMAND "${_lye_patch_exe}" -p1 -F 0 --batch --forward -i "${_patch_file}"
          WORKING_DIRECTORY "${_compat_dir}"
          RESULT_VARIABLE _apply_rc
          OUTPUT_VARIABLE _apply_out
          ERROR_VARIABLE _apply_out
        )
      else()
        set(_apply_out "Neither 'git' nor 'patch' executable found in PATH.")
      endif()

      if(NOT _apply_rc EQUAL 0)
        set(_bridge_ok FALSE)
        file(REMOVE_RECURSE "${_compat_dir}")
      else()
        file(WRITE "${_stamp_file}" "${_fp}")
      endif()
    endif()

    if(_bridge_ok)
      message(STATUS
        "[libyuv_ext] Bridged upstream libyuv in build tree (${_compat_dir}) "
        "for legacy AArch64 toolchain (DOTPROD=${LYE_UPSTREAM_CAN_COMPILE_DOTPROD}, "
        "I8MM=${LYE_UPSTREAM_CAN_COMPILE_I8MM}, SVE2=${LYE_UPSTREAM_CAN_COMPILE_SVE2}); "
        "libyuv/ submodule remains unmodified.")
      add_subdirectory("${_compat_dir}" "${CMAKE_BINARY_DIR}/libyuv")
      _lye_apply_upstream_arm64_overrides("${_compat_dir}")
      _lye_audit_upstream_arch_flags("${_compat_dir}")
      return()
    endif()

    if(NOT LYE_ALLOW_UPSTREAM_SCALAR_FALLBACK)
      message(FATAL_ERROR
        "[libyuv_ext] Legacy AArch64 compiler lacks +dotprod+i8mm, and applying "
        "${_patch_file} with 0-fuzz to the current libyuv/ revision failed:\n${_apply_out}\n"
        "Options:\n"
        "  1. Run scripts/check_upstream_patch.sh and refresh patches/libyuv-arm64-legacy-toolchain.patch.\n"
        "  2. Pass -DLYE_ALLOW_UPSTREAM_SCALAR_FALLBACK=ON (disables upstream NEON/SVE; libyuv_ext keeps NEON/DotProd).\n"
        "  3. Supply a prebuilt libyuv target via -DLYE_LIBYUV_TARGET=<target>.")
    endif()
    message(WARNING
      "[libyuv_ext] Failed to apply ${_patch_file}; falling back to scalar C "
      "for upstream libyuv ONLY (LYE_ALLOW_UPSTREAM_SCALAR_FALLBACK=ON). "
      "libyuv_ext still compiles with AArch64 NEON/DotProd.")
  elseif(NOT LYE_ALLOW_UPSTREAM_SCALAR_FALLBACK)
    message(FATAL_ERROR
      "[libyuv_ext] AArch64 compiler lacks +dotprod+i8mm required by upstream libyuv/. "
      "Enable -DLYE_BRIDGE_UPSTREAM_LEGACY_ARM64=ON (default), upgrade the toolchain "
      "(e.g. Android NDK r25c+ / GCC 11+), or pass -DLYE_ALLOW_UPSTREAM_SCALAR_FALLBACK=ON.")
  endif()

  # Explicit scalar fallback for upstream libyuv targets ONLY (PRIVATE defs
  # never leak to libyuv_ext; libyuv/ submodule remains untouched).
  add_subdirectory("${_up_src}" "${CMAKE_BINARY_DIR}/libyuv")
  _lye_strip_upstream_arch_flags(yuv_neon64)
  _lye_strip_upstream_arch_flags(yuv_sve)
  _lye_apply_upstream_defs("${_up_src}" PRIVATE LIBYUV_DISABLE_NEON=1 LIBYUV_DISABLE_SVE=1)
  _lye_audit_upstream_arch_flags("${_up_src}")
endfunction()
