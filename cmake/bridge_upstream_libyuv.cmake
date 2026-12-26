# Bridges upstream libyuv/ build-time incompatibilities on legacy AArch64
# toolchains (e.g. QNX 7.0 GCC 5.4, QNX 7.1 GCC 8.3, Android NDK r21e Clang 9,
# Linaro GCC 7.3) WITHOUT modifying a single byte in the libyuv/ submodule.
#
# Strategy:
# 1. Modern toolchains (DotProd + I8MM + SVE2): add_subdirectory(libyuv) directly.
# 2. DotProd + I8MM present, only SVE2 missing: add_subdirectory(libyuv) directly
#    and strip -march=...+sve2 from yuv_sve with LIBYUV_DISABLE_SVE=1 (lossless).
# 3. Legacy toolchains missing I8MM or DotProd: stage a build-tree copy under
#    ${CMAKE_BINARY_DIR}/_lye_libyuv_compat and apply
#    patches/libyuv-arm64-legacy-toolchain.patch inside the build tree so
#    upstream libyuv preserves full AArch64 NEON (and DotProd where supported)
#    while keeping ${CMAKE_CURRENT_SOURCE_DIR}/libyuv 100% clean.

include(CheckCSourceCompiles)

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
      if(NOT _o MATCHES "^-march=armv8\\.[2-9]")
        list(APPEND _filtered "${_o}")
      endif()
    endforeach()
    set_target_properties("${target_name}" PROPERTIES COMPILE_OPTIONS "${_filtered}")
  endif()
endfunction()

function(_lye_add_upstream_private_defs)
  foreach(_t yuv_common_objects yuv_neon64 yuv_sve yuv_sme yuv yuv_shared)
    if(TARGET "${_t}")
      target_compile_definitions("${_t}" PRIVATE ${ARGN})
    endif()
  endforeach()
endfunction()

function(lye_add_upstream_libyuv)
  # Ensure at least C++11 so GCC 5.4 (QNX 7.0, default C++98) compiles
  # upstream libyuv/source/row_any.cc static_assert cleanly.
  if(NOT CMAKE_CXX_STANDARD)
    set(CMAKE_CXX_STANDARD 17)
    set(CMAKE_CXX_STANDARD_REQUIRED ON)
  endif()

  string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" _lye_arch)
  if(MSVC OR NOT (_lye_arch STREQUAL "aarch64" OR _lye_arch STREQUAL "arm64"))
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/libyuv" "${CMAKE_BINARY_DIR}/libyuv")
    return()
  endif()

  set(_old_req_flags "${CMAKE_REQUIRED_FLAGS}")
  set(_old_try_type "${CMAKE_TRY_COMPILE_TARGET_TYPE}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE STATIC_LIBRARY)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.2-a+dotprod")
  check_c_source_compiles("
void lye_up_dp(void) { __asm__ volatile(\"udot v0.4s, v1.16b, v2.16b\" ::: \"v0\"); }
int main(void) { return 0; }
" LYE_UPSTREAM_CAN_COMPILE_DOTPROD)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.2-a+dotprod+i8mm")
  check_c_source_compiles("
void lye_up_i8mm(void) {
  __asm__ volatile(\"usdot v0.4s, v1.16b, v2.16b\" ::: \"v0\");
  __asm__ volatile(\"sudot v0.4s, v1.16b, v2.4b[0]\" ::: \"v0\");
}
int main(void) { return 0; }
" LYE_UPSTREAM_CAN_COMPILE_I8MM)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags} -march=armv8.5-a+i8mm+sve2")
  check_c_source_compiles("
void lye_up_sve2(void) { __asm__ volatile(\"addhnb z0.b, z1.h, z2.h\" ::: \"z0\"); }
int main(void) { return 0; }
" LYE_UPSTREAM_CAN_COMPILE_SVE2)

  set(CMAKE_REQUIRED_FLAGS "${_old_req_flags}")
  set(CMAKE_TRY_COMPILE_TARGET_TYPE "${_old_try_type}")

  # Fast path 1: modern compiler supports all upstream AArch64 flags natively.
  if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD AND LYE_UPSTREAM_CAN_COMPILE_I8MM AND
     LYE_UPSTREAM_CAN_COMPILE_SVE2)
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/libyuv" "${CMAKE_BINARY_DIR}/libyuv")
    return()
  endif()

  # Fast path 2: DotProd + I8MM work, only SVE2 is unsupported (lossless).
  if(LYE_UPSTREAM_CAN_COMPILE_DOTPROD AND LYE_UPSTREAM_CAN_COMPILE_I8MM)
    message(STATUS
      "[libyuv_ext] AArch64 compiler lacks SVE2; disabling upstream yuv_sve (libyuv/ unmodified).")
    add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/libyuv" "${CMAKE_BINARY_DIR}/libyuv")
    _lye_strip_upstream_arch_flags(yuv_sve)
    _lye_add_upstream_private_defs(LIBYUV_DISABLE_SVE=1)
    return()
  endif()

  # Fast path 3: upstream libyuv already supports LIBYUV_DISABLE_I8MM (either
  # adopted by a future upstream revision or manually patched by the user).
  set(_upstream_row_h "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/include/libyuv/row.h")
  if(EXISTS "${_upstream_row_h}")
    file(READ "${_upstream_row_h}" _row_h_content)
    if(_row_h_content MATCHES "LIBYUV_DISABLE_I8MM")
      add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/libyuv" "${CMAKE_BINARY_DIR}/libyuv")
      return()
    endif()
  endif()

  # Legacy AArch64 path (missing I8MM and/or DotProd).
  set(_patch_file "${CMAKE_CURRENT_SOURCE_DIR}/patches/libyuv-arm64-legacy-toolchain.patch")
  if(LYE_BRIDGE_UPSTREAM_LEGACY_ARM64 AND EXISTS "${_patch_file}")
    set(_compat_dir "${CMAKE_BINARY_DIR}/_lye_libyuv_compat")
    set(_stamp_file "${_compat_dir}/.lye_stamp")

    # Hash the patch and the 7 patched upstream files so incremental re-runs do
    # not rewrite timestamps unless upstream libyuv or the patch actually changed.
    set(_fp "")
    foreach(_f
        "${_patch_file}"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/CMakeLists.txt"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/include/libyuv/row.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/include/libyuv/compare_row.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/include/libyuv/scale_row.h"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/source/row_neon64.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/source/compare_neon64.cc"
        "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/source/scale_neon64.cc")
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
        if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/${_item}")
          file(COPY "${CMAKE_CURRENT_SOURCE_DIR}/libyuv/${_item}"
               DESTINATION "${_compat_dir}")
        endif()
      endforeach()

      find_program(_lye_patch_exe patch)
      find_program(_lye_git_exe git)
      set(_apply_rc 1)
      set(_apply_out "")
      if(_lye_patch_exe)
        execute_process(
          COMMAND "${_lye_patch_exe}" -p1 --batch --forward -i "${_patch_file}"
          WORKING_DIRECTORY "${_compat_dir}"
          RESULT_VARIABLE _apply_rc
          OUTPUT_VARIABLE _apply_out
          ERROR_VARIABLE _apply_out
        )
      elseif(_lye_git_exe)
        execute_process(
          COMMAND "${CMAKE_COMMAND}" -E env
                  "GIT_CEILING_DIRECTORIES=${CMAKE_BINARY_DIR}"
                  "${_lye_git_exe}" apply --ignore-whitespace "${_patch_file}"
          WORKING_DIRECTORY "${_compat_dir}"
          RESULT_VARIABLE _apply_rc
          OUTPUT_VARIABLE _apply_out
          ERROR_VARIABLE _apply_out
        )
      else()
        set(_apply_out "Neither 'patch' nor 'git' executable found in PATH.")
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
      return()
    endif()

    if(NOT LYE_ALLOW_UPSTREAM_SCALAR_FALLBACK)
      message(FATAL_ERROR
        "[libyuv_ext] Legacy AArch64 compiler lacks +dotprod+i8mm, and applying "
        "${_patch_file} to the current libyuv/ revision failed:\n${_apply_out}\n"
        "Options:\n"
        "  1. Refresh patches/libyuv-arm64-legacy-toolchain.patch for the updated libyuv/ submodule.\n"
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

  # Explicit scalar fallback for upstream libyuv targets only (libyuv/ untouched).
  add_subdirectory("${CMAKE_CURRENT_SOURCE_DIR}/libyuv" "${CMAKE_BINARY_DIR}/libyuv")
  _lye_strip_upstream_arch_flags(yuv_neon64)
  _lye_strip_upstream_arch_flags(yuv_sve)
  _lye_add_upstream_private_defs(LIBYUV_DISABLE_NEON=1 LIBYUV_DISABLE_SVE=1)
endfunction()
