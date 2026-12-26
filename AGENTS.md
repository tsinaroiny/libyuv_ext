# libyuv_ext Agents Guide

Rules for coding, reviewing, and releasing in this repo. Keep changes minimal, bit-exact (`diff == 0`), and aligned with upstream `libyuv`.

## Hard Constraints

- **Upstream `libyuv/` is read-only**: Never edit `libyuv/`. Legacy AArch64 toolchains (lacking I8MM/DotProd/SVE2) are bridged in the build tree by `cmake/bridge_upstream_libyuv.cmake` + `patches/libyuv-arm64-legacy-toolchain.patch`. After any `libyuv/` submodule update, run `scripts/check_upstream_patch.sh`.
- **Upstream conventions & strict `*Matrix` contract**: No custom format enums or wrapper structs. Read `YuvConstants*` / `ArgbConstants*` by upstream offsets; use upstream names (`RGB24`/`RAW`/`YUY2`/`UYVY`/`I400`/`J400`/`NV12`/`NV21`/`I420`). Every color-space or quantization-range mapping API MUST carry the `*Matrix` suffix and explicitly take `const libyuv::YuvConstants*` or `const libyuv::ArgbConstants*` (no implicit BT.601 non-Matrix shortcuts); non-`*Matrix` APIs perform only pure layout conversion or range-preserving copy and never alter value range. Keep 1:1 C ABI (`lye_*`) ↔ C++ inline (`libyuv_ext::*`). Centralize all ISA enable logic in `libyuv_ext/src/kernels.h` (`LYE_ENABLE_*`). Distinguish single-pass fused 1-step, planar 1-step, and L1 2-step honestly.
- **Zero C++ EH/runtime in `libyuv_ext/src/`**: No `new`/`delete`, `try`/`catch`/`throw`, RTTI, STL containers/streams, or non-trivial destructors across external calls. Use pure C 64B-aligned `std::malloc`/`std::free` (single exit, overflow-checked) for wide heap fallback. Do not force `-fno-exceptions -fno-rtti` in `libyuv_ext/CMakeLists.txt`.
- **Strict ABI & zero warnings**: `-fvisibility=hidden` + `libyuv_ext/libyuv_ext.map` + `-Wl,--exclude-libs,ALL` (ELF); export strictly the 19 `lye_*` C symbols; never bundle static `libyuv.a` into `libyuv_ext.so`. Build warning-free under `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror` (MSVC `/W4 /WX`). Guard against `INT_MIN`, `stride * 2`, and `width * bpp` signed `int` overflows (use `int64_t` for 32-bit safety). No non-mutually-exclusive duplicate `#define`s.

## SIMD & Microarchitecture Rules

- Every inline asm block needs an exact clobber list.
- **x86**: `*SSSE3` 0 VEX/EVEX leaks; `*AVX2`/`*AVXVNNI` 0 EVEX (`0x62`) leaks (`%{vex%} vpdpbusd`); all `*AVX2`/`*AVXVNNI`/`*AVX512*` (and `kernels_win.cc` AVX2) end with `vzeroupper`/`_mm256_zeroupper()`.
- **ARM**: ARM64 NEON/DotProd/I8MM kernels must not touch callee-saved `v8`–`v15` (0 `d8`–`d15` spills); ARM32 NEON must not touch `q4`–`q7` (0 `vpush`).
- **Prefetch & fusion**: Use `prfm`/`pld #448` only on 2-row ops (never single-row linear ops). Whenever a fused kernel shadows a 2-row kernel on even rows, keep direct 2-row unit + `PROT_NONE` guard-page tests covering `±stride/0` and document actual runtime dispatch. Benchmark new fused kernels on target HW (big/little pinned, non-64B stride `2592×1800`, L2-hot `640×480`, in-order Cortex-A53).

## Pre-Commit Verification Gates

Run applicable checks before committing (never report unrun checks as passed):

```bash
git -C libyuv status --short                         # must be empty
git diff --check                                     # zero trailing whitespace
scripts/check_upstream_patch.sh                      # required when libyuv/ or bridge/patch changed
ctest --test-dir <build> --output-on-failure         # bit-exact + guard pages; uncompiled ISAs print skipped
nm -u <build>/libyuv_ext/libyuv_ext.a | grep -E '(_Unwind_|__gxx_personality|_Zn|_Zd|__cxa_|nothrow)'  # empty
nm -D --defined-only <build>/libyuv_ext/libyuv_ext.so | awk '$2=="T"{print $3}'   # strictly 19 lye_* (macOS: nm -gU .dylib)
objdump -d <build>/.../kernels_neon64*.cc.o | grep -E '(stp|str)\s+.*d(8|9|1[0-5])\b'  # empty (ARM32: grep vpush)
```

## Reporting

- Cite files as plain-text `relative/path:line` only (no URLs or `file://` links).
- Separate results strictly into: **Real HW** / **QEMU/WASI Emulation** / **Cross-Compile Only**.
