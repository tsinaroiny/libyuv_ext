#include "kernels.h"

#if defined(LYE_HAS_NEON_DOTPROD_KERNELS) && !defined(LIBYUV_DISABLE_NEON) && \
    !defined(_MSC_VER) && defined(__aarch64__)

#include <stddef.h>
#include <stdint.h>

#include <cstring>

namespace libyuv_ext {
namespace internal {

namespace {

// 4x16 byte table-lookup indices converting 48 linear RGB24/RAW bytes
// (loaded into v4, v5, v6 via ld1 with zero over-read) into four 16-byte
// zero-padded 4-byte pixel groups [c0, c1, c2, 0] for udot.
alignas(16) constexpr uint8_t kRgb24ToQuadIdx[64] = {
    // From {v4} (bytes 0..15): pixels 0..3 -> bytes 0..11
    0,
    1,
    2,
    255,
    3,
    4,
    5,
    255,
    6,
    7,
    8,
    255,
    9,
    10,
    11,
    255,
    // From {v4, v5} (bytes 0..31): pixels 4..7 -> bytes 12..23
    12,
    13,
    14,
    255,
    15,
    16,
    17,
    255,
    18,
    19,
    20,
    255,
    21,
    22,
    23,
    255,
    // From {v5, v6} (bytes 16..47): pixels 8..11 -> bytes 24..35 (rel 8..19)
    8,
    9,
    10,
    255,
    11,
    12,
    13,
    255,
    14,
    15,
    16,
    255,
    17,
    18,
    19,
    255,
    // From {v6} (bytes 32..47): pixels 12..15 -> bytes 36..47 (rel 4..15)
    4,
    5,
    6,
    255,
    7,
    8,
    9,
    255,
    10,
    11,
    12,
    255,
    13,
    14,
    15,
    255,
};

}  // namespace

// 16 pixels per iteration: exact 48 RGB24/RAW bytes loaded linearly via ld1
// (zero over-read), unpacked into 4-byte padded quads via 4x tbl, and dot-
// product accumulated via AArch64 DotProd (udot). Compiled in a dedicated
// -march=armv8.2-a+dotprod translation unit so base NEON codegen cannot emit
// DotProd instructions.
void RGBToYRow_NEON_DotProd(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  const uint8_t* idx = kRgb24ToQuadIdx;
  asm volatile(
      "ldr        q18, [%[c], #0]                          \n"  // {Y0,Y1,Y2,0}x4
      "ldr        q19, [%[c], #48]                         \n"  // {add_y}x8
      "ld1        {v24.16b, v25.16b, v26.16b, v27.16b}, [%[idx]] \n"
      "1:                                                  \n"
      "ld1        {v4.16b, v5.16b, v6.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "tbl        v20.16b, {v4.16b}, v24.16b               \n"
      "tbl        v21.16b, {v4.16b, v5.16b}, v25.16b       \n"
      "tbl        v22.16b, {v5.16b, v6.16b}, v26.16b       \n"
      "tbl        v23.16b, {v6.16b}, v27.16b               \n"
      "movi       v0.16b, #0                               \n"
      "movi       v1.16b, #0                               \n"
      "movi       v2.16b, #0                               \n"
      "movi       v3.16b, #0                               \n"
      "udot       v0.4s, v20.16b, v18.16b                  \n"
      "udot       v1.4s, v21.16b, v18.16b                  \n"
      "udot       v2.4s, v22.16b, v18.16b                  \n"
      "udot       v3.4s, v23.16b, v18.16b                  \n"
      "uzp1       v0.8h, v0.8h, v1.8h                      \n"
      "uzp1       v1.8h, v2.8h, v3.8h                      \n"
      "addhn      v0.8b, v0.8h, v19.8h                     \n"
      "addhn      v1.8b, v1.8h, v19.8h                     \n"
      "st1        {v0.8b, v1.8b}, [%[dst_y]], #16          \n"
      "b.gt       1b                                       \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants), [idx] "r"(idx)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v18", "v19",
        "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27");
}

void RGBToYRow_Any_NEON_DotProd(
    const uint8_t* src_rgb,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    RGBToYRow_NEON_DotProd(src_rgb, dst_y, argbconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rgb[48] = {0};
    alignas(16) uint8_t tail_dst_y[16];
    std::memcpy(tail_src_rgb, src_rgb + static_cast<size_t>(aligned_width) * 3u,
                static_cast<size_t>(remainder_width) * 3u);
    RGBToYRow_NEON_DotProd(tail_src_rgb, tail_dst_y, argbconstants, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LYE_HAS_NEON_DOTPROD_KERNELS && !LIBYUV_DISABLE_NEON && __aarch64__
