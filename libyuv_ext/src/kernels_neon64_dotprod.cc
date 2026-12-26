#include "kernels.h"

#if defined(LYE_HAS_NEON_DOTPROD_KERNELS) && !defined(LIBYUV_DISABLE_NEON) && \
    !defined(_MSC_VER) && defined(__aarch64__)

#include <stddef.h>
#include <stdint.h>

#include <cstring>

namespace libyuv_ext {
namespace internal {

// 16 pixels per iteration: 48 RGB24/RAW bytes -> 16 Y bytes using AArch64
// DotProd (udot). Compiled in a dedicated -march=armv8.2-a+dotprod OBJECT
// library so base NEON codegen cannot emit DotProd instructions.
void RGBToYRow_NEON_DotProd(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const ExtRgbYuvConstants* rgbconstants,
                            int width) {
  asm volatile(
      "ldr        s16, [%[rgbconstants], #0]               \n"  // {Y0,Y1,Y2,0}
      "ldr        h17, [%[rgbconstants], #12]              \n"  // add_y
      "dup        v18.4s, v16.s[0]                         \n"
      "dup        v19.8h, v17.h[0]                         \n"
      "movi       v7.16b, #0                               \n"
      "1:                                                  \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "zip1       v24.16b, v4.16b, v5.16b                  \n"
      "zip1       v25.16b, v6.16b, v7.16b                  \n"
      "zip2       v26.16b, v4.16b, v5.16b                  \n"
      "zip2       v27.16b, v6.16b, v7.16b                  \n"
      "zip1       v20.8h, v24.8h, v25.8h                   \n"
      "zip2       v21.8h, v24.8h, v25.8h                   \n"
      "zip1       v22.8h, v26.8h, v27.8h                   \n"
      "zip2       v23.8h, v26.8h, v27.8h                   \n"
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
      : [rgbconstants] "r"(rgbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
        "v27");
}

void RGBToYRow_Any_NEON_DotProd(const uint8_t* src_rgb,
                                uint8_t* dst_y,
                                const ExtRgbYuvConstants* rgbconstants,
                                int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    RGBToYRow_NEON_DotProd(src_rgb, dst_y, rgbconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rgb[48] = {0};
    alignas(16) uint8_t tail_dst_y[16];
    std::memcpy(tail_src_rgb, src_rgb + static_cast<size_t>(aligned_width) * 3u,
                static_cast<size_t>(remainder_width) * 3u);
    RGBToYRow_NEON_DotProd(tail_src_rgb, tail_dst_y, rgbconstants, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LYE_HAS_NEON_DOTPROD_KERNELS && !LIBYUV_DISABLE_NEON && __aarch64__
