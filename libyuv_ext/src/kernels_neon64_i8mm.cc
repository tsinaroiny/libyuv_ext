#include "kernels.h"

#if defined(LYE_ENABLE_NEON_I8MM)

#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

// Note: RGBToY uses unsigned pixels x unsigned kRGBToY, so ARMv8.2+I8MM
// hardware dispatches directly to RGBToYRow_NEON_DotProd (udot) without the
// extra XOR-bias and narrowing instructions sudot would require.
// For UV (unsigned pixels x signed weights), real-hardware profiling on Apple
// M2 Pro showed usdot + full-width st2 avoids the 8 extra zip zero-padding
// instructions that 2x8 usmmla matrix repacking required (-14% cycles vs
// usmmla), while 2x unrolling (32 px/iter) + dual-row prfm matches baseline
// NEON's store width and DRAM latency hiding using only caller-saved regs.

#define LYE_NEON64_I8MM_UV_SETUP                           \
  "ldr        q20, [%[c], #16]                         \n" \
  "ldr        q21, [%[c], #32]                         \n" \
  "ldr        h25, [%[c], #64]                         \n" \
  "dup        v25.8h, v25.h[0]                         \n" \
  "movi       v31.16b, #0                              \n"

// 32 px x 2 rows -> 16 U (v0.16b) + 16 V (v1.16b) via usdot.
#define LYE_NEON64_I8MM_UV_BODY32                              \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48     \n" \
  "ld3        {v4.16b, v5.16b, v6.16b}, [%[src1]], #48     \n" \
  "prfm       pldl1keep, [%[src0], #448]                   \n" \
  "prfm       pldl1keep, [%[src1], #448]                   \n" \
  "uaddlp     v0.8h, v0.16b                                \n" \
  "uaddlp     v1.8h, v1.16b                                \n" \
  "uaddlp     v2.8h, v2.16b                                \n" \
  "uadalp     v0.8h, v4.16b                                \n" \
  "uadalp     v1.8h, v5.16b                                \n" \
  "uadalp     v2.8h, v6.16b                                \n" \
  "ld3        {v16.16b, v17.16b, v18.16b}, [%[src0]], #48  \n" \
  "ld3        {v22.16b, v23.16b, v24.16b}, [%[src1]], #48  \n" \
  "prfm       pldl1keep, [%[src0], #448]                   \n" \
  "prfm       pldl1keep, [%[src1], #448]                   \n" \
  "subs       %w[width], %w[width], #32                    \n" \
  "uaddlp     v16.8h, v16.16b                              \n" \
  "uaddlp     v17.8h, v17.16b                              \n" \
  "uaddlp     v18.8h, v18.16b                              \n" \
  "uadalp     v16.8h, v22.16b                              \n" \
  "uadalp     v17.8h, v23.16b                              \n" \
  "uadalp     v18.8h, v24.16b                              \n" \
  "rshrn      v0.8b, v0.8h, #2                             \n" \
  "rshrn2     v0.16b, v16.8h, #2                           \n" \
  "rshrn      v1.8b, v1.8h, #2                             \n" \
  "rshrn2     v1.16b, v17.8h, #2                           \n" \
  "rshrn      v2.8b, v2.8h, #2                             \n" \
  "rshrn2     v2.16b, v18.8h, #2                           \n" \
  "zip1       v16.16b, v0.16b, v1.16b                      \n" \
  "zip2       v17.16b, v0.16b, v1.16b                      \n" \
  "zip1       v18.16b, v2.16b, v31.16b                     \n" \
  "zip2       v19.16b, v2.16b, v31.16b                     \n" \
  "zip1       v4.8h, v16.8h, v18.8h                        \n" \
  "zip2       v5.8h, v16.8h, v18.8h                        \n" \
  "zip1       v6.8h, v17.8h, v19.8h                        \n" \
  "zip2       v7.8h, v17.8h, v19.8h                        \n" \
  "movi       v0.4s, #0                                    \n" \
  "movi       v1.4s, #0                                    \n" \
  "movi       v2.4s, #0                                    \n" \
  "movi       v3.4s, #0                                    \n" \
  "movi       v16.4s, #0                                   \n" \
  "movi       v17.4s, #0                                   \n" \
  "movi       v18.4s, #0                                   \n" \
  "movi       v19.4s, #0                                   \n" \
  "usdot      v0.4s, v4.16b, v20.16b                       \n" \
  "usdot      v16.4s, v4.16b, v21.16b                      \n" \
  "usdot      v1.4s, v5.16b, v20.16b                       \n" \
  "usdot      v17.4s, v5.16b, v21.16b                      \n" \
  "usdot      v2.4s, v6.16b, v20.16b                       \n" \
  "usdot      v18.4s, v6.16b, v21.16b                      \n" \
  "usdot      v3.4s, v7.16b, v20.16b                       \n" \
  "usdot      v19.4s, v7.16b, v21.16b                      \n" \
  "uzp1       v0.8h, v0.8h, v1.8h                          \n" \
  "uzp1       v2.8h, v2.8h, v3.8h                          \n" \
  "uzp1       v16.8h, v16.8h, v17.8h                       \n" \
  "uzp1       v18.8h, v18.8h, v19.8h                       \n" \
  "subhn      v0.8b, v25.8h, v0.8h                         \n" \
  "subhn2     v0.16b, v25.8h, v2.8h                        \n" \
  "subhn      v1.8b, v25.8h, v16.8h                        \n" \
  "subhn2     v1.16b, v25.8h, v18.8h                       \n"

// 16 px x 2 rows cleanup -> 8 U (v0.8b) + 8 V (v1.8b).
#define LYE_NEON64_I8MM_UV_BODY16                              \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48     \n" \
  "ld3        {v4.16b, v5.16b, v6.16b}, [%[src1]], #48     \n" \
  "uaddlp     v0.8h, v0.16b                                \n" \
  "uaddlp     v1.8h, v1.16b                                \n" \
  "uaddlp     v2.8h, v2.16b                                \n" \
  "uadalp     v0.8h, v4.16b                                \n" \
  "uadalp     v1.8h, v5.16b                                \n" \
  "uadalp     v2.8h, v6.16b                                \n" \
  "rshrn      v0.8b, v0.8h, #2                             \n" \
  "rshrn      v1.8b, v1.8h, #2                             \n" \
  "rshrn      v2.8b, v2.8h, #2                             \n" \
  "zip1       v16.16b, v0.16b, v1.16b                      \n" \
  "zip1       v17.16b, v2.16b, v31.16b                     \n" \
  "zip1       v4.8h, v16.8h, v17.8h                        \n" \
  "zip2       v5.8h, v16.8h, v17.8h                        \n" \
  "movi       v0.4s, #0                                    \n" \
  "movi       v1.4s, #0                                    \n" \
  "movi       v2.4s, #0                                    \n" \
  "movi       v3.4s, #0                                    \n" \
  "usdot      v0.4s, v4.16b, v20.16b                       \n" \
  "usdot      v1.4s, v5.16b, v20.16b                       \n" \
  "usdot      v2.4s, v4.16b, v21.16b                       \n" \
  "usdot      v3.4s, v5.16b, v21.16b                       \n" \
  "uzp1       v0.8h, v0.8h, v1.8h                          \n" \
  "uzp1       v1.8h, v2.8h, v3.8h                          \n" \
  "subhn      v0.8b, v25.8h, v0.8h                         \n" \
  "subhn      v1.8b, v25.8h, v1.8h                         \n"

void RGBToNV12UVRow_NEON_I8MM(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      LYE_NEON64_I8MM_UV_SETUP
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      LYE_NEON64_I8MM_UV_BODY32
      "st2        {v0.16b, v1.16b}, [%[dst_uv]], #32       \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      LYE_NEON64_I8MM_UV_BODY16
      "st2        {v0.8b, v1.8b}, [%[dst_uv]], #16         \n"
      "3:                                                  \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v31");
}

void RGBToUVRow_NEON_I8MM(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_u,
                          uint8_t* dst_v,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      LYE_NEON64_I8MM_UV_SETUP
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      LYE_NEON64_I8MM_UV_BODY32
      "str        q0, [%[dst_u]], #16                      \n"
      "str        q1, [%[dst_v]], #16                      \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      LYE_NEON64_I8MM_UV_BODY16
      "str        d0, [%[dst_u]], #8                       \n"
      "str        d1, [%[dst_v]], #8                       \n"
      "3:                                                  \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v31");
}

#undef LYE_NEON64_I8MM_UV_SETUP
#undef LYE_NEON64_I8MM_UV_BODY32
#undef LYE_NEON64_I8MM_UV_BODY16

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_NEON_I8MM)
