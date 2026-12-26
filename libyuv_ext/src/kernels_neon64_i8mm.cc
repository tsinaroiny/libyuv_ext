#include "kernels.h"

#if defined(LYE_ENABLE_NEON_I8MM)

#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

// Note: RGBToY uses unsigned pixels x unsigned kRGBToY, so ARMv8.2+I8MM
// hardware dispatches directly to RGBToYRow_NEON_DotProd (udot) without the
// extra XOR-bias and narrowing instructions sudot would require.
// I8MM focuses on unsigned pixels x signed UV weights (usmmla / usdot),
// matching upstream libyuv/source/row_neon64.cc.

// 16 px x 2 rows per iteration -> 8 interleaved (U,V) pairs (16 bytes) via
// ARMv8.2 I8MM usmmla: unsigned 2x8 averaged pixels x signed 8x2 {U, V}
// weights directly produce interleaved [U0, V0, U1, V1] outputs for linear
// str q0 storage without st2 interleaving or bias shifting.
void RGBToNV12UVRow_NEON_I8MM(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "ldr        s20, [%[c], #16]                         \n"  // kRGBToU
      "ldr        s21, [%[c], #32]                         \n"  // kRGBToV
      "ldr        h25, [%[c], #64]                         \n"  // kAddUV
      "dup        v25.8h, v25.h[0]                         \n"
      "movi       v31.16b, #0                              \n"
      "zip1       v20.4s, v20.4s, v31.4s                   \n"  // [U,0]
      "zip1       v21.4s, v21.4s, v31.4s                   \n"  // [V,0]
      "trn1       v20.2d, v20.2d, v21.2d                   \n"  // [U,0 | V,0]
      "1:                                                  \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48 \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src1]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "rshrn      v0.8b, v0.8h, #2                         \n"
      "rshrn      v1.8b, v1.8h, #2                         \n"
      "rshrn      v2.8b, v2.8h, #2                         \n"
      "zip1       v16.16b, v0.16b, v1.16b                  \n"
      "zip1       v17.16b, v2.16b, v31.16b                 \n"
      "zip1       v4.8h, v16.8h, v17.8h                    \n"
      "zip2       v5.8h, v16.8h, v17.8h                    \n"
      "zip1       v6.4s, v4.4s, v31.4s                     \n"  // [p0,0,p1,0]
      "zip2       v7.4s, v4.4s, v31.4s                     \n"  // [p2,0,p3,0]
      "zip1       v8.4s, v5.4s, v31.4s                     \n"  // [p4,0,p5,0]
      "zip2       v9.4s, v5.4s, v31.4s                     \n"  // [p6,0,p7,0]
      "movi       v0.4s, #0                                \n"
      "movi       v1.4s, #0                                \n"
      "movi       v2.4s, #0                                \n"
      "movi       v3.4s, #0                                \n"
      "usmmla     v0.4s, v6.16b, v20.16b                   \n"  // U0,V0,U1,V1
      "usmmla     v1.4s, v7.16b, v20.16b                   \n"  // U2,V2,U3,V3
      "usmmla     v2.4s, v8.16b, v20.16b                   \n"  // U4,V4,U5,V5
      "usmmla     v3.4s, v9.16b, v20.16b                   \n"  // U6,V6,U7,V7
      "uzp1       v0.8h, v0.8h, v1.8h                      \n"
      "uzp1       v1.8h, v2.8h, v3.8h                      \n"
      "subhn      v0.8b, v25.8h, v0.8h                     \n"
      "subhn2     v0.16b, v25.8h, v1.8h                    \n"
      "str        q0, [%[dst_uv]], #16                     \n"
      "b.gt       1b                                       \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v8",
        "v9", "v16", "v17", "v20", "v21", "v25", "v31");
}

// 16 px x 2 rows per iteration -> 8 U + 8 V bytes via ARMv8.2 I8MM usdot
// (unsigned averaged RGB24 pixels x signed kRGBToU / kRGBToV weights).
void RGBToUVRow_NEON_I8MM(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_u,
                          uint8_t* dst_v,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width) {
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "ldr        q20, [%[c], #16]                         \n"  // kRGBToU
      "ldr        q21, [%[c], #32]                         \n"  // kRGBToV
      "ldr        h25, [%[c], #64]                         \n"  // kAddUV
      "dup        v25.8h, v25.h[0]                         \n"
      "movi       v31.16b, #0                              \n"
      "1:                                                  \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48 \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src1]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "rshrn      v0.8b, v0.8h, #2                         \n"
      "rshrn      v1.8b, v1.8h, #2                         \n"
      "rshrn      v2.8b, v2.8h, #2                         \n"
      "zip1       v16.16b, v0.16b, v1.16b                  \n"
      "zip1       v17.16b, v2.16b, v31.16b                 \n"
      "zip1       v4.8h, v16.8h, v17.8h                    \n"
      "zip2       v5.8h, v16.8h, v17.8h                    \n"
      "movi       v0.4s, #0                                \n"
      "movi       v1.4s, #0                                \n"
      "movi       v2.4s, #0                                \n"
      "movi       v3.4s, #0                                \n"
      "usdot      v0.4s, v4.16b, v20.16b                   \n"
      "usdot      v1.4s, v5.16b, v20.16b                   \n"
      "usdot      v2.4s, v4.16b, v21.16b                   \n"
      "usdot      v3.4s, v5.16b, v21.16b                   \n"
      "uzp1       v0.8h, v0.8h, v1.8h                      \n"
      "uzp1       v1.8h, v2.8h, v3.8h                      \n"
      "subhn      v0.8b, v25.8h, v0.8h                     \n"
      "subhn      v1.8b, v25.8h, v1.8h                     \n"
      "str        d0, [%[dst_u]], #8                       \n"
      "str        d1, [%[dst_v]], #8                       \n"
      "b.gt       1b                                       \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v20", "v21", "v25", "v31");
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_NEON_I8MM)
