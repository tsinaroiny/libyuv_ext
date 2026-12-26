#include "kernels.h"

#if defined(LYE_ENABLE_NEON_I8MM)

#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

namespace {

alignas(16) constexpr uint8_t kRgb24QuadIdx0[16] = {
    0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255,
};
alignas(16) constexpr uint8_t kRgb24QuadIdxLast[16] = {
    4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255,
};

}  // namespace

// 16 pixels per iteration: exact 48 RGB24/RAW bytes -> 16 Y bytes via ARMv8.2
// I8MM sudot (signed XOR-shifted pixels x unsigned kRGBToY coefficients), with
// add_y + 128*(Y0+Y1+Y2) pre-folded into the 32-bit accumulator v19.
void RGBToYRow_NEON_I8MM(const uint8_t* src_rgb,
                         uint8_t* dst_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  asm volatile(
      "ldr        s18, [%[c], #0]                          \n"  // {Y0,Y1,Y2,0}
      "ldr        h19, [%[c], #48]                         \n"  // add_y
      "uxtl       v19.4s, v19.4h                           \n"
      "dup        v19.4s, v19.s[0]                         \n"
      "movi       v29.16b, #0x80                           \n"  // -128 (i8)
      "movi       v28.4s, #0                               \n"
      "sudot      v28.4s, v29.16b, v18.4b[0]               \n"  // -128*sum(Y)
      "sub        v19.4s, v19.4s, v28.4s                   \n"  // add_y+128*sum
      "ldr        q24, [%[idx0]]                           \n"
      "ldr        q25, [%[idx3]]                           \n"
      "1:                                                  \n"
      "ld1        {v4.16b, v5.16b, v6.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "ext        v7.16b, v4.16b, v5.16b, #12              \n"
      "ext        v16.16b, v5.16b, v6.16b, #8              \n"
      "tbl        v20.16b, {v4.16b}, v24.16b               \n"
      "tbl        v21.16b, {v7.16b}, v24.16b               \n"
      "tbl        v22.16b, {v16.16b}, v24.16b              \n"
      "tbl        v23.16b, {v6.16b}, v25.16b               \n"
      "eor        v20.16b, v20.16b, v29.16b                \n"
      "eor        v21.16b, v21.16b, v29.16b                \n"
      "eor        v22.16b, v22.16b, v29.16b                \n"
      "eor        v23.16b, v23.16b, v29.16b                \n"
      "mov        v0.16b, v19.16b                          \n"
      "mov        v1.16b, v19.16b                          \n"
      "mov        v2.16b, v19.16b                          \n"
      "mov        v3.16b, v19.16b                          \n"
      "sudot      v0.4s, v20.16b, v18.4b[0]                \n"
      "sudot      v1.4s, v21.16b, v18.4b[0]                \n"
      "sudot      v2.4s, v22.16b, v18.4b[0]                \n"
      "sudot      v3.4s, v23.16b, v18.4b[0]                \n"
      "shrn       v0.4h, v0.4s, #8                         \n"
      "shrn2      v0.8h, v1.4s, #8                         \n"
      "shrn       v2.4h, v2.4s, #8                         \n"
      "shrn2      v2.8h, v3.4s, #8                         \n"
      "xtn        v0.8b, v0.8h                             \n"
      "xtn2       v0.16b, v2.8h                            \n"
      "str        q0, [%[dst_y]], #16                      \n"
      "b.gt       1b                                       \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants), [idx0] "r"(kRgb24QuadIdx0),
        [idx3] "r"(kRgb24QuadIdxLast)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v28", "v29");
}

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
