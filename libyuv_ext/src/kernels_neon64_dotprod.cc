#include "kernels.h"

#if defined(LYE_ENABLE_NEON_DOTPROD)

#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

namespace {

// Single-register 16-byte TBL indices extracting four 3-byte RGB24/RAW pixels
// into zero-padded 4-byte quads [c0, c1, c2, 0] for udot. Using ext + 1-reg
// tbl reduces Cortex-A76 table-lookup uOp pressure versus 2-register tbl.
alignas(16) constexpr uint8_t kRgb24QuadIdx0[16] = {
    0, 1, 2, 255, 3, 4, 5, 255, 6, 7, 8, 255, 9, 10, 11, 255,
};
alignas(16) constexpr uint8_t kRgb24QuadIdxLast[16] = {
    4, 5, 6, 255, 7, 8, 9, 255, 10, 11, 12, 255, 13, 14, 15, 255,
};

}  // namespace

// 16 pixels per iteration: exact 48 RGB24/RAW bytes loaded linearly via ld1
// (zero over-read), unpacked into 4-byte padded quads via ext + 1-reg tbl, and
// accumulated via ARMv8.2 DotProd udot.
void RGBToYRow_NEON_DotProd(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  asm volatile(
      "ldr        q18, [%[c], #0]                          \n"  // {Y0,Y1,Y2,0}x4
      "ldr        q19, [%[c], #48]                         \n"  // {add_y}x8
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
      "addhn2     v0.16b, v1.8h, v19.8h                    \n"
      "str        q0, [%[dst_y]], #16                      \n"
      "b.gt       1b                                       \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants), [idx0] "r"(kRgb24QuadIdx0),
        [idx3] "r"(kRgb24QuadIdxLast)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25");
}

// Shared ARMv8.2 DotProd 16x2 RGB24 -> 8 U (v0.8b) + 8 V (v1.8b) core using
// signed sdot with exact 0x80 XOR bias shift:
//   c' = (int8_t)(c ^ 0x80) = c - 128
//   sum(c_i * w_i) = 128 * sum(w_i) + sdot(c', w)
// Exact mod 2^16 -> subhn produces bit-exact (add_uv - dot) >> 8 for all
// standard and arbitrary int8_t ArgbConstants matrices.
#define LYE_NEON64_DOTPROD_UV_SETUP                        \
  "ldr        q20, [%[c], #16]                         \n" \
  "ldr        q21, [%[c], #32]                         \n" \
  "ldr        h25, [%[c], #64]                         \n" \
  "dup        v25.8h, v25.h[0]                         \n" \
  "movi       v31.16b, #0                              \n" \
  "movi       v29.16b, #0x80                           \n" \
  "movi       v22.4s, #0                               \n" \
  "movi       v23.4s, #0                               \n" \
  "sdot       v22.4s, v29.16b, v20.16b                 \n" \
  "sdot       v23.4s, v29.16b, v21.16b                 \n" \
  "neg        v22.4s, v22.4s                           \n" \
  "neg        v23.4s, v23.4s                           \n"

#define LYE_NEON64_DOTPROD_UV_BODY                             \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48     \n" \
  "ld3        {v4.16b, v5.16b, v6.16b}, [%[src1]], #48     \n" \
  "subs       %w[width], %w[width], #16                    \n" \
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
  "eor        v4.16b, v4.16b, v29.16b                      \n" \
  "eor        v5.16b, v5.16b, v29.16b                      \n" \
  "mov        v0.16b, v22.16b                              \n" \
  "mov        v1.16b, v22.16b                              \n" \
  "mov        v2.16b, v23.16b                              \n" \
  "mov        v3.16b, v23.16b                              \n" \
  "sdot       v0.4s, v4.16b, v20.16b                       \n" \
  "sdot       v1.4s, v5.16b, v20.16b                       \n" \
  "sdot       v2.4s, v4.16b, v21.16b                       \n" \
  "sdot       v3.4s, v5.16b, v21.16b                       \n" \
  "uzp1       v0.8h, v0.8h, v1.8h                          \n" \
  "uzp1       v1.8h, v2.8h, v3.8h                          \n" \
  "subhn      v0.8b, v25.8h, v0.8h                         \n" \
  "subhn      v1.8b, v25.8h, v1.8h                         \n"

void RGBToNV12UVRow_NEON_DotProd(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      LYE_NEON64_DOTPROD_UV_SETUP
      "1:                                                  \n"
      LYE_NEON64_DOTPROD_UV_BODY
      "st2        {v0.8b, v1.8b}, [%[dst_uv]], #16         \n"
      "b.gt       1b                                       \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v20", "v21", "v22", "v23", "v25", "v29", "v31");
}

void RGBToUVRow_NEON_DotProd(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_u,
                             uint8_t* dst_v,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width) {
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      LYE_NEON64_DOTPROD_UV_SETUP
      "1:                                                  \n"
      LYE_NEON64_DOTPROD_UV_BODY
      "str        d0, [%[dst_u]], #8                       \n"
      "str        d1, [%[dst_v]], #8                       \n"
      "b.gt       1b                                       \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v20", "v21", "v22", "v23", "v25", "v29", "v31");
}

#undef LYE_NEON64_DOTPROD_UV_BODY
#undef LYE_NEON64_DOTPROD_UV_SETUP

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_NEON_DOTPROD)
