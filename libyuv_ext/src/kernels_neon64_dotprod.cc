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

// 2x unrolled 32 pixels/iter (+ 16-px cleanup): loads exact 96 RGB24/RAW bytes
// linearly via ld1 (zero over-read), interleaves ext+tbl unpack and udot across
// two 16-px groups using only caller-saved registers, and writes 32 Y bytes via
// paired stp. Single-row linear kernel omits prfm (verified faster on A55).
void RGBToYRow_NEON_DotProd(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "ldr        q18, [%[c], #0]                          \n"  // {Y0,Y1,Y2,0}x4
      "ldr        q19, [%[c], #48]                         \n"  // {add_y}x8
      "ldr        q24, [%[idx0]]                           \n"
      "ldr        q25, [%[idx3]]                           \n"
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      "ld1        {v4.16b, v5.16b, v6.16b}, [%[src_rgb]], #48 \n"
      "ld1        {v26.16b, v27.16b, v28.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #32                \n"
      "ext        v7.16b, v4.16b, v5.16b, #12              \n"
      "ext        v16.16b, v5.16b, v6.16b, #8              \n"
      "ext        v29.16b, v26.16b, v27.16b, #12           \n"
      "ext        v30.16b, v27.16b, v28.16b, #8            \n"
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
      "tbl        v4.16b, {v26.16b}, v24.16b               \n"
      "tbl        v5.16b, {v29.16b}, v24.16b               \n"
      "udot       v2.4s, v22.16b, v18.16b                  \n"
      "udot       v3.4s, v23.16b, v18.16b                  \n"
      "tbl        v6.16b, {v30.16b}, v24.16b               \n"
      "tbl        v7.16b, {v28.16b}, v25.16b               \n"
      "movi       v16.16b, #0                              \n"
      "movi       v17.16b, #0                              \n"
      "movi       v20.16b, #0                              \n"
      "movi       v21.16b, #0                              \n"
      "udot       v16.4s, v4.16b, v18.16b                  \n"
      "udot       v17.4s, v5.16b, v18.16b                  \n"
      "uzp1       v0.8h, v0.8h, v1.8h                      \n"
      "uzp1       v1.8h, v2.8h, v3.8h                      \n"
      "udot       v20.4s, v6.16b, v18.16b                  \n"
      "udot       v21.4s, v7.16b, v18.16b                  \n"
      "addhn      v0.8b, v0.8h, v19.8h                     \n"
      "addhn2     v0.16b, v1.8h, v19.8h                    \n"
      "uzp1       v16.8h, v16.8h, v17.8h                   \n"
      "uzp1       v17.8h, v20.8h, v21.8h                   \n"
      "addhn      v16.8b, v16.8h, v19.8h                   \n"
      "addhn2     v16.16b, v17.8h, v19.8h                  \n"
      "stp        q0, q16, [%[dst_y]], #32                 \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      "ld1        {v4.16b, v5.16b, v6.16b}, [%[src_rgb]], #48 \n"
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
      "3:                                                  \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants), [idx0] "r"(kRgb24QuadIdx0),
        [idx3] "r"(kRgb24QuadIdxLast)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
        "v27", "v28", "v29", "v30");
}

// Shared ARMv8.2 DotProd 2x-unrolled 32x2 RGB24 -> 16 U (v0.16b) + 16 V
// (v1.16b) core using signed sdot with exact 0x80 XOR bias folded into add_uv:
//   c' = (int8_t)(c ^ 0x80) = c - 128
//   sdot(c', w) = dot(c, w) + sdot(0x80, w)
//   (add_uv - dot(c, w)) mod 2^16 == ((add_uv + sdot(0x80, w)) - sdot(c', w))
// Folding the bias into v25 (add_uv_U) and v26 (add_uv_V) once in the prologue
// lets the inner loop use 0-cycle movi #0 accumulator resets and 3 pre-zip eor
// instructions (since w[3] == 0), while dual-row prfm hides DRAM stride stalls.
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
  "uzp1       v22.8h, v22.8h, v22.8h                   \n" \
  "uzp1       v23.8h, v23.8h, v23.8h                   \n" \
  "add        v26.8h, v25.8h, v23.8h                   \n" \
  "add        v25.8h, v25.8h, v22.8h                   \n"

// 32 px x 2 rows -> 16 U (v0.16b) + 16 V (v1.16b), caller-saved regs only.
#define LYE_NEON64_DOTPROD_UV_BODY32                           \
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
  "eor        v0.16b, v0.16b, v29.16b                      \n" \
  "eor        v1.16b, v1.16b, v29.16b                      \n" \
  "eor        v2.16b, v2.16b, v29.16b                      \n" \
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
  "sdot       v0.4s, v4.16b, v20.16b                       \n" \
  "sdot       v16.4s, v4.16b, v21.16b                      \n" \
  "sdot       v1.4s, v5.16b, v20.16b                       \n" \
  "sdot       v17.4s, v5.16b, v21.16b                      \n" \
  "sdot       v2.4s, v6.16b, v20.16b                       \n" \
  "sdot       v18.4s, v6.16b, v21.16b                      \n" \
  "sdot       v3.4s, v7.16b, v20.16b                       \n" \
  "sdot       v19.4s, v7.16b, v21.16b                      \n" \
  "uzp1       v0.8h, v0.8h, v1.8h                          \n" \
  "uzp1       v2.8h, v2.8h, v3.8h                          \n" \
  "uzp1       v16.8h, v16.8h, v17.8h                       \n" \
  "uzp1       v18.8h, v18.8h, v19.8h                       \n" \
  "subhn      v0.8b, v25.8h, v0.8h                         \n" \
  "subhn2     v0.16b, v25.8h, v2.8h                        \n" \
  "subhn      v1.8b, v26.8h, v16.8h                        \n" \
  "subhn2     v1.16b, v26.8h, v18.8h                       \n"

// 16 px x 2 rows cleanup -> 8 U (v0.8b) + 8 V (v1.8b).
#define LYE_NEON64_DOTPROD_UV_BODY16                           \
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
  "eor        v4.16b, v4.16b, v29.16b                      \n" \
  "eor        v5.16b, v5.16b, v29.16b                      \n" \
  "movi       v0.4s, #0                                    \n" \
  "movi       v1.4s, #0                                    \n" \
  "movi       v2.4s, #0                                    \n" \
  "movi       v3.4s, #0                                    \n" \
  "sdot       v0.4s, v4.16b, v20.16b                       \n" \
  "sdot       v1.4s, v5.16b, v20.16b                       \n" \
  "sdot       v2.4s, v4.16b, v21.16b                       \n" \
  "sdot       v3.4s, v5.16b, v21.16b                       \n" \
  "uzp1       v0.8h, v0.8h, v1.8h                          \n" \
  "uzp1       v1.8h, v2.8h, v3.8h                          \n" \
  "subhn      v0.8b, v25.8h, v0.8h                         \n" \
  "subhn      v1.8b, v26.8h, v1.8h                         \n"

void RGBToNV12UVRow_NEON_DotProd(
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
      LYE_NEON64_DOTPROD_UV_SETUP
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      LYE_NEON64_DOTPROD_UV_BODY32
      "st2        {v0.16b, v1.16b}, [%[dst_uv]], #32       \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      LYE_NEON64_DOTPROD_UV_BODY16
      "st2        {v0.8b, v1.8b}, [%[dst_uv]], #16         \n"
      "3:                                                  \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
        "v29", "v31");
}

void RGBToUVRow_NEON_DotProd(const uint8_t* src_rgb,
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
      LYE_NEON64_DOTPROD_UV_SETUP
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      LYE_NEON64_DOTPROD_UV_BODY32
      "str        q0, [%[dst_u]], #16                      \n"
      "str        q1, [%[dst_v]], #16                      \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      LYE_NEON64_DOTPROD_UV_BODY16
      "str        d0, [%[dst_u]], #8                       \n"
      "str        d1, [%[dst_v]], #8                       \n"
      "3:                                                  \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26",
        "v29", "v31");
}

#undef LYE_NEON64_DOTPROD_UV_SETUP
#undef LYE_NEON64_DOTPROD_UV_BODY32
#undef LYE_NEON64_DOTPROD_UV_BODY16

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_NEON_DOTPROD)
