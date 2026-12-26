#include "kernels.h"

#if defined(LYE_ENABLE_NEON) && !defined(__aarch64__) && \
    (defined(__ARM_NEON__) || defined(__ARM_NEON))

#include <stddef.h>
#include <stdint.h>

#include <cstring>

namespace libyuv_ext {
namespace internal {

// Self-contained ARM32 (ARMv7 NEON) 1-step vst3.8 / vld3.8 / vst2.8 / vld2.8
// row kernels. Every written register, "cc", and "memory" is listed in the
// clobber list.

#define LYE_NEON32_READYUY2                           \
  "vld2.8     {d0, d2}, [%[src_yuy2]]!            \n" \
  "vmovl.u8   q0, d0                              \n" \
  "vmov.u8    d3, d2                              \n" \
  "vsli.u16   q0, q0, #8                          \n" \
  "vsli.u16   d2, d2, #8                          \n" \
  "vsri.u16   d3, d3, #8                          \n"

#define LYE_NEON32_READUYVY                           \
  "vld2.8     {d2, d3}, [%[src_uyvy]]!            \n" \
  "vmovl.u8   q0, d3                              \n" \
  "vmov.u8    d3, d2                              \n" \
  "vsli.u16   q0, q0, #8                          \n" \
  "vsli.u16   d2, d2, #8                          \n" \
  "vsri.u16   d3, d3, #8                          \n"

#define LYE_NEON32_YUVTORGB_SETUP                                     \
  "vld1.16    {d31}, [%[rgb_coeff_bias]]                          \n" \
  "vld4.8     {d26[], d27[], d28[], d29[]}, [%[uv_coeff]]         \n" \
  "vdup.u16   q10, d31[1]                                         \n" \
  "vdup.u16   q11, d31[2]                                         \n" \
  "vdup.u16   q12, d31[3]                                         \n" \
  "vdup.u16   d31, d31[0]                                         \n"

#define LYE_NEON32_YUVTORGB                                \
  "vmull.u16  q2, d1, d31                    \n"           \
  "vmull.u8   q8, d3, d29                    \n" /* DGV */ \
  "vmull.u16  q0, d0, d31                    \n"           \
  "vmlal.u8   q8, d2, d28                    \n" /* DG  */ \
  "vmull.u8   q9, d2, d26                    \n" /* DB  */ \
  "vmull.u8   q3, d3, d27                    \n" /* DR  */ \
  "vqshrn.u32 d0, q0, #16                    \n"           \
  "vqshrn.u32 d1, q2, #16                    \n" /* Y   */ \
  "vadd.u16   q1, q0, q11                    \n" /* G   */ \
  "vadd.u16   q2, q0, q3                     \n" /* R   */ \
  "vadd.u16   q0, q0, q9                     \n" /* B   */ \
  "vqsub.u16  q1, q1, q8                     \n" /* G   */ \
  "vqsub.u16  q2, q2, q12                    \n" /* R   */ \
  "vqsub.u16  q0, q0, q10                    \n" /* B   */

#define LYE_NEON32_RGBTORGB8                             \
  "vqshrn.u16 d4, q2, #6                     \n" /* R */ \
  "vqshrn.u16 d2, q1, #6                     \n" /* G */ \
  "vqshrn.u16 d0, q0, #6                     \n" /* B */

#define LYE_NEON32_STORERGB24 "vst3.8     {d0, d2, d4}, [%[dst_rgb24]]!    \n"

// All registers in q0..q3, q8..q15 (d0..d7, d16..d31) are caller-saved on
// AAPCS ARM32; avoiding q4..q7 eliminates vpush/vpop prologue/epilogue spills.
#define LYE_NEON32_YUV_CLOBBERS                                            \
  "memory", "cc", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q11", "q12", \
      "q13", "q14", "d31"

void YUY2ToRGB24Row_NEON(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      LYE_NEON32_YUVTORGB_SETUP
      "1:                                    \n" LYE_NEON32_READYUY2
          LYE_NEON32_YUVTORGB LYE_NEON32_RGBTORGB8
      "subs       %[width], %[width], #8     \n" LYE_NEON32_STORERGB24
      "bgt        1b                         \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(&yuvconstants->kUVCoeff), [rgb_coeff_bias] "r"(
                                                     &yuvconstants
                                                          ->kRGBCoeffBias)
      : LYE_NEON32_YUV_CLOBBERS);
}

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      LYE_NEON32_YUVTORGB_SETUP
      "1:                                    \n" LYE_NEON32_READUYVY
          LYE_NEON32_YUVTORGB LYE_NEON32_RGBTORGB8
      "subs       %[width], %[width], #8     \n" LYE_NEON32_STORERGB24
      "bgt        1b                         \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(&yuvconstants->kUVCoeff), [rgb_coeff_bias] "r"(
                                                     &yuvconstants
                                                          ->kRGBCoeffBias)
      : LYE_NEON32_YUV_CLOBBERS);
}

// 2x unrolled 16 pixels/iter (+ 8-px cleanup) grayscale reading
// kRGBCoeffBias[0] (yg) and kRGBCoeffBias[4] (yb) directly. Interleaves the
// two 8-px halves to hide in-order Cortex-A53 multiply/shift latency using
// only caller-saved registers.
void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* const bias_bytes =
      reinterpret_cast<const uint8_t*>(&yuvconstants->kRGBCoeffBias);
  asm volatile(
      "vld1.16    {d31[]}, [%[yg_ptr]]              \n"
      "vld1.16    {d24[]}, [%[yb_ptr]]              \n"
      "vmov       d25, d24                          \n"  // q12 = yb x8
      "vmov.i16   q13, #0                           \n"  // q13 = 0 x8
      "cmp        %[width], #16                     \n"
      "blt        2f                                \n"
      "1:                                           \n"
      "vld1.8     {q0}, [%[src_y]]!                 \n"
      "vmovl.u8   q1, d1                            \n"
      "vmovl.u8   q0, d0                            \n"
      "vsli.u16   q0, q0, #8                        \n"
      "vsli.u16   q1, q1, #8                        \n"
      "vmull.u16  q8, d0, d31                       \n"
      "vmull.u16  q9, d1, d31                       \n"
      "vmull.u16  q10, d2, d31                      \n"
      "vmull.u16  q11, d3, d31                      \n"
      "vshrn.u32  d0, q8, #16                       \n"
      "vshrn.u32  d1, q9, #16                       \n"
      "vshrn.u32  d2, q10, #16                      \n"
      "vshrn.u32  d3, q11, #16                      \n"
      "vqadd.s16  q0, q0, q12                       \n"
      "vqadd.s16  q1, q1, q12                       \n"
      "vmax.s16   q0, q0, q13                       \n"
      "vmax.s16   q1, q1, q13                       \n"
      "vqshrn.u16 d0, q0, #6                        \n"
      "vqshrn.u16 d1, q1, #6                        \n"
      "vmov       q1, q0                            \n"
      "vmov       q2, q0                            \n"
      "subs       %[width], %[width], #16           \n"
      "vst3.8     {d0, d2, d4}, [%[dst_rgb24]]!     \n"
      "vst3.8     {d1, d3, d5}, [%[dst_rgb24]]!     \n"
      "cmp        %[width], #16                     \n"
      "bge        1b                                \n"
      "2:                                           \n"
      "cmp        %[width], #8                      \n"
      "blt        3f                                \n"
      "vld1.8     {d0}, [%[src_y]]!                 \n"
      "vmovl.u8   q0, d0                            \n"
      "vsli.u16   q0, q0, #8                        \n"
      "vmull.u16  q8, d0, d31                       \n"
      "vmull.u16  q9, d1, d31                       \n"
      "vshrn.u32  d0, q8, #16                       \n"
      "vshrn.u32  d1, q9, #16                       \n"
      "vqadd.s16  q0, q0, q12                       \n"
      "vmax.s16   q0, q0, q13                       \n"
      "vqshrn.u16 d0, q0, #6                        \n"
      "vmov       d1, d0                            \n"
      "vmov       d2, d0                            \n"
      "vst3.8     {d0, d1, d2}, [%[dst_rgb24]]!     \n"
      "3:                                           \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      : [yg_ptr] "r"(bias_bytes), [yb_ptr] "r"(bias_bytes + 8)
      : "memory", "cc", "q0", "q1", "q2", "q8", "q9", "q10", "q11", "q12",
        "q13", "d31");
}

// 2x unrolled 16 pixels/iter (+ 8-px cleanup) J400 -> RGB24 using caller-saved
// q8..q10.
void J400ToRGB24Row_NEON(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "cmp        %[width], #16                     \n"
      "blt        2f                                \n"
      "1:                                           \n"
      "vld1.8     {q8}, [%[src_y]]!                 \n"
      "subs       %[width], %[width], #16           \n"
      "vmov       d18, d16                          \n"
      "vmov       d20, d16                          \n"
      "vst3.8     {d16, d18, d20}, [%[dst_rgb24]]!  \n"
      "vmov       d19, d17                          \n"
      "vmov       d21, d17                          \n"
      "vst3.8     {d17, d19, d21}, [%[dst_rgb24]]!  \n"
      "cmp        %[width], #16                     \n"
      "bge        1b                                \n"
      "2:                                           \n"
      "cmp        %[width], #8                      \n"
      "blt        3f                                \n"
      "vld1.8     {d20}, [%[src_y]]!                \n"
      "vmov       d21, d20                          \n"
      "vmov       d22, d20                          \n"
      "vst3.8     {d20, d21, d22}, [%[dst_rgb24]]!  \n"
      "3:                                           \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      :
      : "memory", "cc", "q8", "q9", "q10", "d22");
}

// 2x unrolled 16 pixels/iter (+ 8-px cleanup): 48 RGB24/RAW bytes -> 16 Y
// bytes via interleaved dual-accumulator vmull/vmlal (breaks in-order A53
// RAW stalls) and 16B vst1.8 {q0}, using only caller-saved registers.
void RGBToYRow_NEON(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t coeff_0 = argbconstants->kRGBToY[0];
  const uint8_t coeff_1 = argbconstants->kRGBToY[1];
  const uint8_t coeff_2 = argbconstants->kRGBToY[2];
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vdup.u8    d18, %[coeff_0]                   \n"
      "vdup.u8    d19, %[coeff_1]                   \n"
      "vdup.u8    d20, %[coeff_2]                   \n"
      "vdup.u16   q11, %[add_y]                     \n"
      "cmp        %[width], #16                     \n"
      "blt        2f                                \n"
      "1:                                           \n"
      "vld3.8     {d0, d2, d4}, [%[src_rgb]]!       \n"
      "vld3.8     {d1, d3, d5}, [%[src_rgb]]!       \n"
      "subs       %[width], %[width], #16           \n"
      "vmull.u8   q8, d0, d18                       \n"
      "vmull.u8   q12, d1, d18                      \n"
      "vmlal.u8   q8, d2, d19                       \n"
      "vmlal.u8   q12, d3, d19                      \n"
      "vmlal.u8   q8, d4, d20                       \n"
      "vmlal.u8   q12, d5, d20                      \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vaddhn.i16 d1, q12, q11                      \n"
      "vst1.8     {q0}, [%[dst_y]]!                 \n"
      "cmp        %[width], #16                     \n"
      "bge        1b                                \n"
      "2:                                           \n"
      "cmp        %[width], #8                      \n"
      "blt        3f                                \n"
      "vld3.8     {d0, d1, d2}, [%[src_rgb]]!       \n"
      "vmull.u8   q8, d0, d18                       \n"
      "vmlal.u8   q8, d1, d19                       \n"
      "vmlal.u8   q8, d2, d20                       \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vst1.8     {d0}, [%[dst_y]]!                 \n"
      "3:                                           \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [coeff_0] "r"(coeff_0), [coeff_1] "r"(coeff_1), [coeff_2] "r"(coeff_2),
        [add_y] "r"(add_y)
      : "memory", "cc", "q0", "q1", "q2", "q8", "q9", "d20", "q11", "q12");
}

// Shared ARM32 caller-saved UV constant load: places s16 U weights into d6 and
// V weights into d7 (d0..d7 satisfies ARMv7 scalar-indexed vmul/vmla.s16
// Dm[lane] encoding) and add_uv into q15. Eliminates 6x in-loop vdup.16 and
// uses zero callee-saved q4..q7 registers.
#define LYE_NEON32_RGBTOUV_SETUP                    \
  "vld1.8     {d0}, [%[k_u]]                    \n" \
  "vld1.8     {d1}, [%[k_v]]                    \n" \
  "vld1.16    {q15}, [%[k_add_uv]]              \n" \
  "vmovl.s8   q8, d0                            \n" \
  "vmovl.s8   q9, d1                            \n" \
  "vmov       d6, d16                           \n" \
  "vmov       d7, d18                           \n"

// Shared lane-indexed UV dot product + narrowing subtract from averaged
// channels in q0, q1, q2 -> U in d0, V in d1.
#define LYE_NEON32_RGBTOUV_MATH                     \
  "vmul.s16   q8, q0, d6[0]                     \n" \
  "vmul.s16   q9, q0, d7[0]                     \n" \
  "vmla.s16   q8, q1, d6[1]                     \n" \
  "vmla.s16   q9, q1, d7[1]                     \n" \
  "vmla.s16   q8, q2, d6[2]                     \n" \
  "vmla.s16   q9, q2, d7[2]                     \n" \
  "vsubhn.s16 d0, q15, q8                       \n" \
  "vsubhn.s16 d1, q15, q9                       \n"

// 16 pixels x 2 rows per iteration: 2x48 RGB24/RAW bytes -> 8 interleaved UV
// pairs (16 bytes) written directly via vst2.8 (zero scratch U/V buffers, zero
// in-loop vdup.16, zero callee-saved q4..q7 spills).
void RGBToNV12UVRow_NEON(const uint8_t* src_rgb,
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
      LYE_NEON32_RGBTOUV_SETUP
      "1:                                           \n"
      "vld3.8     {d0, d2, d4}, [%[src_rgb]]!       \n"
      "vld3.8     {d1, d3, d5}, [%[src_rgb]]!       \n"
      "pld        [%[src_rgb], #448]                \n"
      "subs       %[width], %[width], #16           \n"
      "vpaddl.u8  q0, q0                            \n"
      "vpaddl.u8  q1, q1                            \n"
      "vpaddl.u8  q2, q2                            \n"
      "vld3.8     {d16, d18, d20}, [%[src_rgb_next]]! \n"
      "vld3.8     {d17, d19, d21}, [%[src_rgb_next]]! \n"
      "pld        [%[src_rgb_next], #448]           \n"
      "vpadal.u8  q0, q8                            \n"
      "vpadal.u8  q1, q9                            \n"
      "vpadal.u8  q2, q10                           \n"
      "vrshr.u16  q0, q0, #2                        \n"
      "vrshr.u16  q1, q1, #2                        \n"
      "vrshr.u16  q2, q2, #2                        \n"
      LYE_NEON32_RGBTOUV_MATH
      "vst2.8     {d0, d1}, [%[dst_uv]]!            \n"
      "bgt        1b                                \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [k_u] "r"(&argbconstants->kRGBToU), [k_v] "r"(&argbconstants->kRGBToV),
        [k_add_uv] "r"(&argbconstants->kAddUV)
      : "memory", "cc", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q15");
}

// 16 pixels x 2 rows per iteration (with single-row src_stride_rgb == 0 fast
// path for 4:2:2 / odd-height): writes 8 U + 8 V bytes directly to planar
// dst_u and dst_v using lane-indexed vmul/vmla.s16 and zero callee-saved regs.
void RGBToUVRow_NEON(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  if (width <= 0) {
    return;
  }
  if (src_stride_rgb == 0) {
    asm volatile(
        LYE_NEON32_RGBTOUV_SETUP
        "1:                                           \n"
        "vld3.8     {d0, d2, d4}, [%[src_rgb]]!       \n"
        "vld3.8     {d1, d3, d5}, [%[src_rgb]]!       \n"
        "subs       %[width], %[width], #16           \n"
        "vpaddl.u8  q0, q0                            \n"
        "vpaddl.u8  q1, q1                            \n"
        "vpaddl.u8  q2, q2                            \n"
        "vrshr.u16  q0, q0, #1                        \n"
        "vrshr.u16  q1, q1, #1                        \n"
        "vrshr.u16  q2, q2, #1                        \n"
        LYE_NEON32_RGBTOUV_MATH
        "vst1.8     {d0}, [%[dst_u]]!                 \n"
        "vst1.8     {d1}, [%[dst_v]]!                 \n"
        "bgt        1b                                \n"
        : [src_rgb] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
          [width] "+r"(width)
        : [k_u] "r"(&argbconstants->kRGBToU), [k_v] "r"(&argbconstants->kRGBToV),
          [k_add_uv] "r"(&argbconstants->kAddUV)
        : "memory", "cc", "q0", "q1", "q2", "q3", "q8", "q9", "q15");
    return;
  }
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      LYE_NEON32_RGBTOUV_SETUP
      "1:                                           \n"
      "vld3.8     {d0, d2, d4}, [%[src_rgb]]!       \n"
      "vld3.8     {d1, d3, d5}, [%[src_rgb]]!       \n"
      "pld        [%[src_rgb], #448]                \n"
      "subs       %[width], %[width], #16           \n"
      "vpaddl.u8  q0, q0                            \n"
      "vpaddl.u8  q1, q1                            \n"
      "vpaddl.u8  q2, q2                            \n"
      "vld3.8     {d16, d18, d20}, [%[src_rgb_next]]! \n"
      "vld3.8     {d17, d19, d21}, [%[src_rgb_next]]! \n"
      "pld        [%[src_rgb_next], #448]           \n"
      "vpadal.u8  q0, q8                            \n"
      "vpadal.u8  q1, q9                            \n"
      "vpadal.u8  q2, q10                           \n"
      "vrshr.u16  q0, q0, #2                        \n"
      "vrshr.u16  q1, q1, #2                        \n"
      "vrshr.u16  q2, q2, #2                        \n"
      LYE_NEON32_RGBTOUV_MATH
      "vst1.8     {d0}, [%[dst_u]]!                 \n"
      "vst1.8     {d1}, [%[dst_v]]!                 \n"
      "bgt        1b                                \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [k_u] "r"(&argbconstants->kRGBToU), [k_v] "r"(&argbconstants->kRGBToV),
        [k_add_uv] "r"(&argbconstants->kAddUV)
      : "memory", "cc", "q0", "q1", "q2", "q3", "q8", "q9", "q10", "q15");
}

#undef LYE_NEON32_RGBTOUV_SETUP
#undef LYE_NEON32_RGBTOUV_MATH

// 16 pixels per iteration: UYVY (32 B) -> Y (16 B) via vld2.8.
void UYVYToYRow_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src_uyvy]]!      \n"
      "subs       %[width], %[width], #16       \n"
      "vst1.8     {q1}, [%[dst_y]]!             \n"
      "bgt        1b                            \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1");
}

// 16 pixels per iteration: YUY2 (32 B) -> Y (16 B) via vld2.8 (even bytes q0).
void YUY2ToYRow_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src_yuy2]]!      \n"
      "subs       %[width], %[width], #16       \n"
      "vst1.8     {q0}, [%[dst_y]]!             \n"
      "bgt        1b                            \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1");
}

// --- I400/J400/UYVY/YUY2 single-pass range-mapping kernels (ARM32 NEON) ---
// 16 pixels/iter, zero callee-saved q4..q7 (zero vpush), no pld.
// Uses exact vqdmulh.s16 + vqadd.s16 + vqshrun.s16 #7 folding when yg <= 32767
// and yg + 2*yb fits in int16_t (33% fewer instructions than 32-bit vmull).

#define LYE_NEON32_TOJ400_MATH(Q_HI)                \
  "vsli.u16    q0, q0, #8                       \n" \
  "vsli.u16    " Q_HI ", " Q_HI ", #8           \n" \
  "veor        q0, q0, q14                      \n" \
  "veor        " Q_HI ", " Q_HI ", q14          \n" \
  "vqdmulh.s16 q0, q0, q15                      \n" \
  "vqdmulh.s16 " Q_HI ", " Q_HI ", q15          \n" \
  "vqadd.s16   q0, q0, q12                      \n" \
  "vqadd.s16   " Q_HI ", " Q_HI ", q12          \n" \
  "vqshrun.s16 d0, q0, #7                       \n" \
  "vqshrun.s16 d1, " Q_HI ", #7                 \n"

void I400ToJ400Row_NEON(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  const int32_t bias = static_cast<int32_t>(yg) + 2 * yb;
  if (yg > 32767u || bias < -32768 || bias > 32767) {
    I400ToJ400Row_C(src_y, dst_y, yuvconstants, width);
    return;
  }
  const uint16_t yg_u16 = static_cast<uint16_t>(yg);
  const uint16_t bias_u16 = static_cast<uint16_t>(bias);
  asm volatile(
      "vdup.u16    q15, %[yg]                       \n"
      "vdup.u16    q12, %[bias]                     \n"
      "vmov.i16    q14, #0x8000                     \n"
      "1:                                           \n"
      "vld1.8      {q0}, [%[src_y]]!                \n"
      "vmovl.u8    q1, d1                           \n"
      "vmovl.u8    q0, d0                           \n"
      LYE_NEON32_TOJ400_MATH("q1")
      "subs        %[width], %[width], #16          \n"
      "vst1.8      {q0}, [%[dst_y]]!                \n"
      "bgt         1b                               \n"
      : [src_y] "+r"(src_y), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yg] "r"(yg_u16), [bias] "r"(bias_u16)
      : "memory", "cc", "q0", "q1", "q12", "q14", "q15");
}

void UYVYToJ400Row_NEON(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  const int32_t bias = static_cast<int32_t>(yg) + 2 * yb;
  if (yg > 32767u || bias < -32768 || bias > 32767) {
    UYVYToJ400Row_C(src_uyvy, dst_y, yuvconstants, width);
    return;
  }
  const uint16_t yg_u16 = static_cast<uint16_t>(yg);
  const uint16_t bias_u16 = static_cast<uint16_t>(bias);
  asm volatile(
      "vdup.u16    q15, %[yg]                       \n"
      "vdup.u16    q12, %[bias]                     \n"
      "vmov.i16    q14, #0x8000                     \n"
      "1:                                           \n"
      "vld2.8      {q0, q1}, [%[src_uyvy]]!         \n"
      "vmovl.u8    q0, d2                           \n"
      "vmovl.u8    q2, d3                           \n"
      LYE_NEON32_TOJ400_MATH("q2")
      "subs        %[width], %[width], #16          \n"
      "vst1.8      {q0}, [%[dst_y]]!                \n"
      "bgt         1b                               \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yg] "r"(yg_u16), [bias] "r"(bias_u16)
      : "memory", "cc", "q0", "q1", "q2", "q12", "q14", "q15");
}

void YUY2ToJ400Row_NEON(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  const int32_t bias = static_cast<int32_t>(yg) + 2 * yb;
  if (yg > 32767u || bias < -32768 || bias > 32767) {
    YUY2ToJ400Row_C(src_yuy2, dst_y, yuvconstants, width);
    return;
  }
  const uint16_t yg_u16 = static_cast<uint16_t>(yg);
  const uint16_t bias_u16 = static_cast<uint16_t>(bias);
  asm volatile(
      "vdup.u16    q15, %[yg]                       \n"
      "vdup.u16    q12, %[bias]                     \n"
      "vmov.i16    q14, #0x8000                     \n"
      "1:                                           \n"
      "vld2.8      {q0, q1}, [%[src_yuy2]]!         \n"
      "vmovl.u8    q1, d1                           \n"
      "vmovl.u8    q0, d0                           \n"
      LYE_NEON32_TOJ400_MATH("q1")
      "subs        %[width], %[width], #16          \n"
      "vst1.8      {q0}, [%[dst_y]]!                \n"
      "bgt         1b                               \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yg] "r"(yg_u16), [bias] "r"(bias_u16)
      : "memory", "cc", "q0", "q1", "q12", "q14", "q15");
}

#undef LYE_NEON32_TOJ400_MATH

void J400ToI400Row_NEON(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t scale = static_cast<uint8_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vdup.u8    d18, %[scale]                     \n"
      "vdup.u16   q11, %[add_y]                     \n"
      "1:                                           \n"
      "vld1.8     {q0}, [%[src_y]]!                 \n"
      "subs       %[width], %[width], #16           \n"
      "vmull.u8   q8, d0, d18                       \n"
      "vmull.u8   q12, d1, d18                      \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vaddhn.i16 d1, q12, q11                      \n"
      "vst1.8     {q0}, [%[dst_y]]!                 \n"
      "bgt        1b                                \n"
      : [src_y] "+r"(src_y), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "q0", "q8", "d18", "q11", "q12");
}

void UYVYToI400MatrixRow_NEON(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t scale = static_cast<uint8_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vdup.u8    d18, %[scale]                     \n"
      "vdup.u16   q11, %[add_y]                     \n"
      "1:                                           \n"
      "vld2.8     {q0, q1}, [%[src_uyvy]]!          \n"
      "subs       %[width], %[width], #16           \n"
      "vmull.u8   q8, d2, d18                       \n"
      "vmull.u8   q12, d3, d18                      \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vaddhn.i16 d1, q12, q11                      \n"
      "vst1.8     {q0}, [%[dst_y]]!                 \n"
      "bgt        1b                                \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "q0", "q1", "q8", "d18", "q11", "q12");
}

void YUY2ToI400MatrixRow_NEON(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t scale = static_cast<uint8_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vdup.u8    d18, %[scale]                     \n"
      "vdup.u16   q11, %[add_y]                     \n"
      "1:                                           \n"
      "vld2.8     {q0, q1}, [%[src_yuy2]]!          \n"
      "subs       %[width], %[width], #16           \n"
      "vmull.u8   q8, d0, d18                       \n"
      "vmull.u8   q12, d1, d18                      \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vaddhn.i16 d1, q12, q11                      \n"
      "vst1.8     {q0}, [%[dst_y]]!                 \n"
      "bgt        1b                                \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "q0", "q1", "q8", "d18", "q11", "q12");
}

// 16 pixels x 2 rows per iteration: 2x32 UYVY bytes -> 8 interleaved UV pairs
// (16 B) via vld2.8 + vrhadd.u8 + dual-row pld without heap scratch buffer.
void UYVYToNVUVRow_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  asm volatile(
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src_uyvy]]!      \n"
      "pld        [%[src_uyvy], #448]           \n"
      "subs       %[width], %[width], #16       \n"
      "vld2.8     {q2, q3}, [%[src_uyvy_next]]! \n"
      "pld        [%[src_uyvy_next], #448]      \n"
      "vrhadd.u8  q8, q0, q2                    \n"
      "vst1.8     {q8}, [%[dst_uv]]!            \n"
      "bgt        1b                            \n"
      : [src_uyvy] "+r"(src_uyvy), [src_uyvy_next] "+r"(src_uyvy_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1", "q2", "q3", "q8");
}

// 2x unrolled single-pass 2-row fused UYVY -> NV12 (32 px x 2 rows/iter +
// 16-px cleanup): issues 1 pld per 64B cache line per row and interleaves
// stores between the two 16-px halves so Cortex-A53's small in-order store
// buffer never stalls, using only caller-saved q0..q3.
void UYVYToNV12Row_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "cmp        %[width], #32                 \n"
      "blt        2f                            \n"
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "pld        [%[src0], #448]               \n"
      "pld        [%[src1], #448]               \n"
      "vst1.8     {q1}, [%[dst_y0]]!            \n"
      "vrhadd.u8  q0, q0, q2                    \n"
      "vst1.8     {q3}, [%[dst_y1]]!            \n"
      "vst1.8     {q0}, [%[dst_uv]]!            \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "vst1.8     {q1}, [%[dst_y0]]!            \n"
      "subs       %[width], %[width], #32       \n"
      "vrhadd.u8  q0, q0, q2                    \n"
      "vst1.8     {q3}, [%[dst_y1]]!            \n"
      "vst1.8     {q0}, [%[dst_uv]]!            \n"
      "cmp        %[width], #32                 \n"
      "bge        1b                            \n"
      "2:                                       \n"
      "cmp        %[width], #16                 \n"
      "blt        3f                            \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "vst1.8     {q1}, [%[dst_y0]]!            \n"
      "vrhadd.u8  q0, q0, q2                    \n"
      "vst1.8     {q3}, [%[dst_y1]]!            \n"
      "vst1.8     {q0}, [%[dst_uv]]!            \n"
      "3:                                       \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_uyvy_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1", "q2", "q3");
}

// 16 pixels x 2 rows per iteration: 2x32 YUY2 bytes -> 8 interleaved UV pairs
// (16 B) via vld2.8 + vrhadd.u8 + dual-row pld using caller-saved regs only.
void YUY2ToNVUVRow_NEON(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_yuy2_next =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  asm volatile(
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src_yuy2]]!      \n"
      "pld        [%[src_yuy2], #448]           \n"
      "subs       %[width], %[width], #16       \n"
      "vld2.8     {q2, q3}, [%[src_yuy2_next]]! \n"
      "pld        [%[src_yuy2_next], #448]      \n"
      "vrhadd.u8  q8, q1, q3                    \n"
      "vst1.8     {q8}, [%[dst_uv]]!            \n"
      "bgt        1b                            \n"
      : [src_yuy2] "+r"(src_yuy2), [src_yuy2_next] "+r"(src_yuy2_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1", "q2", "q3", "q8");
}

// 2x unrolled single-pass 2-row fused YUY2 -> NV12 (32 px x 2 rows/iter +
// 16-px cleanup): mirrors UYVYToNV12Row_NEON with even Y / odd UV lanes.
void YUY2ToNV12Row_NEON(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_yuy2_next =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "cmp        %[width], #32                 \n"
      "blt        2f                            \n"
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "pld        [%[src0], #448]               \n"
      "pld        [%[src1], #448]               \n"
      "vst1.8     {q0}, [%[dst_y0]]!            \n"
      "vrhadd.u8  q1, q1, q3                    \n"
      "vst1.8     {q2}, [%[dst_y1]]!            \n"
      "vst1.8     {q1}, [%[dst_uv]]!            \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "vst1.8     {q0}, [%[dst_y0]]!            \n"
      "subs       %[width], %[width], #32       \n"
      "vrhadd.u8  q1, q1, q3                    \n"
      "vst1.8     {q2}, [%[dst_y1]]!            \n"
      "vst1.8     {q1}, [%[dst_uv]]!            \n"
      "cmp        %[width], #32                 \n"
      "bge        1b                            \n"
      "2:                                       \n"
      "cmp        %[width], #16                 \n"
      "blt        3f                            \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "vst1.8     {q0}, [%[dst_y0]]!            \n"
      "vrhadd.u8  q1, q1, q3                    \n"
      "vst1.8     {q2}, [%[dst_y1]]!            \n"
      "vst1.8     {q1}, [%[dst_uv]]!            \n"
      "3:                                       \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_yuy2_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1", "q2", "q3");
}

#undef LYE_NEON32_READYUY2
#undef LYE_NEON32_READUYVY
#undef LYE_NEON32_YUVTORGB_SETUP
#undef LYE_NEON32_YUVTORGB
#undef LYE_NEON32_RGBTORGB8
#undef LYE_NEON32_STORERGB24
#undef LYE_NEON32_YUV_CLOBBERS
#undef LYE_NEON32_RGBTOUV_SETUP
#undef LYE_NEON32_RGBTOUV_MATH

}  // namespace internal
}  // namespace libyuv_ext

#endif  // !LIBYUV_DISABLE_NEON && ARM32 NEON
