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
  "vqshrn.u32 d0, q0, #16                    \n"           \
  "vqshrn.u32 d1, q2, #16                    \n" /* Y   */ \
  "vmull.u8   q9, d2, d26                    \n" /* DB  */ \
  "vmull.u8   q2, d3, d27                    \n" /* DR  */ \
  "vadd.u16   q4, q0, q11                    \n" /* G   */ \
  "vadd.u16   q2, q0, q2                     \n" /* R   */ \
  "vadd.u16   q0, q0, q9                     \n" /* B   */ \
  "vqsub.u16  q1, q4, q8                     \n" /* G   */ \
  "vqsub.u16  q0, q0, q10                    \n" /* B   */ \
  "vqsub.u16  q2, q2, q12                    \n" /* R   */

#define LYE_NEON32_RGBTORGB8                             \
  "vqshrn.u16 d4, q2, #6                     \n" /* R */ \
  "vqshrn.u16 d2, q1, #6                     \n" /* G */ \
  "vqshrn.u16 d0, q0, #6                     \n" /* B */

#define LYE_NEON32_STORERGB24 "vst3.8     {d0, d2, d4}, [%[dst_rgb24]]!    \n"

#define LYE_NEON32_YUV_CLOBBERS                                            \
  "memory", "cc", "q0", "q1", "q2", "q4", "q8", "q9", "q10", "q11", "q12", \
      "q13", "q14", "d31"

void YUY2ToRGB24Row_NEON(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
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

// Single-channel grayscale reading kRGBCoeffBias[0] (yg) and kRGBCoeffBias[4]
// (yb) directly, eliminating redundant UV multiplies and matching
// I400ToRGB24Row_C / I400ToRGB24Row_SVE_SC bit-for-bit.
void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  const uint8_t* const bias_bytes =
      reinterpret_cast<const uint8_t*>(&yuvconstants->kRGBCoeffBias);
  asm volatile(
      "vld1.16    {d31[]}, [%[yg_ptr]]       \n"  // yg x4
      "vld1.16    {d24[]}, [%[yb_ptr]]       \n"  // yb x4 (kRGBCoeffBias[4])
      "vmov       d25, d24                   \n"  // q12 = yb x8
      "vmov.i16   q13, #0                    \n"  // q13 = 0 x8
      "1:                                    \n"
      "vld1.8     {d0}, [%[src_y]]!          \n"
      "vmovl.u8   q0, d0                     \n"
      "vsli.u16   q0, q0, #8                 \n"  // Y * 0x0101
      "vmull.u16  q2, d1, d31                \n"
      "vmull.u16  q0, d0, d31                \n"
      "vshrn.u32  d0, q0, #16                \n"
      "vshrn.u32  d1, q2, #16                \n"  // y1 = ((Y*0x0101)*yg)>>16
      "vqadd.s16  q0, q0, q12                \n"  // y1 + yb (sat s16)
      "vmax.s16   q0, q0, q13                \n"  // max(0, y1 + yb)
      "vqshrn.u16 d0, q0, #6                 \n"
      "vmov       d1, d0                     \n"
      "vmov       d2, d0                     \n"
      "subs       %[width], %[width], #8     \n"
      "vst3.8     {d0, d1, d2}, [%[dst_rgb24]]! \n"
      "bgt        1b                         \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      : [yg_ptr] "r"(bias_bytes), [yb_ptr] "r"(bias_bytes + 8)
      : "memory", "cc", "q0", "q1", "q2", "q12", "q13", "d31");
}

void J400ToRGB24Row_NEON(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  asm volatile(
      "1:                                           \n"
      "vld1.8     {d20}, [%[src_y]]!                \n"
      "subs       %[width], %[width], #8            \n"
      "vmov       d21, d20                          \n"
      "vmov       d22, d20                          \n"
      "vst3.8     {d20, d21, d22}, [%[dst_rgb24]]!  \n"
      "bgt        1b                                \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      :
      : "memory", "cc", "d20", "d21", "d22");
}

void YUY2ToRGB24Row_Any_NEON(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  const int remainder_width = width & 7;
  const int aligned_width = width & ~7;
  if (aligned_width > 0) {
    YUY2ToRGB24Row_NEON(src_yuy2, dst_rgb24, yuvconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_yuy2[16] = {0};
    alignas(16) uint8_t tail_dst_rgb24[24];
    const size_t tail_src_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 4);
    const size_t aligned_src_offset =
        static_cast<size_t>((aligned_width >> 1) * 4);
    std::memcpy(tail_src_yuy2, src_yuy2 + aligned_src_offset, tail_src_bytes);
    YUY2ToRGB24Row_NEON(tail_src_yuy2, tail_dst_rgb24, yuvconstants, 8);
    std::memcpy(dst_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                tail_dst_rgb24, static_cast<size_t>(remainder_width) * 3u);
  }
}

void UYVYToRGB24Row_Any_NEON(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  const int remainder_width = width & 7;
  const int aligned_width = width & ~7;
  if (aligned_width > 0) {
    UYVYToRGB24Row_NEON(src_uyvy, dst_rgb24, yuvconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_uyvy[16] = {0};
    alignas(16) uint8_t tail_dst_rgb24[24];
    const size_t tail_src_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 4);
    const size_t aligned_src_offset =
        static_cast<size_t>((aligned_width >> 1) * 4);
    std::memcpy(tail_src_uyvy, src_uyvy + aligned_src_offset, tail_src_bytes);
    UYVYToRGB24Row_NEON(tail_src_uyvy, tail_dst_rgb24, yuvconstants, 8);
    std::memcpy(dst_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                tail_dst_rgb24, static_cast<size_t>(remainder_width) * 3u);
  }
}

void I400ToRGB24Row_Any_NEON(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  const int remainder_width = width & 7;
  const int aligned_width = width & ~7;
  if (aligned_width > 0) {
    I400ToRGB24Row_NEON(src_y, dst_rgb24, yuvconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_y[8] = {0};
    alignas(16) uint8_t tail_dst_rgb24[24];
    std::memcpy(tail_src_y, src_y + aligned_width,
                static_cast<size_t>(remainder_width));
    I400ToRGB24Row_NEON(tail_src_y, tail_dst_rgb24, yuvconstants, 8);
    std::memcpy(dst_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                tail_dst_rgb24, static_cast<size_t>(remainder_width) * 3u);
  }
}

void J400ToRGB24Row_Any_NEON(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width) {
  const int remainder_width = width & 7;
  const int aligned_width = width & ~7;
  if (aligned_width > 0) {
    J400ToRGB24Row_NEON(src_y, dst_rgb24, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_y[8] = {0};
    alignas(16) uint8_t tail_dst_rgb24[24];
    std::memcpy(tail_src_y, src_y + aligned_width,
                static_cast<size_t>(remainder_width));
    J400ToRGB24Row_NEON(tail_src_y, tail_dst_rgb24, 8);
    std::memcpy(dst_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                tail_dst_rgb24, static_cast<size_t>(remainder_width) * 3u);
  }
}

// 8 pixels per iteration: 24 interleaved RGB24/RAW bytes -> 8 Y bytes via
// vld3.8.
void RGBToYRow_NEON(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  const uint8_t coeff_0 = argbconstants->kRGBToY[0];
  const uint8_t coeff_1 = argbconstants->kRGBToY[1];
  const uint8_t coeff_2 = argbconstants->kRGBToY[2];
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vdup.u8    d18, %[coeff_0]                   \n"
      "vdup.u8    d19, %[coeff_1]                   \n"
      "vdup.u8    d20, %[coeff_2]                   \n"
      "vdup.u16   q11, %[add_y]                     \n"
      "1:                                           \n"
      "vld3.8     {d0, d1, d2}, [%[src_rgb]]!       \n"
      "subs       %[width], %[width], #8            \n"
      "vmull.u8   q8, d0, d18                       \n"
      "vmlal.u8   q8, d1, d19                       \n"
      "vmlal.u8   q8, d2, d20                       \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vst1.8     {d0}, [%[dst_y]]!                 \n"
      "bgt        1b                                \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [coeff_0] "r"(coeff_0), [coeff_1] "r"(coeff_1), [coeff_2] "r"(coeff_2),
        [add_y] "r"(add_y)
      : "memory", "cc", "d0", "d1", "d2", "q8", "d18", "d19", "d20", "q11");
}

void RGBToYRow_Any_NEON(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  const int remainder_width = width & 7;
  const int aligned_width = width & ~7;
  if (aligned_width > 0) {
    RGBToYRow_NEON(src_rgb, dst_y, argbconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rgb[24] = {0};
    alignas(16) uint8_t tail_dst_y[8];
    std::memcpy(tail_src_rgb, src_rgb + static_cast<size_t>(aligned_width) * 3u,
                static_cast<size_t>(remainder_width) * 3u);
    RGBToYRow_NEON(tail_src_rgb, tail_dst_y, argbconstants, 8);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

// 16 pixels x 2 rows per iteration: 2x48 RGB24/RAW bytes -> 8 interleaved UV
// pairs (16 bytes) written directly via vst2.8 (zero scratch U/V buffers).
void RGBToNV12UVRow_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const uint8_t* src_rgb_next = src_rgb + src_stride_rgb;
  asm volatile(
      "vld1.8     {d24}, [%[k_u]]                   \n"
      "vld1.8     {d25}, [%[k_v]]                   \n"
      "vld1.16    {q11}, [%[k_add_uv]]              \n"
      "vmovl.s8   q14, d24                          \n"  // d28 = {-U0,-U1,-U2}
      "vmovl.s8   q15, d25                          \n"  // d30 = {-V0,-V1,-V2}
      "1:                                           \n"
      "vld3.8     {d0, d2, d4}, [%[src_rgb]]!       \n"
      "vld3.8     {d1, d3, d5}, [%[src_rgb]]!       \n"
      "subs       %[width], %[width], #16           \n"
      "vpaddl.u8  q0, q0                            \n"
      "vpaddl.u8  q1, q1                            \n"
      "vpaddl.u8  q2, q2                            \n"
      "vld3.8     {d6, d8, d10}, [%[src_rgb_next]]! \n"
      "vld3.8     {d7, d9, d11}, [%[src_rgb_next]]! \n"
      "vpadal.u8  q0, q3                            \n"
      "vpadal.u8  q1, q4                            \n"
      "vpadal.u8  q2, q5                            \n"
      "vrshr.u16  q0, q0, #2                        \n"
      "vrshr.u16  q1, q1, #2                        \n"
      "vrshr.u16  q2, q2, #2                        \n"
      "vdup.16    q13, d28[0]                       \n"
      "vmul.s16   q8, q0, q13                       \n"
      "vdup.16    q13, d28[1]                       \n"
      "vmla.s16   q8, q1, q13                       \n"
      "vdup.16    q13, d28[2]                       \n"
      "vmla.s16   q8, q2, q13                       \n"
      "vdup.16    q13, d30[0]                       \n"
      "vmul.s16   q9, q0, q13                       \n"
      "vdup.16    q13, d30[1]                       \n"
      "vmla.s16   q9, q1, q13                       \n"
      "vdup.16    q13, d30[2]                       \n"
      "vmla.s16   q9, q2, q13                       \n"
      "vsubhn.s16 d0, q11, q8                       \n"
      "vsubhn.s16 d1, q11, q9                       \n"
      "vst2.8     {d0, d1}, [%[dst_uv]]!            \n"
      "bgt        1b                                \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [k_u] "r"(&argbconstants->kRGBToU), [k_v] "r"(&argbconstants->kRGBToV),
        [k_add_uv] "r"(&argbconstants->kAddUV)
      : "memory", "cc", "q0", "q1", "q2", "q3", "q4", "q5", "q8", "q9", "q11",
        "q12", "q13", "q14", "q15");
}

void RGBToNV12UVRow_Any_NEON(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    RGBToNV12UVRow_NEON(src_rgb, src_stride_rgb, dst_uv, argbconstants,
                        aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rows[2][48] = {{0}, {0}};
    alignas(16) uint8_t tail_dst_uv[16];
    const size_t aligned_src_offset = static_cast<size_t>(aligned_width) * 3u;
    const size_t tail_src_bytes = static_cast<size_t>(remainder_width) * 3u;
    std::memcpy(tail_src_rows[0], src_rgb + aligned_src_offset, tail_src_bytes);
    std::memcpy(
        tail_src_rows[1],
        src_rgb + static_cast<ptrdiff_t>(src_stride_rgb) + aligned_src_offset,
        tail_src_bytes);
    if ((remainder_width & 1) != 0) {
      std::memcpy(tail_src_rows[0] + tail_src_bytes,
                  tail_src_rows[0] + tail_src_bytes - 3u, 3u);
      std::memcpy(tail_src_rows[1] + tail_src_bytes,
                  tail_src_rows[1] + tail_src_bytes - 3u, 3u);
    }
    RGBToNV12UVRow_NEON(tail_src_rows[0], 48, tail_dst_uv, argbconstants, 16);
    const size_t aligned_uv_offset =
        static_cast<size_t>((aligned_width >> 1) * 2);
    const size_t tail_uv_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 2);
    std::memcpy(dst_uv + aligned_uv_offset, tail_dst_uv, tail_uv_bytes);
  }
}

// 16 pixels x 2 rows per iteration: 2x48 RGB24/RAW bytes -> 8 U + 8 V bytes
// written to planar dst_u and dst_v directly.
void RGBToUVRow_NEON(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  const uint8_t* src_rgb_next = src_rgb + src_stride_rgb;
  asm volatile(
      "vld1.8     {d24}, [%[k_u]]                   \n"
      "vld1.8     {d25}, [%[k_v]]                   \n"
      "vld1.16    {q11}, [%[k_add_uv]]              \n"
      "vmovl.s8   q14, d24                          \n"
      "vmovl.s8   q15, d25                          \n"
      "1:                                           \n"
      "vld3.8     {d0, d2, d4}, [%[src_rgb]]!       \n"
      "vld3.8     {d1, d3, d5}, [%[src_rgb]]!       \n"
      "subs       %[width], %[width], #16           \n"
      "vpaddl.u8  q0, q0                            \n"
      "vpaddl.u8  q1, q1                            \n"
      "vpaddl.u8  q2, q2                            \n"
      "vld3.8     {d6, d8, d10}, [%[src_rgb_next]]! \n"
      "vld3.8     {d7, d9, d11}, [%[src_rgb_next]]! \n"
      "vpadal.u8  q0, q3                            \n"
      "vpadal.u8  q1, q4                            \n"
      "vpadal.u8  q2, q5                            \n"
      "vrshr.u16  q0, q0, #2                        \n"
      "vrshr.u16  q1, q1, #2                        \n"
      "vrshr.u16  q2, q2, #2                        \n"
      "vdup.16    q13, d28[0]                       \n"
      "vmul.s16   q8, q0, q13                       \n"
      "vdup.16    q13, d28[1]                       \n"
      "vmla.s16   q8, q1, q13                       \n"
      "vdup.16    q13, d28[2]                       \n"
      "vmla.s16   q8, q2, q13                       \n"
      "vdup.16    q13, d30[0]                       \n"
      "vmul.s16   q9, q0, q13                       \n"
      "vdup.16    q13, d30[1]                       \n"
      "vmla.s16   q9, q1, q13                       \n"
      "vdup.16    q13, d30[2]                       \n"
      "vmla.s16   q9, q2, q13                       \n"
      "vsubhn.s16 d0, q11, q8                       \n"
      "vsubhn.s16 d1, q11, q9                       \n"
      "vst1.8     {d0}, [%[dst_u]]!                 \n"
      "vst1.8     {d1}, [%[dst_v]]!                 \n"
      "bgt        1b                                \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [k_u] "r"(&argbconstants->kRGBToU), [k_v] "r"(&argbconstants->kRGBToV),
        [k_add_uv] "r"(&argbconstants->kAddUV)
      : "memory", "cc", "q0", "q1", "q2", "q3", "q4", "q5", "q8", "q9", "q11",
        "q12", "q13", "q14", "q15");
}

void RGBToUVRow_Any_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    RGBToUVRow_NEON(src_rgb, src_stride_rgb, dst_u, dst_v, argbconstants,
                    aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rows[2][48] = {{0}, {0}};
    alignas(16) uint8_t tail_dst_u[8];
    alignas(16) uint8_t tail_dst_v[8];
    const size_t aligned_src_offset = static_cast<size_t>(aligned_width) * 3u;
    const size_t tail_src_bytes = static_cast<size_t>(remainder_width) * 3u;
    std::memcpy(tail_src_rows[0], src_rgb + aligned_src_offset, tail_src_bytes);
    std::memcpy(
        tail_src_rows[1],
        src_rgb + static_cast<ptrdiff_t>(src_stride_rgb) + aligned_src_offset,
        tail_src_bytes);
    if ((remainder_width & 1) != 0) {
      std::memcpy(tail_src_rows[0] + tail_src_bytes,
                  tail_src_rows[0] + tail_src_bytes - 3u, 3u);
      std::memcpy(tail_src_rows[1] + tail_src_bytes,
                  tail_src_rows[1] + tail_src_bytes - 3u, 3u);
    }
    RGBToUVRow_NEON(tail_src_rows[0], 48, tail_dst_u, tail_dst_v, argbconstants,
                    16);
    const size_t aligned_uv_offset = static_cast<size_t>(aligned_width >> 1);
    const size_t tail_uv_bytes =
        static_cast<size_t>((remainder_width + 1) >> 1);
    std::memcpy(dst_u + aligned_uv_offset, tail_dst_u, tail_uv_bytes);
    std::memcpy(dst_v + aligned_uv_offset, tail_dst_v, tail_uv_bytes);
  }
}

// 16 pixels per iteration: UYVY (32 B) -> Y (16 B) via vld2.8.
void UYVYToYRow_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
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

void UYVYToYRow_Any_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    UYVYToYRow_NEON(src_uyvy, dst_y, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_uyvy[32] = {0};
    alignas(16) uint8_t tail_dst_y[16];
    const size_t aligned_src_offset =
        static_cast<size_t>((aligned_width >> 1) * 4);
    const size_t tail_src_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 4);
    std::memcpy(tail_src_uyvy, src_uyvy + aligned_src_offset, tail_src_bytes);
    UYVYToYRow_NEON(tail_src_uyvy, tail_dst_y, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

// 16 pixels per iteration: YUY2 (32 B) -> Y (16 B) via vld2.8 (even bytes q0).
void YUY2ToYRow_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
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

void YUY2ToYRow_Any_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    YUY2ToYRow_NEON(src_yuy2, dst_y, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_yuy2[32] = {0};
    alignas(16) uint8_t tail_dst_y[16];
    const size_t aligned_src_offset =
        static_cast<size_t>((aligned_width >> 1) * 4);
    const size_t tail_src_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 4);
    std::memcpy(tail_src_yuy2, src_yuy2 + aligned_src_offset, tail_src_bytes);
    YUY2ToYRow_NEON(tail_src_yuy2, tail_dst_y, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

// 16 pixels x 2 rows per iteration: 2x32 UYVY bytes -> 8 interleaved UV pairs
// (16 B) via vld2.8 + vrhadd.u8 without heap scratch buffer.
void UYVYToNVUVRow_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  asm volatile(
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src_uyvy]]!      \n"
      "subs       %[width], %[width], #16       \n"
      "vld2.8     {q2, q3}, [%[src_uyvy_next]]! \n"
      "vrhadd.u8  q4, q0, q2                    \n"
      "vst1.8     {q4}, [%[dst_uv]]!            \n"
      "bgt        1b                            \n"
      : [src_uyvy] "+r"(src_uyvy), [src_uyvy_next] "+r"(src_uyvy_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1", "q2", "q3", "q4");
}

void UYVYToNVUVRow_Any_NEON(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    UYVYToNVUVRow_NEON(src_uyvy, src_stride_uyvy, dst_uv, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rows[2][32] = {{0}, {0}};
    alignas(16) uint8_t tail_dst_uv[16];
    const size_t aligned_src_offset =
        static_cast<size_t>((aligned_width >> 1) * 4);
    const size_t tail_src_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 4);
    std::memcpy(tail_src_rows[0], src_uyvy + aligned_src_offset,
                tail_src_bytes);
    std::memcpy(
        tail_src_rows[1],
        src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy) + aligned_src_offset,
        tail_src_bytes);
    UYVYToNVUVRow_NEON(tail_src_rows[0], 32, tail_dst_uv, 16);
    const size_t aligned_uv_offset =
        static_cast<size_t>((aligned_width >> 1) * 2);
    const size_t tail_uv_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 2);
    std::memcpy(dst_uv + aligned_uv_offset, tail_dst_uv, tail_uv_bytes);
  }
}

// Single-pass 2-row fused UYVY -> NV12 (16 px x 2 rows per iteration):
// loads each UYVY source row once via vld2.8, writes Y0, Y1, and avg(UV0, UV1).
void UYVYToNV12Row_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "1:                                       \n"
      "vld2.8     {q0, q1}, [%[src0]]!          \n"
      "subs       %[width], %[width], #16       \n"
      "vld2.8     {q2, q3}, [%[src1]]!          \n"
      "vrhadd.u8  q0, q0, q2                    \n"
      "vst1.8     {q1}, [%[dst_y0]]!            \n"
      "vst1.8     {q3}, [%[dst_y1]]!            \n"
      "vst1.8     {q0}, [%[dst_uv]]!            \n"
      "bgt        1b                            \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_uyvy_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      :
      : "memory", "cc", "q0", "q1", "q2", "q3");
}

void UYVYToNV12Row_Any_NEON(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    UYVYToNV12Row_NEON(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y, dst_uv,
                       aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src[2][32] = {{0}, {0}};
    alignas(16) uint8_t tail_dst_y[2][16];
    alignas(16) uint8_t tail_dst_uv[16];
    const size_t aligned_src_offset =
        static_cast<size_t>((aligned_width >> 1) * 4);
    const size_t tail_src_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 4);
    std::memcpy(tail_src[0], src_uyvy + aligned_src_offset, tail_src_bytes);
    std::memcpy(
        tail_src[1],
        src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy) + aligned_src_offset,
        tail_src_bytes);
    UYVYToNV12Row_NEON(tail_src[0], 32, tail_dst_y[0], 16, tail_dst_uv, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y[0],
                static_cast<size_t>(remainder_width));
    std::memcpy(dst_y + static_cast<ptrdiff_t>(dst_stride_y) + aligned_width,
                tail_dst_y[1], static_cast<size_t>(remainder_width));
    const size_t aligned_uv_offset =
        static_cast<size_t>((aligned_width >> 1) * 2);
    const size_t tail_uv_bytes =
        static_cast<size_t>(((remainder_width + 1) >> 1) * 2);
    std::memcpy(dst_uv + aligned_uv_offset, tail_dst_uv, tail_uv_bytes);
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // !LIBYUV_DISABLE_NEON && ARM32 NEON
