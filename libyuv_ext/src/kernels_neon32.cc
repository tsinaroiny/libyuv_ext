#include "kernels.h"

#if !defined(LIBYUV_DISABLE_NEON) && \
    (defined(__ARM_NEON__) || defined(__ARM_NEON)) && !defined(__aarch64__)

#include <stddef.h>
#include <stdint.h>

#include <cstring>

namespace libyuv_ext {
namespace internal {

// Self-contained ARM32 (ARMv7 NEON) 1-step vst3.8 / vld3.8 RGB24 row kernels.
// Every written register, "cc", and "memory" is listed in the clobber list.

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

#define LYE_NEON32_READYUV400                         \
  "vld1.8     {d0}, [%[src_y]]!                   \n" \
  "vmov.u8    q1, #128                            \n" \
  "vmovl.u8   q0, d0                              \n" \
  "vsli.u16   q0, q0, #8                          \n"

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
                         const ExtYuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      LYE_NEON32_YUVTORGB_SETUP
      "1:                                    \n" LYE_NEON32_READYUY2
          LYE_NEON32_YUVTORGB LYE_NEON32_RGBTORGB8
      "subs       %[width], %[width], #8     \n" LYE_NEON32_STORERGB24
      "bgt        1b                         \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(yuvconstants->uv_coeff), [rgb_coeff_bias] "r"(
                                                    yuvconstants
                                                        ->rgb_coeff_bias)
      : LYE_NEON32_YUV_CLOBBERS);
}

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      LYE_NEON32_YUVTORGB_SETUP
      "1:                                    \n" LYE_NEON32_READUYVY
          LYE_NEON32_YUVTORGB LYE_NEON32_RGBTORGB8
      "subs       %[width], %[width], #8     \n" LYE_NEON32_STORERGB24
      "bgt        1b                         \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(yuvconstants->uv_coeff), [rgb_coeff_bias] "r"(
                                                    yuvconstants
                                                        ->rgb_coeff_bias)
      : LYE_NEON32_YUV_CLOBBERS);
}

void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      LYE_NEON32_YUVTORGB_SETUP
      "1:                                    \n" LYE_NEON32_READYUV400
          LYE_NEON32_YUVTORGB LYE_NEON32_RGBTORGB8
      "subs       %[width], %[width], #8     \n" LYE_NEON32_STORERGB24
      "bgt        1b                         \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      : [uv_coeff] "r"(yuvconstants->uv_coeff), [rgb_coeff_bias] "r"(
                                                    yuvconstants
                                                        ->rgb_coeff_bias)
      : LYE_NEON32_YUV_CLOBBERS);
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
                             const ExtYuvConstants* yuvconstants,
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
                             const ExtYuvConstants* yuvconstants,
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
                             const ExtYuvConstants* yuvconstants,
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

// 8 pixels per iteration: 24 interleaved RGB24 bytes -> 8 Y bytes via vld3.8.
void RGB24ToYRow_NEON(const uint8_t* src_rgb24,
                      uint8_t* dst_y,
                      const ExtRgb24YConstants* yconstants,
                      int width) {
  const uint8_t coeff_b = yconstants->rgb24_to_y[0];
  const uint8_t coeff_g = yconstants->rgb24_to_y[1];
  const uint8_t coeff_r = yconstants->rgb24_to_y[2];
  const uint16_t add_y = yconstants->add_y;
  asm volatile(
      "vdup.u8    d18, %[coeff_b]                   \n"
      "vdup.u8    d19, %[coeff_g]                   \n"
      "vdup.u8    d20, %[coeff_r]                   \n"
      "vdup.u16   q11, %[add_y]                     \n"
      "1:                                           \n"
      "vld3.8     {d0, d1, d2}, [%[src_rgb24]]!     \n"
      "subs       %[width], %[width], #8            \n"
      "vmull.u8   q8, d0, d18                       \n"
      "vmlal.u8   q8, d1, d19                       \n"
      "vmlal.u8   q8, d2, d20                       \n"
      "vaddhn.i16 d0, q8, q11                       \n"
      "vst1.8     {d0}, [%[dst_y]]!                 \n"
      "bgt        1b                                \n"
      : [src_rgb24] "+r"(src_rgb24), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [coeff_b] "r"(coeff_b), [coeff_g] "r"(coeff_g), [coeff_r] "r"(coeff_r),
        [add_y] "r"(add_y)
      : "memory", "cc", "d0", "d1", "d2", "q8", "d18", "d19", "d20", "q11");
}

void RGB24ToYRow_Any_NEON(const uint8_t* src_rgb24,
                          uint8_t* dst_y,
                          const ExtRgb24YConstants* yconstants,
                          int width) {
  const int remainder_width = width & 7;
  const int aligned_width = width & ~7;
  if (aligned_width > 0) {
    RGB24ToYRow_NEON(src_rgb24, dst_y, yconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rgb24[24] = {0};
    alignas(16) uint8_t tail_dst_y[8];
    std::memcpy(tail_src_rgb24,
                src_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                static_cast<size_t>(remainder_width) * 3u);
    RGB24ToYRow_NEON(tail_src_rgb24, tail_dst_y, yconstants, 8);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // !LIBYUV_DISABLE_NEON && ARM32 NEON
