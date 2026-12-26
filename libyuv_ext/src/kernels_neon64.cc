#include "kernels.h"

#if defined(LYE_ENABLE_NEON) && defined(__aarch64__)

#include <stddef.h>
#include <stdint.h>

#include <cstring>

namespace libyuv_ext {
namespace internal {

namespace {

// TBL shuffle indices extracting duplicated U (low 8 bytes) and V (high 8
// bytes) from 16 bytes (8 pixels) of packed 4:2:2 data.
// YUY2 byte layout: Y0 U0 Y1 V0 Y2 U1 Y3 V1 ...
alignas(16) constexpr uint8_t kYUY2UVIndices[16] = {1, 1, 5, 5, 9,  9,  13, 13,
                                                    3, 3, 7, 7, 11, 11, 15, 15};

// UYVY byte layout: U0 Y0 V0 Y1 U1 Y2 V1 Y3 ...
alignas(16) constexpr uint8_t kUYVYUVIndices[16] = {0, 0, 4, 4, 8,  8,  12, 12,
                                                    2, 2, 6, 6, 10, 10, 14, 14};

}  // namespace

// Every register written by an inline asm block (vector, general purpose,
// flags "cc", and "memory" on stores) is explicitly listed in the clobber list.

#define LYE_NEON64_YUVTORGB_SETUP                                         \
  "ld4r       {v28.16b, v29.16b, v30.16b, v31.16b}, [%[uv_coeff]]     \n" \
  "ld4r       {v24.8h, v25.8h, v26.8h, v27.8h}, [%[rgb_coeff_bias]]   \n"

#define LYE_NEON64_READYUY2                           \
  "ld1        {v3.16b}, [%[src_yuy2]], #16        \n" \
  "trn1       v0.16b, v3.16b, v3.16b              \n" \
  "prfm       pldl1keep, [%[src_yuy2], #448]      \n" \
  "tbl        v1.16b, {v3.16b}, v2.16b            \n"

#define LYE_NEON64_READUYVY                           \
  "ld1        {v3.16b}, [%[src_uyvy]], #16        \n" \
  "trn2       v0.16b, v3.16b, v3.16b              \n" \
  "prfm       pldl1keep, [%[src_uyvy], #448]      \n" \
  "tbl        v1.16b, {v3.16b}, v2.16b            \n"

#define LYE_NEON64_NVTORGB                                \
  "umull2     v3.4s, v0.8h, v24.8h           \n"          \
  "umull      v6.8h, v1.8b, v30.8b           \n"          \
  "umull      v0.4s, v0.4h, v24.4h           \n"          \
  "umlal2     v6.8h, v1.16b, v31.16b         \n" /* DG */ \
  "uzp2       v0.8h, v0.8h, v3.8h            \n" /* Y  */ \
  "umull      v4.8h, v1.8b, v28.8b           \n" /* DB */ \
  "umull2     v5.8h, v1.16b, v29.16b         \n" /* DR */ \
  "add        v17.8h, v0.8h, v26.8h          \n" /* G  */ \
  "add        v16.8h, v0.8h, v4.8h           \n" /* B  */ \
  "add        v18.8h, v0.8h, v5.8h           \n" /* R  */ \
  "uqsub      v17.8h, v17.8h, v6.8h          \n" /* G  */ \
  "uqsub      v16.8h, v16.8h, v25.8h         \n" /* B  */ \
  "uqsub      v18.8h, v18.8h, v27.8h         \n" /* R  */

#define LYE_NEON64_RGBTORGB8                     \
  "uqshrn     v17.8b, v17.8h, #6             \n" \
  "uqshrn     v16.8b, v16.8h, #6             \n" \
  "uqshrn     v18.8b, v18.8h, #6             \n"

// Native 3-channel interleaved RGB24 (bgr in memory) store: 8 pixels (24 B).
#define LYE_NEON64_STORERGB24 \
  "st3        {v16.8b, v17.8b, v18.8b}, [%[dst_rgb24]], #24 \n"

#define LYE_NEON64_YUV_CLOBBERS                                           \
  "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17", \
      "v18", "v24", "v25", "v26", "v27", "v28", "v29", "v30", "v31"

void YUY2ToRGB24Row_NEON(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      LYE_NEON64_YUVTORGB_SETUP
      "ldr        q2, [%[uv_indices]]            \n"
      "1:                                        \n" LYE_NEON64_READYUY2
      "subs       %w[width], %w[width], #8       \n" LYE_NEON64_NVTORGB
          LYE_NEON64_RGBTORGB8 LYE_NEON64_STORERGB24
      "b.gt       1b                             \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(&yuvconstants->kUVCoeff),
        [rgb_coeff_bias] "r"(&yuvconstants->kRGBCoeffBias),
        [uv_indices] "r"(kYUY2UVIndices)
      : LYE_NEON64_YUV_CLOBBERS);
}

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      LYE_NEON64_YUVTORGB_SETUP
      "ldr        q2, [%[uv_indices]]            \n"
      "1:                                        \n" LYE_NEON64_READUYVY
      "subs       %w[width], %w[width], #8       \n" LYE_NEON64_NVTORGB
          LYE_NEON64_RGBTORGB8 LYE_NEON64_STORERGB24
      "b.gt       1b                             \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(&yuvconstants->kUVCoeff),
        [rgb_coeff_bias] "r"(&yuvconstants->kRGBCoeffBias),
        [uv_indices] "r"(kUYVYUVIndices)
      : LYE_NEON64_YUV_CLOBBERS);
}

// Single-channel grayscale reading kRGBCoeffBias[0] (yg) and kRGBCoeffBias[4]
// (yb) directly, matching I400ToRGB24Row_C and I400ToRGB24Row_SVE_SC.
void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      "ldr        h24, [%[rgb_coeff_bias], #0]   \n"  // yg
      "ldr        h25, [%[rgb_coeff_bias], #8]   \n"  // yb (kRGBCoeffBias[4])
      "dup        v24.8h, v24.h[0]               \n"
      "dup        v25.8h, v25.h[0]               \n"
      "movi       v26.8h, #0                     \n"
      "1:                                        \n"
      "ldr        d0, [%[src_y]], #8             \n"
      "prfm       pldl1keep, [%[src_y], #448]    \n"
      "zip1       v0.16b, v0.16b, v0.16b         \n"  // Y * 0x0101
      "umull2     v3.4s, v0.8h, v24.8h           \n"
      "umull      v0.4s, v0.4h, v24.4h           \n"
      "uzp2       v0.8h, v0.8h, v3.8h            \n"  // ((Y*0x0101)*yg) >> 16
      "sqadd      v0.8h, v0.8h, v25.8h           \n"  // y1 + yb (sat s16)
      "smax       v0.8h, v0.8h, v26.8h           \n"  // max(0, y1 + yb)
      "subs       %w[width], %w[width], #8       \n"
      "uqshrn     v16.8b, v0.8h, #6              \n"
      "mov        v17.8b, v16.8b                 \n"
      "mov        v18.8b, v16.8b                 \n"
      LYE_NEON64_STORERGB24
      "b.gt       1b                             \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      : [rgb_coeff_bias] "r"(&yuvconstants->kRGBCoeffBias)
      : "memory", "cc", "v0", "v3", "v16", "v17", "v18", "v24", "v25", "v26");
}

// 16 pixels per iteration: 16 Y bytes -> 48 interleaved RGB24 bytes via st3.
void J400ToRGB24Row_NEON(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  asm volatile(
      "1:                                                        \n"
      "ld1        {v20.16b}, [%[src_y]], #16                     \n"
      "subs       %w[width], %w[width], #16                      \n"
      "prfm       pldl1keep, [%[src_y], #448]                    \n"
      "mov        v21.16b, v20.16b                               \n"
      "mov        v22.16b, v20.16b                               \n"
      "st3        {v20.16b, v21.16b, v22.16b}, [%[dst_rgb24]], #48 \n"
      "b.gt       1b                                             \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      :
      : "memory", "cc", "v20", "v21", "v22");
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
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    J400ToRGB24Row_NEON(src_y, dst_rgb24, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_y[16] = {0};
    alignas(16) uint8_t tail_dst_rgb24[48];
    std::memcpy(tail_src_y, src_y + aligned_width,
                static_cast<size_t>(remainder_width));
    J400ToRGB24Row_NEON(tail_src_y, tail_dst_rgb24, 16);
    std::memcpy(dst_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                tail_dst_rgb24, static_cast<size_t>(remainder_width) * 3u);
  }
}

// 16 pixels per iteration: 48 interleaved RGB24/RAW bytes -> 16 Y bytes via
// ld3.
void RGBToYRow_NEON(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  asm volatile(
      "ldr        s16, [%[c], #0]                          \n"  // kRGBToY
      "ldr        h17, [%[c], #48]                         \n"  // kAddY
      "dup        v18.16b, v16.b[0]                        \n"  // Y0
      "dup        v19.16b, v16.b[1]                        \n"  // Y1
      "dup        v20.16b, v16.b[2]                        \n"  // Y2
      "dup        v21.8h, v17.h[0]                         \n"  // add_y
      "1:                                                  \n"
      "ld3        {v2.16b, v3.16b, v4.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "umull      v0.8h, v2.8b, v18.8b                     \n"
      "umull2     v1.8h, v2.16b, v18.16b                   \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "umlal      v0.8h, v3.8b, v19.8b                     \n"
      "umlal2     v1.8h, v3.16b, v19.16b                   \n"
      "umlal      v0.8h, v4.8b, v20.8b                     \n"
      "umlal2     v1.8h, v4.16b, v20.16b                   \n"
      "addhn      v0.8b, v0.8h, v21.8h                     \n"
      "addhn      v1.8b, v1.8h, v21.8h                     \n"
      "st1        {v0.8b, v1.8b}, [%[dst_y]], #16          \n"
      "b.gt       1b                                       \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v16", "v17", "v18",
        "v19", "v20", "v21");
}

void RGBToYRow_Any_NEON(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    RGBToYRow_NEON(src_rgb, dst_y, argbconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rgb[48] = {0};
    alignas(16) uint8_t tail_dst_y[16];
    std::memcpy(tail_src_rgb, src_rgb + static_cast<size_t>(aligned_width) * 3u,
                static_cast<size_t>(remainder_width) * 3u);
    RGBToYRow_NEON(tail_src_rgb, tail_dst_y, argbconstants, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

// 16 pixels x 2 rows per iteration: 2x48 RGB24/RAW bytes -> 8 interleaved UV
// pairs (16 bytes) written directly via st2 (zero scratch U/V buffers).
void RGBToNV12UVRow_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const uint8_t* src_rgb_next = src_rgb + src_stride_rgb;
  asm volatile(
      "ldr        s16, [%[c], #16]                         \n"  // kRGBToU
      "ldr        s17, [%[c], #32]                         \n"  // kRGBToV
      "ldr        h18, [%[c], #64]                         \n"  // kAddUV
      "sxtl       v16.8h, v16.8b                           \n"
      "sxtl       v17.8h, v17.8b                           \n"
      "dup        v20.8h, v16.h[0]                         \n"  // -U0
      "dup        v21.8h, v16.h[1]                         \n"  // -U1
      "dup        v22.8h, v16.h[2]                         \n"  // -U2
      "dup        v24.8h, v17.h[0]                         \n"  // -V0
      "dup        v26.8h, v17.h[1]                         \n"  // -V1
      "dup        v27.8h, v17.h[2]                         \n"  // -V2
      "dup        v25.8h, v18.h[0]                         \n"  // add_uv
      "1:                                                  \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb_next]], #48 \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "prfm       pldl1keep, [%[src_rgb_next], #448]       \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "urshr      v0.8h, v0.8h, #2                         \n"
      "urshr      v1.8h, v1.8h, #2                         \n"
      "urshr      v2.8h, v2.8h, #2                         \n"
      "mul        v3.8h, v0.8h, v20.8h                     \n"
      "mla        v3.8h, v1.8h, v21.8h                     \n"
      "mla        v3.8h, v2.8h, v22.8h                     \n"
      "mul        v4.8h, v0.8h, v24.8h                     \n"
      "mla        v4.8h, v1.8h, v26.8h                     \n"
      "mla        v4.8h, v2.8h, v27.8h                     \n"
      "subhn      v0.8b, v25.8h, v3.8h                     \n"
      "subhn      v1.8b, v25.8h, v4.8h                     \n"
      "st2        {v0.8b, v1.8b}, [%[dst_uv]], #16         \n"
      "b.gt       1b                                       \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v18", "v20", "v21", "v22", "v24", "v25", "v26", "v27");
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
    // Replicate final pixel on odd widths so 2x2 box average matches libyuv's
    // (row0 + row1 + 1) >> 1 vertical-only subsample on the rightmost column.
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
      "ldr        s16, [%[c], #16]                         \n"  // kRGBToU
      "ldr        s17, [%[c], #32]                         \n"  // kRGBToV
      "ldr        h18, [%[c], #64]                         \n"  // kAddUV
      "sxtl       v16.8h, v16.8b                           \n"
      "sxtl       v17.8h, v17.8b                           \n"
      "dup        v20.8h, v16.h[0]                         \n"  // -U0
      "dup        v21.8h, v16.h[1]                         \n"  // -U1
      "dup        v22.8h, v16.h[2]                         \n"  // -U2
      "dup        v24.8h, v17.h[0]                         \n"  // -V0
      "dup        v26.8h, v17.h[1]                         \n"  // -V1
      "dup        v27.8h, v17.h[2]                         \n"  // -V2
      "dup        v25.8h, v18.h[0]                         \n"  // add_uv
      "1:                                                  \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #16                \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb_next]], #48 \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "prfm       pldl1keep, [%[src_rgb_next], #448]       \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "urshr      v0.8h, v0.8h, #2                         \n"
      "urshr      v1.8h, v1.8h, #2                         \n"
      "urshr      v2.8h, v2.8h, #2                         \n"
      "mul        v3.8h, v0.8h, v20.8h                     \n"
      "mla        v3.8h, v1.8h, v21.8h                     \n"
      "mla        v3.8h, v2.8h, v22.8h                     \n"
      "mul        v4.8h, v0.8h, v24.8h                     \n"
      "mla        v4.8h, v1.8h, v26.8h                     \n"
      "mla        v4.8h, v2.8h, v27.8h                     \n"
      "subhn      v0.8b, v25.8h, v3.8h                     \n"
      "subhn      v1.8b, v25.8h, v4.8h                     \n"
      "st1        {v0.8b}, [%[dst_u]], #8                  \n"
      "st1        {v1.8b}, [%[dst_v]], #8                  \n"
      "b.gt       1b                                       \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v18", "v20", "v21", "v22", "v24", "v25", "v26", "v27");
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

// 16 pixels per iteration: UYVY (32 B) -> Y (16 B) via ld2 without temp buffer.
void UYVYToYRow_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  asm volatile(
      "1:                                              \n"
      "ld2        {v0.16b, v1.16b}, [%[src_uyvy]], #32 \n"
      "subs       %w[width], %w[width], #16            \n"
      "prfm       pldl1keep, [%[src_uyvy], #448]       \n"
      "st1        {v1.16b}, [%[dst_y]], #16            \n"
      "b.gt       1b                                   \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1");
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

// 16 pixels per iteration: YUY2 (32 B) -> Y (16 B) via ld2 (even bytes v0).
void YUY2ToYRow_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  asm volatile(
      "1:                                              \n"
      "ld2        {v0.16b, v1.16b}, [%[src_yuy2]], #32 \n"
      "subs       %w[width], %w[width], #16            \n"
      "prfm       pldl1keep, [%[src_yuy2], #448]       \n"
      "st1        {v0.16b}, [%[dst_y]], #16            \n"
      "b.gt       1b                                   \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1");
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
// (16 B) via ld2 + urhadd without heap scratch buffer.
void UYVYToNVUVRow_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  asm volatile(
      "1:                                                   \n"
      "ld2        {v0.16b, v1.16b}, [%[src_uyvy]], #32      \n"
      "subs       %w[width], %w[width], #16                 \n"
      "ld2        {v2.16b, v3.16b}, [%[src_uyvy_next]], #32 \n"
      "urhadd     v4.16b, v0.16b, v2.16b                    \n"
      "prfm       pldl1keep, [%[src_uyvy], #448]            \n"
      "prfm       pldl1keep, [%[src_uyvy_next], #448]       \n"
      "st1        {v4.16b}, [%[dst_uv]], #16                \n"
      "b.gt       1b                                        \n"
      : [src_uyvy] "+r"(src_uyvy), [src_uyvy_next] "+r"(src_uyvy_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4");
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
// loads each UYVY source row once via ld2, writes Y0, Y1, and avg(UV0, UV1).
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
      "1:                                               \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "subs       %w[width], %w[width], #16             \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "urhadd     v0.16b, v0.16b, v2.16b                \n"
      "prfm       pldl1keep, [%[src0], #448]            \n"
      "prfm       pldl1keep, [%[src1], #448]            \n"
      "st1        {v1.16b}, [%[dst_y0]], #16            \n"
      "st1        {v3.16b}, [%[dst_y1]], #16            \n"
      "st1        {v0.16b}, [%[dst_uv]], #16            \n"
      "b.gt       1b                                    \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_uyvy_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3");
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

#endif  // !LIBYUV_DISABLE_NEON && __aarch64__
