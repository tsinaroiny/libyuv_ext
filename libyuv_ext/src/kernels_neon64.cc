#include "kernels.h"

#if !defined(LIBYUV_DISABLE_NEON) && defined(__aarch64__)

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

#define LYE_NEON64_READYUV400                         \
  "ldr        d0, [%[src_y]], #8                  \n" \
  "prfm       pldl1keep, [%[src_y], #448]         \n" \
  "zip1       v0.16b, v0.16b, v0.16b              \n"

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

#define LYE_NEON64_I400TORGB                             \
  "umull2     v3.4s, v0.8h, v24.8h           \n"         \
  "umull      v0.4s, v0.4h, v24.4h           \n"         \
  "uzp2       v0.8h, v0.8h, v3.8h            \n" /* Y */ \
  "add        v17.8h, v0.8h, v26.8h          \n" /* G */ \
  "add        v16.8h, v0.8h, v4.8h           \n" /* B */ \
  "add        v18.8h, v0.8h, v5.8h           \n" /* R */ \
  "uqsub      v17.8h, v17.8h, v6.8h          \n" /* G */ \
  "uqsub      v16.8h, v16.8h, v25.8h         \n" /* B */ \
  "uqsub      v18.8h, v18.8h, v27.8h         \n" /* R */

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
                         const ExtYuvConstants* yuvconstants,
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
      : [uv_coeff] "r"(yuvconstants->uv_coeff),
        [rgb_coeff_bias] "r"(yuvconstants->rgb_coeff_bias),
        [uv_indices] "r"(kYUY2UVIndices)
      : LYE_NEON64_YUV_CLOBBERS);
}

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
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
      : [uv_coeff] "r"(yuvconstants->uv_coeff),
        [rgb_coeff_bias] "r"(yuvconstants->rgb_coeff_bias),
        [uv_indices] "r"(kUYVYUVIndices)
      : LYE_NEON64_YUV_CLOBBERS);
}

void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      LYE_NEON64_YUVTORGB_SETUP
      "movi       v1.16b, #128                   \n"
      "umull      v6.8h, v1.8b, v30.8b           \n"
      "umlal2     v6.8h, v1.16b, v31.16b         \n" /* DG */
      "umull      v4.8h, v1.8b, v28.8b           \n" /* DB */
      "umull2     v5.8h, v1.16b, v29.16b         \n" /* DR */
      "1:                                        "
      "\n" LYE_NEON64_READYUV400 LYE_NEON64_I400TORGB
      "subs       %w[width], %w[width], #8       "
      "\n" LYE_NEON64_RGBTORGB8 LYE_NEON64_STORERGB24
      "b.gt       1b                             \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      : [uv_coeff] "r"(yuvconstants->uv_coeff), [rgb_coeff_bias] "r"(
                                                    yuvconstants
                                                        ->rgb_coeff_bias)
      : LYE_NEON64_YUV_CLOBBERS);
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

// 16 pixels per iteration: 48 interleaved RGB24 bytes -> 16 Y bytes via ld3.
void RGB24ToYRow_NEON(const uint8_t* src_rgb24,
                      uint8_t* dst_y,
                      const ExtRgb24YConstants* yconstants,
                      int width) {
  asm volatile(
      "ldr        s16, [%[yconstants]]                    \n"
      "ldr        h17, [%[yconstants], #4]                \n"
      "dup        v18.16b, v16.b[0]                       \n"  // coeff_b
      "dup        v19.16b, v16.b[1]                       \n"  // coeff_g
      "dup        v20.16b, v16.b[2]                       \n"  // coeff_r
      "dup        v21.8h, v17.h[0]                        \n"  // add_y
      "1:                                                 \n"
      "ld3        {v2.16b, v3.16b, v4.16b}, [%[src_rgb24]], #48 \n"
      "subs       %w[width], %w[width], #16               \n"
      "umull      v0.8h, v2.8b, v18.8b                    \n"
      "umull2     v1.8h, v2.16b, v18.16b                  \n"
      "prfm       pldl1keep, [%[src_rgb24], #448]         \n"
      "umlal      v0.8h, v3.8b, v19.8b                    \n"
      "umlal2     v1.8h, v3.16b, v19.16b                  \n"
      "umlal      v0.8h, v4.8b, v20.8b                    \n"
      "umlal2     v1.8h, v4.16b, v20.16b                  \n"
      "addhn      v0.8b, v0.8h, v21.8h                    \n"
      "addhn      v1.8b, v1.8h, v21.8h                    \n"
      "st1        {v0.8b, v1.8b}, [%[dst_y]], #16         \n"
      "b.gt       1b                                      \n"
      : [src_rgb24] "+r"(src_rgb24), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yconstants] "r"(yconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v16", "v17", "v18",
        "v19", "v20", "v21");
}

void RGB24ToYRow_Any_NEON(const uint8_t* src_rgb24,
                          uint8_t* dst_y,
                          const ExtRgb24YConstants* yconstants,
                          int width) {
  const int remainder_width = width & 15;
  const int aligned_width = width & ~15;
  if (aligned_width > 0) {
    RGB24ToYRow_NEON(src_rgb24, dst_y, yconstants, aligned_width);
  }
  if (remainder_width > 0) {
    alignas(16) uint8_t tail_src_rgb24[48] = {0};
    alignas(16) uint8_t tail_dst_y[16];
    std::memcpy(tail_src_rgb24,
                src_rgb24 + static_cast<size_t>(aligned_width) * 3u,
                static_cast<size_t>(remainder_width) * 3u);
    RGB24ToYRow_NEON(tail_src_rgb24, tail_dst_y, yconstants, 16);
    std::memcpy(dst_y + aligned_width, tail_dst_y,
                static_cast<size_t>(remainder_width));
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // !LIBYUV_DISABLE_NEON && __aarch64__
