#ifndef LIBYUV_EXT_SRC_KERNELS_H_
#define LIBYUV_EXT_SRC_KERNELS_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "color_constants.h"

namespace libyuv_ext {
namespace internal {

// --- Shared internal dispatcher helpers ---

inline bool IsValidDimensions(int width, int height) {
  return width > 0 && width <= INT_MAX / 4 && height != 0 && height != INT_MIN;
}

inline bool IsAlignedTo(int value, int alignment) {
  return (value & (alignment - 1)) == 0;
}

// Normalizes negative height (vertical flip) by inverting source pointer and
// stride, matching libyuv's YUY2ToARGBMatrix / RGB24ToI420 convention.
inline void NormalizeVerticalFlip(const uint8_t*& src_ptr,
                                  int& src_stride,
                                  int& height) {
  if (height < 0) {
    height = -height;
    src_ptr += static_cast<ptrdiff_t>(height - 1) * src_stride;
    src_stride = -src_stride;
  }
}

// Coalesces contiguous 2D rows into a single 1D scanline when both source and
// destination have zero row padding (and even width for packed 4:2:2 formats).
inline void CoalesceContiguousRows(int& src_stride,
                                   int& dst_stride,
                                   int& width,
                                   int& height,
                                   int src_bytes_per_pixel,
                                   int dst_bytes_per_pixel,
                                   bool require_even_width) {
  if (require_even_width && (width & 1) != 0) {
    return;
  }
  if (src_stride == width * src_bytes_per_pixel &&
      dst_stride == width * dst_bytes_per_pixel &&
      static_cast<ptrdiff_t>(width) * height <= INT_MAX / 4) {
    width *= height;
    height = 1;
    src_stride = 0;
    dst_stride = 0;
  }
}

// --- Row function pointer typedefs ---

using YuvToRGB24RowFn = void (*)(const uint8_t* src,
                                 uint8_t* dst_rgb24,
                                 const ExtYuvConstants* yuvconstants,
                                 int width);
using J400ToRGB24RowFn = void (*)(const uint8_t* src_y,
                                  uint8_t* dst_rgb24,
                                  int width);
using RGBToYRowFn = void (*)(const uint8_t* src_rgb,
                             uint8_t* dst_y,
                             const ExtRgbYuvConstants* rgbconstants,
                             int width);
using RGBToNV12UVRowFn = void (*)(const uint8_t* src_rgb,
                                  int src_stride_rgb,
                                  uint8_t* dst_uv,
                                  const ExtRgbYuvConstants* rgbconstants,
                                  int width);
using RGBToUVRowFn = void (*)(const uint8_t* src_rgb,
                              int src_stride_rgb,
                              uint8_t* dst_u,
                              uint8_t* dst_v,
                              const ExtRgbYuvConstants* rgbconstants,
                              int width);
using UYVYToYRowFn = void (*)(const uint8_t* src_uyvy,
                              uint8_t* dst_y,
                              int width);
using UYVYToNVUVRowFn = void (*)(const uint8_t* src_uyvy,
                                 int src_stride_uyvy,
                                 uint8_t* dst_uv,
                                 int width);

// --- Scalar C reference row kernels (bit-exact with all SIMD backends) ---

void YUY2ToRGB24Row_C(const uint8_t* src_yuy2,
                      uint8_t* dst_rgb24,
                      const ExtYuvConstants* yuvconstants,
                      int width);

void UYVYToRGB24Row_C(const uint8_t* src_uyvy,
                      uint8_t* dst_rgb24,
                      const ExtYuvConstants* yuvconstants,
                      int width);

void I400ToRGB24Row_C(const uint8_t* src_y,
                      uint8_t* dst_rgb24,
                      const ExtYuvConstants* yuvconstants,
                      int width);

void J400ToRGB24Row_C(const uint8_t* src_y, uint8_t* dst_rgb24, int width);

void RGBToYRow_C(const uint8_t* src_rgb,
                 uint8_t* dst_y,
                 const ExtRgbYuvConstants* rgbconstants,
                 int width);

void RGBToNV12UVRow_C(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_uv,
                      const ExtRgbYuvConstants* rgbconstants,
                      int width);

void RGBToUVRow_C(const uint8_t* src_rgb,
                  int src_stride_rgb,
                  uint8_t* dst_u,
                  uint8_t* dst_v,
                  const ExtRgbYuvConstants* rgbconstants,
                  int width);

void UYVYToYRow_C(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void UYVYToNVUVRow_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_uv,
                     int width);

// --- ARM32 / ARM64 NEON 1-step row kernels (GCC / Clang inline asm) ---
#if !defined(LIBYUV_DISABLE_NEON) && !defined(_MSC_VER) &&                   \
    (defined(__aarch64__) || defined(__ARM_NEON__) || defined(__ARM_NEON) || \
     defined(LYE_HAS_ARM32_NEON_KERNELS))
#define LYE_HAS_NEON_KERNELS 1

void YUY2ToRGB24Row_NEON(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void YUY2ToRGB24Row_Any_NEON(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_Any_NEON(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);

void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_Any_NEON(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);

void J400ToRGB24Row_NEON(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_NEON(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);

void RGBToYRow_NEON(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const ExtRgbYuvConstants* rgbconstants,
                    int width);
void RGBToYRow_Any_NEON(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const ExtRgbYuvConstants* rgbconstants,
                        int width);

void RGBToNV12UVRow_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);
void RGBToNV12UVRow_Any_NEON(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const ExtRgbYuvConstants* rgbconstants,
                             int width);

void RGBToUVRow_NEON(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const ExtRgbYuvConstants* rgbconstants,
                     int width);
void RGBToUVRow_Any_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);

void UYVYToYRow_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void UYVYToNVUVRow_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNVUVRow_Any_NEON(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);
#endif

// --- ARM64 NEON DotProd row kernels ---
#if defined(LYE_HAS_NEON_DOTPROD_KERNELS)
void RGBToYRow_NEON_DotProd(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const ExtRgbYuvConstants* rgbconstants,
                            int width);
void RGBToYRow_Any_NEON_DotProd(const uint8_t* src_rgb,
                                uint8_t* dst_y,
                                const ExtRgbYuvConstants* rgbconstants,
                                int width);
#endif

// --- ARM64 SVE2 row kernels (arbitrary tail widths via whilelt; no _Any_) ---
#if defined(LYE_HAS_SVE2_KERNELS)
void YUY2ToRGB24Row_SVE2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_SVE2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_SVE2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void J400ToRGB24Row_SVE2(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void RGBToYRow_SVE2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const ExtRgbYuvConstants* rgbconstants,
                    int width);
void RGBToNV12UVRow_SVE2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);
void RGBToUVRow_SVE2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const ExtRgbYuvConstants* rgbconstants,
                     int width);
void UYVYToYRow_SVE2(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToNVUVRow_SVE2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
#endif

// --- x86 / x86_64 SSSE3, AVX2, and x86_64 AVX-512 row kernels ---
#if !defined(LIBYUV_DISABLE_X86) && !defined(_MSC_VER) && \
    (defined(__x86_64__) || defined(__i386__))
#define LYE_HAS_X86_KERNELS 1

// SSSE3 (+ _Any_SSSE3)
void YUY2ToRGB24Row_SSSE3(const uint8_t* src_yuy2,
                          uint8_t* dst_rgb24,
                          const ExtYuvConstants* yuvconstants,
                          int width);
void YUY2ToRGB24Row_Any_SSSE3(const uint8_t* src_yuy2,
                              uint8_t* dst_rgb24,
                              const ExtYuvConstants* yuvconstants,
                              int width);

void UYVYToRGB24Row_SSSE3(const uint8_t* src_uyvy,
                          uint8_t* dst_rgb24,
                          const ExtYuvConstants* yuvconstants,
                          int width);
void UYVYToRGB24Row_Any_SSSE3(const uint8_t* src_uyvy,
                              uint8_t* dst_rgb24,
                              const ExtYuvConstants* yuvconstants,
                              int width);

void I400ToRGB24Row_SSSE3(const uint8_t* src_y,
                          uint8_t* dst_rgb24,
                          const ExtYuvConstants* yuvconstants,
                          int width);
void I400ToRGB24Row_Any_SSSE3(const uint8_t* src_y,
                              uint8_t* dst_rgb24,
                              const ExtYuvConstants* yuvconstants,
                              int width);

void J400ToRGB24Row_SSSE3(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_SSSE3(const uint8_t* src_y,
                              uint8_t* dst_rgb24,
                              int width);

void RGBToYRow_SSSE3(const uint8_t* src_rgb,
                     uint8_t* dst_y,
                     const ExtRgbYuvConstants* rgbconstants,
                     int width);
void RGBToYRow_Any_SSSE3(const uint8_t* src_rgb,
                         uint8_t* dst_y,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);

void RGBToNV12UVRow_SSSE3(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_uv,
                          const ExtRgbYuvConstants* rgbconstants,
                          int width);
void RGBToNV12UVRow_Any_SSSE3(const uint8_t* src_rgb,
                              int src_stride_rgb,
                              uint8_t* dst_uv,
                              const ExtRgbYuvConstants* rgbconstants,
                              int width);

void RGBToUVRow_SSSE3(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_u,
                      uint8_t* dst_v,
                      const ExtRgbYuvConstants* rgbconstants,
                      int width);
void RGBToUVRow_Any_SSSE3(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_u,
                          uint8_t* dst_v,
                          const ExtRgbYuvConstants* rgbconstants,
                          int width);

void UYVYToYRow_SSSE3(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_SSSE3(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void UYVYToNVUVRow_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_uv,
                         int width);
void UYVYToNVUVRow_Any_SSSE3(const uint8_t* src_uyvy,
                             int src_stride_uyvy,
                             uint8_t* dst_uv,
                             int width);

// AVX2 (+ _Any_AVX2)
void YUY2ToRGB24Row_AVX2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void YUY2ToRGB24Row_Any_AVX2(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);

void UYVYToRGB24Row_AVX2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_Any_AVX2(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);

void I400ToRGB24Row_AVX2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const ExtYuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_Any_AVX2(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);

void J400ToRGB24Row_AVX2(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_AVX2(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);

void RGBToYRow_AVX2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const ExtRgbYuvConstants* rgbconstants,
                    int width);
void RGBToYRow_Any_AVX2(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const ExtRgbYuvConstants* rgbconstants,
                        int width);

void RGBToNV12UVRow_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);
void RGBToNV12UVRow_Any_AVX2(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const ExtRgbYuvConstants* rgbconstants,
                             int width);

void RGBToUVRow_AVX2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const ExtRgbYuvConstants* rgbconstants,
                     int width);
void RGBToUVRow_Any_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);

void UYVYToYRow_AVX2(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_AVX2(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void UYVYToNVUVRow_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNVUVRow_Any_AVX2(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);

// AVX-512 (strictly 64-bit x86 only; handles arbitrary tail widths via k1-k7)
#if defined(__x86_64__)
#define LYE_HAS_AVX512_KERNELS 1

void YUY2ToRGB24Row_AVX512BW(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);
void YUY2ToRGB24Row_AVX512VBMI(const uint8_t* src_yuy2,
                               uint8_t* dst_rgb24,
                               const ExtYuvConstants* yuvconstants,
                               int width);

void UYVYToRGB24Row_AVX512BW(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);
void UYVYToRGB24Row_AVX512VBMI(const uint8_t* src_uyvy,
                               uint8_t* dst_rgb24,
                               const ExtYuvConstants* yuvconstants,
                               int width);

void I400ToRGB24Row_AVX512BW(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const ExtYuvConstants* yuvconstants,
                             int width);
void I400ToRGB24Row_AVX512VBMI(const uint8_t* src_y,
                               uint8_t* dst_rgb24,
                               const ExtYuvConstants* yuvconstants,
                               int width);

void J400ToRGB24Row_AVX512BW(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);
void J400ToRGB24Row_AVX512VBMI(const uint8_t* src_y,
                               uint8_t* dst_rgb24,
                               int width);

void RGBToYRow_AVX512BW(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const ExtRgbYuvConstants* rgbconstants,
                        int width);
void RGBToYRow_AVX512VNNIVBMI(const uint8_t* src_rgb,
                              uint8_t* dst_y,
                              const ExtRgbYuvConstants* rgbconstants,
                              int width);

void RGBToNV12UVRow_AVX512BW(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const ExtRgbYuvConstants* rgbconstants,
                             int width);
void RGBToNV12UVRow_AVX512VNNIVBMI(const uint8_t* src_rgb,
                                   int src_stride_rgb,
                                   uint8_t* dst_uv,
                                   const ExtRgbYuvConstants* rgbconstants,
                                   int width);

void RGBToUVRow_AVX512BW(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const ExtRgbYuvConstants* rgbconstants,
                         int width);
void RGBToUVRow_AVX512VNNIVBMI(const uint8_t* src_rgb,
                               int src_stride_rgb,
                               uint8_t* dst_u,
                               uint8_t* dst_v,
                               const ExtRgbYuvConstants* rgbconstants,
                               int width);

void UYVYToYRow_AVX512BW(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void UYVYToNVUVRow_AVX512BW(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);
#endif  // defined(__x86_64__)
#endif  // x86

// --- Shared row-kernel dispatch selectors (used by convert_rgb24 & nv12) ---

RGBToYRowFn SelectRGBToYRow(int width);
RGBToNV12UVRowFn SelectRGBToNV12UVRow(int width);
RGBToUVRowFn SelectRGBToUVRow(int width);

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LIBYUV_EXT_SRC_KERNELS_H_
