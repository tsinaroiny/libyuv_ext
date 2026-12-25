#ifndef LIBYUV_EXT_SRC_KERNELS_H_
#define LIBYUV_EXT_SRC_KERNELS_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include "color_constants.h"

namespace libyuv_ext {
namespace internal {

// --- Shared internal dispatcher helpers ---

bool IsForceScalarC();
void SetForceScalarC(bool force_c);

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

// --- Scalar C reference row kernels (bit-exact with ARM NEON arithmetic) ---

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

// Shared 24-bit RGB24/RAW -> Y and NV12 UV row kernels (channel order selected
// by ExtRgbYuvConstants: GetExtRgb24YuvConstants vs GetExtRawYuvConstants).
void RGBToYRow_C(const uint8_t* src_rgb,
                 uint8_t* dst_y,
                 const ExtRgbYuvConstants* rgbconstants,
                 int width);

void RGBToNV12UVRow_C(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_uv,
                      const ExtRgbYuvConstants* rgbconstants,
                      int width);

void UYVYToYRow_C(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void UYVYToNVUVRow_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_uv,
                     int width);

// --- ARM64 / ARM32 NEON 1-step st3 / ld3 / st2 / ld2 row kernels ---
#if !defined(LIBYUV_DISABLE_NEON) && \
    (defined(__aarch64__) || defined(__ARM_NEON__) || defined(__ARM_NEON))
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

// --- Tier 3: Zero-malloc L1/L2 strip pipelines over upstream public APIs ---

int StripYUY2ToRGB24(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width,
                     int height);

int StripUYVYToRGB24(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width,
                     int height);

int StripI400ToRGB24(const uint8_t* src_y,
                     int src_stride_y,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width,
                     int height);

int StripJ400ToRGB24(const uint8_t* src_y,
                     int src_stride_y,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     int width,
                     int height);

int StripRGB24ToI420(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_u,
                     int dst_stride_u,
                     uint8_t* dst_v,
                     int dst_stride_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height);

int StripRGB24ToNV(const uint8_t* src_rgb24,
                   int src_stride_rgb24,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height,
                   bool is_nv21);

int StripRAWToNV12(const uint8_t* src_raw,
                   int src_stride_raw,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height);

int StripRGB24ToYUY2(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_yuy2,
                     int dst_stride_yuy2,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height);

int StripRGB24ToUYVY(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_uyvy,
                     int dst_stride_uyvy,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height);

int StripRGB24ToI400(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height);

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LIBYUV_EXT_SRC_KERNELS_H_
