#ifndef LIBYUV_EXT_CONVERT_RGB24_H_
#define LIBYUV_EXT_CONVERT_RGB24_H_

#include <stdint.h>

#include "libyuv_ext/export.h"
#include "libyuv_ext/types.h"

// ============================================================================
// Binary-stable C ABI (prefixed lye_* symbols; zero collision with libyuv).
//
// Naming follows libyuv conventions exactly:
//   RGB24 : RGB little endian (bgr in memory, FOURCC_24BG)
//   RAW   : RGB big endian    (rgb in memory, FOURCC_RAW)
//   I400  : single-plane Y    (matrix-mapped luma, typically 16..235)
//   J400  : single-plane YJ   (jpeg full-range 0..255 grey)
//   *Matrix / *MatrixFilter : explicit color space (and filter) variants
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, unsupported format/color space,
//        width <= 0, width > INT_MAX / 4, height == 0, or height == INT_MIN)
//    1 : out of memory
//
// Vertical flip convention:
//   Negative height vertically inverts the output image, matching libyuv.
// ============================================================================
#ifdef __cplusplus
extern "C" {
#endif

// --- Forward conversions: YUV / I400 / J400 / RAW -> RGB24 ---

// Convert NV12 to RGB24 with color space.
LYE_API
int lye_NV12ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          const uint8_t* src_uv,
                          int src_stride_uv,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert NV21 to RGB24 with color space.
LYE_API
int lye_NV21ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          const uint8_t* src_vu,
                          int src_stride_vu,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert I420 to RGB24 with color space (point-sampled UV).
LYE_API
int lye_I420ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          const uint8_t* src_u,
                          int src_stride_u,
                          const uint8_t* src_v,
                          int src_stride_v,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert I420 to RGB24 with color space and UV filter mode.
LYE_API
int lye_I420ToRGB24MatrixFilter(const uint8_t* src_y,
                                int src_stride_y,
                                const uint8_t* src_u,
                                int src_stride_u,
                                const uint8_t* src_v,
                                int src_stride_v,
                                uint8_t* dst_rgb24,
                                int dst_stride_rgb24,
                                LyeColorSpace color_space,
                                int width,
                                int height,
                                LyeFilterMode filter);

// Convert YUY2 to RGB24 with color space.
LYE_API
int lye_YUY2ToRGB24Matrix(const uint8_t* src_yuy2,
                          int src_stride_yuy2,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert UYVY to RGB24 with color space.
LYE_API
int lye_UYVYToRGB24Matrix(const uint8_t* src_uyvy,
                          int src_stride_uyvy,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert I400 (grey) to RGB24 with color space.
LYE_API
int lye_I400ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert J400 (jpeg full-range grey) to RGB24.
LYE_API
int lye_J400ToRGB24(const uint8_t* src_y,
                    int src_stride_y,
                    uint8_t* dst_rgb24,
                    int dst_stride_rgb24,
                    int width,
                    int height);

// Convert RAW (rgb in memory) to RGB24 (bgr in memory).
LYE_API
int lye_RAWToRGB24(const uint8_t* src_raw,
                   int src_stride_raw,
                   uint8_t* dst_rgb24,
                   int dst_stride_rgb24,
                   int width,
                   int height);

// Unified forward dispatcher: converts any supported source format to RGB24.
LYE_API
int lye_ConvertToRGB24(const LyeConstPlanes* src_planes,
                       LyePixelFormat src_format,
                       LyeColorSpace color_space,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height);

// --- Reverse conversions: RGB24 -> YUV / I400 / J400 / RAW ---

// Convert RGB24 to NV12 with color space.
LYE_API
int lye_RGB24ToNV12Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_uv,
                          int dst_stride_uv,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert RGB24 to NV21 with color space.
LYE_API
int lye_RGB24ToNV21Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_vu,
                          int dst_stride_vu,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert RGB24 to I420 with color space.
LYE_API
int lye_RGB24ToI420Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_u,
                          int dst_stride_u,
                          uint8_t* dst_v,
                          int dst_stride_v,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert RGB24 to YUY2 with color space.
LYE_API
int lye_RGB24ToYUY2Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_yuy2,
                          int dst_stride_yuy2,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert RGB24 to UYVY with color space.
LYE_API
int lye_RGB24ToUYVYMatrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_uyvy,
                          int dst_stride_uyvy,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert RGB24 to I400 (single-plane Y) with color space.
LYE_API
int lye_RGB24ToI400Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          LyeColorSpace color_space,
                          int width,
                          int height);

// Convert RGB24 to J400 (jpeg full-range grey).
LYE_API
int lye_RGB24ToJ400(const uint8_t* src_rgb24,
                    int src_stride_rgb24,
                    uint8_t* dst_yj,
                    int dst_stride_yj,
                    int width,
                    int height);

// Convert RGB24 (bgr in memory) to RAW (rgb in memory).
LYE_API
int lye_RGB24ToRAW(const uint8_t* src_rgb24,
                   int src_stride_rgb24,
                   uint8_t* dst_raw,
                   int dst_stride_raw,
                   int width,
                   int height);

// Unified reverse dispatcher: converts RGB24 to any supported target format.
LYE_API
int lye_ConvertFromRGB24(const uint8_t* src_rgb24,
                         int src_stride_rgb24,
                         const LyePlanes* dst_planes,
                         LyePixelFormat dst_format,
                         LyeColorSpace color_space,
                         int width,
                         int height);

// --- Diagnostics & test hooks ---

// Returns the upstream LIBYUV_VERSION that libyuv_ext was compiled against.
LYE_API
int lye_LibyuvVersion(void);

// Forces custom libyuv_ext kernels to execute the scalar C reference path
// (non-zero = force scalar C, 0 = automatic SIMD dispatch).
LYE_API
void lye_SetForceC(int force_c);

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Header-only inline C++ wrapper (zero exported C++ ABI symbols).
// Mirrors libyuv's exact non-Matrix (BT.601 limited) and *Matrix naming and
// parameter order.
// ============================================================================
namespace libyuv_ext {

// --- Forward conversions ---

inline int NV12ToRGB24Matrix(const uint8_t* src_y,
                             int src_stride_y,
                             const uint8_t* src_uv,
                             int src_stride_uv,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_NV12ToRGB24Matrix(
      src_y, src_stride_y, src_uv, src_stride_uv, dst_rgb24, dst_stride_rgb24,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int NV12ToRGB24(const uint8_t* src_y,
                       int src_stride_y,
                       const uint8_t* src_uv,
                       int src_stride_uv,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return NV12ToRGB24Matrix(src_y, src_stride_y, src_uv, src_stride_uv,
                           dst_rgb24, dst_stride_rgb24,
                           ColorSpace::kBT601Limited, width, height);
}

inline int NV21ToRGB24Matrix(const uint8_t* src_y,
                             int src_stride_y,
                             const uint8_t* src_vu,
                             int src_stride_vu,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_NV21ToRGB24Matrix(
      src_y, src_stride_y, src_vu, src_stride_vu, dst_rgb24, dst_stride_rgb24,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int NV21ToRGB24(const uint8_t* src_y,
                       int src_stride_y,
                       const uint8_t* src_vu,
                       int src_stride_vu,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return NV21ToRGB24Matrix(src_y, src_stride_y, src_vu, src_stride_vu,
                           dst_rgb24, dst_stride_rgb24,
                           ColorSpace::kBT601Limited, width, height);
}

inline int I420ToRGB24MatrixFilter(const uint8_t* src_y,
                                   int src_stride_y,
                                   const uint8_t* src_u,
                                   int src_stride_u,
                                   const uint8_t* src_v,
                                   int src_stride_v,
                                   uint8_t* dst_rgb24,
                                   int dst_stride_rgb24,
                                   ColorSpace color_space,
                                   int width,
                                   int height,
                                   FilterMode filter) {
  return ::lye_I420ToRGB24MatrixFilter(
      src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v, dst_rgb24,
      dst_stride_rgb24, static_cast<LyeColorSpace>(color_space), width, height,
      static_cast<LyeFilterMode>(filter));
}

inline int I420ToRGB24Matrix(const uint8_t* src_y,
                             int src_stride_y,
                             const uint8_t* src_u,
                             int src_stride_u,
                             const uint8_t* src_v,
                             int src_stride_v,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_I420ToRGB24Matrix(
      src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v, dst_rgb24,
      dst_stride_rgb24, static_cast<LyeColorSpace>(color_space), width, height);
}

inline int I420ToRGB24(const uint8_t* src_y,
                       int src_stride_y,
                       const uint8_t* src_u,
                       int src_stride_u,
                       const uint8_t* src_v,
                       int src_stride_v,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return I420ToRGB24Matrix(src_y, src_stride_y, src_u, src_stride_u, src_v,
                           src_stride_v, dst_rgb24, dst_stride_rgb24,
                           ColorSpace::kBT601Limited, width, height);
}

inline int YUY2ToRGB24Matrix(const uint8_t* src_yuy2,
                             int src_stride_yuy2,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_YUY2ToRGB24Matrix(
      src_yuy2, src_stride_yuy2, dst_rgb24, dst_stride_rgb24,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int YUY2ToRGB24(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return YUY2ToRGB24Matrix(src_yuy2, src_stride_yuy2, dst_rgb24,
                           dst_stride_rgb24, ColorSpace::kBT601Limited, width,
                           height);
}

inline int UYVYToRGB24Matrix(const uint8_t* src_uyvy,
                             int src_stride_uyvy,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_UYVYToRGB24Matrix(
      src_uyvy, src_stride_uyvy, dst_rgb24, dst_stride_rgb24,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int UYVYToRGB24(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return UYVYToRGB24Matrix(src_uyvy, src_stride_uyvy, dst_rgb24,
                           dst_stride_rgb24, ColorSpace::kBT601Limited, width,
                           height);
}

inline int I400ToRGB24Matrix(const uint8_t* src_y,
                             int src_stride_y,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_I400ToRGB24Matrix(
      src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int I400ToRGB24(const uint8_t* src_y,
                       int src_stride_y,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return I400ToRGB24Matrix(src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
                           ColorSpace::kBT601Limited, width, height);
}

inline int J400ToRGB24(const uint8_t* src_y,
                       int src_stride_y,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return ::lye_J400ToRGB24(src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
                           width, height);
}

inline int RAWToRGB24(const uint8_t* src_raw,
                      int src_stride_raw,
                      uint8_t* dst_rgb24,
                      int dst_stride_rgb24,
                      int width,
                      int height) {
  return ::lye_RAWToRGB24(src_raw, src_stride_raw, dst_rgb24, dst_stride_rgb24,
                          width, height);
}

inline int ConvertToRGB24(const ConstPlanes& src_planes,
                          PixelFormat src_format,
                          ColorSpace color_space,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          int width,
                          int height) {
  return ::lye_ConvertToRGB24(&src_planes,
                              static_cast<LyePixelFormat>(src_format),
                              static_cast<LyeColorSpace>(color_space),
                              dst_rgb24, dst_stride_rgb24, width, height);
}

// --- Reverse conversions ---

#ifndef LYE_INLINE_RGB24TONV12_DEFINED_
#define LYE_INLINE_RGB24TONV12_DEFINED_
inline int RGB24ToNV12Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_uv,
                             int dst_stride_uv,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_RGB24ToNV12Matrix(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int RGB24ToNV12(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int dst_stride_uv,
                       int width,
                       int height) {
  return RGB24ToNV12Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           dst_uv, dst_stride_uv, ColorSpace::kBT601Limited,
                           width, height);
}
#endif  // LYE_INLINE_RGB24TONV12_DEFINED_

inline int RGB24ToNV21Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_vu,
                             int dst_stride_vu,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_RGB24ToNV21Matrix(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_vu, dst_stride_vu,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int RGB24ToNV21(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_vu,
                       int dst_stride_vu,
                       int width,
                       int height) {
  return RGB24ToNV21Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           dst_vu, dst_stride_vu, ColorSpace::kBT601Limited,
                           width, height);
}

inline int RGB24ToI420Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_u,
                             int dst_stride_u,
                             uint8_t* dst_v,
                             int dst_stride_v,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_RGB24ToI420Matrix(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_u, dst_stride_u,
      dst_v, dst_stride_v, static_cast<LyeColorSpace>(color_space), width,
      height);
}

inline int RGB24ToI420(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_u,
                       int dst_stride_u,
                       uint8_t* dst_v,
                       int dst_stride_v,
                       int width,
                       int height) {
  return RGB24ToI420Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           dst_u, dst_stride_u, dst_v, dst_stride_v,
                           ColorSpace::kBT601Limited, width, height);
}

inline int RGB24ToYUY2Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_yuy2,
                             int dst_stride_yuy2,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_RGB24ToYUY2Matrix(
      src_rgb24, src_stride_rgb24, dst_yuy2, dst_stride_yuy2,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int RGB24ToYUY2(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_yuy2,
                       int dst_stride_yuy2,
                       int width,
                       int height) {
  return RGB24ToYUY2Matrix(src_rgb24, src_stride_rgb24, dst_yuy2,
                           dst_stride_yuy2, ColorSpace::kBT601Limited, width,
                           height);
}

inline int RGB24ToUYVYMatrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_uyvy,
                             int dst_stride_uyvy,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_RGB24ToUYVYMatrix(
      src_rgb24, src_stride_rgb24, dst_uyvy, dst_stride_uyvy,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int RGB24ToUYVY(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_uyvy,
                       int dst_stride_uyvy,
                       int width,
                       int height) {
  return RGB24ToUYVYMatrix(src_rgb24, src_stride_rgb24, dst_uyvy,
                           dst_stride_uyvy, ColorSpace::kBT601Limited, width,
                           height);
}

inline int RGB24ToI400Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             ColorSpace color_space,
                             int width,
                             int height) {
  return ::lye_RGB24ToI400Matrix(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int RGB24ToI400(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       int width,
                       int height) {
  return RGB24ToI400Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           ColorSpace::kBT601Limited, width, height);
}

inline int RGB24ToJ400(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_yj,
                       int dst_stride_yj,
                       int width,
                       int height) {
  return ::lye_RGB24ToJ400(src_rgb24, src_stride_rgb24, dst_yj, dst_stride_yj,
                           width, height);
}

// Upstream libyuv/planar_functions.h defines `#define RGB24ToRAW RAWToRGB24`.
// Guard against macro expansion when callers include both headers so
// libyuv_ext::RGB24ToRAW works seamlessly in any include order.
#if !defined(RGB24ToRAW)
inline int RGB24ToRAW(const uint8_t* src_rgb24,
                      int src_stride_rgb24,
                      uint8_t* dst_raw,
                      int dst_stride_raw,
                      int width,
                      int height) {
  return ::lye_RGB24ToRAW(src_rgb24, src_stride_rgb24, dst_raw, dst_stride_raw,
                          width, height);
}
#endif

inline int ConvertFromRGB24(const uint8_t* src_rgb24,
                            int src_stride_rgb24,
                            const Planes& dst_planes,
                            PixelFormat dst_format,
                            ColorSpace color_space,
                            int width,
                            int height) {
  return ::lye_ConvertFromRGB24(src_rgb24, src_stride_rgb24, &dst_planes,
                                static_cast<LyePixelFormat>(dst_format),
                                static_cast<LyeColorSpace>(color_space), width,
                                height);
}

inline int LibyuvVersion() {
  return ::lye_LibyuvVersion();
}

inline void SetForceC(bool force_c) {
  ::lye_SetForceC(force_c ? 1 : 0);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#endif  // LIBYUV_EXT_CONVERT_RGB24_H_
