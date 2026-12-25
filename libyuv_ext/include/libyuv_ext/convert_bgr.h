#ifndef LIBYUV_EXT_CONVERT_BGR_H_
#define LIBYUV_EXT_CONVERT_BGR_H_

#include <stdint.h>

#include "libyuv_ext/export.h"
#include "libyuv_ext/types.h"

// ============================================================================
// Binary-stable C ABI (prefixed lye_* symbols; zero collision with libyuv).
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, unsupported format/color space,
//        width <= 0, width > INT_MAX / 4, height == 0, or height == INT_MIN)
//    1 : out of memory
//
// Vertical flip convention:
//   Negative height vertically inverts the output image, matching libyuv.
//
// Pixel memory layout (OpenCV memory-order naming):
//   BGR  : 3 bytes/pixel [B, G, R]  (libyuv RGB24 / FOURCC_24BG)
//   RGB  : 3 bytes/pixel [R, G, B]  (libyuv RAW   / FOURCC_RAW)
//   I400 : 1 byte/pixel  [Y]        (matrix-mapped luma, typically 16..235)
//   J400 : 1 byte/pixel  [Gray]     (full-range 0..255 grayscale)
// ============================================================================
#ifdef __cplusplus
extern "C" {
#endif

// --- Forward conversions: YUV / GRAY / RGB -> BGR ---

// Convert NV12 (semi-planar 4:2:0, interleaved UV) to BGR with color space.
LYE_API
int lye_NV12ToBGR(const uint8_t* src_y,
                  int src_stride_y,
                  const uint8_t* src_uv,
                  int src_stride_uv,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert NV21 (semi-planar 4:2:0, interleaved VU) to BGR with color space.
LYE_API
int lye_NV21ToBGR(const uint8_t* src_y,
                  int src_stride_y,
                  const uint8_t* src_vu,
                  int src_stride_vu,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert I420 (planar 4:2:0) to BGR with color space (nearest chroma).
LYE_API
int lye_I420ToBGR(const uint8_t* src_y,
                  int src_stride_y,
                  const uint8_t* src_u,
                  int src_stride_u,
                  const uint8_t* src_v,
                  int src_stride_v,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert I420 (planar 4:2:0) to BGR with color space and UV filter mode.
LYE_API
int lye_I420ToBGRFilter(const uint8_t* src_y,
                        int src_stride_y,
                        const uint8_t* src_u,
                        int src_stride_u,
                        const uint8_t* src_v,
                        int src_stride_v,
                        uint8_t* dst_bgr,
                        int dst_stride_bgr,
                        LyeColorSpace color_space,
                        LyeFilterMode filter_mode,
                        int width,
                        int height);

// Convert YUY2 (packed 4:2:2, Y0 U0 Y1 V0) to BGR with color space.
LYE_API
int lye_YUY2ToBGR(const uint8_t* src_yuy2,
                  int src_stride_yuy2,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert UYVY (packed 4:2:2, U0 Y0 V0 Y1) to BGR with color space.
LYE_API
int lye_UYVYToBGR(const uint8_t* src_uyvy,
                  int src_stride_uyvy,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert I400 (single-plane Y) to BGR using the specified YUV color space.
LYE_API
int lye_I400ToBGR(const uint8_t* src_y,
                  int src_stride_y,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert J400 (full-range 0..255 grayscale) to BGR (B = G = R = gray).
LYE_API
int lye_J400ToBGR(const uint8_t* src_gray,
                  int src_stride_gray,
                  uint8_t* dst_bgr,
                  int dst_stride_bgr,
                  int width,
                  int height);

// Convert RGB (memory R, G, B) to BGR (memory B, G, R).
LYE_API
int lye_RGBToBGR(const uint8_t* src_rgb,
                 int src_stride_rgb,
                 uint8_t* dst_bgr,
                 int dst_stride_bgr,
                 int width,
                 int height);

// Unified forward dispatcher: converts any supported source format to BGR.
LYE_API
int lye_ConvertToBGR(const LyeConstPlanes* src_planes,
                     LyePixelFormat src_format,
                     LyeColorSpace color_space,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height);

// --- Reverse conversions: BGR -> YUV / GRAY / RGB ---

// Convert BGR to NV12 (semi-planar 4:2:0, interleaved UV) with color space.
LYE_API
int lye_BGRToNV12(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_y,
                  int dst_stride_y,
                  uint8_t* dst_uv,
                  int dst_stride_uv,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert BGR to NV21 (semi-planar 4:2:0, interleaved VU) with color space.
LYE_API
int lye_BGRToNV21(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_y,
                  int dst_stride_y,
                  uint8_t* dst_vu,
                  int dst_stride_vu,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert BGR to I420 (planar 4:2:0) with color space.
LYE_API
int lye_BGRToI420(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_y,
                  int dst_stride_y,
                  uint8_t* dst_u,
                  int dst_stride_u,
                  uint8_t* dst_v,
                  int dst_stride_v,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert BGR to YUY2 (packed 4:2:2, Y0 U0 Y1 V0) with color space.
LYE_API
int lye_BGRToYUY2(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_yuy2,
                  int dst_stride_yuy2,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert BGR to UYVY (packed 4:2:2, U0 Y0 V0 Y1) with color space.
LYE_API
int lye_BGRToUYVY(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_uyvy,
                  int dst_stride_uyvy,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert BGR to I400 (single-plane Y) with color space.
LYE_API
int lye_BGRToI400(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_y,
                  int dst_stride_y,
                  LyeColorSpace color_space,
                  int width,
                  int height);

// Convert BGR to J400 (full-range 0..255 grayscale, BT.601 full).
LYE_API
int lye_BGRToJ400(const uint8_t* src_bgr,
                  int src_stride_bgr,
                  uint8_t* dst_gray,
                  int dst_stride_gray,
                  int width,
                  int height);

// Convert BGR (memory B, G, R) to RGB (memory R, G, B).
LYE_API
int lye_BGRToRGB(const uint8_t* src_bgr,
                 int src_stride_bgr,
                 uint8_t* dst_rgb,
                 int dst_stride_rgb,
                 int width,
                 int height);

// Unified reverse dispatcher: converts BGR to any supported target format.
LYE_API
int lye_ConvertFromBGR(const uint8_t* src_bgr,
                       int src_stride_bgr,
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
// Parameter order matches lye_* and upstream libyuv *Matrix conventions
// (color_space before width, height), with BT.601-limited convenience
// overloads matching libyuv's non-Matrix APIs.
// ============================================================================
namespace libyuv_ext {

// --- Forward conversions ---

inline int NV12ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_uv,
                     int src_stride_uv,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_NV12ToBGR(
      src_y, src_stride_y, src_uv, src_stride_uv, dst_bgr, dst_stride_bgr,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int NV12ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_uv,
                     int src_stride_uv,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return NV12ToBGR(src_y, src_stride_y, src_uv, src_stride_uv, dst_bgr,
                   dst_stride_bgr, ColorSpace::kBT601Limited, width, height);
}

inline int NV21ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_vu,
                     int src_stride_vu,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_NV21ToBGR(
      src_y, src_stride_y, src_vu, src_stride_vu, dst_bgr, dst_stride_bgr,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int NV21ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_vu,
                     int src_stride_vu,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return NV21ToBGR(src_y, src_stride_y, src_vu, src_stride_vu, dst_bgr,
                   dst_stride_bgr, ColorSpace::kBT601Limited, width, height);
}

inline int I420ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_u,
                     int src_stride_u,
                     const uint8_t* src_v,
                     int src_stride_v,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     FilterMode filter_mode,
                     int width,
                     int height) {
  return ::lye_I420ToBGRFilter(
      src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v, dst_bgr,
      dst_stride_bgr, static_cast<LyeColorSpace>(color_space),
      static_cast<LyeFilterMode>(filter_mode), width, height);
}

inline int I420ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_u,
                     int src_stride_u,
                     const uint8_t* src_v,
                     int src_stride_v,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_I420ToBGR(
      src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v, dst_bgr,
      dst_stride_bgr, static_cast<LyeColorSpace>(color_space), width, height);
}

inline int I420ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     const uint8_t* src_u,
                     int src_stride_u,
                     const uint8_t* src_v,
                     int src_stride_v,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return I420ToBGR(src_y, src_stride_y, src_u, src_stride_u, src_v,
                   src_stride_v, dst_bgr, dst_stride_bgr,
                   ColorSpace::kBT601Limited, width, height);
}

inline int YUY2ToBGR(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_YUY2ToBGR(src_yuy2, src_stride_yuy2, dst_bgr, dst_stride_bgr,
                         static_cast<LyeColorSpace>(color_space), width,
                         height);
}

inline int YUY2ToBGR(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return YUY2ToBGR(src_yuy2, src_stride_yuy2, dst_bgr, dst_stride_bgr,
                   ColorSpace::kBT601Limited, width, height);
}

inline int UYVYToBGR(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_UYVYToBGR(src_uyvy, src_stride_uyvy, dst_bgr, dst_stride_bgr,
                         static_cast<LyeColorSpace>(color_space), width,
                         height);
}

inline int UYVYToBGR(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return UYVYToBGR(src_uyvy, src_stride_uyvy, dst_bgr, dst_stride_bgr,
                   ColorSpace::kBT601Limited, width, height);
}

inline int I400ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_I400ToBGR(src_y, src_stride_y, dst_bgr, dst_stride_bgr,
                         static_cast<LyeColorSpace>(color_space), width,
                         height);
}

inline int I400ToBGR(const uint8_t* src_y,
                     int src_stride_y,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return I400ToBGR(src_y, src_stride_y, dst_bgr, dst_stride_bgr,
                   ColorSpace::kBT601Limited, width, height);
}

inline int J400ToBGR(const uint8_t* src_gray,
                     int src_stride_gray,
                     uint8_t* dst_bgr,
                     int dst_stride_bgr,
                     int width,
                     int height) {
  return ::lye_J400ToBGR(src_gray, src_stride_gray, dst_bgr, dst_stride_bgr,
                         width, height);
}

inline int RGBToBGR(const uint8_t* src_rgb,
                    int src_stride_rgb,
                    uint8_t* dst_bgr,
                    int dst_stride_bgr,
                    int width,
                    int height) {
  return ::lye_RGBToBGR(src_rgb, src_stride_rgb, dst_bgr, dst_stride_bgr, width,
                        height);
}

inline int ConvertToBGR(const ConstPlanes& src_planes,
                        PixelFormat src_format,
                        ColorSpace color_space,
                        uint8_t* dst_bgr,
                        int dst_stride_bgr,
                        int width,
                        int height) {
  return ::lye_ConvertToBGR(&src_planes,
                            static_cast<LyePixelFormat>(src_format),
                            static_cast<LyeColorSpace>(color_space), dst_bgr,
                            dst_stride_bgr, width, height);
}

// --- Reverse conversions ---

inline int BGRToNV12(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int dst_stride_uv,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_BGRToNV12(src_bgr, src_stride_bgr, dst_y, dst_stride_y, dst_uv,
                         dst_stride_uv, static_cast<LyeColorSpace>(color_space),
                         width, height);
}

inline int BGRToNV12(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int dst_stride_uv,
                     int width,
                     int height) {
  return BGRToNV12(src_bgr, src_stride_bgr, dst_y, dst_stride_y, dst_uv,
                   dst_stride_uv, ColorSpace::kBT601Limited, width, height);
}

inline int BGRToNV21(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_vu,
                     int dst_stride_vu,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_BGRToNV21(src_bgr, src_stride_bgr, dst_y, dst_stride_y, dst_vu,
                         dst_stride_vu, static_cast<LyeColorSpace>(color_space),
                         width, height);
}

inline int BGRToNV21(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_vu,
                     int dst_stride_vu,
                     int width,
                     int height) {
  return BGRToNV21(src_bgr, src_stride_bgr, dst_y, dst_stride_y, dst_vu,
                   dst_stride_vu, ColorSpace::kBT601Limited, width, height);
}

inline int BGRToI420(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_u,
                     int dst_stride_u,
                     uint8_t* dst_v,
                     int dst_stride_v,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_BGRToI420(
      src_bgr, src_stride_bgr, dst_y, dst_stride_y, dst_u, dst_stride_u, dst_v,
      dst_stride_v, static_cast<LyeColorSpace>(color_space), width, height);
}

inline int BGRToI420(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_u,
                     int dst_stride_u,
                     uint8_t* dst_v,
                     int dst_stride_v,
                     int width,
                     int height) {
  return BGRToI420(src_bgr, src_stride_bgr, dst_y, dst_stride_y, dst_u,
                   dst_stride_u, dst_v, dst_stride_v, ColorSpace::kBT601Limited,
                   width, height);
}

inline int BGRToYUY2(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_yuy2,
                     int dst_stride_yuy2,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_BGRToYUY2(src_bgr, src_stride_bgr, dst_yuy2, dst_stride_yuy2,
                         static_cast<LyeColorSpace>(color_space), width,
                         height);
}

inline int BGRToYUY2(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_yuy2,
                     int dst_stride_yuy2,
                     int width,
                     int height) {
  return BGRToYUY2(src_bgr, src_stride_bgr, dst_yuy2, dst_stride_yuy2,
                   ColorSpace::kBT601Limited, width, height);
}

inline int BGRToUYVY(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_uyvy,
                     int dst_stride_uyvy,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_BGRToUYVY(src_bgr, src_stride_bgr, dst_uyvy, dst_stride_uyvy,
                         static_cast<LyeColorSpace>(color_space), width,
                         height);
}

inline int BGRToUYVY(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_uyvy,
                     int dst_stride_uyvy,
                     int width,
                     int height) {
  return BGRToUYVY(src_bgr, src_stride_bgr, dst_uyvy, dst_stride_uyvy,
                   ColorSpace::kBT601Limited, width, height);
}

inline int BGRToI400(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     ColorSpace color_space,
                     int width,
                     int height) {
  return ::lye_BGRToI400(src_bgr, src_stride_bgr, dst_y, dst_stride_y,
                         static_cast<LyeColorSpace>(color_space), width,
                         height);
}

inline int BGRToI400(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     int width,
                     int height) {
  return BGRToI400(src_bgr, src_stride_bgr, dst_y, dst_stride_y,
                   ColorSpace::kBT601Limited, width, height);
}

inline int BGRToJ400(const uint8_t* src_bgr,
                     int src_stride_bgr,
                     uint8_t* dst_gray,
                     int dst_stride_gray,
                     int width,
                     int height) {
  return ::lye_BGRToJ400(src_bgr, src_stride_bgr, dst_gray, dst_stride_gray,
                         width, height);
}

inline int BGRToRGB(const uint8_t* src_bgr,
                    int src_stride_bgr,
                    uint8_t* dst_rgb,
                    int dst_stride_rgb,
                    int width,
                    int height) {
  return ::lye_BGRToRGB(src_bgr, src_stride_bgr, dst_rgb, dst_stride_rgb, width,
                        height);
}

inline int ConvertFromBGR(const uint8_t* src_bgr,
                          int src_stride_bgr,
                          const Planes& dst_planes,
                          PixelFormat dst_format,
                          ColorSpace color_space,
                          int width,
                          int height) {
  return ::lye_ConvertFromBGR(src_bgr, src_stride_bgr, &dst_planes,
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

#endif  // LIBYUV_EXT_CONVERT_BGR_H_
