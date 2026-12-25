#ifndef LIBYUV_EXT_CONVERT_NV12_H_
#define LIBYUV_EXT_CONVERT_NV12_H_

#include <stdint.h>

#include "libyuv_ext/export.h"
#include "libyuv_ext/types.h"

// ============================================================================
// Binary-stable C ABI for NV12 conversion hub (prefixed lye_* symbols).
//
// Naming and range semantics strictly follow libyuv conventions:
//   RGB24   : RGB little endian (bgr in memory, FOURCC_24BG)
//   RAW     : RGB big endian    (rgb in memory, FOURCC_RAW)
//   I400    : single-plane Y    (limited range -> limited NV12)
//   J400    : single-plane YJ   (jpeg full range -> full-range JNV12)
//   *Matrix : explicit color space preset for RGB24 / RAW -> NV12
//
// YUV/grey -> NV12 conversions preserve the source quantization range without
// implicit range compression, matching libyuv (I400ToI420, J400ToJ420,
// I420ToNV12, NV21ToNV12, YUY2ToNV12, UYVYToNV12).
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, unsupported format/color space,
//        width <= 0, width > INT_MAX / 4, height == 0, or height == INT_MIN)
//    1 : out of memory
// ============================================================================
#ifdef __cplusplus
extern "C" {
#endif

// --- YUV / I400 / J400 -> NV12 (layout / subsampling conversion) ---

// Copy NV12 (supports stride repacking and vertical flip via negative height).
LYE_API
int lye_NV12Copy(const uint8_t* src_y,
                 int src_stride_y,
                 const uint8_t* src_uv,
                 int src_stride_uv,
                 uint8_t* dst_y,
                 int dst_stride_y,
                 uint8_t* dst_uv,
                 int dst_stride_uv,
                 int width,
                 int height);

// Convert NV21 (semi-planar VU) to NV12 (semi-planar UV).
// If dst_y is NULL, skips copying the Y plane (matches libyuv::NV12ToNV21).
LYE_API
int lye_NV21ToNV12(const uint8_t* src_y,
                   int src_stride_y,
                   const uint8_t* src_vu,
                   int src_stride_vu,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert I420 (planar 4:2:0) to NV12 (semi-planar UV).
// If dst_y is NULL, skips copying the Y plane (matches libyuv::I420ToNV12).
LYE_API
int lye_I420ToNV12(const uint8_t* src_y,
                   int src_stride_y,
                   const uint8_t* src_u,
                   int src_stride_u,
                   const uint8_t* src_v,
                   int src_stride_v,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert YUY2 (packed 4:2:2, Y0 U0 Y1 V0) to NV12.
LYE_API
int lye_YUY2ToNV12(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert UYVY (packed 4:2:2, U0 Y0 V0 Y1) to NV12.
LYE_API
int lye_UYVYToNV12(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert I400 (limited-range grey) to NV12 (copies Y, sets UV to 128).
// If dst_y is NULL, skips copying the Y plane (matches libyuv::I400ToNV21).
LYE_API
int lye_I400ToNV12(const uint8_t* src_y,
                   int src_stride_y,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert J400 (jpeg full-range grey) to JNV12 (full-range NV12: copies Y
// verbatim, sets UV to 128). Matches libyuv's J400ToJ420 range semantics.
// If dst_y is NULL, skips copying the Y plane.
LYE_API
int lye_J400ToJNV12(const uint8_t* src_y,
                    int src_stride_y,
                    uint8_t* dst_y,
                    int dst_stride_y,
                    uint8_t* dst_uv,
                    int dst_stride_uv,
                    int width,
                    int height);

// --- RGB24 / RAW -> NV12 (full 6 color space matrix support) ---

// Convert RGB24 (bgr in memory) to NV12 with color space.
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

// Convert RAW (rgb in memory) to NV12 with color space.
LYE_API
int lye_RAWToNV12Matrix(const uint8_t* src_raw,
                        int src_stride_raw,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int dst_stride_uv,
                        LyeColorSpace color_space,
                        int width,
                        int height);

// Unified dispatcher: converts any supported source format to NV12.
// Note: color_space applies to RGB24 and RAW sources; YUV/I400/J400 sources
// preserve their native quantization range.
LYE_API
int lye_ConvertToNV12(const LyeConstPlanes* src_planes,
                      LyePixelFormat src_format,
                      LyeColorSpace color_space,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height);

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Header-only inline C++ wrapper (zero exported C++ ABI symbols).
// ============================================================================
namespace libyuv_ext {

inline int NV12Copy(const uint8_t* src_y,
                    int src_stride_y,
                    const uint8_t* src_uv,
                    int src_stride_uv,
                    uint8_t* dst_y,
                    int dst_stride_y,
                    uint8_t* dst_uv,
                    int dst_stride_uv,
                    int width,
                    int height) {
  return ::lye_NV12Copy(src_y, src_stride_y, src_uv, src_stride_uv, dst_y,
                        dst_stride_y, dst_uv, dst_stride_uv, width, height);
}

// Upstream libyuv/planar_functions.h defines `#define NV21ToNV12 NV12ToNV21`.
// Provide NV12ToNV21 alongside a macro-guarded NV21ToNV12 so callers can invoke
// libyuv_ext::NV21ToNV12 cleanly regardless of header include order.
inline int NV12ToNV21(const uint8_t* src_y,
                      int src_stride_y,
                      const uint8_t* src_uv,
                      int src_stride_uv,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_vu,
                      int dst_stride_vu,
                      int width,
                      int height) {
  return ::lye_NV21ToNV12(src_y, src_stride_y, src_uv, src_stride_uv, dst_y,
                          dst_stride_y, dst_vu, dst_stride_vu, width, height);
}

#if !defined(NV21ToNV12)
inline int NV21ToNV12(const uint8_t* src_y,
                      int src_stride_y,
                      const uint8_t* src_vu,
                      int src_stride_vu,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return ::lye_NV21ToNV12(src_y, src_stride_y, src_vu, src_stride_vu, dst_y,
                          dst_stride_y, dst_uv, dst_stride_uv, width, height);
}
#endif

inline int I420ToNV12(const uint8_t* src_y,
                      int src_stride_y,
                      const uint8_t* src_u,
                      int src_stride_u,
                      const uint8_t* src_v,
                      int src_stride_v,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return ::lye_I420ToNV12(src_y, src_stride_y, src_u, src_stride_u, src_v,
                          src_stride_v, dst_y, dst_stride_y, dst_uv,
                          dst_stride_uv, width, height);
}

inline int YUY2ToNV12(const uint8_t* src_yuy2,
                      int src_stride_yuy2,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return ::lye_YUY2ToNV12(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y,
                          dst_uv, dst_stride_uv, width, height);
}

inline int UYVYToNV12(const uint8_t* src_uyvy,
                      int src_stride_uyvy,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return ::lye_UYVYToNV12(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                          dst_uv, dst_stride_uv, width, height);
}

inline int I400ToNV12(const uint8_t* src_y,
                      int src_stride_y,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return ::lye_I400ToNV12(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                          dst_stride_uv, width, height);
}

inline int J400ToJNV12(const uint8_t* src_y,
                       int src_stride_y,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int dst_stride_uv,
                       int width,
                       int height) {
  return ::lye_J400ToJNV12(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                           dst_stride_uv, width, height);
}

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

inline int RAWToNV12Matrix(const uint8_t* src_raw,
                           int src_stride_raw,
                           uint8_t* dst_y,
                           int dst_stride_y,
                           uint8_t* dst_uv,
                           int dst_stride_uv,
                           ColorSpace color_space,
                           int width,
                           int height) {
  return ::lye_RAWToNV12Matrix(
      src_raw, src_stride_raw, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      static_cast<LyeColorSpace>(color_space), width, height);
}

inline int RAWToNV12(const uint8_t* src_raw,
                     int src_stride_raw,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int dst_stride_uv,
                     int width,
                     int height) {
  return RAWToNV12Matrix(src_raw, src_stride_raw, dst_y, dst_stride_y, dst_uv,
                         dst_stride_uv, ColorSpace::kBT601Limited, width,
                         height);
}

inline int RAWToJNV12(const uint8_t* src_raw,
                      int src_stride_raw,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return RAWToNV12Matrix(src_raw, src_stride_raw, dst_y, dst_stride_y, dst_uv,
                         dst_stride_uv, ColorSpace::kBT601Full, width, height);
}

inline int RGB24ToJNV12(const uint8_t* src_rgb24,
                        int src_stride_rgb24,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int dst_stride_uv,
                        int width,
                        int height) {
  return RGB24ToNV12Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           dst_uv, dst_stride_uv, ColorSpace::kBT601Full, width,
                           height);
}

inline int ConvertToNV12(const ConstPlanes& src_planes,
                         PixelFormat src_format,
                         ColorSpace color_space,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int dst_stride_uv,
                         int width,
                         int height) {
  return ::lye_ConvertToNV12(
      &src_planes, static_cast<LyePixelFormat>(src_format),
      static_cast<LyeColorSpace>(color_space), dst_y, dst_stride_y, dst_uv,
      dst_stride_uv, width, height);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#endif  // LIBYUV_EXT_CONVERT_NV12_H_
