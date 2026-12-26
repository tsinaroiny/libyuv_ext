#ifndef LIBYUV_EXT_CONVERT_NV12_H_
#define LIBYUV_EXT_CONVERT_NV12_H_

#include <stdint.h>

#include "libyuv/convert_from_argb.h"
#include "libyuv_ext/export.h"

// ============================================================================
// Binary-stable C ABI for NV12 extensions not yet implemented as 1-step
// zero-allocation paths in upstream libyuv.
//
// Function names, parameter order, matrix constants, and quantization range
// semantics strictly follow upstream libyuv conventions:
//   - RGB24ToNV12Matrix takes `const struct ArgbConstants*` with kArgb*
//     constants (RGB24 = bgr in memory, matching ARGB's first 3 bytes).
//   - RAWToNV12Matrix takes `const struct ArgbConstants*` with kAbgr*
//     constants (RAW = rgb in memory, matching ABGR's first 3 bytes and
//     upstream RAWToNV21Matrix).
//   - I400ToNV12 converts limited-range I400 to limited-range NV12.
//   - J400ToJNV12 converts full-range J400 to full-range JNV12 (matching
//     upstream J400ToJ420 range semantics).
//   - UYVYToNV12 provides a true 1-step zero-allocation direct-UV-interleave
//     path matching upstream YUY2ToNV12.
//   - Conversions already implemented as 1-step paths in upstream libyuv
//     (NV12Copy, NV12ToNV21 / NV21ToNV12, I420ToNV12, YUY2ToNV12) should be
//     called directly from libyuv.
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, unsupported constants pointer,
//        width <= 0, width > INT_MAX / 4, height == 0, or height == INT_MIN)
// ============================================================================

#ifdef __cplusplus
#define LYE_ARGB_CONSTANTS_PTR_ const struct libyuv::ArgbConstants*
extern "C" {
#else
#define LYE_ARGB_CONSTANTS_PTR_ const struct ArgbConstants*
#endif

// Convert UYVY (packed 4:2:2, U0 Y0 V0 Y1) to NV12 in 1 step with zero
// intermediate allocation.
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

// Convert RGB24 (bgr in memory) to NV12 with color space matrix (kArgb*).
LYE_API
int lye_RGB24ToNV12Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_uv,
                          int dst_stride_uv,
                          LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                          int width,
                          int height);

// Convert RAW (rgb in memory) to NV12 with color space matrix (kAbgr*).
LYE_API
int lye_RAWToNV12Matrix(const uint8_t* src_raw,
                        int src_stride_raw,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int dst_stride_uv,
                        LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                        int width,
                        int height);

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Header-only inline C++ wrapper (zero exported C++ ABI symbols).
// ============================================================================
namespace libyuv_ext {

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
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width,
                             int height) {
  return ::lye_RGB24ToNV12Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                 dst_stride_y, dst_uv, dst_stride_uv,
                                 argbconstants, width, height);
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
                           dst_uv, dst_stride_uv, &libyuv::kArgbI601Constants,
                           width, height);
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
                           dst_uv, dst_stride_uv, &libyuv::kArgbJPEGConstants,
                           width, height);
}
#endif  // LYE_INLINE_RGB24TONV12_DEFINED_

inline int RAWToNV12Matrix(const uint8_t* src_raw,
                           int src_stride_raw,
                           uint8_t* dst_y,
                           int dst_stride_y,
                           uint8_t* dst_uv,
                           int dst_stride_uv,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width,
                           int height) {
  return ::lye_RAWToNV12Matrix(src_raw, src_stride_raw, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, argbconstants, width,
                               height);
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
                         dst_stride_uv, &libyuv::kAbgrI601Constants, width,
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
                         dst_stride_uv, &libyuv::kAbgrJPEGConstants, width,
                         height);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#undef LYE_ARGB_CONSTANTS_PTR_

#endif  // LIBYUV_EXT_CONVERT_NV12_H_
