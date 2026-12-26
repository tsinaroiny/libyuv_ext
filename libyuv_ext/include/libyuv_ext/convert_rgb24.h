#ifndef LIBYUV_EXT_CONVERT_RGB24_H_
#define LIBYUV_EXT_CONVERT_RGB24_H_

#include <stdint.h>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv_ext/export.h"

// ============================================================================
// Binary-stable C ABI for RGB24 (bgr in memory, FOURCC_24BG) extensions not
// yet implemented in upstream libyuv.
//
// Implementation tiers (explicitly distinguished; zero full-frame ARGB buffers):
//   1. Single-pass register-fused 1-step (single source scan, zero temp buf):
//      YUY2ToRGB24Matrix, UYVYToRGB24Matrix, I400ToRGB24Matrix, J400ToRGB24,
//      RGB24ToI400Matrix.
//   2. Zero-intermediate-buffer 1-step (single-pass 2-row register-fused on
//      ARM64 NEON and x86_64 AVX2 / AVX-VNNI; planar 1-step mirroring upstream
//      ARGBToNV12 / ARGBToI420 on other backends):
//      RGB24ToI420Matrix, RGB24ToNV12Matrix, RGB24ToNV21Matrix.
//   3. Single-pass zero-buffer 1-step on ARM64 NEON and x86_64 AVX2 / AVX-VNNI
//      (L1-strip 2-step fallback with stack scratch for width <= 4096 and heap
//      fallback above on other backends):
//      RGB24ToYUY2Matrix, RGB24ToUYVYMatrix.
//
// Function names, parameter order, and matrix constant pointers strictly match
// upstream libyuv conventions:
//   - YUV -> RGB24 *Matrix functions read directly from caller-supplied
//     `const struct YuvConstants*` (all upstream kYuv*/kYvu* tables or custom
//     YuvConstants, automatically matching upstream LIBYUV_UNLIMITED_DATA).
//   - RGB24 -> YUV *Matrix functions read directly from caller-supplied
//     `const struct ArgbConstants*` (kArgb* for RGB24 = B,G,R; kAbgr* for
//     RAW = R,G,B; or any custom 3-channel ArgbConstants with lane-3 == 0),
//     matching upstream ARGBTo*Matrix.
//   - Full-range NV12/NV21 conversions use *Matrix with kArgbJPEGConstants /
//     kAbgrJPEGConstants, matching upstream libyuv.
//   - Conversions already implemented natively in upstream libyuv
//     (NV12ToRGB24Matrix, NV21ToRGB24Matrix, I420ToRGB24Matrix*, RAWToRGB24,
//     RGB24ToRAW, RGB24ToI420, RGB24ToJ420, RGB24ToJ400) should be called
//     directly from libyuv.
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, 4-channel RGBA/BGRA constants,
//        width <= 0, width > INT_MAX / 4, height == 0, height == INT_MIN,
//        or src_stride == INT_MIN)
//    1 : out of memory (L1-strip 2-step heap fallback for width > 4096)
//
// Vertical flip convention:
//   Negative height vertically inverts the output image, matching libyuv.
// ============================================================================

#ifdef __cplusplus
#define LYE_YUV_CONSTANTS_PTR_ const struct libyuv::YuvConstants*
#define LYE_ARGB_CONSTANTS_PTR_ const struct libyuv::ArgbConstants*
extern "C" {
#else
#define LYE_YUV_CONSTANTS_PTR_ const struct YuvConstants*
#define LYE_ARGB_CONSTANTS_PTR_ const struct ArgbConstants*
#endif

// --- Forward conversions: YUV / I400 / J400 -> RGB24 (single-pass 1-step) ---

// Convert YUY2 to RGB24 with color space matrix (single-pass 1-step).
LYE_API
int lye_YUY2ToRGB24Matrix(const uint8_t* src_yuy2,
                          int src_stride_yuy2,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LYE_YUV_CONSTANTS_PTR_ yuvconstants,
                          int width,
                          int height);

// Convert UYVY to RGB24 with color space matrix (single-pass 1-step).
LYE_API
int lye_UYVYToRGB24Matrix(const uint8_t* src_uyvy,
                          int src_stride_uyvy,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LYE_YUV_CONSTANTS_PTR_ yuvconstants,
                          int width,
                          int height);

// Convert I400 (grey) to RGB24 with color space matrix (single-pass 1-step).
LYE_API
int lye_I400ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LYE_YUV_CONSTANTS_PTR_ yuvconstants,
                          int width,
                          int height);

// Convert J400 (jpeg full-range grey) to RGB24 (single-pass 1-step).
LYE_API
int lye_J400ToRGB24(const uint8_t* src_y,
                    int src_stride_y,
                    uint8_t* dst_rgb24,
                    int dst_stride_rgb24,
                    int width,
                    int height);

// --- Reverse conversions: RGB24 -> YUV / I400 ---

// Convert RGB24 to I420 with color space matrix (single-pass 2-row fused on
// ARM64 NEON & x86_64 AVX2/AVX-VNNI; zero-buffer planar 1-step elsewhere).
LYE_API
int lye_RGB24ToI420Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_u,
                          int dst_stride_u,
                          uint8_t* dst_v,
                          int dst_stride_v,
                          LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                          int width,
                          int height);

// Convert RGB24 to NV12 with color space matrix (single-pass 2-row fused on
// ARM64 NEON & x86_64 AVX2/AVX-VNNI; zero-buffer planar 1-step with direct UV
// interleave elsewhere).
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

// Convert RGB24 to NV21 with color space matrix (single-pass 2-row fused on
// ARM64 NEON & x86_64 AVX2/AVX-VNNI; zero-buffer planar 1-step with direct VU
// interleave elsewhere).
LYE_API
int lye_RGB24ToNV21Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_vu,
                          int dst_stride_vu,
                          LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                          int width,
                          int height);

// Convert RGB24 to YUY2 with color space matrix (single-pass zero-buffer
// 1-step on ARM64 NEON & x86_64 AVX2/AVX-VNNI; L1-strip 2-step fallback
// packing via libyuv::I422ToYUY2 elsewhere).
LYE_API
int lye_RGB24ToYUY2Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_yuy2,
                          int dst_stride_yuy2,
                          LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                          int width,
                          int height);

// Convert RGB24 to UYVY with color space matrix (single-pass zero-buffer
// 1-step on ARM64 NEON & x86_64 AVX2/AVX-VNNI; L1-strip 2-step fallback
// packing via libyuv::I422ToUYVY elsewhere).
LYE_API
int lye_RGB24ToUYVYMatrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_uyvy,
                          int dst_stride_uyvy,
                          LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                          int width,
                          int height);

// Convert RGB24 to I400 (single-plane Y) with color space matrix
// (single-pass 1-step).
LYE_API
int lye_RGB24ToI400Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                          int width,
                          int height);

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Header-only inline C++ wrapper (zero exported C++ ABI symbols).
// Mirrors libyuv's exact non-Matrix (BT.601 limited) and *Matrix signatures.
// ============================================================================
namespace libyuv_ext {

inline int YUY2ToRGB24Matrix(const uint8_t* src_yuy2,
                             int src_stride_yuy2,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width,
                             int height) {
  return ::lye_YUY2ToRGB24Matrix(src_yuy2, src_stride_yuy2, dst_rgb24,
                                 dst_stride_rgb24, yuvconstants, width, height);
}

inline int YUY2ToRGB24(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return YUY2ToRGB24Matrix(src_yuy2, src_stride_yuy2, dst_rgb24,
                           dst_stride_rgb24, &libyuv::kYuvI601Constants, width,
                           height);
}

inline int UYVYToRGB24Matrix(const uint8_t* src_uyvy,
                             int src_stride_uyvy,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width,
                             int height) {
  return ::lye_UYVYToRGB24Matrix(src_uyvy, src_stride_uyvy, dst_rgb24,
                                 dst_stride_rgb24, yuvconstants, width, height);
}

inline int UYVYToRGB24(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return UYVYToRGB24Matrix(src_uyvy, src_stride_uyvy, dst_rgb24,
                           dst_stride_rgb24, &libyuv::kYuvI601Constants, width,
                           height);
}

inline int I400ToRGB24Matrix(const uint8_t* src_y,
                             int src_stride_y,
                             uint8_t* dst_rgb24,
                             int dst_stride_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width,
                             int height) {
  return ::lye_I400ToRGB24Matrix(src_y, src_stride_y, dst_rgb24,
                                 dst_stride_rgb24, yuvconstants, width, height);
}

inline int I400ToRGB24(const uint8_t* src_y,
                       int src_stride_y,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  return I400ToRGB24Matrix(src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
                           &libyuv::kYuvI601Constants, width, height);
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

inline int RGB24ToI420Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_u,
                             int dst_stride_u,
                             uint8_t* dst_v,
                             int dst_stride_v,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width,
                             int height) {
  return ::lye_RGB24ToI420Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                 dst_stride_y, dst_u, dst_stride_u, dst_v,
                                 dst_stride_v, argbconstants, width, height);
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
#endif  // LYE_INLINE_RGB24TONV12_DEFINED_

inline int RGB24ToNV21Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_vu,
                             int dst_stride_vu,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width,
                             int height) {
  return ::lye_RGB24ToNV21Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                 dst_stride_y, dst_vu, dst_stride_vu,
                                 argbconstants, width, height);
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
                           dst_vu, dst_stride_vu, &libyuv::kArgbI601Constants,
                           width, height);
}

inline int RGB24ToYUY2Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_yuy2,
                             int dst_stride_yuy2,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width,
                             int height) {
  return ::lye_RGB24ToYUY2Matrix(src_rgb24, src_stride_rgb24, dst_yuy2,
                                 dst_stride_yuy2, argbconstants, width, height);
}

inline int RGB24ToYUY2(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_yuy2,
                       int dst_stride_yuy2,
                       int width,
                       int height) {
  return RGB24ToYUY2Matrix(src_rgb24, src_stride_rgb24, dst_yuy2,
                           dst_stride_yuy2, &libyuv::kArgbI601Constants, width,
                           height);
}

inline int RGB24ToUYVYMatrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_uyvy,
                             int dst_stride_uyvy,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width,
                             int height) {
  return ::lye_RGB24ToUYVYMatrix(src_rgb24, src_stride_rgb24, dst_uyvy,
                                 dst_stride_uyvy, argbconstants, width, height);
}

inline int RGB24ToUYVY(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_uyvy,
                       int dst_stride_uyvy,
                       int width,
                       int height) {
  return RGB24ToUYVYMatrix(src_rgb24, src_stride_rgb24, dst_uyvy,
                           dst_stride_uyvy, &libyuv::kArgbI601Constants, width,
                           height);
}

inline int RGB24ToI400Matrix(const uint8_t* src_rgb24,
                             int src_stride_rgb24,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width,
                             int height) {
  return ::lye_RGB24ToI400Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                 dst_stride_y, argbconstants, width, height);
}

inline int RGB24ToI400(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       int width,
                       int height) {
  return RGB24ToI400Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           &libyuv::kArgbI601Constants, width, height);
}

inline int RGB24ToJ400(const uint8_t* src_rgb24,
                       int src_stride_rgb24,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       int width,
                       int height) {
  return RGB24ToI400Matrix(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                           &libyuv::kArgbJPEGConstants, width, height);
}

inline int RAWToI400(const uint8_t* src_raw,
                     int src_stride_raw,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     int width,
                     int height) {
  return RGB24ToI400Matrix(src_raw, src_stride_raw, dst_y, dst_stride_y,
                           &libyuv::kAbgrI601Constants, width, height);
}

inline int RAWToJ400(const uint8_t* src_raw,
                     int src_stride_raw,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     int width,
                     int height) {
  return RGB24ToI400Matrix(src_raw, src_stride_raw, dst_y, dst_stride_y,
                           &libyuv::kAbgrJPEGConstants, width, height);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#undef LYE_YUV_CONSTANTS_PTR_
#undef LYE_ARGB_CONSTANTS_PTR_

#endif  // LIBYUV_EXT_CONVERT_RGB24_H_
