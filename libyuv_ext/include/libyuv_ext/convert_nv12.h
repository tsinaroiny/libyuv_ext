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
//   - RGB24ToNV12Matrix mirrors upstream ARGBToNV12Matrix: channel order
//     (RGB24 = B,G,R vs RAW = R,G,B) and color range (limited vs full/JPEG)
//     are determined solely by `const struct ArgbConstants*` (kArgb* for
//     RGB24, kAbgr* for RAW, e.g. &kArgbJPEGConstants / &kAbgrJPEGConstants
//     for full-range NV12).
//   - I400ToNV12 mirrors upstream I400ToNV21: copies Y verbatim and sets UV
//     to 128 (preserves quantization range for same-range I400/J400 -> NV12,
//     matching upstream `#define J400ToJ420 I400ToI420`).
//   - J400ToNV12Matrix converts full-range J400 [0, 255] to NV12 using
//     upstream ArgbConstants* (kArgbI601/H709/U2020 compresses Y to limited
//     [16, 235]; kArgbJPEG/F709/V2020 passes Y verbatim) and fills neutral
//     UV = 128 (bit-identical for NV21). Supports dst_y == NULL.
//   - UYVYToNV12 and YUY2ToNV12 use single-pass 2-row register-fused kernels
//     (load each packed 4:2:2 source row once and directly emit Y0, Y1, and
//     avg(UV0, UV1) with zero intermediate buffer or heap allocation).
//   - RGB24ToNV12Matrix is a zero-intermediate-buffer 1-step path (single-pass
//     2-row register-fused on ARM64 NEON / x86_64 AVX2 / AVX-VNNI; planar
//     1-step with direct UV interleave on all other backends).
//   - Conversions already implemented as 1-step paths in upstream libyuv
//     (NV12Copy, NV12ToNV21 / NV21ToNV12, I420ToNV12) should be called directly
//     from libyuv.
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, 4-channel RGBA/BGRA constants,
//        width <= 0, width > INT_MAX / 4, height == 0, height == INT_MIN,
//        or src_stride == INT_MIN)
// ============================================================================

#ifdef __cplusplus
#define LYE_ARGB_CONSTANTS_PTR_ const struct libyuv::ArgbConstants*
extern "C" {
#else
#define LYE_ARGB_CONSTANTS_PTR_ const struct ArgbConstants*
#endif

// Convert UYVY (packed 4:2:2, U0 Y0 V0 Y1) to NV12 via a single-pass 2-row
// register-fused kernel with zero intermediate buffer or heap allocation.
LYE_API
int lye_UYVYToNV12(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert YUY2 (packed 4:2:2, Y0 U0 Y1 V0) to NV12 via a single-pass 2-row
// register-fused kernel with zero intermediate buffer or heap allocation.
LYE_API
int lye_YUY2ToNV12(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height);

// Convert I400 (grey) to NV12 (copies Y verbatim, sets UV to 128).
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

// Convert full-range J400 [0, 255] to NV12 with color space matrix in a single
// pass (1-step): scales Y via ArgbConstants* (kArgbI601/H709/U2020 -> limited
// [16, 235]; kArgbJPEG/F709/V2020 -> full [0, 255]) and fills neutral UV=128.
// If dst_y is NULL, skips writing the Y plane (matches lye_I400ToNV12).
LYE_API
int lye_J400ToNV12Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int dst_stride_uv,
                         LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                         int width,
                         int height);

// Convert packed 24-bit RGB (RGB24 with kArgb* or RAW with kAbgr*) to NV12
// with color space matrix (single-pass 2-row fused on ARM64 NEON & x86_64
// AVX2/AVX-VNNI; zero-intermediate-buffer planar 1-step with direct UV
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

inline int J400ToNV12Matrix(const uint8_t* src_y,
                            int src_stride_y,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int dst_stride_uv,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width,
                            int height) {
  return ::lye_J400ToNV12Matrix(src_y, src_stride_y, dst_y, dst_stride_y,
                                dst_uv, dst_stride_uv, argbconstants, width,
                                height);
}

inline int J400ToNV12(const uint8_t* src_y,
                      int src_stride_y,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  return J400ToNV12Matrix(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                          dst_stride_uv, &libyuv::kArgbI601Constants, width,
                          height);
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

// Convenience BT.601 limited-range RAW (R,G,B) -> NV12 wrapper (unambiguously
// binds kAbgrI601Constants; for other color spaces or full-range NV12, call
// RGB24ToNV12Matrix with the corresponding kAbgr*Constants).
inline int RAWToNV12(const uint8_t* src_raw,
                     int src_stride_raw,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int dst_stride_uv,
                     int width,
                     int height) {
  return RGB24ToNV12Matrix(src_raw, src_stride_raw, dst_y, dst_stride_y, dst_uv,
                           dst_stride_uv, &libyuv::kAbgrI601Constants, width,
                           height);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#undef LYE_ARGB_CONSTANTS_PTR_

#endif  // LIBYUV_EXT_CONVERT_NV12_H_
