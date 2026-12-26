#ifndef LIBYUV_EXT_CONVERT_I400_H_
#define LIBYUV_EXT_CONVERT_I400_H_

#include <stdint.h>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv_ext/export.h"

// ============================================================================
// Binary-stable C ABI for single-plane grayscale (I400 limited [16,235] and
// J400 full [0,255]) single-pass register-fused 1-step conversions (zero
// intermediate buffer).
//
// Strict naming contract:
//   - Every API involving color-space / quantization-range mapping carries the
//     explicit *Matrix suffix and requires caller-supplied upstream
//     `const struct YuvConstants*` or `const struct ArgbConstants*` (no
//     implicit BT.601 limited shortcuts).
//   - Same-range luma extraction without range mapping is already provided as
//     single-pass SIMD in upstream libyuv (`libyuv::UYVYToY`,
//     `libyuv::YUY2ToY`, `libyuv::I420ToI400`, `libyuv::CopyPlane`).
//
// Function semantics (aligned with upstream libyuv/docs/formats.md):
//   - I400ToJ400Matrix / UYVYToJ400Matrix / YUY2ToJ400Matrix apply upstream
//     YuvConstants* (yg, yb) in a single pass (bit-exact with upstream
//     I400ToARGBMatrix / YPixel): pass kYuvI601/H709/2020 for limited->full
//     [16,235]->[0,255] expansion (aligning on-board inference with video
//     decoder/FFmpeg full-range pipelines), or kYuvJPEG/F709/V2020 for a
//     zero-multiply full-range pass-through. I400ToJ400Matrix also covers
//     I420 / NV12 / NV21 -> J400 directly on the Y plane and supports in-place
//     operation (src_y == dst_y && src_stride_y == dst_stride_y && height > 0).
//   - J400ToI400Matrix / J400ToI420Matrix apply upstream ArgbConstants*
//     (s = kRGBToY[0]+kRGBToY[1]+kRGBToY[2], ay = kAddY[0]) in a single pass
//     (bit-exact with RGB24ToI400Matrix on neutral grey): pass
//     kArgbI601/H709/U2020 for full->limited [0,255]->[16,235] compression, or
//     kArgbJPEG/F709/V2020 for full-range pass-through. J400ToI400Matrix
//     supports in-place operation when height > 0; J400ToI420Matrix also fills
//     neutral U=V=128 planes and supports dst_y == NULL.
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, 4-channel RGBA/BGRA constants,
//        width <= 0, width > INT_MAX / 4, height == 0, height == INT_MIN,
//        or src_stride == INT_MIN)
// ============================================================================

#ifdef __cplusplus
#define LYE_YUV_CONSTANTS_PTR_ const struct libyuv::YuvConstants*
#define LYE_ARGB_CONSTANTS_PTR_ const struct libyuv::ArgbConstants*
extern "C" {
#else
#define LYE_YUV_CONSTANTS_PTR_ const struct YuvConstants*
#define LYE_ARGB_CONSTANTS_PTR_ const struct ArgbConstants*
#endif

// Convert single-plane Y (I400, or Y plane of I420/NV12/NV21) to full-range
// J400 [0, 255] using upstream YuvConstants* in a single pass (1-step).
LYE_API
int lye_I400ToJ400Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         LYE_YUV_CONSTANTS_PTR_ yuvconstants,
                         int width,
                         int height);

// Convert UYVY (packed 4:2:2) to full-range J400 [0, 255] using upstream
// YuvConstants* in a single pass with zero intermediate buffer (1-step).
LYE_API
int lye_UYVYToJ400Matrix(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         LYE_YUV_CONSTANTS_PTR_ yuvconstants,
                         int width,
                         int height);

// Convert YUY2 (packed 4:2:2) to full-range J400 [0, 255] using upstream
// YuvConstants* in a single pass with zero intermediate buffer (1-step).
LYE_API
int lye_YUY2ToJ400Matrix(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         LYE_YUV_CONSTANTS_PTR_ yuvconstants,
                         int width,
                         int height);

// Convert full-range J400 [0, 255] (or Y plane of J420/full NV12/NV21) to
// I400 using upstream ArgbConstants* in a single pass (1-step).
LYE_API
int lye_J400ToI400Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                         int width,
                         int height);

// Convert full-range J400 [0, 255] to I420 using upstream ArgbConstants* in a
// single pass (1-step): scales Y (kArgbI601/H709/U2020 -> limited [16, 235];
// kArgbJPEG/F709/V2020 -> full [0, 255]) and fills neutral U=128, V=128.
// If dst_y is NULL, skips writing the Y plane (matches libyuv::I400ToI420).
LYE_API
int lye_J400ToI420Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_u,
                         int dst_stride_u,
                         uint8_t* dst_v,
                         int dst_stride_v,
                         LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                         int width,
                         int height);

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Header-only inline C++ wrapper (1:1 with C ABI; zero exported C++ symbols).
// ============================================================================
namespace libyuv_ext {

inline int I400ToJ400Matrix(const uint8_t* src_y,
                            int src_stride_y,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width,
                            int height) {
  return ::lye_I400ToJ400Matrix(src_y, src_stride_y, dst_y, dst_stride_y,
                                yuvconstants, width, height);
}

inline int UYVYToJ400Matrix(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width,
                            int height) {
  return ::lye_UYVYToJ400Matrix(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                                yuvconstants, width, height);
}

inline int YUY2ToJ400Matrix(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width,
                            int height) {
  return ::lye_YUY2ToJ400Matrix(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y,
                                yuvconstants, width, height);
}

inline int J400ToI400Matrix(const uint8_t* src_y,
                            int src_stride_y,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width,
                            int height) {
  return ::lye_J400ToI400Matrix(src_y, src_stride_y, dst_y, dst_stride_y,
                                argbconstants, width, height);
}

inline int J400ToI420Matrix(const uint8_t* src_y,
                            int src_stride_y,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_u,
                            int dst_stride_u,
                            uint8_t* dst_v,
                            int dst_stride_v,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width,
                            int height) {
  return ::lye_J400ToI420Matrix(src_y, src_stride_y, dst_y, dst_stride_y, dst_u,
                                dst_stride_u, dst_v, dst_stride_v,
                                argbconstants, width, height);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#undef LYE_YUV_CONSTANTS_PTR_
#undef LYE_ARGB_CONSTANTS_PTR_

#endif  // LIBYUV_EXT_CONVERT_I400_H_
