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
// Function names, parameter order, color space matrix conventions, and
// vertical-flip rules strictly match upstream libyuv (docs/formats.md):
//   - I400 = limited-range luma [16, 235]; J400 = full-range luma [0, 255].
//   - UYVYToI400 / YUY2ToI400 extract the packed 4:2:2 Y channel verbatim
//     (same-range pass-through, matching upstream UYVYToY / I420ToI400).
//   - I400ToJ400Matrix / UYVYToJ400Matrix / YUY2ToJ400Matrix apply upstream
//     YuvConstants* (yg, yb) in a single pass (bit-exact with upstream
//     I400ToARGB / YPixel): pass kYuvI601/H709/2020 for limited->full
//     [16,235]->[0,255] expansion (aligning on-board inference with video
//     decoder/FFmpeg full-range pipelines), or kYuvJPEG/F709/V2020 for a
//     zero-multiply full-range pass-through. I400ToJ400Matrix also covers
//     I420 / NV12 / NV21 -> J400 directly on the Y plane and supports in-place
//     operation (src_y == dst_y && src_stride_y == dst_stride_y, height > 0).
//   - J400ToI400Matrix / UYVYToI400Matrix / YUY2ToI400Matrix apply upstream
//     ArgbConstants* (s = kRGBToY[0]+kRGBToY[1]+kRGBToY[2], ay = kAddY[0]) in
//     a single pass (bit-exact with RGB24ToI400Matrix on neutral grey): pass
//     kArgbI601/H709/U2020 for full->limited [0,255]->[16,235] compression, or
//     kArgbJPEG/F709/V2020 for full-range pass-through. J400ToI400Matrix also
//     covers J420 / full-range NV12 / NV21 -> I400 and supports in-place use.
//   - Conversions already provided as 1-step paths in upstream libyuv
//     (I420ToI400, J420ToJ400, NV12/NV21 -> same-range gray via CopyPlane)
//     should be called directly from libyuv.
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

// Extract UYVY (packed 4:2:2, U0 Y0 V0 Y1) luma verbatim into single-plane Y
// in a single pass with zero intermediate buffer (preserves source range).
LYE_API
int lye_UYVYToI400(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   int width,
                   int height);

// Extract YUY2 / YUYV (packed 4:2:2, Y0 U0 Y1 V0) luma verbatim into
// single-plane Y in a single pass with zero intermediate buffer.
LYE_API
int lye_YUY2ToI400(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   int width,
                   int height);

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

// Convert full-range UYVY (packed 4:2:2, Y in [0, 255]) to I400 using upstream
// ArgbConstants* in a single pass with zero intermediate buffer (1-step).
// Pass kArgbI601/H709/U2020 for [0,255]->[16,235]; pass kArgbJPEG/F709/V2020
// for verbatim Y pass-through.
LYE_API
int lye_UYVYToI400Matrix(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                         int width,
                         int height);

// Convert full-range YUY2 (packed 4:2:2, Y in [0, 255]) to I400 using upstream
// ArgbConstants* in a single pass with zero intermediate buffer (1-step).
// Pass kArgbI601/H709/U2020 for [0,255]->[16,235]; pass kArgbJPEG/F709/V2020
// for verbatim Y pass-through.
LYE_API
int lye_YUY2ToI400Matrix(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         LYE_ARGB_CONSTANTS_PTR_ argbconstants,
                         int width,
                         int height);

#ifdef __cplusplus
}  // extern "C"

// ============================================================================
// Header-only inline C++ wrapper (zero exported C++ ABI symbols).
// ============================================================================
namespace libyuv_ext {

inline int UYVYToI400(const uint8_t* src_uyvy,
                      int src_stride_uyvy,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      int width,
                      int height) {
  return ::lye_UYVYToI400(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y, width,
                          height);
}

inline int YUY2ToI400(const uint8_t* src_yuy2,
                      int src_stride_yuy2,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      int width,
                      int height) {
  return ::lye_YUY2ToI400(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y, width,
                          height);
}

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

inline int I400ToJ400(const uint8_t* src_y,
                      int src_stride_y,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      int width,
                      int height) {
  return I400ToJ400Matrix(src_y, src_stride_y, dst_y, dst_stride_y,
                          &libyuv::kYuvI601Constants, width, height);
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

inline int UYVYToJ400(const uint8_t* src_uyvy,
                      int src_stride_uyvy,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      int width,
                      int height) {
  return UYVYToJ400Matrix(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                          &libyuv::kYuvI601Constants, width, height);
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

inline int YUY2ToJ400(const uint8_t* src_yuy2,
                      int src_stride_yuy2,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      int width,
                      int height) {
  return YUY2ToJ400Matrix(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y,
                          &libyuv::kYuvI601Constants, width, height);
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

inline int J400ToI400(const uint8_t* src_y,
                      int src_stride_y,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      int width,
                      int height) {
  return J400ToI400Matrix(src_y, src_stride_y, dst_y, dst_stride_y,
                          &libyuv::kArgbI601Constants, width, height);
}

inline int UYVYToI400Matrix(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width,
                            int height) {
  return ::lye_UYVYToI400Matrix(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                                argbconstants, width, height);
}

inline int YUY2ToI400Matrix(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width,
                            int height) {
  return ::lye_YUY2ToI400Matrix(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y,
                                argbconstants, width, height);
}

}  // namespace libyuv_ext
#endif  // __cplusplus

#undef LYE_YUV_CONSTANTS_PTR_
#undef LYE_ARGB_CONSTANTS_PTR_

#endif  // LIBYUV_EXT_CONVERT_I400_H_
