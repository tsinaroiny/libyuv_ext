#ifndef LIBYUV_EXT_CONVERT_I400_H_
#define LIBYUV_EXT_CONVERT_I400_H_

#include <stdint.h>

#include "libyuv_ext/export.h"

// ============================================================================
// Binary-stable C ABI for packed 4:2:2 -> I400 (single-plane Y / grey)
// single-pass register-level 1-step conversions (zero intermediate buffer).
//
// Function names, parameter order, and vertical-flip conventions strictly
// match upstream libyuv:
//   - UYVYToI400 / YUY2ToI400 extract the luma (Y) channel verbatim in a
//     single pass over source bytes (no intermediate YUV420/ARGB buffer),
//     matching the Y plane produced by upstream UYVYToI420 / YUY2ToI420.
//   - Conversions already provided as 1-step paths in upstream libyuv
//     (I420ToI400, RGB24ToJ400, RAWToJ400, and NV12/NV21 -> GRAY via
//     libyuv::CopyPlane(src_y, ...)) should be called directly from libyuv.
//
// Return codes (matching libyuv convention):
//    0 : success
//   -1 : invalid argument (null pointer, width <= 0, width > INT_MAX / 4,
//        height == 0, height == INT_MIN, or src_stride == INT_MIN)
// ============================================================================

#ifdef __cplusplus
extern "C" {
#endif

// Convert UYVY (packed 4:2:2, U0 Y0 V0 Y1) to I400 (single-plane Y) in a
// single pass with zero intermediate buffer.
LYE_API
int lye_UYVYToI400(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   int width,
                   int height);

// Convert YUY2 / YUYV (packed 4:2:2, Y0 U0 Y1 V0) to I400 (single-plane Y) in
// a single pass with zero intermediate buffer.
LYE_API
int lye_YUY2ToI400(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_y,
                   int dst_stride_y,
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

}  // namespace libyuv_ext
#endif  // __cplusplus

#endif  // LIBYUV_EXT_CONVERT_I400_H_
