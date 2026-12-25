#ifndef LIBYUV_EXT_SRC_KERNELS_H_
#define LIBYUV_EXT_SRC_KERNELS_H_

#include <stdint.h>

#include "color_constants.h"

namespace libyuv_ext {
namespace internal {

// --- Scalar C reference row kernels (bit-exact with ARM NEON arithmetic) ---

void YUY2ToBGRRow_C(const uint8_t* src_yuy2,
                    uint8_t* dst_bgr,
                    const ExtYuvConstants* yuvconstants,
                    int width);

void UYVYToBGRRow_C(const uint8_t* src_uyvy,
                    uint8_t* dst_bgr,
                    const ExtYuvConstants* yuvconstants,
                    int width);

void I400ToBGRRow_C(const uint8_t* src_y,
                    uint8_t* dst_bgr,
                    const ExtYuvConstants* yuvconstants,
                    int width);

void J400ToBGRRow_C(const uint8_t* src_gray, uint8_t* dst_bgr, int width);

void BGRToYRow_C(const uint8_t* src_bgr,
                 uint8_t* dst_y,
                 const ExtBgrYConstants* yconstants,
                 int width);

// --- ARM64 / ARM32 NEON 1-step st3 / vst3.8 / ld3 row kernels ---
#if !defined(LIBYUV_DISABLE_NEON) && \
    (defined(__aarch64__) || defined(__ARM_NEON__) || defined(__ARM_NEON))
#define LYE_HAS_NEON_KERNELS 1

void YUY2ToBGRRow_NEON(const uint8_t* src_yuy2,
                       uint8_t* dst_bgr,
                       const ExtYuvConstants* yuvconstants,
                       int width);
void YUY2ToBGRRow_Any_NEON(const uint8_t* src_yuy2,
                           uint8_t* dst_bgr,
                           const ExtYuvConstants* yuvconstants,
                           int width);

void UYVYToBGRRow_NEON(const uint8_t* src_uyvy,
                       uint8_t* dst_bgr,
                       const ExtYuvConstants* yuvconstants,
                       int width);
void UYVYToBGRRow_Any_NEON(const uint8_t* src_uyvy,
                           uint8_t* dst_bgr,
                           const ExtYuvConstants* yuvconstants,
                           int width);

void I400ToBGRRow_NEON(const uint8_t* src_y,
                       uint8_t* dst_bgr,
                       const ExtYuvConstants* yuvconstants,
                       int width);
void I400ToBGRRow_Any_NEON(const uint8_t* src_y,
                           uint8_t* dst_bgr,
                           const ExtYuvConstants* yuvconstants,
                           int width);

void J400ToBGRRow_NEON(const uint8_t* src_gray, uint8_t* dst_bgr, int width);
void J400ToBGRRow_Any_NEON(const uint8_t* src_gray,
                           uint8_t* dst_bgr,
                           int width);

void BGRToYRow_NEON(const uint8_t* src_bgr,
                    uint8_t* dst_y,
                    const ExtBgrYConstants* yconstants,
                    int width);
void BGRToYRow_Any_NEON(const uint8_t* src_bgr,
                        uint8_t* dst_y,
                        const ExtBgrYConstants* yconstants,
                        int width);
#endif

// --- Tier 3: Zero-malloc L1/L2 strip pipelines over upstream public APIs ---

int StripYUY2ToBGR(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_bgr,
                   int dst_stride_bgr,
                   const struct libyuv::YuvConstants* yuvconstants,
                   int width,
                   int height);

int StripUYVYToBGR(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_bgr,
                   int dst_stride_bgr,
                   const struct libyuv::YuvConstants* yuvconstants,
                   int width,
                   int height);

int StripI400ToBGR(const uint8_t* src_y,
                   int src_stride_y,
                   uint8_t* dst_bgr,
                   int dst_stride_bgr,
                   const struct libyuv::YuvConstants* yuvconstants,
                   int width,
                   int height);

int StripJ400ToBGR(const uint8_t* src_gray,
                   int src_stride_gray,
                   uint8_t* dst_bgr,
                   int dst_stride_bgr,
                   int width,
                   int height);

int StripBGRToI420(const uint8_t* src_bgr,
                   int src_stride_bgr,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_u,
                   int dst_stride_u,
                   uint8_t* dst_v,
                   int dst_stride_v,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height);

int StripBGRToNV(const uint8_t* src_bgr,
                 int src_stride_bgr,
                 uint8_t* dst_y,
                 int dst_stride_y,
                 uint8_t* dst_uv,
                 int dst_stride_uv,
                 const struct libyuv::ArgbConstants* argbconstants,
                 int width,
                 int height,
                 bool is_nv21);

int StripBGRToYUY2(const uint8_t* src_bgr,
                   int src_stride_bgr,
                   uint8_t* dst_yuy2,
                   int dst_stride_yuy2,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height);

int StripBGRToUYVY(const uint8_t* src_bgr,
                   int src_stride_bgr,
                   uint8_t* dst_uyvy,
                   int dst_stride_uyvy,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height);

int StripBGRToI400(const uint8_t* src_bgr,
                   int src_stride_bgr,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height);

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LIBYUV_EXT_SRC_KERNELS_H_
