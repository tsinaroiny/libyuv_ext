#define LYE_COMPILING_SME 1
#include "kernels_sve.h"

#if defined(LYE_ENABLE_SME)

namespace libyuv_ext {
namespace internal {

// ARMv9 SME (Streaming SVE) row kernels: enter streaming mode via
// __arm_locally_streaming and run the streaming-compatible kernels in
// kernels_sve.h at the wider Streaming Vector Length (SVL), matching upstream
// libyuv's source/row_sme.cc architecture.

__arm_locally_streaming void YUY2ToRGB24Row_SME(
    const uint8_t* src_yuy2,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  YUY2ToRGB24Row_SVE_SC(src_yuy2, dst_rgb24, yuvconstants, width);
}

__arm_locally_streaming void UYVYToRGB24Row_SME(
    const uint8_t* src_uyvy,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  UYVYToRGB24Row_SVE_SC(src_uyvy, dst_rgb24, yuvconstants, width);
}

__arm_locally_streaming void I400ToRGB24Row_SME(
    const uint8_t* src_y,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  I400ToRGB24Row_SVE_SC(src_y, dst_rgb24, yuvconstants, width);
}

__arm_locally_streaming void J400ToRGB24Row_SME(const uint8_t* src_y,
                                                uint8_t* dst_rgb24,
                                                int width) {
  J400ToRGB24Row_SVE_SC(src_y, dst_rgb24, width);
}

__arm_locally_streaming void RGBToYRow_SME(
    const uint8_t* src_rgb,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  RGBToYRow_SVE_SC(src_rgb, dst_y, argbconstants, width);
}

__arm_locally_streaming void RGBToNV12UVRow_SME(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  RGBToNV12UVRow_SVE_SC(src_rgb, src_stride_rgb, dst_uv, argbconstants, width);
}

__arm_locally_streaming void RGBToUVRow_SME(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_u,
    uint8_t* dst_v,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  RGBToUVRow_SVE_SC(src_rgb, src_stride_rgb, dst_u, dst_v, argbconstants,
                    width);
}

__arm_locally_streaming void UYVYToYRow_SME(const uint8_t* src_uyvy,
                                            uint8_t* dst_y,
                                            int width) {
  UYVYToYRow_SVE_SC(src_uyvy, dst_y, width);
}

__arm_locally_streaming void YUY2ToYRow_SME(const uint8_t* src_yuy2,
                                            uint8_t* dst_y,
                                            int width) {
  YUY2ToYRow_SVE_SC(src_yuy2, dst_y, width);
}

__arm_locally_streaming void I400ToJ400Row_SME(
    const uint8_t* src_y,
    uint8_t* dst_y,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  I400ToJ400Row_SVE_SC(src_y, dst_y, yuvconstants, width);
}

__arm_locally_streaming void UYVYToJ400Row_SME(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  UYVYToJ400Row_SVE_SC(src_uyvy, dst_y, yuvconstants, width);
}

__arm_locally_streaming void YUY2ToJ400Row_SME(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  YUY2ToJ400Row_SVE_SC(src_yuy2, dst_y, yuvconstants, width);
}

__arm_locally_streaming void J400ToI400Row_SME(
    const uint8_t* src_y,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  J400ToI400Row_SVE_SC(src_y, dst_y, argbconstants, width);
}

__arm_locally_streaming void UYVYToI400MatrixRow_SME(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  UYVYToI400MatrixRow_SVE_SC(src_uyvy, dst_y, argbconstants, width);
}

__arm_locally_streaming void YUY2ToI400MatrixRow_SME(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  YUY2ToI400MatrixRow_SVE_SC(src_yuy2, dst_y, argbconstants, width);
}

__arm_locally_streaming void UYVYToNVUVRow_SME(const uint8_t* src_uyvy,
                                               int src_stride_uyvy,
                                               uint8_t* dst_uv,
                                               int width) {
  UYVYToNVUVRow_SVE_SC(src_uyvy, src_stride_uyvy, dst_uv, width);
}

__arm_locally_streaming void UYVYToNV12Row_SME(const uint8_t* src_uyvy,
                                               int src_stride_uyvy,
                                               uint8_t* dst_y,
                                               int dst_stride_y,
                                               uint8_t* dst_uv,
                                               int width) {
  UYVYToNV12Row_SVE_SC(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y, dst_uv,
                       width);
}

__arm_locally_streaming void YUY2ToNVUVRow_SME(const uint8_t* src_yuy2,
                                               int src_stride_yuy2,
                                               uint8_t* dst_uv,
                                               int width) {
  YUY2ToNVUVRow_SVE_SC(src_yuy2, src_stride_yuy2, dst_uv, width);
}

__arm_locally_streaming void YUY2ToNV12Row_SME(const uint8_t* src_yuy2,
                                               int src_stride_yuy2,
                                               uint8_t* dst_y,
                                               int dst_stride_y,
                                               uint8_t* dst_uv,
                                               int width) {
  YUY2ToNV12Row_SVE_SC(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y, dst_uv,
                       width);
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_SME)
