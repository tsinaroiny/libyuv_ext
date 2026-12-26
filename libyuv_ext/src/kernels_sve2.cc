#include "kernels_sve.h"

#if defined(LYE_ENABLE_SVE2)

namespace libyuv_ext {
namespace internal {

void YUY2ToRGB24Row_SVE2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  YUY2ToRGB24Row_SVE_SC(src_yuy2, dst_rgb24, yuvconstants, width);
}

void UYVYToRGB24Row_SVE2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  UYVYToRGB24Row_SVE_SC(src_uyvy, dst_rgb24, yuvconstants, width);
}

void I400ToRGB24Row_SVE2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  I400ToRGB24Row_SVE_SC(src_y, dst_rgb24, yuvconstants, width);
}

void J400ToRGB24Row_SVE2(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  J400ToRGB24Row_SVE_SC(src_y, dst_rgb24, width);
}

void RGBToYRow_SVE2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  RGBToYRow_SVE_SC(src_rgb, dst_y, argbconstants, width);
}

void RGBToNV12UVRow_SVE2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  RGBToNV12UVRow_SVE_SC(src_rgb, src_stride_rgb, dst_uv, argbconstants, width);
}

void RGBToUVRow_SVE2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  RGBToUVRow_SVE_SC(src_rgb, src_stride_rgb, dst_u, dst_v, argbconstants,
                    width);
}

void UYVYToYRow_SVE2(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  UYVYToYRow_SVE_SC(src_uyvy, dst_y, width);
}

void YUY2ToYRow_SVE2(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  YUY2ToYRow_SVE_SC(src_yuy2, dst_y, width);
}

void I400ToJ400Row_SVE2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  I400ToJ400Row_SVE_SC(src_y, dst_y, yuvconstants, width);
}

void UYVYToJ400Row_SVE2(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  UYVYToJ400Row_SVE_SC(src_uyvy, dst_y, yuvconstants, width);
}

void YUY2ToJ400Row_SVE2(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  YUY2ToJ400Row_SVE_SC(src_yuy2, dst_y, yuvconstants, width);
}

void J400ToI400Row_SVE2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  J400ToI400Row_SVE_SC(src_y, dst_y, argbconstants, width);
}

void UYVYToI400MatrixRow_SVE2(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  UYVYToI400MatrixRow_SVE_SC(src_uyvy, dst_y, argbconstants, width);
}

void YUY2ToI400MatrixRow_SVE2(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  YUY2ToI400MatrixRow_SVE_SC(src_yuy2, dst_y, argbconstants, width);
}

void UYVYToNVUVRow_SVE2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  UYVYToNVUVRow_SVE_SC(src_uyvy, src_stride_uyvy, dst_uv, width);
}

void UYVYToNV12Row_SVE2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  UYVYToNV12Row_SVE_SC(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y, dst_uv,
                       width);
}

void YUY2ToNVUVRow_SVE2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width) {
  YUY2ToNVUVRow_SVE_SC(src_yuy2, src_stride_yuy2, dst_uv, width);
}

void YUY2ToNV12Row_SVE2(const uint8_t* src_yuy2,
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

#endif  // defined(LYE_ENABLE_SVE2)
