#include "kernels.h"

#include <stdint.h>

namespace libyuv_ext {
namespace internal {

namespace {

inline uint8_t ClampUint8(int32_t value) {
  if (value < 0) {
    return 0;
  }
  if (value > 255) {
    return 255;
  }
  return static_cast<uint8_t>(value);
}

// Reference 2.14 fixed-point YUV -> RGB24 (bgr in memory) conversion reading
// directly from upstream libyuv::YuvConstants (bit-exact with libyuv's
// YuvPixel across both LIBYUV_UNLIMITED_DATA ON/OFF and custom matrices).
inline void YuvPixelToRGB24(uint8_t y_sample,
                            uint8_t u_sample,
                            uint8_t v_sample,
                            uint8_t* dst_rgb24,
                            const struct libyuv::YuvConstants* yuvconstants) {
  const uint32_t y32 = static_cast<uint32_t>(y_sample) * 0x0101u;
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  const int32_t ub = yuvconstants->kUVCoeff[0];
  const int32_t vr = yuvconstants->kUVCoeff[1];
  const int32_t ug = yuvconstants->kUVCoeff[2];
  const int32_t vg = yuvconstants->kUVCoeff[3];
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t bb = yuvconstants->kRGBCoeffBias[1];
  const int32_t bg = yuvconstants->kRGBCoeffBias[2];
  const int32_t br = yuvconstants->kRGBCoeffBias[3];

  const int32_t y1 = static_cast<int32_t>((y32 * yg) >> 16);
  const int32_t b16 = y1 + static_cast<int32_t>(u_sample) * ub - bb;
  const int32_t g16 = y1 + bg -
                      (static_cast<int32_t>(u_sample) * ug +
                       static_cast<int32_t>(v_sample) * vg);
  const int32_t r16 = y1 + static_cast<int32_t>(v_sample) * vr - br;
#else
  const int32_t ub = yuvconstants->kUVToB[0];
  const int32_t ug = yuvconstants->kUVToG[0];
  const int32_t vg = yuvconstants->kUVToG[1];
  const int32_t vr = yuvconstants->kUVToR[1];
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kYToRgb[0]);
  const int32_t yb = yuvconstants->kYBiasToRgb[0];

  const int32_t y1 = static_cast<int32_t>((y32 * yg) >> 16) + yb;
  const int32_t ui = static_cast<int8_t>(u_sample - 0x80u);
  const int32_t vi = static_cast<int8_t>(v_sample - 0x80u);
  const int32_t b16 = y1 + ui * ub;
  const int32_t g16 = y1 - (ui * ug + vi * vg);
  const int32_t r16 = y1 + vi * vr;
#endif

  dst_rgb24[0] = ClampUint8(b16 >> 6);
  dst_rgb24[1] = ClampUint8(g16 >> 6);
  dst_rgb24[2] = ClampUint8(r16 >> 6);
}

inline uint8_t YPixelToJ400(uint8_t y_sample,
                            const struct libyuv::YuvConstants* yuvconstants) {
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
#else
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kYToRgb[0]);
  const int32_t yb = yuvconstants->kYBiasToRgb[0];
#endif
  const uint32_t y1 = (static_cast<uint32_t>(y_sample) * 0x0101u * yg) >> 16;
  return ClampUint8((static_cast<int32_t>(y1) + yb) >> 6);
}

inline void YPixelToRGB24(uint8_t y_sample,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants) {
  const uint8_t b8 = YPixelToJ400(y_sample, yuvconstants);
  dst_rgb24[0] = b8;
  dst_rgb24[1] = b8;
  dst_rgb24[2] = b8;
}

inline uint8_t RgbSampleToU(uint8_t c0,
                            uint8_t c1,
                            uint8_t c2,
                            const struct libyuv::ArgbConstants* argbconstants) {
  const int32_t dot = static_cast<int32_t>(argbconstants->kRGBToU[0]) * c0 +
                      static_cast<int32_t>(argbconstants->kRGBToU[1]) * c1 +
                      static_cast<int32_t>(argbconstants->kRGBToU[2]) * c2;
  return static_cast<uint8_t>(
      (static_cast<int32_t>(argbconstants->kAddUV[0]) - dot) >> 8);
}

inline uint8_t RgbSampleToV(uint8_t c0,
                            uint8_t c1,
                            uint8_t c2,
                            const struct libyuv::ArgbConstants* argbconstants) {
  const int32_t dot = static_cast<int32_t>(argbconstants->kRGBToV[0]) * c0 +
                      static_cast<int32_t>(argbconstants->kRGBToV[1]) * c1 +
                      static_cast<int32_t>(argbconstants->kRGBToV[2]) * c2;
  return static_cast<uint8_t>(
      (static_cast<int32_t>(argbconstants->kAddUV[0]) - dot) >> 8);
}

}  // namespace

void YUY2ToRGB24Row_C(const uint8_t* src_yuy2,
                      uint8_t* dst_rgb24,
                      const struct libyuv::YuvConstants* yuvconstants,
                      int width) {
  int x;
  for (x = 0; x < width - 1; x += 2) {
    YuvPixelToRGB24(src_yuy2[0], src_yuy2[1], src_yuy2[3], dst_rgb24 + 0,
                    yuvconstants);
    YuvPixelToRGB24(src_yuy2[2], src_yuy2[1], src_yuy2[3], dst_rgb24 + 3,
                    yuvconstants);
    src_yuy2 += 4;
    dst_rgb24 += 6;
  }
  if (width & 1) {
    YuvPixelToRGB24(src_yuy2[0], src_yuy2[1], src_yuy2[3], dst_rgb24,
                    yuvconstants);
  }
}

void UYVYToRGB24Row_C(const uint8_t* src_uyvy,
                      uint8_t* dst_rgb24,
                      const struct libyuv::YuvConstants* yuvconstants,
                      int width) {
  int x;
  for (x = 0; x < width - 1; x += 2) {
    YuvPixelToRGB24(src_uyvy[1], src_uyvy[0], src_uyvy[2], dst_rgb24 + 0,
                    yuvconstants);
    YuvPixelToRGB24(src_uyvy[3], src_uyvy[0], src_uyvy[2], dst_rgb24 + 3,
                    yuvconstants);
    src_uyvy += 4;
    dst_rgb24 += 6;
  }
  if (width & 1) {
    YuvPixelToRGB24(src_uyvy[1], src_uyvy[0], src_uyvy[2], dst_rgb24,
                    yuvconstants);
  }
}

void I400ToRGB24Row_C(const uint8_t* src_y,
                      uint8_t* dst_rgb24,
                      const struct libyuv::YuvConstants* yuvconstants,
                      int width) {
  for (int x = 0; x < width; ++x) {
    YPixelToRGB24(src_y[x], dst_rgb24 + x * 3, yuvconstants);
  }
}

void J400ToRGB24Row_C(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  for (int x = 0; x < width; ++x) {
    const uint8_t y_sample = src_y[x];
    dst_rgb24[0] = y_sample;
    dst_rgb24[1] = y_sample;
    dst_rgb24[2] = y_sample;
    dst_rgb24 += 3;
  }
}

void RGBToYRow_C(const uint8_t* src_rgb,
                 uint8_t* dst_y,
                 const struct libyuv::ArgbConstants* argbconstants,
                 int width) {
  const uint32_t coeff_0 = argbconstants->kRGBToY[0];
  const uint32_t coeff_1 = argbconstants->kRGBToY[1];
  const uint32_t coeff_2 = argbconstants->kRGBToY[2];
  const uint32_t add_y = argbconstants->kAddY[0];
  for (int x = 0; x < width; ++x) {
    const uint32_t sum = src_rgb[0] * coeff_0 + src_rgb[1] * coeff_1 +
                         src_rgb[2] * coeff_2 + add_y;
    dst_y[x] = static_cast<uint8_t>(sum >> 8);
    src_rgb += 3;
  }
}

void RGBToNV12UVRow_C(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_uv,
                      const struct libyuv::ArgbConstants* argbconstants,
                      int width) {
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  int x;
  for (x = 0; x < width - 1; x += 2) {
    const uint8_t c0 = static_cast<uint8_t>(
        (src_rgb[0] + src_rgb[3] + src_rgb_next[0] + src_rgb_next[3] + 2) >> 2);
    const uint8_t c1 = static_cast<uint8_t>(
        (src_rgb[1] + src_rgb[4] + src_rgb_next[1] + src_rgb_next[4] + 2) >> 2);
    const uint8_t c2 = static_cast<uint8_t>(
        (src_rgb[2] + src_rgb[5] + src_rgb_next[2] + src_rgb_next[5] + 2) >> 2);
    dst_uv[0] = RgbSampleToU(c0, c1, c2, argbconstants);
    dst_uv[1] = RgbSampleToV(c0, c1, c2, argbconstants);
    src_rgb += 6;
    src_rgb_next += 6;
    dst_uv += 2;
  }
  if (width & 1) {
    const uint8_t c0 =
        static_cast<uint8_t>((src_rgb[0] + src_rgb_next[0] + 1) >> 1);
    const uint8_t c1 =
        static_cast<uint8_t>((src_rgb[1] + src_rgb_next[1] + 1) >> 1);
    const uint8_t c2 =
        static_cast<uint8_t>((src_rgb[2] + src_rgb_next[2] + 1) >> 1);
    dst_uv[0] = RgbSampleToU(c0, c1, c2, argbconstants);
    dst_uv[1] = RgbSampleToV(c0, c1, c2, argbconstants);
  }
}

void RGBToUVRow_C(const uint8_t* src_rgb,
                  int src_stride_rgb,
                  uint8_t* dst_u,
                  uint8_t* dst_v,
                  const struct libyuv::ArgbConstants* argbconstants,
                  int width) {
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  int x;
  for (x = 0; x < width - 1; x += 2) {
    const uint8_t c0 = static_cast<uint8_t>(
        (src_rgb[0] + src_rgb[3] + src_rgb_next[0] + src_rgb_next[3] + 2) >> 2);
    const uint8_t c1 = static_cast<uint8_t>(
        (src_rgb[1] + src_rgb[4] + src_rgb_next[1] + src_rgb_next[4] + 2) >> 2);
    const uint8_t c2 = static_cast<uint8_t>(
        (src_rgb[2] + src_rgb[5] + src_rgb_next[2] + src_rgb_next[5] + 2) >> 2);
    *dst_u++ = RgbSampleToU(c0, c1, c2, argbconstants);
    *dst_v++ = RgbSampleToV(c0, c1, c2, argbconstants);
    src_rgb += 6;
    src_rgb_next += 6;
  }
  if (width & 1) {
    const uint8_t c0 =
        static_cast<uint8_t>((src_rgb[0] + src_rgb_next[0] + 1) >> 1);
    const uint8_t c1 =
        static_cast<uint8_t>((src_rgb[1] + src_rgb_next[1] + 1) >> 1);
    const uint8_t c2 =
        static_cast<uint8_t>((src_rgb[2] + src_rgb_next[2] + 1) >> 1);
    *dst_u = RgbSampleToU(c0, c1, c2, argbconstants);
    *dst_v = RgbSampleToV(c0, c1, c2, argbconstants);
  }
}

void UYVYToYRow_C(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = src_uyvy[1];
    dst_y[1] = src_uyvy[3];
    src_uyvy += 4;
    dst_y += 2;
  }
  if (width & 1) {
    dst_y[0] = src_uyvy[1];
  }
}

void YUY2ToYRow_C(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = src_yuy2[0];
    dst_y[1] = src_yuy2[2];
    src_yuy2 += 4;
    dst_y += 2;
  }
  if (width & 1) {
    dst_y[0] = src_yuy2[0];
  }
}

void I400ToJ400Row_C(const uint8_t* src_y,
                     uint8_t* dst_y,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width) {
  for (int x = 0; x < width; ++x) {
    dst_y[x] = YPixelToJ400(src_y[x], yuvconstants);
  }
}

void UYVYToJ400Row_C(const uint8_t* src_uyvy,
                     uint8_t* dst_y,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width) {
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = YPixelToJ400(src_uyvy[1], yuvconstants);
    dst_y[1] = YPixelToJ400(src_uyvy[3], yuvconstants);
    src_uyvy += 4;
    dst_y += 2;
  }
  if (width & 1) {
    dst_y[0] = YPixelToJ400(src_uyvy[1], yuvconstants);
  }
}

void YUY2ToJ400Row_C(const uint8_t* src_yuy2,
                     uint8_t* dst_y,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width) {
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = YPixelToJ400(src_yuy2[0], yuvconstants);
    dst_y[1] = YPixelToJ400(src_yuy2[2], yuvconstants);
    src_yuy2 += 4;
    dst_y += 2;
  }
  if (width & 1) {
    dst_y[0] = YPixelToJ400(src_yuy2[0], yuvconstants);
  }
}

void J400ToI400Row_C(const uint8_t* src_y,
                     uint8_t* dst_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  const uint32_t scale = static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
                         static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
                         static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = argbconstants->kAddY[0];
  for (int x = 0; x < width; ++x) {
    dst_y[x] = static_cast<uint8_t>((src_y[x] * scale + add_y) >> 8);
  }
}

void UYVYToI400MatrixRow_C(const uint8_t* src_uyvy,
                           uint8_t* dst_y,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width) {
  const uint32_t scale = static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
                         static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
                         static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = argbconstants->kAddY[0];
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = static_cast<uint8_t>((src_uyvy[1] * scale + add_y) >> 8);
    dst_y[1] = static_cast<uint8_t>((src_uyvy[3] * scale + add_y) >> 8);
    src_uyvy += 4;
    dst_y += 2;
  }
  if (width & 1) {
    dst_y[0] = static_cast<uint8_t>((src_uyvy[1] * scale + add_y) >> 8);
  }
}

void YUY2ToI400MatrixRow_C(const uint8_t* src_yuy2,
                           uint8_t* dst_y,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width) {
  const uint32_t scale = static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
                         static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
                         static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = argbconstants->kAddY[0];
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = static_cast<uint8_t>((src_yuy2[0] * scale + add_y) >> 8);
    dst_y[1] = static_cast<uint8_t>((src_yuy2[2] * scale + add_y) >> 8);
    src_yuy2 += 4;
    dst_y += 2;
  }
  if (width & 1) {
    dst_y[0] = static_cast<uint8_t>((src_yuy2[0] * scale + add_y) >> 8);
  }
}

void UYVYToNVUVRow_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_uv,
                     int width) {
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  for (int x = 0; x < width; x += 2) {
    dst_uv[0] = static_cast<uint8_t>((src_uyvy[0] + src_uyvy_next[0] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_uyvy[2] + src_uyvy_next[2] + 1) >> 1);
    src_uyvy += 4;
    src_uyvy_next += 4;
    dst_uv += 2;
  }
}

void UYVYToNV12Row_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int width) {
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = src_uyvy[1];
    dst_y[1] = src_uyvy[3];
    dst_y_next[0] = src_uyvy_next[1];
    dst_y_next[1] = src_uyvy_next[3];
    dst_uv[0] = static_cast<uint8_t>((src_uyvy[0] + src_uyvy_next[0] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_uyvy[2] + src_uyvy_next[2] + 1) >> 1);
    src_uyvy += 4;
    src_uyvy_next += 4;
    dst_y += 2;
    dst_y_next += 2;
    dst_uv += 2;
  }
  if (width & 1) {
    dst_y[0] = src_uyvy[1];
    dst_y_next[0] = src_uyvy_next[1];
    dst_uv[0] = static_cast<uint8_t>((src_uyvy[0] + src_uyvy_next[0] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_uyvy[2] + src_uyvy_next[2] + 1) >> 1);
  }
}

void YUY2ToNVUVRow_C(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_uv,
                     int width) {
  const uint8_t* src_yuy2_next =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  for (int x = 0; x < width; x += 2) {
    dst_uv[0] = static_cast<uint8_t>((src_yuy2[1] + src_yuy2_next[1] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_yuy2[3] + src_yuy2_next[3] + 1) >> 1);
    src_yuy2 += 4;
    src_yuy2_next += 4;
    dst_uv += 2;
  }
}

void YUY2ToNV12Row_C(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int width) {
  const uint8_t* src_yuy2_next =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  int x;
  for (x = 0; x < width - 1; x += 2) {
    dst_y[0] = src_yuy2[0];
    dst_y[1] = src_yuy2[2];
    dst_y_next[0] = src_yuy2_next[0];
    dst_y_next[1] = src_yuy2_next[2];
    dst_uv[0] = static_cast<uint8_t>((src_yuy2[1] + src_yuy2_next[1] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_yuy2[3] + src_yuy2_next[3] + 1) >> 1);
    src_yuy2 += 4;
    src_yuy2_next += 4;
    dst_y += 2;
    dst_y_next += 2;
    dst_uv += 2;
  }
  if (width & 1) {
    dst_y[0] = src_yuy2[0];
    dst_y_next[0] = src_yuy2_next[0];
    dst_uv[0] = static_cast<uint8_t>((src_yuy2[1] + src_yuy2_next[1] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_yuy2[3] + src_yuy2_next[3] + 1) >> 1);
  }
}

}  // namespace internal
}  // namespace libyuv_ext
