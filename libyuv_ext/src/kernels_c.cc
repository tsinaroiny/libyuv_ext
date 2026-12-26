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

// Reference 2.14 fixed-point YUV -> RGB24 (bgr in memory) conversion.
// Bit-exact with ARM32/ARM64 NEON, ARM64 SVE2, and x86 SSSE3/AVX2/AVX-512
// across all 12 standard YuvConstants / YvuConstants presets.
inline void YuvPixelToRGB24(uint8_t y_sample,
                            uint8_t u_sample,
                            uint8_t v_sample,
                            uint8_t* dst_rgb24,
                            const ExtYuvConstants* yuvconstants) {
  const int32_t ub = yuvconstants->uv_coeff[0];
  const int32_t vr = yuvconstants->uv_coeff[1];
  const int32_t ug = yuvconstants->uv_coeff[2];
  const int32_t vg = yuvconstants->uv_coeff[3];
  const uint32_t yg = yuvconstants->rgb_coeff_bias[0];
  const int32_t bb = yuvconstants->rgb_coeff_bias[1];
  const int32_t bg = yuvconstants->rgb_coeff_bias[2];
  const int32_t br = yuvconstants->rgb_coeff_bias[3];

  const uint32_t y32 = static_cast<uint32_t>(y_sample) * 0x0101u;
  const int32_t y1 = static_cast<int32_t>((y32 * yg) >> 16);
  const int32_t b16 = y1 + static_cast<int32_t>(u_sample) * ub - bb;
  const int32_t g16 = y1 + bg -
                      (static_cast<int32_t>(u_sample) * ug +
                       static_cast<int32_t>(v_sample) * vg);
  const int32_t r16 = y1 + static_cast<int32_t>(v_sample) * vr - br;

  dst_rgb24[0] = ClampUint8(b16 >> 6);
  dst_rgb24[1] = ClampUint8(g16 >> 6);
  dst_rgb24[2] = ClampUint8(r16 >> 6);
}

inline uint8_t RgbSampleToU(uint8_t c0,
                            uint8_t c1,
                            uint8_t c2,
                            const ExtRgbYuvConstants* rgbconstants) {
  const int32_t dot = static_cast<int32_t>(rgbconstants->rgb_to_u[0]) * c0 +
                      static_cast<int32_t>(rgbconstants->rgb_to_u[1]) * c1 +
                      static_cast<int32_t>(rgbconstants->rgb_to_u[2]) * c2;
  return static_cast<uint8_t>(
      (static_cast<int32_t>(rgbconstants->add_uv) - dot) >> 8);
}

inline uint8_t RgbSampleToV(uint8_t c0,
                            uint8_t c1,
                            uint8_t c2,
                            const ExtRgbYuvConstants* rgbconstants) {
  const int32_t dot = static_cast<int32_t>(rgbconstants->rgb_to_v[0]) * c0 +
                      static_cast<int32_t>(rgbconstants->rgb_to_v[1]) * c1 +
                      static_cast<int32_t>(rgbconstants->rgb_to_v[2]) * c2;
  return static_cast<uint8_t>(
      (static_cast<int32_t>(rgbconstants->add_uv) - dot) >> 8);
}

}  // namespace

void YUY2ToRGB24Row_C(const uint8_t* src_yuy2,
                      uint8_t* dst_rgb24,
                      const ExtYuvConstants* yuvconstants,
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
                      const ExtYuvConstants* yuvconstants,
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
                      const ExtYuvConstants* yuvconstants,
                      int width) {
  for (int x = 0; x < width; ++x) {
    YuvPixelToRGB24(src_y[x], 128, 128, dst_rgb24 + x * 3, yuvconstants);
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
                 const ExtRgbYuvConstants* rgbconstants,
                 int width) {
  const uint32_t coeff_0 = rgbconstants->rgb_to_y[0];
  const uint32_t coeff_1 = rgbconstants->rgb_to_y[1];
  const uint32_t coeff_2 = rgbconstants->rgb_to_y[2];
  const uint32_t add_y = rgbconstants->add_y;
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
                      const ExtRgbYuvConstants* rgbconstants,
                      int width) {
  const uint8_t* src_rgb_next = src_rgb + src_stride_rgb;
  int x;
  for (x = 0; x < width - 1; x += 2) {
    const uint8_t c0 = static_cast<uint8_t>(
        (src_rgb[0] + src_rgb[3] + src_rgb_next[0] + src_rgb_next[3] + 2) >> 2);
    const uint8_t c1 = static_cast<uint8_t>(
        (src_rgb[1] + src_rgb[4] + src_rgb_next[1] + src_rgb_next[4] + 2) >> 2);
    const uint8_t c2 = static_cast<uint8_t>(
        (src_rgb[2] + src_rgb[5] + src_rgb_next[2] + src_rgb_next[5] + 2) >> 2);
    dst_uv[0] = RgbSampleToU(c0, c1, c2, rgbconstants);
    dst_uv[1] = RgbSampleToV(c0, c1, c2, rgbconstants);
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
    dst_uv[0] = RgbSampleToU(c0, c1, c2, rgbconstants);
    dst_uv[1] = RgbSampleToV(c0, c1, c2, rgbconstants);
  }
}

void RGBToUVRow_C(const uint8_t* src_rgb,
                  int src_stride_rgb,
                  uint8_t* dst_u,
                  uint8_t* dst_v,
                  const ExtRgbYuvConstants* rgbconstants,
                  int width) {
  const uint8_t* src_rgb_next = src_rgb + src_stride_rgb;
  int x;
  for (x = 0; x < width - 1; x += 2) {
    const uint8_t c0 = static_cast<uint8_t>(
        (src_rgb[0] + src_rgb[3] + src_rgb_next[0] + src_rgb_next[3] + 2) >> 2);
    const uint8_t c1 = static_cast<uint8_t>(
        (src_rgb[1] + src_rgb[4] + src_rgb_next[1] + src_rgb_next[4] + 2) >> 2);
    const uint8_t c2 = static_cast<uint8_t>(
        (src_rgb[2] + src_rgb[5] + src_rgb_next[2] + src_rgb_next[5] + 2) >> 2);
    *dst_u++ = RgbSampleToU(c0, c1, c2, rgbconstants);
    *dst_v++ = RgbSampleToV(c0, c1, c2, rgbconstants);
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
    *dst_u = RgbSampleToU(c0, c1, c2, rgbconstants);
    *dst_v = RgbSampleToV(c0, c1, c2, rgbconstants);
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

void UYVYToNVUVRow_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_uv,
                     int width) {
  const uint8_t* src_uyvy_next = src_uyvy + src_stride_uyvy;
  for (int x = 0; x < width; x += 2) {
    dst_uv[0] = static_cast<uint8_t>((src_uyvy[0] + src_uyvy_next[0] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_uyvy[2] + src_uyvy_next[2] + 1) >> 1);
    src_uyvy += 4;
    src_uyvy_next += 4;
    dst_uv += 2;
  }
}

}  // namespace internal
}  // namespace libyuv_ext
