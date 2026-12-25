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
// Bit-exact with ARM64 and ARM32 NEON unsigned saturating arithmetic across
// all 6 color spaces.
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

void RGB24ToYRow_C(const uint8_t* src_rgb24,
                   uint8_t* dst_y,
                   const ExtRgb24YConstants* yconstants,
                   int width) {
  const uint32_t coeff_b = yconstants->rgb24_to_y[0];
  const uint32_t coeff_g = yconstants->rgb24_to_y[1];
  const uint32_t coeff_r = yconstants->rgb24_to_y[2];
  const uint32_t add_y = yconstants->add_y;
  for (int x = 0; x < width; ++x) {
    const uint32_t sum = src_rgb24[0] * coeff_b + src_rgb24[1] * coeff_g +
                         src_rgb24[2] * coeff_r + add_y;
    dst_y[x] = static_cast<uint8_t>(sum >> 8);
    src_rgb24 += 3;
  }
}

}  // namespace internal
}  // namespace libyuv_ext
