#include <stdint.h>
#include <string.h>

#include "libyuv_ext/libyuv_ext.h"

// Compiled as strict C11 (-std=c11 -Wall -Wextra -Wpedantic -Werror) to verify
// that all public headers (convert_rgb24.h, convert_nv12.h, libyuv_ext.h) are
// 100% pure-C compatible.
int RunPureCAbiSmokeTest(void) {
  const uint8_t src_y[16] = {0,   16,  32,  48,  64,  80,  96,  112,
                             128, 144, 160, 176, 192, 208, 224, 255};
  uint8_t dst_rgb24[16 * 3];
  uint8_t dst_raw[16 * 3];
  uint8_t dst_yj[16];
  uint8_t dst_nv12_y[16];
  uint8_t dst_nv12_uv[8];
  LyeConstPlanes src_planes;
  LyePlanes dst_planes;
  int index;

  if (lye_LibyuvVersion() <= 0) {
    return -1;
  }

  memset(&src_planes, 0, sizeof(src_planes));
  src_planes.data[0] = src_y;
  src_planes.stride[0] = 8;
  if (lye_ConvertToRGB24(&src_planes, LYE_FMT_J400, LYE_CS_BT601_FULL,
                         dst_rgb24, 8 * 3, 8, 2) != 0) {
    return -2;
  }
  for (index = 0; index < 16; ++index) {
    if (dst_rgb24[index * 3 + 0] != src_y[index] ||
        dst_rgb24[index * 3 + 1] != src_y[index] ||
        dst_rgb24[index * 3 + 2] != src_y[index]) {
      return -3;
    }
  }

  if (lye_RGB24ToRAW(dst_rgb24, 8 * 3, dst_raw, 8 * 3, 8, 2) != 0) {
    return -4;
  }
  if (memcmp(dst_rgb24, dst_raw, sizeof(dst_rgb24)) != 0) {
    return -5;
  }

  memset(&dst_planes, 0, sizeof(dst_planes));
  dst_planes.data[0] = dst_yj;
  dst_planes.stride[0] = 8;
  if (lye_ConvertFromRGB24(dst_rgb24, 8 * 3, &dst_planes, LYE_FMT_J400,
                           LYE_CS_BT601_FULL, 8, 2) != 0) {
    return -6;
  }

  // Verify NV12 C ABI entry points (J400 -> JNV12, RAW -> NV12, unified).
  if (lye_J400ToJNV12(src_y, 8, dst_nv12_y, 8, dst_nv12_uv, 8, 8, 2) != 0) {
    return -7;
  }
  if (memcmp(src_y, dst_nv12_y, sizeof(src_y)) != 0) {
    return -8;
  }
  for (index = 0; index < 8; ++index) {
    if (dst_nv12_uv[index] != 128) {
      return -9;
    }
  }

  if (lye_RAWToNV12Matrix(dst_raw, 8 * 3, dst_nv12_y, 8, dst_nv12_uv, 8,
                          LYE_CS_BT709_LIMITED, 8, 2) != 0) {
    return -10;
  }

  src_planes.data[0] = dst_rgb24;
  src_planes.stride[0] = 8 * 3;
  if (lye_ConvertToNV12(&src_planes, LYE_FMT_RGB24, LYE_CS_BT709_LIMITED,
                        dst_nv12_y, 8, dst_nv12_uv, 8, 8, 2) != 0) {
    return -11;
  }
  return 0;
}
