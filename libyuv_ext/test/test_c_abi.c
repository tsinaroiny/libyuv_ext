#include <stdint.h>
#include <string.h>

#include "libyuv_ext/convert_bgr.h"

// Compiled as strict C11 (-std=c11 -Wall -Wextra -Wpedantic -Werror) to verify
// that all public headers are 100% pure-C compatible.
int RunPureCAbiSmokeTest(void) {
  const uint8_t src_gray[16] = {0,   16,  32,  48,  64,  80,  96,  112,
                                128, 144, 160, 176, 192, 208, 224, 255};
  uint8_t dst_bgr[16 * 3];
  uint8_t dst_rgb[16 * 3];
  uint8_t dst_gray[16];
  LyeConstPlanes src_planes;
  LyePlanes dst_planes;
  int index;

  if (lye_LibyuvVersion() <= 0) {
    return -1;
  }

  memset(&src_planes, 0, sizeof(src_planes));
  src_planes.data[0] = src_gray;
  src_planes.stride[0] = 8;
  if (lye_ConvertToBGR(&src_planes, LYE_FMT_J400, LYE_CS_BT601_FULL, dst_bgr,
                       8 * 3, 8, 2) != 0) {
    return -2;
  }
  for (index = 0; index < 16; ++index) {
    if (dst_bgr[index * 3 + 0] != src_gray[index] ||
        dst_bgr[index * 3 + 1] != src_gray[index] ||
        dst_bgr[index * 3 + 2] != src_gray[index]) {
      return -3;
    }
  }

  if (lye_BGRToRGB(dst_bgr, 8 * 3, dst_rgb, 8 * 3, 8, 2) != 0) {
    return -4;
  }
  if (memcmp(dst_bgr, dst_rgb, sizeof(dst_bgr)) != 0) {
    return -5;
  }

  memset(&dst_planes, 0, sizeof(dst_planes));
  dst_planes.data[0] = dst_gray;
  dst_planes.stride[0] = 8;
  if (lye_ConvertFromBGR(dst_bgr, 8 * 3, &dst_planes, LYE_FMT_J400,
                         LYE_CS_BT601_FULL, 8, 2) != 0) {
    return -6;
  }
  return 0;
}
