#include <stdint.h>
#include <string.h>

#include "libyuv_ext/libyuv_ext.h"

int VerifyC11AbiSmokeTest(void) {
  enum { kW = 18, kH = 4 };
  uint8_t yuy2[kW * 2 * kH];
  uint8_t uyvy[kW * 2 * kH];
  uint8_t gray[kW * kH];
  uint8_t rgb24[kW * 3 * kH];
  uint8_t raw[kW * 3 * kH];
  uint8_t out_y[kW * kH];
  uint8_t out_u[(kW / 2) * (kH / 2)];
  uint8_t out_v[(kW / 2) * (kH / 2)];
  uint8_t out_uv[kW * (kH / 2)];
  uint8_t out_422[kW * 2 * kH];

  memset(yuy2, 0x80, sizeof(yuy2));
  memset(uyvy, 0x80, sizeof(uyvy));
  memset(gray, 0x70, sizeof(gray));
  memset(rgb24, 0x55, sizeof(rgb24));
  memset(raw, 0x66, sizeof(raw));

  if (lye_YUY2ToRGB24Matrix(yuy2, kW * 2, rgb24, kW * 3, &kYuvH709Constants, kW,
                            kH) != 0) {
    return -1;
  }
  if (lye_UYVYToRGB24Matrix(uyvy, kW * 2, rgb24, kW * 3, &kYuv2020Constants, kW,
                            kH) != 0) {
    return -2;
  }
  if (lye_I400ToRGB24Matrix(gray, kW, rgb24, kW * 3, &kYuvI601Constants, kW,
                            kH) != 0) {
    return -3;
  }
  if (lye_J400ToRGB24(gray, kW, rgb24, kW * 3, kW, kH) != 0) {
    return -4;
  }
  if (lye_RGB24ToI420Matrix(rgb24, kW * 3, out_y, kW, out_u, kW / 2, out_v,
                            kW / 2, &kArgbH709Constants, kW, kH) != 0) {
    return -5;
  }
  if (lye_RGB24ToNV12Matrix(rgb24, kW * 3, out_y, kW, out_uv, kW,
                            &kArgbH709Constants, kW, kH) != 0) {
    return -6;
  }
  if (lye_RGB24ToNV12Matrix(raw, kW * 3, out_y, kW, out_uv, kW,
                            &kAbgrH709Constants, kW, kH) != 0) {
    return -7;
  }
  if (lye_RGB24ToNV21Matrix(rgb24, kW * 3, out_y, kW, out_uv, kW,
                            &kArgbJPEGConstants, kW, kH) != 0) {
    return -8;
  }
  if (lye_RGB24ToYUY2Matrix(rgb24, kW * 3, out_422, kW * 2, &kArgbI601Constants,
                            kW, kH) != 0) {
    return -9;
  }
  if (lye_RGB24ToUYVYMatrix(rgb24, kW * 3, out_422, kW * 2, &kArgbF709Constants,
                            kW, kH) != 0) {
    return -10;
  }
  if (lye_RGB24ToI400Matrix(rgb24, kW * 3, out_y, kW, &kArgbU2020Constants, kW,
                            kH) != 0) {
    return -11;
  }
  if (lye_UYVYToNV12(uyvy, kW * 2, out_y, kW, out_uv, kW, kW, kH) != 0) {
    return -12;
  }
  if (lye_YUY2ToNV12(yuy2, kW * 2, out_y, kW, out_uv, kW, kW, kH) != 0) {
    return -13;
  }
  if (lye_I400ToNV12(gray, kW, out_y, kW, out_uv, kW, kW, kH) != 0) {
    return -14;
  }
  if (lye_UYVYToI400(uyvy, kW * 2, out_y, kW, kW, kH) != 0) {
    return -15;
  }
  if (lye_YUY2ToI400(yuy2, kW * 2, out_y, kW, kW, kH) != 0) {
    return -16;
  }
  if (lye_I400ToJ400Matrix(gray, kW, out_y, kW, &kYuvH709Constants, kW, kH) !=
      0) {
    return -17;
  }
  if (lye_UYVYToJ400Matrix(uyvy, kW * 2, out_y, kW, &kYuv2020Constants, kW,
                           kH) != 0) {
    return -18;
  }
  if (lye_YUY2ToJ400Matrix(yuy2, kW * 2, out_y, kW, &kYuvI601Constants, kW,
                           kH) != 0) {
    return -19;
  }
  if (lye_J400ToI400Matrix(gray, kW, out_y, kW, &kArgbH709Constants, kW, kH) !=
      0) {
    return -20;
  }
  if (lye_UYVYToI400Matrix(uyvy, kW * 2, out_y, kW, &kArgbU2020Constants, kW,
                           kH) != 0) {
    return -21;
  }
  if (lye_YUY2ToI400Matrix(yuy2, kW * 2, out_y, kW, &kArgbJPEGConstants, kW,
                           kH) != 0) {
    return -22;
  }
  if (lye_J400ToNV12Matrix(gray, kW, out_y, kW, out_uv, kW, &kArgbI601Constants,
                           kW, kH) != 0) {
    return -23;
  }
  return 0;
}
