#ifndef LIBYUV_EXT_TYPES_H_
#define LIBYUV_EXT_TYPES_H_

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Supported YCbCr <-> R'G'B' matrix and quantization range presets.
typedef enum LyeColorSpace {
  LYE_CS_BT601_LIMITED =
      0,                  // BT.601 studio/limited range (Y:16-235, UV:16-240)
  LYE_CS_BT601_FULL = 1,  // BT.601 full/JPEG range (0-255)
  LYE_CS_BT709_LIMITED = 2,   // BT.709 studio/limited range (HDTV standard)
  LYE_CS_BT709_FULL = 3,      // BT.709 full range
  LYE_CS_BT2020_LIMITED = 4,  // BT.2020 studio/limited range (UHD)
  LYE_CS_BT2020_FULL = 5,     // BT.2020 full range
} LyeColorSpace;

// Pixel formats supported by the BGR conversion hub.
// Naming follows OpenCV memory-order convention:
//   LYE_FMT_BGR == memory B, G, R (libyuv RGB24 / FOURCC_24BG)
//   LYE_FMT_RGB == memory R, G, B (libyuv RAW   / FOURCC_RAW)
//   LYE_FMT_I400 == single-channel Y (limited range, matrix stretched)
//   LYE_FMT_J400 == single-channel GRAY (full range 0-255, OpenCV CV_8UC1)
typedef enum LyePixelFormat {
  LYE_FMT_NV12 = 0,
  LYE_FMT_NV21 = 1,
  LYE_FMT_I420 = 2,
  LYE_FMT_YUY2 = 3,
  LYE_FMT_UYVY = 4,
  LYE_FMT_I400 = 5,
  LYE_FMT_J400 = 6,
  LYE_FMT_RGB = 7,
  LYE_FMT_BGR = 8,
} LyePixelFormat;

// Chroma upsampling filter mode (supported on I420 -> BGR).
typedef enum LyeFilterMode {
  LYE_FILTER_NONE = 0,      // Nearest neighbor (fastest)
  LYE_FILTER_BILINEAR = 1,  // Bilinear UV upsampling (higher quality)
} LyeFilterMode;

// Read-only multi-plane buffer descriptor for unified conversion APIs.
// Plane mapping by format:
//   NV12/NV21 : data[0]=Y, data[1]=UV/VU
//   I420      : data[0]=Y, data[1]=U, data[2]=V
//   YUY2/UYVY : data[0]=packed
//   I400/J400 : data[0]=Y/gray
//   RGB/BGR   : data[0]=packed 3-byte pixels
typedef struct LyeConstPlanes {
  const uint8_t* data[3];
  int stride[3];
} LyeConstPlanes;

// Writable multi-plane buffer descriptor for unified conversion APIs.
typedef struct LyePlanes {
  uint8_t* data[3];
  int stride[3];
} LyePlanes;

#ifdef __cplusplus
}  // extern "C"

namespace libyuv_ext {

enum class ColorSpace : int {
  kBT601Limited = LYE_CS_BT601_LIMITED,
  kBT601Full = LYE_CS_BT601_FULL,
  kBT709Limited = LYE_CS_BT709_LIMITED,
  kBT709Full = LYE_CS_BT709_FULL,
  kBT2020Limited = LYE_CS_BT2020_LIMITED,
  kBT2020Full = LYE_CS_BT2020_FULL,
};

enum class PixelFormat : int {
  kNV12 = LYE_FMT_NV12,
  kNV21 = LYE_FMT_NV21,
  kI420 = LYE_FMT_I420,
  kYUY2 = LYE_FMT_YUY2,
  kUYVY = LYE_FMT_UYVY,
  kI400 = LYE_FMT_I400,
  kJ400 = LYE_FMT_J400,
  kRGB = LYE_FMT_RGB,
  kBGR = LYE_FMT_BGR,
};

enum class FilterMode : int {
  kNone = LYE_FILTER_NONE,
  kBilinear = LYE_FILTER_BILINEAR,
};

using ConstPlanes = LyeConstPlanes;
using Planes = LyePlanes;

}  // namespace libyuv_ext
#endif  // __cplusplus

#endif  // LIBYUV_EXT_TYPES_H_
