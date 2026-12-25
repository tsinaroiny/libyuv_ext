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

// Pixel formats following libyuv naming conventions:
//   LYE_FMT_RGB24 : RGB little endian (bgr in memory, FOURCC_24BG)
//   LYE_FMT_RAW   : RGB big endian    (rgb in memory, FOURCC_RAW)
//   LYE_FMT_I400  : single-plane Y    (matrix-mapped luma, typically 16..235)
//   LYE_FMT_J400  : single-plane YJ   (jpeg full-range 0..255 grey)
typedef enum LyePixelFormat {
  LYE_FMT_NV12 = 0,
  LYE_FMT_NV21 = 1,
  LYE_FMT_I420 = 2,
  LYE_FMT_YUY2 = 3,
  LYE_FMT_UYVY = 4,
  LYE_FMT_I400 = 5,
  LYE_FMT_J400 = 6,
  LYE_FMT_RAW = 7,
  LYE_FMT_RGB24 = 8,
} LyePixelFormat;

// Chroma upsampling filter mode, matching libyuv::FilterMode values.
typedef enum LyeFilterMode {
  LYE_FILTER_NONE = 0,      // Point sample; fastest.
  LYE_FILTER_BILINEAR = 2,  // Bilinear UV upsampling.
} LyeFilterMode;

// Read-only multi-plane buffer descriptor for unified conversion APIs.
// Plane mapping by format:
//   NV12/NV21 : data[0]=Y, data[1]=UV/VU
//   I420      : data[0]=Y, data[1]=U, data[2]=V
//   YUY2/UYVY : data[0]=packed 4:2:2
//   I400/J400 : data[0]=Y
//   RAW/RGB24 : data[0]=packed 24-bit pixels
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
  kRAW = LYE_FMT_RAW,
  kRGB24 = LYE_FMT_RGB24,
};

enum class FilterMode : int {
  kFilterNone = LYE_FILTER_NONE,
  kFilterBilinear = LYE_FILTER_BILINEAR,
};

using ConstPlanes = LyeConstPlanes;
using Planes = LyePlanes;

}  // namespace libyuv_ext
#endif  // __cplusplus

#endif  // LIBYUV_EXT_TYPES_H_
