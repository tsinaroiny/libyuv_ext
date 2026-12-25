#ifndef LIBYUV_EXT_SRC_COLOR_CONSTANTS_H_
#define LIBYUV_EXT_SRC_COLOR_CONSTANTS_H_

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv_ext/types.h"

namespace libyuv_ext {
namespace internal {

// Self-contained YUV -> RGB24 2.14 fixed-point matrix representation for custom
// C and ARM NEON kernels. Decoupled from libyuv's private row.h struct layout
// so upstream internal refactors cannot break libyuv_ext ABI or assembly.
//
// All limited-range presets use exact UNLIMITED_DATA UB coefficients
// (129 / 135 / 137) so blue-channel saturation is never clamped at 128.
//
// Layout matches ARM ld4r / vld4.8 + vld1.16 loads:
//   uv_coeff[0..3]       = {UB, VR, UG, VG}
//   rgb_coeff_bias[0..4] = {YG, BB, BG, BR, YB}
//     where BB = UB * 128 - YB
//           BG = UG * 128 + VG * 128 + YB
//           BR = VR * 128 - YB
struct alignas(16) ExtYuvConstants {
  uint8_t uv_coeff[16];
  uint16_t rgb_coeff_bias[8];
};

static_assert(sizeof(ExtYuvConstants) == 32,
              "ExtYuvConstants size must be 32 bytes");
static_assert(offsetof(ExtYuvConstants, uv_coeff) == 0,
              "uv_coeff must be at offset 0");
static_assert(offsetof(ExtYuvConstants, rgb_coeff_bias) == 16,
              "rgb_coeff_bias must be at offset 16");

#define LYE_MAKE_YUV_CONSTANTS(YG, YB, UB, UG, VG, VR)                         \
  {                                                                            \
    {(UB), (VR), (UG), (VG), 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {            \
      static_cast<uint16_t>(YG), static_cast<uint16_t>((UB) * 128 - (YB)),     \
          static_cast<uint16_t>((UG) * 128 + (VG) * 128 + (YB)),               \
          static_cast<uint16_t>((VR) * 128 - (YB)), static_cast<uint16_t>(YB), \
          0, 0, 0                                                              \
    }                                                                          \
  }

// BT.601 limited range YUV to RGB (KR = 0.299, KB = 0.114):
//   R = (Y - 16) * 1.164             + V * 1.596
//   G = (Y - 16) * 1.164 - U * 0.391 - V * 0.813
//   B = (Y - 16) * 1.164 + U * 2.018
//   YG = round(1.164 * 64 * 256 * 256 / 257) = 18997
//   YB = round(1.164 * 64 * -16 + 32)        = -1160
//   UB = round(2.018 * 64) = 129, UG = round(0.391 * 64) = 25
//   VG = round(0.813 * 64) = 52,  VR = round(1.596 * 64) = 102
static constexpr ExtYuvConstants kExtYuvI601Constants =
    LYE_MAKE_YUV_CONSTANTS(18997, -1160, 129, 25, 52, 102);

// BT.601 full range YUV to RGB (JPEG, KR = 0.299, KB = 0.114):
//   R = Y               + V * 1.40200
//   G = Y - U * 0.34414 - V * 0.71414
//   B = Y + U * 1.77200
//   YG = round(1.000 * 64 * 256 * 256 / 257) = 16320, YB = 32
//   UB = round(1.77200 * 64) = 113, UG = round(0.34414 * 64) = 22
//   VG = round(0.71414 * 64) = 46,  VR = round(1.40200 * 64) = 90
static constexpr ExtYuvConstants kExtYuvJPEGConstants =
    LYE_MAKE_YUV_CONSTANTS(16320, 32, 113, 22, 46, 90);

// BT.709 limited range YUV to RGB (KR = 0.2126, KB = 0.0722):
//   R = (Y - 16) * 1.164             + V * 1.793
//   G = (Y - 16) * 1.164 - U * 0.213 - V * 0.533
//   B = (Y - 16) * 1.164 + U * 2.112
//   YG = 18997, YB = -1160
//   UB = round(2.112 * 64) = 135, UG = round(0.213 * 64) = 14
//   VG = round(0.533 * 64) = 34,  VR = round(1.793 * 64) = 115
static constexpr ExtYuvConstants kExtYuvH709Constants =
    LYE_MAKE_YUV_CONSTANTS(18997, -1160, 135, 14, 34, 115);

// BT.709 full range YUV to RGB (KR = 0.2126, KB = 0.0722):
//   R = Y               + V * 1.5748
//   G = Y - U * 0.18732 - V * 0.46812
//   B = Y + U * 1.8556
//   YG = 16320, YB = 32
//   UB = round(1.8556 * 64)  = 119, UG = round(0.18732 * 64) = 12
//   VG = round(0.46812 * 64) = 30,  VR = round(1.5748 * 64)  = 101
static constexpr ExtYuvConstants kExtYuvF709Constants =
    LYE_MAKE_YUV_CONSTANTS(16320, 32, 119, 12, 30, 101);

// BT.2020 limited range YUV to RGB (KR = 0.2627, KB = 0.0593):
//   R = (Y - 16) * 1.164384                + V * 1.67867
//   G = (Y - 16) * 1.164384 - U * 0.187326 - V * 0.65042
//   B = (Y - 16) * 1.164384 + U * 2.14177
//   YG = round(1.164384 * 64 * 256 * 256 / 257) = 19003, YB = -1160
//   UB = round(2.14177 * 64)  = 137, UG = round(0.187326 * 64) = 12
//   VG = round(0.65042 * 64)  = 42,  VR = round(1.67867 * 64)  = 107
static constexpr ExtYuvConstants kExtYuvU2020Constants =
    LYE_MAKE_YUV_CONSTANTS(19003, -1160, 137, 12, 42, 107);

// BT.2020 full range YUV to RGB (KR = 0.2627, KB = 0.0593):
//   R = Y                + V * 1.474600
//   G = Y - U * 0.164553 - V * 0.571353
//   B = Y + U * 1.881400
//   YG = 16320, YB = 32
//   UB = round(1.881400 * 64) = 120, UG = round(0.164553 * 64) = 11
//   VG = round(0.571353 * 64) = 37,  VR = round(1.474600 * 64) = 94
static constexpr ExtYuvConstants kExtYuvV2020Constants =
    LYE_MAKE_YUV_CONSTANTS(16320, 32, 120, 11, 37, 94);

#undef LYE_MAKE_YUV_CONSTANTS

inline const ExtYuvConstants* GetExtYuvConstants(LyeColorSpace color_space) {
  switch (color_space) {
    case LYE_CS_BT601_LIMITED:
      return &kExtYuvI601Constants;
    case LYE_CS_BT601_FULL:
      return &kExtYuvJPEGConstants;
    case LYE_CS_BT709_LIMITED:
      return &kExtYuvH709Constants;
    case LYE_CS_BT709_FULL:
      return &kExtYuvF709Constants;
    case LYE_CS_BT2020_LIMITED:
      return &kExtYuvU2020Constants;
    case LYE_CS_BT2020_FULL:
      return &kExtYuvV2020Constants;
  }
  return nullptr;
}

// Maps LyeColorSpace to upstream libyuv public opaque YuvConstants pointers.
inline const struct libyuv::YuvConstants* GetLibyuvYuvConstants(
    LyeColorSpace color_space) {
  switch (color_space) {
    case LYE_CS_BT601_LIMITED:
      return &libyuv::kYuvI601Constants;
    case LYE_CS_BT601_FULL:
      return &libyuv::kYuvJPEGConstants;
    case LYE_CS_BT709_LIMITED:
      return &libyuv::kYuvH709Constants;
    case LYE_CS_BT709_FULL:
      return &libyuv::kYuvF709Constants;
    case LYE_CS_BT2020_LIMITED:
      return &libyuv::kYuv2020Constants;
    case LYE_CS_BT2020_FULL:
      return &libyuv::kYuvV2020Constants;
  }
  return nullptr;
}

// Maps LyeColorSpace to upstream libyuv public opaque ArgbConstants pointers
// (little-endian ARGB = memory B, G, R, A, matching libyuv::RGB24ToARGB /
// libyuv::RAWToARGB output).
inline const struct libyuv::ArgbConstants* GetLibyuvArgbConstants(
    LyeColorSpace color_space) {
  switch (color_space) {
    case LYE_CS_BT601_LIMITED:
      return &libyuv::kArgbI601Constants;
    case LYE_CS_BT601_FULL:
      return &libyuv::kArgbJPEGConstants;
    case LYE_CS_BT709_LIMITED:
      return &libyuv::kArgbH709Constants;
    case LYE_CS_BT709_FULL:
      return &libyuv::kArgbF709Constants;
    case LYE_CS_BT2020_LIMITED:
      return &libyuv::kArgbU2020Constants;
    case LYE_CS_BT2020_FULL:
      return &libyuv::kArgbV2020Constants;
  }
  return nullptr;
}

// Maps LyeColorSpace to upstream libyuv public opaque AbgrConstants pointers
// (little-endian ABGR = memory R, G, B, A, matching RAW channel order).
inline const struct libyuv::ArgbConstants* GetLibyuvAbgrConstants(
    LyeColorSpace color_space) {
  switch (color_space) {
    case LYE_CS_BT601_LIMITED:
      return &libyuv::kAbgrI601Constants;
    case LYE_CS_BT601_FULL:
      return &libyuv::kAbgrJPEGConstants;
    case LYE_CS_BT709_LIMITED:
      return &libyuv::kAbgrH709Constants;
    case LYE_CS_BT709_FULL:
      return &libyuv::kAbgrF709Constants;
    case LYE_CS_BT2020_LIMITED:
      return &libyuv::kAbgrU2020Constants;
    case LYE_CS_BT2020_FULL:
      return &libyuv::kAbgrV2020Constants;
  }
  return nullptr;
}

// Self-contained 16-byte packed 24-bit RGB24/RAW -> YUV fixed-point matrix
// matching upstream libyuv row_common.cc MAKEARGBCONSTANTS bit-for-bit:
//   Y = (c0 * rgb_to_y[0] + c1 * rgb_to_y[1] + c2 * rgb_to_y[2] + add_y) >> 8
//   U = (add_uv - (c0 * rgb_to_u[0] + c1 * rgb_to_u[1] + c2 * rgb_to_u[2])) >>
//   8 V = (add_uv - (c0 * rgb_to_v[0] + c1 * rgb_to_v[1] + c2 * rgb_to_v[2]))
//   >> 8
// Note: rgb_to_u and rgb_to_v store negated coefficients (-U, -V) so full-range
// 128 maps cleanly to int8_t(-128) and pairs directly with NEON subhn/vsubhn.
// Entire struct fits in a single 128-bit NEON load (vld1.8 {d24, d25}).
struct alignas(16) ExtRgbYuvConstants {
  uint8_t rgb_to_y[4];  // offset  0: {Y0, Y1, Y2, 0}
  int8_t rgb_to_u[4];   // offset  4: {-U0, -U1, -U2, 0}
  int8_t rgb_to_v[4];   // offset  8: {-V0, -V1, -V2, 0}
  uint16_t add_y;       // offset 12: 4224 (limited) or 128 (full)
  uint16_t add_uv;      // offset 14: 32768 (128 * 256)
};

static_assert(sizeof(ExtRgbYuvConstants) == 16,
              "ExtRgbYuvConstants size must be 16 bytes");
static_assert(offsetof(ExtRgbYuvConstants, rgb_to_y) == 0,
              "rgb_to_y must be at offset 0");
static_assert(offsetof(ExtRgbYuvConstants, rgb_to_u) == 4,
              "rgb_to_u must be at offset 4");
static_assert(offsetof(ExtRgbYuvConstants, rgb_to_v) == 8,
              "rgb_to_v must be at offset 8");
static_assert(offsetof(ExtRgbYuvConstants, add_y) == 12,
              "add_y must be at offset 12");
static_assert(offsetof(ExtRgbYuvConstants, add_uv) == 14,
              "add_uv must be at offset 14");

// Defines both RGB24 (memory B, G, R) and RAW (memory R, G, B) constant tables
// from a single ITU-R coefficient row matching libyuv MAKEARGBCONSTANTS.
#define LYE_MAKE_RGB_YUV_CONSTANTS(name, RY, GY, BY, RU, GU, BU, RV, GV, BV, \
                                   AY, AUV)                                  \
  static constexpr ExtRgbYuvConstants kExtRgb24##name##Constants = {         \
      {static_cast<uint8_t>(BY), static_cast<uint8_t>(GY),                   \
       static_cast<uint8_t>(RY), 0},                                         \
      {static_cast<int8_t>(-(BU)), static_cast<int8_t>(-(GU)),               \
       static_cast<int8_t>(-(RU)), 0},                                       \
      {static_cast<int8_t>(-(BV)), static_cast<int8_t>(-(GV)),               \
       static_cast<int8_t>(-(RV)), 0},                                       \
      static_cast<uint16_t>(AY),                                             \
      static_cast<uint16_t>(AUV)};                                           \
  static constexpr ExtRgbYuvConstants kExtRaw##name##Constants = {           \
      {static_cast<uint8_t>(RY), static_cast<uint8_t>(GY),                   \
       static_cast<uint8_t>(BY), 0},                                         \
      {static_cast<int8_t>(-(RU)), static_cast<int8_t>(-(GU)),               \
       static_cast<int8_t>(-(BU)), 0},                                       \
      {static_cast<int8_t>(-(RV)), static_cast<int8_t>(-(GV)),               \
       static_cast<int8_t>(-(BV)), 0},                                       \
      static_cast<uint16_t>(AY),                                             \
      static_cast<uint16_t>(AUV)};

LYE_MAKE_RGB_YUV_CONSTANTS(I601,
                           66,
                           129,
                           25,
                           -38,
                           -74,
                           112,
                           112,
                           -94,
                           -18,
                           4224,
                           32768)
LYE_MAKE_RGB_YUV_CONSTANTS(JPEG,
                           77,
                           150,
                           29,
                           -43,
                           -85,
                           128,
                           128,
                           -107,
                           -21,
                           128,
                           32768)
LYE_MAKE_RGB_YUV_CONSTANTS(H709,
                           47,
                           157,
                           16,
                           -26,
                           -86,
                           112,
                           112,
                           -102,
                           -10,
                           4224,
                           32768)
LYE_MAKE_RGB_YUV_CONSTANTS(F709,
                           54,
                           183,
                           19,
                           -29,
                           -99,
                           128,
                           128,
                           -116,
                           -12,
                           128,
                           32768)
LYE_MAKE_RGB_YUV_CONSTANTS(U2020,
                           59,
                           148,
                           13,
                           -31,
                           -81,
                           112,
                           112,
                           -103,
                           -9,
                           4224,
                           32768)
LYE_MAKE_RGB_YUV_CONSTANTS(V2020,
                           67,
                           174,
                           15,
                           -36,
                           -92,
                           128,
                           128,
                           -118,
                           -10,
                           128,
                           32768)

#undef LYE_MAKE_RGB_YUV_CONSTANTS

inline const ExtRgbYuvConstants* GetExtRgb24YuvConstants(
    LyeColorSpace color_space) {
  switch (color_space) {
    case LYE_CS_BT601_LIMITED:
      return &kExtRgb24I601Constants;
    case LYE_CS_BT601_FULL:
      return &kExtRgb24JPEGConstants;
    case LYE_CS_BT709_LIMITED:
      return &kExtRgb24H709Constants;
    case LYE_CS_BT709_FULL:
      return &kExtRgb24F709Constants;
    case LYE_CS_BT2020_LIMITED:
      return &kExtRgb24U2020Constants;
    case LYE_CS_BT2020_FULL:
      return &kExtRgb24V2020Constants;
  }
  return nullptr;
}

inline const ExtRgbYuvConstants* GetExtRawYuvConstants(
    LyeColorSpace color_space) {
  switch (color_space) {
    case LYE_CS_BT601_LIMITED:
      return &kExtRawI601Constants;
    case LYE_CS_BT601_FULL:
      return &kExtRawJPEGConstants;
    case LYE_CS_BT709_LIMITED:
      return &kExtRawH709Constants;
    case LYE_CS_BT709_FULL:
      return &kExtRawF709Constants;
    case LYE_CS_BT2020_LIMITED:
      return &kExtRawU2020Constants;
    case LYE_CS_BT2020_FULL:
      return &kExtRawV2020Constants;
  }
  return nullptr;
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LIBYUV_EXT_SRC_COLOR_CONSTANTS_H_
