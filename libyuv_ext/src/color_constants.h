#ifndef LIBYUV_EXT_SRC_COLOR_CONSTANTS_H_
#define LIBYUV_EXT_SRC_COLOR_CONSTANTS_H_

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"

namespace libyuv_ext {
namespace internal {

// Self-contained YUV -> RGB24 2.14 fixed-point matrix representation for C,
// ARM NEON/SVE2, and x86 SSSE3/AVX2/AVX-512 kernels. Decoupled from libyuv's
// private row.h struct layout so upstream internal refactors cannot break
// libyuv_ext ABI or assembly.
//
// Offsets:
//   0   : uv_coeff[16]        (ARM/C: {UB, VR, UG, VG, ...})
//   16  : rgb_coeff_bias[8]   (ARM/C: {YG, BB, BG, BR, YB, 0, 0, 0})
//   32  : uv_to_b[32]         (x86:   {UB, 0} x 16)
//   64  : uv_to_g[32]         (x86:   {UG, VG} x 16)
//   96  : uv_to_r[32]         (x86:   {0, VR} x 16)
//   128 : y_to_rgb[16]        (x86:   {YG} x 16)
//   160 : y_bias_to_rgb[16]   (x86:   {YB} x 16)
struct alignas(64) ExtYuvConstants {
  uint8_t uv_coeff[16];
  uint16_t rgb_coeff_bias[8];
  uint8_t uv_to_b[32];
  uint8_t uv_to_g[32];
  uint8_t uv_to_r[32];
  int16_t y_to_rgb[16];
  int16_t y_bias_to_rgb[16];
};

static_assert(sizeof(ExtYuvConstants) == 192,
              "ExtYuvConstants size must be 192 bytes");
static_assert(offsetof(ExtYuvConstants, uv_coeff) == 0,
              "uv_coeff must be at offset 0");
static_assert(offsetof(ExtYuvConstants, rgb_coeff_bias) == 16,
              "rgb_coeff_bias must be at offset 16");
static_assert(offsetof(ExtYuvConstants, uv_to_b) == 32,
              "uv_to_b must be at offset 32");
static_assert(offsetof(ExtYuvConstants, uv_to_g) == 64,
              "uv_to_g must be at offset 64");
static_assert(offsetof(ExtYuvConstants, uv_to_r) == 96,
              "uv_to_r must be at offset 96");
static_assert(offsetof(ExtYuvConstants, y_to_rgb) == 128,
              "y_to_rgb must be at offset 128");
static_assert(offsetof(ExtYuvConstants, y_bias_to_rgb) == 160,
              "y_bias_to_rgb must be at offset 160");

#define LYE_REP16_PAIR(a, b)                                                 \
  (a), (b), (a), (b), (a), (b), (a), (b), (a), (b), (a), (b), (a), (b), (a), \
      (b), (a), (b), (a), (b), (a), (b), (a), (b), (a), (b), (a), (b), (a),  \
      (b), (a), (b)

#define LYE_REP16_I16(v)                                                     \
  static_cast<int16_t>(v), static_cast<int16_t>(v), static_cast<int16_t>(v), \
      static_cast<int16_t>(v), static_cast<int16_t>(v),                      \
      static_cast<int16_t>(v), static_cast<int16_t>(v),                      \
      static_cast<int16_t>(v), static_cast<int16_t>(v),                      \
      static_cast<int16_t>(v), static_cast<int16_t>(v),                      \
      static_cast<int16_t>(v), static_cast<int16_t>(v),                      \
      static_cast<int16_t>(v), static_cast<int16_t>(v),                      \
      static_cast<int16_t>(v)

#define LYE_YUV_CONSTANTS_BODY(YG, YB, UB, UG, VG, VR)                        \
  {                                                                           \
    {static_cast<uint8_t>(UB),                                                \
     static_cast<uint8_t>(VR),                                                \
     static_cast<uint8_t>(UG),                                                \
     static_cast<uint8_t>(VG),                                                \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0,                                                                       \
     0},                                                                      \
        {static_cast<uint16_t>(YG),                                           \
         static_cast<uint16_t>((UB) * 128 - (YB)),                            \
         static_cast<uint16_t>((UG) * 128 + (VG) * 128 + (YB)),               \
         static_cast<uint16_t>((VR) * 128 - (YB)),                            \
         static_cast<uint16_t>(YB),                                           \
         0,                                                                   \
         0,                                                                   \
         0},                                                                  \
        {LYE_REP16_PAIR(static_cast<uint8_t>(UB), 0)},                        \
        {LYE_REP16_PAIR(static_cast<uint8_t>(UG), static_cast<uint8_t>(VG))}, \
        {LYE_REP16_PAIR(0, static_cast<uint8_t>(VR))}, {LYE_REP16_I16(YG)}, { \
      LYE_REP16_I16(YB)                                                       \
    }                                                                         \
  }

#define LYE_MAKE_YUV_CONSTANTS(name, YG, YB, UB, UG, VG, VR)  \
  static constexpr ExtYuvConstants kExtYuv##name##Constants = \
      LYE_YUV_CONSTANTS_BODY(YG, YB, UB, UG, VG, VR);         \
  static constexpr ExtYuvConstants kExtYvu##name##Constants = \
      LYE_YUV_CONSTANTS_BODY(YG, YB, VR, VG, UG, UB);

// Exact UNLIMITED_DATA fixed-point coefficients matching upstream libyuv
// source/row_common.cc MAKEYUVCONSTANTS.
LYE_MAKE_YUV_CONSTANTS(I601, 18997, -1160, 129, 25, 52, 102)
LYE_MAKE_YUV_CONSTANTS(JPEG, 16320, 32, 113, 22, 46, 90)
LYE_MAKE_YUV_CONSTANTS(H709, 18997, -1160, 135, 14, 34, 115)
LYE_MAKE_YUV_CONSTANTS(F709, 16320, 32, 119, 12, 30, 101)
LYE_MAKE_YUV_CONSTANTS(2020, 19003, -1160, 137, 12, 42, 107)
LYE_MAKE_YUV_CONSTANTS(V2020, 16320, 32, 120, 11, 37, 94)

#undef LYE_MAKE_YUV_CONSTANTS
#undef LYE_YUV_CONSTANTS_BODY
#undef LYE_REP16_I16
#undef LYE_REP16_PAIR

// Maps public libyuv YuvConstants pointers to self-contained ExtYuvConstants.
inline const ExtYuvConstants* LookupExtYuvConstants(
    const struct libyuv::YuvConstants* yuvconstants) {
  if (yuvconstants == &libyuv::kYuvI601Constants) {
    return &kExtYuvI601Constants;
  }
  if (yuvconstants == &libyuv::kYuvJPEGConstants) {
    return &kExtYuvJPEGConstants;
  }
  if (yuvconstants == &libyuv::kYuvH709Constants) {
    return &kExtYuvH709Constants;
  }
  if (yuvconstants == &libyuv::kYuvF709Constants) {
    return &kExtYuvF709Constants;
  }
  if (yuvconstants == &libyuv::kYuv2020Constants) {
    return &kExtYuv2020Constants;
  }
  if (yuvconstants == &libyuv::kYuvV2020Constants) {
    return &kExtYuvV2020Constants;
  }
  if (yuvconstants == &libyuv::kYvuI601Constants) {
    return &kExtYvuI601Constants;
  }
  if (yuvconstants == &libyuv::kYvuJPEGConstants) {
    return &kExtYvuJPEGConstants;
  }
  if (yuvconstants == &libyuv::kYvuH709Constants) {
    return &kExtYvuH709Constants;
  }
  if (yuvconstants == &libyuv::kYvuF709Constants) {
    return &kExtYvuF709Constants;
  }
  if (yuvconstants == &libyuv::kYvu2020Constants) {
    return &kExtYvu2020Constants;
  }
  if (yuvconstants == &libyuv::kYvuV2020Constants) {
    return &kExtYvuV2020Constants;
  }
  return nullptr;
}

// Self-contained packed 24-bit RGB24/RAW -> YUV fixed-point matrix matching
// upstream libyuv source/row_common.cc MAKEARGBCONSTANTS bit-for-bit:
//   Y = (c0 * rgb_to_y[0] + c1 * rgb_to_y[1] + c2 * rgb_to_y[2] + add_y) >> 8
//   U = (add_uv - (c0 * rgb_to_u[0] + c1 * rgb_to_u[1] + c2 * rgb_to_u[2])) >>
//   8 V = (add_uv - (c0 * rgb_to_v[0] + c1 * rgb_to_v[1] + c2 * rgb_to_v[2]))
//   >> 8
//
// Offsets:
//   0   : rgb_to_y[4]         (ARM/C: {Y0, Y1, Y2, 0})
//   4   : rgb_to_u[4]         (ARM/C: {-U0, -U1, -U2, 0})
//   8   : rgb_to_v[4]         (ARM/C: {-V0, -V1, -V2, 0})
//   12  : add_y               (ARM/C: 4224 or 128)
//   14  : add_uv              (ARM/C: 32768)
//   32  : x86_rgb_to_y[32]    (x86:   {Y0, Y1, Y2, 0} x 8)
//   64  : x86_rgb_to_u[32]    (x86:   {-U0, -U1, -U2, 0} x 8)
//   96  : x86_rgb_to_v[32]    (x86:   {-V0, -V1, -V2, 0} x 8)
//   128 : x86_add_y[16]       (x86:   {AY} x 16)
//   160 : x86_add_uv[16]      (x86:   {AUV} x 16)
struct alignas(64) ExtRgbYuvConstants {
  uint8_t rgb_to_y[4];
  int8_t rgb_to_u[4];
  int8_t rgb_to_v[4];
  uint16_t add_y;
  uint16_t add_uv;
  uint8_t pad_[16];
  uint8_t x86_rgb_to_y[32];
  int8_t x86_rgb_to_u[32];
  int8_t x86_rgb_to_v[32];
  uint16_t x86_add_y[16];
  uint16_t x86_add_uv[16];
};

static_assert(sizeof(ExtRgbYuvConstants) == 192,
              "ExtRgbYuvConstants size must be 192 bytes");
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
static_assert(offsetof(ExtRgbYuvConstants, x86_rgb_to_y) == 32,
              "x86_rgb_to_y must be at offset 32");
static_assert(offsetof(ExtRgbYuvConstants, x86_rgb_to_u) == 64,
              "x86_rgb_to_u must be at offset 64");
static_assert(offsetof(ExtRgbYuvConstants, x86_rgb_to_v) == 96,
              "x86_rgb_to_v must be at offset 96");
static_assert(offsetof(ExtRgbYuvConstants, x86_add_y) == 128,
              "x86_add_y must be at offset 128");
static_assert(offsetof(ExtRgbYuvConstants, x86_add_uv) == 160,
              "x86_add_uv must be at offset 160");

#define LYE_REP8_QUAD(a, b, c, d)                                            \
  (a), (b), (c), (d), (a), (b), (c), (d), (a), (b), (c), (d), (a), (b), (c), \
      (d), (a), (b), (c), (d), (a), (b), (c), (d), (a), (b), (c), (d), (a),  \
      (b), (c), (d)

#define LYE_REP16_U16(v)                                  \
  static_cast<uint16_t>(v), static_cast<uint16_t>(v),     \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v), \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v), \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v), \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v), \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v), \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v), \
      static_cast<uint16_t>(v), static_cast<uint16_t>(v)

#define LYE_RGB_YUV_BODY(Y0, Y1, Y2, U0, U1, U2, V0, V1, V2, AY, AUV)      \
  {                                                                        \
    {static_cast<uint8_t>(Y0), static_cast<uint8_t>(Y1),                   \
     static_cast<uint8_t>(Y2), 0},                                         \
        {static_cast<int8_t>(U0), static_cast<int8_t>(U1),                 \
         static_cast<int8_t>(U2), 0},                                      \
        {static_cast<int8_t>(V0), static_cast<int8_t>(V1),                 \
         static_cast<int8_t>(V2), 0},                                      \
        static_cast<uint16_t>(AY), static_cast<uint16_t>(AUV), {0},        \
        {LYE_REP8_QUAD(static_cast<uint8_t>(Y0), static_cast<uint8_t>(Y1), \
                       static_cast<uint8_t>(Y2), 0)},                      \
        {LYE_REP8_QUAD(static_cast<int8_t>(U0), static_cast<int8_t>(U1),   \
                       static_cast<int8_t>(U2), 0)},                       \
        {LYE_REP8_QUAD(static_cast<int8_t>(V0), static_cast<int8_t>(V1),   \
                       static_cast<int8_t>(V2), 0)},                       \
        {LYE_REP16_U16(AY)}, {                                             \
      LYE_REP16_U16(AUV)                                                   \
    }                                                                      \
  }

// Defines UV-order and VU-order tables for both kArgb* (BGR) and kAbgr* (RGB).
#define LYE_MAKE_RGB_YUV_CONSTANTS(name, RY, GY, BY, RU, GU, BU, RV, GV, BV, \
                                   AY, AUV)                                  \
  static constexpr ExtRgbYuvConstants kExtArgb##name##Constants =            \
      LYE_RGB_YUV_BODY(BY, GY, RY, -(BU), -(GU), -(RU), -(BV), -(GV), -(RV), \
                       AY, AUV);                                             \
  static constexpr ExtRgbYuvConstants kExtArgb##name##VuConstants =          \
      LYE_RGB_YUV_BODY(BY, GY, RY, -(BV), -(GV), -(RV), -(BU), -(GU), -(RU), \
                       AY, AUV);                                             \
  static constexpr ExtRgbYuvConstants kExtAbgr##name##Constants =            \
      LYE_RGB_YUV_BODY(RY, GY, BY, -(RU), -(GU), -(BU), -(RV), -(GV), -(BV), \
                       AY, AUV);                                             \
  static constexpr ExtRgbYuvConstants kExtAbgr##name##VuConstants =          \
      LYE_RGB_YUV_BODY(RY, GY, BY, -(RV), -(GV), -(BV), -(RU), -(GU), -(BU), \
                       AY, AUV);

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
#undef LYE_RGB_YUV_BODY
#undef LYE_REP16_U16
#undef LYE_REP8_QUAD

// Maps public libyuv ArgbConstants pointers (kArgb* / kAbgr*) to
// self-contained ExtRgbYuvConstants. When swap_uv is true, returns the
// VU-swapped table so RGBToNV12UVRow directly produces NV21 interleaved VU.
inline const ExtRgbYuvConstants* LookupExtRgbYuvConstants(
    const struct libyuv::ArgbConstants* argbconstants,
    bool swap_uv = false) {
  if (argbconstants == &libyuv::kArgbI601Constants) {
    return swap_uv ? &kExtArgbI601VuConstants : &kExtArgbI601Constants;
  }
  if (argbconstants == &libyuv::kArgbJPEGConstants) {
    return swap_uv ? &kExtArgbJPEGVuConstants : &kExtArgbJPEGConstants;
  }
  if (argbconstants == &libyuv::kArgbH709Constants) {
    return swap_uv ? &kExtArgbH709VuConstants : &kExtArgbH709Constants;
  }
  if (argbconstants == &libyuv::kArgbF709Constants) {
    return swap_uv ? &kExtArgbF709VuConstants : &kExtArgbF709Constants;
  }
  if (argbconstants == &libyuv::kArgbU2020Constants) {
    return swap_uv ? &kExtArgbU2020VuConstants : &kExtArgbU2020Constants;
  }
  if (argbconstants == &libyuv::kArgbV2020Constants) {
    return swap_uv ? &kExtArgbV2020VuConstants : &kExtArgbV2020Constants;
  }
  if (argbconstants == &libyuv::kAbgrI601Constants) {
    return swap_uv ? &kExtAbgrI601VuConstants : &kExtAbgrI601Constants;
  }
  if (argbconstants == &libyuv::kAbgrJPEGConstants) {
    return swap_uv ? &kExtAbgrJPEGVuConstants : &kExtAbgrJPEGConstants;
  }
  if (argbconstants == &libyuv::kAbgrH709Constants) {
    return swap_uv ? &kExtAbgrH709VuConstants : &kExtAbgrH709Constants;
  }
  if (argbconstants == &libyuv::kAbgrF709Constants) {
    return swap_uv ? &kExtAbgrF709VuConstants : &kExtAbgrF709Constants;
  }
  if (argbconstants == &libyuv::kAbgrU2020Constants) {
    return swap_uv ? &kExtAbgrU2020VuConstants : &kExtAbgrU2020Constants;
  }
  if (argbconstants == &libyuv::kAbgrV2020Constants) {
    return swap_uv ? &kExtAbgrV2020VuConstants : &kExtAbgrV2020Constants;
  }
  return nullptr;
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LIBYUV_EXT_SRC_COLOR_CONSTANTS_H_
