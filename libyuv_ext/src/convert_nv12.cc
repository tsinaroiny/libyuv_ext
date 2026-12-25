#include "libyuv_ext/convert_nv12.h"

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert.h"
#include "libyuv/convert_from.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"

#include "color_constants.h"
#include "kernels.h"

namespace {

using libyuv_ext::internal::ExtRgbYuvConstants;
using libyuv_ext::internal::IsForceScalarC;
using libyuv_ext::internal::IsValidDimensions;
using libyuv_ext::internal::NormalizeVerticalFlip;

// Runs a row-based 24-bit RGB24/RAW -> NV12 loop using the selected Y and UV
// row kernels (either scalar C or 1-step ARM64/ARM32 NEON st2/vst2.8).
int RunRgbToNV12RowLoop(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_y,
    int dst_stride_y,
    uint8_t* dst_uv,
    int dst_stride_uv,
    const ExtRgbYuvConstants* rgbconstants,
    int width,
    int height,
    void (*RGBToYRow)(const uint8_t* src_rgb,
                      uint8_t* dst_y,
                      const ExtRgbYuvConstants* rgbconstants,
                      int width),
    void (*RGBToNV12UVRow)(const uint8_t* src_rgb,
                           int src_stride_rgb,
                           uint8_t* dst_uv,
                           const ExtRgbYuvConstants* rgbconstants,
                           int width)) {
  NormalizeVerticalFlip(src_rgb, src_stride_rgb, height);
  for (int y = 0; y < height - 1; y += 2) {
    RGBToNV12UVRow(src_rgb, src_stride_rgb, dst_uv, rgbconstants, width);
    RGBToYRow(src_rgb, dst_y, rgbconstants, width);
    RGBToYRow(src_rgb + static_cast<ptrdiff_t>(src_stride_rgb),
              dst_y + static_cast<ptrdiff_t>(dst_stride_y), rgbconstants,
              width);
    src_rgb += static_cast<ptrdiff_t>(src_stride_rgb) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_uv += dst_stride_uv;
  }
  if (height & 1) {
    RGBToNV12UVRow(src_rgb, 0, dst_uv, rgbconstants, width);
    RGBToYRow(src_rgb, dst_y, rgbconstants, width);
  }
  return 0;
}

int RunUYVYToNV12RowLoop(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int dst_stride_uv,
                         int width,
                         int height,
                         void (*UYVYToYRow)(const uint8_t* src_uyvy,
                                            uint8_t* dst_y,
                                            int width),
                         void (*UYVYToNVUVRow)(const uint8_t* src_uyvy,
                                               int src_stride_uyvy,
                                               uint8_t* dst_uv,
                                               int width)) {
  NormalizeVerticalFlip(src_uyvy, src_stride_uyvy, height);
  for (int y = 0; y < height - 1; y += 2) {
    UYVYToYRow(src_uyvy, dst_y, width);
    UYVYToYRow(src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy),
               dst_y + static_cast<ptrdiff_t>(dst_stride_y), width);
    UYVYToNVUVRow(src_uyvy, src_stride_uyvy, dst_uv, width);
    src_uyvy += static_cast<ptrdiff_t>(src_stride_uyvy) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_uv += dst_stride_uv;
  }
  if (height & 1) {
    UYVYToYRow(src_uyvy, dst_y, width);
    UYVYToNVUVRow(src_uyvy, 0, dst_uv, width);
  }
  return 0;
}

}  // namespace

extern "C" {

// ============================================================================
// YUV / I400 / J400 -> NV12 (layout / subsampling conversions)
// ============================================================================

LYE_API
int lye_NV12Copy(const uint8_t* src_y,
                 int src_stride_y,
                 const uint8_t* src_uv,
                 int src_stride_uv,
                 uint8_t* dst_y,
                 int dst_stride_y,
                 uint8_t* dst_uv,
                 int dst_stride_uv,
                 int width,
                 int height) {
  if (!src_y || !src_uv || !dst_y || !dst_uv ||
      !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step SIMD copy.
  return libyuv::NV12Copy(src_y, src_stride_y, src_uv, src_stride_uv, dst_y,
                          dst_stride_y, dst_uv, dst_stride_uv, width, height);
}

LYE_API
int lye_NV21ToNV12(const uint8_t* src_y,
                   int src_stride_y,
                   const uint8_t* src_vu,
                   int src_stride_vu,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height) {
  if ((!src_y && dst_y) || !src_vu || !dst_uv ||
      !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Symmetric U <-> V byte swap via upstream NV12ToNV21.
  return libyuv::NV12ToNV21(src_y, src_stride_y, src_vu, src_stride_vu, dst_y,
                            dst_stride_y, dst_uv, dst_stride_uv, width, height);
}

LYE_API
int lye_I420ToNV12(const uint8_t* src_y,
                   int src_stride_y,
                   const uint8_t* src_u,
                   int src_stride_u,
                   const uint8_t* src_v,
                   int src_stride_v,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height) {
  if ((!src_y && dst_y) || !src_u || !src_v || !dst_uv ||
      !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step SIMD (CopyPlane + MergeUVPlane).
  return libyuv::I420ToNV12(src_y, src_stride_y, src_u, src_stride_u, src_v,
                            src_stride_v, dst_y, dst_stride_y, dst_uv,
                            dst_stride_uv, width, height);
}

LYE_API
int lye_YUY2ToNV12(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height) {
  if (!src_yuy2 || !dst_y || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step zero-malloc SIMD.
  return libyuv::YUY2ToNV12(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y,
                            dst_uv, dst_stride_uv, width, height);
}

LYE_API
int lye_UYVYToNV12(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height) {
  if (!src_uyvy || !dst_y || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
  if (IsForceScalarC()) {
    return RunUYVYToNV12RowLoop(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                                dst_uv, dst_stride_uv, width, height,
                                libyuv_ext::internal::UYVYToYRow_C,
                                libyuv_ext::internal::UYVYToNVUVRow_C);
  }
#if defined(LYE_HAS_NEON_KERNELS)
  // Tier 2: Zero-malloc 1-step ARM64/ARM32 NEON ld2 + urhadd/vrhadd.
  // Eliminates upstream UYVYToNV12's heap scratch buffer and extra Y memcpy.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    void (*UYVYToYRow)(const uint8_t*, uint8_t*, int) =
        libyuv_ext::internal::UYVYToYRow_Any_NEON;
    void (*UYVYToNVUVRow)(const uint8_t*, int, uint8_t*, int) =
        libyuv_ext::internal::UYVYToNVUVRow_Any_NEON;
    if (libyuv_ext::internal::IsAlignedTo(width, 16)) {
      UYVYToYRow = libyuv_ext::internal::UYVYToYRow_NEON;
      UYVYToNVUVRow = libyuv_ext::internal::UYVYToNVUVRow_NEON;
    }
    return RunUYVYToNV12RowLoop(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                                dst_uv, dst_stride_uv, width, height,
                                UYVYToYRow, UYVYToNVUVRow);
  }
#endif
  // Tier 1: Direct upstream SIMD on x86_64 / RVV / LSX / LASX.
  return libyuv::UYVYToNV12(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                            dst_uv, dst_stride_uv, width, height);
}

LYE_API
int lye_I400ToNV12(const uint8_t* src_y,
                   int src_stride_y,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   int width,
                   int height) {
  if ((!src_y && dst_y) || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_I400TONV12)
  return libyuv::I400ToNV12(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                            dst_stride_uv, width, height);
#else
  // Tier 1: Neutral chroma (U = V = 128) is byte-identical between NV12 and
  // NV21; upstream I400ToNV21 performs CopyPlane(Y) + SetPlane(UV, 128).
  return libyuv::I400ToNV21(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                            dst_stride_uv, width, height);
#endif
}

LYE_API
int lye_J400ToJNV12(const uint8_t* src_y,
                    int src_stride_y,
                    uint8_t* dst_y,
                    int dst_stride_y,
                    uint8_t* dst_uv,
                    int dst_stride_uv,
                    int width,
                    int height) {
  // Matches libyuv's J400ToJ420 semantics: copies full-range Y verbatim and
  // fills chroma plane with neutral 128.
  return lye_I400ToNV12(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                        dst_stride_uv, width, height);
}

// ============================================================================
// RGB24 / RAW -> NV12 (full 6 color space matrix support)
// ============================================================================

LYE_API
int lye_RGB24ToNV12Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_uv,
                          int dst_stride_uv,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
  const ExtRgbYuvConstants* rgbconstants =
      libyuv_ext::internal::GetExtRgb24YuvConstants(color_space);
  if (!rgbconstants) {
    return -1;
  }
  if (IsForceScalarC()) {
    return RunRgbToNV12RowLoop(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, rgbconstants, width,
                               height, libyuv_ext::internal::RGBToYRow_C,
                               libyuv_ext::internal::RGBToNV12UVRow_C);
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TONV12MATRIX)
  return libyuv::RGB24ToNV12Matrix(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space), width, height);
#elif defined(LYE_HAS_NEON_KERNELS)
  // Tier 2: True 1-step zero-malloc ARM64/ARM32 NEON ld3 + st2/vst2.8 across
  // all 6 color spaces (avoids upstream row_u/row_v heap allocation and
  // MergeUVRow second pass).
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
#if defined(__aarch64__)
    constexpr int kYVectorWidth = 16;
#else
    constexpr int kYVectorWidth = 8;
#endif
    void (*RGBToYRow)(const uint8_t*, uint8_t*, const ExtRgbYuvConstants*,
                      int) = libyuv_ext::internal::RGBToYRow_Any_NEON;
    void (*RGBToNV12UVRow)(const uint8_t*, int, uint8_t*,
                           const ExtRgbYuvConstants*, int) =
        libyuv_ext::internal::RGBToNV12UVRow_Any_NEON;
    if (libyuv_ext::internal::IsAlignedTo(width, kYVectorWidth)) {
      RGBToYRow = libyuv_ext::internal::RGBToYRow_NEON;
    }
    if (libyuv_ext::internal::IsAlignedTo(width, 16)) {
      RGBToNV12UVRow = libyuv_ext::internal::RGBToNV12UVRow_NEON;
    }
    return RunRgbToNV12RowLoop(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, rgbconstants, width,
                               height, RGBToYRow, RGBToNV12UVRow);
  }
#endif
  // Tier 1 (BT.601 limited) + Tier 3 zero-malloc L1 strip pipeline (x86_64).
  if (color_space == LYE_CS_BT601_LIMITED) {
    return libyuv::RGB24ToNV12(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, width, height);
  }
  return libyuv_ext::internal::StripRGB24ToNV(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space), width, height,
      /*is_nv21=*/false);
}

LYE_API
int lye_RAWToNV12Matrix(const uint8_t* src_raw,
                        int src_stride_raw,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int dst_stride_uv,
                        LyeColorSpace color_space,
                        int width,
                        int height) {
  if (!src_raw || !dst_y || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
  const ExtRgbYuvConstants* rgbconstants =
      libyuv_ext::internal::GetExtRawYuvConstants(color_space);
  if (!rgbconstants) {
    return -1;
  }
  if (IsForceScalarC()) {
    return RunRgbToNV12RowLoop(src_raw, src_stride_raw, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, rgbconstants, width,
                               height, libyuv_ext::internal::RGBToYRow_C,
                               libyuv_ext::internal::RGBToNV12UVRow_C);
  }
#if defined(LYE_HAS_UPSTREAM_RAWTONV12MATRIX)
  return libyuv::RAWToNV12Matrix(
      src_raw, src_stride_raw, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      libyuv_ext::internal::GetLibyuvAbgrConstants(color_space), width, height);
#elif defined(LYE_HAS_NEON_KERNELS)
  // Tier 2: True 1-step zero-malloc ARM64/ARM32 NEON ld3 + st2/vst2.8 across
  // all 6 color spaces using RAW-ordered coefficient table.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
#if defined(__aarch64__)
    constexpr int kYVectorWidth = 16;
#else
    constexpr int kYVectorWidth = 8;
#endif
    void (*RGBToYRow)(const uint8_t*, uint8_t*, const ExtRgbYuvConstants*,
                      int) = libyuv_ext::internal::RGBToYRow_Any_NEON;
    void (*RGBToNV12UVRow)(const uint8_t*, int, uint8_t*,
                           const ExtRgbYuvConstants*, int) =
        libyuv_ext::internal::RGBToNV12UVRow_Any_NEON;
    if (libyuv_ext::internal::IsAlignedTo(width, kYVectorWidth)) {
      RGBToYRow = libyuv_ext::internal::RGBToYRow_NEON;
    }
    if (libyuv_ext::internal::IsAlignedTo(width, 16)) {
      RGBToNV12UVRow = libyuv_ext::internal::RGBToNV12UVRow_NEON;
    }
    return RunRgbToNV12RowLoop(src_raw, src_stride_raw, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, rgbconstants, width,
                               height, RGBToYRow, RGBToNV12UVRow);
  }
#endif
  // Tier 3: Zero-malloc 2-row L1 strip pipeline (x86 AVX2 / AVX-512, RVV).
  return libyuv_ext::internal::StripRAWToNV12(
      src_raw, src_stride_raw, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space), width, height);
}

LYE_API
int lye_ConvertToNV12(const LyeConstPlanes* src_planes,
                      LyePixelFormat src_format,
                      LyeColorSpace color_space,
                      uint8_t* dst_y,
                      int dst_stride_y,
                      uint8_t* dst_uv,
                      int dst_stride_uv,
                      int width,
                      int height) {
  if (!src_planes || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
  switch (src_format) {
    case LYE_FMT_NV12:
      return lye_NV12Copy(src_planes->data[0], src_planes->stride[0],
                          src_planes->data[1], src_planes->stride[1], dst_y,
                          dst_stride_y, dst_uv, dst_stride_uv, width, height);
    case LYE_FMT_NV21:
      return lye_NV21ToNV12(src_planes->data[0], src_planes->stride[0],
                            src_planes->data[1], src_planes->stride[1], dst_y,
                            dst_stride_y, dst_uv, dst_stride_uv, width, height);
    case LYE_FMT_I420:
      return lye_I420ToNV12(src_planes->data[0], src_planes->stride[0],
                            src_planes->data[1], src_planes->stride[1],
                            src_planes->data[2], src_planes->stride[2], dst_y,
                            dst_stride_y, dst_uv, dst_stride_uv, width, height);
    case LYE_FMT_YUY2:
      return lye_YUY2ToNV12(src_planes->data[0], src_planes->stride[0], dst_y,
                            dst_stride_y, dst_uv, dst_stride_uv, width, height);
    case LYE_FMT_UYVY:
      return lye_UYVYToNV12(src_planes->data[0], src_planes->stride[0], dst_y,
                            dst_stride_y, dst_uv, dst_stride_uv, width, height);
    case LYE_FMT_I400:
      return lye_I400ToNV12(src_planes->data[0], src_planes->stride[0], dst_y,
                            dst_stride_y, dst_uv, dst_stride_uv, width, height);
    case LYE_FMT_J400:
      return lye_J400ToJNV12(src_planes->data[0], src_planes->stride[0], dst_y,
                             dst_stride_y, dst_uv, dst_stride_uv, width,
                             height);
    case LYE_FMT_RAW:
      return lye_RAWToNV12Matrix(src_planes->data[0], src_planes->stride[0],
                                 dst_y, dst_stride_y, dst_uv, dst_stride_uv,
                                 color_space, width, height);
    case LYE_FMT_RGB24:
      return lye_RGB24ToNV12Matrix(src_planes->data[0], src_planes->stride[0],
                                   dst_y, dst_stride_y, dst_uv, dst_stride_uv,
                                   color_space, width, height);
  }
  return -1;
}

}  // extern "C"
