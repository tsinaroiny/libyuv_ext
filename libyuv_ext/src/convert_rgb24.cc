#include "libyuv_ext/convert_rgb24.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include <atomic>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv/version.h"

#include "color_constants.h"
#include "kernels.h"

namespace {

std::atomic<int> g_force_scalar_c{0};

inline bool IsValidDimensions(int width, int height) {
  return width > 0 && width <= INT_MAX / 4 && height != 0 && height != INT_MIN;
}

#if defined(LYE_HAS_NEON_KERNELS)
inline bool IsAlignedTo(int value, int alignment) {
  return (value & (alignment - 1)) == 0;
}
#endif

// Normalizes negative height (vertical flip) by inverting source pointer and
// stride, matching libyuv's YUY2ToARGBMatrix / RGB24ToI420 convention.
inline void NormalizeVerticalFlip(const uint8_t*& src_ptr,
                                  int& src_stride,
                                  int& height) {
  if (height < 0) {
    height = -height;
    src_ptr += static_cast<ptrdiff_t>(height - 1) * src_stride;
    src_stride = -src_stride;
  }
}

// Coalesces contiguous 2D rows into a single 1D scanline when both source and
// destination have zero row padding (and even width for packed 4:2:2 formats).
inline void CoalesceContiguousRows(int& src_stride,
                                   int& dst_stride,
                                   int& width,
                                   int& height,
                                   int src_bytes_per_pixel,
                                   int dst_bytes_per_pixel,
                                   bool require_even_width) {
  if (require_even_width && (width & 1) != 0) {
    return;
  }
  if (src_stride == width * src_bytes_per_pixel &&
      dst_stride == width * dst_bytes_per_pixel &&
      static_cast<ptrdiff_t>(width) * height <= INT_MAX / 4) {
    width *= height;
    height = 1;
    src_stride = 0;
    dst_stride = 0;
  }
}

#if defined(LYE_HAS_NEON_KERNELS)
using YuvRowToRGB24Fn =
    void (*)(const uint8_t* src_row,
             uint8_t* dst_rgb24,
             const libyuv_ext::internal::ExtYuvConstants* yuvconstants,
             int width);
#endif

}  // namespace

extern "C" {

// ============================================================================
// Forward conversions: YUV / I400 / J400 / RAW -> RGB24 (bgr in memory)
// ============================================================================

LYE_API
int lye_NV12ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          const uint8_t* src_uv,
                          int src_stride_uv,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_y || !src_uv || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::YuvConstants* yuvconstants =
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space);
  if (!yuvconstants) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step SIMD.
  return libyuv::NV12ToRGB24Matrix(src_y, src_stride_y, src_uv, src_stride_uv,
                                   dst_rgb24, dst_stride_rgb24, yuvconstants,
                                   width, height);
}

LYE_API
int lye_NV21ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          const uint8_t* src_vu,
                          int src_stride_vu,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_y || !src_vu || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::YuvConstants* yuvconstants =
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space);
  if (!yuvconstants) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step SIMD.
  return libyuv::NV21ToRGB24Matrix(src_y, src_stride_y, src_vu, src_stride_vu,
                                   dst_rgb24, dst_stride_rgb24, yuvconstants,
                                   width, height);
}

LYE_API
int lye_I420ToRGB24MatrixFilter(const uint8_t* src_y,
                                int src_stride_y,
                                const uint8_t* src_u,
                                int src_stride_u,
                                const uint8_t* src_v,
                                int src_stride_v,
                                uint8_t* dst_rgb24,
                                int dst_stride_rgb24,
                                LyeColorSpace color_space,
                                int width,
                                int height,
                                LyeFilterMode filter) {
  if (!src_y || !src_u || !src_v || !dst_rgb24 ||
      !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::YuvConstants* yuvconstants =
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space);
  if (!yuvconstants) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step SIMD.
  if (filter == LYE_FILTER_NONE) {
    return libyuv::I420ToRGB24Matrix(
        src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v,
        dst_rgb24, dst_stride_rgb24, yuvconstants, width, height);
  }
  if (filter == LYE_FILTER_BILINEAR) {
    return libyuv::I420ToRGB24MatrixFilter(
        src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v,
        dst_rgb24, dst_stride_rgb24, yuvconstants, width, height,
        libyuv::kFilterBilinear);
  }
  return -1;
}

LYE_API
int lye_I420ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          const uint8_t* src_u,
                          int src_stride_u,
                          const uint8_t* src_v,
                          int src_stride_v,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  return lye_I420ToRGB24MatrixFilter(
      src_y, src_stride_y, src_u, src_stride_u, src_v, src_stride_v, dst_rgb24,
      dst_stride_rgb24, color_space, width, height, LYE_FILTER_NONE);
}

LYE_API
int lye_YUY2ToRGB24Matrix(const uint8_t* src_yuy2,
                          int src_stride_yuy2,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_yuy2 || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  const libyuv_ext::internal::ExtYuvConstants* ext_yuvconstants =
      libyuv_ext::internal::GetExtYuvConstants(color_space);
  if (!ext_yuvconstants) {
    return -1;
  }
  if (g_force_scalar_c.load(std::memory_order_relaxed)) {
    NormalizeVerticalFlip(src_yuy2, src_stride_yuy2, height);
    CoalesceContiguousRows(src_stride_yuy2, dst_stride_rgb24, width, height, 2,
                           3, /*require_even_width=*/true);
    for (int y = 0; y < height; ++y) {
      libyuv_ext::internal::YUY2ToRGB24Row_C(src_yuy2, dst_rgb24,
                                             ext_yuvconstants, width);
      src_yuy2 += src_stride_yuy2;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#if defined(LYE_HAS_UPSTREAM_YUY2TORGB24MATRIX)
  return libyuv::YUY2ToRGB24Matrix(
      src_yuy2, src_stride_yuy2, dst_rgb24, dst_stride_rgb24,
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space), width, height);
#elif defined(LYE_HAS_NEON_KERNELS)
  // Tier 2: True 1-step ARM64/ARM32 NEON st3 / vst3.8 assembly.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    NormalizeVerticalFlip(src_yuy2, src_stride_yuy2, height);
    CoalesceContiguousRows(src_stride_yuy2, dst_stride_rgb24, width, height, 2,
                           3, /*require_even_width=*/true);
    YuvRowToRGB24Fn YUY2ToRGB24Row =
        libyuv_ext::internal::YUY2ToRGB24Row_Any_NEON;
    if (IsAlignedTo(width, 8)) {
      YUY2ToRGB24Row = libyuv_ext::internal::YUY2ToRGB24Row_NEON;
    }
    for (int y = 0; y < height; ++y) {
      YUY2ToRGB24Row(src_yuy2, dst_rgb24, ext_yuvconstants, width);
      src_yuy2 += src_stride_yuy2;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#endif
  // Tier 3: Zero-malloc L1/L2 strip pipeline (x86 AVX2/AVX-512, RVV, etc.).
  return libyuv_ext::internal::StripYUY2ToRGB24(
      src_yuy2, src_stride_yuy2, dst_rgb24, dst_stride_rgb24,
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space), width, height);
}

LYE_API
int lye_UYVYToRGB24Matrix(const uint8_t* src_uyvy,
                          int src_stride_uyvy,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_uyvy || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  const libyuv_ext::internal::ExtYuvConstants* ext_yuvconstants =
      libyuv_ext::internal::GetExtYuvConstants(color_space);
  if (!ext_yuvconstants) {
    return -1;
  }
  if (g_force_scalar_c.load(std::memory_order_relaxed)) {
    NormalizeVerticalFlip(src_uyvy, src_stride_uyvy, height);
    CoalesceContiguousRows(src_stride_uyvy, dst_stride_rgb24, width, height, 2,
                           3, /*require_even_width=*/true);
    for (int y = 0; y < height; ++y) {
      libyuv_ext::internal::UYVYToRGB24Row_C(src_uyvy, dst_rgb24,
                                             ext_yuvconstants, width);
      src_uyvy += src_stride_uyvy;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#if defined(LYE_HAS_UPSTREAM_UYVYTORGB24MATRIX)
  return libyuv::UYVYToRGB24Matrix(
      src_uyvy, src_stride_uyvy, dst_rgb24, dst_stride_rgb24,
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space), width, height);
#elif defined(LYE_HAS_NEON_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    NormalizeVerticalFlip(src_uyvy, src_stride_uyvy, height);
    CoalesceContiguousRows(src_stride_uyvy, dst_stride_rgb24, width, height, 2,
                           3, /*require_even_width=*/true);
    YuvRowToRGB24Fn UYVYToRGB24Row =
        libyuv_ext::internal::UYVYToRGB24Row_Any_NEON;
    if (IsAlignedTo(width, 8)) {
      UYVYToRGB24Row = libyuv_ext::internal::UYVYToRGB24Row_NEON;
    }
    for (int y = 0; y < height; ++y) {
      UYVYToRGB24Row(src_uyvy, dst_rgb24, ext_yuvconstants, width);
      src_uyvy += src_stride_uyvy;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#endif
  return libyuv_ext::internal::StripUYVYToRGB24(
      src_uyvy, src_stride_uyvy, dst_rgb24, dst_stride_rgb24,
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space), width, height);
}

LYE_API
int lye_I400ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_y || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  const libyuv_ext::internal::ExtYuvConstants* ext_yuvconstants =
      libyuv_ext::internal::GetExtYuvConstants(color_space);
  if (!ext_yuvconstants) {
    return -1;
  }
  if (g_force_scalar_c.load(std::memory_order_relaxed)) {
    NormalizeVerticalFlip(src_y, src_stride_y, height);
    CoalesceContiguousRows(src_stride_y, dst_stride_rgb24, width, height, 1, 3,
                           /*require_even_width=*/false);
    for (int y = 0; y < height; ++y) {
      libyuv_ext::internal::I400ToRGB24Row_C(src_y, dst_rgb24, ext_yuvconstants,
                                             width);
      src_y += src_stride_y;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#if defined(LYE_HAS_UPSTREAM_I400TORGB24MATRIX)
  return libyuv::I400ToRGB24Matrix(
      src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space), width, height);
#elif defined(LYE_HAS_NEON_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    NormalizeVerticalFlip(src_y, src_stride_y, height);
    CoalesceContiguousRows(src_stride_y, dst_stride_rgb24, width, height, 1, 3,
                           /*require_even_width=*/false);
    YuvRowToRGB24Fn I400ToRGB24Row =
        libyuv_ext::internal::I400ToRGB24Row_Any_NEON;
    if (IsAlignedTo(width, 8)) {
      I400ToRGB24Row = libyuv_ext::internal::I400ToRGB24Row_NEON;
    }
    for (int y = 0; y < height; ++y) {
      I400ToRGB24Row(src_y, dst_rgb24, ext_yuvconstants, width);
      src_y += src_stride_y;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#endif
  return libyuv_ext::internal::StripI400ToRGB24(
      src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
      libyuv_ext::internal::GetLibyuvYuvConstants(color_space), width, height);
}

LYE_API
int lye_J400ToRGB24(const uint8_t* src_y,
                    int src_stride_y,
                    uint8_t* dst_rgb24,
                    int dst_stride_rgb24,
                    int width,
                    int height) {
  if (!src_y || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  if (g_force_scalar_c.load(std::memory_order_relaxed)) {
    NormalizeVerticalFlip(src_y, src_stride_y, height);
    CoalesceContiguousRows(src_stride_y, dst_stride_rgb24, width, height, 1, 3,
                           /*require_even_width=*/false);
    for (int y = 0; y < height; ++y) {
      libyuv_ext::internal::J400ToRGB24Row_C(src_y, dst_rgb24, width);
      src_y += src_stride_y;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#if defined(LYE_HAS_UPSTREAM_J400TORGB24)
  return libyuv::J400ToRGB24(src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
                             width, height);
#elif defined(LYE_HAS_NEON_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    NormalizeVerticalFlip(src_y, src_stride_y, height);
    CoalesceContiguousRows(src_stride_y, dst_stride_rgb24, width, height, 1, 3,
                           /*require_even_width=*/false);
#if defined(__aarch64__)
    constexpr int kVectorWidthPixels = 16;
#else
    constexpr int kVectorWidthPixels = 8;
#endif
    void (*J400ToRGB24Row)(const uint8_t* src_y, uint8_t* dst_rgb24,
                           int width) =
        libyuv_ext::internal::J400ToRGB24Row_Any_NEON;
    if (IsAlignedTo(width, kVectorWidthPixels)) {
      J400ToRGB24Row = libyuv_ext::internal::J400ToRGB24Row_NEON;
    }
    for (int y = 0; y < height; ++y) {
      J400ToRGB24Row(src_y, dst_rgb24, width);
      src_y += src_stride_y;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
#endif
  return libyuv_ext::internal::StripJ400ToRGB24(
      src_y, src_stride_y, dst_rgb24, dst_stride_rgb24, width, height);
}

LYE_API
int lye_RAWToRGB24(const uint8_t* src_raw,
                   int src_stride_raw,
                   uint8_t* dst_rgb24,
                   int dst_stride_rgb24,
                   int width,
                   int height) {
  if (!src_raw || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step SIMD.
  return libyuv::RAWToRGB24(src_raw, src_stride_raw, dst_rgb24,
                            dst_stride_rgb24, width, height);
}

LYE_API
int lye_ConvertToRGB24(const LyeConstPlanes* src_planes,
                       LyePixelFormat src_format,
                       LyeColorSpace color_space,
                       uint8_t* dst_rgb24,
                       int dst_stride_rgb24,
                       int width,
                       int height) {
  if (!src_planes || !dst_rgb24 || !IsValidDimensions(width, height)) {
    return -1;
  }
  switch (src_format) {
    case LYE_FMT_NV12:
      return lye_NV12ToRGB24Matrix(src_planes->data[0], src_planes->stride[0],
                                   src_planes->data[1], src_planes->stride[1],
                                   dst_rgb24, dst_stride_rgb24, color_space,
                                   width, height);
    case LYE_FMT_NV21:
      return lye_NV21ToRGB24Matrix(src_planes->data[0], src_planes->stride[0],
                                   src_planes->data[1], src_planes->stride[1],
                                   dst_rgb24, dst_stride_rgb24, color_space,
                                   width, height);
    case LYE_FMT_I420:
      return lye_I420ToRGB24Matrix(
          src_planes->data[0], src_planes->stride[0], src_planes->data[1],
          src_planes->stride[1], src_planes->data[2], src_planes->stride[2],
          dst_rgb24, dst_stride_rgb24, color_space, width, height);
    case LYE_FMT_YUY2:
      return lye_YUY2ToRGB24Matrix(src_planes->data[0], src_planes->stride[0],
                                   dst_rgb24, dst_stride_rgb24, color_space,
                                   width, height);
    case LYE_FMT_UYVY:
      return lye_UYVYToRGB24Matrix(src_planes->data[0], src_planes->stride[0],
                                   dst_rgb24, dst_stride_rgb24, color_space,
                                   width, height);
    case LYE_FMT_I400:
      return lye_I400ToRGB24Matrix(src_planes->data[0], src_planes->stride[0],
                                   dst_rgb24, dst_stride_rgb24, color_space,
                                   width, height);
    case LYE_FMT_J400:
      return lye_J400ToRGB24(src_planes->data[0], src_planes->stride[0],
                             dst_rgb24, dst_stride_rgb24, width, height);
    case LYE_FMT_RAW:
      return lye_RAWToRGB24(src_planes->data[0], src_planes->stride[0],
                            dst_rgb24, dst_stride_rgb24, width, height);
    case LYE_FMT_RGB24:
      if (!src_planes->data[0]) {
        return -1;
      }
      libyuv::CopyPlane(src_planes->data[0], src_planes->stride[0], dst_rgb24,
                        dst_stride_rgb24, width * 3, height);
      return 0;
  }
  return -1;
}

// ============================================================================
// Reverse conversions: RGB24 (bgr in memory) -> YUV / I400 / J400 / RAW
// ============================================================================

LYE_API
int lye_RGB24ToI420Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_u,
                          int dst_stride_u,
                          uint8_t* dst_v,
                          int dst_stride_v,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !dst_u || !dst_v ||
      !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::ArgbConstants* argbconstants =
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space);
  if (!argbconstants) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TOI420MATRIX)
  return libyuv::RGB24ToI420Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                   dst_stride_y, dst_u, dst_stride_u, dst_v,
                                   dst_stride_v, argbconstants, width, height);
#else
  // Tier 1: Direct upstream 1-step BT.601 paths (ARM NEON ld3 + DotProd).
  if (color_space == LYE_CS_BT601_LIMITED) {
    return libyuv::RGB24ToI420(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               dst_u, dst_stride_u, dst_v, dst_stride_v, width,
                               height);
  }
  if (color_space == LYE_CS_BT601_FULL) {
    return libyuv::RGB24ToJ420(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               dst_u, dst_stride_u, dst_v, dst_stride_v, width,
                               height);
  }
  // Tier 3: Zero-malloc L1 strip pipeline for BT.709 / BT.2020.
  return libyuv_ext::internal::StripRGB24ToI420(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_u, dst_stride_u,
      dst_v, dst_stride_v, argbconstants, width, height);
#endif
}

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
  const struct libyuv::ArgbConstants* argbconstants =
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space);
  if (!argbconstants) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TONV12MATRIX)
  return libyuv::RGB24ToNV12Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                   dst_stride_y, dst_uv, dst_stride_uv,
                                   argbconstants, width, height);
#else
  if (color_space == LYE_CS_BT601_LIMITED) {
    return libyuv::RGB24ToNV12(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               dst_uv, dst_stride_uv, width, height);
  }
  return libyuv_ext::internal::StripRGB24ToNV(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_uv, dst_stride_uv,
      argbconstants, width, height, /*is_nv21=*/false);
#endif
}

LYE_API
int lye_RGB24ToNV21Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_vu,
                          int dst_stride_vu,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !dst_vu || !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::ArgbConstants* argbconstants =
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space);
  if (!argbconstants) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TONV21MATRIX)
  return libyuv::RGB24ToNV21Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                   dst_stride_y, dst_vu, dst_stride_vu,
                                   argbconstants, width, height);
#else
  return libyuv_ext::internal::StripRGB24ToNV(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_vu, dst_stride_vu,
      argbconstants, width, height, /*is_nv21=*/true);
#endif
}

LYE_API
int lye_RGB24ToYUY2Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_yuy2,
                          int dst_stride_yuy2,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_yuy2 || !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::ArgbConstants* argbconstants =
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space);
  if (!argbconstants) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TOYUY2MATRIX)
  return libyuv::RGB24ToYUY2Matrix(src_rgb24, src_stride_rgb24, dst_yuy2,
                                   dst_stride_yuy2, argbconstants, width,
                                   height);
#else
  return libyuv_ext::internal::StripRGB24ToYUY2(src_rgb24, src_stride_rgb24,
                                                dst_yuy2, dst_stride_yuy2,
                                                argbconstants, width, height);
#endif
}

LYE_API
int lye_RGB24ToUYVYMatrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_uyvy,
                          int dst_stride_uyvy,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_uyvy || !IsValidDimensions(width, height)) {
    return -1;
  }
  const struct libyuv::ArgbConstants* argbconstants =
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space);
  if (!argbconstants) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TOUYVYMATRIX)
  return libyuv::RGB24ToUYVYMatrix(src_rgb24, src_stride_rgb24, dst_uyvy,
                                   dst_stride_uyvy, argbconstants, width,
                                   height);
#else
  return libyuv_ext::internal::StripRGB24ToUYVY(src_rgb24, src_stride_rgb24,
                                                dst_uyvy, dst_stride_uyvy,
                                                argbconstants, width, height);
#endif
}

LYE_API
int lye_RGB24ToI400Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          LyeColorSpace color_space,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !IsValidDimensions(width, height)) {
    return -1;
  }
  const libyuv_ext::internal::ExtRgb24YConstants* yconstants =
      libyuv_ext::internal::GetExtRgb24YConstants(color_space);
  if (!yconstants) {
    return -1;
  }
  if (g_force_scalar_c.load(std::memory_order_relaxed)) {
    NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);
    CoalesceContiguousRows(src_stride_rgb24, dst_stride_y, width, height, 3, 1,
                           /*require_even_width=*/false);
    for (int y = 0; y < height; ++y) {
      libyuv_ext::internal::RGB24ToYRow_C(src_rgb24, dst_y, yconstants, width);
      src_rgb24 += src_stride_rgb24;
      dst_y += dst_stride_y;
    }
    return 0;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TOI400MATRIX)
  return libyuv::RGB24ToI400Matrix(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space), width, height);
#else
  if (color_space == LYE_CS_BT601_FULL) {
    return libyuv::RGB24ToJ400(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                               width, height);
  }
#if defined(LYE_HAS_NEON_KERNELS)
  // Tier 2: True 1-step ARM64/ARM32 NEON ld3/vld3.8 across all 6 color spaces.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);
    CoalesceContiguousRows(src_stride_rgb24, dst_stride_y, width, height, 3, 1,
                           /*require_even_width=*/false);
#if defined(__aarch64__)
    constexpr int kVectorWidthPixels = 16;
#else
    constexpr int kVectorWidthPixels = 8;
#endif
    void (*RGB24ToYRow)(
        const uint8_t* src_rgb24, uint8_t* dst_y,
        const libyuv_ext::internal::ExtRgb24YConstants* yconstants, int width) =
        libyuv_ext::internal::RGB24ToYRow_Any_NEON;
    if (IsAlignedTo(width, kVectorWidthPixels)) {
      RGB24ToYRow = libyuv_ext::internal::RGB24ToYRow_NEON;
    }
    for (int y = 0; y < height; ++y) {
      RGB24ToYRow(src_rgb24, dst_y, yconstants, width);
      src_rgb24 += src_stride_rgb24;
      dst_y += dst_stride_y;
    }
    return 0;
  }
#endif
  return libyuv_ext::internal::StripRGB24ToI400(
      src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
      libyuv_ext::internal::GetLibyuvArgbConstants(color_space), width, height);
#endif
}

LYE_API
int lye_RGB24ToJ400(const uint8_t* src_rgb24,
                    int src_stride_rgb24,
                    uint8_t* dst_yj,
                    int dst_stride_yj,
                    int width,
                    int height) {
  if (!src_rgb24 || !dst_yj || !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Direct upstream 1-step BT.601 full-range grey.
  return libyuv::RGB24ToJ400(src_rgb24, src_stride_rgb24, dst_yj, dst_stride_yj,
                             width, height);
}

LYE_API
int lye_RGB24ToRAW(const uint8_t* src_rgb24,
                   int src_stride_rgb24,
                   uint8_t* dst_raw,
                   int dst_stride_raw,
                   int width,
                   int height) {
  if (!src_rgb24 || !dst_raw || !IsValidDimensions(width, height)) {
    return -1;
  }
  // Tier 1: Symmetric channel swap via upstream RAWToRGB24.
  return libyuv::RAWToRGB24(src_rgb24, src_stride_rgb24, dst_raw,
                            dst_stride_raw, width, height);
}

LYE_API
int lye_ConvertFromRGB24(const uint8_t* src_rgb24,
                         int src_stride_rgb24,
                         const LyePlanes* dst_planes,
                         LyePixelFormat dst_format,
                         LyeColorSpace color_space,
                         int width,
                         int height) {
  if (!src_rgb24 || !dst_planes || !IsValidDimensions(width, height)) {
    return -1;
  }
  switch (dst_format) {
    case LYE_FMT_NV12:
      return lye_RGB24ToNV12Matrix(src_rgb24, src_stride_rgb24,
                                   dst_planes->data[0], dst_planes->stride[0],
                                   dst_planes->data[1], dst_planes->stride[1],
                                   color_space, width, height);
    case LYE_FMT_NV21:
      return lye_RGB24ToNV21Matrix(src_rgb24, src_stride_rgb24,
                                   dst_planes->data[0], dst_planes->stride[0],
                                   dst_planes->data[1], dst_planes->stride[1],
                                   color_space, width, height);
    case LYE_FMT_I420:
      return lye_RGB24ToI420Matrix(src_rgb24, src_stride_rgb24,
                                   dst_planes->data[0], dst_planes->stride[0],
                                   dst_planes->data[1], dst_planes->stride[1],
                                   dst_planes->data[2], dst_planes->stride[2],
                                   color_space, width, height);
    case LYE_FMT_YUY2:
      return lye_RGB24ToYUY2Matrix(src_rgb24, src_stride_rgb24,
                                   dst_planes->data[0], dst_planes->stride[0],
                                   color_space, width, height);
    case LYE_FMT_UYVY:
      return lye_RGB24ToUYVYMatrix(src_rgb24, src_stride_rgb24,
                                   dst_planes->data[0], dst_planes->stride[0],
                                   color_space, width, height);
    case LYE_FMT_I400:
      return lye_RGB24ToI400Matrix(src_rgb24, src_stride_rgb24,
                                   dst_planes->data[0], dst_planes->stride[0],
                                   color_space, width, height);
    case LYE_FMT_J400:
      return lye_RGB24ToJ400(src_rgb24, src_stride_rgb24, dst_planes->data[0],
                             dst_planes->stride[0], width, height);
    case LYE_FMT_RAW:
      return lye_RGB24ToRAW(src_rgb24, src_stride_rgb24, dst_planes->data[0],
                            dst_planes->stride[0], width, height);
    case LYE_FMT_RGB24:
      if (!dst_planes->data[0]) {
        return -1;
      }
      libyuv::CopyPlane(src_rgb24, src_stride_rgb24, dst_planes->data[0],
                        dst_planes->stride[0], width * 3, height);
      return 0;
  }
  return -1;
}

LYE_API
int lye_LibyuvVersion(void) {
  return LIBYUV_VERSION;
}

LYE_API
void lye_SetForceC(int force_c) {
  g_force_scalar_c.store(force_c ? 1 : 0, std::memory_order_relaxed);
}

}  // extern "C"
