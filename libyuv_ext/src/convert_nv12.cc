#include "libyuv_ext/convert_nv12.h"

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert.h"
#include "libyuv/cpu_id.h"

#include "color_constants.h"
#include "kernels.h"

namespace {

using libyuv_ext::internal::ExtRgbYuvConstants;
using libyuv_ext::internal::IsAlignedTo;
using libyuv_ext::internal::IsValidDimensions;
using libyuv_ext::internal::LookupExtRgbYuvConstants;
using libyuv_ext::internal::NormalizeVerticalFlip;
using libyuv_ext::internal::RGBToNV12UVRowFn;
using libyuv_ext::internal::RGBToYRowFn;
using libyuv_ext::internal::SelectRGBToNV12UVRow;
using libyuv_ext::internal::SelectRGBToYRow;
using libyuv_ext::internal::UYVYToNVUVRowFn;
using libyuv_ext::internal::UYVYToYRowFn;

UYVYToYRowFn SelectUYVYToYRow(int width) {
  (void)width;
  UYVYToYRowFn fn = libyuv_ext::internal::UYVYToYRow_C;
#if defined(LYE_HAS_X86_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToYRow_SSSE3
                                : libyuv_ext::internal::UYVYToYRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::UYVYToYRow_AVX2
                                : libyuv_ext::internal::UYVYToYRow_Any_AVX2;
  }
#if defined(LYE_HAS_AVX512_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW)) {
    fn = libyuv_ext::internal::UYVYToYRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_HAS_NEON_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToYRow_NEON
                                : libyuv_ext::internal::UYVYToYRow_Any_NEON;
  }
#endif
#if defined(LYE_HAS_SVE2_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::UYVYToYRow_SVE2;
  }
#endif
  return fn;
}

UYVYToNVUVRowFn SelectUYVYToNVUVRow(int width) {
  (void)width;
  UYVYToNVUVRowFn fn = libyuv_ext::internal::UYVYToNVUVRow_C;
#if defined(LYE_HAS_X86_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNVUVRow_SSSE3
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::UYVYToNVUVRow_AVX2
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_AVX2;
  }
#if defined(LYE_HAS_AVX512_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW)) {
    fn = libyuv_ext::internal::UYVYToNVUVRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_HAS_NEON_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNVUVRow_NEON
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_NEON;
  }
#endif
#if defined(LYE_HAS_SVE2_KERNELS)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::UYVYToNVUVRow_SVE2;
  }
#endif
  return fn;
}

// Shared 1-step RGB24 / RAW -> NV12 engine with direct UV interleave and zero
// intermediate allocations.
int RGBToNV12MatrixImpl(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int dst_stride_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width,
                        int height) {
  if (!src_rgb || !dst_y || !dst_uv || !IsValidDimensions(width, height)) {
    return -1;
  }
  const ExtRgbYuvConstants* rgbconstants =
      LookupExtRgbYuvConstants(argbconstants, /*swap_uv=*/false);
  if (!rgbconstants) {
    return -1;
  }
  NormalizeVerticalFlip(src_rgb, src_stride_rgb, height);

  const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
  const RGBToNV12UVRowFn RGBToNV12UVRow = SelectRGBToNV12UVRow(width);

  for (int y = 0; y < height - 1; y += 2) {
    RGBToNV12UVRow(src_rgb, src_stride_rgb, dst_uv, rgbconstants, width);
    RGBToYRow(src_rgb, dst_y, rgbconstants, width);
    RGBToYRow(src_rgb + src_stride_rgb, dst_y + dst_stride_y, rgbconstants,
              width);
    src_rgb += src_stride_rgb * 2;
    dst_y += dst_stride_y * 2;
    dst_uv += dst_stride_uv;
  }
  if ((height & 1) != 0) {
    RGBToNV12UVRow(src_rgb, 0, dst_uv, rgbconstants, width);
    RGBToYRow(src_rgb, dst_y, rgbconstants, width);
  }
  return 0;
}

}  // namespace

extern "C" {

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
  NormalizeVerticalFlip(src_uyvy, src_stride_uyvy, height);

  const UYVYToYRowFn UYVYToYRow = SelectUYVYToYRow(width);
  const UYVYToNVUVRowFn UYVYToNVUVRow = SelectUYVYToNVUVRow(width);

  for (int y = 0; y < height - 1; y += 2) {
    UYVYToNVUVRow(src_uyvy, src_stride_uyvy, dst_uv, width);
    UYVYToYRow(src_uyvy, dst_y, width);
    UYVYToYRow(src_uyvy + src_stride_uyvy, dst_y + dst_stride_y, width);
    src_uyvy += src_stride_uyvy * 2;
    dst_y += dst_stride_y * 2;
    dst_uv += dst_stride_uv;
  }
  if ((height & 1) != 0) {
    UYVYToNVUVRow(src_uyvy, 0, dst_uv, width);
    UYVYToYRow(src_uyvy, dst_y, width);
  }
  return 0;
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
  // Neutral chroma is 0x80 for both U and V, so NV12 and NV21 planes are
  // identical; delegate directly to upstream's 1-step CopyPlane + SetPlane.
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
  // Full-range grey -> full-range NV12 preserves Y [0..255] verbatim and sets
  // neutral UV = 128, matching upstream libyuv's `#define J400ToJ420
  // I400ToI420` range semantics.
  return lye_I400ToNV12(src_y, src_stride_y, dst_y, dst_stride_y, dst_uv,
                        dst_stride_uv, width, height);
}

LYE_API
int lye_RGB24ToNV12Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_uv,
                          int dst_stride_uv,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
  return RGBToNV12MatrixImpl(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y,
                             dst_uv, dst_stride_uv, argbconstants, width,
                             height);
}

LYE_API
int lye_RAWToNV12Matrix(const uint8_t* src_raw,
                        int src_stride_raw,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int dst_stride_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width,
                        int height) {
  return RGBToNV12MatrixImpl(src_raw, src_stride_raw, dst_y, dst_stride_y,
                             dst_uv, dst_stride_uv, argbconstants, width,
                             height);
}

}  // extern "C"
