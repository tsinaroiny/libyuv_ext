#include "libyuv_ext/convert_nv12.h"

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"

#include "kernels.h"

namespace {

using libyuv_ext::internal::IsAlignedTo;
using libyuv_ext::internal::IsThreeChannelArgbConstants;
using libyuv_ext::internal::IsValidDimensions;
using libyuv_ext::internal::IsValidStride;
using libyuv_ext::internal::J400ToI400MatrixCore;
using libyuv_ext::internal::NormalizeVerticalFlip;
using libyuv_ext::internal::Packed422ToNV12RowFn;
using libyuv_ext::internal::Packed422ToNVUVRowFn;
using libyuv_ext::internal::RGB24ToNV12RowFn;
using libyuv_ext::internal::RGBToNV12UVRowFn;
using libyuv_ext::internal::RGBToYRowFn;
using libyuv_ext::internal::SelectRGB24ToNV12Row;
using libyuv_ext::internal::SelectRGBToNV12UVRow;
using libyuv_ext::internal::SelectRGBToYRow;
using libyuv_ext::internal::SelectUYVYToYRow;
using libyuv_ext::internal::SelectYUY2ToYRow;
using libyuv_ext::internal::UYVYToYRowFn;
using libyuv_ext::internal::YUY2ToYRowFn;

Packed422ToNVUVRowFn SelectUYVYToNVUVRow(int width) {
  (void)width;
  Packed422ToNVUVRowFn fn = libyuv_ext::internal::UYVYToNVUVRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNVUVRow_SSSE3
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::UYVYToNVUVRow_AVX2
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  // AVX-512BW/VL kernels use BMI2 (bzhi), which is architecturally mandatory
  // on all x86_64 CPUs supporting AVX2 + AVX-512BW + AVX-512VL.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::UYVYToNVUVRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNVUVRow_NEON
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::UYVYToNVUVRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::UYVYToNVUVRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::UYVYToNVUVRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNVUVRow_LSX
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::UYVYToNVUVRow_LASX
                                : libyuv_ext::internal::UYVYToNVUVRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::UYVYToNVUVRow_WASMSIMD
             : libyuv_ext::internal::UYVYToNVUVRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

Packed422ToNV12RowFn SelectUYVYToNV12Row(int width) {
  (void)width;
  Packed422ToNV12RowFn fn = libyuv_ext::internal::UYVYToNV12Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNV12Row_SSSE3
                                : libyuv_ext::internal::UYVYToNV12Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::UYVYToNV12Row_AVX2
                                : libyuv_ext::internal::UYVYToNV12Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::UYVYToNV12Row_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNV12Row_NEON
                                : libyuv_ext::internal::UYVYToNV12Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::UYVYToNV12Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::UYVYToNV12Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::UYVYToNV12Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToNV12Row_LSX
                                : libyuv_ext::internal::UYVYToNV12Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::UYVYToNV12Row_LASX
                                : libyuv_ext::internal::UYVYToNV12Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::UYVYToNV12Row_WASMSIMD
             : libyuv_ext::internal::UYVYToNV12Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

Packed422ToNVUVRowFn SelectYUY2ToNVUVRow(int width) {
  (void)width;
  Packed422ToNVUVRowFn fn = libyuv_ext::internal::YUY2ToNVUVRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToNVUVRow_SSSE3
                                : libyuv_ext::internal::YUY2ToNVUVRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::YUY2ToNVUVRow_AVX2
                                : libyuv_ext::internal::YUY2ToNVUVRow_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::YUY2ToNVUVRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToNVUVRow_NEON
                                : libyuv_ext::internal::YUY2ToNVUVRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::YUY2ToNVUVRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::YUY2ToNVUVRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::YUY2ToNVUVRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToNVUVRow_LSX
                                : libyuv_ext::internal::YUY2ToNVUVRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::YUY2ToNVUVRow_LASX
                                : libyuv_ext::internal::YUY2ToNVUVRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::YUY2ToNVUVRow_WASMSIMD
             : libyuv_ext::internal::YUY2ToNVUVRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

Packed422ToNV12RowFn SelectYUY2ToNV12Row(int width) {
  (void)width;
  Packed422ToNV12RowFn fn = libyuv_ext::internal::YUY2ToNV12Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToNV12Row_SSSE3
                                : libyuv_ext::internal::YUY2ToNV12Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::YUY2ToNV12Row_AVX2
                                : libyuv_ext::internal::YUY2ToNV12Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::YUY2ToNV12Row_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToNV12Row_NEON
                                : libyuv_ext::internal::YUY2ToNV12Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::YUY2ToNV12Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::YUY2ToNV12Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::YUY2ToNV12Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToNV12Row_LSX
                                : libyuv_ext::internal::YUY2ToNV12Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::YUY2ToNV12Row_LASX
                                : libyuv_ext::internal::YUY2ToNV12Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::YUY2ToNV12Row_WASMSIMD
             : libyuv_ext::internal::YUY2ToNV12Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

}  // namespace

namespace libyuv_ext {
namespace internal {

RGB24ToNV12RowFn SelectRGB24ToNV12Row(int width) {
  (void)width;
#if defined(LYE_ENABLE_RGB24_FUSED_NEON64)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
#if defined(LYE_ENABLE_SVE2)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
      return nullptr;
    }
#endif
#if defined(LYE_ENABLE_SME)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
      return nullptr;
    }
#endif
    return IsAlignedTo(width, 16) ? RGB24ToNV12Row_NEON
                                  : RGB24ToNV12Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_RGB24_FUSED_AVX2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
#if defined(LYE_ENABLE_AVX512)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
      return nullptr;
    }
#endif
#if defined(LYE_ENABLE_RGB24_FUSED_AVXVNNI)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVXVNNI)) {
      return IsAlignedTo(width, 16) ? RGB24ToNV12Row_AVXVNNI
                                    : RGB24ToNV12Row_Any_AVXVNNI;
    }
#endif
    return IsAlignedTo(width, 16) ? RGB24ToNV12Row_AVX2
                                  : RGB24ToNV12Row_Any_AVX2;
  }
#endif
  return nullptr;
}

}  // namespace internal
}  // namespace libyuv_ext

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
  if (!src_uyvy || !dst_y || !dst_uv || !IsValidDimensions(width, height) ||
      !IsValidStride(src_stride_uyvy)) {
    return -1;
  }
  NormalizeVerticalFlip(src_uyvy, src_stride_uyvy, height);

  // Single-pass 2-row register-fused kernel: loads each UYVY row once and
  // writes dst_y (2 rows) + dst_uv (1 row) directly without intermediate buffer.
  const Packed422ToNV12RowFn UYVYToNV12Row = SelectUYVYToNV12Row(width);
  for (int y = 0; y < height - 1; y += 2) {
    UYVYToNV12Row(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y, dst_uv,
                  width);
    src_uyvy += static_cast<ptrdiff_t>(src_stride_uyvy) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_uv += dst_stride_uv;
  }
  if ((height & 1) != 0) {
    const Packed422ToNVUVRowFn UYVYToNVUVRow = SelectUYVYToNVUVRow(width);
    const UYVYToYRowFn UYVYToYRow = SelectUYVYToYRow(width);
    UYVYToNVUVRow(src_uyvy, 0, dst_uv, width);
    UYVYToYRow(src_uyvy, dst_y, width);
  }
  return 0;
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
  if (!src_yuy2 || !dst_y || !dst_uv || !IsValidDimensions(width, height) ||
      !IsValidStride(src_stride_yuy2)) {
    return -1;
  }
  NormalizeVerticalFlip(src_yuy2, src_stride_yuy2, height);

  // Single-pass 2-row register-fused kernel: loads each YUY2 row once and
  // writes dst_y (2 rows) + dst_uv (1 row) directly without intermediate buffer.
  const Packed422ToNV12RowFn YUY2ToNV12Row = SelectYUY2ToNV12Row(width);
  for (int y = 0; y < height - 1; y += 2) {
    YUY2ToNV12Row(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y, dst_uv,
                  width);
    src_yuy2 += static_cast<ptrdiff_t>(src_stride_yuy2) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_uv += dst_stride_uv;
  }
  if ((height & 1) != 0) {
    const Packed422ToNVUVRowFn YUY2ToNVUVRow = SelectYUY2ToNVUVRow(width);
    const YUY2ToYRowFn YUY2ToYRow = SelectYUY2ToYRow(width);
    YUY2ToNVUVRow(src_yuy2, 0, dst_uv, width);
    YUY2ToYRow(src_yuy2, dst_y, width);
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
  if ((!src_y && dst_y) || !dst_uv || !IsValidDimensions(width, height) ||
      (src_y && !IsValidStride(src_stride_y))) {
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
int lye_J400ToNV12Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int dst_stride_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width,
                         int height) {
  if ((!src_y && dst_y) || !dst_uv ||
      !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) ||
      (src_y && !IsValidStride(src_stride_y))) {
    return -1;
  }
  const int abs_height = height < 0 ? -height : height;
  if (dst_y) {
    J400ToI400MatrixCore(src_y, src_stride_y, dst_y, dst_stride_y,
                         argbconstants, width, height);
  }
  const int halfwidth = (width + 1) >> 1;
  const int halfheight = (abs_height + 1) >> 1;
  libyuv::SetPlane(dst_uv, dst_stride_uv, halfwidth * 2, halfheight, 128);
  return 0;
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
  if (!src_rgb24 || !dst_y || !dst_uv ||
      !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
  NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);

  const RGB24ToNV12RowFn RGB24ToNV12Row = SelectRGB24ToNV12Row(width);
  if (RGB24ToNV12Row) {
    for (int y = 0; y < height - 1; y += 2) {
      RGB24ToNV12Row(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_uv,
                     argbconstants, width);
      src_rgb24 += static_cast<ptrdiff_t>(src_stride_rgb24) * 2;
      dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
      dst_uv += dst_stride_uv;
    }
    if ((height & 1) != 0) {
      const RGBToNV12UVRowFn RGBToNV12UVRow = SelectRGBToNV12UVRow(width);
      const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
      RGBToNV12UVRow(src_rgb24, 0, dst_uv, argbconstants, width);
      RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    }
    return 0;
  }

  const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
  const RGBToNV12UVRowFn RGBToNV12UVRow = SelectRGBToNV12UVRow(width);

  for (int y = 0; y < height - 1; y += 2) {
    RGBToNV12UVRow(src_rgb24, src_stride_rgb24, dst_uv, argbconstants, width);
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    RGBToYRow(src_rgb24 + static_cast<ptrdiff_t>(src_stride_rgb24),
              dst_y + static_cast<ptrdiff_t>(dst_stride_y), argbconstants,
              width);
    src_rgb24 += static_cast<ptrdiff_t>(src_stride_rgb24) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_uv += dst_stride_uv;
  }
  if ((height & 1) != 0) {
    RGBToNV12UVRow(src_rgb24, 0, dst_uv, argbconstants, width);
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
  }
  return 0;
}

}  // extern "C"
