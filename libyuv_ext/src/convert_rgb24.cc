#include "libyuv_ext/convert_rgb24.h"

#include <stddef.h>
#include <stdint.h>

#include <cstdlib>

#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"

#include "kernels.h"

namespace libyuv_ext {
namespace internal {

RGBToYRowFn SelectRGBToYRow(int width) {
  (void)width;
  RGBToYRowFn fn = RGBToYRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? RGBToYRow_SSSE3 : RGBToYRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? RGBToYRow_AVX2 : RGBToYRow_Any_AVX2;
#if defined(LYE_ENABLE_AVXVNNI)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVXVNNI)) {
      fn = IsAlignedTo(width, 32) ? RGBToYRow_AVXVNNI : RGBToYRow_Any_AVXVNNI;
    }
#endif
  }
#if defined(LYE_ENABLE_AVX512)
  // AVX-512BW/VL kernels use BMI2 (bzhi/shlx), which is architecturally
  // mandatory on all x86_64 CPUs supporting AVX2 + AVX-512BW + AVX-512VL.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = RGBToYRow_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = RGBToYRow_AVX512VNNIVBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
#if defined(__aarch64__)
    constexpr int kNeonAlign = 16;
#else
    constexpr int kNeonAlign = 8;
#endif
    fn = IsAlignedTo(width, kNeonAlign) ? RGBToYRow_NEON : RGBToYRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_NEON_DOTPROD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNeonDotProd)) {
    fn = IsAlignedTo(width, 16) ? RGBToYRow_NEON_DotProd
                                : RGBToYRow_Any_NEON_DotProd;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = RGBToYRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = RGBToYRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = RGBToYRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? RGBToYRow_LSX : RGBToYRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? RGBToYRow_LASX : RGBToYRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? RGBToYRow_WASMSIMD : RGBToYRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

RGBToNV12UVRowFn SelectRGBToNV12UVRow(int width) {
  (void)width;
  RGBToNV12UVRowFn fn = RGBToNV12UVRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn =
        IsAlignedTo(width, 8) ? RGBToNV12UVRow_SSSE3 : RGBToNV12UVRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_AVX2 : RGBToNV12UVRow_Any_AVX2;
#if defined(LYE_ENABLE_AVXVNNI)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVXVNNI)) {
      fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_AVXVNNI
                                  : RGBToNV12UVRow_Any_AVXVNNI;
    }
#endif
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = RGBToNV12UVRow_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = RGBToNV12UVRow_AVX512VNNIVBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_NEON : RGBToNV12UVRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_NEON_DOTPROD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNeonDotProd)) {
    fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_NEON_DotProd
                                : RGBToNV12UVRow_Any_NEON_DotProd;
  }
#endif
#if defined(LYE_ENABLE_NEON_I8MM)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNeonI8MM)) {
    fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_NEON_I8MM
                                : RGBToNV12UVRow_Any_NEON_I8MM;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = RGBToNV12UVRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = RGBToNV12UVRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = RGBToNV12UVRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_LSX : RGBToNV12UVRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? RGBToNV12UVRow_LASX : RGBToNV12UVRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? RGBToNV12UVRow_WASMSIMD
                                : RGBToNV12UVRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

RGBToUVRowFn SelectRGBToUVRow(int width) {
  (void)width;
  RGBToUVRowFn fn = RGBToUVRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 8) ? RGBToUVRow_SSSE3 : RGBToUVRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 16) ? RGBToUVRow_AVX2 : RGBToUVRow_Any_AVX2;
#if defined(LYE_ENABLE_AVXVNNI)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVXVNNI)) {
      fn = IsAlignedTo(width, 16) ? RGBToUVRow_AVXVNNI : RGBToUVRow_Any_AVXVNNI;
    }
#endif
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = RGBToUVRow_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = RGBToUVRow_AVX512VNNIVBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? RGBToUVRow_NEON : RGBToUVRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_NEON_DOTPROD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNeonDotProd)) {
    fn = IsAlignedTo(width, 16) ? RGBToUVRow_NEON_DotProd
                                : RGBToUVRow_Any_NEON_DotProd;
  }
#endif
#if defined(LYE_ENABLE_NEON_I8MM)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNeonI8MM)) {
    fn = IsAlignedTo(width, 16) ? RGBToUVRow_NEON_I8MM
                                : RGBToUVRow_Any_NEON_I8MM;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = RGBToUVRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = RGBToUVRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = RGBToUVRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? RGBToUVRow_LSX : RGBToUVRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? RGBToUVRow_LASX : RGBToUVRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? RGBToUVRow_WASMSIMD : RGBToUVRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

}  // namespace internal
}  // namespace libyuv_ext

namespace {

using libyuv_ext::internal::CanUseSimdYuvToJ400;
using libyuv_ext::internal::CoalesceContiguousRows;
using libyuv_ext::internal::IsAlignedTo;
using libyuv_ext::internal::IsIdentityYuvToJ400;
using libyuv_ext::internal::IsThreeChannelArgbConstants;
using libyuv_ext::internal::IsValidDimensions;
using libyuv_ext::internal::IsValidStride;
using libyuv_ext::internal::J400ToRGB24RowFn;
using libyuv_ext::internal::MakeSwappedUvArgbConstants;
using libyuv_ext::internal::NormalizeVerticalFlip;
using libyuv_ext::internal::RGB24ToI420RowFn;
using libyuv_ext::internal::RGB24ToNV12RowFn;
using libyuv_ext::internal::RGB24ToPacked422RowFn;
using libyuv_ext::internal::RGBToNV12UVRowFn;
using libyuv_ext::internal::RGBToUVRowFn;
using libyuv_ext::internal::RGBToYRowFn;
using libyuv_ext::internal::SelectRGB24ToNV12Row;
using libyuv_ext::internal::SelectRGBToNV12UVRow;
using libyuv_ext::internal::SelectRGBToUVRow;
using libyuv_ext::internal::SelectRGBToYRow;
using libyuv_ext::internal::YuvToRGB24RowFn;

constexpr int kStackRowWidthPixels = 4096;

YuvToRGB24RowFn SelectYUY2ToRGB24Row(int width) {
  (void)width;
  YuvToRGB24RowFn fn = libyuv_ext::internal::YUY2ToRGB24Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::YUY2ToRGB24Row_SSSE3
                               : libyuv_ext::internal::YUY2ToRGB24Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToRGB24Row_AVX2
                                : libyuv_ext::internal::YUY2ToRGB24Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::YUY2ToRGB24Row_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = libyuv_ext::internal::YUY2ToRGB24Row_AVX512VBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::YUY2ToRGB24Row_NEON
                               : libyuv_ext::internal::YUY2ToRGB24Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::YUY2ToRGB24Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::YUY2ToRGB24Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::YUY2ToRGB24Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::YUY2ToRGB24Row_LSX
                               : libyuv_ext::internal::YUY2ToRGB24Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::YUY2ToRGB24Row_LASX
                                : libyuv_ext::internal::YUY2ToRGB24Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::YUY2ToRGB24Row_WASMSIMD
             : libyuv_ext::internal::YUY2ToRGB24Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

YuvToRGB24RowFn SelectUYVYToRGB24Row(int width) {
  (void)width;
  YuvToRGB24RowFn fn = libyuv_ext::internal::UYVYToRGB24Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::UYVYToRGB24Row_SSSE3
                               : libyuv_ext::internal::UYVYToRGB24Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToRGB24Row_AVX2
                                : libyuv_ext::internal::UYVYToRGB24Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::UYVYToRGB24Row_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = libyuv_ext::internal::UYVYToRGB24Row_AVX512VBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::UYVYToRGB24Row_NEON
                               : libyuv_ext::internal::UYVYToRGB24Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::UYVYToRGB24Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::UYVYToRGB24Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::UYVYToRGB24Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::UYVYToRGB24Row_LSX
                               : libyuv_ext::internal::UYVYToRGB24Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::UYVYToRGB24Row_LASX
                                : libyuv_ext::internal::UYVYToRGB24Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::UYVYToRGB24Row_WASMSIMD
             : libyuv_ext::internal::UYVYToRGB24Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

YuvToRGB24RowFn SelectI400ToRGB24Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants) {
  (void)width;
  if (!CanUseSimdYuvToJ400(yuvconstants)) {
    return libyuv_ext::internal::I400ToRGB24Row_C;
  }
  YuvToRGB24RowFn fn = libyuv_ext::internal::I400ToRGB24Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::I400ToRGB24Row_SSSE3
             : libyuv_ext::internal::I400ToRGB24Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::I400ToRGB24Row_AVX2
                                : libyuv_ext::internal::I400ToRGB24Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::I400ToRGB24Row_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = libyuv_ext::internal::I400ToRGB24Row_AVX512VBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::I400ToRGB24Row_NEON
                               : libyuv_ext::internal::I400ToRGB24Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::I400ToRGB24Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::I400ToRGB24Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::I400ToRGB24Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::I400ToRGB24Row_LSX
                               : libyuv_ext::internal::I400ToRGB24Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::I400ToRGB24Row_LASX
                                : libyuv_ext::internal::I400ToRGB24Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::I400ToRGB24Row_WASMSIMD
             : libyuv_ext::internal::I400ToRGB24Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

J400ToRGB24RowFn SelectJ400ToRGB24Row(int width) {
  (void)width;
  J400ToRGB24RowFn fn = libyuv_ext::internal::J400ToRGB24Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::J400ToRGB24Row_SSSE3
             : libyuv_ext::internal::J400ToRGB24Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? libyuv_ext::internal::J400ToRGB24Row_AVX2
                                : libyuv_ext::internal::J400ToRGB24Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = libyuv_ext::internal::J400ToRGB24Row_AVX512BW;
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      fn = libyuv_ext::internal::J400ToRGB24Row_AVX512VBMI;
    }
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
#if defined(__aarch64__)
    constexpr int kNeonAlign = 16;
#else
    constexpr int kNeonAlign = 8;
#endif
    fn = IsAlignedTo(width, kNeonAlign)
             ? libyuv_ext::internal::J400ToRGB24Row_NEON
             : libyuv_ext::internal::J400ToRGB24Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = libyuv_ext::internal::J400ToRGB24Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = libyuv_ext::internal::J400ToRGB24Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = libyuv_ext::internal::J400ToRGB24Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 8) ? libyuv_ext::internal::J400ToRGB24Row_LSX
                               : libyuv_ext::internal::J400ToRGB24Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 16) ? libyuv_ext::internal::J400ToRGB24Row_LASX
                                : libyuv_ext::internal::J400ToRGB24Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16)
             ? libyuv_ext::internal::J400ToRGB24Row_WASMSIMD
             : libyuv_ext::internal::J400ToRGB24Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

RGB24ToI420RowFn SelectRGB24ToI420Row(int width) {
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
    return IsAlignedTo(width, 16)
               ? libyuv_ext::internal::RGB24ToI420Row_NEON
               : libyuv_ext::internal::RGB24ToI420Row_Any_NEON;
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
      return IsAlignedTo(width, 16)
                 ? libyuv_ext::internal::RGB24ToI420Row_AVXVNNI
                 : libyuv_ext::internal::RGB24ToI420Row_Any_AVXVNNI;
    }
#endif
    return IsAlignedTo(width, 16)
               ? libyuv_ext::internal::RGB24ToI420Row_AVX2
               : libyuv_ext::internal::RGB24ToI420Row_Any_AVX2;
  }
#endif
  return nullptr;
}

bool HasFusedRGB24ToPacked422() {
#if defined(LYE_ENABLE_RGB24_FUSED_NEON64)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
#if defined(LYE_ENABLE_SVE2)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
      return false;
    }
#endif
#if defined(LYE_ENABLE_SME)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
      return false;
    }
#endif
    return true;
  }
#endif
#if defined(LYE_ENABLE_RGB24_FUSED_AVX2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
#if defined(LYE_ENABLE_AVX512)
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
      return false;
    }
#endif
    return true;
  }
#endif
  return false;
}

RGB24ToPacked422RowFn SelectRGB24ToPacked422Row(int width, bool is_uyvy) {
  (void)width;
  (void)is_uyvy;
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
    if (is_uyvy) {
      return IsAlignedTo(width, 16)
                 ? libyuv_ext::internal::RGB24ToUYVYRow_NEON
                 : libyuv_ext::internal::RGB24ToUYVYRow_Any_NEON;
    }
    return IsAlignedTo(width, 16)
               ? libyuv_ext::internal::RGB24ToYUY2Row_NEON
               : libyuv_ext::internal::RGB24ToYUY2Row_Any_NEON;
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
      if (is_uyvy) {
        return IsAlignedTo(width, 16)
                   ? libyuv_ext::internal::RGB24ToUYVYRow_AVXVNNI
                   : libyuv_ext::internal::RGB24ToUYVYRow_Any_AVXVNNI;
      }
      return IsAlignedTo(width, 16)
                 ? libyuv_ext::internal::RGB24ToYUY2Row_AVXVNNI
                 : libyuv_ext::internal::RGB24ToYUY2Row_Any_AVXVNNI;
    }
#endif
    if (is_uyvy) {
      return IsAlignedTo(width, 16)
                 ? libyuv_ext::internal::RGB24ToUYVYRow_AVX2
                 : libyuv_ext::internal::RGB24ToUYVYRow_Any_AVX2;
    }
    return IsAlignedTo(width, 16)
               ? libyuv_ext::internal::RGB24ToYUY2Row_AVX2
               : libyuv_ext::internal::RGB24ToYUY2Row_Any_AVX2;
  }
#endif
  return nullptr;
}

// L1-strip 2-step fallback for platforms without a single-pass fused
// RGB24To{YUY2,UYVY}Row kernel: converts each source row into L1-resident
// stack buffers (with heap fallback when width > kStackRowWidthPixels) via
// 1-step RGBToYRow + RGBToUVRow, then packs into YUY2/UYVY via upstream
// libyuv::I422ToYUY2 / I422ToUYVY.
int RGB24ToPacked422Matrix_L1TwoStep(
    const uint8_t* src_rgb24,
    int src_stride_rgb24,
    uint8_t* dst_422,
    int dst_stride_422,
    const struct libyuv::ArgbConstants* argbconstants,
    int width,
    int height,
    bool is_uyvy) {
  alignas(LYE_STACK_ALIGN) uint8_t stack_buf[kStackRowWidthPixels * 2 + 192];
  const auto pack_422 = is_uyvy ? libyuv::I422ToUYVY : libyuv::I422ToYUY2;

  // Fast path for contiguous even-width frames: 4:2:2 chroma subsampling is
  // purely horizontal, so packed RGB24 -> packed YUY2/UYVY can be processed as
  // aligned L1-resident 1D strips (up to kStackRowWidthPixels = 4096 pixels per
  // call), eliminating per-row _Any_ tail copies, repeated vzeroupper, and
  // small-frame dispatch overhead (e.g. 80x40, 112x112).
  if ((width & 1) == 0 &&
      static_cast<int64_t>(width) * height <= INT_MAX / 4 &&
      static_cast<int64_t>(src_stride_rgb24) ==
          static_cast<int64_t>(width) * 3 &&
      static_cast<int64_t>(dst_stride_422) ==
          static_cast<int64_t>(width) * 2) {
    uint8_t* const strip_y = stack_buf;
    uint8_t* const strip_u = strip_y + kStackRowWidthPixels;
    uint8_t* const strip_v = strip_u + (kStackRowWidthPixels >> 1);
    const RGBToYRowFn RGBToYRowFull = SelectRGBToYRow(kStackRowWidthPixels);
    const RGBToUVRowFn RGBToUVRowFull = SelectRGBToUVRow(kStackRowWidthPixels);
    int rem = width * height;
    while (rem > 0) {
      const int chunk =
          rem > kStackRowWidthPixels ? kStackRowWidthPixels : rem;
      const RGBToYRowFn RGBToYRow =
          (chunk == kStackRowWidthPixels) ? RGBToYRowFull
                                          : SelectRGBToYRow(chunk);
      const RGBToUVRowFn RGBToUVRow =
          (chunk == kStackRowWidthPixels) ? RGBToUVRowFull
                                          : SelectRGBToUVRow(chunk);
      RGBToUVRow(src_rgb24, 0, strip_u, strip_v, argbconstants, chunk);
      RGBToYRow(src_rgb24, strip_y, argbconstants, chunk);
      pack_422(strip_y, chunk, strip_u, chunk >> 1, strip_v, chunk >> 1,
               dst_422, chunk * 2, chunk, 1);
      src_rgb24 += static_cast<size_t>(chunk) * 3u;
      dst_422 += static_cast<size_t>(chunk) * 2u;
      rem -= chunk;
    }
    return 0;
  }

  const size_t y_size =
      (static_cast<size_t>(width) + 63u) & ~static_cast<size_t>(63u);
  const size_t uv_size =
      (static_cast<size_t>((width + 1) >> 1) + 63u) & ~static_cast<size_t>(63u);
  const size_t row_total = y_size + uv_size * 2u;

  uint8_t* heap_buf_raw = nullptr;
  uint8_t* base_buf = stack_buf;
  size_t strip_rows = 1u;
  if (width > kStackRowWidthPixels || row_total > sizeof(stack_buf)) {
    // Use pure C malloc/free (matching upstream libyuv's align_buffer_64 idiom)
    // instead of new/unique_ptr so no __gxx_personality_v0 / _Unwind_Resume
    // landing pads or static libc++abi/libunwind bloat are pulled into
    // libyuv_ext.so on Android (c++_static) or QNX 7.0.
    if (row_total > static_cast<size_t>(-1) - 63u) {
      return 1;
    }
    heap_buf_raw = static_cast<uint8_t*>(std::malloc(row_total + 63u));
    if (!heap_buf_raw) {
      return 1;
    }
    base_buf =
        reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(heap_buf_raw) +
                                    static_cast<uintptr_t>(63u)) &
                                   ~static_cast<uintptr_t>(63u));
  } else {
    const size_t max_fit = sizeof(stack_buf) / row_total;
    const size_t h_u = static_cast<size_t>(height);
    strip_rows = max_fit > 32u ? 32u : max_fit;
    if (strip_rows > h_u) {
      strip_rows = h_u;
    }
  }
  const int y_stride = static_cast<int>(y_size);
  const int uv_stride = static_cast<int>(uv_size);
  const int strip_rows_i = static_cast<int>(strip_rows);
  uint8_t* strip_y = base_buf;
  uint8_t* strip_u = strip_y + y_size * strip_rows;
  uint8_t* strip_v = strip_u + uv_size * strip_rows;

  const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
  const RGBToUVRowFn RGBToUVRow = SelectRGBToUVRow(width);

  for (int y = 0; y < height; y += strip_rows_i) {
    const int cur_rows =
        (height - y < strip_rows_i) ? (height - y) : strip_rows_i;
    uint8_t* ry = strip_y;
    uint8_t* ru = strip_u;
    uint8_t* rv = strip_v;
    for (int r = 0; r < cur_rows; ++r) {
      RGBToUVRow(src_rgb24, 0, ru, rv, argbconstants, width);
      RGBToYRow(src_rgb24, ry, argbconstants, width);
      src_rgb24 += src_stride_rgb24;
      ry += y_stride;
      ru += uv_stride;
      rv += uv_stride;
    }
    pack_422(strip_y, y_stride, strip_u, uv_stride, strip_v, uv_stride, dst_422,
             dst_stride_422, width, cur_rows);
    dst_422 += static_cast<ptrdiff_t>(dst_stride_422) * cur_rows;
  }
  std::free(heap_buf_raw);
  return 0;
}

int RGB24ToPacked422Matrix(const uint8_t* src_rgb24,
                           int src_stride_rgb24,
                           uint8_t* dst_422,
                           int dst_stride_422,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width,
                           int height,
                           bool is_uyvy) {
  if (!src_rgb24 || !dst_422 || !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
  NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);

  if (HasFusedRGB24ToPacked422()) {
    CoalesceContiguousRows(src_stride_rgb24, dst_stride_422, width, height, 3,
                           2, /*require_even_width=*/true);
    const RGB24ToPacked422RowFn RGB24To422Row =
        SelectRGB24ToPacked422Row(width, is_uyvy);
    for (int y = 0; y < height; ++y) {
      RGB24To422Row(src_rgb24, dst_422, argbconstants, width);
      src_rgb24 += src_stride_rgb24;
      dst_422 += dst_stride_422;
    }
    return 0;
  }

  return RGB24ToPacked422Matrix_L1TwoStep(src_rgb24, src_stride_rgb24, dst_422,
                                          dst_stride_422, argbconstants, width,
                                          height, is_uyvy);
}

}  // namespace

extern "C" {

LYE_API
int lye_YUY2ToRGB24Matrix(const uint8_t* src_yuy2,
                          int src_stride_yuy2,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width,
                          int height) {
  if (!src_yuy2 || !dst_rgb24 || !yuvconstants ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_yuy2)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_YUY2TORGB24MATRIX)
  return libyuv::YUY2ToRGB24Matrix(src_yuy2, src_stride_yuy2, dst_rgb24,
                                   dst_stride_rgb24, yuvconstants, width,
                                   height);
#else
  NormalizeVerticalFlip(src_yuy2, src_stride_yuy2, height);
  CoalesceContiguousRows(src_stride_yuy2, dst_stride_rgb24, width, height, 2, 3,
                         /*require_even_width=*/true);
  const YuvToRGB24RowFn YUY2ToRGB24Row = SelectYUY2ToRGB24Row(width);
  for (int y = 0; y < height; ++y) {
    YUY2ToRGB24Row(src_yuy2, dst_rgb24, yuvconstants, width);
    src_yuy2 += src_stride_yuy2;
    dst_rgb24 += dst_stride_rgb24;
  }
  return 0;
#endif
}

LYE_API
int lye_UYVYToRGB24Matrix(const uint8_t* src_uyvy,
                          int src_stride_uyvy,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width,
                          int height) {
  if (!src_uyvy || !dst_rgb24 || !yuvconstants ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_uyvy)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_UYVYTORGB24MATRIX)
  return libyuv::UYVYToRGB24Matrix(src_uyvy, src_stride_uyvy, dst_rgb24,
                                   dst_stride_rgb24, yuvconstants, width,
                                   height);
#else
  NormalizeVerticalFlip(src_uyvy, src_stride_uyvy, height);
  CoalesceContiguousRows(src_stride_uyvy, dst_stride_rgb24, width, height, 2, 3,
                         /*require_even_width=*/true);
  const YuvToRGB24RowFn UYVYToRGB24Row = SelectUYVYToRGB24Row(width);
  for (int y = 0; y < height; ++y) {
    UYVYToRGB24Row(src_uyvy, dst_rgb24, yuvconstants, width);
    src_uyvy += src_stride_uyvy;
    dst_rgb24 += dst_stride_rgb24;
  }
  return 0;
#endif
}

LYE_API
int lye_I400ToRGB24Matrix(const uint8_t* src_y,
                          int src_stride_y,
                          uint8_t* dst_rgb24,
                          int dst_stride_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width,
                          int height) {
  if (!src_y || !dst_rgb24 || !yuvconstants ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_y)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_I400TORGB24MATRIX)
  return libyuv::I400ToRGB24Matrix(src_y, src_stride_y, dst_rgb24,
                                   dst_stride_rgb24, yuvconstants, width,
                                   height);
#else
  NormalizeVerticalFlip(src_y, src_stride_y, height);
  CoalesceContiguousRows(src_stride_y, dst_stride_rgb24, width, height, 1, 3,
                         /*require_even_width=*/false);
  if (IsIdentityYuvToJ400(yuvconstants)) {
    const J400ToRGB24RowFn J400ToRGB24Row = SelectJ400ToRGB24Row(width);
    for (int y = 0; y < height; ++y) {
      J400ToRGB24Row(src_y, dst_rgb24, width);
      src_y += src_stride_y;
      dst_rgb24 += dst_stride_rgb24;
    }
    return 0;
  }
  const YuvToRGB24RowFn I400ToRGB24Row =
      SelectI400ToRGB24Row(width, yuvconstants);
  for (int y = 0; y < height; ++y) {
    I400ToRGB24Row(src_y, dst_rgb24, yuvconstants, width);
    src_y += src_stride_y;
    dst_rgb24 += dst_stride_rgb24;
  }
  return 0;
#endif
}

LYE_API
int lye_J400ToRGB24(const uint8_t* src_y,
                    int src_stride_y,
                    uint8_t* dst_rgb24,
                    int dst_stride_rgb24,
                    int width,
                    int height) {
  if (!src_y || !dst_rgb24 || !IsValidDimensions(width, height) ||
      !IsValidStride(src_stride_y)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_J400TORGB24)
  return libyuv::J400ToRGB24(src_y, src_stride_y, dst_rgb24, dst_stride_rgb24,
                             width, height);
#else
  NormalizeVerticalFlip(src_y, src_stride_y, height);
  CoalesceContiguousRows(src_stride_y, dst_stride_rgb24, width, height, 1, 3,
                         /*require_even_width=*/false);
  const J400ToRGB24RowFn J400ToRGB24Row = SelectJ400ToRGB24Row(width);
  for (int y = 0; y < height; ++y) {
    J400ToRGB24Row(src_y, dst_rgb24, width);
    src_y += src_stride_y;
    dst_rgb24 += dst_stride_rgb24;
  }
  return 0;
#endif
}

LYE_API
int lye_RGB24ToI420Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_u,
                          int dst_stride_u,
                          uint8_t* dst_v,
                          int dst_stride_v,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !dst_u || !dst_v ||
      !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TOI420MATRIX)
  return libyuv::RGB24ToI420Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                   dst_stride_y, dst_u, dst_stride_u, dst_v,
                                   dst_stride_v, argbconstants, width, height);
#else
  NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);
  const RGB24ToI420RowFn RGB24ToI420Row = SelectRGB24ToI420Row(width);
  if (RGB24ToI420Row) {
    for (int y = 0; y < height - 1; y += 2) {
      RGB24ToI420Row(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_u,
                     dst_v, argbconstants, width);
      src_rgb24 += static_cast<ptrdiff_t>(src_stride_rgb24) * 2;
      dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
      dst_u += dst_stride_u;
      dst_v += dst_stride_v;
    }
    if ((height & 1) != 0) {
      const RGBToUVRowFn RGBToUVRow = SelectRGBToUVRow(width);
      const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
      RGBToUVRow(src_rgb24, 0, dst_u, dst_v, argbconstants, width);
      RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    }
    return 0;
  }
  const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
  const RGBToUVRowFn RGBToUVRow = SelectRGBToUVRow(width);
  for (int y = 0; y < height - 1; y += 2) {
    RGBToUVRow(src_rgb24, src_stride_rgb24, dst_u, dst_v, argbconstants, width);
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    RGBToYRow(src_rgb24 + static_cast<ptrdiff_t>(src_stride_rgb24),
              dst_y + static_cast<ptrdiff_t>(dst_stride_y), argbconstants,
              width);
    src_rgb24 += static_cast<ptrdiff_t>(src_stride_rgb24) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_u += dst_stride_u;
    dst_v += dst_stride_v;
  }
  if ((height & 1) != 0) {
    RGBToUVRow(src_rgb24, 0, dst_u, dst_v, argbconstants, width);
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
  }
  return 0;
#endif
}

LYE_API
int lye_RGB24ToNV21Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          uint8_t* dst_vu,
                          int dst_stride_vu,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !dst_vu ||
      !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TONV21MATRIX)
  return libyuv::RGB24ToNV21Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                   dst_stride_y, dst_vu, dst_stride_vu,
                                   argbconstants, width, height);
#else
  NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);
  const struct libyuv::ArgbConstants vu_constants =
      MakeSwappedUvArgbConstants(argbconstants);
  const RGB24ToNV12RowFn RGB24ToNV21Row = SelectRGB24ToNV12Row(width);
  if (RGB24ToNV21Row) {
    for (int y = 0; y < height - 1; y += 2) {
      RGB24ToNV21Row(src_rgb24, src_stride_rgb24, dst_y, dst_stride_y, dst_vu,
                     &vu_constants, width);
      src_rgb24 += static_cast<ptrdiff_t>(src_stride_rgb24) * 2;
      dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
      dst_vu += dst_stride_vu;
    }
    if ((height & 1) != 0) {
      const RGBToNV12UVRowFn RGBToVURow = SelectRGBToNV12UVRow(width);
      const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
      RGBToVURow(src_rgb24, 0, dst_vu, &vu_constants, width);
      RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    }
    return 0;
  }
  const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
  const RGBToNV12UVRowFn RGBToVURow = SelectRGBToNV12UVRow(width);
  for (int y = 0; y < height - 1; y += 2) {
    RGBToVURow(src_rgb24, src_stride_rgb24, dst_vu, &vu_constants, width);
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    RGBToYRow(src_rgb24 + static_cast<ptrdiff_t>(src_stride_rgb24),
              dst_y + static_cast<ptrdiff_t>(dst_stride_y), argbconstants,
              width);
    src_rgb24 += static_cast<ptrdiff_t>(src_stride_rgb24) * 2;
    dst_y += static_cast<ptrdiff_t>(dst_stride_y) * 2;
    dst_vu += dst_stride_vu;
  }
  if ((height & 1) != 0) {
    RGBToVURow(src_rgb24, 0, dst_vu, &vu_constants, width);
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
  }
  return 0;
#endif
}

LYE_API
int lye_RGB24ToYUY2Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_yuy2,
                          int dst_stride_yuy2,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
#if defined(LYE_HAS_UPSTREAM_RGB24TOYUY2MATRIX)
  if (!src_rgb24 || !dst_yuy2 || !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
  return libyuv::RGB24ToYUY2Matrix(src_rgb24, src_stride_rgb24, dst_yuy2,
                                   dst_stride_yuy2, argbconstants, width,
                                   height);
#else
  return RGB24ToPacked422Matrix(src_rgb24, src_stride_rgb24, dst_yuy2,
                                dst_stride_yuy2, argbconstants, width, height,
                                /*is_uyvy=*/false);
#endif
}

LYE_API
int lye_RGB24ToUYVYMatrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_uyvy,
                          int dst_stride_uyvy,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
#if defined(LYE_HAS_UPSTREAM_RGB24TOUYVYMATRIX)
  if (!src_rgb24 || !dst_uyvy || !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
  return libyuv::RGB24ToUYVYMatrix(src_rgb24, src_stride_rgb24, dst_uyvy,
                                   dst_stride_uyvy, argbconstants, width,
                                   height);
#else
  return RGB24ToPacked422Matrix(src_rgb24, src_stride_rgb24, dst_uyvy,
                                dst_stride_uyvy, argbconstants, width, height,
                                /*is_uyvy=*/true);
#endif
}

LYE_API
int lye_RGB24ToI400Matrix(const uint8_t* src_rgb24,
                          int src_stride_rgb24,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
  if (!src_rgb24 || !dst_y || !IsThreeChannelArgbConstants(argbconstants) ||
      !IsValidDimensions(width, height) || !IsValidStride(src_stride_rgb24)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_RGB24TOI400MATRIX)
  return libyuv::RGB24ToI400Matrix(src_rgb24, src_stride_rgb24, dst_y,
                                   dst_stride_y, argbconstants, width, height);
#else
  NormalizeVerticalFlip(src_rgb24, src_stride_rgb24, height);
  CoalesceContiguousRows(src_stride_rgb24, dst_stride_y, width, height, 3, 1,
                         /*require_even_width=*/false);
  const RGBToYRowFn RGBToYRow = SelectRGBToYRow(width);
  for (int y = 0; y < height; ++y) {
    RGBToYRow(src_rgb24, dst_y, argbconstants, width);
    src_rgb24 += src_stride_rgb24;
    dst_y += dst_stride_y;
  }
  return 0;
#endif
}

}  // extern "C"
