#include "libyuv_ext/convert_i400.h"

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"

#include "kernels.h"

namespace libyuv_ext {
namespace internal {

UYVYToYRowFn SelectUYVYToYRow(int width) {
  (void)width;
  UYVYToYRowFn fn = UYVYToYRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? UYVYToYRow_SSSE3 : UYVYToYRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? UYVYToYRow_AVX2 : UYVYToYRow_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  // AVX-512BW/VL kernels use BMI2 (bzhi), which is architecturally mandatory
  // on all x86_64 CPUs supporting AVX2 + AVX-512BW + AVX-512VL.
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = UYVYToYRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? UYVYToYRow_NEON : UYVYToYRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = UYVYToYRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = UYVYToYRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = UYVYToYRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? UYVYToYRow_LSX : UYVYToYRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? UYVYToYRow_LASX : UYVYToYRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? UYVYToYRow_WASMSIMD : UYVYToYRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

YUY2ToYRowFn SelectYUY2ToYRow(int width) {
  (void)width;
  YUY2ToYRowFn fn = YUY2ToYRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToYRow_SSSE3 : YUY2ToYRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? YUY2ToYRow_AVX2 : YUY2ToYRow_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = YUY2ToYRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToYRow_NEON : YUY2ToYRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = YUY2ToYRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = YUY2ToYRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = YUY2ToYRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToYRow_LSX : YUY2ToYRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? YUY2ToYRow_LASX : YUY2ToYRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToYRow_WASMSIMD : YUY2ToYRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

YuvToJ400RowFn SelectI400ToJ400Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants) {
  (void)width;
  if (!CanUseSimdYuvToJ400(yuvconstants)) {
    return I400ToJ400Row_C;
  }
  YuvToJ400RowFn fn = I400ToJ400Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? I400ToJ400Row_SSSE3 : I400ToJ400Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? I400ToJ400Row_AVX2 : I400ToJ400Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = I400ToJ400Row_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? I400ToJ400Row_NEON : I400ToJ400Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = I400ToJ400Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = I400ToJ400Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = I400ToJ400Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? I400ToJ400Row_LSX : I400ToJ400Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? I400ToJ400Row_LASX : I400ToJ400Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? I400ToJ400Row_WASMSIMD
                                : I400ToJ400Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

YuvToJ400RowFn SelectUYVYToJ400Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants) {
  (void)width;
  if (!CanUseSimdYuvToJ400(yuvconstants)) {
    return UYVYToJ400Row_C;
  }
  YuvToJ400RowFn fn = UYVYToJ400Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? UYVYToJ400Row_SSSE3 : UYVYToJ400Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? UYVYToJ400Row_AVX2 : UYVYToJ400Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = UYVYToJ400Row_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? UYVYToJ400Row_NEON : UYVYToJ400Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = UYVYToJ400Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = UYVYToJ400Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = UYVYToJ400Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? UYVYToJ400Row_LSX : UYVYToJ400Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? UYVYToJ400Row_LASX : UYVYToJ400Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? UYVYToJ400Row_WASMSIMD
                                : UYVYToJ400Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

YuvToJ400RowFn SelectYUY2ToJ400Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants) {
  (void)width;
  if (!CanUseSimdYuvToJ400(yuvconstants)) {
    return YUY2ToJ400Row_C;
  }
  YuvToJ400RowFn fn = YUY2ToJ400Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToJ400Row_SSSE3 : YUY2ToJ400Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? YUY2ToJ400Row_AVX2 : YUY2ToJ400Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = YUY2ToJ400Row_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToJ400Row_NEON : YUY2ToJ400Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = YUY2ToJ400Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = YUY2ToJ400Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = YUY2ToJ400Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToJ400Row_LSX : YUY2ToJ400Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? YUY2ToJ400Row_LASX : YUY2ToJ400Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToJ400Row_WASMSIMD
                                : YUY2ToJ400Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

GrayToI400RowFn SelectJ400ToI400Row(
    int width,
    const struct libyuv::ArgbConstants* argbconstants) {
  (void)width;
  if (!CanUseSimdGrayArgbScale(argbconstants)) {
    return J400ToI400Row_C;
  }
  GrayToI400RowFn fn = J400ToI400Row_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? J400ToI400Row_SSSE3 : J400ToI400Row_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? J400ToI400Row_AVX2 : J400ToI400Row_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = J400ToI400Row_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? J400ToI400Row_NEON : J400ToI400Row_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = J400ToI400Row_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = J400ToI400Row_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = J400ToI400Row_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? J400ToI400Row_LSX : J400ToI400Row_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? J400ToI400Row_LASX : J400ToI400Row_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? J400ToI400Row_WASMSIMD
                                : J400ToI400Row_Any_WASMSIMD;
  }
#endif
  return fn;
}

GrayToI400RowFn SelectUYVYToI400MatrixRow(
    int width,
    const struct libyuv::ArgbConstants* argbconstants) {
  (void)width;
  if (!CanUseSimdGrayArgbScale(argbconstants)) {
    return UYVYToI400MatrixRow_C;
  }
  GrayToI400RowFn fn = UYVYToI400MatrixRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? UYVYToI400MatrixRow_SSSE3
                                : UYVYToI400MatrixRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? UYVYToI400MatrixRow_AVX2
                                : UYVYToI400MatrixRow_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = UYVYToI400MatrixRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? UYVYToI400MatrixRow_NEON
                                : UYVYToI400MatrixRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = UYVYToI400MatrixRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = UYVYToI400MatrixRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = UYVYToI400MatrixRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? UYVYToI400MatrixRow_LSX
                                : UYVYToI400MatrixRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? UYVYToI400MatrixRow_LASX
                                : UYVYToI400MatrixRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? UYVYToI400MatrixRow_WASMSIMD
                                : UYVYToI400MatrixRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

GrayToI400RowFn SelectYUY2ToI400MatrixRow(
    int width,
    const struct libyuv::ArgbConstants* argbconstants) {
  (void)width;
  if (!CanUseSimdGrayArgbScale(argbconstants)) {
    return YUY2ToI400MatrixRow_C;
  }
  GrayToI400RowFn fn = YUY2ToI400MatrixRow_C;
#if defined(LYE_ENABLE_X86)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToI400MatrixRow_SSSE3
                                : YUY2ToI400MatrixRow_Any_SSSE3;
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    fn = IsAlignedTo(width, 32) ? YUY2ToI400MatrixRow_AVX2
                                : YUY2ToI400MatrixRow_Any_AVX2;
  }
#if defined(LYE_ENABLE_AVX512)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    fn = YUY2ToI400MatrixRow_AVX512BW;
  }
#endif
#endif
#if defined(LYE_ENABLE_NEON)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToI400MatrixRow_NEON
                                : YUY2ToI400MatrixRow_Any_NEON;
  }
#endif
#if defined(LYE_ENABLE_SVE2)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    fn = YUY2ToI400MatrixRow_SVE2;
  }
#endif
#if defined(LYE_ENABLE_SME)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    fn = YUY2ToI400MatrixRow_SME;
  }
#endif
#if defined(LYE_ENABLE_RVV)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasRVV)) {
    fn = YUY2ToI400MatrixRow_RVV;
  }
#endif
#if defined(LYE_ENABLE_LSX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLSX)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToI400MatrixRow_LSX
                                : YUY2ToI400MatrixRow_Any_LSX;
  }
#endif
#if defined(LYE_ENABLE_LASX)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasLASX)) {
    fn = IsAlignedTo(width, 32) ? YUY2ToI400MatrixRow_LASX
                                : YUY2ToI400MatrixRow_Any_LASX;
  }
#endif
#if defined(LYE_ENABLE_WASMSIMD)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD)) {
    fn = IsAlignedTo(width, 16) ? YUY2ToI400MatrixRow_WASMSIMD
                                : YUY2ToI400MatrixRow_Any_WASMSIMD;
  }
#endif
  return fn;
}

void J400ToI400MatrixCore(const uint8_t* src_y,
                          int src_stride_y,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height) {
  NormalizeVerticalFlip(src_y, src_stride_y, height);
  if (IsIdentityArgbToI400(argbconstants)) {
    if (src_y == dst_y && src_stride_y == dst_stride_y) {
      return;
    }
    libyuv::CopyPlane(src_y, src_stride_y, dst_y, dst_stride_y, width, height);
    return;
  }
  CoalesceContiguousRows(src_stride_y, dst_stride_y, width, height, 1, 1,
                         /*require_even_width=*/false);
  const GrayToI400RowFn J400ToI400Row =
      SelectJ400ToI400Row(width, argbconstants);
  for (int y = 0; y < height; ++y) {
    J400ToI400Row(src_y, dst_y, argbconstants, width);
    src_y += src_stride_y;
    dst_y += dst_stride_y;
  }
}

}  // namespace internal
}  // namespace libyuv_ext

extern "C" {

LYE_API
int lye_UYVYToI400(const uint8_t* src_uyvy,
                   int src_stride_uyvy,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   int width,
                   int height) {
  if (!src_uyvy || !dst_y ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_uyvy)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_UYVYTOI400)
  return libyuv::UYVYToI400(src_uyvy, src_stride_uyvy, dst_y, dst_stride_y,
                            width, height);
#else
  libyuv_ext::internal::NormalizeVerticalFlip(src_uyvy, src_stride_uyvy,
                                              height);
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_uyvy, dst_stride_y, width, height, 2, 1,
      /*require_even_width=*/true);

  const libyuv_ext::internal::UYVYToYRowFn UYVYToYRow =
      libyuv_ext::internal::SelectUYVYToYRow(width);
  for (int y = 0; y < height; ++y) {
    UYVYToYRow(src_uyvy, dst_y, width);
    src_uyvy += src_stride_uyvy;
    dst_y += dst_stride_y;
  }
  return 0;
#endif
}

LYE_API
int lye_YUY2ToI400(const uint8_t* src_yuy2,
                   int src_stride_yuy2,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   int width,
                   int height) {
  if (!src_yuy2 || !dst_y ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_yuy2)) {
    return -1;
  }
#if defined(LYE_HAS_UPSTREAM_YUY2TOI400)
  return libyuv::YUY2ToI400(src_yuy2, src_stride_yuy2, dst_y, dst_stride_y,
                            width, height);
#else
  libyuv_ext::internal::NormalizeVerticalFlip(src_yuy2, src_stride_yuy2,
                                              height);
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_yuy2, dst_stride_y, width, height, 2, 1,
      /*require_even_width=*/true);

  const libyuv_ext::internal::YUY2ToYRowFn YUY2ToYRow =
      libyuv_ext::internal::SelectYUY2ToYRow(width);
  for (int y = 0; y < height; ++y) {
    YUY2ToYRow(src_yuy2, dst_y, width);
    src_yuy2 += src_stride_yuy2;
    dst_y += dst_stride_y;
  }
  return 0;
#endif
}

LYE_API
int lye_I400ToJ400Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width,
                         int height) {
  if (!src_y || !dst_y || !yuvconstants ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_y)) {
    return -1;
  }
  libyuv_ext::internal::NormalizeVerticalFlip(src_y, src_stride_y, height);
  if (libyuv_ext::internal::IsIdentityYuvToJ400(yuvconstants)) {
    if (src_y == dst_y && src_stride_y == dst_stride_y) {
      return 0;
    }
    libyuv::CopyPlane(src_y, src_stride_y, dst_y, dst_stride_y, width, height);
    return 0;
  }
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_y, dst_stride_y, width, height, 1, 1,
      /*require_even_width=*/false);

  const libyuv_ext::internal::YuvToJ400RowFn I400ToJ400Row =
      libyuv_ext::internal::SelectI400ToJ400Row(width, yuvconstants);
  for (int y = 0; y < height; ++y) {
    I400ToJ400Row(src_y, dst_y, yuvconstants, width);
    src_y += src_stride_y;
    dst_y += dst_stride_y;
  }
  return 0;
}

LYE_API
int lye_UYVYToJ400Matrix(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width,
                         int height) {
  if (!src_uyvy || !dst_y || !yuvconstants ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_uyvy)) {
    return -1;
  }
  libyuv_ext::internal::NormalizeVerticalFlip(src_uyvy, src_stride_uyvy,
                                              height);
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_uyvy, dst_stride_y, width, height, 2, 1,
      /*require_even_width=*/true);

  if (libyuv_ext::internal::IsIdentityYuvToJ400(yuvconstants)) {
    const libyuv_ext::internal::UYVYToYRowFn UYVYToYRow =
        libyuv_ext::internal::SelectUYVYToYRow(width);
    for (int y = 0; y < height; ++y) {
      UYVYToYRow(src_uyvy, dst_y, width);
      src_uyvy += src_stride_uyvy;
      dst_y += dst_stride_y;
    }
    return 0;
  }

  const libyuv_ext::internal::YuvToJ400RowFn UYVYToJ400Row =
      libyuv_ext::internal::SelectUYVYToJ400Row(width, yuvconstants);
  for (int y = 0; y < height; ++y) {
    UYVYToJ400Row(src_uyvy, dst_y, yuvconstants, width);
    src_uyvy += src_stride_uyvy;
    dst_y += dst_stride_y;
  }
  return 0;
}

LYE_API
int lye_YUY2ToJ400Matrix(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width,
                         int height) {
  if (!src_yuy2 || !dst_y || !yuvconstants ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_yuy2)) {
    return -1;
  }
  libyuv_ext::internal::NormalizeVerticalFlip(src_yuy2, src_stride_yuy2,
                                              height);
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_yuy2, dst_stride_y, width, height, 2, 1,
      /*require_even_width=*/true);

  if (libyuv_ext::internal::IsIdentityYuvToJ400(yuvconstants)) {
    const libyuv_ext::internal::YUY2ToYRowFn YUY2ToYRow =
        libyuv_ext::internal::SelectYUY2ToYRow(width);
    for (int y = 0; y < height; ++y) {
      YUY2ToYRow(src_yuy2, dst_y, width);
      src_yuy2 += src_stride_yuy2;
      dst_y += dst_stride_y;
    }
    return 0;
  }

  const libyuv_ext::internal::YuvToJ400RowFn YUY2ToJ400Row =
      libyuv_ext::internal::SelectYUY2ToJ400Row(width, yuvconstants);
  for (int y = 0; y < height; ++y) {
    YUY2ToJ400Row(src_yuy2, dst_y, yuvconstants, width);
    src_yuy2 += src_stride_yuy2;
    dst_y += dst_stride_y;
  }
  return 0;
}

LYE_API
int lye_J400ToI400Matrix(const uint8_t* src_y,
                         int src_stride_y,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width,
                         int height) {
  if (!src_y || !dst_y ||
      !libyuv_ext::internal::IsThreeChannelArgbConstants(argbconstants) ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_y)) {
    return -1;
  }
  libyuv_ext::internal::J400ToI400MatrixCore(
      src_y, src_stride_y, dst_y, dst_stride_y, argbconstants, width, height);
  return 0;
}

LYE_API
int lye_UYVYToI400Matrix(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width,
                         int height) {
  if (!src_uyvy || !dst_y ||
      !libyuv_ext::internal::IsThreeChannelArgbConstants(argbconstants) ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_uyvy)) {
    return -1;
  }
  libyuv_ext::internal::NormalizeVerticalFlip(src_uyvy, src_stride_uyvy,
                                              height);
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_uyvy, dst_stride_y, width, height, 2, 1,
      /*require_even_width=*/true);

  if (libyuv_ext::internal::IsIdentityArgbToI400(argbconstants)) {
    const libyuv_ext::internal::UYVYToYRowFn UYVYToYRow =
        libyuv_ext::internal::SelectUYVYToYRow(width);
    for (int y = 0; y < height; ++y) {
      UYVYToYRow(src_uyvy, dst_y, width);
      src_uyvy += src_stride_uyvy;
      dst_y += dst_stride_y;
    }
    return 0;
  }

  const libyuv_ext::internal::GrayToI400RowFn UYVYToI400MatrixRow =
      libyuv_ext::internal::SelectUYVYToI400MatrixRow(width, argbconstants);
  for (int y = 0; y < height; ++y) {
    UYVYToI400MatrixRow(src_uyvy, dst_y, argbconstants, width);
    src_uyvy += src_stride_uyvy;
    dst_y += dst_stride_y;
  }
  return 0;
}

LYE_API
int lye_YUY2ToI400Matrix(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width,
                         int height) {
  if (!src_yuy2 || !dst_y ||
      !libyuv_ext::internal::IsThreeChannelArgbConstants(argbconstants) ||
      !libyuv_ext::internal::IsValidDimensions(width, height) ||
      !libyuv_ext::internal::IsValidStride(src_stride_yuy2)) {
    return -1;
  }
  libyuv_ext::internal::NormalizeVerticalFlip(src_yuy2, src_stride_yuy2,
                                              height);
  libyuv_ext::internal::CoalesceContiguousRows(
      src_stride_yuy2, dst_stride_y, width, height, 2, 1,
      /*require_even_width=*/true);

  if (libyuv_ext::internal::IsIdentityArgbToI400(argbconstants)) {
    const libyuv_ext::internal::YUY2ToYRowFn YUY2ToYRow =
        libyuv_ext::internal::SelectYUY2ToYRow(width);
    for (int y = 0; y < height; ++y) {
      YUY2ToYRow(src_yuy2, dst_y, width);
      src_yuy2 += src_stride_yuy2;
      dst_y += dst_stride_y;
    }
    return 0;
  }

  const libyuv_ext::internal::GrayToI400RowFn YUY2ToI400MatrixRow =
      libyuv_ext::internal::SelectYUY2ToI400MatrixRow(width, argbconstants);
  for (int y = 0; y < height; ++y) {
    YUY2ToI400MatrixRow(src_yuy2, dst_y, argbconstants, width);
    src_yuy2 += src_stride_yuy2;
    dst_y += dst_stride_y;
  }
  return 0;
}

}  // extern "C"
