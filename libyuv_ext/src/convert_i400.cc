#include "libyuv_ext/convert_i400.h"

#include <stddef.h>
#include <stdint.h>

#include "libyuv/convert.h"
#include "libyuv/cpu_id.h"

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

}  // extern "C"
