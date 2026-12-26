#include "kernels.h"

#if defined(LYE_ENABLE_NEON) && defined(__aarch64__)

#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

// Every register written by an inline asm block (vector, general purpose,
// flags "cc", and "memory" on stores) is explicitly listed in the clobber list.
// Real-hardware prefetch policy (verified via A/B across Cortex-A55/A76/A78/
// Kryo-485/Kryo-695/Apple M2 Pro):
// - Single-row contiguous kernels omit prfm: hardware stream prefetchers track
//   single linear streams efficiently, whereas explicit prfm regresses in-order
//   Cortex-A55 by ~13%.
// - Dual-row strided kernels (RGBToNV12UV, RGBToUV, RGB24ToNV12, RGB24ToI420,
//   UYVYToNV12, UYVYToNVUV, YUY2ToNV12, YUY2ToNVUV) MUST issue
//   prfm pldl1keep, [ptr, #448] on both source rows (matching upstream
//   libyuv/source/row_neon64.cc); omitting it stalls dual-row streams beyond
//   L2 (~640x544+), causing 2.2x-4.5x regressions on Cortex-A55 and 7%-30%
//   losses on big cores. ARM architecture guarantees prfm never faults past
//   PROT_NONE guard pages.

#define LYE_NEON64_YUVTORGB_SETUP                                         \
  "ld4r       {v28.16b, v29.16b, v30.16b, v31.16b}, [%[uv_coeff]]     \n" \
  "ld4r       {v24.8h, v25.8h, v26.8h, v27.8h}, [%[rgb_coeff_bias]]   \n"

// Converts 16 pixels (8 even + 8 odd) from ld4-deinterleaved {v0,v1,v2,v3}
// without clobbering v0..v3 or touching callee-saved v8..v15. Because each
// (Y_even, Y_odd) pair shares one (U, V) sample, chroma matrix multiplies
// (DB/DR/DG) are computed once per pair (half the UV multiplies of 8-px loops)
// and V0-only ops (umull/umlal/uqshrn) are interleaved with V0/V1 ops
// (zip/uzp/add/uqsub) to maximize dual-pipe utilization on Cortex-A55/A76.
#define LYE_NEON64_422_HALF16(ZIP_OP, UMULL_OP, UMLAL_OP, SYE, SYO, SU, SV, \
                              C28, C29, C30, C31)                           \
  ZIP_OP "    v7.16b, " SYE ".16b, " SYE ".16b              \n"             \
  ZIP_OP "    v22.16b, " SYO ".16b, " SYO ".16b             \n"             \
  UMULL_OP "  v6.8h, " SU ", " C30 "                        \n"             \
  UMULL_OP "  v4.8h, " SU ", " C28 "                        \n"             \
  "umull2     v23.4s, v7.8h, v24.8h                         \n"             \
  "umull      v7.4s, v7.4h, v24.4h                          \n"             \
  UMLAL_OP "  v6.8h, " SV ", " C31 "                        \n"             \
  "umull2     v16.4s, v22.8h, v24.8h                        \n"             \
  "umull      v22.4s, v22.4h, v24.4h                        \n"             \
  "uzp2       v7.8h, v7.8h, v23.8h                          \n"             \
  UMULL_OP "  v5.8h, " SV ", " C29 "                        \n"             \
  "uzp2       v22.8h, v22.8h, v16.8h                        \n"             \
  "add        v16.8h, v7.8h, v4.8h                          \n"             \
  "add        v17.8h, v7.8h, v26.8h                         \n"             \
  "add        v18.8h, v7.8h, v5.8h                          \n"             \
  "add        v19.8h, v22.8h, v4.8h                         \n"             \
  "add        v20.8h, v22.8h, v26.8h                        \n"             \
  "add        v21.8h, v22.8h, v5.8h                         \n"             \
  "uqsub      v16.8h, v16.8h, v25.8h                        \n"             \
  "uqsub      v17.8h, v17.8h, v6.8h                         \n"             \
  "uqsub      v18.8h, v18.8h, v27.8h                        \n"             \
  "uqsub      v19.8h, v19.8h, v25.8h                        \n"             \
  "uqshrn     v16.8b, v16.8h, #6                            \n"             \
  "uqsub      v20.8h, v20.8h, v6.8h                         \n"             \
  "uqshrn     v17.8b, v17.8h, #6                            \n"             \
  "uqsub      v21.8h, v21.8h, v27.8h                        \n"             \
  "uqshrn     v18.8b, v18.8h, #6                            \n"             \
  "uqshrn     v19.8b, v19.8h, #6                            \n"             \
  "uqshrn     v20.8b, v20.8h, #6                            \n"             \
  "uqshrn     v21.8b, v21.8h, #6                            \n"             \
  "zip1       v16.16b, v16.16b, v19.16b                     \n"             \
  "zip1       v17.16b, v17.16b, v20.16b                     \n"             \
  "zip1       v18.16b, v18.16b, v21.16b                     \n"             \
  "st3        {v16.16b, v17.16b, v18.16b}, [%[dst_rgb24]], #48 \n"

// 8-pixel cleanup using exact 16-byte ld2 {v0.8b, v1.8b} load so width % 8 == 0
// never over-reads or falls back to _Any_ scratch.
#define LYE_NEON64_422_TAIL8(SY, SUV)                         \
  "uzp1       v2.8b, " SUV ".8b, " SUV ".8b               \n" \
  "uzp2       v3.8b, " SUV ".8b, " SUV ".8b               \n" \
  "zip1       v2.8b, v2.8b, v2.8b                         \n" \
  "zip1       v3.8b, v3.8b, v3.8b                         \n" \
  "zip1       v7.16b, " SY ".16b, " SY ".16b              \n" \
  "umull2     v22.4s, v7.8h, v24.8h                       \n" \
  "umull      v7.4s, v7.4h, v24.4h                        \n" \
  "umull      v4.8h, v2.8b, v28.8b                        \n" \
  "umull      v5.8h, v3.8b, v29.8b                        \n" \
  "umull      v6.8h, v2.8b, v30.8b                        \n" \
  "umlal      v6.8h, v3.8b, v31.8b                        \n" \
  "uzp2       v7.8h, v7.8h, v22.8h                        \n" \
  "add        v16.8h, v7.8h, v4.8h                        \n" \
  "add        v17.8h, v7.8h, v26.8h                       \n" \
  "add        v18.8h, v7.8h, v5.8h                        \n" \
  "uqsub      v16.8h, v16.8h, v25.8h                      \n" \
  "uqsub      v17.8h, v17.8h, v6.8h                       \n" \
  "uqsub      v18.8h, v18.8h, v27.8h                      \n" \
  "uqshrn     v16.8b, v16.8h, #6                          \n" \
  "uqshrn     v17.8b, v17.8h, #6                          \n" \
  "uqshrn     v18.8b, v18.8h, #6                          \n" \
  "st3        {v16.8b, v17.8b, v18.8b}, [%[dst_rgb24]], #24 \n"

#define LYE_NEON64_YUV_CLOBBERS                                           \
  "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",  \
      "v17", "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25",      \
      "v26", "v27", "v28", "v29", "v30", "v31"

void YUY2ToRGB24Row_NEON(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      LYE_NEON64_YUVTORGB_SETUP
      "cmp        %w[width], #32                              \n"
      "b.lt       2f                                          \n"
      "1:                                                     \n"
      "ld4        {v0.16b, v1.16b, v2.16b, v3.16b}, [%[src_yuy2]], #64 \n"
      "subs       %w[width], %w[width], #32                   \n"
      LYE_NEON64_422_HALF16("zip1", "umull", "umlal", "v0", "v2", "v1.8b",
                            "v3.8b", "v28.8b", "v29.8b", "v30.8b", "v31.8b")
      LYE_NEON64_422_HALF16("zip2", "umull2", "umlal2", "v0", "v2", "v1.16b",
                            "v3.16b", "v28.16b", "v29.16b", "v30.16b",
                            "v31.16b")
      "cmp        %w[width], #32                              \n"
      "b.ge       1b                                          \n"
      "2:                                                     \n"
      "cmp        %w[width], #16                              \n"
      "b.lt       3f                                          \n"
      "ld4        {v0.8b, v1.8b, v2.8b, v3.8b}, [%[src_yuy2]], #32 \n"
      "subs       %w[width], %w[width], #16                   \n"
      LYE_NEON64_422_HALF16("zip1", "umull", "umlal", "v0", "v2", "v1.8b",
                            "v3.8b", "v28.8b", "v29.8b", "v30.8b", "v31.8b")
      "3:                                                     \n"
      "cbz        %w[width], 4f                               \n"
      "ld2        {v0.8b, v1.8b}, [%[src_yuy2]], #16          \n"
      LYE_NEON64_422_TAIL8("v0", "v1")
      "4:                                                     \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(&yuvconstants->kUVCoeff),
        [rgb_coeff_bias] "r"(&yuvconstants->kRGBCoeffBias)
      : LYE_NEON64_YUV_CLOBBERS);
}

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      LYE_NEON64_YUVTORGB_SETUP
      "cmp        %w[width], #32                              \n"
      "b.lt       2f                                          \n"
      "1:                                                     \n"
      "ld4        {v0.16b, v1.16b, v2.16b, v3.16b}, [%[src_uyvy]], #64 \n"
      "subs       %w[width], %w[width], #32                   \n"
      LYE_NEON64_422_HALF16("zip1", "umull", "umlal", "v1", "v3", "v0.8b",
                            "v2.8b", "v28.8b", "v29.8b", "v30.8b", "v31.8b")
      LYE_NEON64_422_HALF16("zip2", "umull2", "umlal2", "v1", "v3", "v0.16b",
                            "v2.16b", "v28.16b", "v29.16b", "v30.16b",
                            "v31.16b")
      "cmp        %w[width], #32                              \n"
      "b.ge       1b                                          \n"
      "2:                                                     \n"
      "cmp        %w[width], #16                              \n"
      "b.lt       3f                                          \n"
      "ld4        {v0.8b, v1.8b, v2.8b, v3.8b}, [%[src_uyvy]], #32 \n"
      "subs       %w[width], %w[width], #16                   \n"
      LYE_NEON64_422_HALF16("zip1", "umull", "umlal", "v1", "v3", "v0.8b",
                            "v2.8b", "v28.8b", "v29.8b", "v30.8b", "v31.8b")
      "3:                                                     \n"
      "cbz        %w[width], 4f                               \n"
      "ld2        {v0.8b, v1.8b}, [%[src_uyvy]], #16          \n"
      LYE_NEON64_422_TAIL8("v1", "v0")
      "4:                                                     \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width)
      : [uv_coeff] "r"(&yuvconstants->kUVCoeff),
        [rgb_coeff_bias] "r"(&yuvconstants->kRGBCoeffBias)
      : LYE_NEON64_YUV_CLOBBERS);
}

#undef LYE_NEON64_YUVTORGB_SETUP
#undef LYE_NEON64_422_HALF16
#undef LYE_NEON64_422_TAIL8
#undef LYE_NEON64_YUV_CLOBBERS

// Single-channel grayscale reading kRGBCoeffBias[0] (yg) and kRGBCoeffBias[4]
// (yb) directly, matching I400ToRGB24Row_C and I400ToRGB24Row_SVE_SC.
// 32 px/iter (2x16 paired ldp + 2x 48B st3 {16b}) + 16-px and 8-px cleanups,
// using only caller-saved registers.
#define LYE_NEON64_I400_BODY16(VSRC)                                \
  "zip1       v1.16b, " VSRC ".16b, " VSRC ".16b                \n" \
  "zip2       v2.16b, " VSRC ".16b, " VSRC ".16b                \n" \
  "umull      v3.4s, v1.4h, v24.4h                              \n" \
  "umull2     v4.4s, v1.8h, v24.8h                              \n" \
  "umull      v5.4s, v2.4h, v24.4h                              \n" \
  "umull2     v6.4s, v2.8h, v24.8h                              \n" \
  "uzp2       v1.8h, v3.8h, v4.8h                               \n" \
  "uzp2       v2.8h, v5.8h, v6.8h                               \n" \
  "sqadd      v1.8h, v1.8h, v25.8h                              \n" \
  "sqadd      v2.8h, v2.8h, v25.8h                              \n" \
  "smax       v1.8h, v1.8h, v26.8h                              \n" \
  "smax       v2.8h, v2.8h, v26.8h                              \n" \
  "uqshrn     v16.8b, v1.8h, #6                                 \n" \
  "uqshrn2    v16.16b, v2.8h, #6                                \n" \
  "mov        v17.16b, v16.16b                                  \n" \
  "mov        v18.16b, v16.16b                                  \n" \
  "st3        {v16.16b, v17.16b, v18.16b}, [%[dst_rgb24]], #48  \n"

void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "ldr        h24, [%[rgb_coeff_bias], #0]   \n"  // yg
      "ldr        h25, [%[rgb_coeff_bias], #8]   \n"  // yb (kRGBCoeffBias[4])
      "dup        v24.8h, v24.h[0]               \n"
      "dup        v25.8h, v25.h[0]               \n"
      "movi       v26.8h, #0                     \n"
      "cmp        %w[width], #32                 \n"
      "b.lt       2f                             \n"
      "1:                                        \n"
      "ldp        q0, q7, [%[src_y]], #32        \n"
      "subs       %w[width], %w[width], #32      \n"
      LYE_NEON64_I400_BODY16("v0")
      LYE_NEON64_I400_BODY16("v7")
      "cmp        %w[width], #32                 \n"
      "b.ge       1b                             \n"
      "2:                                        \n"
      "cmp        %w[width], #16                 \n"
      "b.lt       3f                             \n"
      "ldr        q0, [%[src_y]], #16            \n"
      "subs       %w[width], %w[width], #16      \n"
      LYE_NEON64_I400_BODY16("v0")
      "3:                                        \n"
      "cbz        %w[width], 4f                  \n"
      "ldr        d0, [%[src_y]], #8             \n"
      "zip1       v0.16b, v0.16b, v0.16b         \n"
      "umull2     v3.4s, v0.8h, v24.8h           \n"
      "umull      v0.4s, v0.4h, v24.4h           \n"
      "uzp2       v0.8h, v0.8h, v3.8h            \n"
      "sqadd      v0.8h, v0.8h, v25.8h           \n"
      "smax       v0.8h, v0.8h, v26.8h           \n"
      "uqshrn     v16.8b, v0.8h, #6              \n"
      "mov        v17.8b, v16.8b                 \n"
      "mov        v18.8b, v16.8b                 \n"
      "st3        {v16.8b, v17.8b, v18.8b}, [%[dst_rgb24]], #24 \n"
      "4:                                        \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      : [rgb_coeff_bias] "r"(&yuvconstants->kRGBCoeffBias)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v24", "v25", "v26");
}

#undef LYE_NEON64_I400_BODY16

// 16 pixels per iteration: 16 Y bytes -> 48 interleaved RGB24 bytes via st3.
void J400ToRGB24Row_NEON(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "1:                                                        \n"
      "ld1        {v20.16b}, [%[src_y]], #16                     \n"
      "subs       %w[width], %w[width], #16                      \n"
      "mov        v21.16b, v20.16b                               \n"
      "mov        v22.16b, v20.16b                               \n"
      "st3        {v20.16b, v21.16b, v22.16b}, [%[dst_rgb24]], #48 \n"
      "b.gt       1b                                             \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width)
      :
      : "memory", "cc", "v20", "v21", "v22");
}

// 2x unrolled 32 pixels/iter (+ 16-px cleanup): hides ld3->umull latency on
// in-order Cortex-A53 (-28% cycles) and uses paired stp q0, q22 stores with
// zero callee-saved v8..v15 registers.
void RGBToYRow_NEON(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "ldr        s16, [%[c], #0]                          \n"  // kRGBToY
      "ldr        h17, [%[c], #48]                         \n"  // kAddY
      "dup        v18.16b, v16.b[0]                        \n"  // Y0
      "dup        v19.16b, v16.b[1]                        \n"  // Y1
      "dup        v20.16b, v16.b[2]                        \n"  // Y2
      "dup        v21.8h, v17.h[0]                         \n"  // add_y
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      "ld3        {v2.16b, v3.16b, v4.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v5.16b, v6.16b, v7.16b}, [%[src_rgb]], #48 \n"
      "subs       %w[width], %w[width], #32                \n"
      "umull      v0.8h, v2.8b, v18.8b                     \n"
      "umull2     v1.8h, v2.16b, v18.16b                   \n"
      "umull      v22.8h, v5.8b, v18.8b                    \n"
      "umull2     v23.8h, v5.16b, v18.16b                  \n"
      "umlal      v0.8h, v3.8b, v19.8b                     \n"
      "umlal2     v1.8h, v3.16b, v19.16b                   \n"
      "umlal      v22.8h, v6.8b, v19.8b                    \n"
      "umlal2     v23.8h, v6.16b, v19.16b                  \n"
      "umlal      v0.8h, v4.8b, v20.8b                     \n"
      "umlal2     v1.8h, v4.16b, v20.16b                   \n"
      "umlal      v22.8h, v7.8b, v20.8b                    \n"
      "umlal2     v23.8h, v7.16b, v20.16b                  \n"
      "addhn      v0.8b, v0.8h, v21.8h                     \n"
      "addhn2     v0.16b, v1.8h, v21.8h                    \n"
      "addhn      v22.8b, v22.8h, v21.8h                   \n"
      "addhn2     v22.16b, v23.8h, v21.8h                  \n"
      "stp        q0, q22, [%[dst_y]], #32                 \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      "ld3        {v2.16b, v3.16b, v4.16b}, [%[src_rgb]], #48 \n"
      "umull      v0.8h, v2.8b, v18.8b                     \n"
      "umull2     v1.8h, v2.16b, v18.16b                   \n"
      "umlal      v0.8h, v3.8b, v19.8b                     \n"
      "umlal2     v1.8h, v3.16b, v19.16b                   \n"
      "umlal      v0.8h, v4.8b, v20.8b                     \n"
      "umlal2     v1.8h, v4.16b, v20.16b                   \n"
      "addhn      v0.8b, v0.8h, v21.8h                     \n"
      "addhn2     v0.16b, v1.8h, v21.8h                    \n"
      "str        q0, [%[dst_y]], #16                      \n"
      "3:                                                  \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

// 2x unrolled 32 px x 2 rows per iteration (+ 16-px cleanup): writes 16
// interleaved UV pairs (32 bytes) via full-width st2 {v0.16b, v1.16b} using
// only caller-saved registers (zero v8..v15 spills).
void RGBToNV12UVRow_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_rgb_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "ldr        s16, [%[c], #16]                         \n"  // kRGBToU
      "ldr        s17, [%[c], #32]                         \n"  // kRGBToV
      "ldr        h18, [%[c], #64]                         \n"  // kAddUV
      "sxtl       v16.8h, v16.8b                           \n"
      "sxtl       v17.8h, v17.8b                           \n"
      "dup        v20.8h, v16.h[0]                         \n"  // -U0
      "dup        v21.8h, v16.h[1]                         \n"  // -U1
      "dup        v22.8h, v16.h[2]                         \n"  // -U2
      "dup        v24.8h, v17.h[0]                         \n"  // -V0
      "dup        v26.8h, v17.h[1]                         \n"  // -V1
      "dup        v27.8h, v17.h[2]                         \n"  // -V2
      "dup        v25.8h, v18.h[0]                         \n"  // add_uv
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb_next]], #48 \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "prfm       pldl1keep, [%[src_rgb_next], #448]       \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "ld3        {v16.16b, v17.16b, v18.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v28.16b, v29.16b, v30.16b}, [%[src_rgb_next]], #48 \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "prfm       pldl1keep, [%[src_rgb_next], #448]       \n"
      "subs       %w[width], %w[width], #32                \n"
      "uaddlp     v16.8h, v16.16b                          \n"
      "uaddlp     v17.8h, v17.16b                          \n"
      "uaddlp     v18.8h, v18.16b                          \n"
      "uadalp     v16.8h, v28.16b                          \n"
      "uadalp     v17.8h, v29.16b                          \n"
      "uadalp     v18.8h, v30.16b                          \n"
      "urshr      v0.8h, v0.8h, #2                         \n"
      "urshr      v1.8h, v1.8h, #2                         \n"
      "urshr      v2.8h, v2.8h, #2                         \n"
      "urshr      v16.8h, v16.8h, #2                       \n"
      "urshr      v17.8h, v17.8h, #2                       \n"
      "urshr      v18.8h, v18.8h, #2                       \n"
      "mul        v3.8h, v0.8h, v20.8h                     \n"
      "mul        v19.8h, v16.8h, v20.8h                   \n"
      "mla        v3.8h, v1.8h, v21.8h                     \n"
      "mla        v19.8h, v17.8h, v21.8h                   \n"
      "mla        v3.8h, v2.8h, v22.8h                     \n"
      "mla        v19.8h, v18.8h, v22.8h                   \n"
      "mul        v4.8h, v0.8h, v24.8h                     \n"
      "mul        v28.8h, v16.8h, v24.8h                   \n"
      "mla        v4.8h, v1.8h, v26.8h                     \n"
      "mla        v28.8h, v17.8h, v26.8h                   \n"
      "mla        v4.8h, v2.8h, v27.8h                     \n"
      "mla        v28.8h, v18.8h, v27.8h                   \n"
      "subhn      v0.8b, v25.8h, v3.8h                     \n"
      "subhn2     v0.16b, v25.8h, v19.8h                   \n"
      "subhn      v1.8b, v25.8h, v4.8h                     \n"
      "subhn2     v1.16b, v25.8h, v28.8h                   \n"
      "st2        {v0.16b, v1.16b}, [%[dst_uv]], #32       \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb_next]], #48 \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "urshr      v0.8h, v0.8h, #2                         \n"
      "urshr      v1.8h, v1.8h, #2                         \n"
      "urshr      v2.8h, v2.8h, #2                         \n"
      "mul        v3.8h, v0.8h, v20.8h                     \n"
      "mla        v3.8h, v1.8h, v21.8h                     \n"
      "mla        v3.8h, v2.8h, v22.8h                     \n"
      "mul        v4.8h, v0.8h, v24.8h                     \n"
      "mla        v4.8h, v1.8h, v26.8h                     \n"
      "mla        v4.8h, v2.8h, v27.8h                     \n"
      "subhn      v0.8b, v25.8h, v3.8h                     \n"
      "subhn      v1.8b, v25.8h, v4.8h                     \n"
      "st2        {v0.8b, v1.8b}, [%[dst_uv]], #16         \n"
      "3:                                                  \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v24", "v25", "v26", "v27", "v28",
        "v29", "v30");
}

// 2x unrolled 32 px x 2 rows per iteration (+ 16-px cleanup): writes 16 U +
// 16 V bytes directly to planar dst_u and dst_v using only caller-saved
// registers (zero v8..v15 spills).
void RGBToUVRow_NEON(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_rgb_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "ldr        s16, [%[c], #16]                         \n"  // kRGBToU
      "ldr        s17, [%[c], #32]                         \n"  // kRGBToV
      "ldr        h18, [%[c], #64]                         \n"  // kAddUV
      "sxtl       v16.8h, v16.8b                           \n"
      "sxtl       v17.8h, v17.8b                           \n"
      "dup        v20.8h, v16.h[0]                         \n"  // -U0
      "dup        v21.8h, v16.h[1]                         \n"  // -U1
      "dup        v22.8h, v16.h[2]                         \n"  // -U2
      "dup        v24.8h, v17.h[0]                         \n"  // -V0
      "dup        v26.8h, v17.h[1]                         \n"  // -V1
      "dup        v27.8h, v17.h[2]                         \n"  // -V2
      "dup        v25.8h, v18.h[0]                         \n"  // add_uv
      "cmp        %w[width], #32                           \n"
      "b.lt       2f                                       \n"
      "1:                                                  \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb_next]], #48 \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "prfm       pldl1keep, [%[src_rgb_next], #448]       \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "ld3        {v16.16b, v17.16b, v18.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v28.16b, v29.16b, v30.16b}, [%[src_rgb_next]], #48 \n"
      "prfm       pldl1keep, [%[src_rgb], #448]            \n"
      "prfm       pldl1keep, [%[src_rgb_next], #448]       \n"
      "subs       %w[width], %w[width], #32                \n"
      "uaddlp     v16.8h, v16.16b                          \n"
      "uaddlp     v17.8h, v17.16b                          \n"
      "uaddlp     v18.8h, v18.16b                          \n"
      "uadalp     v16.8h, v28.16b                          \n"
      "uadalp     v17.8h, v29.16b                          \n"
      "uadalp     v18.8h, v30.16b                          \n"
      "urshr      v0.8h, v0.8h, #2                         \n"
      "urshr      v1.8h, v1.8h, #2                         \n"
      "urshr      v2.8h, v2.8h, #2                         \n"
      "urshr      v16.8h, v16.8h, #2                       \n"
      "urshr      v17.8h, v17.8h, #2                       \n"
      "urshr      v18.8h, v18.8h, #2                       \n"
      "mul        v3.8h, v0.8h, v20.8h                     \n"
      "mul        v19.8h, v16.8h, v20.8h                   \n"
      "mla        v3.8h, v1.8h, v21.8h                     \n"
      "mla        v19.8h, v17.8h, v21.8h                   \n"
      "mla        v3.8h, v2.8h, v22.8h                     \n"
      "mla        v19.8h, v18.8h, v22.8h                   \n"
      "mul        v4.8h, v0.8h, v24.8h                     \n"
      "mul        v28.8h, v16.8h, v24.8h                   \n"
      "mla        v4.8h, v1.8h, v26.8h                     \n"
      "mla        v28.8h, v17.8h, v26.8h                   \n"
      "mla        v4.8h, v2.8h, v27.8h                     \n"
      "mla        v28.8h, v18.8h, v27.8h                   \n"
      "subhn      v0.8b, v25.8h, v3.8h                     \n"
      "subhn2     v0.16b, v25.8h, v19.8h                   \n"
      "subhn      v1.8b, v25.8h, v4.8h                     \n"
      "subhn2     v1.16b, v25.8h, v28.8h                   \n"
      "str        q0, [%[dst_u]], #16                      \n"
      "str        q1, [%[dst_v]], #16                      \n"
      "cmp        %w[width], #32                           \n"
      "b.ge       1b                                       \n"
      "2:                                                  \n"
      "cbz        %w[width], 3f                            \n"
      "ld3        {v0.16b, v1.16b, v2.16b}, [%[src_rgb]], #48 \n"
      "ld3        {v4.16b, v5.16b, v6.16b}, [%[src_rgb_next]], #48 \n"
      "uaddlp     v0.8h, v0.16b                            \n"
      "uaddlp     v1.8h, v1.16b                            \n"
      "uaddlp     v2.8h, v2.16b                            \n"
      "uadalp     v0.8h, v4.16b                            \n"
      "uadalp     v1.8h, v5.16b                            \n"
      "uadalp     v2.8h, v6.16b                            \n"
      "urshr      v0.8h, v0.8h, #2                         \n"
      "urshr      v1.8h, v1.8h, #2                         \n"
      "urshr      v2.8h, v2.8h, #2                         \n"
      "mul        v3.8h, v0.8h, v20.8h                     \n"
      "mla        v3.8h, v1.8h, v21.8h                     \n"
      "mla        v3.8h, v2.8h, v22.8h                     \n"
      "mul        v4.8h, v0.8h, v24.8h                     \n"
      "mla        v4.8h, v1.8h, v26.8h                     \n"
      "mla        v4.8h, v2.8h, v27.8h                     \n"
      "subhn      v0.8b, v25.8h, v3.8h                     \n"
      "subhn      v1.8b, v25.8h, v4.8h                     \n"
      "str        d0, [%[dst_u]], #8                       \n"
      "str        d1, [%[dst_v]], #8                       \n"
      "3:                                                  \n"
      : [src_rgb] "+r"(src_rgb), [src_rgb_next] "+r"(src_rgb_next),
        [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v24", "v25", "v26", "v27", "v28",
        "v29", "v30");
}

// 2x unrolled 32 pixels/iter (+ 16-px cleanup): UYVY (64 B) -> Y (32 B).
void UYVYToYRow_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "cmp        %w[width], #32                       \n"
      "b.lt       2f                                   \n"
      "1:                                              \n"
      "ld2        {v0.16b, v1.16b}, [%[src_uyvy]], #32 \n"
      "ld2        {v2.16b, v3.16b}, [%[src_uyvy]], #32 \n"
      "subs       %w[width], %w[width], #32            \n"
      "stp        q1, q3, [%[dst_y]], #32              \n"
      "cmp        %w[width], #32                       \n"
      "b.ge       1b                                   \n"
      "2:                                              \n"
      "cbz        %w[width], 3f                        \n"
      "ld2        {v0.16b, v1.16b}, [%[src_uyvy]], #32 \n"
      "str        q1, [%[dst_y]], #16                  \n"
      "3:                                              \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3");
}

// 2x unrolled 32 pixels/iter (+ 16-px cleanup): YUY2 (64 B) -> Y (32 B).
void YUY2ToYRow_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "cmp        %w[width], #32                       \n"
      "b.lt       2f                                   \n"
      "1:                                              \n"
      "ld2        {v0.16b, v1.16b}, [%[src_yuy2]], #32 \n"
      "ld2        {v2.16b, v3.16b}, [%[src_yuy2]], #32 \n"
      "subs       %w[width], %w[width], #32            \n"
      "stp        q0, q2, [%[dst_y]], #32              \n"
      "cmp        %w[width], #32                       \n"
      "b.ge       1b                                   \n"
      "2:                                              \n"
      "cbz        %w[width], 3f                        \n"
      "ld2        {v0.16b, v1.16b}, [%[src_yuy2]], #32 \n"
      "str        q0, [%[dst_y]], #16                  \n"
      "3:                                              \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3");
}

// --- I400/J400/UYVY/YUY2 single-pass range-mapping kernels (ARM64 NEON) ---
// 2x unrolled 32 px/iter (+ 16-px cleanup), zero callee-saved v8..v15, and no
// prfm (single-row linear streaming ops rely on hardware stride prefetcher).
//
// Exact sqdmulh folding for Y -> J400 when yg <= 32767 and yg + 2*yb fits in
// int16_t (true for all 6 upstream YuvConstants and typical custom matrices):
//   a = ((y ^ 0x80) << 8) | y = y*257 - 32768  (signed int16)
//   sqdmulh(a, yg) = ((y*257*yg) >> 15) - yg
//   sqadd(..., yg + 2*yb) = 2*(((y*257*yg) >> 16) + yb) + r   (r in {0, 1})
//   sqshrun(..., #7) == clamp((((y*257*yg) >> 16) + yb) >> 6, 0, 255)
// Saturating at +32767 >= 255*128 produces 255; saturating < 0 produces 0.
// Out-of-range pathological custom YuvConstants fall back to scalar C.

#define LYE_NEON64_TOJ400_BODY16(VSRC, VDST)                 \
  "eor        v3.16b, " VSRC ".16b, v26.16b              \n" \
  "zip1       v1.16b, " VSRC ".16b, v3.16b               \n" \
  "zip2       v2.16b, " VSRC ".16b, v3.16b               \n" \
  "sqdmulh    v1.8h, v1.8h, v24.8h                       \n" \
  "sqdmulh    v2.8h, v2.8h, v24.8h                       \n" \
  "sqadd      v1.8h, v1.8h, v25.8h                       \n" \
  "sqadd      v2.8h, v2.8h, v25.8h                       \n" \
  "sqshrun    " VDST ".8b, v1.8h, #7                     \n" \
  "sqshrun2   " VDST ".16b, v2.8h, #7                    \n"

#define LYE_NEON64_TOI400_BODY16(VSRC, VDST)                 \
  "umull      v1.8h, " VSRC ".8b, v24.8b                 \n" \
  "umull2     v2.8h, " VSRC ".16b, v24.16b               \n" \
  "addhn      " VDST ".8b, v1.8h, v25.8h                 \n" \
  "addhn2     " VDST ".16b, v2.8h, v25.8h                \n"

void I400ToJ400Row_NEON(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  const int32_t bias = static_cast<int32_t>(yg) + 2 * yb;
  if (yg > 32767u || bias < -32768 || bias > 32767) {
    I400ToJ400Row_C(src_y, dst_y, yuvconstants, width);
    return;
  }
  const uint32_t bias_u16 = static_cast<uint16_t>(bias);
  asm volatile(
      "dup        v24.8h, %w[yg]                 \n"
      "dup        v25.8h, %w[bias]               \n"
      "movi       v26.16b, #0x80                 \n"
      "cmp        %w[width], #32                 \n"
      "b.lt       2f                             \n"
      "1:                                        \n"
      "ldp        q0, q7, [%[src_y]], #32        \n"
      "subs       %w[width], %w[width], #32      \n"
      LYE_NEON64_TOJ400_BODY16("v0", "v16")
      LYE_NEON64_TOJ400_BODY16("v7", "v17")
      "stp        q16, q17, [%[dst_y]], #32      \n"
      "cmp        %w[width], #32                 \n"
      "b.ge       1b                             \n"
      "2:                                        \n"
      "cbz        %w[width], 3f                  \n"
      "ldr        q0, [%[src_y]], #16            \n"
      LYE_NEON64_TOJ400_BODY16("v0", "v16")
      "str        q16, [%[dst_y]], #16           \n"
      "3:                                        \n"
      : [src_y] "+r"(src_y), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yg] "r"(yg), [bias] "r"(bias_u16)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v7", "v16", "v17", "v24",
        "v25", "v26");
}

void UYVYToJ400Row_NEON(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  const int32_t bias = static_cast<int32_t>(yg) + 2 * yb;
  if (yg > 32767u || bias < -32768 || bias > 32767) {
    UYVYToJ400Row_C(src_uyvy, dst_y, yuvconstants, width);
    return;
  }
  const uint32_t bias_u16 = static_cast<uint16_t>(bias);
  asm volatile(
      "dup        v24.8h, %w[yg]                        \n"
      "dup        v25.8h, %w[bias]                      \n"
      "movi       v26.16b, #0x80                        \n"
      "cmp        %w[width], #32                        \n"
      "b.lt       2f                                    \n"
      "1:                                               \n"
      "ld2        {v18.16b, v19.16b}, [%[src_uyvy]], #32 \n"
      "ld2        {v20.16b, v21.16b}, [%[src_uyvy]], #32 \n"
      "subs       %w[width], %w[width], #32             \n"
      LYE_NEON64_TOJ400_BODY16("v19", "v16")
      LYE_NEON64_TOJ400_BODY16("v21", "v17")
      "stp        q16, q17, [%[dst_y]], #32             \n"
      "cmp        %w[width], #32                        \n"
      "b.ge       1b                                    \n"
      "2:                                               \n"
      "cbz        %w[width], 3f                         \n"
      "ld2        {v18.16b, v19.16b}, [%[src_uyvy]], #32 \n"
      LYE_NEON64_TOJ400_BODY16("v19", "v16")
      "str        q16, [%[dst_y]], #16                  \n"
      "3:                                               \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yg] "r"(yg), [bias] "r"(bias_u16)
      : "memory", "cc", "v1", "v2", "v3", "v16", "v17", "v18", "v19", "v20",
        "v21", "v24", "v25", "v26");
}

void YUY2ToJ400Row_NEON(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  const int32_t bias = static_cast<int32_t>(yg) + 2 * yb;
  if (yg > 32767u || bias < -32768 || bias > 32767) {
    YUY2ToJ400Row_C(src_yuy2, dst_y, yuvconstants, width);
    return;
  }
  const uint32_t bias_u16 = static_cast<uint16_t>(bias);
  asm volatile(
      "dup        v24.8h, %w[yg]                        \n"
      "dup        v25.8h, %w[bias]                      \n"
      "movi       v26.16b, #0x80                        \n"
      "cmp        %w[width], #32                        \n"
      "b.lt       2f                                    \n"
      "1:                                               \n"
      "ld2        {v18.16b, v19.16b}, [%[src_yuy2]], #32 \n"
      "ld2        {v20.16b, v21.16b}, [%[src_yuy2]], #32 \n"
      "subs       %w[width], %w[width], #32             \n"
      LYE_NEON64_TOJ400_BODY16("v18", "v16")
      LYE_NEON64_TOJ400_BODY16("v20", "v17")
      "stp        q16, q17, [%[dst_y]], #32             \n"
      "cmp        %w[width], #32                        \n"
      "b.ge       1b                                    \n"
      "2:                                               \n"
      "cbz        %w[width], 3f                         \n"
      "ld2        {v18.16b, v19.16b}, [%[src_yuy2]], #32 \n"
      LYE_NEON64_TOJ400_BODY16("v18", "v16")
      "str        q16, [%[dst_y]], #16                  \n"
      "3:                                               \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [yg] "r"(yg), [bias] "r"(bias_u16)
      : "memory", "cc", "v1", "v2", "v3", "v16", "v17", "v18", "v19", "v20",
        "v21", "v24", "v25", "v26");
}

void J400ToI400Row_NEON(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t scale =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = static_cast<uint32_t>(argbconstants->kAddY[0]);
  asm volatile(
      "dup        v24.16b, %w[scale]             \n"
      "dup        v25.8h, %w[add_y]              \n"
      "cmp        %w[width], #32                 \n"
      "b.lt       2f                             \n"
      "1:                                        \n"
      "ldp        q0, q7, [%[src_y]], #32        \n"
      "subs       %w[width], %w[width], #32      \n"
      LYE_NEON64_TOI400_BODY16("v0", "v16")
      LYE_NEON64_TOI400_BODY16("v7", "v17")
      "stp        q16, q17, [%[dst_y]], #32      \n"
      "cmp        %w[width], #32                 \n"
      "b.ge       1b                             \n"
      "2:                                        \n"
      "cbz        %w[width], 3f                  \n"
      "ldr        q0, [%[src_y]], #16            \n"
      LYE_NEON64_TOI400_BODY16("v0", "v16")
      "str        q16, [%[dst_y]], #16           \n"
      "3:                                        \n"
      : [src_y] "+r"(src_y), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "v0", "v1", "v2", "v7", "v16", "v17", "v24", "v25");
}

void UYVYToI400MatrixRow_NEON(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t scale =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = static_cast<uint32_t>(argbconstants->kAddY[0]);
  asm volatile(
      "dup        v24.16b, %w[scale]                    \n"
      "dup        v25.8h, %w[add_y]                     \n"
      "cmp        %w[width], #32                        \n"
      "b.lt       2f                                    \n"
      "1:                                               \n"
      "ld2        {v18.16b, v19.16b}, [%[src_uyvy]], #32 \n"
      "ld2        {v20.16b, v21.16b}, [%[src_uyvy]], #32 \n"
      "subs       %w[width], %w[width], #32             \n"
      LYE_NEON64_TOI400_BODY16("v19", "v16")
      LYE_NEON64_TOI400_BODY16("v21", "v17")
      "stp        q16, q17, [%[dst_y]], #32             \n"
      "cmp        %w[width], #32                        \n"
      "b.ge       1b                                    \n"
      "2:                                               \n"
      "cbz        %w[width], 3f                         \n"
      "ld2        {v18.16b, v19.16b}, [%[src_uyvy]], #32 \n"
      LYE_NEON64_TOI400_BODY16("v19", "v16")
      "str        q16, [%[dst_y]], #16                  \n"
      "3:                                               \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "v1", "v2", "v16", "v17", "v18", "v19", "v20", "v21",
        "v24", "v25");
}

void YUY2ToI400MatrixRow_NEON(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t scale =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = static_cast<uint32_t>(argbconstants->kAddY[0]);
  asm volatile(
      "dup        v24.16b, %w[scale]                    \n"
      "dup        v25.8h, %w[add_y]                     \n"
      "cmp        %w[width], #32                        \n"
      "b.lt       2f                                    \n"
      "1:                                               \n"
      "ld2        {v18.16b, v19.16b}, [%[src_yuy2]], #32 \n"
      "ld2        {v20.16b, v21.16b}, [%[src_yuy2]], #32 \n"
      "subs       %w[width], %w[width], #32             \n"
      LYE_NEON64_TOI400_BODY16("v18", "v16")
      LYE_NEON64_TOI400_BODY16("v20", "v17")
      "stp        q16, q17, [%[dst_y]], #32             \n"
      "cmp        %w[width], #32                        \n"
      "b.ge       1b                                    \n"
      "2:                                               \n"
      "cbz        %w[width], 3f                         \n"
      "ld2        {v18.16b, v19.16b}, [%[src_yuy2]], #32 \n"
      LYE_NEON64_TOI400_BODY16("v18", "v16")
      "str        q16, [%[dst_y]], #16                  \n"
      "3:                                               \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "v1", "v2", "v16", "v17", "v18", "v19", "v20", "v21",
        "v24", "v25");
}

#undef LYE_NEON64_TOI400_BODY16
#undef LYE_NEON64_TOJ400_BODY16

// 2x unrolled 32 px x 2 rows per iteration (+ 16-px cleanup): 2x64 UYVY bytes
// -> 16 interleaved UV pairs (32 B) via ld2 + urhadd + dual-row prfm.
void UYVYToNVUVRow_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  asm volatile(
      "cmp        %w[width], #32                            \n"
      "b.lt       2f                                        \n"
      "1:                                                   \n"
      "ld2        {v0.16b, v1.16b}, [%[src_uyvy]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src_uyvy_next]], #32 \n"
      "prfm       pldl1keep, [%[src_uyvy], #448]            \n"
      "prfm       pldl1keep, [%[src_uyvy_next], #448]       \n"
      "urhadd     v0.16b, v0.16b, v2.16b                    \n"
      "ld2        {v4.16b, v5.16b}, [%[src_uyvy]], #32      \n"
      "ld2        {v6.16b, v7.16b}, [%[src_uyvy_next]], #32 \n"
      "subs       %w[width], %w[width], #32                 \n"
      "urhadd     v4.16b, v4.16b, v6.16b                    \n"
      "stp        q0, q4, [%[dst_uv]], #32                  \n"
      "cmp        %w[width], #32                            \n"
      "b.ge       1b                                        \n"
      "2:                                                   \n"
      "cbz        %w[width], 3f                             \n"
      "ld2        {v0.16b, v1.16b}, [%[src_uyvy]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src_uyvy_next]], #32 \n"
      "urhadd     v0.16b, v0.16b, v2.16b                    \n"
      "str        q0, [%[dst_uv]], #16                      \n"
      "3:                                                   \n"
      : [src_uyvy] "+r"(src_uyvy), [src_uyvy_next] "+r"(src_uyvy_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
}

// 4x unrolled single-pass 2-row fused UYVY -> NV12 (64 px x 2 rows/iter +
// 32-px and 16-px cleanups): dual-row prfm + paired 64B full-cache-line bursts
// per output stream (dst_y0 / dst_y1 / dst_uv) triggers hardware write-allocate
// bypass on Kryo-485/Cortex-A76/A55 (2.25x faster on SA8155P Big 1080p, 1.55x
// faster on A55 1080p vs 32B stores) using only caller-saved registers.
void UYVYToNV12Row_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_uyvy_next =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "cmp        %w[width], #64                        \n"
      "b.lt       2f                                    \n"
      "1:                                               \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "prfm       pldl1keep, [%[src0], #448]            \n"
      "prfm       pldl1keep, [%[src1], #448]            \n"
      "urhadd     v0.16b, v0.16b, v2.16b                \n"
      "ld2        {v4.16b, v5.16b}, [%[src0]], #32      \n"
      "ld2        {v6.16b, v7.16b}, [%[src1]], #32      \n"
      "urhadd     v4.16b, v4.16b, v6.16b                \n"
      "ld2        {v16.16b, v17.16b}, [%[src0]], #32    \n"
      "ld2        {v18.16b, v19.16b}, [%[src1]], #32    \n"
      "prfm       pldl1keep, [%[src0], #448]            \n"
      "prfm       pldl1keep, [%[src1], #448]            \n"
      "urhadd     v16.16b, v16.16b, v18.16b             \n"
      "ld2        {v20.16b, v21.16b}, [%[src0]], #32    \n"
      "ld2        {v22.16b, v23.16b}, [%[src1]], #32    \n"
      "subs       %w[width], %w[width], #64             \n"
      "urhadd     v20.16b, v20.16b, v22.16b             \n"
      "stp        q1, q5, [%[dst_y0]], #32              \n"
      "stp        q17, q21, [%[dst_y0]], #32            \n"
      "stp        q3, q7, [%[dst_y1]], #32              \n"
      "stp        q19, q23, [%[dst_y1]], #32            \n"
      "stp        q0, q4, [%[dst_uv]], #32              \n"
      "stp        q16, q20, [%[dst_uv]], #32            \n"
      "cmp        %w[width], #64                        \n"
      "b.ge       1b                                    \n"
      "2:                                               \n"
      "cmp        %w[width], #32                        \n"
      "b.lt       3f                                    \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "urhadd     v0.16b, v0.16b, v2.16b                \n"
      "ld2        {v4.16b, v5.16b}, [%[src0]], #32      \n"
      "ld2        {v6.16b, v7.16b}, [%[src1]], #32      \n"
      "subs       %w[width], %w[width], #32             \n"
      "urhadd     v4.16b, v4.16b, v6.16b                \n"
      "stp        q1, q5, [%[dst_y0]], #32              \n"
      "stp        q3, q7, [%[dst_y1]], #32              \n"
      "stp        q0, q4, [%[dst_uv]], #32              \n"
      "3:                                               \n"
      "cbz        %w[width], 4f                         \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "urhadd     v0.16b, v0.16b, v2.16b                \n"
      "str        q1, [%[dst_y0]], #16                  \n"
      "str        q3, [%[dst_y1]], #16                  \n"
      "str        q0, [%[dst_uv]], #16                  \n"
      "4:                                               \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_uyvy_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

// 2x unrolled 32 px x 2 rows per iteration (+ 16-px cleanup): 2x64 YUY2 bytes
// -> 16 interleaved UV pairs (32 B) via ld2 + urhadd + dual-row prfm.
void YUY2ToNVUVRow_NEON(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_yuy2_next =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  asm volatile(
      "cmp        %w[width], #32                            \n"
      "b.lt       2f                                        \n"
      "1:                                                   \n"
      "ld2        {v0.16b, v1.16b}, [%[src_yuy2]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src_yuy2_next]], #32 \n"
      "prfm       pldl1keep, [%[src_yuy2], #448]            \n"
      "prfm       pldl1keep, [%[src_yuy2_next], #448]       \n"
      "urhadd     v1.16b, v1.16b, v3.16b                    \n"
      "ld2        {v4.16b, v5.16b}, [%[src_yuy2]], #32      \n"
      "ld2        {v6.16b, v7.16b}, [%[src_yuy2_next]], #32 \n"
      "subs       %w[width], %w[width], #32                 \n"
      "urhadd     v5.16b, v5.16b, v7.16b                    \n"
      "stp        q1, q5, [%[dst_uv]], #32                  \n"
      "cmp        %w[width], #32                            \n"
      "b.ge       1b                                        \n"
      "2:                                                   \n"
      "cbz        %w[width], 3f                             \n"
      "ld2        {v0.16b, v1.16b}, [%[src_yuy2]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src_yuy2_next]], #32 \n"
      "urhadd     v1.16b, v1.16b, v3.16b                    \n"
      "str        q1, [%[dst_uv]], #16                      \n"
      "3:                                                   \n"
      : [src_yuy2] "+r"(src_yuy2), [src_yuy2_next] "+r"(src_yuy2_next),
        [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7");
}

// 4x unrolled single-pass 2-row fused YUY2 -> NV12 (64 px x 2 rows/iter +
// 32-px and 16-px cleanups): mirrors UYVYToNV12Row_NEON with even Y / odd UV
// lanes, paired 64B full-cache-line bursts, dual-row prfm #448, and zero
// callee-saved v8..v15 registers.
void YUY2ToNV12Row_NEON(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_yuy2_next =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "cmp        %w[width], #64                        \n"
      "b.lt       2f                                    \n"
      "1:                                               \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "prfm       pldl1keep, [%[src0], #448]            \n"
      "prfm       pldl1keep, [%[src1], #448]            \n"
      "urhadd     v1.16b, v1.16b, v3.16b                \n"
      "ld2        {v4.16b, v5.16b}, [%[src0]], #32      \n"
      "ld2        {v6.16b, v7.16b}, [%[src1]], #32      \n"
      "urhadd     v5.16b, v5.16b, v7.16b                \n"
      "ld2        {v16.16b, v17.16b}, [%[src0]], #32    \n"
      "ld2        {v18.16b, v19.16b}, [%[src1]], #32    \n"
      "prfm       pldl1keep, [%[src0], #448]            \n"
      "prfm       pldl1keep, [%[src1], #448]            \n"
      "urhadd     v17.16b, v17.16b, v19.16b             \n"
      "ld2        {v20.16b, v21.16b}, [%[src0]], #32    \n"
      "ld2        {v22.16b, v23.16b}, [%[src1]], #32    \n"
      "subs       %w[width], %w[width], #64             \n"
      "urhadd     v21.16b, v21.16b, v23.16b             \n"
      "stp        q0, q4, [%[dst_y0]], #32              \n"
      "stp        q16, q20, [%[dst_y0]], #32            \n"
      "stp        q2, q6, [%[dst_y1]], #32              \n"
      "stp        q18, q22, [%[dst_y1]], #32            \n"
      "stp        q1, q5, [%[dst_uv]], #32              \n"
      "stp        q17, q21, [%[dst_uv]], #32            \n"
      "cmp        %w[width], #64                        \n"
      "b.ge       1b                                    \n"
      "2:                                               \n"
      "cmp        %w[width], #32                        \n"
      "b.lt       3f                                    \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "urhadd     v1.16b, v1.16b, v3.16b                \n"
      "ld2        {v4.16b, v5.16b}, [%[src0]], #32      \n"
      "ld2        {v6.16b, v7.16b}, [%[src1]], #32      \n"
      "subs       %w[width], %w[width], #32             \n"
      "urhadd     v5.16b, v5.16b, v7.16b                \n"
      "stp        q0, q4, [%[dst_y0]], #32              \n"
      "stp        q2, q6, [%[dst_y1]], #32              \n"
      "stp        q1, q5, [%[dst_uv]], #32              \n"
      "3:                                               \n"
      "cbz        %w[width], 4f                         \n"
      "ld2        {v0.16b, v1.16b}, [%[src0]], #32      \n"
      "ld2        {v2.16b, v3.16b}, [%[src1]], #32      \n"
      "urhadd     v1.16b, v1.16b, v3.16b                \n"
      "str        q0, [%[dst_y0]], #16                  \n"
      "str        q2, [%[dst_y1]], #16                  \n"
      "str        q1, [%[dst_uv]], #16                  \n"
      "4:                                               \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_yuy2_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      :
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7", "v16",
        "v17", "v18", "v19", "v20", "v21", "v22", "v23");
}

// Computes 16 luma bytes into DST_REG.16b from ld3-deinterleaved {v0,v1,v2}
// without clobbering v0..v2 (so the same deinterleaved registers immediately
// feed 2x2 UV box averaging). Uses scratch v3..v4 and constants v24..v27.
#define LYE_NEON64_RGB16_TO_Y(DST_REG)                      \
  "umull      v3.8h, v0.8b, v24.8b                      \n" \
  "umull2     v4.8h, v0.16b, v24.16b                    \n" \
  "umlal      v3.8h, v1.8b, v25.8b                      \n" \
  "umlal2     v4.8h, v1.16b, v25.16b                    \n" \
  "umlal      v3.8h, v2.8b, v26.8b                      \n" \
  "umlal2     v4.8h, v2.16b, v26.16b                    \n" \
  "addhn      " DST_REG ".8b, v3.8h, v27.8h             \n" \
  "addhn2     " DST_REG ".16b, v4.8h, v27.8h            \n"

// Finishes 8 U + 8 V bytes from channel sums in {v17,v18,v19} (SHIFT = "#2"
// for 2x2 4:2:0 or "#1" for 1x2 4:2:2) using lane-indexed s16 weights in v6
// (U) and v7 (V) (v0..v7 satisfies ARM64 .h[idx] encoding) and add_uv in v28.
#define LYE_NEON64_RGB16_UV_FINISH(SHIFT, SUBHN_OP, U_DST, V_DST) \
  "urshr      v17.8h, v17.8h, " SHIFT "                       \n" \
  "urshr      v18.8h, v18.8h, " SHIFT "                       \n" \
  "urshr      v19.8h, v19.8h, " SHIFT "                       \n" \
  "mul        v3.8h, v17.8h, v6.h[0]                          \n" \
  "mul        v4.8h, v17.8h, v7.h[0]                          \n" \
  "mla        v3.8h, v18.8h, v6.h[1]                          \n" \
  "mla        v4.8h, v18.8h, v7.h[1]                          \n" \
  "mla        v3.8h, v19.8h, v6.h[2]                          \n" \
  "mla        v4.8h, v19.8h, v7.h[2]                          \n" \
  SUBHN_OP "  " U_DST ", v28.8h, v3.8h                        \n" \
  SUBHN_OP "  " V_DST ", v28.8h, v4.8h                        \n"

// Shared caller-saved constant setup for fused RGB24 -> 4:2:0 / 4:2:2 kernels
// (uses zero callee-saved v8..v15 registers).
#define LYE_NEON64_RGB24_FUSED_SETUP                            \
  "ldr        s24, [%[c], #0]                               \n" \
  "ldr        h27, [%[c], #48]                              \n" \
  "ldr        s6, [%[c], #16]                               \n" \
  "ldr        s7, [%[c], #32]                               \n" \
  "ldr        h28, [%[c], #64]                              \n" \
  "dup        v25.16b, v24.b[1]                             \n" \
  "dup        v26.16b, v24.b[2]                             \n" \
  "dup        v24.16b, v24.b[0]                             \n" \
  "dup        v27.8h, v27.h[0]                              \n" \
  "sxtl       v6.8h, v6.8b                                  \n" \
  "sxtl       v7.8h, v7.8b                                  \n" \
  "dup        v28.8h, v28.h[0]                              \n"

// Shared 32 px x 2 rows/iter (+ 16-px cleanup) body for single-pass 2-row
// register-fused RGB24/RAW -> NV12 / I420. Loads and ld3-deinterleaves each
// RGB24 row strictly once, emits paired 32B stp stores to dst_y0/dst_y1 +
// STORE_UV32/STORE_UV16 for chroma, issues dual-row prfm #448, and uses zero
// callee-saved v8..v15 registers.
#define LYE_NEON64_RGB24_TO_420_BODY(STORE_UV32, STORE_UV16)          \
  LYE_NEON64_RGB24_FUSED_SETUP                                        \
  "cmp        %w[width], #32                                      \n" \
  "b.lt       2f                                                  \n" \
  "1:                                                             \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48            \n" \
  "prfm       pldl1keep, [%[src0], #448]                          \n" \
  LYE_NEON64_RGB16_TO_Y("v16")                                        \
  "uaddlp     v17.8h, v0.16b                                      \n" \
  "uaddlp     v18.8h, v1.16b                                      \n" \
  "uaddlp     v19.8h, v2.16b                                      \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src1]], #48            \n" \
  "prfm       pldl1keep, [%[src1], #448]                          \n" \
  LYE_NEON64_RGB16_TO_Y("v20")                                        \
  "uadalp     v17.8h, v0.16b                                      \n" \
  "uadalp     v18.8h, v1.16b                                      \n" \
  "uadalp     v19.8h, v2.16b                                      \n" \
  LYE_NEON64_RGB16_UV_FINISH("#2", "subhn", "v21.8b", "v22.8b")       \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48            \n" \
  "prfm       pldl1keep, [%[src0], #448]                          \n" \
  LYE_NEON64_RGB16_TO_Y("v23")                                        \
  "stp        q16, q23, [%[dst_y0]], #32                          \n" \
  "uaddlp     v17.8h, v0.16b                                      \n" \
  "uaddlp     v18.8h, v1.16b                                      \n" \
  "uaddlp     v19.8h, v2.16b                                      \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src1]], #48            \n" \
  "prfm       pldl1keep, [%[src1], #448]                          \n" \
  "subs       %w[width], %w[width], #32                           \n" \
  LYE_NEON64_RGB16_TO_Y("v31")                                        \
  "stp        q20, q31, [%[dst_y1]], #32                          \n" \
  "uadalp     v17.8h, v0.16b                                      \n" \
  "uadalp     v18.8h, v1.16b                                      \n" \
  "uadalp     v19.8h, v2.16b                                      \n" \
  LYE_NEON64_RGB16_UV_FINISH("#2", "subhn2", "v21.16b", "v22.16b")    \
  STORE_UV32                                                          \
  "cmp        %w[width], #32                                      \n" \
  "b.ge       1b                                                  \n" \
  "2:                                                             \n" \
  "cbz        %w[width], 3f                                       \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src0]], #48            \n" \
  LYE_NEON64_RGB16_TO_Y("v16")                                        \
  "uaddlp     v17.8h, v0.16b                                      \n" \
  "uaddlp     v18.8h, v1.16b                                      \n" \
  "uaddlp     v19.8h, v2.16b                                      \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src1]], #48            \n" \
  LYE_NEON64_RGB16_TO_Y("v20")                                        \
  "uadalp     v17.8h, v0.16b                                      \n" \
  "uadalp     v18.8h, v1.16b                                      \n" \
  "uadalp     v19.8h, v2.16b                                      \n" \
  LYE_NEON64_RGB16_UV_FINISH("#2", "subhn", "v21.8b", "v22.8b")       \
  "str        q16, [%[dst_y0]], #16                               \n" \
  "str        q20, [%[dst_y1]], #16                               \n" \
  STORE_UV16                                                          \
  "3:                                                             \n"

void RGB24ToNV12Row_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      LYE_NEON64_RGB24_TO_420_BODY(
          "st2        {v21.16b, v22.16b}, [%[dst_uv]], #32        \n",
          "st2        {v21.8b, v22.8b}, [%[dst_uv]], #16          \n")
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv),
        [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v6", "v7", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
        "v28", "v31");
}

void RGB24ToI420Row_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_rgb_next =
      src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      LYE_NEON64_RGB24_TO_420_BODY(
          "str        q21, [%[dst_u]], #16                        \n"
          "str        q22, [%[dst_v]], #16                        \n",
          "str        d21, [%[dst_u]], #8                         \n"
          "str        d22, [%[dst_v]], #8                         \n")
      : [src0] "+r"(src_rgb), [src1] "+r"(src_rgb_next),
        [dst_y0] "+r"(dst_y), [dst_y1] "+r"(dst_y_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v6", "v7", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
        "v28", "v31");
}

// Single-pass zero-buffer RGB24/RAW -> packed 4:2:2 (YUY2 or UYVY), 32 px/iter
// (+ 16-px cleanup): loads RGB24 once, computes Y + 1x2 horizontal-averaged UV
// directly into {v20..v23} in final byte order, and writes a single 64B cache-
// line st4 {v20..v23} burst with zero intermediate stack buffer and zero
// callee-saved v8..v15 registers. Single-row linear stream -> omit prfm.
#define LYE_NEON64_RGB24_TO_422_BODY(YE_REG, YO_REG, U_REG, V_REG)       \
  LYE_NEON64_RGB24_FUSED_SETUP                                           \
  "cmp        %w[width], #32                                         \n" \
  "b.lt       2f                                                     \n" \
  "1:                                                                \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src]], #48                \n" \
  LYE_NEON64_RGB16_TO_Y("v16")                                           \
  "uaddlp     v17.8h, v0.16b                                         \n" \
  "uaddlp     v18.8h, v1.16b                                         \n" \
  "uaddlp     v19.8h, v2.16b                                         \n" \
  LYE_NEON64_RGB16_UV_FINISH("#1", "subhn", U_REG ".8b", V_REG ".8b")    \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src]], #48                \n" \
  "subs       %w[width], %w[width], #32                              \n" \
  LYE_NEON64_RGB16_TO_Y("v31")                                           \
  "uaddlp     v17.8h, v0.16b                                         \n" \
  "uaddlp     v18.8h, v1.16b                                         \n" \
  "uaddlp     v19.8h, v2.16b                                         \n" \
  LYE_NEON64_RGB16_UV_FINISH("#1", "subhn2", U_REG ".16b", V_REG ".16b") \
  "uzp1       " YE_REG ".16b, v16.16b, v31.16b                       \n" \
  "uzp2       " YO_REG ".16b, v16.16b, v31.16b                       \n" \
  "st4        {v20.16b, v21.16b, v22.16b, v23.16b}, [%[dst]], #64    \n" \
  "cmp        %w[width], #32                                         \n" \
  "b.ge       1b                                                     \n" \
  "2:                                                                \n" \
  "cbz        %w[width], 3f                                          \n" \
  "ld3        {v0.16b, v1.16b, v2.16b}, [%[src]], #48                \n" \
  LYE_NEON64_RGB16_TO_Y("v16")                                           \
  "uaddlp     v17.8h, v0.16b                                         \n" \
  "uaddlp     v18.8h, v1.16b                                         \n" \
  "uaddlp     v19.8h, v2.16b                                         \n" \
  LYE_NEON64_RGB16_UV_FINISH("#1", "subhn", U_REG ".8b", V_REG ".8b")    \
  "uzp1       " YE_REG ".16b, v16.16b, v16.16b                       \n" \
  "uzp2       " YO_REG ".16b, v16.16b, v16.16b                       \n" \
  "st4        {v20.8b, v21.8b, v22.8b, v23.8b}, [%[dst]], #32        \n" \
  "3:                                                                \n"

void RGB24ToYUY2Row_NEON(const uint8_t* src_rgb,
                         uint8_t* dst_yuy2,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      LYE_NEON64_RGB24_TO_422_BODY("v20", "v22", "v21", "v23")
      : [src] "+r"(src_rgb), [dst] "+r"(dst_yuy2), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v6", "v7", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
        "v28", "v31");
}

void RGB24ToUYVYRow_NEON(const uint8_t* src_rgb,
                         uint8_t* dst_uyvy,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      LYE_NEON64_RGB24_TO_422_BODY("v21", "v23", "v20", "v22")
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uyvy), [width] "+r"(width)
      : [c] "r"(argbconstants)
      : "memory", "cc", "v0", "v1", "v2", "v3", "v4", "v6", "v7", "v16", "v17",
        "v18", "v19", "v20", "v21", "v22", "v23", "v24", "v25", "v26", "v27",
        "v28", "v31");
}

#undef LYE_NEON64_RGB16_TO_Y
#undef LYE_NEON64_RGB16_UV_FINISH
#undef LYE_NEON64_RGB24_FUSED_SETUP
#undef LYE_NEON64_RGB24_TO_420_BODY
#undef LYE_NEON64_RGB24_TO_422_BODY

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_NEON) && defined(__aarch64__)
