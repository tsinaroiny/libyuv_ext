#ifndef LIBYUV_EXT_SRC_KERNELS_SVE_H_
#define LIBYUV_EXT_SRC_KERNELS_SVE_H_

// Streaming-compatible AArch64 SVE2 row implementations shared between
// kernels_sve2.cc (non-streaming SVE2) and kernels_sme.cc (ARMv9 SME /
// Streaming SVE), mirroring upstream libyuv's include/libyuv/row_sve.h.

#include <stddef.h>
#include <stdint.h>

#include "kernels.h"

#if (defined(LYE_COMPILING_SME) && defined(LYE_ENABLE_SME)) || \
    (!defined(LYE_COMPILING_SME) && defined(LYE_ENABLE_SVE2))

#if defined(LYE_COMPILING_SME)
#define LYE_STREAMING_COMPATIBLE __arm_streaming_compatible
#else
#define LYE_STREAMING_COMPATIBLE
#endif

namespace libyuv_ext {
namespace internal {

namespace {

static inline uint8_t RgbSampleToU_SVE_SC(
    uint8_t c0,
    uint8_t c1,
    uint8_t c2,
    const struct libyuv::ArgbConstants* argbconstants)
    LYE_STREAMING_COMPATIBLE {
  const int32_t dot = static_cast<int32_t>(argbconstants->kRGBToU[0]) * c0 +
                      static_cast<int32_t>(argbconstants->kRGBToU[1]) * c1 +
                      static_cast<int32_t>(argbconstants->kRGBToU[2]) * c2;
  return static_cast<uint8_t>(
      (static_cast<int32_t>(argbconstants->kAddUV[0]) - dot) >> 8);
}

static inline uint8_t RgbSampleToV_SVE_SC(
    uint8_t c0,
    uint8_t c1,
    uint8_t c2,
    const struct libyuv::ArgbConstants* argbconstants)
    LYE_STREAMING_COMPATIBLE {
  const int32_t dot = static_cast<int32_t>(argbconstants->kRGBToV[0]) * c0 +
                      static_cast<int32_t>(argbconstants->kRGBToV[1]) * c1 +
                      static_cast<int32_t>(argbconstants->kRGBToV[2]) * c2;
  return static_cast<uint8_t>(
      (static_cast<int32_t>(argbconstants->kAddUV[0]) - dot) >> 8);
}

#define LYE_SVE2_YUVTORGB_SETUP                                         \
  "ld1rb      {z28.b}, p0/z, [%[yuvconstants], #0]                  \n" \
  "ld1rb      {z29.b}, p0/z, [%[yuvconstants], #1]                  \n" \
  "ld1rb      {z30.b}, p0/z, [%[yuvconstants], #2]                  \n" \
  "ld1rb      {z31.b}, p0/z, [%[yuvconstants], #3]                  \n" \
  "ld1rh      {z24.h}, p0/z, [%[yuvconstants], #16]                 \n" \
  "ld1rh      {z25.h}, p0/z, [%[yuvconstants], #18]                 \n" \
  "ld1rh      {z26.h}, p0/z, [%[yuvconstants], #20]                 \n" \
  "ld1rh      {z27.h}, p0/z, [%[yuvconstants], #22]                 \n"

// Converts z2.h = even Y*0x0101, z0.h = odd Y*0x0101, and
// z1.b = [U0, V0, U1, V1, ...] into z16.b = B, z17.b = G, z18.b = R.
#define LYE_SVE2_YUV422_TO_RGB24_BODY                                   \
  "umullb     z4.h, z28.b, z1.b                                     \n" \
  "umullt     z5.h, z29.b, z1.b                                     \n" \
  "umullb     z6.h, z30.b, z1.b                                     \n" \
  "umlalt     z6.h, z31.b, z1.b                                     \n" \
  "umulh      z2.h, z24.h, z2.h                                     \n" \
  "umulh      z0.h, z24.h, z0.h                                     \n" \
  "add        z7.h, z2.h, z4.h                                      \n" \
  "uqsub      z7.h, z7.h, z25.h                                     \n" \
  "add        z8.h, z2.h, z26.h                                     \n" \
  "uqsub      z8.h, z8.h, z6.h                                      \n" \
  "add        z9.h, z2.h, z5.h                                      \n" \
  "uqsub      z9.h, z9.h, z27.h                                     \n" \
  "add        z10.h, z0.h, z4.h                                     \n" \
  "uqsub      z10.h, z10.h, z25.h                                   \n" \
  "add        z11.h, z0.h, z26.h                                    \n" \
  "uqsub      z11.h, z11.h, z6.h                                    \n" \
  "add        z12.h, z0.h, z5.h                                     \n" \
  "uqsub      z12.h, z12.h, z27.h                                   \n" \
  "uqshrnb    z16.b, z7.h, #6                                       \n" \
  "uqshrnt    z16.b, z10.h, #6                                      \n" \
  "uqshrnb    z17.b, z8.h, #6                                       \n" \
  "uqshrnt    z17.b, z11.h, #6                                      \n" \
  "uqshrnb    z18.b, z9.h, #6                                       \n" \
  "uqshrnt    z18.b, z12.h, #6                                      \n"

static inline void YUY2ToRGB24Row_SVE_SC(
    const uint8_t* src_yuy2,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  uint64_t load_w;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              "
      "\n" LYE_SVE2_YUVTORGB_SETUP
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_yuy2]]                 \n"
      "incb       %[src_yuy2], all, mul #2                          \n"
      "prfm       pldl1keep, [%[src_yuy2], #448]                    \n"
      "trn1       z2.b, z0.b, z0.b                                  \n"
      "trn2       z0.b, z0.b, z0.b                                  "
      "\n" LYE_SVE2_YUV422_TO_RGB24_BODY
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st3b       {z16.b, z17.b, z18.b}, p1, [%[dst_rgb24]]         \n"
      "incb       %[dst_rgb24], all, mul #3                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "add        %w[load_w], %w[width], #1                         \n"
      "and        %w[load_w], %w[load_w], #-2                       \n"
      "whilelt    p1.b, wzr, %w[load_w]                             \n"
      "whilelt    p2.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_yuy2]]                 \n"
      "trn1       z2.b, z0.b, z0.b                                  \n"
      "trn2       z0.b, z0.b, z0.b                                  "
      "\n" LYE_SVE2_YUV422_TO_RGB24_BODY
      "st3b       {z16.b, z17.b, z18.b}, p2, [%[dst_rgb24]]         \n"

      "99:                                                          \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width), [vl] "=&r"(vl), [load_w] "=&r"(load_w)
      : [yuvconstants] "r"(yuvconstants)
      : "memory", "cc", "z0", "z1", "z2", "z4", "z5", "z6", "z7", "z8", "z9",
        "z10", "z11", "z12", "z16", "z17", "z18", "z24", "z25", "z26", "z27",
        "z28", "z29", "z30", "z31", "p0", "p1", "p2");
}

static inline void UYVYToRGB24Row_SVE_SC(
    const uint8_t* src_uyvy,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  uint64_t load_w;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              "
      "\n" LYE_SVE2_YUVTORGB_SETUP
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z1.b, z2.b}, p1/z, [%[src_uyvy]]                 \n"
      "incb       %[src_uyvy], all, mul #2                          \n"
      "prfm       pldl1keep, [%[src_uyvy], #448]                    \n"
      "trn2       z0.b, z2.b, z2.b                                  \n"
      "trn1       z2.b, z2.b, z2.b                                  "
      "\n" LYE_SVE2_YUV422_TO_RGB24_BODY
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st3b       {z16.b, z17.b, z18.b}, p1, [%[dst_rgb24]]         \n"
      "incb       %[dst_rgb24], all, mul #3                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "add        %w[load_w], %w[width], #1                         \n"
      "and        %w[load_w], %w[load_w], #-2                       \n"
      "whilelt    p1.b, wzr, %w[load_w]                             \n"
      "whilelt    p2.b, wzr, %w[width]                              \n"
      "ld2b       {z1.b, z2.b}, p1/z, [%[src_uyvy]]                 \n"
      "trn2       z0.b, z2.b, z2.b                                  \n"
      "trn1       z2.b, z2.b, z2.b                                  "
      "\n" LYE_SVE2_YUV422_TO_RGB24_BODY
      "st3b       {z16.b, z17.b, z18.b}, p2, [%[dst_rgb24]]         \n"

      "99:                                                          \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_rgb24] "+r"(dst_rgb24),
        [width] "+r"(width), [vl] "=&r"(vl), [load_w] "=&r"(load_w)
      : [yuvconstants] "r"(yuvconstants)
      : "memory", "cc", "z0", "z1", "z2", "z4", "z5", "z6", "z7", "z8", "z9",
        "z10", "z11", "z12", "z16", "z17", "z18", "z24", "z25", "z26", "z27",
        "z28", "z29", "z30", "z31", "p0", "p1", "p2");
}

#undef LYE_SVE2_YUV422_TO_RGB24_BODY
#undef LYE_SVE2_YUVTORGB_SETUP

static inline void I400ToRGB24Row_SVE_SC(
    const uint8_t* src_y,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              \n"
      "ld1rh      {z24.h}, p0/z, [%[yuvconstants], #16]             \n"  // YG
      "ld1rh      {z25.h}, p0/z, [%[yuvconstants], #24]             \n"  // YB
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          \n"
      "incb       %[src_y]                                          \n"
      "prfm       pldl1keep, [%[src_y], #448]                       \n"
      "trn1       z1.b, z0.b, z0.b                                  \n"
      "trn2       z0.b, z0.b, z0.b                                  \n"
      "umulh      z1.h, z24.h, z1.h                                 \n"
      "umulh      z0.h, z24.h, z0.h                                 \n"
      "sqadd      z1.h, z1.h, z25.h                                 \n"
      "sqadd      z0.h, z0.h, z25.h                                 \n"
      "smax       z1.h, z1.h, #0                                    \n"
      "smax       z0.h, z0.h, #0                                    \n"
      "uqshrnb    z16.b, z1.h, #6                                   \n"
      "uqshrnt    z16.b, z0.h, #6                                   \n"
      "mov        z17.d, z16.d                                      \n"
      "mov        z18.d, z16.d                                      \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st3b       {z16.b, z17.b, z18.b}, p1, [%[dst_rgb24]]         \n"
      "incb       %[dst_rgb24], all, mul #3                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          \n"
      "trn1       z1.b, z0.b, z0.b                                  \n"
      "trn2       z0.b, z0.b, z0.b                                  \n"
      "umulh      z1.h, z24.h, z1.h                                 \n"
      "umulh      z0.h, z24.h, z0.h                                 \n"
      "sqadd      z1.h, z1.h, z25.h                                 \n"
      "sqadd      z0.h, z0.h, z25.h                                 \n"
      "smax       z1.h, z1.h, #0                                    \n"
      "smax       z0.h, z0.h, #0                                    \n"
      "uqshrnb    z16.b, z1.h, #6                                   \n"
      "uqshrnt    z16.b, z0.h, #6                                   \n"
      "mov        z17.d, z16.d                                      \n"
      "mov        z18.d, z16.d                                      \n"
      "st3b       {z16.b, z17.b, z18.b}, p1, [%[dst_rgb24]]         \n"

      "99:                                                          \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [yuvconstants] "r"(yuvconstants)
      : "memory", "cc", "z0", "z1", "z16", "z17", "z18", "z24", "z25", "p0",
        "p1");
}

static inline void J400ToRGB24Row_SVE_SC(const uint8_t* src_y,
                                         uint8_t* dst_rgb24,
                                         int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          \n"
      "incb       %[src_y]                                          \n"
      "prfm       pldl1keep, [%[src_y], #448]                       \n"
      "mov        z1.d, z0.d                                        \n"
      "mov        z2.d, z0.d                                        \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st3b       {z0.b, z1.b, z2.b}, p1, [%[dst_rgb24]]            \n"
      "incb       %[dst_rgb24], all, mul #3                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          \n"
      "mov        z1.d, z0.d                                        \n"
      "mov        z2.d, z0.d                                        \n"
      "st3b       {z0.b, z1.b, z2.b}, p1, [%[dst_rgb24]]            \n"

      "99:                                                          \n"
      : [src_y] "+r"(src_y), [dst_rgb24] "+r"(dst_rgb24), [width] "+r"(width),
        [vl] "=&r"(vl)
      :
      : "memory", "cc", "z0", "z1", "z2", "p1");
}

static inline void RGBToYRow_SVE_SC(
    const uint8_t* src_rgb,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              \n"
      "ld1rb      {z24.b}, p0/z, [%[c], #0]                         \n"  // Y0
      "ld1rb      {z25.b}, p0/z, [%[c], #1]                         \n"  // Y1
      "ld1rb      {z26.b}, p0/z, [%[c], #2]                         \n"  // Y2
      "ld1rh      {z27.h}, p0/z, [%[c], #48]                        \n"  // add
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld3b       {z0.b, z1.b, z2.b}, p1/z, [%[src_rgb]]            \n"
      "incb       %[src_rgb], all, mul #3                           \n"
      "prfm       pldl1keep, [%[src_rgb], #448]                     \n"
      "umullb     z3.h, z0.b, z24.b                                 \n"
      "umullt     z4.h, z0.b, z24.b                                 \n"
      "umlalb     z3.h, z1.b, z25.b                                 \n"
      "umlalt     z4.h, z1.b, z25.b                                 \n"
      "umlalb     z3.h, z2.b, z26.b                                 \n"
      "umlalt     z4.h, z2.b, z26.b                                 \n"
      "addhnb     z5.b, z3.h, z27.h                                 \n"
      "addhnt     z5.b, z4.h, z27.h                                 \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z5.b}, p1, [%[dst_y]]                            \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld3b       {z0.b, z1.b, z2.b}, p1/z, [%[src_rgb]]            \n"
      "umullb     z3.h, z0.b, z24.b                                 \n"
      "umullt     z4.h, z0.b, z24.b                                 \n"
      "umlalb     z3.h, z1.b, z25.b                                 \n"
      "umlalt     z4.h, z1.b, z25.b                                 \n"
      "umlalb     z3.h, z2.b, z26.b                                 \n"
      "umlalt     z4.h, z2.b, z26.b                                 \n"
      "addhnb     z5.b, z3.h, z27.h                                 \n"
      "addhnt     z5.b, z4.h, z27.h                                 \n"
      "st1b       {z5.b}, p1, [%[dst_y]]                            \n"

      "99:                                                          \n"
      : [src_rgb] "+r"(src_rgb), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [c] "r"(argbconstants)
      : "memory", "cc", "z0", "z1", "z2", "z3", "z4", "z5", "z24", "z25", "z26",
        "z27", "p0", "p1");
}

#define LYE_SVE2_RGBTOUV_SETUP                                 \
  "ld1rsb     {z24.h}, p0/z, [%[c], #16]                   \n" \
  "ld1rsb     {z25.h}, p0/z, [%[c], #17]                   \n" \
  "ld1rsb     {z26.h}, p0/z, [%[c], #18]                   \n" \
  "ld1rsb     {z27.h}, p0/z, [%[c], #32]                   \n" \
  "ld1rsb     {z28.h}, p0/z, [%[c], #33]                   \n" \
  "ld1rsb     {z29.h}, p0/z, [%[c], #34]                   \n" \
  "ld1rh      {z30.h}, p0/z, [%[c], #64]                   \n"

// Computes vl/2 U samples into even bytes of z16.b (low bytes of z16.h)
// and vl/2 V samples into even bytes of z17.b (low bytes of z17.h).
#define LYE_SVE2_RGBTOUV_BODY                                           \
  "ld3b       {z0.b, z1.b, z2.b}, p1/z, [%[src0]]                   \n" \
  "ld3b       {z3.b, z4.b, z5.b}, p1/z, [%[src1]]                   \n" \
  "incb       %[src0], all, mul #3                                  \n" \
  "incb       %[src1], all, mul #3                                  \n" \
  "prfm       pldl1keep, [%[src0], #448]                            \n" \
  "prfm       pldl1keep, [%[src1], #448]                            \n" \
  "uaddlb     z6.h, z0.b, z3.b                                      \n" \
  "uaddlt     z7.h, z0.b, z3.b                                      \n" \
  "add        z6.h, z6.h, z7.h                                      \n" \
  "rshrnb     z6.b, z6.h, #2                                        \n" \
  "uaddlb     z7.h, z1.b, z4.b                                      \n" \
  "uaddlt     z8.h, z1.b, z4.b                                      \n" \
  "add        z7.h, z7.h, z8.h                                      \n" \
  "rshrnb     z7.b, z7.h, #2                                        \n" \
  "uaddlb     z8.h, z2.b, z5.b                                      \n" \
  "uaddlt     z9.h, z2.b, z5.b                                      \n" \
  "add        z8.h, z8.h, z9.h                                      \n" \
  "rshrnb     z8.b, z8.h, #2                                        \n" \
  "movprfx    z16, z6                                               \n" \
  "mul        z16.h, p0/m, z16.h, z24.h                             \n" \
  "mla        z16.h, p0/m, z7.h, z25.h                              \n" \
  "mla        z16.h, p0/m, z8.h, z26.h                              \n" \
  "movprfx    z17, z6                                               \n" \
  "mul        z17.h, p0/m, z17.h, z27.h                             \n" \
  "mla        z17.h, p0/m, z7.h, z28.h                              \n" \
  "mla        z17.h, p0/m, z8.h, z29.h                              \n" \
  "subhnb     z16.b, z30.h, z16.h                                   \n" \
  "subhnb     z17.b, z30.h, z17.h                                   \n"

static inline void RGBToNV12UVRow_SVE_SC(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  const int even_width = width & ~1;
  const uint8_t* src0 = src_rgb;
  const uint8_t* src1 = src_rgb + src_stride_rgb;
  uint8_t* uv_ptr = dst_uv;
  if (even_width > 0) {
    int rem = even_width;
    uint64_t vl;
    asm volatile(
        "cntb       %[vl]                                           \n"
        "ptrue      p0.b                                            "
        "\n" LYE_SVE2_RGBTOUV_SETUP
        "subs       %w[rem], %w[rem], %w[vl]                        \n"
        "b.lt       2f                                              \n"

        "ptrue      p1.b                                            \n"
        "1:                                                         "
        "\n" LYE_SVE2_RGBTOUV_BODY
        "trn1       z16.b, z16.b, z17.b                             \n"
        "subs       %w[rem], %w[rem], %w[vl]                        \n"
        "st1b       {z16.b}, p1, [%[dst_uv]]                        \n"
        "incb       %[dst_uv]                                       \n"
        "b.ge       1b                                              \n"

        "2:                                                         \n"
        "adds       %w[rem], %w[rem], %w[vl]                        \n"
        "b.eq       99f                                             \n"

        "whilelt    p1.b, wzr, %w[rem]                              "
        "\n" LYE_SVE2_RGBTOUV_BODY
        "trn1       z16.b, z16.b, z17.b                             \n"
        "st1b       {z16.b}, p1, [%[dst_uv]]                        \n"

        "99:                                                        \n"
        : [src0] "+r"(src0), [src1] "+r"(src1), [dst_uv] "+r"(uv_ptr),
          [rem] "+r"(rem), [vl] "=&r"(vl)
        : [c] "r"(argbconstants)
        : "memory", "cc", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8",
          "z9", "z16", "z17", "z24", "z25", "z26", "z27", "z28", "z29", "z30",
          "p0", "p1");
  }
  if ((width & 1) != 0) {
    const uint8_t* tail0 = src_rgb + static_cast<ptrdiff_t>(even_width) * 3;
    const uint8_t* tail1 = tail0 + src_stride_rgb;
    const uint8_t c0 = static_cast<uint8_t>((tail0[0] + tail1[0] + 1) >> 1);
    const uint8_t c1 = static_cast<uint8_t>((tail0[1] + tail1[1] + 1) >> 1);
    const uint8_t c2 = static_cast<uint8_t>((tail0[2] + tail1[2] + 1) >> 1);
    dst_uv[even_width + 0] = RgbSampleToU_SVE_SC(c0, c1, c2, argbconstants);
    dst_uv[even_width + 1] = RgbSampleToV_SVE_SC(c0, c1, c2, argbconstants);
  }
}

static inline void RGBToUVRow_SVE_SC(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_u,
    uint8_t* dst_v,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  const int even_width = width & ~1;
  const uint8_t* src0 = src_rgb;
  const uint8_t* src1 = src_rgb + src_stride_rgb;
  uint8_t* u_ptr = dst_u;
  uint8_t* v_ptr = dst_v;
  if (even_width > 0) {
    int rem = even_width;
    uint64_t vl;
    uint64_t half_rem;
    asm volatile(
        "cntb       %[vl]                                           \n"
        "ptrue      p0.b                                            "
        "\n" LYE_SVE2_RGBTOUV_SETUP
        "subs       %w[rem], %w[rem], %w[vl]                        \n"
        "b.lt       2f                                              \n"

        "ptrue      p1.b                                            \n"
        "ptrue      p2.h                                            \n"
        "1:                                                         "
        "\n" LYE_SVE2_RGBTOUV_BODY
        "subs       %w[rem], %w[rem], %w[vl]                        \n"
        "st1b       {z16.h}, p2, [%[dst_u]]                         \n"
        "st1b       {z17.h}, p2, [%[dst_v]]                         \n"
        "inch       %[dst_u]                                        \n"
        "inch       %[dst_v]                                        \n"
        "b.ge       1b                                              \n"

        "2:                                                         \n"
        "adds       %w[rem], %w[rem], %w[vl]                        \n"
        "b.eq       99f                                             \n"

        "lsr        %w[half_rem], %w[rem], #1                       \n"
        "whilelt    p1.b, wzr, %w[rem]                              \n"
        "whilelt    p2.h, wzr, %w[half_rem]                         "
        "\n" LYE_SVE2_RGBTOUV_BODY
        "st1b       {z16.h}, p2, [%[dst_u]]                         \n"
        "st1b       {z17.h}, p2, [%[dst_v]]                         \n"

        "99:                                                        \n"
        : [src0] "+r"(src0), [src1] "+r"(src1), [dst_u] "+r"(u_ptr),
          [dst_v] "+r"(v_ptr), [rem] "+r"(rem), [vl] "=&r"(vl),
          [half_rem] "=&r"(half_rem)
        : [c] "r"(argbconstants)
        : "memory", "cc", "z0", "z1", "z2", "z3", "z4", "z5", "z6", "z7", "z8",
          "z9", "z16", "z17", "z24", "z25", "z26", "z27", "z28", "z29", "z30",
          "p0", "p1", "p2");
  }
  if ((width & 1) != 0) {
    const uint8_t* tail0 = src_rgb + static_cast<ptrdiff_t>(even_width) * 3;
    const uint8_t* tail1 = tail0 + src_stride_rgb;
    const uint8_t c0 = static_cast<uint8_t>((tail0[0] + tail1[0] + 1) >> 1);
    const uint8_t c1 = static_cast<uint8_t>((tail0[1] + tail1[1] + 1) >> 1);
    const uint8_t c2 = static_cast<uint8_t>((tail0[2] + tail1[2] + 1) >> 1);
    dst_u[even_width >> 1] = RgbSampleToU_SVE_SC(c0, c1, c2, argbconstants);
    dst_v[even_width >> 1] = RgbSampleToV_SVE_SC(c0, c1, c2, argbconstants);
  }
}

#undef LYE_SVE2_RGBTOUV_BODY
#undef LYE_SVE2_RGBTOUV_SETUP

static inline void UYVYToYRow_SVE_SC(const uint8_t* src_uyvy,
                                     uint8_t* dst_y,
                                     int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p0.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src_uyvy]]                 \n"
      "incb       %[src_uyvy], all, mul #2                          \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z1.b}, p0, [%[dst_y]]                            \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "whilelt    p0.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src_uyvy]]                 \n"
      "st1b       {z1.b}, p0, [%[dst_y]]                            \n"

      "99:                                                          \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      :
      : "memory", "cc", "z0", "z1", "p0");
}

static inline void YUY2ToYRow_SVE_SC(const uint8_t* src_yuy2,
                                     uint8_t* dst_y,
                                     int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p0.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src_yuy2]]                 \n"
      "incb       %[src_yuy2], all, mul #2                          \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z0.b}, p0, [%[dst_y]]                            \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "whilelt    p0.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src_yuy2]]                 \n"
      "st1b       {z0.b}, p0, [%[dst_y]]                            \n"

      "99:                                                          \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      :
      : "memory", "cc", "z0", "z1", "p0");
}

#define LYE_SVE2_TOJ400_BODY(ZY)                                       \
  "trn1       z2.b, " ZY ".b, " ZY ".b                             \n" \
  "trn2       z3.b, " ZY ".b, " ZY ".b                             \n" \
  "umulh      z2.h, z24.h, z2.h                                    \n" \
  "umulh      z3.h, z24.h, z3.h                                    \n" \
  "sqadd      z2.h, z2.h, z25.h                                    \n" \
  "sqadd      z3.h, z3.h, z25.h                                    \n" \
  "smax       z2.h, z2.h, #0                                       \n" \
  "smax       z3.h, z3.h, #0                                       \n" \
  "uqshrnb    z16.b, z2.h, #6                                      \n" \
  "uqshrnt    z16.b, z3.h, #6                                      \n"

#define LYE_SVE2_TOI400_BODY(ZY)                                       \
  "umullb     z2.h, " ZY ".b, z24.b                                \n" \
  "umullt     z3.h, " ZY ".b, z24.b                                \n" \
  "addhnb     z16.b, z2.h, z25.h                                   \n" \
  "addhnt     z16.b, z3.h, z25.h                                   \n"

static inline void I400ToJ400Row_SVE_SC(
    const uint8_t* src_y,
    uint8_t* dst_y,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              \n"
      "ld1rh      {z24.h}, p0/z, [%[yuvconstants], #16]             \n"  // YG
      "ld1rh      {z25.h}, p0/z, [%[yuvconstants], #24]             \n"  // YB
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          \n"
      "incb       %[src_y]                                          "
      "\n" LYE_SVE2_TOJ400_BODY("z0")
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.le       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          "
      "\n" LYE_SVE2_TOJ400_BODY("z0")
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"

      "99:                                                          \n"
      : [src_y] "+r"(src_y), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [yuvconstants] "r"(yuvconstants)
      : "memory", "cc", "z0", "z2", "z3", "z16", "z24", "z25", "p0", "p1");
}

static inline void UYVYToJ400Row_SVE_SC(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              \n"
      "ld1rh      {z24.h}, p0/z, [%[yuvconstants], #16]             \n"  // YG
      "ld1rh      {z25.h}, p0/z, [%[yuvconstants], #24]             \n"  // YB
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_uyvy]]                 \n"
      "incb       %[src_uyvy], all, mul #2                          "
      "\n" LYE_SVE2_TOJ400_BODY("z1")
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.le       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_uyvy]]                 "
      "\n" LYE_SVE2_TOJ400_BODY("z1")
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"

      "99:                                                          \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [yuvconstants] "r"(yuvconstants)
      : "memory", "cc", "z0", "z1", "z2", "z3", "z16", "z24", "z25", "p0",
        "p1");
}

static inline void YUY2ToJ400Row_SVE_SC(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "ptrue      p0.b                                              \n"
      "ld1rh      {z24.h}, p0/z, [%[yuvconstants], #16]             \n"  // YG
      "ld1rh      {z25.h}, p0/z, [%[yuvconstants], #24]             \n"  // YB
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_yuy2]]                 \n"
      "incb       %[src_yuy2], all, mul #2                          "
      "\n" LYE_SVE2_TOJ400_BODY("z0")
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.le       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_yuy2]]                 "
      "\n" LYE_SVE2_TOJ400_BODY("z0")
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"

      "99:                                                          \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [yuvconstants] "r"(yuvconstants)
      : "memory", "cc", "z0", "z1", "z2", "z3", "z16", "z24", "z25", "p0",
        "p1");
}

static inline void J400ToI400Row_SVE_SC(
    const uint8_t* src_y,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  const uint32_t scale =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = static_cast<uint32_t>(argbconstants->kAddY[0]);
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "dup        z24.b, %w[scale]                                  \n"
      "dup        z25.h, %w[add_y]                                  \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          \n"
      "incb       %[src_y]                                          "
      "\n" LYE_SVE2_TOI400_BODY("z0")
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.le       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld1b       {z0.b}, p1/z, [%[src_y]]                          "
      "\n" LYE_SVE2_TOI400_BODY("z0")
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"

      "99:                                                          \n"
      : [src_y] "+r"(src_y), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "z0", "z2", "z3", "z16", "z24", "z25", "p1");
}

static inline void UYVYToI400MatrixRow_SVE_SC(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  const uint32_t scale =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = static_cast<uint32_t>(argbconstants->kAddY[0]);
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "dup        z24.b, %w[scale]                                  \n"
      "dup        z25.h, %w[add_y]                                  \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_uyvy]]                 \n"
      "incb       %[src_uyvy], all, mul #2                          "
      "\n" LYE_SVE2_TOI400_BODY("z1")
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.le       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_uyvy]]                 "
      "\n" LYE_SVE2_TOI400_BODY("z1")
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"

      "99:                                                          \n"
      : [src_uyvy] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "z0", "z1", "z2", "z3", "z16", "z24", "z25", "p1");
}

static inline void YUY2ToI400MatrixRow_SVE_SC(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) LYE_STREAMING_COMPATIBLE {
  const uint32_t scale =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y = static_cast<uint32_t>(argbconstants->kAddY[0]);
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "dup        z24.b, %w[scale]                                  \n"
      "dup        z25.h, %w[add_y]                                  \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p1.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_yuy2]]                 \n"
      "incb       %[src_yuy2], all, mul #2                          "
      "\n" LYE_SVE2_TOI400_BODY("z0")
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"
      "incb       %[dst_y]                                          \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.le       99f                                               \n"

      "whilelt    p1.b, wzr, %w[width]                              \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src_yuy2]]                 "
      "\n" LYE_SVE2_TOI400_BODY("z0")
      "st1b       {z16.b}, p1, [%[dst_y]]                           \n"

      "99:                                                          \n"
      : [src_yuy2] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [width] "+r"(width),
        [vl] "=&r"(vl)
      : [scale] "r"(scale), [add_y] "r"(add_y)
      : "memory", "cc", "z0", "z1", "z2", "z3", "z16", "z24", "z25", "p1");
}

#undef LYE_SVE2_TOI400_BODY
#undef LYE_SVE2_TOJ400_BODY

static inline void UYVYToNVUVRow_SVE_SC(const uint8_t* src_uyvy,
                                        int src_stride_uyvy,
                                        uint8_t* dst_uv,
                                        int width) LYE_STREAMING_COMPATIBLE {
  const uint8_t* src_uyvy_1 =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  int uv_bytes = (width + 1) & ~1;
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[uv_bytes], %w[uv_bytes], %w[vl]                \n"
      "b.lt       2f                                                \n"

      "ptrue      p0.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p0/z, [%[src1]]                     \n"
      "incb       %[src0], all, mul #2                              \n"
      "incb       %[src1], all, mul #2                              \n"
      "urhadd     z0.b, p0/m, z0.b, z2.b                            \n"
      "subs       %w[uv_bytes], %w[uv_bytes], %w[vl]                \n"
      "st1b       {z0.b}, p0, [%[dst_uv]]                           \n"
      "incb       %[dst_uv]                                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[uv_bytes], %w[uv_bytes], %w[vl]                \n"
      "b.eq       99f                                               \n"

      "whilelt    p0.b, wzr, %w[uv_bytes]                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p0/z, [%[src1]]                     \n"
      "urhadd     z0.b, p0/m, z0.b, z2.b                            \n"
      "st1b       {z0.b}, p0, [%[dst_uv]]                           \n"

      "99:                                                          \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_uyvy_1), [dst_uv] "+r"(dst_uv),
        [uv_bytes] "+r"(uv_bytes), [vl] "=&r"(vl)
      :
      : "memory", "cc", "z0", "z1", "z2", "z3", "p0");
}

// Single-pass 2-row fused UYVY -> NV12 (VL-agnostic): loads row0/row1 once via
// ld2b, writes Y0/Y1 (p0 = width) and avg(UV0, UV1) (p1 = (width+1) & ~1).
static inline void UYVYToNV12Row_SVE_SC(const uint8_t* src_uyvy,
                                        int src_stride_uyvy,
                                        uint8_t* dst_y,
                                        int dst_stride_y,
                                        uint8_t* dst_uv,
                                        int width) LYE_STREAMING_COMPATIBLE {
  const uint8_t* src_uyvy_1 =
      src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_1 = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  uint64_t vl;
  uint64_t uv_rem;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p0.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p0/z, [%[src1]]                     \n"
      "incb       %[src0], all, mul #2                              \n"
      "incb       %[src1], all, mul #2                              \n"
      "urhadd     z0.b, p0/m, z0.b, z2.b                            \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z1.b}, p0, [%[dst_y0]]                           \n"
      "st1b       {z3.b}, p0, [%[dst_y1]]                           \n"
      "st1b       {z0.b}, p0, [%[dst_uv]]                           \n"
      "incb       %[dst_y0]                                         \n"
      "incb       %[dst_y1]                                         \n"
      "incb       %[dst_uv]                                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "add        %w[uv_rem], %w[width], #1                         \n"
      "and        %w[uv_rem], %w[uv_rem], #-2                       \n"
      "whilelt    p0.b, wzr, %w[width]                              \n"
      "whilelt    p1.b, wzr, %w[uv_rem]                             \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p1/z, [%[src1]]                     \n"
      "urhadd     z0.b, p1/m, z0.b, z2.b                            \n"
      "st1b       {z1.b}, p0, [%[dst_y0]]                           \n"
      "st1b       {z3.b}, p0, [%[dst_y1]]                           \n"
      "st1b       {z0.b}, p1, [%[dst_uv]]                           \n"

      "99:                                                          \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_uyvy_1), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_1), [dst_uv] "+r"(dst_uv), [width] "+r"(width),
        [vl] "=&r"(vl), [uv_rem] "=&r"(uv_rem)
      :
      : "memory", "cc", "z0", "z1", "z2", "z3", "p0", "p1");
}

static inline void YUY2ToNVUVRow_SVE_SC(const uint8_t* src_yuy2,
                                        int src_stride_yuy2,
                                        uint8_t* dst_uv,
                                        int width) LYE_STREAMING_COMPATIBLE {
  const uint8_t* src_yuy2_1 =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  int uv_bytes = (width + 1) & ~1;
  uint64_t vl;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[uv_bytes], %w[uv_bytes], %w[vl]                \n"
      "b.lt       2f                                                \n"

      "ptrue      p0.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p0/z, [%[src1]]                     \n"
      "incb       %[src0], all, mul #2                              \n"
      "incb       %[src1], all, mul #2                              \n"
      "urhadd     z1.b, p0/m, z1.b, z3.b                            \n"
      "subs       %w[uv_bytes], %w[uv_bytes], %w[vl]                \n"
      "st1b       {z1.b}, p0, [%[dst_uv]]                           \n"
      "incb       %[dst_uv]                                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[uv_bytes], %w[uv_bytes], %w[vl]                \n"
      "b.eq       99f                                               \n"

      "whilelt    p0.b, wzr, %w[uv_bytes]                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p0/z, [%[src1]]                     \n"
      "urhadd     z1.b, p0/m, z1.b, z3.b                            \n"
      "st1b       {z1.b}, p0, [%[dst_uv]]                           \n"

      "99:                                                          \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_yuy2_1), [dst_uv] "+r"(dst_uv),
        [uv_bytes] "+r"(uv_bytes), [vl] "=&r"(vl)
      :
      : "memory", "cc", "z0", "z1", "z2", "z3", "p0");
}

// Single-pass 2-row fused YUY2 -> NV12 (VL-agnostic): loads row0/row1 once via
// ld2b, writes Y0/Y1 (p0 = width) and avg(UV0, UV1) (p1 = (width+1) & ~1).
static inline void YUY2ToNV12Row_SVE_SC(const uint8_t* src_yuy2,
                                        int src_stride_yuy2,
                                        uint8_t* dst_y,
                                        int dst_stride_y,
                                        uint8_t* dst_uv,
                                        int width) LYE_STREAMING_COMPATIBLE {
  const uint8_t* src_yuy2_1 =
      src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_1 = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  uint64_t vl;
  uint64_t uv_rem;
  asm volatile(
      "cntb       %[vl]                                             \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "b.lt       2f                                                \n"

      "ptrue      p0.b                                              \n"
      "1:                                                           \n"
      "ld2b       {z0.b, z1.b}, p0/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p0/z, [%[src1]]                     \n"
      "incb       %[src0], all, mul #2                              \n"
      "incb       %[src1], all, mul #2                              \n"
      "urhadd     z1.b, p0/m, z1.b, z3.b                            \n"
      "subs       %w[width], %w[width], %w[vl]                      \n"
      "st1b       {z0.b}, p0, [%[dst_y0]]                           \n"
      "st1b       {z2.b}, p0, [%[dst_y1]]                           \n"
      "st1b       {z1.b}, p0, [%[dst_uv]]                           \n"
      "incb       %[dst_y0]                                         \n"
      "incb       %[dst_y1]                                         \n"
      "incb       %[dst_uv]                                         \n"
      "b.ge       1b                                                \n"

      "2:                                                           \n"
      "adds       %w[width], %w[width], %w[vl]                      \n"
      "b.eq       99f                                               \n"

      "add        %w[uv_rem], %w[width], #1                         \n"
      "and        %w[uv_rem], %w[uv_rem], #-2                       \n"
      "whilelt    p0.b, wzr, %w[width]                              \n"
      "whilelt    p1.b, wzr, %w[uv_rem]                             \n"
      "ld2b       {z0.b, z1.b}, p1/z, [%[src0]]                     \n"
      "ld2b       {z2.b, z3.b}, p1/z, [%[src1]]                     \n"
      "urhadd     z1.b, p1/m, z1.b, z3.b                            \n"
      "st1b       {z0.b}, p0, [%[dst_y0]]                           \n"
      "st1b       {z2.b}, p0, [%[dst_y1]]                           \n"
      "st1b       {z1.b}, p1, [%[dst_uv]]                           \n"

      "99:                                                          \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_yuy2_1), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_1), [dst_uv] "+r"(dst_uv), [width] "+r"(width),
        [vl] "=&r"(vl), [uv_rem] "=&r"(uv_rem)
      :
      : "memory", "cc", "z0", "z1", "z2", "z3", "p0", "p1");
}

}  // namespace

}  // namespace internal
}  // namespace libyuv_ext

#undef LYE_STREAMING_COMPATIBLE

#endif  // (LYE_COMPILING_SME && LYE_ENABLE_SME) || (!LYE_COMPILING_SME && LYE_ENABLE_SVE2)

#endif  // LIBYUV_EXT_SRC_KERNELS_SVE_H_
