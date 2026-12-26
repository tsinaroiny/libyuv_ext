#include "kernels.h"

#if defined(LYE_ENABLE_LSX)

#include <stddef.h>
#include <stdint.h>

// LoongArch 128-bit LSX inline-assembly row kernels, modeled after upstream
// libyuv/source/row_la.cc. Compiled with -mlsx in its own translation unit;
// tail widths are handled by libyuv_ext/src/kernels_any.cc.

namespace libyuv_ext {
namespace internal {

namespace {

alignas(16) const uint8_t kBgrxToRgb24Shuf0[16] = {
    0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 16, 17, 18, 20};
alignas(16) const uint8_t kBgrxToRgb24Shuf1[16] = {
    21, 22, 24, 25, 26, 28, 29, 30, 0, 0, 0, 0, 0, 0, 0, 0};

alignas(16) const uint8_t kGrayToRgb24Shuf0[16] = {
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5};
alignas(16) const uint8_t kGrayToRgb24Shuf1[16] = {
    5, 5, 6, 6, 6, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0};

alignas(16) const uint8_t kRgb24DeintShuf[32] = {
    0, 1, 2, 0, 3, 4, 5, 0, 6, 7, 8, 0, 9, 10, 11, 0,
    4, 5, 6, 0, 7, 8, 9, 0, 10, 11, 12, 0, 13, 14, 15, 0};

}  // namespace

void YUY2ToRGB24Row_LSX(const uint8_t* src_yuy2,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.h        $vr20, %[c], 0                 \n"
      "vldrepl.h        $vr21, %[c], 32                \n"
      "vldrepl.h        $vr22, %[c], 64                \n"
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vldrepl.h        $vr24, %[c], 128               \n"
      "vld              $vr12, %[s0], 0                \n"
      "vld              $vr13, %[s1], 0                \n"

      "1:                                              \n"
      "vld              $vr10, %[src], 0               \n"
      "vpickev.b        $vr0, $vr10, $vr10             \n"
      "vpickod.b        $vr1, $vr10, $vr10             \n"
      "vilvl.h          $vr1, $vr1, $vr1               \n"
      "vilvl.b          $vr0, $vr0, $vr0               \n"
      "vxori.b          $vr1, $vr1, 0x80               \n"
      "vmuh.hu          $vr0, $vr0, $vr23              \n"
      "vadd.h           $vr0, $vr0, $vr24              \n"
      "vmulwev.h.bu.b   $vr2, $vr20, $vr1              \n"
      "vmulwod.h.bu.b   $vr4, $vr22, $vr1              \n"
      "vmulwev.h.bu.b   $vr3, $vr21, $vr1              \n"
      "vmaddwod.h.bu.b  $vr3, $vr21, $vr1              \n"
      "vsadd.h          $vr2, $vr0, $vr2               \n"
      "vsadd.h          $vr4, $vr0, $vr4               \n"
      "vssub.h          $vr3, $vr0, $vr3               \n"
      "vssrani.bu.h     $vr2, $vr2, 6                  \n"
      "vssrani.bu.h     $vr3, $vr3, 6                  \n"
      "vssrani.bu.h     $vr4, $vr4, 6                  \n"
      "vilvl.b          $vr6, $vr3, $vr2               \n"
      "vilvl.b          $vr7, $vr4, $vr4               \n"
      "vilvl.h          $vr8, $vr7, $vr6               \n"
      "vilvh.h          $vr9, $vr7, $vr6               \n"
      "vshuf.b          $vr10, $vr9, $vr8, $vr12       \n"
      "vshuf.b          $vr11, $vr9, $vr8, $vr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "addi.d           %[src], %[src], 16             \n"
      "addi.d           %[dst], %[dst], 24             \n"
      "addi.d           %[cnt], %[cnt], -8             \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants),
        [s0] "r"(kBgrxToRgb24Shuf0),
        [s1] "r"(kBgrxToRgb24Shuf1)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3", "$vr4", "$vr6", "$vr7",
        "$vr8", "$vr9", "$vr10", "$vr11", "$vr12", "$vr13", "$vr20", "$vr21",
        "$vr22", "$vr23", "$vr24");
}

void UYVYToRGB24Row_LSX(const uint8_t* src_uyvy,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.h        $vr20, %[c], 0                 \n"
      "vldrepl.h        $vr21, %[c], 32                \n"
      "vldrepl.h        $vr22, %[c], 64                \n"
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vldrepl.h        $vr24, %[c], 128               \n"
      "vld              $vr12, %[s0], 0                \n"
      "vld              $vr13, %[s1], 0                \n"

      "1:                                              \n"
      "vld              $vr10, %[src], 0               \n"
      "vpickod.b        $vr0, $vr10, $vr10             \n"
      "vpickev.b        $vr1, $vr10, $vr10             \n"
      "vilvl.h          $vr1, $vr1, $vr1               \n"
      "vilvl.b          $vr0, $vr0, $vr0               \n"
      "vxori.b          $vr1, $vr1, 0x80               \n"
      "vmuh.hu          $vr0, $vr0, $vr23              \n"
      "vadd.h           $vr0, $vr0, $vr24              \n"
      "vmulwev.h.bu.b   $vr2, $vr20, $vr1              \n"
      "vmulwod.h.bu.b   $vr4, $vr22, $vr1              \n"
      "vmulwev.h.bu.b   $vr3, $vr21, $vr1              \n"
      "vmaddwod.h.bu.b  $vr3, $vr21, $vr1              \n"
      "vsadd.h          $vr2, $vr0, $vr2               \n"
      "vsadd.h          $vr4, $vr0, $vr4               \n"
      "vssub.h          $vr3, $vr0, $vr3               \n"
      "vssrani.bu.h     $vr2, $vr2, 6                  \n"
      "vssrani.bu.h     $vr3, $vr3, 6                  \n"
      "vssrani.bu.h     $vr4, $vr4, 6                  \n"
      "vilvl.b          $vr6, $vr3, $vr2               \n"
      "vilvl.b          $vr7, $vr4, $vr4               \n"
      "vilvl.h          $vr8, $vr7, $vr6               \n"
      "vilvh.h          $vr9, $vr7, $vr6               \n"
      "vshuf.b          $vr10, $vr9, $vr8, $vr12       \n"
      "vshuf.b          $vr11, $vr9, $vr8, $vr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "addi.d           %[src], %[src], 16             \n"
      "addi.d           %[dst], %[dst], 24             \n"
      "addi.d           %[cnt], %[cnt], -8             \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants),
        [s0] "r"(kBgrxToRgb24Shuf0),
        [s1] "r"(kBgrxToRgb24Shuf1)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3", "$vr4", "$vr6", "$vr7",
        "$vr8", "$vr9", "$vr10", "$vr11", "$vr12", "$vr13", "$vr20", "$vr21",
        "$vr22", "$vr23", "$vr24");
}

void I400ToRGB24Row_LSX(const uint8_t* src_y,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vldrepl.h        $vr24, %[c], 128               \n"
      "vld              $vr12, %[s0], 0                \n"
      "vld              $vr13, %[s1], 0                \n"

      "1:                                              \n"
      "vldrepl.d        $vr0, %[sy], 0                 \n"
      "vilvl.b          $vr0, $vr0, $vr0               \n"
      "vmuh.hu          $vr0, $vr0, $vr23              \n"
      "vadd.h           $vr0, $vr0, $vr24              \n"
      "vssrani.bu.h     $vr2, $vr0, 6                  \n"
      "vshuf.b          $vr10, $vr2, $vr2, $vr12       \n"
      "vshuf.b          $vr11, $vr2, $vr2, $vr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "addi.d           %[sy], %[sy], 8                \n"
      "addi.d           %[dst], %[dst], 24             \n"
      "addi.d           %[cnt], %[cnt], -8             \n"
      "bnez             %[cnt], 1b                     \n"
      : [sy] "+r"(src_y),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants),
        [s0] "r"(kGrayToRgb24Shuf0),
        [s1] "r"(kGrayToRgb24Shuf1)
      : "memory", "$vr0", "$vr2", "$vr10", "$vr11", "$vr12", "$vr13", "$vr23",
        "$vr24");
}

void J400ToRGB24Row_LSX(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vld              $vr12, %[s0], 0                \n"
      "vld              $vr13, %[s1], 0                \n"

      "1:                                              \n"
      "vldrepl.d        $vr2, %[sy], 0                 \n"
      "vshuf.b          $vr10, $vr2, $vr2, $vr12       \n"
      "vshuf.b          $vr11, $vr2, $vr2, $vr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "addi.d           %[sy], %[sy], 8                \n"
      "addi.d           %[dst], %[dst], 24             \n"
      "addi.d           %[cnt], %[cnt], -8             \n"
      "bnez             %[cnt], 1b                     \n"
      : [sy] "+r"(src_y),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [s0] "r"(kGrayToRgb24Shuf0),
        [s1] "r"(kGrayToRgb24Shuf1)
      : "memory", "$vr2", "$vr10", "$vr11", "$vr12", "$vr13");
}

void RGBToYRow_LSX(const uint8_t* src_rgb,
                   uint8_t* dst_y,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.b        $vr20, %[c], 0                 \n"
      "vldrepl.b        $vr21, %[c], 1                 \n"
      "vldrepl.b        $vr22, %[c], 2                 \n"
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vld              $vr16, %[shuf], 0              \n"
      "vld              $vr17, %[shuf], 16             \n"

      "1:                                              \n"
      "vld              $vr8, %[src], 0                \n"
      "vld              $vr9, %[src], 12               \n"
      "vld              $vr10, %[src], 24              \n"
      "vld              $vr11, %[src], 32              \n"
      "vshuf.b          $vr8, $vr8, $vr8, $vr16        \n"
      "vshuf.b          $vr9, $vr9, $vr9, $vr16        \n"
      "vshuf.b          $vr10, $vr10, $vr10, $vr16     \n"
      "vshuf.b          $vr11, $vr11, $vr11, $vr17     \n"
      "vpickev.b        $vr12, $vr9, $vr8              \n"
      "vpickod.b        $vr13, $vr9, $vr8              \n"
      "vpickev.b        $vr14, $vr11, $vr10            \n"
      "vpickod.b        $vr15, $vr11, $vr10            \n"
      "vpickev.b        $vr0, $vr14, $vr12             \n"
      "vpickod.b        $vr2, $vr14, $vr12             \n"
      "vpickev.b        $vr1, $vr15, $vr13             \n"
      "vor.v            $vr4, $vr23, $vr23             \n"
      "vor.v            $vr5, $vr23, $vr23             \n"
      "vmaddwev.h.bu    $vr4, $vr0, $vr20              \n"
      "vmaddwod.h.bu    $vr5, $vr0, $vr20              \n"
      "vmaddwev.h.bu    $vr4, $vr1, $vr21              \n"
      "vmaddwod.h.bu    $vr5, $vr1, $vr21              \n"
      "vmaddwev.h.bu    $vr4, $vr2, $vr22              \n"
      "vmaddwod.h.bu    $vr5, $vr2, $vr22              \n"
      "vpackod.b        $vr4, $vr5, $vr4               \n"
      "vst              $vr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 48             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_rgb),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(argbconstants),
        [shuf] "r"(kRgb24DeintShuf)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr4", "$vr5", "$vr8", "$vr9",
        "$vr10", "$vr11", "$vr12", "$vr13", "$vr14", "$vr15", "$vr16", "$vr17",
        "$vr20", "$vr21", "$vr22", "$vr23");
}

void RGBToNV12UVRow_LSX(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.b        $vr20, %[c], 32                \n"
      "vsrai.h          $vr20, $vr20, 8                \n"
      "vldrepl.b        $vr21, %[c], 33                \n"
      "vsrai.h          $vr21, $vr21, 8                \n"
      "vldrepl.b        $vr22, %[c], 34                \n"
      "vsrai.h          $vr22, $vr22, 8                \n"
      "vldrepl.b        $vr23, %[c], 64                \n"
      "vsrai.h          $vr23, $vr23, 8                \n"
      "vldrepl.b        $vr24, %[c], 65                \n"
      "vsrai.h          $vr24, $vr24, 8                \n"
      "vldrepl.b        $vr25, %[c], 66                \n"
      "vsrai.h          $vr25, $vr25, 8                \n"
      "vldrepl.h        $vr26, %[c], 128               \n"
      "vld              $vr16, %[shuf], 0              \n"
      "vld              $vr17, %[shuf], 16             \n"

      "1:                                              \n"
      "vld              $vr8, %[s0], 0                 \n"
      "vld              $vr9, %[s0], 12                \n"
      "vld              $vr10, %[s0], 24               \n"
      "vld              $vr11, %[s0], 32               \n"
      "vshuf.b          $vr8, $vr8, $vr8, $vr16        \n"
      "vshuf.b          $vr9, $vr9, $vr9, $vr16        \n"
      "vshuf.b          $vr10, $vr10, $vr10, $vr16     \n"
      "vshuf.b          $vr11, $vr11, $vr11, $vr17     \n"
      "vpickev.b        $vr12, $vr9, $vr8              \n"
      "vpickod.b        $vr13, $vr9, $vr8              \n"
      "vpickev.b        $vr14, $vr11, $vr10            \n"
      "vpickod.b        $vr15, $vr11, $vr10            \n"
      "vpickev.b        $vr0, $vr14, $vr12             \n"
      "vpickod.b        $vr2, $vr14, $vr12             \n"
      "vpickev.b        $vr1, $vr15, $vr13             \n"
      "vld              $vr8, %[s1], 0                 \n"
      "vld              $vr9, %[s1], 12                \n"
      "vld              $vr10, %[s1], 24               \n"
      "vld              $vr11, %[s1], 32               \n"
      "vshuf.b          $vr8, $vr8, $vr8, $vr16        \n"
      "vshuf.b          $vr9, $vr9, $vr9, $vr16        \n"
      "vshuf.b          $vr10, $vr10, $vr10, $vr16     \n"
      "vshuf.b          $vr11, $vr11, $vr11, $vr17     \n"
      "vpickev.b        $vr12, $vr9, $vr8              \n"
      "vpickod.b        $vr13, $vr9, $vr8              \n"
      "vpickev.b        $vr14, $vr11, $vr10            \n"
      "vpickod.b        $vr15, $vr11, $vr10            \n"
      "vpickev.b        $vr3, $vr14, $vr12             \n"
      "vpickod.b        $vr5, $vr14, $vr12             \n"
      "vpickev.b        $vr4, $vr15, $vr13             \n"
      "vhaddw.hu.bu     $vr0, $vr0, $vr0               \n"
      "vhaddw.hu.bu     $vr3, $vr3, $vr3               \n"
      "vadd.h           $vr0, $vr0, $vr3               \n"
      "vsrari.h         $vr0, $vr0, 2                  \n"
      "vhaddw.hu.bu     $vr1, $vr1, $vr1               \n"
      "vhaddw.hu.bu     $vr4, $vr4, $vr4               \n"
      "vadd.h           $vr1, $vr1, $vr4               \n"
      "vsrari.h         $vr1, $vr1, 2                  \n"
      "vhaddw.hu.bu     $vr2, $vr2, $vr2               \n"
      "vhaddw.hu.bu     $vr5, $vr5, $vr5               \n"
      "vadd.h           $vr2, $vr2, $vr5               \n"
      "vsrari.h         $vr2, $vr2, 2                  \n"
      "vor.v            $vr6, $vr26, $vr26             \n"
      "vor.v            $vr7, $vr26, $vr26             \n"
      "vmsub.h          $vr6, $vr0, $vr20              \n"
      "vmsub.h          $vr6, $vr1, $vr21              \n"
      "vmsub.h          $vr6, $vr2, $vr22              \n"
      "vmsub.h          $vr7, $vr0, $vr23              \n"
      "vmsub.h          $vr7, $vr1, $vr24              \n"
      "vmsub.h          $vr7, $vr2, $vr25              \n"
      "vpackod.b        $vr6, $vr7, $vr6               \n"
      "vst              $vr6, %[duv], 0                \n"
      "addi.d           %[s0], %[s0], 48               \n"
      "addi.d           %[s1], %[s1], 48               \n"
      "addi.d           %[duv], %[duv], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_rgb),
        [s1] "+r"(src_next),
        [duv] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      : [c] "r"(argbconstants),
        [shuf] "r"(kRgb24DeintShuf)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3", "$vr4", "$vr5", "$vr6",
        "$vr7", "$vr8", "$vr9", "$vr10", "$vr11", "$vr12", "$vr13", "$vr14",
        "$vr15", "$vr16", "$vr17", "$vr20", "$vr21", "$vr22", "$vr23", "$vr24",
        "$vr25", "$vr26");
}

void RGBToUVRow_LSX(const uint8_t* src_rgb,
                    int src_stride_rgb,
                    uint8_t* dst_u,
                    uint8_t* dst_v,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.b        $vr20, %[c], 32                \n"
      "vsrai.h          $vr20, $vr20, 8                \n"
      "vldrepl.b        $vr21, %[c], 33                \n"
      "vsrai.h          $vr21, $vr21, 8                \n"
      "vldrepl.b        $vr22, %[c], 34                \n"
      "vsrai.h          $vr22, $vr22, 8                \n"
      "vldrepl.b        $vr23, %[c], 64                \n"
      "vsrai.h          $vr23, $vr23, 8                \n"
      "vldrepl.b        $vr24, %[c], 65                \n"
      "vsrai.h          $vr24, $vr24, 8                \n"
      "vldrepl.b        $vr25, %[c], 66                \n"
      "vsrai.h          $vr25, $vr25, 8                \n"
      "vldrepl.h        $vr26, %[c], 128               \n"
      "vld              $vr16, %[shuf], 0              \n"
      "vld              $vr17, %[shuf], 16             \n"

      "1:                                              \n"
      "vld              $vr8, %[s0], 0                 \n"
      "vld              $vr9, %[s0], 12                \n"
      "vld              $vr10, %[s0], 24               \n"
      "vld              $vr11, %[s0], 32               \n"
      "vshuf.b          $vr8, $vr8, $vr8, $vr16        \n"
      "vshuf.b          $vr9, $vr9, $vr9, $vr16        \n"
      "vshuf.b          $vr10, $vr10, $vr10, $vr16     \n"
      "vshuf.b          $vr11, $vr11, $vr11, $vr17     \n"
      "vpickev.b        $vr12, $vr9, $vr8              \n"
      "vpickod.b        $vr13, $vr9, $vr8              \n"
      "vpickev.b        $vr14, $vr11, $vr10            \n"
      "vpickod.b        $vr15, $vr11, $vr10            \n"
      "vpickev.b        $vr0, $vr14, $vr12             \n"
      "vpickod.b        $vr2, $vr14, $vr12             \n"
      "vpickev.b        $vr1, $vr15, $vr13             \n"
      "vld              $vr8, %[s1], 0                 \n"
      "vld              $vr9, %[s1], 12                \n"
      "vld              $vr10, %[s1], 24               \n"
      "vld              $vr11, %[s1], 32               \n"
      "vshuf.b          $vr8, $vr8, $vr8, $vr16        \n"
      "vshuf.b          $vr9, $vr9, $vr9, $vr16        \n"
      "vshuf.b          $vr10, $vr10, $vr10, $vr16     \n"
      "vshuf.b          $vr11, $vr11, $vr11, $vr17     \n"
      "vpickev.b        $vr12, $vr9, $vr8              \n"
      "vpickod.b        $vr13, $vr9, $vr8              \n"
      "vpickev.b        $vr14, $vr11, $vr10            \n"
      "vpickod.b        $vr15, $vr11, $vr10            \n"
      "vpickev.b        $vr3, $vr14, $vr12             \n"
      "vpickod.b        $vr5, $vr14, $vr12             \n"
      "vpickev.b        $vr4, $vr15, $vr13             \n"
      "vhaddw.hu.bu     $vr0, $vr0, $vr0               \n"
      "vhaddw.hu.bu     $vr3, $vr3, $vr3               \n"
      "vadd.h           $vr0, $vr0, $vr3               \n"
      "vsrari.h         $vr0, $vr0, 2                  \n"
      "vhaddw.hu.bu     $vr1, $vr1, $vr1               \n"
      "vhaddw.hu.bu     $vr4, $vr4, $vr4               \n"
      "vadd.h           $vr1, $vr1, $vr4               \n"
      "vsrari.h         $vr1, $vr1, 2                  \n"
      "vhaddw.hu.bu     $vr2, $vr2, $vr2               \n"
      "vhaddw.hu.bu     $vr5, $vr5, $vr5               \n"
      "vadd.h           $vr2, $vr2, $vr5               \n"
      "vsrari.h         $vr2, $vr2, 2                  \n"
      "vor.v            $vr6, $vr26, $vr26             \n"
      "vor.v            $vr7, $vr26, $vr26             \n"
      "vmsub.h          $vr6, $vr0, $vr20              \n"
      "vmsub.h          $vr6, $vr1, $vr21              \n"
      "vmsub.h          $vr6, $vr2, $vr22              \n"
      "vmsub.h          $vr7, $vr0, $vr23              \n"
      "vmsub.h          $vr7, $vr1, $vr24              \n"
      "vmsub.h          $vr7, $vr2, $vr25              \n"
      "vpickod.b        $vr6, $vr7, $vr6               \n"
      "vstelm.d         $vr6, %[du], 0, 0              \n"
      "vstelm.d         $vr6, %[dv], 0, 1              \n"
      "addi.d           %[s0], %[s0], 48               \n"
      "addi.d           %[s1], %[s1], 48               \n"
      "addi.d           %[du], %[du], 8                \n"
      "addi.d           %[dv], %[dv], 8                \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_rgb),
        [s1] "+r"(src_next),
        [du] "+r"(dst_u),
        [dv] "+r"(dst_v),
        [cnt] "+r"(cnt)
      : [c] "r"(argbconstants),
        [shuf] "r"(kRgb24DeintShuf)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3", "$vr4", "$vr5", "$vr6",
        "$vr7", "$vr8", "$vr9", "$vr10", "$vr11", "$vr12", "$vr13", "$vr14",
        "$vr15", "$vr16", "$vr17", "$vr20", "$vr21", "$vr22", "$vr23", "$vr24",
        "$vr25", "$vr26");
}

void UYVYToYRow_LSX(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vld              $vr1, %[src], 16               \n"
      "vpickod.b        $vr2, $vr1, $vr0               \n"
      "vst              $vr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      :
      : "memory", "$vr0", "$vr1", "$vr2");
}

void I400ToJ400Row_LSX(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vldrepl.h        $vr24, %[c], 128               \n"
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vilvl.b          $vr1, $vr0, $vr0               \n"
      "vilvh.b          $vr2, $vr0, $vr0               \n"
      "vmuh.hu          $vr1, $vr1, $vr23              \n"
      "vmuh.hu          $vr2, $vr2, $vr23              \n"
      "vsadd.h          $vr1, $vr1, $vr24              \n"
      "vsadd.h          $vr2, $vr2, $vr24              \n"
      "vssrani.bu.h     $vr2, $vr1, 6                  \n"
      "vst              $vr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 16             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_y),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr23", "$vr24");
}

void UYVYToJ400Row_LSX(const uint8_t* src_uyvy,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vldrepl.h        $vr24, %[c], 128               \n"
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vld              $vr1, %[src], 16               \n"
      "vpickod.b        $vr0, $vr1, $vr0               \n"
      "vilvl.b          $vr1, $vr0, $vr0               \n"
      "vilvh.b          $vr2, $vr0, $vr0               \n"
      "vmuh.hu          $vr1, $vr1, $vr23              \n"
      "vmuh.hu          $vr2, $vr2, $vr23              \n"
      "vsadd.h          $vr1, $vr1, $vr24              \n"
      "vsadd.h          $vr2, $vr2, $vr24              \n"
      "vssrani.bu.h     $vr2, $vr1, 6                  \n"
      "vst              $vr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr23", "$vr24");
}

void YUY2ToJ400Row_LSX(const uint8_t* src_yuy2,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vldrepl.h        $vr23, %[c], 96                \n"
      "vldrepl.h        $vr24, %[c], 128               \n"
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vld              $vr1, %[src], 16               \n"
      "vpickev.b        $vr0, $vr1, $vr0               \n"
      "vilvl.b          $vr1, $vr0, $vr0               \n"
      "vilvh.b          $vr2, $vr0, $vr0               \n"
      "vmuh.hu          $vr1, $vr1, $vr23              \n"
      "vmuh.hu          $vr2, $vr2, $vr23              \n"
      "vsadd.h          $vr1, $vr1, $vr24              \n"
      "vsadd.h          $vr2, $vr2, $vr24              \n"
      "vssrani.bu.h     $vr2, $vr1, 6                  \n"
      "vst              $vr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants)
      : "memory", "$vr0", "$vr1", "$vr2", "$vr23", "$vr24");
}

void J400ToI400Row_LSX(const uint8_t* src_y,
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
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vreplgr2vr.b     $vr20, %[scale]                \n"
      "vreplgr2vr.h     $vr21, %[add_y]                \n"
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vor.v            $vr4, $vr21, $vr21             \n"
      "vor.v            $vr5, $vr21, $vr21             \n"
      "vmaddwev.h.bu    $vr4, $vr0, $vr20              \n"
      "vmaddwod.h.bu    $vr5, $vr0, $vr20              \n"
      "vpackod.b        $vr4, $vr5, $vr4               \n"
      "vst              $vr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 16             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_y),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [scale] "r"(scale),
        [add_y] "r"(add_y)
      : "memory", "$vr0", "$vr4", "$vr5", "$vr20", "$vr21");
}

void UYVYToI400MatrixRow_LSX(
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
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vreplgr2vr.b     $vr20, %[scale]                \n"
      "vreplgr2vr.h     $vr21, %[add_y]                \n"
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vld              $vr1, %[src], 16               \n"
      "vpickod.b        $vr0, $vr1, $vr0               \n"
      "vor.v            $vr4, $vr21, $vr21             \n"
      "vor.v            $vr5, $vr21, $vr21             \n"
      "vmaddwev.h.bu    $vr4, $vr0, $vr20              \n"
      "vmaddwod.h.bu    $vr5, $vr0, $vr20              \n"
      "vpackod.b        $vr4, $vr5, $vr4               \n"
      "vst              $vr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [scale] "r"(scale),
        [add_y] "r"(add_y)
      : "memory", "$vr0", "$vr1", "$vr4", "$vr5", "$vr20", "$vr21");
}

void YUY2ToI400MatrixRow_LSX(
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
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vreplgr2vr.b     $vr20, %[scale]                \n"
      "vreplgr2vr.h     $vr21, %[add_y]                \n"
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vld              $vr1, %[src], 16               \n"
      "vpickev.b        $vr0, $vr1, $vr0               \n"
      "vor.v            $vr4, $vr21, $vr21             \n"
      "vor.v            $vr5, $vr21, $vr21             \n"
      "vmaddwev.h.bu    $vr4, $vr0, $vr20              \n"
      "vmaddwod.h.bu    $vr5, $vr0, $vr20              \n"
      "vpackod.b        $vr4, $vr5, $vr4               \n"
      "vst              $vr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [scale] "r"(scale),
        [add_y] "r"(add_y)
      : "memory", "$vr0", "$vr1", "$vr4", "$vr5", "$vr20", "$vr21");
}

void YUY2ToYRow_LSX(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "vld              $vr0, %[src], 0                \n"
      "vld              $vr1, %[src], 16               \n"
      "vpickev.b        $vr2, $vr1, $vr0               \n"
      "vst              $vr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      :
      : "memory", "$vr0", "$vr1", "$vr2");
}

void UYVYToNVUVRow_LSX(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_uv,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "vld              $vr0, %[s0], 0                 \n"
      "vld              $vr1, %[s0], 16                \n"
      "vld              $vr2, %[s1], 0                 \n"
      "vld              $vr3, %[s1], 16                \n"
      "vpickev.b        $vr0, $vr1, $vr0               \n"
      "vpickev.b        $vr2, $vr3, $vr2               \n"
      "vavgr.bu         $vr0, $vr0, $vr2               \n"
      "vst              $vr0, %[dst], 0                \n"
      "addi.d           %[s0], %[s0], 32               \n"
      "addi.d           %[s1], %[s1], 32               \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_uyvy),
        [s1] "+r"(src_next),
        [dst] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3");
}

void UYVYToNV12Row_LSX(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "vld              $vr0, %[s0], 0                 \n"
      "vld              $vr1, %[s0], 16                \n"
      "vld              $vr2, %[s1], 0                 \n"
      "vld              $vr3, %[s1], 16                \n"
      "vpickod.b        $vr4, $vr1, $vr0               \n"
      "vpickod.b        $vr5, $vr3, $vr2               \n"
      "vpickev.b        $vr0, $vr1, $vr0               \n"
      "vpickev.b        $vr2, $vr3, $vr2               \n"
      "vavgr.bu         $vr0, $vr0, $vr2               \n"
      "vst              $vr4, %[dy0], 0                \n"
      "vst              $vr5, %[dy1], 0                \n"
      "vst              $vr0, %[duv], 0                \n"
      "addi.d           %[s0], %[s0], 32               \n"
      "addi.d           %[s1], %[s1], 32               \n"
      "addi.d           %[dy0], %[dy0], 16             \n"
      "addi.d           %[dy1], %[dy1], 16             \n"
      "addi.d           %[duv], %[duv], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_uyvy),
        [s1] "+r"(src_next),
        [dy0] "+r"(dst_y),
        [dy1] "+r"(dst_y_next),
        [duv] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3", "$vr4", "$vr5");
}

void YUY2ToNVUVRow_LSX(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_uv,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "vld              $vr0, %[s0], 0                 \n"
      "vld              $vr1, %[s0], 16                \n"
      "vld              $vr2, %[s1], 0                 \n"
      "vld              $vr3, %[s1], 16                \n"
      "vpickod.b        $vr0, $vr1, $vr0               \n"
      "vpickod.b        $vr2, $vr3, $vr2               \n"
      "vavgr.bu         $vr0, $vr0, $vr2               \n"
      "vst              $vr0, %[dst], 0                \n"
      "addi.d           %[s0], %[s0], 32               \n"
      "addi.d           %[s1], %[s1], 32               \n"
      "addi.d           %[dst], %[dst], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_yuy2),
        [s1] "+r"(src_next),
        [dst] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3");
}

void YUY2ToNV12Row_LSX(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "vld              $vr0, %[s0], 0                 \n"
      "vld              $vr1, %[s0], 16                \n"
      "vld              $vr2, %[s1], 0                 \n"
      "vld              $vr3, %[s1], 16                \n"
      "vpickev.b        $vr4, $vr1, $vr0               \n"
      "vpickev.b        $vr5, $vr3, $vr2               \n"
      "vpickod.b        $vr0, $vr1, $vr0               \n"
      "vpickod.b        $vr2, $vr3, $vr2               \n"
      "vavgr.bu         $vr0, $vr0, $vr2               \n"
      "vst              $vr4, %[dy0], 0                \n"
      "vst              $vr5, %[dy1], 0                \n"
      "vst              $vr0, %[duv], 0                \n"
      "addi.d           %[s0], %[s0], 32               \n"
      "addi.d           %[s1], %[s1], 32               \n"
      "addi.d           %[dy0], %[dy0], 16             \n"
      "addi.d           %[dy1], %[dy1], 16             \n"
      "addi.d           %[duv], %[duv], 16             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_yuy2),
        [s1] "+r"(src_next),
        [dy0] "+r"(dst_y),
        [dy1] "+r"(dst_y_next),
        [duv] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$vr0", "$vr1", "$vr2", "$vr3", "$vr4", "$vr5");
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_LSX)
