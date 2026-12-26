#include "kernels.h"

#if defined(LYE_ENABLE_LASX)

#include <stddef.h>
#include <stdint.h>

// LoongArch 256-bit LASX inline-assembly row kernels, modeled after upstream
// libyuv/source/row_la.cc. Compiled with -mlasx in its own translation unit;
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

void YUY2ToRGB24Row_LASX(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.h       $xr20, %[c], 0                 \n"
      "xvldrepl.h       $xr21, %[c], 32                \n"
      "xvldrepl.h       $xr22, %[c], 64                \n"
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "xvldrepl.h       $xr24, %[c], 128               \n"
      "vld              $vr12, %[s0], 0                \n"
      "xvpermi.q        $xr12, $xr12, 0x00             \n"
      "vld              $vr13, %[s1], 0                \n"
      "xvpermi.q        $xr13, $xr13, 0x00             \n"

      "1:                                              \n"
      "xvld             $xr10, %[src], 0               \n"
      "xvpickev.b       $xr0, $xr10, $xr10             \n"
      "xvpickod.b       $xr1, $xr10, $xr10             \n"
      "xvilvl.h         $xr1, $xr1, $xr1               \n"
      "xvilvl.b         $xr0, $xr0, $xr0               \n"
      "xvxori.b         $xr1, $xr1, 0x80               \n"
      "xvmuh.hu         $xr0, $xr0, $xr23              \n"
      "xvadd.h          $xr0, $xr0, $xr24              \n"
      "xvmulwev.h.bu.b  $xr2, $xr20, $xr1              \n"
      "xvmulwod.h.bu.b  $xr4, $xr22, $xr1              \n"
      "xvmulwev.h.bu.b  $xr3, $xr21, $xr1              \n"
      "xvmaddwod.h.bu.b $xr3, $xr21, $xr1              \n"
      "xvsadd.h         $xr2, $xr0, $xr2               \n"
      "xvsadd.h         $xr4, $xr0, $xr4               \n"
      "xvssub.h         $xr3, $xr0, $xr3               \n"
      "xvssrani.bu.h    $xr2, $xr2, 6                  \n"
      "xvssrani.bu.h    $xr3, $xr3, 6                  \n"
      "xvssrani.bu.h    $xr4, $xr4, 6                  \n"
      "xvilvl.b         $xr6, $xr3, $xr2               \n"
      "xvilvl.b         $xr7, $xr4, $xr4               \n"
      "xvilvl.h         $xr8, $xr7, $xr6               \n"
      "xvilvh.h         $xr9, $xr7, $xr6               \n"
      "xvshuf.b         $xr10, $xr9, $xr8, $xr12       \n"
      "xvshuf.b         $xr11, $xr9, $xr8, $xr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "xvpermi.q        $xr31, $xr10, 0x01             \n"
      "vst              $vr31, %[dst], 24              \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "xvpermi.q        $xr31, $xr11, 0x01             \n"
      "vstelm.d         $vr31, %[dst], 40, 0           \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 48             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants),
        [s0] "r"(kBgrxToRgb24Shuf0),
        [s1] "r"(kBgrxToRgb24Shuf1)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3", "$xr4", "$xr6", "$xr7",
        "$xr8", "$xr9", "$xr10", "$xr11", "$xr12", "$xr13", "$xr20", "$xr21",
        "$xr22", "$xr23", "$xr24", "$xr31");
}

void UYVYToRGB24Row_LASX(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.h       $xr20, %[c], 0                 \n"
      "xvldrepl.h       $xr21, %[c], 32                \n"
      "xvldrepl.h       $xr22, %[c], 64                \n"
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "xvldrepl.h       $xr24, %[c], 128               \n"
      "vld              $vr12, %[s0], 0                \n"
      "xvpermi.q        $xr12, $xr12, 0x00             \n"
      "vld              $vr13, %[s1], 0                \n"
      "xvpermi.q        $xr13, $xr13, 0x00             \n"

      "1:                                              \n"
      "xvld             $xr10, %[src], 0               \n"
      "xvpickod.b       $xr0, $xr10, $xr10             \n"
      "xvpickev.b       $xr1, $xr10, $xr10             \n"
      "xvilvl.h         $xr1, $xr1, $xr1               \n"
      "xvilvl.b         $xr0, $xr0, $xr0               \n"
      "xvxori.b         $xr1, $xr1, 0x80               \n"
      "xvmuh.hu         $xr0, $xr0, $xr23              \n"
      "xvadd.h          $xr0, $xr0, $xr24              \n"
      "xvmulwev.h.bu.b  $xr2, $xr20, $xr1              \n"
      "xvmulwod.h.bu.b  $xr4, $xr22, $xr1              \n"
      "xvmulwev.h.bu.b  $xr3, $xr21, $xr1              \n"
      "xvmaddwod.h.bu.b $xr3, $xr21, $xr1              \n"
      "xvsadd.h         $xr2, $xr0, $xr2               \n"
      "xvsadd.h         $xr4, $xr0, $xr4               \n"
      "xvssub.h         $xr3, $xr0, $xr3               \n"
      "xvssrani.bu.h    $xr2, $xr2, 6                  \n"
      "xvssrani.bu.h    $xr3, $xr3, 6                  \n"
      "xvssrani.bu.h    $xr4, $xr4, 6                  \n"
      "xvilvl.b         $xr6, $xr3, $xr2               \n"
      "xvilvl.b         $xr7, $xr4, $xr4               \n"
      "xvilvl.h         $xr8, $xr7, $xr6               \n"
      "xvilvh.h         $xr9, $xr7, $xr6               \n"
      "xvshuf.b         $xr10, $xr9, $xr8, $xr12       \n"
      "xvshuf.b         $xr11, $xr9, $xr8, $xr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "xvpermi.q        $xr31, $xr10, 0x01             \n"
      "vst              $vr31, %[dst], 24              \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "xvpermi.q        $xr31, $xr11, 0x01             \n"
      "vstelm.d         $vr31, %[dst], 40, 0           \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 48             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants),
        [s0] "r"(kBgrxToRgb24Shuf0),
        [s1] "r"(kBgrxToRgb24Shuf1)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3", "$xr4", "$xr6", "$xr7",
        "$xr8", "$xr9", "$xr10", "$xr11", "$xr12", "$xr13", "$xr20", "$xr21",
        "$xr22", "$xr23", "$xr24", "$xr31");
}

void I400ToRGB24Row_LASX(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "xvldrepl.h       $xr24, %[c], 128               \n"
      "vld              $vr12, %[s0], 0                \n"
      "xvpermi.q        $xr12, $xr12, 0x00             \n"
      "vld              $vr13, %[s1], 0                \n"
      "xvpermi.q        $xr13, $xr13, 0x00             \n"

      "1:                                              \n"
      "vld              $vr0, %[sy], 0                 \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvilvl.b         $xr0, $xr0, $xr0               \n"
      "xvmuh.hu         $xr0, $xr0, $xr23              \n"
      "xvadd.h          $xr0, $xr0, $xr24              \n"
      "xvssrani.bu.h    $xr2, $xr0, 6                  \n"
      "xvshuf.b         $xr10, $xr2, $xr2, $xr12       \n"
      "xvshuf.b         $xr11, $xr2, $xr2, $xr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "xvpermi.q        $xr31, $xr10, 0x01             \n"
      "vst              $vr31, %[dst], 24              \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "xvpermi.q        $xr31, $xr11, 0x01             \n"
      "vstelm.d         $vr31, %[dst], 40, 0           \n"
      "addi.d           %[sy], %[sy], 16               \n"
      "addi.d           %[dst], %[dst], 48             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [sy] "+r"(src_y),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants),
        [s0] "r"(kGrayToRgb24Shuf0),
        [s1] "r"(kGrayToRgb24Shuf1)
      : "memory", "$xr0", "$xr2", "$xr10", "$xr11", "$xr12", "$xr13", "$xr23",
        "$xr24", "$xr31");
}

void J400ToRGB24Row_LASX(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "vld              $vr12, %[s0], 0                \n"
      "xvpermi.q        $xr12, $xr12, 0x00             \n"
      "vld              $vr13, %[s1], 0                \n"
      "xvpermi.q        $xr13, $xr13, 0x00             \n"

      "1:                                              \n"
      "vld              $vr2, %[sy], 0                 \n"
      "xvpermi.d        $xr2, $xr2, 0xd8               \n"
      "xvshuf.b         $xr10, $xr2, $xr2, $xr12       \n"
      "xvshuf.b         $xr11, $xr2, $xr2, $xr13       \n"
      "vst              $vr10, %[dst], 0               \n"
      "xvpermi.q        $xr31, $xr10, 0x01             \n"
      "vst              $vr31, %[dst], 24              \n"
      "vstelm.d         $vr11, %[dst], 16, 0           \n"
      "xvpermi.q        $xr31, $xr11, 0x01             \n"
      "vstelm.d         $vr31, %[dst], 40, 0           \n"
      "addi.d           %[sy], %[sy], 16               \n"
      "addi.d           %[dst], %[dst], 48             \n"
      "addi.d           %[cnt], %[cnt], -16            \n"
      "bnez             %[cnt], 1b                     \n"
      : [sy] "+r"(src_y),
        [dst] "+r"(dst_rgb24),
        [cnt] "+r"(cnt)
      : [s0] "r"(kGrayToRgb24Shuf0),
        [s1] "r"(kGrayToRgb24Shuf1)
      : "memory", "$xr2", "$xr10", "$xr11", "$xr12", "$xr13", "$xr31");
}

void RGBToYRow_LASX(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.b       $xr20, %[c], 0                 \n"
      "xvldrepl.b       $xr21, %[c], 1                 \n"
      "xvldrepl.b       $xr22, %[c], 2                 \n"
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "vld              $vr16, %[shuf], 0              \n"
      "xvpermi.q        $xr16, $xr16, 0x00             \n"
      "vld              $vr17, %[shuf], 16             \n"
      "xvpermi.q        $xr17, $xr17, 0x00             \n"

      "1:                                              \n"
      "vld              $vr8, %[src], 0                \n"
      "vld              $vr31, %[src], 48              \n"
      "xvpermi.q        $xr8, $xr31, 0x02              \n"
      "vld              $vr9, %[src], 12               \n"
      "vld              $vr31, %[src], 60              \n"
      "xvpermi.q        $xr9, $xr31, 0x02              \n"
      "vld              $vr10, %[src], 24              \n"
      "vld              $vr31, %[src], 72              \n"
      "xvpermi.q        $xr10, $xr31, 0x02             \n"
      "vld              $vr11, %[src], 32              \n"
      "vld              $vr31, %[src], 80              \n"
      "xvpermi.q        $xr11, $xr31, 0x02             \n"
      "xvshuf.b         $xr8, $xr8, $xr8, $xr16        \n"
      "xvshuf.b         $xr9, $xr9, $xr9, $xr16        \n"
      "xvshuf.b         $xr10, $xr10, $xr10, $xr16     \n"
      "xvshuf.b         $xr11, $xr11, $xr11, $xr17     \n"
      "xvpickev.b       $xr12, $xr9, $xr8              \n"
      "xvpickod.b       $xr13, $xr9, $xr8              \n"
      "xvpickev.b       $xr14, $xr11, $xr10            \n"
      "xvpickod.b       $xr15, $xr11, $xr10            \n"
      "xvpickev.b       $xr0, $xr14, $xr12             \n"
      "xvpickod.b       $xr2, $xr14, $xr12             \n"
      "xvpickev.b       $xr1, $xr15, $xr13             \n"
      "xvor.v           $xr4, $xr23, $xr23             \n"
      "xvor.v           $xr5, $xr23, $xr23             \n"
      "xvmaddwev.h.bu   $xr4, $xr0, $xr20              \n"
      "xvmaddwod.h.bu   $xr5, $xr0, $xr20              \n"
      "xvmaddwev.h.bu   $xr4, $xr1, $xr21              \n"
      "xvmaddwod.h.bu   $xr5, $xr1, $xr21              \n"
      "xvmaddwev.h.bu   $xr4, $xr2, $xr22              \n"
      "xvmaddwod.h.bu   $xr5, $xr2, $xr22              \n"
      "xvpackod.b       $xr4, $xr5, $xr4               \n"
      "xvst             $xr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 96             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_rgb),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(argbconstants),
        [shuf] "r"(kRgb24DeintShuf)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr4", "$xr5", "$xr8", "$xr9",
        "$xr10", "$xr11", "$xr12", "$xr13", "$xr14", "$xr15", "$xr16", "$xr17",
        "$xr20", "$xr21", "$xr22", "$xr23", "$xr31");
}

void RGBToNV12UVRow_LASX(const uint8_t* src_rgb,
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
      "xvldrepl.b       $xr20, %[c], 32                \n"
      "xvsrai.h         $xr20, $xr20, 8                \n"
      "xvldrepl.b       $xr21, %[c], 33                \n"
      "xvsrai.h         $xr21, $xr21, 8                \n"
      "xvldrepl.b       $xr22, %[c], 34                \n"
      "xvsrai.h         $xr22, $xr22, 8                \n"
      "xvldrepl.b       $xr23, %[c], 64                \n"
      "xvsrai.h         $xr23, $xr23, 8                \n"
      "xvldrepl.b       $xr24, %[c], 65                \n"
      "xvsrai.h         $xr24, $xr24, 8                \n"
      "xvldrepl.b       $xr25, %[c], 66                \n"
      "xvsrai.h         $xr25, $xr25, 8                \n"
      "xvldrepl.h       $xr26, %[c], 128               \n"
      "vld              $vr16, %[shuf], 0              \n"
      "xvpermi.q        $xr16, $xr16, 0x00             \n"
      "vld              $vr17, %[shuf], 16             \n"
      "xvpermi.q        $xr17, $xr17, 0x00             \n"

      "1:                                              \n"
      "vld              $vr8, %[s0], 0                 \n"
      "vld              $vr31, %[s0], 48               \n"
      "xvpermi.q        $xr8, $xr31, 0x02              \n"
      "vld              $vr9, %[s0], 12                \n"
      "vld              $vr31, %[s0], 60               \n"
      "xvpermi.q        $xr9, $xr31, 0x02              \n"
      "vld              $vr10, %[s0], 24               \n"
      "vld              $vr31, %[s0], 72               \n"
      "xvpermi.q        $xr10, $xr31, 0x02             \n"
      "vld              $vr11, %[s0], 32               \n"
      "vld              $vr31, %[s0], 80               \n"
      "xvpermi.q        $xr11, $xr31, 0x02             \n"
      "xvshuf.b         $xr8, $xr8, $xr8, $xr16        \n"
      "xvshuf.b         $xr9, $xr9, $xr9, $xr16        \n"
      "xvshuf.b         $xr10, $xr10, $xr10, $xr16     \n"
      "xvshuf.b         $xr11, $xr11, $xr11, $xr17     \n"
      "xvpickev.b       $xr12, $xr9, $xr8              \n"
      "xvpickod.b       $xr13, $xr9, $xr8              \n"
      "xvpickev.b       $xr14, $xr11, $xr10            \n"
      "xvpickod.b       $xr15, $xr11, $xr10            \n"
      "xvpickev.b       $xr0, $xr14, $xr12             \n"
      "xvpickod.b       $xr2, $xr14, $xr12             \n"
      "xvpickev.b       $xr1, $xr15, $xr13             \n"
      "vld              $vr8, %[s1], 0                 \n"
      "vld              $vr31, %[s1], 48               \n"
      "xvpermi.q        $xr8, $xr31, 0x02              \n"
      "vld              $vr9, %[s1], 12                \n"
      "vld              $vr31, %[s1], 60               \n"
      "xvpermi.q        $xr9, $xr31, 0x02              \n"
      "vld              $vr10, %[s1], 24               \n"
      "vld              $vr31, %[s1], 72               \n"
      "xvpermi.q        $xr10, $xr31, 0x02             \n"
      "vld              $vr11, %[s1], 32               \n"
      "vld              $vr31, %[s1], 80               \n"
      "xvpermi.q        $xr11, $xr31, 0x02             \n"
      "xvshuf.b         $xr8, $xr8, $xr8, $xr16        \n"
      "xvshuf.b         $xr9, $xr9, $xr9, $xr16        \n"
      "xvshuf.b         $xr10, $xr10, $xr10, $xr16     \n"
      "xvshuf.b         $xr11, $xr11, $xr11, $xr17     \n"
      "xvpickev.b       $xr12, $xr9, $xr8              \n"
      "xvpickod.b       $xr13, $xr9, $xr8              \n"
      "xvpickev.b       $xr14, $xr11, $xr10            \n"
      "xvpickod.b       $xr15, $xr11, $xr10            \n"
      "xvpickev.b       $xr3, $xr14, $xr12             \n"
      "xvpickod.b       $xr5, $xr14, $xr12             \n"
      "xvpickev.b       $xr4, $xr15, $xr13             \n"
      "xvhaddw.hu.bu    $xr0, $xr0, $xr0               \n"
      "xvhaddw.hu.bu    $xr3, $xr3, $xr3               \n"
      "xvadd.h          $xr0, $xr0, $xr3               \n"
      "xvsrari.h        $xr0, $xr0, 2                  \n"
      "xvhaddw.hu.bu    $xr1, $xr1, $xr1               \n"
      "xvhaddw.hu.bu    $xr4, $xr4, $xr4               \n"
      "xvadd.h          $xr1, $xr1, $xr4               \n"
      "xvsrari.h        $xr1, $xr1, 2                  \n"
      "xvhaddw.hu.bu    $xr2, $xr2, $xr2               \n"
      "xvhaddw.hu.bu    $xr5, $xr5, $xr5               \n"
      "xvadd.h          $xr2, $xr2, $xr5               \n"
      "xvsrari.h        $xr2, $xr2, 2                  \n"
      "xvor.v           $xr6, $xr26, $xr26             \n"
      "xvor.v           $xr7, $xr26, $xr26             \n"
      "xvmsub.h         $xr6, $xr0, $xr20              \n"
      "xvmsub.h         $xr6, $xr1, $xr21              \n"
      "xvmsub.h         $xr6, $xr2, $xr22              \n"
      "xvmsub.h         $xr7, $xr0, $xr23              \n"
      "xvmsub.h         $xr7, $xr1, $xr24              \n"
      "xvmsub.h         $xr7, $xr2, $xr25              \n"
      "xvpackod.b       $xr6, $xr7, $xr6               \n"
      "xvst             $xr6, %[duv], 0                \n"
      "addi.d           %[s0], %[s0], 96               \n"
      "addi.d           %[s1], %[s1], 96               \n"
      "addi.d           %[duv], %[duv], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_rgb),
        [s1] "+r"(src_next),
        [duv] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      : [c] "r"(argbconstants),
        [shuf] "r"(kRgb24DeintShuf)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3", "$xr4", "$xr5", "$xr6",
        "$xr7", "$xr8", "$xr9", "$xr10", "$xr11", "$xr12", "$xr13", "$xr14",
        "$xr15", "$xr16", "$xr17", "$xr20", "$xr21", "$xr22", "$xr23", "$xr24",
        "$xr25", "$xr26", "$xr31");
}

void RGBToUVRow_LASX(const uint8_t* src_rgb,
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
      "xvldrepl.b       $xr20, %[c], 32                \n"
      "xvsrai.h         $xr20, $xr20, 8                \n"
      "xvldrepl.b       $xr21, %[c], 33                \n"
      "xvsrai.h         $xr21, $xr21, 8                \n"
      "xvldrepl.b       $xr22, %[c], 34                \n"
      "xvsrai.h         $xr22, $xr22, 8                \n"
      "xvldrepl.b       $xr23, %[c], 64                \n"
      "xvsrai.h         $xr23, $xr23, 8                \n"
      "xvldrepl.b       $xr24, %[c], 65                \n"
      "xvsrai.h         $xr24, $xr24, 8                \n"
      "xvldrepl.b       $xr25, %[c], 66                \n"
      "xvsrai.h         $xr25, $xr25, 8                \n"
      "xvldrepl.h       $xr26, %[c], 128               \n"
      "vld              $vr16, %[shuf], 0              \n"
      "xvpermi.q        $xr16, $xr16, 0x00             \n"
      "vld              $vr17, %[shuf], 16             \n"
      "xvpermi.q        $xr17, $xr17, 0x00             \n"

      "1:                                              \n"
      "vld              $vr8, %[s0], 0                 \n"
      "vld              $vr31, %[s0], 48               \n"
      "xvpermi.q        $xr8, $xr31, 0x02              \n"
      "vld              $vr9, %[s0], 12                \n"
      "vld              $vr31, %[s0], 60               \n"
      "xvpermi.q        $xr9, $xr31, 0x02              \n"
      "vld              $vr10, %[s0], 24               \n"
      "vld              $vr31, %[s0], 72               \n"
      "xvpermi.q        $xr10, $xr31, 0x02             \n"
      "vld              $vr11, %[s0], 32               \n"
      "vld              $vr31, %[s0], 80               \n"
      "xvpermi.q        $xr11, $xr31, 0x02             \n"
      "xvshuf.b         $xr8, $xr8, $xr8, $xr16        \n"
      "xvshuf.b         $xr9, $xr9, $xr9, $xr16        \n"
      "xvshuf.b         $xr10, $xr10, $xr10, $xr16     \n"
      "xvshuf.b         $xr11, $xr11, $xr11, $xr17     \n"
      "xvpickev.b       $xr12, $xr9, $xr8              \n"
      "xvpickod.b       $xr13, $xr9, $xr8              \n"
      "xvpickev.b       $xr14, $xr11, $xr10            \n"
      "xvpickod.b       $xr15, $xr11, $xr10            \n"
      "xvpickev.b       $xr0, $xr14, $xr12             \n"
      "xvpickod.b       $xr2, $xr14, $xr12             \n"
      "xvpickev.b       $xr1, $xr15, $xr13             \n"
      "vld              $vr8, %[s1], 0                 \n"
      "vld              $vr31, %[s1], 48               \n"
      "xvpermi.q        $xr8, $xr31, 0x02              \n"
      "vld              $vr9, %[s1], 12                \n"
      "vld              $vr31, %[s1], 60               \n"
      "xvpermi.q        $xr9, $xr31, 0x02              \n"
      "vld              $vr10, %[s1], 24               \n"
      "vld              $vr31, %[s1], 72               \n"
      "xvpermi.q        $xr10, $xr31, 0x02             \n"
      "vld              $vr11, %[s1], 32               \n"
      "vld              $vr31, %[s1], 80               \n"
      "xvpermi.q        $xr11, $xr31, 0x02             \n"
      "xvshuf.b         $xr8, $xr8, $xr8, $xr16        \n"
      "xvshuf.b         $xr9, $xr9, $xr9, $xr16        \n"
      "xvshuf.b         $xr10, $xr10, $xr10, $xr16     \n"
      "xvshuf.b         $xr11, $xr11, $xr11, $xr17     \n"
      "xvpickev.b       $xr12, $xr9, $xr8              \n"
      "xvpickod.b       $xr13, $xr9, $xr8              \n"
      "xvpickev.b       $xr14, $xr11, $xr10            \n"
      "xvpickod.b       $xr15, $xr11, $xr10            \n"
      "xvpickev.b       $xr3, $xr14, $xr12             \n"
      "xvpickod.b       $xr5, $xr14, $xr12             \n"
      "xvpickev.b       $xr4, $xr15, $xr13             \n"
      "xvhaddw.hu.bu    $xr0, $xr0, $xr0               \n"
      "xvhaddw.hu.bu    $xr3, $xr3, $xr3               \n"
      "xvadd.h          $xr0, $xr0, $xr3               \n"
      "xvsrari.h        $xr0, $xr0, 2                  \n"
      "xvhaddw.hu.bu    $xr1, $xr1, $xr1               \n"
      "xvhaddw.hu.bu    $xr4, $xr4, $xr4               \n"
      "xvadd.h          $xr1, $xr1, $xr4               \n"
      "xvsrari.h        $xr1, $xr1, 2                  \n"
      "xvhaddw.hu.bu    $xr2, $xr2, $xr2               \n"
      "xvhaddw.hu.bu    $xr5, $xr5, $xr5               \n"
      "xvadd.h          $xr2, $xr2, $xr5               \n"
      "xvsrari.h        $xr2, $xr2, 2                  \n"
      "xvor.v           $xr6, $xr26, $xr26             \n"
      "xvor.v           $xr7, $xr26, $xr26             \n"
      "xvmsub.h         $xr6, $xr0, $xr20              \n"
      "xvmsub.h         $xr6, $xr1, $xr21              \n"
      "xvmsub.h         $xr6, $xr2, $xr22              \n"
      "xvmsub.h         $xr7, $xr0, $xr23              \n"
      "xvmsub.h         $xr7, $xr1, $xr24              \n"
      "xvmsub.h         $xr7, $xr2, $xr25              \n"
      "xvpickod.b       $xr6, $xr7, $xr6               \n"
      "xvpermi.d        $xr6, $xr6, 0xd8               \n"
      "vst              $vr6, %[du], 0                 \n"
      "xvpermi.q        $xr31, $xr6, 0x01              \n"
      "vst              $vr31, %[dv], 0                \n"
      "addi.d           %[s0], %[s0], 96               \n"
      "addi.d           %[s1], %[s1], 96               \n"
      "addi.d           %[du], %[du], 16               \n"
      "addi.d           %[dv], %[dv], 16               \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_rgb),
        [s1] "+r"(src_next),
        [du] "+r"(dst_u),
        [dv] "+r"(dst_v),
        [cnt] "+r"(cnt)
      : [c] "r"(argbconstants),
        [shuf] "r"(kRgb24DeintShuf)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3", "$xr4", "$xr5", "$xr6",
        "$xr7", "$xr8", "$xr9", "$xr10", "$xr11", "$xr12", "$xr13", "$xr14",
        "$xr15", "$xr16", "$xr17", "$xr20", "$xr21", "$xr22", "$xr23", "$xr24",
        "$xr25", "$xr26", "$xr31");
}

void UYVYToYRow_LASX(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvld             $xr1, %[src], 32               \n"
      "xvpickod.b       $xr2, $xr1, $xr0               \n"
      "xvpermi.d        $xr2, $xr2, 0xd8               \n"
      "xvst             $xr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 64             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      :
      : "memory", "$xr0", "$xr1", "$xr2");
}

void YUY2ToYRow_LASX(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvld             $xr1, %[src], 32               \n"
      "xvpickev.b       $xr2, $xr1, $xr0               \n"
      "xvpermi.d        $xr2, $xr2, 0xd8               \n"
      "xvst             $xr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 64             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      :
      : "memory", "$xr0", "$xr1", "$xr2");
}

void I400ToJ400Row_LASX(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "xvldrepl.h       $xr24, %[c], 128               \n"
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvilvl.b         $xr1, $xr0, $xr0               \n"
      "xvilvh.b         $xr2, $xr0, $xr0               \n"
      "xvmuh.hu         $xr1, $xr1, $xr23              \n"
      "xvmuh.hu         $xr2, $xr2, $xr23              \n"
      "xvsadd.h         $xr1, $xr1, $xr24              \n"
      "xvsadd.h         $xr2, $xr2, $xr24              \n"
      "xvssrani.bu.h    $xr2, $xr1, 6                  \n"
      "xvst             $xr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_y),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr23", "$xr24");
}

void UYVYToJ400Row_LASX(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "xvldrepl.h       $xr24, %[c], 128               \n"
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvld             $xr1, %[src], 32               \n"
      "xvpickod.b       $xr0, $xr1, $xr0               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvilvl.b         $xr1, $xr0, $xr0               \n"
      "xvilvh.b         $xr2, $xr0, $xr0               \n"
      "xvmuh.hu         $xr1, $xr1, $xr23              \n"
      "xvmuh.hu         $xr2, $xr2, $xr23              \n"
      "xvsadd.h         $xr1, $xr1, $xr24              \n"
      "xvsadd.h         $xr2, $xr2, $xr24              \n"
      "xvssrani.bu.h    $xr2, $xr1, 6                  \n"
      "xvst             $xr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 64             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr23", "$xr24");
}

void YUY2ToJ400Row_LASX(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  ptrdiff_t cnt = width;
  __asm__ volatile(
      "xvldrepl.h       $xr23, %[c], 96                \n"
      "xvldrepl.h       $xr24, %[c], 128               \n"
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvld             $xr1, %[src], 32               \n"
      "xvpickev.b       $xr0, $xr1, $xr0               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvilvl.b         $xr1, $xr0, $xr0               \n"
      "xvilvh.b         $xr2, $xr0, $xr0               \n"
      "xvmuh.hu         $xr1, $xr1, $xr23              \n"
      "xvmuh.hu         $xr2, $xr2, $xr23              \n"
      "xvsadd.h         $xr1, $xr1, $xr24              \n"
      "xvsadd.h         $xr2, $xr2, $xr24              \n"
      "xvssrani.bu.h    $xr2, $xr1, 6                  \n"
      "xvst             $xr2, %[dst], 0                \n"
      "addi.d           %[src], %[src], 64             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [c] "r"(yuvconstants)
      : "memory", "$xr0", "$xr1", "$xr2", "$xr23", "$xr24");
}

void J400ToI400Row_LASX(const uint8_t* src_y,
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
      "xvreplgr2vr.b    $xr20, %[scale]                \n"
      "xvreplgr2vr.h    $xr21, %[add_y]                \n"
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvor.v           $xr4, $xr21, $xr21             \n"
      "xvor.v           $xr5, $xr21, $xr21             \n"
      "xvmaddwev.h.bu   $xr4, $xr0, $xr20              \n"
      "xvmaddwod.h.bu   $xr5, $xr0, $xr20              \n"
      "xvpackod.b       $xr4, $xr5, $xr4               \n"
      "xvst             $xr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 32             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_y),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [scale] "r"(scale),
        [add_y] "r"(add_y)
      : "memory", "$xr0", "$xr4", "$xr5", "$xr20", "$xr21");
}

void UYVYToI400MatrixRow_LASX(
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
      "xvreplgr2vr.b    $xr20, %[scale]                \n"
      "xvreplgr2vr.h    $xr21, %[add_y]                \n"
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvld             $xr1, %[src], 32               \n"
      "xvpickod.b       $xr0, $xr1, $xr0               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvor.v           $xr4, $xr21, $xr21             \n"
      "xvor.v           $xr5, $xr21, $xr21             \n"
      "xvmaddwev.h.bu   $xr4, $xr0, $xr20              \n"
      "xvmaddwod.h.bu   $xr5, $xr0, $xr20              \n"
      "xvpackod.b       $xr4, $xr5, $xr4               \n"
      "xvst             $xr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 64             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_uyvy),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [scale] "r"(scale),
        [add_y] "r"(add_y)
      : "memory", "$xr0", "$xr1", "$xr4", "$xr5", "$xr20", "$xr21");
}

void YUY2ToI400MatrixRow_LASX(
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
      "xvreplgr2vr.b    $xr20, %[scale]                \n"
      "xvreplgr2vr.h    $xr21, %[add_y]                \n"
      "1:                                              \n"
      "xvld             $xr0, %[src], 0                \n"
      "xvld             $xr1, %[src], 32               \n"
      "xvpickev.b       $xr0, $xr1, $xr0               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvor.v           $xr4, $xr21, $xr21             \n"
      "xvor.v           $xr5, $xr21, $xr21             \n"
      "xvmaddwev.h.bu   $xr4, $xr0, $xr20              \n"
      "xvmaddwod.h.bu   $xr5, $xr0, $xr20              \n"
      "xvpackod.b       $xr4, $xr5, $xr4               \n"
      "xvst             $xr4, %[dst], 0                \n"
      "addi.d           %[src], %[src], 64             \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [src] "+r"(src_yuy2),
        [dst] "+r"(dst_y),
        [cnt] "+r"(cnt)
      : [scale] "r"(scale),
        [add_y] "r"(add_y)
      : "memory", "$xr0", "$xr1", "$xr4", "$xr5", "$xr20", "$xr21");
}

void UYVYToNVUVRow_LASX(const uint8_t* src_uyvy,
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
      "xvld             $xr0, %[s0], 0                 \n"
      "xvld             $xr1, %[s0], 32                \n"
      "xvld             $xr2, %[s1], 0                 \n"
      "xvld             $xr3, %[s1], 32                \n"
      "xvpickev.b       $xr0, $xr1, $xr0               \n"
      "xvpickev.b       $xr2, $xr3, $xr2               \n"
      "xvavgr.bu        $xr0, $xr0, $xr2               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvst             $xr0, %[dst], 0                \n"
      "addi.d           %[s0], %[s0], 64               \n"
      "addi.d           %[s1], %[s1], 64               \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_uyvy),
        [s1] "+r"(src_next),
        [dst] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3");
}

void UYVYToNV12Row_LASX(const uint8_t* src_uyvy,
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
      "xvld             $xr0, %[s0], 0                 \n"
      "xvld             $xr1, %[s0], 32                \n"
      "xvld             $xr2, %[s1], 0                 \n"
      "xvld             $xr3, %[s1], 32                \n"
      "xvpickod.b       $xr4, $xr1, $xr0               \n"
      "xvpickod.b       $xr5, $xr3, $xr2               \n"
      "xvpickev.b       $xr0, $xr1, $xr0               \n"
      "xvpickev.b       $xr2, $xr3, $xr2               \n"
      "xvpermi.d        $xr4, $xr4, 0xd8               \n"
      "xvpermi.d        $xr5, $xr5, 0xd8               \n"
      "xvavgr.bu        $xr0, $xr0, $xr2               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvst             $xr4, %[dy0], 0                \n"
      "xvst             $xr5, %[dy1], 0                \n"
      "xvst             $xr0, %[duv], 0                \n"
      "addi.d           %[s0], %[s0], 64               \n"
      "addi.d           %[s1], %[s1], 64               \n"
      "addi.d           %[dy0], %[dy0], 32             \n"
      "addi.d           %[dy1], %[dy1], 32             \n"
      "addi.d           %[duv], %[duv], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_uyvy),
        [s1] "+r"(src_next),
        [dy0] "+r"(dst_y),
        [dy1] "+r"(dst_y_next),
        [duv] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3", "$xr4", "$xr5");
}

void YUY2ToNVUVRow_LASX(const uint8_t* src_yuy2,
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
      "xvld             $xr0, %[s0], 0                 \n"
      "xvld             $xr1, %[s0], 32                \n"
      "xvld             $xr2, %[s1], 0                 \n"
      "xvld             $xr3, %[s1], 32                \n"
      "xvpickod.b       $xr0, $xr1, $xr0               \n"
      "xvpickod.b       $xr2, $xr3, $xr2               \n"
      "xvavgr.bu        $xr0, $xr0, $xr2               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvst             $xr0, %[dst], 0                \n"
      "addi.d           %[s0], %[s0], 64               \n"
      "addi.d           %[s1], %[s1], 64               \n"
      "addi.d           %[dst], %[dst], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_yuy2),
        [s1] "+r"(src_next),
        [dst] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3");
}

void YUY2ToNV12Row_LASX(const uint8_t* src_yuy2,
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
      "xvld             $xr0, %[s0], 0                 \n"
      "xvld             $xr1, %[s0], 32                \n"
      "xvld             $xr2, %[s1], 0                 \n"
      "xvld             $xr3, %[s1], 32                \n"
      "xvpickev.b       $xr4, $xr1, $xr0               \n"
      "xvpickev.b       $xr5, $xr3, $xr2               \n"
      "xvpickod.b       $xr0, $xr1, $xr0               \n"
      "xvpickod.b       $xr2, $xr3, $xr2               \n"
      "xvpermi.d        $xr4, $xr4, 0xd8               \n"
      "xvpermi.d        $xr5, $xr5, 0xd8               \n"
      "xvavgr.bu        $xr0, $xr0, $xr2               \n"
      "xvpermi.d        $xr0, $xr0, 0xd8               \n"
      "xvst             $xr4, %[dy0], 0                \n"
      "xvst             $xr5, %[dy1], 0                \n"
      "xvst             $xr0, %[duv], 0                \n"
      "addi.d           %[s0], %[s0], 64               \n"
      "addi.d           %[s1], %[s1], 64               \n"
      "addi.d           %[dy0], %[dy0], 32             \n"
      "addi.d           %[dy1], %[dy1], 32             \n"
      "addi.d           %[duv], %[duv], 32             \n"
      "addi.d           %[cnt], %[cnt], -32            \n"
      "bnez             %[cnt], 1b                     \n"
      : [s0] "+r"(src_yuy2),
        [s1] "+r"(src_next),
        [dy0] "+r"(dst_y),
        [dy1] "+r"(dst_y_next),
        [duv] "+r"(dst_uv),
        [cnt] "+r"(cnt)
      :
      : "memory", "$xr0", "$xr1", "$xr2", "$xr3", "$xr4", "$xr5");
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_LASX)
