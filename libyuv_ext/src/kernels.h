#ifndef LIBYUV_EXT_SRC_KERNELS_H_
#define LIBYUV_EXT_SRC_KERNELS_H_

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include <cstring>

// Private internal header only: public headers under include/libyuv_ext/ never
// include libyuv/row.h. Internal kernels read directly from caller-supplied
// upstream YuvConstants and ArgbConstants structures without any pointer
// lookup table so shared libraries, custom matrices, and LIBYUV_UNLIMITED_DATA
// ON/OFF builds all work seamlessly.
#include "libyuv/row.h"

// Unified derived SIMD enable macros. Every kernel translation unit, header,
// and runtime dispatcher checks ONLY these macros so LIBYUV_DISABLE_* flags
// and CMake/architecture guards cannot drift out of sync.
#if !defined(LIBYUV_DISABLE_NEON) && !defined(_MSC_VER) &&                   \
    (defined(__aarch64__) || defined(__ARM_NEON__) || defined(__ARM_NEON) || \
     defined(LYE_HAS_ARM32_NEON_KERNELS))
#define LYE_ENABLE_NEON 1
#endif

#if defined(LYE_ENABLE_NEON) && defined(LYE_HAS_NEON_DOTPROD_KERNELS) && \
    defined(__aarch64__)
#define LYE_ENABLE_NEON_DOTPROD 1
#endif

#if defined(LYE_ENABLE_NEON) && defined(LYE_HAS_NEON_I8MM_KERNELS) && \
    defined(__aarch64__)
#define LYE_ENABLE_NEON_I8MM 1
#endif

#if defined(LYE_HAS_SVE2_KERNELS) && !defined(LIBYUV_DISABLE_SVE) && \
    !defined(_MSC_VER) && defined(__aarch64__)
#define LYE_ENABLE_SVE2 1
#endif

#if defined(LYE_HAS_SME_KERNELS) && !defined(LIBYUV_DISABLE_SME) && \
    !defined(_MSC_VER) && defined(__aarch64__)
#define LYE_ENABLE_SME 1
#endif

#if !defined(LIBYUV_DISABLE_X86) &&                                 \
    (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
     defined(_M_IX86))
#define LYE_ENABLE_X86 1
#if (defined(_MSC_VER) && !defined(__clang__)) || defined(LIBYUV_ENABLE_ROWWIN)
#define LYE_USE_ROWWIN 1
#endif
#endif

#if defined(LYE_ENABLE_NEON) && defined(__aarch64__)
#define LYE_ENABLE_RGB24_FUSED_NEON64 1
#endif

#if defined(LYE_ENABLE_X86) && !defined(LYE_USE_ROWWIN) && \
    defined(LYE_HAS_AVXVNNI_KERNELS)
#define LYE_ENABLE_AVXVNNI 1
#if defined(__x86_64__)
#define LYE_ENABLE_RGB24_FUSED_AVXVNNI 1
#endif
#endif

#if defined(LYE_ENABLE_X86) && defined(__x86_64__) && !defined(LYE_USE_ROWWIN)
#define LYE_ENABLE_AVX512 1
#define LYE_ENABLE_RGB24_FUSED_AVX2 1
#endif

#if defined(LYE_HAS_RVV_KERNELS) && !defined(LIBYUV_DISABLE_RVV) && \
    defined(__riscv) && (__riscv_xlen == 64)
#define LYE_ENABLE_RVV 1
#endif

#if defined(LYE_HAS_LSX_KERNELS) && !defined(LIBYUV_DISABLE_LSX) && \
    defined(__loongarch_lp64)
#define LYE_ENABLE_LSX 1
#endif

#if defined(LYE_HAS_LASX_KERNELS) && !defined(LIBYUV_DISABLE_LASX) && \
    defined(__loongarch_lp64)
#define LYE_ENABLE_LASX 1
#endif

#if defined(LYE_HAS_WASMSIMD_KERNELS) && !defined(LIBYUV_DISABLE_WASMSIMD) && \
    defined(__wasm_simd128__)
#define LYE_ENABLE_WASMSIMD 1
#endif

// Portable stack scratch-buffer alignment: preserve 64-byte alignment on x86
// (AVX-512 / cache line), while matching ABI stack alignment on ARM64 (16 B)
// and ARM32 (8 B) so older GCC toolchains (e.g. GCC 5.4/8.3/9.1 on QNX and
// ARM32 Linux) compile cleanly under -Werror=attributes.
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || \
    defined(_M_IX86)
#define LYE_STACK_ALIGN 64
#elif defined(__loongarch_lp64)
#define LYE_STACK_ALIGN 32
#elif defined(__arm__) && !defined(__aarch64__)
#define LYE_STACK_ALIGN 8
#else
#define LYE_STACK_ALIGN 16
#endif

namespace libyuv_ext {
namespace internal {

// Compile-time verification of upstream YuvConstants / ArgbConstants layouts
// relied upon by inline assembly row kernels.
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
static_assert(offsetof(libyuv::YuvConstants, kUVCoeff) == 0,
              "ARM YuvConstants::kUVCoeff offset changed");
static_assert(offsetof(libyuv::YuvConstants, kRGBCoeffBias) == 16,
              "ARM YuvConstants::kRGBCoeffBias offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kRGBToY) == 0,
              "ARM ArgbConstants::kRGBToY offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kRGBToU) == 16,
              "ARM ArgbConstants::kRGBToU offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kRGBToV) == 32,
              "ARM ArgbConstants::kRGBToV offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kAddY) == 48,
              "ARM ArgbConstants::kAddY offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kAddUV) == 64,
              "ARM ArgbConstants::kAddUV offset changed");
#else
static_assert(offsetof(libyuv::YuvConstants, kUVToB) == 0,
              "x86 YuvConstants::kUVToB offset changed");
static_assert(offsetof(libyuv::YuvConstants, kUVToG) == 32,
              "x86 YuvConstants::kUVToG offset changed");
static_assert(offsetof(libyuv::YuvConstants, kUVToR) == 64,
              "x86 YuvConstants::kUVToR offset changed");
static_assert(offsetof(libyuv::YuvConstants, kYToRgb) == 96,
              "x86 YuvConstants::kYToRgb offset changed");
static_assert(offsetof(libyuv::YuvConstants, kYBiasToRgb) == 128,
              "x86 YuvConstants::kYBiasToRgb offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kRGBToY) == 0,
              "x86 ArgbConstants::kRGBToY offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kRGBToU) == 32,
              "x86 ArgbConstants::kRGBToU offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kRGBToV) == 64,
              "x86 ArgbConstants::kRGBToV offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kAddY) == 96,
              "x86 ArgbConstants::kAddY offset changed");
static_assert(offsetof(libyuv::ArgbConstants, kAddUV) == 128,
              "x86 ArgbConstants::kAddUV offset changed");
#endif

// --- Shared internal dispatcher helpers ---

inline bool IsValidDimensions(int width, int height) {
  return width > 0 && width <= INT_MAX / 4 && height != 0 && height != INT_MIN;
}

// Rejects INT_MIN strides so negating src_stride during vertical flip
// (NormalizeVerticalFlip) never invokes signed integer overflow UB.
inline bool IsValidStride(int stride) {
  return stride != INT_MIN;
}

inline bool IsAlignedTo(int value, int alignment) {
  return (value & (alignment - 1)) == 0;
}

// Validates that an ArgbConstants matrix targets 3-byte packed RGB24/RAW
// (channels in lanes 0..2, lane 3 unused = 0) rather than 4-byte RGBA/BGRA
// (where lane 0 is alpha = 0 and lane 3 holds a color weight).
inline bool IsThreeChannelArgbConstants(const struct libyuv::ArgbConstants* c) {
  return c != nullptr && c->kRGBToY[3] == 0 && c->kRGBToU[3] == 0 &&
         c->kRGBToV[3] == 0;
}

// Returns true when yuvconstants maps Y -> J400 as exact identity y -> y for
// every y in [0, 255] (true for kYuvJPEGConstants / kYuvF709Constants /
// kYuvV2020Constants, where yg == 16320 && yb == 32). Pure value check on
// struct fields (zero pointer-address lookup; custom matrices supported).
inline bool IsIdentityYuvToJ400(const struct libyuv::YuvConstants* c) {
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  const uint32_t yg = static_cast<uint16_t>(c->kRGBCoeffBias[0]);
  const int32_t yb = c->kRGBCoeffBias[4];
#else
  const uint32_t yg = static_cast<uint16_t>(c->kYToRgb[0]);
  const int32_t yb = c->kYBiasToRgb[0];
#endif
  return yg == 16320u && yb == 32;
}

// Returns true when yuvconstants stays within signed 16-bit fixed-point range
// across all SIMD backends (yg <= 32767, y1_max + yb in [-32768, 32767], and
// yg + 2*yb in [-32768, 32767] for NEON sqdmulh folding). True for all 6
// upstream YuvConstants and realistic custom matrices; extreme custom matrices
// exceeding int16_t safely dispatch to scalar C.
inline bool CanUseSimdYuvToJ400(const struct libyuv::YuvConstants* c) {
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  const uint32_t yg = static_cast<uint16_t>(c->kRGBCoeffBias[0]);
  const int32_t yb = c->kRGBCoeffBias[4];
#else
  const uint32_t yg = static_cast<uint16_t>(c->kYToRgb[0]);
  const int32_t yb = c->kYBiasToRgb[0];
#endif
  const int32_t y1_max = static_cast<int32_t>((255u * 0x0101u * yg) >> 16);
  const int32_t sum_max = y1_max + yb;
  const int32_t bias2 = static_cast<int32_t>(yg) + 2 * yb;
  return yg <= 32767u && sum_max >= -32768 && sum_max <= 32767 &&
         bias2 >= -32768 && bias2 <= 32767;
}

// Returns true when argbconstants maps neutral gray y -> I400 as exact
// identity y -> y for every y in [0, 255] (true for kArgbJPEGConstants /
// kArgbF709Constants / kArgbV2020Constants, where s == 256 && ay == 128).
inline bool IsIdentityArgbToI400(const struct libyuv::ArgbConstants* c) {
  const uint32_t s = static_cast<uint32_t>(c->kRGBToY[0]) +
                     static_cast<uint32_t>(c->kRGBToY[1]) +
                     static_cast<uint32_t>(c->kRGBToY[2]);
  return s == 256u && c->kAddY[0] == 128u;
}

// Returns true when s = kRGBToY[0]+kRGBToY[1]+kRGBToY[2] fits in uint8_t and
// 255 * s + ay fits in uint16_t (true for all upstream limited matrices
// I601/H709/U2020 where s == 220, ay == 4224, max == 60324 <= 65535).
// Pathological custom matrices exceeding uint16_t safely dispatch to scalar C.
inline bool CanUseSimdGrayArgbScale(const struct libyuv::ArgbConstants* c) {
  const uint32_t s = static_cast<uint32_t>(c->kRGBToY[0]) +
                     static_cast<uint32_t>(c->kRGBToY[1]) +
                     static_cast<uint32_t>(c->kRGBToY[2]);
  const uint32_t ay = static_cast<uint32_t>(c->kAddY[0]);
  return s <= 255u && (255u * s + ay) <= 65535u;
}

// Builds a stack-local ArgbConstants copy with U and V rows swapped so
// RGB24ToNV21Matrix reuses the 1-step direct-interleave NV12 UV kernels for
// arbitrary (including user-defined) ArgbConstants.
inline struct libyuv::ArgbConstants MakeSwappedUvArgbConstants(
    const struct libyuv::ArgbConstants* c) {
  struct libyuv::ArgbConstants swapped;
  std::memcpy(&swapped.kRGBToY, &c->kRGBToY, sizeof(swapped.kRGBToY));
  std::memcpy(&swapped.kRGBToU, &c->kRGBToV, sizeof(swapped.kRGBToU));
  std::memcpy(&swapped.kRGBToV, &c->kRGBToU, sizeof(swapped.kRGBToV));
  std::memcpy(&swapped.kAddY, &c->kAddY, sizeof(swapped.kAddY));
  std::memcpy(&swapped.kAddUV, &c->kAddUV, sizeof(swapped.kAddUV));
  return swapped;
}

// Normalizes negative height (vertical flip) by inverting source pointer and
// stride, matching libyuv's YUY2ToARGBMatrix / RGB24ToI420 convention.
// Callers must validate IsValidDimensions(width, height) and
// IsValidStride(src_stride) beforehand.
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
  if (static_cast<int64_t>(width) * height <= INT_MAX / 4 &&
      static_cast<int64_t>(src_stride) ==
          static_cast<int64_t>(width) * src_bytes_per_pixel &&
      static_cast<int64_t>(dst_stride) ==
          static_cast<int64_t>(width) * dst_bytes_per_pixel) {
    width *= height;
    height = 1;
    src_stride = 0;
    dst_stride = 0;
  }
}

// --- Row function pointer typedefs ---

using YuvToRGB24RowFn =
    void (*)(const uint8_t* src,
             uint8_t* dst_rgb24,
             const struct libyuv::YuvConstants* yuvconstants,
             int width);
using J400ToRGB24RowFn = void (*)(const uint8_t* src_y,
                                  uint8_t* dst_rgb24,
                                  int width);
using RGBToYRowFn = void (*)(const uint8_t* src_rgb,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
using RGBToNV12UVRowFn =
    void (*)(const uint8_t* src_rgb,
             int src_stride_rgb,
             uint8_t* dst_uv,
             const struct libyuv::ArgbConstants* argbconstants,
             int width);
using RGBToUVRowFn = void (*)(const uint8_t* src_rgb,
                              int src_stride_rgb,
                              uint8_t* dst_u,
                              uint8_t* dst_v,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
using UYVYToYRowFn = void (*)(const uint8_t* src_uyvy,
                              uint8_t* dst_y,
                              int width);
using YUY2ToYRowFn = void (*)(const uint8_t* src_yuy2,
                              uint8_t* dst_y,
                              int width);
using YuvToJ400RowFn =
    void (*)(const uint8_t* src,
             uint8_t* dst_y,
             const struct libyuv::YuvConstants* yuvconstants,
             int width);
using GrayToI400RowFn =
    void (*)(const uint8_t* src,
             uint8_t* dst_y,
             const struct libyuv::ArgbConstants* argbconstants,
             int width);
using Packed422ToNVUVRowFn = void (*)(const uint8_t* src_422,
                                      int src_stride_422,
                                      uint8_t* dst_uv,
                                      int width);
using Packed422ToNV12RowFn = void (*)(const uint8_t* src_422,
                                      int src_stride_422,
                                      uint8_t* dst_y,
                                      int dst_stride_y,
                                      uint8_t* dst_uv,
                                      int width);
using RGB24ToNV12RowFn =
    void (*)(const uint8_t* src_rgb,
             int src_stride_rgb,
             uint8_t* dst_y,
             int dst_stride_y,
             uint8_t* dst_uv,
             const struct libyuv::ArgbConstants* argbconstants,
             int width);
using RGB24ToI420RowFn =
    void (*)(const uint8_t* src_rgb,
             int src_stride_rgb,
             uint8_t* dst_y,
             int dst_stride_y,
             uint8_t* dst_u,
             uint8_t* dst_v,
             const struct libyuv::ArgbConstants* argbconstants,
             int width);
using RGB24ToPacked422RowFn =
    void (*)(const uint8_t* src_rgb,
             uint8_t* dst_422,
             const struct libyuv::ArgbConstants* argbconstants,
             int width);

// Shared multi-ISA row selectors (defined in convert_rgb24.cc / convert_i400.cc
// / convert_nv12.cc).
RGBToYRowFn SelectRGBToYRow(int width);
RGBToNV12UVRowFn SelectRGBToNV12UVRow(int width);
RGBToUVRowFn SelectRGBToUVRow(int width);
RGB24ToNV12RowFn SelectRGB24ToNV12Row(int width);
UYVYToYRowFn SelectUYVYToYRow(int width);
YUY2ToYRowFn SelectYUY2ToYRow(int width);
YuvToJ400RowFn SelectI400ToJ400Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants);
YuvToJ400RowFn SelectUYVYToJ400Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants);
YuvToJ400RowFn SelectYUY2ToJ400Row(
    int width,
    const struct libyuv::YuvConstants* yuvconstants);
GrayToI400RowFn SelectJ400ToI400Row(
    int width,
    const struct libyuv::ArgbConstants* argbconstants);
GrayToI400RowFn SelectUYVYToI400MatrixRow(
    int width,
    const struct libyuv::ArgbConstants* argbconstants);
GrayToI400RowFn SelectYUY2ToI400MatrixRow(
    int width,
    const struct libyuv::ArgbConstants* argbconstants);

// Internal core for J400ToI400Matrix (shared by lye_J400ToI400Matrix and
// lye_J400ToNV12Matrix to avoid PLT indirection inside shared libraries).
void J400ToI400MatrixCore(const uint8_t* src_y,
                          int src_stride_y,
                          uint8_t* dst_y,
                          int dst_stride_y,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width,
                          int height);

// --- Scalar C reference row kernels (kernels_c.cc) ---

void YUY2ToRGB24Row_C(const uint8_t* src_yuy2,
                      uint8_t* dst_rgb24,
                      const struct libyuv::YuvConstants* yuvconstants,
                      int width);

void UYVYToRGB24Row_C(const uint8_t* src_uyvy,
                      uint8_t* dst_rgb24,
                      const struct libyuv::YuvConstants* yuvconstants,
                      int width);

void I400ToRGB24Row_C(const uint8_t* src_y,
                      uint8_t* dst_rgb24,
                      const struct libyuv::YuvConstants* yuvconstants,
                      int width);

void J400ToRGB24Row_C(const uint8_t* src_y, uint8_t* dst_rgb24, int width);

void RGBToYRow_C(const uint8_t* src_rgb,
                 uint8_t* dst_y,
                 const struct libyuv::ArgbConstants* argbconstants,
                 int width);

void RGBToNV12UVRow_C(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_uv,
                      const struct libyuv::ArgbConstants* argbconstants,
                      int width);

void RGBToUVRow_C(const uint8_t* src_rgb,
                  int src_stride_rgb,
                  uint8_t* dst_u,
                  uint8_t* dst_v,
                  const struct libyuv::ArgbConstants* argbconstants,
                  int width);

void UYVYToYRow_C(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void YUY2ToYRow_C(const uint8_t* src_yuy2, uint8_t* dst_y, int width);

void I400ToJ400Row_C(const uint8_t* src_y,
                     uint8_t* dst_y,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width);
void UYVYToJ400Row_C(const uint8_t* src_uyvy,
                     uint8_t* dst_y,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width);
void YUY2ToJ400Row_C(const uint8_t* src_yuy2,
                     uint8_t* dst_y,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width);
void J400ToI400Row_C(const uint8_t* src_y,
                     uint8_t* dst_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width);
void UYVYToI400MatrixRow_C(const uint8_t* src_uyvy,
                           uint8_t* dst_y,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width);
void YUY2ToI400MatrixRow_C(const uint8_t* src_yuy2,
                           uint8_t* dst_y,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width);

void UYVYToNVUVRow_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_uv,
                     int width);

void UYVYToNV12Row_C(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int width);

void YUY2ToNVUVRow_C(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_uv,
                     int width);

void YUY2ToNV12Row_C(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_uv,
                     int width);

// --- ARM32 / ARM64 NEON 1-step row kernels (GCC / Clang inline asm) ---
#if defined(LYE_ENABLE_NEON)

void YUY2ToRGB24Row_NEON(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void YUY2ToRGB24Row_Any_NEON(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);

void UYVYToRGB24Row_NEON(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_Any_NEON(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);

void I400ToRGB24Row_NEON(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_Any_NEON(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);

void J400ToRGB24Row_NEON(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_NEON(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);

void RGBToYRow_NEON(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void RGBToYRow_Any_NEON(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);

void RGBToNV12UVRow_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToNV12UVRow_Any_NEON(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);

void RGBToUVRow_NEON(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width);
void RGBToUVRow_Any_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);

void UYVYToYRow_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_NEON(const uint8_t* src_uyvy, uint8_t* dst_y, int width);

void YUY2ToYRow_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void YUY2ToYRow_Any_NEON(const uint8_t* src_yuy2, uint8_t* dst_y, int width);

void I400ToJ400Row_NEON(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void I400ToJ400Row_Any_NEON(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void UYVYToJ400Row_NEON(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToJ400Row_Any_NEON(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void YUY2ToJ400Row_NEON(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void YUY2ToJ400Row_Any_NEON(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void J400ToI400Row_NEON(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void J400ToI400Row_Any_NEON(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void UYVYToI400MatrixRow_NEON(const uint8_t* src_uyvy,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void UYVYToI400MatrixRow_Any_NEON(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_NEON(const uint8_t* src_yuy2,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void YUY2ToI400MatrixRow_Any_NEON(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);

void UYVYToNVUVRow_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNVUVRow_Any_NEON(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);

void UYVYToNV12Row_NEON(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNV12Row_Any_NEON(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);

void YUY2ToNVUVRow_NEON(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNVUVRow_Any_NEON(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width);

void YUY2ToNV12Row_NEON(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNV12Row_Any_NEON(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
#if defined(LYE_ENABLE_RGB24_FUSED_NEON64)
void RGB24ToNV12Row_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToNV12Row_Any_NEON(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGB24ToI420Row_NEON(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToI420Row_Any_NEON(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_u,
                             uint8_t* dst_v,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGB24ToYUY2Row_NEON(const uint8_t* src_rgb,
                         uint8_t* dst_yuy2,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToYUY2Row_Any_NEON(const uint8_t* src_rgb,
                             uint8_t* dst_yuy2,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGB24ToUYVYRow_NEON(const uint8_t* src_rgb,
                         uint8_t* dst_uyvy,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToUYVYRow_Any_NEON(const uint8_t* src_rgb,
                             uint8_t* dst_uyvy,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
#endif

#endif  // defined(LYE_ENABLE_NEON)

// --- ARM64 NEON DotProd kernels (kernels_neon64_dotprod.cc) ---
#if defined(LYE_ENABLE_NEON_DOTPROD)
void RGBToYRow_NEON_DotProd(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGBToYRow_Any_NEON_DotProd(
    const uint8_t* src_rgb,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToNV12UVRow_NEON_DotProd(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToNV12UVRow_Any_NEON_DotProd(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToUVRow_NEON_DotProd(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_u,
                             uint8_t* dst_v,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGBToUVRow_Any_NEON_DotProd(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_u,
    uint8_t* dst_v,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
#endif  // defined(LYE_ENABLE_NEON_DOTPROD)

// --- ARM64 NEON I8MM kernels (kernels_neon64_i8mm.cc) ---
#if defined(LYE_ENABLE_NEON_I8MM)
void RGBToNV12UVRow_NEON_I8MM(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToNV12UVRow_Any_NEON_I8MM(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToUVRow_NEON_I8MM(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_u,
                          uint8_t* dst_v,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width);
void RGBToUVRow_Any_NEON_I8MM(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_u,
    uint8_t* dst_v,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
#endif  // defined(LYE_ENABLE_NEON_I8MM)

// --- ARM64 SVE2 kernels (kernels_sve2.cc; native whilelt tails, no _Any_) ---
#if defined(LYE_ENABLE_SVE2)
void YUY2ToRGB24Row_SVE2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_SVE2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_SVE2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void J400ToRGB24Row_SVE2(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void RGBToYRow_SVE2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void RGBToNV12UVRow_SVE2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToUVRow_SVE2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width);
void UYVYToYRow_SVE2(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_SVE2(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_SVE2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToJ400Row_SVE2(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void YUY2ToJ400Row_SVE2(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void J400ToI400Row_SVE2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void UYVYToI400MatrixRow_SVE2(const uint8_t* src_uyvy,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void YUY2ToI400MatrixRow_SVE2(const uint8_t* src_yuy2,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void UYVYToNVUVRow_SVE2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNV12Row_SVE2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNVUVRow_SVE2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNV12Row_SVE2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
#endif  // defined(LYE_ENABLE_SVE2)

// --- ARM64 SME (Streaming SVE) kernels (kernels_sme.cc; no _Any_) ---
#if defined(LYE_ENABLE_SME)
void YUY2ToRGB24Row_SME(const uint8_t* src_yuy2,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToRGB24Row_SME(const uint8_t* src_uyvy,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void I400ToRGB24Row_SME(const uint8_t* src_y,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void J400ToRGB24Row_SME(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void RGBToYRow_SME(const uint8_t* src_rgb,
                   uint8_t* dst_y,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width);
void RGBToNV12UVRow_SME(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToUVRow_SME(const uint8_t* src_rgb,
                    int src_stride_rgb,
                    uint8_t* dst_u,
                    uint8_t* dst_v,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void UYVYToYRow_SME(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_SME(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_SME(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void UYVYToJ400Row_SME(const uint8_t* src_uyvy,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void YUY2ToJ400Row_SME(const uint8_t* src_yuy2,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void J400ToI400Row_SME(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width);
void UYVYToI400MatrixRow_SME(const uint8_t* src_uyvy,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void YUY2ToI400MatrixRow_SME(const uint8_t* src_yuy2,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void UYVYToNVUVRow_SME(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_uv,
                       int width);
void UYVYToNV12Row_SME(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width);
void YUY2ToNVUVRow_SME(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_uv,
                       int width);
void YUY2ToNV12Row_SME(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width);
#endif  // defined(LYE_ENABLE_SME)

// --- x86 / x86_64 SSSE3, AVX2, and 64-bit AVX-512 kernels (kernels_x86.cc) ---
#if defined(LYE_ENABLE_X86)

// SSSE3 (+ _Any_)
void YUY2ToRGB24Row_SSSE3(const uint8_t* src_yuy2,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width);
void YUY2ToRGB24Row_Any_SSSE3(const uint8_t* src_yuy2,
                              uint8_t* dst_rgb24,
                              const struct libyuv::YuvConstants* yuvconstants,
                              int width);
void UYVYToRGB24Row_SSSE3(const uint8_t* src_uyvy,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width);
void UYVYToRGB24Row_Any_SSSE3(const uint8_t* src_uyvy,
                              uint8_t* dst_rgb24,
                              const struct libyuv::YuvConstants* yuvconstants,
                              int width);
void I400ToRGB24Row_SSSE3(const uint8_t* src_y,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width);
void I400ToRGB24Row_Any_SSSE3(const uint8_t* src_y,
                              uint8_t* dst_rgb24,
                              const struct libyuv::YuvConstants* yuvconstants,
                              int width);
void J400ToRGB24Row_SSSE3(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_SSSE3(const uint8_t* src_y,
                              uint8_t* dst_rgb24,
                              int width);
void RGBToYRow_SSSE3(const uint8_t* src_rgb,
                     uint8_t* dst_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width);
void RGBToYRow_Any_SSSE3(const uint8_t* src_rgb,
                         uint8_t* dst_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToNV12UVRow_SSSE3(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_uv,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width);
void RGBToNV12UVRow_Any_SSSE3(const uint8_t* src_rgb,
                              int src_stride_rgb,
                              uint8_t* dst_uv,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void RGBToUVRow_SSSE3(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_u,
                      uint8_t* dst_v,
                      const struct libyuv::ArgbConstants* argbconstants,
                      int width);
void RGBToUVRow_Any_SSSE3(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_u,
                          uint8_t* dst_v,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width);
void UYVYToYRow_SSSE3(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_SSSE3(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_SSSE3(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void YUY2ToYRow_Any_SSSE3(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_SSSE3(const uint8_t* src_y,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void I400ToJ400Row_Any_SSSE3(const uint8_t* src_y,
                             uint8_t* dst_y,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void UYVYToJ400Row_SSSE3(const uint8_t* src_uyvy,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void UYVYToJ400Row_Any_SSSE3(const uint8_t* src_uyvy,
                             uint8_t* dst_y,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void YUY2ToJ400Row_SSSE3(const uint8_t* src_yuy2,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void YUY2ToJ400Row_Any_SSSE3(const uint8_t* src_yuy2,
                             uint8_t* dst_y,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void J400ToI400Row_SSSE3(const uint8_t* src_y,
                         uint8_t* dst_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void J400ToI400Row_Any_SSSE3(const uint8_t* src_y,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void UYVYToI400MatrixRow_SSSE3(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToI400MatrixRow_Any_SSSE3(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_SSSE3(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_Any_SSSE3(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToNVUVRow_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_uv,
                         int width);
void UYVYToNVUVRow_Any_SSSE3(const uint8_t* src_uyvy,
                             int src_stride_uyvy,
                             uint8_t* dst_uv,
                             int width);
void UYVYToNV12Row_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int width);
void UYVYToNV12Row_Any_SSSE3(const uint8_t* src_uyvy,
                             int src_stride_uyvy,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_uv,
                             int width);
void YUY2ToNVUVRow_SSSE3(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_uv,
                         int width);
void YUY2ToNVUVRow_Any_SSSE3(const uint8_t* src_yuy2,
                             int src_stride_yuy2,
                             uint8_t* dst_uv,
                             int width);
void YUY2ToNV12Row_SSSE3(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int width);
void YUY2ToNV12Row_Any_SSSE3(const uint8_t* src_yuy2,
                             int src_stride_yuy2,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_uv,
                             int width);

// AVX2 (+ _Any_)
void YUY2ToRGB24Row_AVX2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void YUY2ToRGB24Row_Any_AVX2(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void UYVYToRGB24Row_AVX2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_Any_AVX2(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void I400ToRGB24Row_AVX2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_Any_AVX2(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void J400ToRGB24Row_AVX2(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_AVX2(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);
void RGBToYRow_AVX2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void RGBToYRow_Any_AVX2(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToNV12UVRow_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToNV12UVRow_Any_AVX2(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGBToUVRow_AVX2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width);
void RGBToUVRow_Any_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void UYVYToYRow_AVX2(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_AVX2(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_AVX2(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void YUY2ToYRow_Any_AVX2(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_AVX2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void I400ToJ400Row_Any_AVX2(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void UYVYToJ400Row_AVX2(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToJ400Row_Any_AVX2(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void YUY2ToJ400Row_AVX2(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void YUY2ToJ400Row_Any_AVX2(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void J400ToI400Row_AVX2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void J400ToI400Row_Any_AVX2(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void UYVYToI400MatrixRow_AVX2(const uint8_t* src_uyvy,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void UYVYToI400MatrixRow_Any_AVX2(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_AVX2(const uint8_t* src_yuy2,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void YUY2ToI400MatrixRow_Any_AVX2(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToNVUVRow_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNVUVRow_Any_AVX2(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);
void UYVYToNV12Row_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNV12Row_Any_AVX2(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNVUVRow_AVX2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNVUVRow_Any_AVX2(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNV12Row_AVX2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNV12Row_Any_AVX2(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
#if defined(LYE_ENABLE_RGB24_FUSED_AVX2)
void RGB24ToNV12Row_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToNV12Row_Any_AVX2(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGB24ToI420Row_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToI420Row_Any_AVX2(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_y,
                             int dst_stride_y,
                             uint8_t* dst_u,
                             uint8_t* dst_v,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGB24ToYUY2Row_AVX2(const uint8_t* src_rgb,
                         uint8_t* dst_yuy2,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToYUY2Row_Any_AVX2(const uint8_t* src_rgb,
                             uint8_t* dst_yuy2,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGB24ToUYVYRow_AVX2(const uint8_t* src_rgb,
                         uint8_t* dst_uyvy,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGB24ToUYVYRow_Any_AVX2(const uint8_t* src_rgb,
                             uint8_t* dst_uyvy,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
#endif

// AVX-VNNI (256-bit VEX-encoded vpdpbusd; GCC/Clang with binutils >= 2.36)
#if defined(LYE_ENABLE_AVXVNNI)
void RGBToYRow_AVXVNNI(const uint8_t* src_rgb,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width);
void RGBToYRow_Any_AVXVNNI(const uint8_t* src_rgb,
                           uint8_t* dst_y,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width);
void RGBToNV12UVRow_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_uv,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGBToNV12UVRow_Any_AVXVNNI(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToUVRow_AVXVNNI(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_u,
                        uint8_t* dst_v,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToUVRow_Any_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_u,
                            uint8_t* dst_v,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
#if defined(LYE_ENABLE_RGB24_FUSED_AVXVNNI)
void RGB24ToNV12Row_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGB24ToNV12Row_Any_AVXVNNI(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_y,
    int dst_stride_y,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGB24ToI420Row_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_u,
                            uint8_t* dst_v,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGB24ToI420Row_Any_AVXVNNI(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_y,
    int dst_stride_y,
    uint8_t* dst_u,
    uint8_t* dst_v,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGB24ToYUY2Row_AVXVNNI(const uint8_t* src_rgb,
                            uint8_t* dst_yuy2,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGB24ToYUY2Row_Any_AVXVNNI(
    const uint8_t* src_rgb,
    uint8_t* dst_yuy2,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGB24ToUYVYRow_AVXVNNI(const uint8_t* src_rgb,
                            uint8_t* dst_uyvy,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGB24ToUYVYRow_Any_AVXVNNI(
    const uint8_t* src_rgb,
    uint8_t* dst_uyvy,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
#endif  // defined(LYE_ENABLE_RGB24_FUSED_AVXVNNI)
#endif  // defined(LYE_ENABLE_AVXVNNI)

// AVX-512 (64-bit x86 only; direct k1-k7 tail masking, zero _Any_ wrappers)
#if defined(LYE_ENABLE_AVX512)

void YUY2ToRGB24Row_AVX512BW(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void YUY2ToRGB24Row_AVX512VBMI(const uint8_t* src_yuy2,
                               uint8_t* dst_rgb24,
                               const struct libyuv::YuvConstants* yuvconstants,
                               int width);
void UYVYToRGB24Row_AVX512BW(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void UYVYToRGB24Row_AVX512VBMI(const uint8_t* src_uyvy,
                               uint8_t* dst_rgb24,
                               const struct libyuv::YuvConstants* yuvconstants,
                               int width);
void I400ToRGB24Row_AVX512BW(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void I400ToRGB24Row_AVX512VBMI(const uint8_t* src_y,
                               uint8_t* dst_rgb24,
                               const struct libyuv::YuvConstants* yuvconstants,
                               int width);
void J400ToRGB24Row_AVX512BW(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);
void J400ToRGB24Row_AVX512VBMI(const uint8_t* src_y,
                               uint8_t* dst_rgb24,
                               int width);
void RGBToYRow_AVX512BW(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToYRow_AVX512VNNIVBMI(const uint8_t* src_rgb,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void RGBToNV12UVRow_AVX512BW(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGBToNV12UVRow_AVX512VNNIVBMI(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToUVRow_AVX512BW(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToUVRow_AVX512VNNIVBMI(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_u,
    uint8_t* dst_v,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToYRow_AVX512BW(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_AVX512BW(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_AVX512BW(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void UYVYToJ400Row_AVX512BW(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void YUY2ToJ400Row_AVX512BW(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void J400ToI400Row_AVX512BW(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void UYVYToI400MatrixRow_AVX512BW(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_AVX512BW(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToNVUVRow_AVX512BW(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);
void UYVYToNV12Row_AVX512BW(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNVUVRow_AVX512BW(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNV12Row_AVX512BW(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
#endif  // defined(LYE_ENABLE_AVX512)

#endif  // defined(LYE_ENABLE_X86)

// --- RISC-V Vector (RVV 1.0) kernels (kernels_rvv.cc; native vsetvl tails) ---
#if defined(LYE_ENABLE_RVV)
void YUY2ToRGB24Row_RVV(const uint8_t* src_yuy2,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToRGB24Row_RVV(const uint8_t* src_uyvy,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void I400ToRGB24Row_RVV(const uint8_t* src_y,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void J400ToRGB24Row_RVV(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void RGBToYRow_RVV(const uint8_t* src_rgb,
                   uint8_t* dst_y,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width);
void RGBToNV12UVRow_RVV(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToUVRow_RVV(const uint8_t* src_rgb,
                    int src_stride_rgb,
                    uint8_t* dst_u,
                    uint8_t* dst_v,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void UYVYToYRow_RVV(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_RVV(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_RVV(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void UYVYToJ400Row_RVV(const uint8_t* src_uyvy,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void YUY2ToJ400Row_RVV(const uint8_t* src_yuy2,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void J400ToI400Row_RVV(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width);
void UYVYToI400MatrixRow_RVV(const uint8_t* src_uyvy,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void YUY2ToI400MatrixRow_RVV(const uint8_t* src_yuy2,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void UYVYToNVUVRow_RVV(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_uv,
                       int width);
void UYVYToNV12Row_RVV(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width);
void YUY2ToNVUVRow_RVV(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_uv,
                       int width);
void YUY2ToNV12Row_RVV(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width);
#endif  // defined(LYE_ENABLE_RVV)

// --- LoongArch 128-bit LSX kernels (kernels_lsx.cc) ---
#if defined(LYE_ENABLE_LSX)
void YUY2ToRGB24Row_LSX(const uint8_t* src_yuy2,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void YUY2ToRGB24Row_Any_LSX(const uint8_t* src_yuy2,
                            uint8_t* dst_rgb24,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void UYVYToRGB24Row_LSX(const uint8_t* src_uyvy,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToRGB24Row_Any_LSX(const uint8_t* src_uyvy,
                            uint8_t* dst_rgb24,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void I400ToRGB24Row_LSX(const uint8_t* src_y,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void I400ToRGB24Row_Any_LSX(const uint8_t* src_y,
                            uint8_t* dst_rgb24,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void J400ToRGB24Row_LSX(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_LSX(const uint8_t* src_y,
                            uint8_t* dst_rgb24,
                            int width);
void RGBToYRow_LSX(const uint8_t* src_rgb,
                   uint8_t* dst_y,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width);
void RGBToYRow_Any_LSX(const uint8_t* src_rgb,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width);
void RGBToNV12UVRow_LSX(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToNV12UVRow_Any_LSX(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_uv,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGBToUVRow_LSX(const uint8_t* src_rgb,
                    int src_stride_rgb,
                    uint8_t* dst_u,
                    uint8_t* dst_v,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void RGBToUVRow_Any_LSX(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_u,
                        uint8_t* dst_v,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void UYVYToYRow_LSX(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_LSX(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_LSX(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void YUY2ToYRow_Any_LSX(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_LSX(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void I400ToJ400Row_Any_LSX(const uint8_t* src_y,
                           uint8_t* dst_y,
                           const struct libyuv::YuvConstants* yuvconstants,
                           int width);
void UYVYToJ400Row_LSX(const uint8_t* src_uyvy,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void UYVYToJ400Row_Any_LSX(const uint8_t* src_uyvy,
                           uint8_t* dst_y,
                           const struct libyuv::YuvConstants* yuvconstants,
                           int width);
void YUY2ToJ400Row_LSX(const uint8_t* src_yuy2,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width);
void YUY2ToJ400Row_Any_LSX(const uint8_t* src_yuy2,
                           uint8_t* dst_y,
                           const struct libyuv::YuvConstants* yuvconstants,
                           int width);
void J400ToI400Row_LSX(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width);
void J400ToI400Row_Any_LSX(const uint8_t* src_y,
                           uint8_t* dst_y,
                           const struct libyuv::ArgbConstants* argbconstants,
                           int width);
void UYVYToI400MatrixRow_LSX(const uint8_t* src_uyvy,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void UYVYToI400MatrixRow_Any_LSX(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_LSX(const uint8_t* src_yuy2,
                             uint8_t* dst_y,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void YUY2ToI400MatrixRow_Any_LSX(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToNVUVRow_LSX(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_uv,
                       int width);
void UYVYToNVUVRow_Any_LSX(const uint8_t* src_uyvy,
                           int src_stride_uyvy,
                           uint8_t* dst_uv,
                           int width);
void UYVYToNV12Row_LSX(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width);
void UYVYToNV12Row_Any_LSX(const uint8_t* src_uyvy,
                           int src_stride_uyvy,
                           uint8_t* dst_y,
                           int dst_stride_y,
                           uint8_t* dst_uv,
                           int width);
void YUY2ToNVUVRow_LSX(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_uv,
                       int width);
void YUY2ToNVUVRow_Any_LSX(const uint8_t* src_yuy2,
                           int src_stride_yuy2,
                           uint8_t* dst_uv,
                           int width);
void YUY2ToNV12Row_LSX(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width);
void YUY2ToNV12Row_Any_LSX(const uint8_t* src_yuy2,
                           int src_stride_yuy2,
                           uint8_t* dst_y,
                           int dst_stride_y,
                           uint8_t* dst_uv,
                           int width);
#endif  // defined(LYE_ENABLE_LSX)

// --- LoongArch 256-bit LASX kernels (kernels_lasx.cc) ---
#if defined(LYE_ENABLE_LASX)
void YUY2ToRGB24Row_LASX(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void YUY2ToRGB24Row_Any_LASX(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void UYVYToRGB24Row_LASX(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void UYVYToRGB24Row_Any_LASX(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void I400ToRGB24Row_LASX(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width);
void I400ToRGB24Row_Any_LASX(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void J400ToRGB24Row_LASX(const uint8_t* src_y, uint8_t* dst_rgb24, int width);
void J400ToRGB24Row_Any_LASX(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);
void RGBToYRow_LASX(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width);
void RGBToYRow_Any_LASX(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToNV12UVRow_LASX(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToNV12UVRow_Any_LASX(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGBToUVRow_LASX(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width);
void RGBToUVRow_Any_LASX(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void UYVYToYRow_LASX(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_LASX(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void YUY2ToYRow_LASX(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void YUY2ToYRow_Any_LASX(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void I400ToJ400Row_LASX(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void I400ToJ400Row_Any_LASX(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void UYVYToJ400Row_LASX(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void UYVYToJ400Row_Any_LASX(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void YUY2ToJ400Row_LASX(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width);
void YUY2ToJ400Row_Any_LASX(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void J400ToI400Row_LASX(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void J400ToI400Row_Any_LASX(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void UYVYToI400MatrixRow_LASX(const uint8_t* src_uyvy,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void UYVYToI400MatrixRow_Any_LASX(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_LASX(const uint8_t* src_yuy2,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width);
void YUY2ToI400MatrixRow_Any_LASX(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToNVUVRow_LASX(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNVUVRow_Any_LASX(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);
void UYVYToNV12Row_LASX(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void UYVYToNV12Row_Any_LASX(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNVUVRow_LASX(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNVUVRow_Any_LASX(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNV12Row_LASX(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width);
void YUY2ToNV12Row_Any_LASX(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
#endif  // defined(LYE_ENABLE_LASX)

// --- WebAssembly SIMD128 kernels (kernels_wasm.cc) ---
#if defined(LYE_ENABLE_WASMSIMD)
void YUY2ToRGB24Row_WASMSIMD(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void YUY2ToRGB24Row_Any_WASMSIMD(
    const uint8_t* src_yuy2,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width);
void UYVYToRGB24Row_WASMSIMD(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void UYVYToRGB24Row_Any_WASMSIMD(
    const uint8_t* src_uyvy,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width);
void I400ToRGB24Row_WASMSIMD(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width);
void I400ToRGB24Row_Any_WASMSIMD(
    const uint8_t* src_y,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width);
void J400ToRGB24Row_WASMSIMD(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width);
void J400ToRGB24Row_Any_WASMSIMD(const uint8_t* src_y,
                                 uint8_t* dst_rgb24,
                                 int width);
void RGBToYRow_WASMSIMD(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width);
void RGBToYRow_Any_WASMSIMD(const uint8_t* src_rgb,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void RGBToNV12UVRow_WASMSIMD(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void RGBToNV12UVRow_Any_WASMSIMD(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void RGBToUVRow_WASMSIMD(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width);
void RGBToUVRow_Any_WASMSIMD(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_u,
                             uint8_t* dst_v,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width);
void UYVYToYRow_WASMSIMD(const uint8_t* src_uyvy, uint8_t* dst_y, int width);
void UYVYToYRow_Any_WASMSIMD(const uint8_t* src_uyvy,
                             uint8_t* dst_y,
                             int width);
void YUY2ToYRow_WASMSIMD(const uint8_t* src_yuy2, uint8_t* dst_y, int width);
void YUY2ToYRow_Any_WASMSIMD(const uint8_t* src_yuy2,
                             uint8_t* dst_y,
                             int width);
void I400ToJ400Row_WASMSIMD(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void I400ToJ400Row_Any_WASMSIMD(const uint8_t* src_y,
                                uint8_t* dst_y,
                                const struct libyuv::YuvConstants* yuvconstants,
                                int width);
void UYVYToJ400Row_WASMSIMD(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void UYVYToJ400Row_Any_WASMSIMD(const uint8_t* src_uyvy,
                                uint8_t* dst_y,
                                const struct libyuv::YuvConstants* yuvconstants,
                                int width);
void YUY2ToJ400Row_WASMSIMD(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width);
void YUY2ToJ400Row_Any_WASMSIMD(const uint8_t* src_yuy2,
                                uint8_t* dst_y,
                                const struct libyuv::YuvConstants* yuvconstants,
                                int width);
void J400ToI400Row_WASMSIMD(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width);
void J400ToI400Row_Any_WASMSIMD(
    const uint8_t* src_y,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToI400MatrixRow_WASMSIMD(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToI400MatrixRow_Any_WASMSIMD(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_WASMSIMD(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void YUY2ToI400MatrixRow_Any_WASMSIMD(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width);
void UYVYToNVUVRow_WASMSIMD(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width);
void UYVYToNVUVRow_Any_WASMSIMD(const uint8_t* src_uyvy,
                                int src_stride_uyvy,
                                uint8_t* dst_uv,
                                int width);
void UYVYToNV12Row_WASMSIMD(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
void UYVYToNV12Row_Any_WASMSIMD(const uint8_t* src_uyvy,
                                int src_stride_uyvy,
                                uint8_t* dst_y,
                                int dst_stride_y,
                                uint8_t* dst_uv,
                                int width);
void YUY2ToNVUVRow_WASMSIMD(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNVUVRow_Any_WASMSIMD(const uint8_t* src_yuy2,
                                int src_stride_yuy2,
                                uint8_t* dst_uv,
                                int width);
void YUY2ToNV12Row_WASMSIMD(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width);
void YUY2ToNV12Row_Any_WASMSIMD(const uint8_t* src_yuy2,
                                int src_stride_yuy2,
                                uint8_t* dst_y,
                                int dst_stride_y,
                                uint8_t* dst_uv,
                                int width);
#endif  // defined(LYE_ENABLE_WASMSIMD)

}  // namespace internal
}  // namespace libyuv_ext

#endif  // LIBYUV_EXT_SRC_KERNELS_H_
