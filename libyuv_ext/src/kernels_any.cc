#include "kernels.h"

#include <stddef.h>
#include <stdint.h>

#include <cstring>

// Unified fixed-width SIMD tail-pixel (_Any_) wrapper generator, modeled after
// upstream libyuv/source/row_any.cc. All boundary math (packed 4:2:2 odd
// widths, 2x2 odd-column pixel replication, signed-overflow-safe stride
// offsets, and MSan-clean zero-initialized scratch buffers) lives in one place.

namespace libyuv_ext {
namespace internal {

#define LYE_SS(width, shift) (((width) + (1 << (shift)) - 1) >> (shift))

#if defined(__has_feature)
#if __has_feature(memory_sanitizer)
#define LYE_ANY_MSAN 1
#endif
#endif
#if defined(LIBYUV_MSAN) || defined(LYE_ANY_MSAN)
#define LYE_MSAN_MEMSET(ptr, val, bytes) std::memset((ptr), (val), (bytes))
#else
#define LYE_MSAN_MEMSET(ptr, val, bytes) ((void)0)
#endif

// 1-in-1-out without color constants (J400ToRGB24, UYVYToY, YUY2ToY).
#define LYE_ANY11(NAMEANY, ANY_SIMD, SS_SRC, SBPP, DBPP, MASK)                 \
  void NAMEANY(const uint8_t* src, uint8_t* dst, int width) {                  \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcBufBytes =                                            \
        static_cast<size_t>(kStep >> (SS_SRC)) * static_cast<size_t>(SBPP);    \
    constexpr size_t kDstBufBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(DBPP);                \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, dst, aligned);                                             \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[kSrcBufBytes];                              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst[kDstBufBytes];                              \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst, 0, sizeof(tail_dst));                          \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned >> (SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(LYE_SS(rem, SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      std::memcpy(tail_src, src + aligned_src_off, tail_src_bytes);            \
      ANY_SIMD(tail_src, tail_dst, kStep);                                     \
      std::memcpy(dst + static_cast<size_t>(aligned) *                         \
                            static_cast<size_t>(DBPP),                         \
                  tail_dst,                                                    \
                  static_cast<size_t>(rem) * static_cast<size_t>(DBPP));       \
    }                                                                          \
  }

// 1-in-1-out with YuvConstants* or ArgbConstants*.
#define LYE_ANY11C(NAMEANY, ANY_SIMD, CONST_TYPE, SS_SRC, SBPP, DBPP, MASK)    \
  void NAMEANY(const uint8_t* src, uint8_t* dst, const CONST_TYPE* constants,  \
               int width) {                                                    \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcBufBytes =                                            \
        static_cast<size_t>(kStep >> (SS_SRC)) * static_cast<size_t>(SBPP);    \
    constexpr size_t kDstBufBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(DBPP);                \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, dst, constants, aligned);                                  \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[kSrcBufBytes];                              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst[kDstBufBytes];                              \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst, 0, sizeof(tail_dst));                          \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned >> (SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(LYE_SS(rem, SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      std::memcpy(tail_src, src + aligned_src_off, tail_src_bytes);            \
      ANY_SIMD(tail_src, tail_dst, constants, kStep);                          \
      std::memcpy(dst + static_cast<size_t>(aligned) *                         \
                            static_cast<size_t>(DBPP),                         \
                  tail_dst,                                                    \
                  static_cast<size_t>(rem) * static_cast<size_t>(DBPP));       \
    }                                                                          \
  }

// 2-row-in-1-out without color constants (UYVYToNVUV).
#define LYE_ANY21(NAMEANY, ANY_SIMD, SS_SRC, SBPP, SS_DST, DBPP, MASK)         \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst, int width) {  \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep >> (SS_SRC)) * static_cast<size_t>(SBPP);    \
    constexpr size_t kDstBufBytes =                                            \
        static_cast<size_t>(kStep >> (SS_DST)) * static_cast<size_t>(DBPP);    \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst, aligned);                                 \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];                           \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst[kDstBufBytes];                              \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst, 0, sizeof(tail_dst));                          \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned >> (SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(LYE_SS(rem, SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_dst, kStep);  \
      const size_t aligned_dst_off =                                           \
          static_cast<size_t>(aligned >> (SS_DST)) *                           \
          static_cast<size_t>(DBPP);                                           \
      const size_t tail_dst_bytes =                                            \
          static_cast<size_t>(LYE_SS(rem, SS_DST)) *                           \
          static_cast<size_t>(DBPP);                                           \
      std::memcpy(dst + aligned_dst_off, tail_dst, tail_dst_bytes);            \
    }                                                                          \
  }

// 2-row-in-1-out with ArgbConstants* and odd-column pixel replication
// (RGBToNV12UV).
#define LYE_ANY21C(NAMEANY, ANY_SIMD, CONST_TYPE, SBPP, DBPP, MASK)            \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst,               \
               const CONST_TYPE* constants, int width) {                       \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(SBPP);                \
    constexpr size_t kDstBufBytes =                                            \
        static_cast<size_t>(kStep >> 1) * static_cast<size_t>(DBPP);           \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst, constants, aligned);                      \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];                           \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst[kDstBufBytes];                              \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst, 0, sizeof(tail_dst));                          \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(rem) * static_cast<size_t>(SBPP);                \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src[0] + tail_src_bytes,                              \
                    tail_src[0] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
        std::memcpy(tail_src[1] + tail_src_bytes,                              \
                    tail_src[1] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
      }                                                                        \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_dst,          \
               constants, kStep);                                              \
      const size_t aligned_dst_off =                                           \
          static_cast<size_t>(aligned >> 1) * static_cast<size_t>(DBPP);       \
      const size_t tail_dst_bytes =                                            \
          static_cast<size_t>((rem + 1) >> 1) * static_cast<size_t>(DBPP);     \
      std::memcpy(dst + aligned_dst_off, tail_dst, tail_dst_bytes);            \
    }                                                                          \
  }

// 2-row-in-2-out with ArgbConstants* and odd-column pixel replication
// (RGBToUV).
#define LYE_ANY22C(NAMEANY, ANY_SIMD, CONST_TYPE, SBPP, DBPP, MASK)            \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_u,             \
               uint8_t* dst_v, const CONST_TYPE* constants, int width) {       \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(SBPP);                \
    constexpr size_t kDstBufBytes =                                            \
        static_cast<size_t>(kStep >> 1) * static_cast<size_t>(DBPP);           \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst_u, dst_v, constants, aligned);             \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];                           \
      alignas(LYE_STACK_ALIGN) uint8_t tail_u[kDstBufBytes];                                \
      alignas(LYE_STACK_ALIGN) uint8_t tail_v[kDstBufBytes];                                \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_u, 0, sizeof(tail_u));                              \
      LYE_MSAN_MEMSET(tail_v, 0, sizeof(tail_v));                              \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(rem) * static_cast<size_t>(SBPP);                \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src[0] + tail_src_bytes,                              \
                    tail_src[0] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
        std::memcpy(tail_src[1] + tail_src_bytes,                              \
                    tail_src[1] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
      }                                                                        \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_u, tail_v,    \
               constants, kStep);                                              \
      const size_t aligned_dst_off =                                           \
          static_cast<size_t>(aligned >> 1) * static_cast<size_t>(DBPP);       \
      const size_t tail_dst_bytes =                                            \
          static_cast<size_t>((rem + 1) >> 1) * static_cast<size_t>(DBPP);     \
      std::memcpy(dst_u + aligned_dst_off, tail_u, tail_dst_bytes);            \
      std::memcpy(dst_v + aligned_dst_off, tail_v, tail_dst_bytes);            \
    }                                                                          \
  }

// 2-row-in-3-out single-pass fused kernel (UYVYToNV12).
#define LYE_ANY23(NAMEANY, ANY_SIMD, SS_SRC, SBPP, MASK)                       \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_y,             \
               int dst_stride_y, uint8_t* dst_uv, int width) {                 \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep >> (SS_SRC)) * static_cast<size_t>(SBPP);    \
    constexpr size_t kYRowBytes = static_cast<size_t>(kStep);                  \
    constexpr size_t kUvBufBytes = static_cast<size_t>(kStep >> 1) * 2u;       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst_y, dst_stride_y, dst_uv, aligned);         \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];                           \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_y[2][kYRowBytes];                           \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_uv[kUvBufBytes];                            \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst_y, 0, sizeof(tail_dst_y));                      \
      LYE_MSAN_MEMSET(tail_dst_uv, 0, sizeof(tail_dst_uv));                    \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned >> (SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(LYE_SS(rem, SS_SRC)) *                           \
          static_cast<size_t>(SBPP);                                           \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_dst_y[0],     \
               static_cast<int>(kYRowBytes), tail_dst_uv, kStep);              \
      std::memcpy(dst_y + aligned, tail_dst_y[0], static_cast<size_t>(rem));   \
      std::memcpy(dst_y + static_cast<ptrdiff_t>(dst_stride_y) + aligned,      \
                  tail_dst_y[1], static_cast<size_t>(rem));                    \
      const size_t aligned_uv_off = static_cast<size_t>(aligned >> 1) * 2u;    \
      const size_t tail_uv_bytes = static_cast<size_t>((rem + 1) >> 1) * 2u;   \
      std::memcpy(dst_uv + aligned_uv_off, tail_dst_uv, tail_uv_bytes);        \
    }                                                                          \
  }

// 2-row-in-4-out single-pass fused kernel with ArgbConstants* and odd-column
// pixel replication (RGB24ToI420).
#define LYE_ANY24C(NAMEANY, ANY_SIMD, CONST_TYPE, SBPP, MASK)                  \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_y,             \
               int dst_stride_y, uint8_t* dst_u, uint8_t* dst_v,               \
               const CONST_TYPE* constants, int width) {                       \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(SBPP);                \
    constexpr size_t kYRowBytes = static_cast<size_t>(kStep);                  \
    constexpr size_t kPlaneBufBytes = static_cast<size_t>(kStep >> 1);         \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst_y, dst_stride_y, dst_u, dst_v, constants,  \
               aligned);                                                       \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_y[2][kYRowBytes];              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_u[kPlaneBufBytes];             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_v[kPlaneBufBytes];             \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst_y, 0, sizeof(tail_dst_y));                      \
      LYE_MSAN_MEMSET(tail_dst_u, 0, sizeof(tail_dst_u));                      \
      LYE_MSAN_MEMSET(tail_dst_v, 0, sizeof(tail_dst_v));                      \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(rem) * static_cast<size_t>(SBPP);                \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src[0] + tail_src_bytes,                              \
                    tail_src[0] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
        std::memcpy(tail_src[1] + tail_src_bytes,                              \
                    tail_src[1] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
      }                                                                        \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_dst_y[0],     \
               static_cast<int>(kYRowBytes), tail_dst_u, tail_dst_v,           \
               constants, kStep);                                              \
      std::memcpy(dst_y + aligned, tail_dst_y[0], static_cast<size_t>(rem));   \
      std::memcpy(dst_y + static_cast<ptrdiff_t>(dst_stride_y) + aligned,      \
                  tail_dst_y[1], static_cast<size_t>(rem));                    \
      const size_t aligned_uv_off = static_cast<size_t>(aligned >> 1);         \
      const size_t tail_uv_bytes = static_cast<size_t>((rem + 1) >> 1);        \
      std::memcpy(dst_u + aligned_uv_off, tail_dst_u, tail_uv_bytes);          \
      std::memcpy(dst_v + aligned_uv_off, tail_dst_v, tail_uv_bytes);          \
    }                                                                          \
  }

// 1-row-in-1-out single-pass fused RGB24/RAW -> packed 4:2:2 (YUY2 or UYVY).
// On odd widths, replicates the trailing pixel for exact UV averaging and
// zeroes the trailing Y1 byte (offset +2 for YUY2, +3 for UYVY) to stay
// bit-exact with upstream libyuv::I422ToYUY2 / I422ToUYVY.
#define LYE_ANY_RGB24_TO_422(NAMEANY, ANY_SIMD, ODD_ZERO_OFFSET, MASK)         \
  void NAMEANY(const uint8_t* src, uint8_t* dst,                               \
               const struct libyuv::ArgbConstants* constants, int width) {     \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcBufBytes = static_cast<size_t>(kStep) * 3u;           \
    constexpr size_t kDstBufBytes = static_cast<size_t>(kStep) * 2u;           \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, dst, constants, aligned);                                  \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[kSrcBufBytes];                 \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst[kDstBufBytes];                 \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst, 0, sizeof(tail_dst));                          \
      const size_t aligned_src_off = static_cast<size_t>(aligned) * 3u;        \
      const size_t tail_src_bytes = static_cast<size_t>(rem) * 3u;             \
      std::memcpy(tail_src, src + aligned_src_off, tail_src_bytes);            \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src + tail_src_bytes, tail_src + tail_src_bytes - 3u, \
                    3u);                                                       \
      }                                                                        \
      ANY_SIMD(tail_src, tail_dst, constants, kStep);                          \
      if ((rem & 1) != 0) {                                                    \
        tail_dst[(static_cast<size_t>(rem) >> 1) * 4u + (ODD_ZERO_OFFSET)] =   \
            0;                                                                 \
      }                                                                        \
      const size_t aligned_dst_off = static_cast<size_t>(aligned) * 2u;        \
      const size_t tail_dst_bytes =                                            \
          static_cast<size_t>((rem + 1) >> 1) * 4u;                            \
      std::memcpy(dst + aligned_dst_off, tail_dst, tail_dst_bytes);            \
    }                                                                          \
  }

// 2-row-in-3-out single-pass fused kernel with ArgbConstants* and odd-column
// pixel replication (RGB24ToNV12 / RGB24ToNV21).
#define LYE_ANY23C(NAMEANY, ANY_SIMD, CONST_TYPE, SBPP, MASK)                  \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_y,             \
               int dst_stride_y, uint8_t* dst_uv, const CONST_TYPE* constants, \
               int width) {                                                    \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(SBPP);                \
    constexpr size_t kYRowBytes = static_cast<size_t>(kStep);                  \
    constexpr size_t kUvBufBytes = static_cast<size_t>(kStep >> 1) * 2u;       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst_y, dst_stride_y, dst_uv, constants,        \
               aligned);                                                       \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_y[2][kYRowBytes];              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_uv[kUvBufBytes];               \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst_y, 0, sizeof(tail_dst_y));                      \
      LYE_MSAN_MEMSET(tail_dst_uv, 0, sizeof(tail_dst_uv));                    \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(rem) * static_cast<size_t>(SBPP);                \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src[0] + tail_src_bytes,                              \
                    tail_src[0] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
        std::memcpy(tail_src[1] + tail_src_bytes,                              \
                    tail_src[1] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
      }                                                                        \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_dst_y[0],     \
               static_cast<int>(kYRowBytes), tail_dst_uv, constants, kStep);   \
      std::memcpy(dst_y + aligned, tail_dst_y[0], static_cast<size_t>(rem));   \
      std::memcpy(dst_y + static_cast<ptrdiff_t>(dst_stride_y) + aligned,      \
                  tail_dst_y[1], static_cast<size_t>(rem));                    \
      const size_t aligned_uv_off = static_cast<size_t>(aligned >> 1) * 2u;    \
      const size_t tail_uv_bytes = static_cast<size_t>((rem + 1) >> 1) * 2u;   \
      std::memcpy(dst_uv + aligned_uv_off, tail_dst_uv, tail_uv_bytes);        \
    }                                                                          \
  }

// 2-row-in-4-out single-pass fused kernel with ArgbConstants* and odd-column
// pixel replication (RGB24ToI420).
#define LYE_ANY24C(NAMEANY, ANY_SIMD, CONST_TYPE, SBPP, MASK)                  \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_y,             \
               int dst_stride_y, uint8_t* dst_u, uint8_t* dst_v,               \
               const CONST_TYPE* constants, int width) {                       \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcRowBytes =                                            \
        static_cast<size_t>(kStep) * static_cast<size_t>(SBPP);                \
    constexpr size_t kYRowBytes = static_cast<size_t>(kStep);                  \
    constexpr size_t kPlaneBufBytes = static_cast<size_t>(kStep >> 1);         \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, src_stride, dst_y, dst_stride_y, dst_u, dst_v, constants,  \
               aligned);                                                       \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[2][kSrcRowBytes];              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_y[2][kYRowBytes];              \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_u[kPlaneBufBytes];             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst_v[kPlaneBufBytes];             \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst_y, 0, sizeof(tail_dst_y));                      \
      LYE_MSAN_MEMSET(tail_dst_u, 0, sizeof(tail_dst_u));                      \
      LYE_MSAN_MEMSET(tail_dst_v, 0, sizeof(tail_dst_v));                      \
      const size_t aligned_src_off =                                           \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t tail_src_bytes =                                            \
          static_cast<size_t>(rem) * static_cast<size_t>(SBPP);                \
      std::memcpy(tail_src[0], src + aligned_src_off, tail_src_bytes);         \
      std::memcpy(tail_src[1],                                                 \
                  src + static_cast<ptrdiff_t>(src_stride) + aligned_src_off,  \
                  tail_src_bytes);                                             \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src[0] + tail_src_bytes,                              \
                    tail_src[0] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
        std::memcpy(tail_src[1] + tail_src_bytes,                              \
                    tail_src[1] + tail_src_bytes - static_cast<size_t>(SBPP),  \
                    static_cast<size_t>(SBPP));                                \
      }                                                                        \
      ANY_SIMD(tail_src[0], static_cast<int>(kSrcRowBytes), tail_dst_y[0],     \
               static_cast<int>(kYRowBytes), tail_dst_u, tail_dst_v,           \
               constants, kStep);                                              \
      std::memcpy(dst_y + aligned, tail_dst_y[0], static_cast<size_t>(rem));   \
      std::memcpy(dst_y + static_cast<ptrdiff_t>(dst_stride_y) + aligned,      \
                  tail_dst_y[1], static_cast<size_t>(rem));                    \
      const size_t aligned_uv_off = static_cast<size_t>(aligned >> 1);         \
      const size_t tail_uv_bytes = static_cast<size_t>((rem + 1) >> 1);        \
      std::memcpy(dst_u + aligned_uv_off, tail_dst_u, tail_uv_bytes);          \
      std::memcpy(dst_v + aligned_uv_off, tail_dst_v, tail_uv_bytes);          \
    }                                                                          \
  }

// 1-row-in-1-out single-pass fused RGB24/RAW -> packed 4:2:2 (YUY2 or UYVY).
// On odd widths, replicates the trailing pixel for exact UV averaging and
// zeroes the trailing Y1 byte (offset +2 for YUY2, +3 for UYVY) to stay
// bit-exact with upstream libyuv::I422ToYUY2 / I422ToUYVY.
#define LYE_ANY_RGB24_TO_422(NAMEANY, ANY_SIMD, ODD_ZERO_OFFSET, MASK)         \
  void NAMEANY(const uint8_t* src, uint8_t* dst,                               \
               const struct libyuv::ArgbConstants* constants, int width) {     \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    constexpr int kStep = (MASK) + 1;                                          \
    constexpr size_t kSrcBufBytes = static_cast<size_t>(kStep) * 3u;           \
    constexpr size_t kDstBufBytes = static_cast<size_t>(kStep) * 2u;           \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      ANY_SIMD(src, dst, constants, aligned);                                  \
    }                                                                          \
    if (rem > 0) {                                                             \
      alignas(LYE_STACK_ALIGN) uint8_t tail_src[kSrcBufBytes];                 \
      alignas(LYE_STACK_ALIGN) uint8_t tail_dst[kDstBufBytes];                 \
      LYE_MSAN_MEMSET(tail_src, 0, sizeof(tail_src));                          \
      LYE_MSAN_MEMSET(tail_dst, 0, sizeof(tail_dst));                          \
      const size_t aligned_src_off = static_cast<size_t>(aligned) * 3u;        \
      const size_t tail_src_bytes = static_cast<size_t>(rem) * 3u;             \
      std::memcpy(tail_src, src + aligned_src_off, tail_src_bytes);            \
      if ((rem & 1) != 0) {                                                    \
        std::memcpy(tail_src + tail_src_bytes, tail_src + tail_src_bytes - 3u, \
                    3u);                                                       \
      }                                                                        \
      ANY_SIMD(tail_src, tail_dst, constants, kStep);                          \
      if ((rem & 1) != 0) {                                                    \
        tail_dst[(static_cast<size_t>(rem) >> 1) * 4u + (ODD_ZERO_OFFSET)] =   \
            0;                                                                 \
      }                                                                        \
      const size_t aligned_dst_off = static_cast<size_t>(aligned) * 2u;        \
      const size_t tail_dst_bytes =                                            \
          static_cast<size_t>((rem + 1) >> 1) * 4u;                            \
      std::memcpy(dst + aligned_dst_off, tail_dst, tail_dst_bytes);            \
    }                                                                          \
  }

// --- ARM32 / ARM64 NEON ---
#if defined(LYE_ENABLE_NEON)
LYE_ANY11C(YUY2ToRGB24Row_Any_NEON,
           YUY2ToRGB24Row_NEON,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           7)
LYE_ANY11C(UYVYToRGB24Row_Any_NEON,
           UYVYToRGB24Row_NEON,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           7)
LYE_ANY11C(I400ToRGB24Row_Any_NEON,
           I400ToRGB24Row_NEON,
           struct libyuv::YuvConstants,
           0,
           1,
           3,
           7)
#if defined(__aarch64__)
LYE_ANY11(J400ToRGB24Row_Any_NEON, J400ToRGB24Row_NEON, 0, 1, 3, 15)
LYE_ANY11C(RGBToYRow_Any_NEON,
           RGBToYRow_NEON,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           15)
#else
LYE_ANY11(J400ToRGB24Row_Any_NEON, J400ToRGB24Row_NEON, 0, 1, 3, 7)
LYE_ANY11C(RGBToYRow_Any_NEON,
           RGBToYRow_NEON,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           7)
#endif
LYE_ANY21C(RGBToNV12UVRow_Any_NEON,
           RGBToNV12UVRow_NEON,
           struct libyuv::ArgbConstants,
           3,
           2,
           15)
LYE_ANY22C(RGBToUVRow_Any_NEON,
           RGBToUVRow_NEON,
           struct libyuv::ArgbConstants,
           3,
           1,
           15)
LYE_ANY11(UYVYToYRow_Any_NEON, UYVYToYRow_NEON, 1, 4, 1, 15)
LYE_ANY11(YUY2ToYRow_Any_NEON, YUY2ToYRow_NEON, 1, 4, 1, 15)
LYE_ANY21(UYVYToNVUVRow_Any_NEON, UYVYToNVUVRow_NEON, 1, 4, 1, 2, 15)
LYE_ANY23(UYVYToNV12Row_Any_NEON, UYVYToNV12Row_NEON, 1, 4, 15)
LYE_ANY21(YUY2ToNVUVRow_Any_NEON, YUY2ToNVUVRow_NEON, 1, 4, 1, 2, 15)
LYE_ANY23(YUY2ToNV12Row_Any_NEON, YUY2ToNV12Row_NEON, 1, 4, 15)
#if defined(LYE_ENABLE_RGB24_FUSED_NEON64)
LYE_ANY23C(RGB24ToNV12Row_Any_NEON,
           RGB24ToNV12Row_NEON,
           struct libyuv::ArgbConstants,
           3,
           15)
LYE_ANY24C(RGB24ToI420Row_Any_NEON,
           RGB24ToI420Row_NEON,
           struct libyuv::ArgbConstants,
           3,
           15)
LYE_ANY_RGB24_TO_422(RGB24ToYUY2Row_Any_NEON, RGB24ToYUY2Row_NEON, 2u, 15)
LYE_ANY_RGB24_TO_422(RGB24ToUYVYRow_Any_NEON, RGB24ToUYVYRow_NEON, 3u, 15)
#endif
#endif  // defined(LYE_ENABLE_NEON)

// --- ARM64 NEON DotProd ---
#if defined(LYE_ENABLE_NEON_DOTPROD)
LYE_ANY11C(RGBToYRow_Any_NEON_DotProd,
           RGBToYRow_NEON_DotProd,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           15)
LYE_ANY21C(RGBToNV12UVRow_Any_NEON_DotProd,
           RGBToNV12UVRow_NEON_DotProd,
           struct libyuv::ArgbConstants,
           3,
           2,
           15)
LYE_ANY22C(RGBToUVRow_Any_NEON_DotProd,
           RGBToUVRow_NEON_DotProd,
           struct libyuv::ArgbConstants,
           3,
           1,
           15)
#endif  // defined(LYE_ENABLE_NEON_DOTPROD)

// --- ARM64 NEON I8MM ---
#if defined(LYE_ENABLE_NEON_I8MM)
LYE_ANY21C(RGBToNV12UVRow_Any_NEON_I8MM,
           RGBToNV12UVRow_NEON_I8MM,
           struct libyuv::ArgbConstants,
           3,
           2,
           15)
LYE_ANY22C(RGBToUVRow_Any_NEON_I8MM,
           RGBToUVRow_NEON_I8MM,
           struct libyuv::ArgbConstants,
           3,
           1,
           15)
#endif  // defined(LYE_ENABLE_NEON_I8MM)

// --- x86 / x86_64 SSSE3 & AVX2 (shared by kernels_x86.cc and kernels_win.cc)
#if defined(LYE_ENABLE_X86)
LYE_ANY11C(YUY2ToRGB24Row_Any_SSSE3,
           YUY2ToRGB24Row_SSSE3,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           7)
LYE_ANY11C(UYVYToRGB24Row_Any_SSSE3,
           UYVYToRGB24Row_SSSE3,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           7)
LYE_ANY11C(I400ToRGB24Row_Any_SSSE3,
           I400ToRGB24Row_SSSE3,
           struct libyuv::YuvConstants,
           0,
           1,
           3,
           15)
LYE_ANY11(J400ToRGB24Row_Any_SSSE3, J400ToRGB24Row_SSSE3, 0, 1, 3, 15)
LYE_ANY11C(RGBToYRow_Any_SSSE3,
           RGBToYRow_SSSE3,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           15)
LYE_ANY21C(RGBToNV12UVRow_Any_SSSE3,
           RGBToNV12UVRow_SSSE3,
           struct libyuv::ArgbConstants,
           3,
           2,
           7)
LYE_ANY22C(RGBToUVRow_Any_SSSE3,
           RGBToUVRow_SSSE3,
           struct libyuv::ArgbConstants,
           3,
           1,
           7)
LYE_ANY11(UYVYToYRow_Any_SSSE3, UYVYToYRow_SSSE3, 1, 4, 1, 15)
LYE_ANY11(YUY2ToYRow_Any_SSSE3, YUY2ToYRow_SSSE3, 1, 4, 1, 15)
LYE_ANY21(UYVYToNVUVRow_Any_SSSE3, UYVYToNVUVRow_SSSE3, 1, 4, 1, 2, 15)
LYE_ANY23(UYVYToNV12Row_Any_SSSE3, UYVYToNV12Row_SSSE3, 1, 4, 15)
LYE_ANY21(YUY2ToNVUVRow_Any_SSSE3, YUY2ToNVUVRow_SSSE3, 1, 4, 1, 2, 15)
LYE_ANY23(YUY2ToNV12Row_Any_SSSE3, YUY2ToNV12Row_SSSE3, 1, 4, 15)

// Step-down _Any_ delegates: process the wide-SIMD aligned bulk, then hand
// the remainder directly to a narrower same-family _Any_ wrapper (e.g., 32-px
// AVX2 -> 16-px SSSE3). Avoids scratch-buffer copies and store-forwarding
// stalls whenever rem >= narrower step (e.g. width = 112 -> 96 AVX2 + 16 SSSE3)
// and cuts scratch size in half for unaligned remainders.
#define LYE_ANY11_DELEGATE(NAMEANY, WIDE_SIMD, NARROW_ANY, SS_SRC, SBPP, DBPP, \
                           MASK)                                               \
  void NAMEANY(const uint8_t* src, uint8_t* dst, int width) {                  \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      WIDE_SIMD(src, dst, aligned);                                            \
    }                                                                          \
    if (rem > 0) {                                                             \
      const size_t src_off =                                                   \
          static_cast<size_t>(aligned >> (SS_SRC)) * static_cast<size_t>(SBPP); \
      const size_t dst_off =                                                   \
          static_cast<size_t>(aligned) * static_cast<size_t>(DBPP);            \
      NARROW_ANY(src + src_off, dst + dst_off, rem);                           \
    }                                                                          \
  }

#define LYE_ANY11C_DELEGATE(NAMEANY, WIDE_SIMD, NARROW_ANY, CONST_TYPE,        \
                            SS_SRC, SBPP, DBPP, MASK)                          \
  void NAMEANY(const uint8_t* src, uint8_t* dst, const CONST_TYPE* constants,  \
               int width) {                                                    \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      WIDE_SIMD(src, dst, constants, aligned);                                 \
    }                                                                          \
    if (rem > 0) {                                                             \
      const size_t src_off =                                                   \
          static_cast<size_t>(aligned >> (SS_SRC)) * static_cast<size_t>(SBPP); \
      const size_t dst_off =                                                   \
          static_cast<size_t>(aligned) * static_cast<size_t>(DBPP);            \
      NARROW_ANY(src + src_off, dst + dst_off, constants, rem);                \
    }                                                                          \
  }

#define LYE_ANY21_DELEGATE(NAMEANY, WIDE_SIMD, NARROW_ANY, SS_SRC, SBPP,       \
                           SS_DST, DBPP, MASK)                                 \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst, int width) {  \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      WIDE_SIMD(src, src_stride, dst, aligned);                                \
    }                                                                          \
    if (rem > 0) {                                                             \
      const size_t src_off =                                                   \
          static_cast<size_t>(aligned >> (SS_SRC)) * static_cast<size_t>(SBPP); \
      const size_t dst_off =                                                   \
          static_cast<size_t>(aligned >> (SS_DST)) * static_cast<size_t>(DBPP); \
      NARROW_ANY(src + src_off, src_stride, dst + dst_off, rem);               \
    }                                                                          \
  }

#define LYE_ANY21C_DELEGATE(NAMEANY, WIDE_SIMD, NARROW_ANY, CONST_TYPE, SBPP,  \
                            DBPP, MASK)                                        \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst,               \
               const CONST_TYPE* constants, int width) {                       \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      WIDE_SIMD(src, src_stride, dst, constants, aligned);                     \
    }                                                                          \
    if (rem > 0) {                                                             \
      const size_t src_off =                                                   \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t dst_off =                                                   \
          static_cast<size_t>(aligned >> 1) * static_cast<size_t>(DBPP);       \
      NARROW_ANY(src + src_off, src_stride, dst + dst_off, constants, rem);    \
    }                                                                          \
  }

#define LYE_ANY22C_DELEGATE(NAMEANY, WIDE_SIMD, NARROW_ANY, CONST_TYPE, SBPP,  \
                            DBPP, MASK)                                        \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_u,             \
               uint8_t* dst_v, const CONST_TYPE* constants, int width) {       \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      WIDE_SIMD(src, src_stride, dst_u, dst_v, constants, aligned);            \
    }                                                                          \
    if (rem > 0) {                                                             \
      const size_t src_off =                                                   \
          static_cast<size_t>(aligned) * static_cast<size_t>(SBPP);            \
      const size_t dst_off =                                                   \
          static_cast<size_t>(aligned >> 1) * static_cast<size_t>(DBPP);       \
      NARROW_ANY(src + src_off, src_stride, dst_u + dst_off, dst_v + dst_off,  \
                 constants, rem);                                              \
    }                                                                          \
  }

#define LYE_ANY23_DELEGATE(NAMEANY, WIDE_SIMD, NARROW_ANY, SS_SRC, SBPP, MASK) \
  void NAMEANY(const uint8_t* src, int src_stride, uint8_t* dst_y,             \
               int dst_stride_y, uint8_t* dst_uv, int width) {                 \
    static_assert(((MASK) & ((MASK) + 1)) == 0, "MASK must be 2^k - 1");       \
    const int rem = width & (MASK);                                            \
    const int aligned = width & ~(MASK);                                       \
    if (aligned > 0) {                                                         \
      WIDE_SIMD(src, src_stride, dst_y, dst_stride_y, dst_uv, aligned);        \
    }                                                                          \
    if (rem > 0) {                                                             \
      const size_t src_off =                                                   \
          static_cast<size_t>(aligned >> (SS_SRC)) * static_cast<size_t>(SBPP); \
      const size_t uv_off = static_cast<size_t>(aligned >> 1) * 2u;            \
      NARROW_ANY(src + src_off, src_stride, dst_y + aligned, dst_stride_y,     \
                 dst_uv + uv_off, rem);                                        \
    }                                                                          \
  }

LYE_ANY11C_DELEGATE(YUY2ToRGB24Row_Any_AVX2,
                    YUY2ToRGB24Row_AVX2,
                    YUY2ToRGB24Row_Any_SSSE3,
                    struct libyuv::YuvConstants,
                    1,
                    4,
                    3,
                    15)
LYE_ANY11C_DELEGATE(UYVYToRGB24Row_Any_AVX2,
                    UYVYToRGB24Row_AVX2,
                    UYVYToRGB24Row_Any_SSSE3,
                    struct libyuv::YuvConstants,
                    1,
                    4,
                    3,
                    15)
LYE_ANY11C(I400ToRGB24Row_Any_AVX2,
           I400ToRGB24Row_AVX2,
           struct libyuv::YuvConstants,
           0,
           1,
           3,
           15)
LYE_ANY11_DELEGATE(J400ToRGB24Row_Any_AVX2,
                   J400ToRGB24Row_AVX2,
                   J400ToRGB24Row_Any_SSSE3,
                   0,
                   1,
                   3,
                   31)
LYE_ANY11C_DELEGATE(RGBToYRow_Any_AVX2,
                    RGBToYRow_AVX2,
                    RGBToYRow_Any_SSSE3,
                    struct libyuv::ArgbConstants,
                    0,
                    3,
                    1,
                    31)
LYE_ANY21C_DELEGATE(RGBToNV12UVRow_Any_AVX2,
                    RGBToNV12UVRow_AVX2,
                    RGBToNV12UVRow_Any_SSSE3,
                    struct libyuv::ArgbConstants,
                    3,
                    2,
                    15)
LYE_ANY22C_DELEGATE(RGBToUVRow_Any_AVX2,
                    RGBToUVRow_AVX2,
                    RGBToUVRow_Any_SSSE3,
                    struct libyuv::ArgbConstants,
                    3,
                    1,
                    15)
LYE_ANY11_DELEGATE(UYVYToYRow_Any_AVX2,
                   UYVYToYRow_AVX2,
                   UYVYToYRow_Any_SSSE3,
                   1,
                   4,
                   1,
                   31)
LYE_ANY11_DELEGATE(YUY2ToYRow_Any_AVX2,
                   YUY2ToYRow_AVX2,
                   YUY2ToYRow_Any_SSSE3,
                   1,
                   4,
                   1,
                   31)
LYE_ANY21_DELEGATE(UYVYToNVUVRow_Any_AVX2,
                   UYVYToNVUVRow_AVX2,
                   UYVYToNVUVRow_Any_SSSE3,
                   1,
                   4,
                   1,
                   2,
                   31)
LYE_ANY23_DELEGATE(UYVYToNV12Row_Any_AVX2,
                   UYVYToNV12Row_AVX2,
                   UYVYToNV12Row_Any_SSSE3,
                   1,
                   4,
                   31)
LYE_ANY21_DELEGATE(YUY2ToNVUVRow_Any_AVX2,
                   YUY2ToNVUVRow_AVX2,
                   YUY2ToNVUVRow_Any_SSSE3,
                   1,
                   4,
                   1,
                   2,
                   31)
LYE_ANY23_DELEGATE(YUY2ToNV12Row_Any_AVX2,
                   YUY2ToNV12Row_AVX2,
                   YUY2ToNV12Row_Any_SSSE3,
                   1,
                   4,
                   31)
#if defined(LYE_ENABLE_RGB24_FUSED_AVX2)
LYE_ANY23C(RGB24ToNV12Row_Any_AVX2,
           RGB24ToNV12Row_AVX2,
           struct libyuv::ArgbConstants,
           3,
           15)
LYE_ANY24C(RGB24ToI420Row_Any_AVX2,
           RGB24ToI420Row_AVX2,
           struct libyuv::ArgbConstants,
           3,
           15)
LYE_ANY_RGB24_TO_422(RGB24ToYUY2Row_Any_AVX2, RGB24ToYUY2Row_AVX2, 2u, 15)
LYE_ANY_RGB24_TO_422(RGB24ToUYVYRow_Any_AVX2, RGB24ToUYVYRow_AVX2, 3u, 15)
#endif
#if defined(LYE_ENABLE_AVXVNNI)
LYE_ANY11C_DELEGATE(RGBToYRow_Any_AVXVNNI,
                    RGBToYRow_AVXVNNI,
                    RGBToYRow_Any_SSSE3,
                    struct libyuv::ArgbConstants,
                    0,
                    3,
                    1,
                    31)
LYE_ANY21C_DELEGATE(RGBToNV12UVRow_Any_AVXVNNI,
                    RGBToNV12UVRow_AVXVNNI,
                    RGBToNV12UVRow_Any_SSSE3,
                    struct libyuv::ArgbConstants,
                    3,
                    2,
                    15)
LYE_ANY22C_DELEGATE(RGBToUVRow_Any_AVXVNNI,
                    RGBToUVRow_AVXVNNI,
                    RGBToUVRow_Any_SSSE3,
                    struct libyuv::ArgbConstants,
                    3,
                    1,
                    15)
#if defined(LYE_ENABLE_RGB24_FUSED_AVXVNNI)
LYE_ANY23C(RGB24ToNV12Row_Any_AVXVNNI,
           RGB24ToNV12Row_AVXVNNI,
           struct libyuv::ArgbConstants,
           3,
           15)
LYE_ANY24C(RGB24ToI420Row_Any_AVXVNNI,
           RGB24ToI420Row_AVXVNNI,
           struct libyuv::ArgbConstants,
           3,
           15)
LYE_ANY_RGB24_TO_422(RGB24ToYUY2Row_Any_AVXVNNI, RGB24ToYUY2Row_AVXVNNI, 2u, 15)
LYE_ANY_RGB24_TO_422(RGB24ToUYVYRow_Any_AVXVNNI, RGB24ToUYVYRow_AVXVNNI, 3u, 15)
#endif
#endif  // defined(LYE_ENABLE_AVXVNNI)
#endif  // defined(LYE_ENABLE_X86)

#if defined(LYE_ENABLE_LSX)
LYE_ANY11C(YUY2ToRGB24Row_Any_LSX,
           YUY2ToRGB24Row_LSX,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           7)
LYE_ANY11C(UYVYToRGB24Row_Any_LSX,
           UYVYToRGB24Row_LSX,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           7)
LYE_ANY11C(I400ToRGB24Row_Any_LSX,
           I400ToRGB24Row_LSX,
           struct libyuv::YuvConstants,
           0,
           1,
           3,
           7)
LYE_ANY11(J400ToRGB24Row_Any_LSX, J400ToRGB24Row_LSX, 0, 1, 3, 7)
LYE_ANY11C(RGBToYRow_Any_LSX,
           RGBToYRow_LSX,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           15)
LYE_ANY21C(RGBToNV12UVRow_Any_LSX,
           RGBToNV12UVRow_LSX,
           struct libyuv::ArgbConstants,
           3,
           2,
           15)
LYE_ANY22C(RGBToUVRow_Any_LSX,
           RGBToUVRow_LSX,
           struct libyuv::ArgbConstants,
           3,
           1,
           15)
LYE_ANY11(UYVYToYRow_Any_LSX, UYVYToYRow_LSX, 1, 4, 1, 15)
LYE_ANY11(YUY2ToYRow_Any_LSX, YUY2ToYRow_LSX, 1, 4, 1, 15)
LYE_ANY21(UYVYToNVUVRow_Any_LSX, UYVYToNVUVRow_LSX, 1, 4, 1, 2, 15)
LYE_ANY23(UYVYToNV12Row_Any_LSX, UYVYToNV12Row_LSX, 1, 4, 15)
LYE_ANY21(YUY2ToNVUVRow_Any_LSX, YUY2ToNVUVRow_LSX, 1, 4, 1, 2, 15)
LYE_ANY23(YUY2ToNV12Row_Any_LSX, YUY2ToNV12Row_LSX, 1, 4, 15)
#endif  // defined(LYE_ENABLE_LSX)

#if defined(LYE_ENABLE_LASX)
LYE_ANY11C(YUY2ToRGB24Row_Any_LASX,
           YUY2ToRGB24Row_LASX,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           15)
LYE_ANY11C(UYVYToRGB24Row_Any_LASX,
           UYVYToRGB24Row_LASX,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           15)
LYE_ANY11C(I400ToRGB24Row_Any_LASX,
           I400ToRGB24Row_LASX,
           struct libyuv::YuvConstants,
           0,
           1,
           3,
           15)
LYE_ANY11(J400ToRGB24Row_Any_LASX, J400ToRGB24Row_LASX, 0, 1, 3, 15)
LYE_ANY11C(RGBToYRow_Any_LASX,
           RGBToYRow_LASX,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           31)
LYE_ANY21C(RGBToNV12UVRow_Any_LASX,
           RGBToNV12UVRow_LASX,
           struct libyuv::ArgbConstants,
           3,
           2,
           31)
LYE_ANY22C(RGBToUVRow_Any_LASX,
           RGBToUVRow_LASX,
           struct libyuv::ArgbConstants,
           3,
           1,
           31)
LYE_ANY11(UYVYToYRow_Any_LASX, UYVYToYRow_LASX, 1, 4, 1, 31)
LYE_ANY11(YUY2ToYRow_Any_LASX, YUY2ToYRow_LASX, 1, 4, 1, 31)
LYE_ANY21(UYVYToNVUVRow_Any_LASX, UYVYToNVUVRow_LASX, 1, 4, 1, 2, 31)
LYE_ANY23(UYVYToNV12Row_Any_LASX, UYVYToNV12Row_LASX, 1, 4, 31)
LYE_ANY21(YUY2ToNVUVRow_Any_LASX, YUY2ToNVUVRow_LASX, 1, 4, 1, 2, 31)
LYE_ANY23(YUY2ToNV12Row_Any_LASX, YUY2ToNV12Row_LASX, 1, 4, 31)
#endif  // defined(LYE_ENABLE_LASX)

#if defined(LYE_ENABLE_WASMSIMD)
LYE_ANY11C(YUY2ToRGB24Row_Any_WASMSIMD,
           YUY2ToRGB24Row_WASMSIMD,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           15)
LYE_ANY11C(UYVYToRGB24Row_Any_WASMSIMD,
           UYVYToRGB24Row_WASMSIMD,
           struct libyuv::YuvConstants,
           1,
           4,
           3,
           15)
LYE_ANY11C(I400ToRGB24Row_Any_WASMSIMD,
           I400ToRGB24Row_WASMSIMD,
           struct libyuv::YuvConstants,
           0,
           1,
           3,
           15)
LYE_ANY11(J400ToRGB24Row_Any_WASMSIMD, J400ToRGB24Row_WASMSIMD, 0, 1, 3, 15)
LYE_ANY11C(RGBToYRow_Any_WASMSIMD,
           RGBToYRow_WASMSIMD,
           struct libyuv::ArgbConstants,
           0,
           3,
           1,
           15)
LYE_ANY21C(RGBToNV12UVRow_Any_WASMSIMD,
           RGBToNV12UVRow_WASMSIMD,
           struct libyuv::ArgbConstants,
           3,
           2,
           15)
LYE_ANY22C(RGBToUVRow_Any_WASMSIMD,
           RGBToUVRow_WASMSIMD,
           struct libyuv::ArgbConstants,
           3,
           1,
           15)
LYE_ANY11(UYVYToYRow_Any_WASMSIMD, UYVYToYRow_WASMSIMD, 1, 4, 1, 15)
LYE_ANY11(YUY2ToYRow_Any_WASMSIMD, YUY2ToYRow_WASMSIMD, 1, 4, 1, 15)
LYE_ANY21(UYVYToNVUVRow_Any_WASMSIMD, UYVYToNVUVRow_WASMSIMD, 1, 4, 1, 2, 15)
LYE_ANY23(UYVYToNV12Row_Any_WASMSIMD, UYVYToNV12Row_WASMSIMD, 1, 4, 15)
LYE_ANY21(YUY2ToNVUVRow_Any_WASMSIMD, YUY2ToNVUVRow_WASMSIMD, 1, 4, 1, 2, 15)
LYE_ANY23(YUY2ToNV12Row_Any_WASMSIMD, YUY2ToNV12Row_WASMSIMD, 1, 4, 15)
#endif  // defined(LYE_ENABLE_WASMSIMD)

#undef LYE_ANY_RGB24_TO_422
#undef LYE_ANY24C
#undef LYE_ANY23C
#undef LYE_ANY23
#undef LYE_ANY22C
#undef LYE_ANY21C
#undef LYE_ANY21
#undef LYE_ANY11C
#undef LYE_ANY11
#undef LYE_SS

}  // namespace internal
}  // namespace libyuv_ext
