#include "kernels.h"

// MSVC and Clang/GCC -DLIBYUV_ENABLE_ROWWIN x86/x86_64 C++ intrinsics backend
// (modeled after upstream libyuv/source/row_win.cc). Provides all 19 SSSE3 and
// 19 AVX2 core row kernels; tail pixels are handled by kernels_any.cc.
// Mutually exclusive with kernels_x86.cc (LYE_USE_ROWWIN vs !LYE_USE_ROWWIN).
#if defined(LYE_USE_ROWWIN)

#include <emmintrin.h>
#include <immintrin.h>
#include <stddef.h>
#include <stdint.h>
#include <tmmintrin.h>

#if defined(_MSC_VER) && !defined(__clang__)
#include <intrin.h>
#endif

#if defined(__clang__) || defined(__GNUC__)
#define LYE_WIN_TARGET_SSSE3 __attribute__((target("ssse3")))
#define LYE_WIN_TARGET_AVX2 __attribute__((target("avx2")))
#else
#define LYE_WIN_TARGET_SSSE3
#define LYE_WIN_TARGET_AVX2
#endif

namespace libyuv_ext {
namespace internal {

namespace {

alignas(16) const uint8_t kShuffleYUY2Y[16] = {
    0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14};
alignas(16) const uint8_t kShuffleYUY2UV[16] = {
    1, 3, 1, 3, 5, 7, 5, 7, 9, 11, 9, 11, 13, 15, 13, 15};
alignas(16) const uint8_t kShuffleUYVYY[16] = {
    1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15};
alignas(16) const uint8_t kShuffleUYVYUV[16] = {
    0, 2, 0, 2, 4, 6, 4, 6, 8, 10, 8, 10, 12, 14, 12, 14};

alignas(16) const uint8_t kShuffleARGBToRGB24_0[16] = {
    0u, 1u, 2u, 4u, 5u, 6u, 8u, 9u, 10u, 12u, 13u, 14u, 128u, 128u, 128u, 128u};
alignas(16) const uint8_t kShuffleARGBToRGB24_1[16] = {
    0u, 1u, 2u, 4u, 5u, 6u, 8u, 9u, 128u, 128u, 128u, 128u, 10u, 12u, 13u, 14u};

alignas(16) const uint8_t kShuffleGrayToRGB24_0[16] = {
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5};
alignas(16) const uint8_t kShuffleGrayToRGB24_1[16] = {
    5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10};
alignas(16) const uint8_t kShuffleGrayToRGB24_2[16] = {
    10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15};

alignas(32) const uint8_t kShuffleRGB24ToY_0[32] = {
    0, 1, 2, 128u, 3, 4, 5, 128u, 6, 7, 8, 128u, 9, 10, 11, 128u,
    0, 1, 2, 128u, 3, 4, 5, 128u, 6, 7, 8, 128u, 9, 10, 11, 128u};
alignas(32) const uint8_t kShuffleRGB24ToY_1[32] = {
    4, 5, 6, 128u, 7, 8, 9, 128u, 10, 11, 12, 128u, 13, 14, 15, 128u,
    4, 5, 6, 128u, 7, 8, 9, 128u, 10, 11, 12, 128u, 13, 14, 15, 128u};
alignas(32) const uint32_t kPermdARGBToY_AVX2[8] = {0, 4, 1, 5, 2, 6, 3, 7};

alignas(32) const uint8_t kShuffleRGB24Pairs_0[32] = {
    0, 3, 1, 4, 2, 5, 128u, 128u, 6, 9, 7, 10, 8, 11, 128u, 128u,
    0, 3, 1, 4, 2, 5, 128u, 128u, 6, 9, 7, 10, 8, 11, 128u, 128u};
alignas(32) const uint8_t kShuffleRGB24Pairs_1[32] = {
    0, 3, 1, 4, 2, 5, 128u, 128u, 6,  9,  7,  10, 8,  11, 128u, 128u,
    4, 7, 5, 8, 6, 9, 128u, 128u, 10, 13, 11, 14, 12, 15, 128u, 128u};
alignas(16) const uint8_t kShuffleRGB24Pairs_SSSE3_1[16] = {
    4, 7, 5, 8, 6, 9, 128u, 128u, 10, 13, 11, 14, 12, 15, 128u, 128u};

// All SIMD helpers passing/returning vector types are marked
// LIBYUV_ALWAYS_INLINE to stay MSan-safe under Clang -DLIBYUV_ENABLE_ROWWIN.

LYE_WIN_TARGET_SSSE3
LIBYUV_ALWAYS_INLINE void Packed422ToRGB24Impl_SSSE3(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* c,
    int width,
    const uint8_t* shuf_y_ptr,
    const uint8_t* shuf_uv_ptr) {
  const __m128i kUVToB =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->kUVToB));
  const __m128i kUVToG =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->kUVToG));
  const __m128i kUVToR =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->kUVToR));
  const __m128i kYToRgb =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->kYToRgb));
  const __m128i kYBias =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(c->kYBiasToRgb));
  const __m128i k128 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i shuf_y =
      _mm_load_si128(reinterpret_cast<const __m128i*>(shuf_y_ptr));
  const __m128i shuf_uv =
      _mm_load_si128(reinterpret_cast<const __m128i*>(shuf_uv_ptr));
  const __m128i shuf_rgb0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleARGBToRGB24_0));
  const __m128i shuf_rgb1 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleARGBToRGB24_1));

  for (int x = 0; x < width; x += 8) {
    const __m128i v = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
    src += 16;
    __m128i y = _mm_shuffle_epi8(v, shuf_y);
    __m128i uv = _mm_sub_epi8(_mm_shuffle_epi8(v, shuf_uv), k128);
    y = _mm_add_epi16(_mm_mulhi_epu16(y, kYToRgb), kYBias);
    __m128i b = _mm_adds_epi16(y, _mm_maddubs_epi16(kUVToB, uv));
    __m128i g = _mm_subs_epi16(y, _mm_maddubs_epi16(kUVToG, uv));
    __m128i r = _mm_adds_epi16(y, _mm_maddubs_epi16(kUVToR, uv));
    b = _mm_packus_epi16(_mm_srai_epi16(b, 6), _mm_srai_epi16(b, 6));
    g = _mm_packus_epi16(_mm_srai_epi16(g, 6), _mm_srai_epi16(g, 6));
    r = _mm_packus_epi16(_mm_srai_epi16(r, 6), _mm_srai_epi16(r, 6));
    const __m128i bg = _mm_unpacklo_epi8(b, g);
    const __m128i rr = _mm_unpacklo_epi8(r, r);
    const __m128i lo = _mm_shuffle_epi8(_mm_unpacklo_epi16(bg, rr), shuf_rgb1);
    const __m128i hi = _mm_shuffle_epi8(_mm_unpackhi_epi16(bg, rr), shuf_rgb0);
    const __m128i out1 = _mm_alignr_epi8(hi, lo, 12);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst), lo);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 8), out1);
    dst += 24;
  }
}

LYE_WIN_TARGET_AVX2
LIBYUV_ALWAYS_INLINE void Packed422ToRGB24Impl_AVX2(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* c,
    int width,
    const uint8_t* shuf_y_ptr,
    const uint8_t* shuf_uv_ptr) {
  const __m256i kUVToB =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c->kUVToB));
  const __m256i kUVToG =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c->kUVToG));
  const __m256i kUVToR =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c->kUVToR));
  const __m256i kYToRgb =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c->kYToRgb));
  const __m256i kYBias =
      _mm256_loadu_si256(reinterpret_cast<const __m256i*>(c->kYBiasToRgb));
  const __m256i k128 = _mm256_set1_epi8(static_cast<char>(0x80));
  const __m256i shuf_y = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(shuf_y_ptr)));
  const __m256i shuf_uv = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(shuf_uv_ptr)));
  const __m256i shuf_rgb0 = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleARGBToRGB24_0)));
  const __m256i shuf_rgb1 = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleARGBToRGB24_1)));

  for (int x = 0; x < width; x += 16) {
    const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src));
    src += 32;
    __m256i y = _mm256_shuffle_epi8(v, shuf_y);
    __m256i uv = _mm256_sub_epi8(_mm256_shuffle_epi8(v, shuf_uv), k128);
    y = _mm256_add_epi16(_mm256_mulhi_epu16(y, kYToRgb), kYBias);
    __m256i b = _mm256_adds_epi16(y, _mm256_maddubs_epi16(kUVToB, uv));
    __m256i g = _mm256_subs_epi16(y, _mm256_maddubs_epi16(kUVToG, uv));
    __m256i r = _mm256_adds_epi16(y, _mm256_maddubs_epi16(kUVToR, uv));
    b = _mm256_packus_epi16(_mm256_srai_epi16(b, 6), _mm256_srai_epi16(b, 6));
    g = _mm256_packus_epi16(_mm256_srai_epi16(g, 6), _mm256_srai_epi16(g, 6));
    r = _mm256_packus_epi16(_mm256_srai_epi16(r, 6), _mm256_srai_epi16(r, 6));
    const __m256i bg = _mm256_unpacklo_epi8(b, g);
    const __m256i rr = _mm256_unpacklo_epi8(r, r);
    const __m256i lo =
        _mm256_shuffle_epi8(_mm256_unpacklo_epi16(bg, rr), shuf_rgb1);
    const __m256i hi =
        _mm256_shuffle_epi8(_mm256_unpackhi_epi16(bg, rr), shuf_rgb0);
    const __m256i packed = _mm256_alignr_epi8(hi, lo, 12);
    const __m128i lo0 = _mm256_castsi256_si128(lo);
    const __m128i lo1 = _mm256_extracti128_si256(lo, 1);
    const __m128i pk0 = _mm256_castsi256_si128(packed);
    const __m128i pk1 = _mm256_extracti128_si256(packed, 1);
    const __m128i out0 = _mm_unpacklo_epi64(lo0, pk0);
    const __m128i out1 = _mm_alignr_epi8(lo1, pk0, 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst), out0);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 16), out1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst + 32), pk1);
    dst += 48;
  }
}

LYE_WIN_TARGET_SSSE3
LIBYUV_ALWAYS_INLINE __m128i RGBToUVCore_SSSE3(
    const uint8_t* src0,
    const uint8_t* src1,
    __m128i rgb_to_u,
    __m128i rgb_to_v,
    __m128i add_uv,
    __m128i ones,
    __m128i shuf0,
    __m128i shuf1) {
  __m128i r0a = _mm_shuffle_epi8(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0)), shuf0);
  __m128i r0b = _mm_shuffle_epi8(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + 8)), shuf1);
  __m128i r1a = _mm_shuffle_epi8(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1)), shuf0);
  __m128i r1b = _mm_shuffle_epi8(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + 8)), shuf1);
  const __m128i zero = _mm_setzero_si128();
  __m128i sa = _mm_add_epi16(_mm_maddubs_epi16(r0a, ones),
                             _mm_maddubs_epi16(r1a, ones));
  __m128i sb = _mm_add_epi16(_mm_maddubs_epi16(r0b, ones),
                             _mm_maddubs_epi16(r1b, ones));
  sa = _mm_avg_epu16(_mm_srli_epi16(sa, 1), zero);
  sb = _mm_avg_epu16(_mm_srli_epi16(sb, 1), zero);
  const __m128i avg = _mm_packus_epi16(sa, sb);
  const __m128i u_pair = _mm_maddubs_epi16(avg, rgb_to_u);
  const __m128i v_pair = _mm_maddubs_epi16(avg, rgb_to_v);
  const __m128i uv16 = _mm_hadd_epi16(u_pair, v_pair);
  const __m128i diff = _mm_srli_epi16(_mm_sub_epi16(add_uv, uv16), 8);
  return _mm_packus_epi16(diff, diff);
}

LYE_WIN_TARGET_AVX2
LIBYUV_ALWAYS_INLINE __m256i RGBToUVCore_AVX2(
    const uint8_t* src0,
    const uint8_t* src1,
    __m256i rgb_to_u,
    __m256i rgb_to_v,
    __m256i add_uv,
    __m256i ones,
    __m256i shuf0,
    __m256i shuf1) {
  __m256i r0a = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0))),
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + 12)), 1);
  __m256i r0b = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + 24))),
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src0 + 32)), 1);
  __m256i r1a = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1))),
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + 12)), 1);
  __m256i r1b = _mm256_inserti128_si256(
      _mm256_castsi128_si256(
          _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + 24))),
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(src1 + 32)), 1);
  r0a = _mm256_shuffle_epi8(r0a, shuf0);
  r0b = _mm256_shuffle_epi8(r0b, shuf1);
  r1a = _mm256_shuffle_epi8(r1a, shuf0);
  r1b = _mm256_shuffle_epi8(r1b, shuf1);
  const __m256i zero = _mm256_setzero_si256();
  __m256i sa = _mm256_add_epi16(_mm256_maddubs_epi16(r0a, ones),
                                _mm256_maddubs_epi16(r1a, ones));
  __m256i sb = _mm256_add_epi16(_mm256_maddubs_epi16(r0b, ones),
                                _mm256_maddubs_epi16(r1b, ones));
  sa = _mm256_avg_epu16(_mm256_srli_epi16(sa, 1), zero);
  sb = _mm256_avg_epu16(_mm256_srli_epi16(sb, 1), zero);
  const __m256i avg = _mm256_permute4x64_epi64(_mm256_packus_epi16(sa, sb), 0xd8);
  const __m256i u_pair = _mm256_maddubs_epi16(avg, rgb_to_u);
  const __m256i v_pair = _mm256_maddubs_epi16(avg, rgb_to_v);
  const __m256i uv16 =
      _mm256_permute4x64_epi64(_mm256_hadd_epi16(u_pair, v_pair), 0xd8);
  const __m256i diff = _mm256_srli_epi16(_mm256_sub_epi16(add_uv, uv16), 8);
  return _mm256_packus_epi16(diff, diff);
}

}  // namespace

// --- SSSE3 kernels ---

LYE_WIN_TARGET_SSSE3
void YUY2ToRGB24Row_SSSE3(const uint8_t* src_yuy2,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width) {
  Packed422ToRGB24Impl_SSSE3(src_yuy2, dst_rgb24, yuvconstants, width,
                             kShuffleYUY2Y, kShuffleYUY2UV);
}

LYE_WIN_TARGET_SSSE3
void UYVYToRGB24Row_SSSE3(const uint8_t* src_uyvy,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width) {
  Packed422ToRGB24Impl_SSSE3(src_uyvy, dst_rgb24, yuvconstants, width,
                             kShuffleUYVYY, kShuffleUYVYUV);
}

LYE_WIN_TARGET_SSSE3
void I400ToRGB24Row_SSSE3(const uint8_t* src_y,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width) {
  const __m128i yg =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(yuvconstants->kYToRgb));
  const __m128i yb = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(yuvconstants->kYBiasToRgb));
  const __m128i shuf0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_0));
  const __m128i shuf1 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_1));
  const __m128i shuf2 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_2));
  for (int x = 0; x < width; x += 16) {
    const __m128i raw =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_y));
    src_y += 16;
    __m128i lo = _mm_unpacklo_epi8(raw, raw);
    __m128i hi = _mm_unpackhi_epi8(raw, raw);
    lo = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(lo, yg), yb), 6);
    hi = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(hi, yg), yb), 6);
    const __m128i g = _mm_packus_epi16(lo, hi);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24),
                     _mm_shuffle_epi8(g, shuf0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 16),
                     _mm_shuffle_epi8(g, shuf1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 32),
                     _mm_shuffle_epi8(g, shuf2));
    dst_rgb24 += 48;
  }
}

LYE_WIN_TARGET_SSSE3
void J400ToRGB24Row_SSSE3(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  const __m128i shuf0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_0));
  const __m128i shuf1 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_1));
  const __m128i shuf2 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_2));
  for (int x = 0; x < width; x += 16) {
    const __m128i g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_y));
    src_y += 16;
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24),
                     _mm_shuffle_epi8(g, shuf0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 16),
                     _mm_shuffle_epi8(g, shuf1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 32),
                     _mm_shuffle_epi8(g, shuf2));
    dst_rgb24 += 48;
  }
}

LYE_WIN_TARGET_SSSE3
void RGBToYRow_SSSE3(const uint8_t* src_rgb,
                     uint8_t* dst_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  const __m128i k128 = _mm_set1_epi8(static_cast<char>(0x80));
  const __m128i rgb_to_y = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(argbconstants->kRGBToY));
  const __m128i add_y_raw =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kAddY));
  const __m128i bias_adj = _mm_hadd_epi16(_mm_maddubs_epi16(rgb_to_y, k128),
                                          _mm_maddubs_epi16(rgb_to_y, k128));
  const __m128i add_y = _mm_sub_epi16(add_y_raw, bias_adj);
  const __m128i shuf0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleRGB24ToY_0));
  const __m128i shuf1 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleRGB24ToY_1));

  for (int x = 0; x < width; x += 16) {
    __m128i p0 = _mm_sub_epi8(
        _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb)), shuf0),
        k128);
    __m128i p1 = _mm_sub_epi8(
        _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 12)),
            shuf0),
        k128);
    __m128i p2 = _mm_sub_epi8(
        _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 24)),
            shuf0),
        k128);
    __m128i p3 = _mm_sub_epi8(
        _mm_shuffle_epi8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 32)),
            shuf1),
        k128);
    src_rgb += 48;
    __m128i y01 = _mm_hadd_epi16(_mm_maddubs_epi16(rgb_to_y, p0),
                                 _mm_maddubs_epi16(rgb_to_y, p1));
    __m128i y23 = _mm_hadd_epi16(_mm_maddubs_epi16(rgb_to_y, p2),
                                 _mm_maddubs_epi16(rgb_to_y, p3));
    y01 = _mm_srli_epi16(_mm_add_epi16(y01, add_y), 8);
    y23 = _mm_srli_epi16(_mm_add_epi16(y23, add_y), 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y),
                     _mm_packus_epi16(y01, y23));
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void RGBToNV12UVRow_SSSE3(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_uv,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  const __m128i rgb_to_u = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(argbconstants->kRGBToU));
  const __m128i rgb_to_v = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(argbconstants->kRGBToV));
  const __m128i add_uv =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kAddUV));
  const __m128i ones = _mm_set1_epi8(1);
  const __m128i shuf0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleRGB24Pairs_0));
  const __m128i shuf1 = _mm_load_si128(
      reinterpret_cast<const __m128i*>(kShuffleRGB24Pairs_SSSE3_1));

  for (int x = 0; x < width; x += 8) {
    const __m128i uv = RGBToUVCore_SSSE3(src_rgb, src_next, rgb_to_u, rgb_to_v,
                                         add_uv, ones, shuf0, shuf1);
    const __m128i interleaved =
        _mm_unpacklo_epi8(uv, _mm_srli_si128(uv, 4));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_uv), interleaved);
    src_rgb += 24;
    src_next += 24;
    dst_uv += 8;
  }
}

LYE_WIN_TARGET_SSSE3
void RGBToUVRow_SSSE3(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_u,
                      uint8_t* dst_v,
                      const struct libyuv::ArgbConstants* argbconstants,
                      int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  const __m128i rgb_to_u = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(argbconstants->kRGBToU));
  const __m128i rgb_to_v = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(argbconstants->kRGBToV));
  const __m128i add_uv =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kAddUV));
  const __m128i ones = _mm_set1_epi8(1);
  const __m128i shuf0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleRGB24Pairs_0));
  const __m128i shuf1 = _mm_load_si128(
      reinterpret_cast<const __m128i*>(kShuffleRGB24Pairs_SSSE3_1));

  for (int x = 0; x < width; x += 8) {
    const __m128i uv = RGBToUVCore_SSSE3(src_rgb, src_next, rgb_to_u, rgb_to_v,
                                         add_uv, ones, shuf0, shuf1);
    const int32_t u4 = _mm_cvtsi128_si32(uv);
    const int32_t v4 = _mm_cvtsi128_si32(_mm_srli_si128(uv, 4));
    std::memcpy(dst_u, &u4, 4);
    std::memcpy(dst_v, &v4, 4);
    src_rgb += 24;
    src_next += 24;
    dst_u += 4;
    dst_v += 4;
  }
}

LYE_WIN_TARGET_SSSE3
void UYVYToYRow_SSSE3(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  for (int x = 0; x < width; x += 16) {
    const __m128i a =
        _mm_srli_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy)),
                       8);
    const __m128i b = _mm_srli_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy + 16)), 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y), _mm_packus_epi16(a, b));
    src_uyvy += 32;
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void YUY2ToYRow_SSSE3(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  const __m128i mask = _mm_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 16) {
    const __m128i a = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2)), mask);
    const __m128i b = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2 + 16)), mask);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y), _mm_packus_epi16(a, b));
    src_yuy2 += 32;
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void UYVYToNVUVRow_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_uv,
                         int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  const __m128i mask = _mm_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 16) {
    const __m128i a = _mm_and_si128(
        _mm_avg_epu8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy)),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next))),
        mask);
    const __m128i b = _mm_and_si128(
        _mm_avg_epu8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy + 16)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next + 16))),
        mask);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv), _mm_packus_epi16(a, b));
    src_uyvy += 32;
    src_next += 32;
    dst_uv += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void UYVYToNV12Row_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  const __m128i mask = _mm_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 16) {
    const __m128i r0a =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy));
    const __m128i r0b =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy + 16));
    const __m128i r1a =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next));
    const __m128i r1b =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next + 16));
    const __m128i uva = _mm_and_si128(_mm_avg_epu8(r0a, r1a), mask);
    const __m128i uvb = _mm_and_si128(_mm_avg_epu8(r0b, r1b), mask);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv),
                     _mm_packus_epi16(uva, uvb));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst_y),
        _mm_packus_epi16(_mm_srli_epi16(r0a, 8), _mm_srli_epi16(r0b, 8)));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst_y_next),
        _mm_packus_epi16(_mm_srli_epi16(r1a, 8), _mm_srli_epi16(r1b, 8)));
    src_uyvy += 32;
    src_next += 32;
    dst_y += 16;
    dst_y_next += 16;
    dst_uv += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void YUY2ToNVUVRow_SSSE3(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_uv,
                         int width) {
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  for (int x = 0; x < width; x += 16) {
    const __m128i a = _mm_srli_epi16(
        _mm_avg_epu8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2)),
                     _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next))),
        8);
    const __m128i b = _mm_srli_epi16(
        _mm_avg_epu8(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2 + 16)),
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next + 16))),
        8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv), _mm_packus_epi16(a, b));
    src_yuy2 += 32;
    src_next += 32;
    dst_uv += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void YUY2ToNV12Row_SSSE3(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int width) {
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  const __m128i mask = _mm_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 16) {
    const __m128i r0a =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2));
    const __m128i r0b =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2 + 16));
    const __m128i r1a =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next));
    const __m128i r1b =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_next + 16));
    const __m128i uva = _mm_srli_epi16(_mm_avg_epu8(r0a, r1a), 8);
    const __m128i uvb = _mm_srli_epi16(_mm_avg_epu8(r0b, r1b), 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv),
                     _mm_packus_epi16(uva, uvb));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst_y),
        _mm_packus_epi16(_mm_and_si128(r0a, mask), _mm_and_si128(r0b, mask)));
    _mm_storeu_si128(
        reinterpret_cast<__m128i*>(dst_y_next),
        _mm_packus_epi16(_mm_and_si128(r1a, mask), _mm_and_si128(r1b, mask)));
    src_yuy2 += 32;
    src_next += 32;
    dst_y += 16;
    dst_y_next += 16;
    dst_uv += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void I400ToJ400Row_SSSE3(const uint8_t* src_y,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  const __m128i yg =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(yuvconstants->kYToRgb));
  const __m128i yb = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(yuvconstants->kYBiasToRgb));
  for (int x = 0; x < width; x += 16) {
    const __m128i raw =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_y));
    src_y += 16;
    __m128i lo = _mm_unpacklo_epi8(raw, raw);
    __m128i hi = _mm_unpackhi_epi8(raw, raw);
    lo = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(lo, yg), yb), 6);
    hi = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(hi, yg), yb), 6);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y),
                     _mm_packus_epi16(lo, hi));
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void UYVYToJ400Row_SSSE3(const uint8_t* src_uyvy,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  const __m128i yg =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(yuvconstants->kYToRgb));
  const __m128i yb = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(yuvconstants->kYBiasToRgb));
  const __m128i shuf_y =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleUYVYY));
  for (int x = 0; x < width; x += 16) {
    __m128i a = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy)), shuf_y);
    __m128i b = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy + 16)),
        shuf_y);
    src_uyvy += 32;
    a = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(a, yg), yb), 6);
    b = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(b, yg), yb), 6);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y), _mm_packus_epi16(a, b));
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void YUY2ToJ400Row_SSSE3(const uint8_t* src_yuy2,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  const __m128i yg =
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(yuvconstants->kYToRgb));
  const __m128i yb = _mm_loadu_si128(
      reinterpret_cast<const __m128i*>(yuvconstants->kYBiasToRgb));
  const __m128i shuf_y =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleYUY2Y));
  for (int x = 0; x < width; x += 16) {
    __m128i a = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2)), shuf_y);
    __m128i b = _mm_shuffle_epi8(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2 + 16)),
        shuf_y);
    src_yuy2 += 32;
    a = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(a, yg), yb), 6);
    b = _mm_srai_epi16(_mm_adds_epi16(_mm_mulhi_epu16(b, yg), yb), 6);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y), _mm_packus_epi16(a, b));
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void J400ToI400Row_SSSE3(const uint8_t* src_y,
                         uint8_t* dst_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const __m128i v_scale = _mm_set1_epi16(scale);
  const __m128i v_add =
      _mm_set1_epi16(static_cast<int16_t>(argbconstants->kAddY[0]));
  const __m128i zero = _mm_setzero_si128();
  for (int x = 0; x < width; x += 16) {
    const __m128i raw =
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_y));
    src_y += 16;
    __m128i lo = _mm_unpacklo_epi8(raw, zero);
    __m128i hi = _mm_unpackhi_epi8(raw, zero);
    lo = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(lo, v_scale), v_add), 8);
    hi = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(hi, v_scale), v_add), 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y),
                     _mm_packus_epi16(lo, hi));
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void UYVYToI400MatrixRow_SSSE3(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const __m128i v_scale = _mm_set1_epi16(scale);
  const __m128i v_add =
      _mm_set1_epi16(static_cast<int16_t>(argbconstants->kAddY[0]));
  for (int x = 0; x < width; x += 16) {
    __m128i a = _mm_srli_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy)), 8);
    __m128i b = _mm_srli_epi16(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_uyvy + 16)), 8);
    src_uyvy += 32;
    a = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(a, v_scale), v_add), 8);
    b = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(b, v_scale), v_add), 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y), _mm_packus_epi16(a, b));
    dst_y += 16;
  }
}

LYE_WIN_TARGET_SSSE3
void YUY2ToI400MatrixRow_SSSE3(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const __m128i v_scale = _mm_set1_epi16(scale);
  const __m128i v_add =
      _mm_set1_epi16(static_cast<int16_t>(argbconstants->kAddY[0]));
  const __m128i mask = _mm_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 16) {
    __m128i a = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2)), mask);
    __m128i b = _mm_and_si128(
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_yuy2 + 16)), mask);
    src_yuy2 += 32;
    a = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(a, v_scale), v_add), 8);
    b = _mm_srli_epi16(_mm_add_epi16(_mm_mullo_epi16(b, v_scale), v_add), 8);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_y), _mm_packus_epi16(a, b));
    dst_y += 16;
  }
}

// --- AVX2 kernels ---

LYE_WIN_TARGET_AVX2
void YUY2ToRGB24Row_AVX2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  Packed422ToRGB24Impl_AVX2(src_yuy2, dst_rgb24, yuvconstants, width,
                            kShuffleYUY2Y, kShuffleYUY2UV);
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void UYVYToRGB24Row_AVX2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  Packed422ToRGB24Impl_AVX2(src_uyvy, dst_rgb24, yuvconstants, width,
                            kShuffleUYVYY, kShuffleUYVYUV);
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void I400ToRGB24Row_AVX2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  const __m256i yg = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYToRgb));
  const __m256i yb = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYBiasToRgb));
  const __m128i shuf0 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_0));
  const __m128i shuf1 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_1));
  const __m128i shuf2 =
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_2));
  for (int x = 0; x < width; x += 16) {
    __m256i v = _mm256_permute4x64_epi64(
        _mm256_castsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_y))),
        0xd8);
    src_y += 16;
    v = _mm256_unpacklo_epi8(v, v);
    v = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(v, yg), yb), 6);
    const __m128i g = _mm256_castsi256_si128(
        _mm256_permute4x64_epi64(_mm256_packus_epi16(v, v), 0xd8));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24),
                     _mm_shuffle_epi8(g, shuf0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 16),
                     _mm_shuffle_epi8(g, shuf1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 32),
                     _mm_shuffle_epi8(g, shuf2));
    dst_rgb24 += 48;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void J400ToRGB24Row_AVX2(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  const __m256i shuf0 = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_0)));
  const __m256i shuf1 = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_1)));
  const __m256i shuf2 = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleGrayToRGB24_2)));
  for (int x = 0; x < width; x += 32) {
    const __m256i g =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y));
    src_y += 32;
    const __m256i r0 = _mm256_shuffle_epi8(g, shuf0);
    const __m256i r1 = _mm256_shuffle_epi8(g, shuf1);
    const __m256i r2 = _mm256_shuffle_epi8(g, shuf2);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24),
                     _mm256_castsi256_si128(r0));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 16),
                     _mm256_castsi256_si128(r1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 32),
                     _mm256_castsi256_si128(r2));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 48),
                     _mm256_extracti128_si256(r0, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 64),
                     _mm256_extracti128_si256(r1, 1));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_rgb24 + 80),
                     _mm256_extracti128_si256(r2, 1));
    dst_rgb24 += 96;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void RGBToYRow_AVX2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  const __m256i k128 = _mm256_set1_epi8(static_cast<char>(0x80));
  const __m256i rgb_to_y = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kRGBToY)));
  const __m256i add_y_raw = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kAddY)));
  const __m256i bias_tmp = _mm256_maddubs_epi16(rgb_to_y, k128);
  const __m256i add_y =
      _mm256_sub_epi16(add_y_raw, _mm256_hadd_epi16(bias_tmp, bias_tmp));
  const __m256i shuf0 =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kShuffleRGB24ToY_0));
  const __m256i shuf1 =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kShuffleRGB24ToY_1));
  const __m256i perm =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kPermdARGBToY_AVX2));

  for (int x = 0; x < width; x += 32) {
    __m256i p0 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 12)), 1);
    __m256i p1 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 24))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 36)), 1);
    __m256i p2 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 48))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 60)), 1);
    __m256i p3 = _mm256_inserti128_si256(
        _mm256_castsi128_si256(
            _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 68))),
        _mm_loadu_si128(reinterpret_cast<const __m128i*>(src_rgb + 80)), 1);
    src_rgb += 96;
    p0 = _mm256_sub_epi8(_mm256_shuffle_epi8(p0, shuf0), k128);
    p1 = _mm256_sub_epi8(_mm256_shuffle_epi8(p1, shuf0), k128);
    p2 = _mm256_sub_epi8(_mm256_shuffle_epi8(p2, shuf0), k128);
    p3 = _mm256_sub_epi8(_mm256_shuffle_epi8(p3, shuf1), k128);
    __m256i y01 = _mm256_hadd_epi16(_mm256_maddubs_epi16(rgb_to_y, p0),
                                    _mm256_maddubs_epi16(rgb_to_y, p1));
    __m256i y23 = _mm256_hadd_epi16(_mm256_maddubs_epi16(rgb_to_y, p2),
                                    _mm256_maddubs_epi16(rgb_to_y, p3));
    y01 = _mm256_srli_epi16(_mm256_add_epi16(y01, add_y), 8);
    y23 = _mm256_srli_epi16(_mm256_add_epi16(y23, add_y), 8);
    const __m256i packed =
        _mm256_permutevar8x32_epi32(_mm256_packus_epi16(y01, y23), perm);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y), packed);
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void RGBToNV12UVRow_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  const __m256i rgb_to_u = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kRGBToU)));
  const __m256i rgb_to_v = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kRGBToV)));
  const __m256i add_uv = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(argbconstants->kAddUV));
  const __m256i ones = _mm256_set1_epi8(1);
  const __m256i shuf0 =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kShuffleRGB24Pairs_0));
  const __m256i shuf1 =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kShuffleRGB24Pairs_1));

  for (int x = 0; x < width; x += 16) {
    const __m256i uv = RGBToUVCore_AVX2(src_rgb, src_next, rgb_to_u, rgb_to_v,
                                        add_uv, ones, shuf0, shuf1);
    const __m128i u8 = _mm256_castsi256_si128(uv);
    const __m128i v8 = _mm256_extracti128_si256(uv, 1);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(dst_uv),
                     _mm_unpacklo_epi8(u8, v8));
    src_rgb += 48;
    src_next += 48;
    dst_uv += 16;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void RGBToUVRow_AVX2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  const __m256i rgb_to_u = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kRGBToU)));
  const __m256i rgb_to_v = _mm256_broadcastsi128_si256(
      _mm_loadu_si128(reinterpret_cast<const __m128i*>(argbconstants->kRGBToV)));
  const __m256i add_uv = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(argbconstants->kAddUV));
  const __m256i ones = _mm256_set1_epi8(1);
  const __m256i shuf0 =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kShuffleRGB24Pairs_0));
  const __m256i shuf1 =
      _mm256_load_si256(reinterpret_cast<const __m256i*>(kShuffleRGB24Pairs_1));

  for (int x = 0; x < width; x += 16) {
    const __m256i uv = RGBToUVCore_AVX2(src_rgb, src_next, rgb_to_u, rgb_to_v,
                                        add_uv, ones, shuf0, shuf1);
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_u),
                     _mm256_castsi256_si128(uv));
    _mm_storel_epi64(reinterpret_cast<__m128i*>(dst_v),
                     _mm256_extracti128_si256(uv, 1));
    src_rgb += 48;
    src_next += 48;
    dst_u += 8;
    dst_v += 8;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void UYVYToYRow_AVX2(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  for (int x = 0; x < width; x += 32) {
    const __m256i a = _mm256_srli_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy)), 8);
    const __m256i b = _mm256_srli_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy + 32)), 8);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    src_uyvy += 64;
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void YUY2ToYRow_AVX2(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  const __m256i mask = _mm256_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 32) {
    const __m256i a = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2)), mask);
    const __m256i b = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2 + 32)),
        mask);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    src_yuy2 += 64;
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void UYVYToNVUVRow_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  const __m256i mask = _mm256_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 32) {
    const __m256i a = _mm256_and_si256(
        _mm256_avg_epu8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next))),
        mask);
    const __m256i b = _mm256_and_si256(
        _mm256_avg_epu8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy + 32)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next + 32))),
        mask);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_uv),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    src_uyvy += 64;
    src_next += 64;
    dst_uv += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void UYVYToNV12Row_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  const __m256i mask = _mm256_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 32) {
    const __m256i r0a =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy));
    const __m256i r0b =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy + 32));
    const __m256i r1a =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next));
    const __m256i r1b =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next + 32));
    const __m256i uva = _mm256_and_si256(_mm256_avg_epu8(r0a, r1a), mask);
    const __m256i uvb = _mm256_and_si256(_mm256_avg_epu8(r0b, r1b), mask);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_uv),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(uva, uvb), 0xd8));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(r0a, 8),
                                                     _mm256_srli_epi16(r0b, 8)),
                                 0xd8));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y_next),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_srli_epi16(r1a, 8),
                                                     _mm256_srli_epi16(r1b, 8)),
                                 0xd8));
    src_uyvy += 64;
    src_next += 64;
    dst_y += 32;
    dst_y_next += 32;
    dst_uv += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void YUY2ToNVUVRow_AVX2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  for (int x = 0; x < width; x += 32) {
    const __m256i a = _mm256_srli_epi16(
        _mm256_avg_epu8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next))),
        8);
    const __m256i b = _mm256_srli_epi16(
        _mm256_avg_epu8(
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2 + 32)),
            _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next + 32))),
        8);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_uv),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    src_yuy2 += 64;
    src_next += 64;
    dst_uv += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void YUY2ToNV12Row_AVX2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  const __m256i mask = _mm256_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 32) {
    const __m256i r0a =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2));
    const __m256i r0b =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2 + 32));
    const __m256i r1a =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next));
    const __m256i r1b =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_next + 32));
    const __m256i uva = _mm256_srli_epi16(_mm256_avg_epu8(r0a, r1a), 8);
    const __m256i uvb = _mm256_srli_epi16(_mm256_avg_epu8(r0b, r1b), 8);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_uv),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(uva, uvb), 0xd8));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(r0a, mask),
                                                     _mm256_and_si256(r0b, mask)),
                                 0xd8));
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y_next),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(_mm256_and_si256(r1a, mask),
                                                     _mm256_and_si256(r1b, mask)),
                                 0xd8));
    src_yuy2 += 64;
    src_next += 64;
    dst_y += 32;
    dst_y_next += 32;
    dst_uv += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void I400ToJ400Row_AVX2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  const __m256i yg = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYToRgb));
  const __m256i yb = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYBiasToRgb));
  for (int x = 0; x < width; x += 32) {
    const __m256i raw =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y));
    src_y += 32;
    __m256i lo = _mm256_unpacklo_epi8(raw, raw);
    __m256i hi = _mm256_unpackhi_epi8(raw, raw);
    lo = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(lo, yg), yb), 6);
    hi = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(hi, yg), yb), 6);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y),
                        _mm256_packus_epi16(lo, hi));
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void UYVYToJ400Row_AVX2(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  const __m256i yg = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYToRgb));
  const __m256i yb = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYBiasToRgb));
  const __m256i shuf_y = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleUYVYY)));
  for (int x = 0; x < width; x += 32) {
    __m256i a = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy)), shuf_y);
    __m256i b = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy + 32)),
        shuf_y);
    src_uyvy += 64;
    a = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(a, yg), yb), 6);
    b = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(b, yg), yb), 6);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void YUY2ToJ400Row_AVX2(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  const __m256i yg = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYToRgb));
  const __m256i yb = _mm256_loadu_si256(
      reinterpret_cast<const __m256i*>(yuvconstants->kYBiasToRgb));
  const __m256i shuf_y = _mm256_broadcastsi128_si256(
      _mm_load_si128(reinterpret_cast<const __m128i*>(kShuffleYUY2Y)));
  for (int x = 0; x < width; x += 32) {
    __m256i a = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2)), shuf_y);
    __m256i b = _mm256_shuffle_epi8(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2 + 32)),
        shuf_y);
    src_yuy2 += 64;
    a = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(a, yg), yb), 6);
    b = _mm256_srai_epi16(_mm256_adds_epi16(_mm256_mulhi_epu16(b, yg), yb), 6);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void J400ToI400Row_AVX2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const __m256i v_scale = _mm256_set1_epi16(scale);
  const __m256i v_add =
      _mm256_set1_epi16(static_cast<int16_t>(argbconstants->kAddY[0]));
  const __m256i zero = _mm256_setzero_si256();
  for (int x = 0; x < width; x += 32) {
    const __m256i raw =
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_y));
    src_y += 32;
    __m256i lo = _mm256_unpacklo_epi8(raw, zero);
    __m256i hi = _mm256_unpackhi_epi8(raw, zero);
    lo = _mm256_srli_epi16(
        _mm256_add_epi16(_mm256_mullo_epi16(lo, v_scale), v_add), 8);
    hi = _mm256_srli_epi16(
        _mm256_add_epi16(_mm256_mullo_epi16(hi, v_scale), v_add), 8);
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(dst_y),
                        _mm256_packus_epi16(lo, hi));
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void UYVYToI400MatrixRow_AVX2(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const __m256i v_scale = _mm256_set1_epi16(scale);
  const __m256i v_add =
      _mm256_set1_epi16(static_cast<int16_t>(argbconstants->kAddY[0]));
  for (int x = 0; x < width; x += 32) {
    __m256i a = _mm256_srli_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy)), 8);
    __m256i b = _mm256_srli_epi16(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_uyvy + 32)), 8);
    src_uyvy += 64;
    a = _mm256_srli_epi16(
        _mm256_add_epi16(_mm256_mullo_epi16(a, v_scale), v_add), 8);
    b = _mm256_srli_epi16(
        _mm256_add_epi16(_mm256_mullo_epi16(b, v_scale), v_add), 8);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    dst_y += 32;
  }
  _mm256_zeroupper();
}

LYE_WIN_TARGET_AVX2
void YUY2ToI400MatrixRow_AVX2(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const __m256i v_scale = _mm256_set1_epi16(scale);
  const __m256i v_add =
      _mm256_set1_epi16(static_cast<int16_t>(argbconstants->kAddY[0]));
  const __m256i mask = _mm256_set1_epi16(0x00ff);
  for (int x = 0; x < width; x += 32) {
    __m256i a = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2)), mask);
    __m256i b = _mm256_and_si256(
        _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src_yuy2 + 32)),
        mask);
    src_yuy2 += 64;
    a = _mm256_srli_epi16(
        _mm256_add_epi16(_mm256_mullo_epi16(a, v_scale), v_add), 8);
    b = _mm256_srli_epi16(
        _mm256_add_epi16(_mm256_mullo_epi16(b, v_scale), v_add), 8);
    _mm256_storeu_si256(
        reinterpret_cast<__m256i*>(dst_y),
        _mm256_permute4x64_epi64(_mm256_packus_epi16(a, b), 0xd8));
    dst_y += 32;
  }
  _mm256_zeroupper();
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_USE_ROWWIN)
