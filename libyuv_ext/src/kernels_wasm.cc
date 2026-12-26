#include "kernels.h"

#if defined(LYE_ENABLE_WASMSIMD)

#include <stddef.h>
#include <stdint.h>
#include <wasm_simd128.h>

// WebAssembly SIMD128 row kernels, modeled after upstream
// libyuv/source/row_wasm.cc. Tail widths are handled by
// libyuv_ext/src/kernels_any.cc.

namespace libyuv_ext {
namespace internal {

namespace {

// Keep v128 constants opaque to LLVM/Binaryen so they stay hoisted in Wasm
// locals outside hot loops rather than rematerializing per iteration.
static inline v128_t LoadConst(const void* p) {
  __asm__("" : "+r"(p));
  return wasm_v128_load(p);
}

static inline v128_t SplatConst8(int8_t v) {
  __asm__("" : "+r"(v));
  return wasm_i8x16_splat(v);
}

static inline v128_t SplatConst16(int16_t v) {
  __asm__("" : "+r"(v));
  return wasm_i16x8_splat(v);
}

static inline v128_t SplatConst32(int32_t v) {
  __asm__("" : "+r"(v));
  return wasm_i32x4_splat(v);
}

static inline v128_t SplatPair16(int16_t lo, int16_t hi) {
  const uint32_t u =
      static_cast<uint32_t>(static_cast<uint16_t>(lo)) |
      (static_cast<uint32_t>(static_cast<uint16_t>(hi)) << 16);
  return SplatConst32(static_cast<int32_t>(u));
}

static inline v128_t Splat4x2(int16_t a, int16_t b) {
  __asm__("" : "+r"(a), "+r"(b));
  return wasm_i16x8_make(a, a, a, a, b, b, b, b);
}

static inline v128_t ZipLo8(v128_t a, v128_t b) {
  return wasm_i8x16_shuffle(a, b, 0, 16, 1, 17, 2, 18, 3, 19, 4, 20, 5, 21, 6,
                            22, 7, 23);
}

static inline v128_t ZipHi8(v128_t a, v128_t b) {
  return wasm_i8x16_shuffle(a, b, 8, 24, 9, 25, 10, 26, 11, 27, 12, 28, 13, 29,
                            14, 30, 15, 31);
}

static inline v128_t MulAdd16(v128_t lo, v128_t hi, v128_t k0, v128_t k1) {
  return wasm_i16x8_add(wasm_i16x8_mul(lo, k0), wasm_i16x8_mul(hi, k1));
}

static inline v128_t HAddPairs16(v128_t t0, v128_t t1) {
  return wasm_i16x8_add(wasm_i16x8_shuffle(t0, t1, 0, 2, 4, 6, 8, 10, 12, 14),
                        wasm_i16x8_shuffle(t0, t1, 1, 3, 5, 7, 9, 11, 13, 15));
}

static inline v128_t HAddHalves64(v128_t t0, v128_t t1) {
  return wasm_i16x8_add(wasm_i64x2_shuffle(t0, t1, 0, 2),
                        wasm_i64x2_shuffle(t0, t1, 1, 3));
}

static inline v128_t SubShr8(v128_t bias, v128_t sum) {
  return wasm_u16x8_shr(wasm_i16x8_sub(bias, sum), 8);
}

static inline v128_t Avg2x2Pairs(v128_t a0,
                                 v128_t a1,
                                 v128_t b0,
                                 v128_t b1,
                                 v128_t two) {
  v128_t s0 = wasm_i16x8_add(a0, b0);
  v128_t s1 = wasm_i16x8_add(a1, b1);
  v128_t s = wasm_i16x8_add(wasm_i32x4_shuffle(s0, s1, 0, 2, 4, 6),
                            wasm_i32x4_shuffle(s0, s1, 1, 3, 5, 7));
  return wasm_u16x8_shr(wasm_i16x8_add(s, two), 2);
}

struct YuvCoefsWasm {
  v128_t ub, ug, vg, vr, yg, yb, x80, k00ff, k0101;
};

static inline void LoadYuvCoefs(const struct libyuv::YuvConstants* yc,
                                YuvCoefsWasm* c) {
  c->ub = wasm_i16x8_splat(static_cast<int16_t>(yc->kUVToB[0]));
  c->ug = wasm_i16x8_splat(static_cast<int16_t>(yc->kUVToG[0]));
  c->vg = wasm_i16x8_splat(static_cast<int16_t>(yc->kUVToG[1]));
  c->vr = wasm_i16x8_splat(static_cast<int16_t>(yc->kUVToR[1]));
  c->yg = wasm_i16x8_splat(yc->kYToRgb[0]);
  c->yb = wasm_i16x8_splat(yc->kYBiasToRgb[0]);
  c->x80 = SplatConst8(static_cast<int8_t>(-128));
  c->k00ff = SplatConst16(0x00ff);
  c->k0101 = SplatConst16(0x0101);
}

static inline v128_t Y16ToRgb(v128_t y16, const YuvCoefsWasm* c) {
  v128_t yg = c->yg;
  __asm__ volatile("" : "+r"(yg));
  v128_t lo = wasm_u32x4_extmul_low_u16x8(y16, yg);
  v128_t hi = wasm_u32x4_extmul_high_u16x8(y16, yg);
  return wasm_i16x8_add(wasm_i16x8_shuffle(lo, hi, 1, 3, 5, 7, 9, 11, 13, 15),
                        c->yb);
}

static inline v128_t YToRgb(v128_t y, const YuvCoefsWasm* c) {
  return Y16ToRgb(wasm_i16x8_mul(y, c->k0101), c);
}

static inline void YuvToRgb16(v128_t y,
                              v128_t uv,
                              const YuvCoefsWasm* c,
                              v128_t* rgb) {
  v128_t ye = YToRgb(wasm_v128_and(y, c->k00ff), c);
  v128_t yo = YToRgb(wasm_u16x8_shr(y, 8), c);
  v128_t uvs = wasm_v128_xor(uv, c->x80);
  v128_t ui = wasm_i16x8_shr(wasm_i16x8_shl(uvs, 8), 8);
  v128_t vi = wasm_i16x8_shr(uvs, 8);
  v128_t b = wasm_i16x8_mul(ui, c->ub);
  v128_t g =
      wasm_i16x8_add(wasm_i16x8_mul(ui, c->ug), wasm_i16x8_mul(vi, c->vg));
  v128_t r = wasm_i16x8_mul(vi, c->vr);
  rgb[0] = wasm_i16x8_add_sat(ye, b);
  rgb[1] = wasm_i16x8_add_sat(yo, b);
  rgb[2] = wasm_i16x8_sub_sat(ye, g);
  rgb[3] = wasm_i16x8_sub_sat(yo, g);
  rgb[4] = wasm_i16x8_add_sat(ye, r);
  rgb[5] = wasm_i16x8_add_sat(yo, r);
}

alignas(16) const uint8_t kYuvToRgb24Swizzle[96] = {
    0,   1,   128, 2,   3,   128, 4,   5,   128, 6,   7,   128, 8,   9,
    128, 10,  128, 128, 0,   128, 128, 8,   128, 128, 1,   128, 128, 9,
    128, 128, 2,   128, 3,   128, 4,   5,   128, 6,   7,   128, 8,   9,
    128, 10,  11,  128, 12,  13,  128, 10,  128, 128, 3,   128, 128, 11,
    128, 128, 4,   128, 128, 12,  128, 128, 128, 6,   7,   128, 8,   9,
    128, 10,  11,  128, 12,  13,  128, 14,  15,  128, 5,   128, 128, 13,
    128, 128, 6,   128, 128, 14,  128, 128, 7,   128, 128, 15};

alignas(16) const uint8_t kGrayToRgb24Swizzle[48] = {
    0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,
    5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10,
    10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15};

alignas(16) const uint8_t kRgbToPlanarSwizzle[64] = {
    0, 128, 3, 128, 6,  128, 9,  128, 2,   128, 5,   128, 8,   128, 11,  128,
    1, 128, 4, 128, 7,  128, 10, 128, 128, 128, 128, 128, 128, 128, 128, 128,
    4, 128, 7, 128, 10, 128, 13, 128, 6,   128, 9,   128, 12,  128, 15,  128,
    5, 128, 8, 128, 11, 128, 14, 128, 128, 128, 128, 128, 128, 128, 128, 128};

alignas(16) const uint8_t kRgbToPairsSwizzle[64] = {
    0, 128, 2,   128, 3, 128, 5,   128, 6,  128, 8,   128, 9,  128, 11,  128,
    1, 128, 128, 128, 4, 128, 128, 128, 7,  128, 128, 128, 10, 128, 128, 128,
    4, 128, 6,   128, 7, 128, 9,   128, 10, 128, 12,  128, 13, 128, 15,  128,
    5, 128, 128, 128, 8, 128, 128, 128, 11, 128, 128, 128, 14, 128, 128, 128};

static inline void StoreRGB24(const v128_t* rgb,
                              const v128_t* m,
                              uint8_t* dst_rgb24) {
  v128_t bg_e = wasm_u8x16_narrow_i16x8(wasm_i16x8_shr(rgb[0], 6),
                                        wasm_i16x8_shr(rgb[2], 6));
  v128_t bg_o = wasm_u8x16_narrow_i16x8(wasm_i16x8_shr(rgb[1], 6),
                                        wasm_i16x8_shr(rgb[3], 6));
  v128_t r = wasm_u8x16_narrow_i16x8(wasm_i16x8_shr(rgb[4], 6),
                                     wasm_i16x8_shr(rgb[5], 6));
  v128_t b = ZipLo8(bg_e, bg_o);
  v128_t g = ZipHi8(bg_e, bg_o);
  v128_t bg0 = ZipLo8(b, g);
  v128_t bg2 = ZipHi8(b, g);
  v128_t bg1 = wasm_i8x16_shuffle(bg0, bg2, 8, 9, 10, 11, 12, 13, 14, 15, 16,
                                  17, 18, 19, 20, 21, 22, 23);
  wasm_v128_store(dst_rgb24, wasm_v128_or(wasm_i8x16_swizzle(bg0, m[0]),
                                          wasm_i8x16_swizzle(r, m[1])));
  wasm_v128_store(dst_rgb24 + 16, wasm_v128_or(wasm_i8x16_swizzle(bg1, m[2]),
                                               wasm_i8x16_swizzle(r, m[3])));
  wasm_v128_store(dst_rgb24 + 32, wasm_v128_or(wasm_i8x16_swizzle(bg2, m[4]),
                                               wasm_i8x16_swizzle(r, m[5])));
}

template <bool kIsUyvy>
static inline void Packed422ToRGB24_Wasm(
    const uint8_t* src,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  YuvCoefsWasm c;
  LoadYuvCoefs(yuvconstants, &c);
  v128_t m[6];
  for (int i = 0; i < 6; ++i) {
    m[i] = LoadConst(kYuvToRgb24Swizzle + i * 16);
  }
  do {
    __asm__("" : "+r"(src), "+r"(dst_rgb24));
    v128_t s0 = wasm_v128_load(src);
    v128_t s1 = wasm_v128_load(src + 16);
    v128_t even = wasm_i8x16_shuffle(s0, s1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
                                     20, 22, 24, 26, 28, 30);
    v128_t odd = wasm_i8x16_shuffle(s0, s1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                    21, 23, 25, 27, 29, 31);
    v128_t y = kIsUyvy ? odd : even;
    v128_t uv = kIsUyvy ? even : odd;
    v128_t rgb[6];
    YuvToRgb16(y, uv, &c, rgb);
    StoreRGB24(rgb, m, dst_rgb24);
    src += 32;
    dst_rgb24 += 48;
    width -= 16;
  } while (width > 0);
}

template <bool kInterleavedNV12>
static inline void RGBToUVImpl_Wasm(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_a,
    uint8_t* dst_b,
    const struct libyuv::ArgbConstants* c,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  v128_t m[4];
  for (int i = 0; i < 4; ++i) {
    m[i] = LoadConst(kRgbToPairsSwizzle + i * 16);
  }
  v128_t two = SplatConst16(2);
  v128_t ku02 = SplatPair16(static_cast<int16_t>(c->kRGBToU[0]),
                            static_cast<int16_t>(c->kRGBToU[2]));
  v128_t ku13 = SplatPair16(static_cast<int16_t>(c->kRGBToU[1]), 0);
  v128_t kv02 = SplatPair16(static_cast<int16_t>(c->kRGBToV[0]),
                            static_cast<int16_t>(c->kRGBToV[2]));
  v128_t kv13 = SplatPair16(static_cast<int16_t>(c->kRGBToV[1]), 0);
  v128_t bias = SplatConst16(static_cast<int16_t>(c->kAddUV[0]));

  do {
    __asm__("" : "+r"(src_rgb), "+r"(src_next));
    v128_t lo[2], hi[2];
    {
      v128_t a0 = wasm_v128_load(src_rgb);
      v128_t a1 = wasm_v128_load(src_rgb + 12);
      v128_t b0 = wasm_v128_load(src_next);
      v128_t b1 = wasm_v128_load(src_next + 12);
      lo[0] = Avg2x2Pairs(wasm_i8x16_swizzle(a0, m[0]),
                          wasm_i8x16_swizzle(a1, m[0]),
                          wasm_i8x16_swizzle(b0, m[0]),
                          wasm_i8x16_swizzle(b1, m[0]), two);
      hi[0] = Avg2x2Pairs(wasm_i8x16_swizzle(a0, m[1]),
                          wasm_i8x16_swizzle(a1, m[1]),
                          wasm_i8x16_swizzle(b0, m[1]),
                          wasm_i8x16_swizzle(b1, m[1]), two);
    }
    {
      v128_t a0 = wasm_v128_load(src_rgb + 24);
      v128_t a1 = wasm_v128_load(src_rgb + 32);
      v128_t b0 = wasm_v128_load(src_next + 24);
      v128_t b1 = wasm_v128_load(src_next + 32);
      lo[1] = Avg2x2Pairs(wasm_i8x16_swizzle(a0, m[0]),
                          wasm_i8x16_swizzle(a1, m[2]),
                          wasm_i8x16_swizzle(b0, m[0]),
                          wasm_i8x16_swizzle(b1, m[2]), two);
      hi[1] = Avg2x2Pairs(wasm_i8x16_swizzle(a0, m[1]),
                          wasm_i8x16_swizzle(a1, m[3]),
                          wasm_i8x16_swizzle(b0, m[1]),
                          wasm_i8x16_swizzle(b1, m[3]), two);
    }
    v128_t u = HAddPairs16(MulAdd16(lo[0], hi[0], ku02, ku13),
                           MulAdd16(lo[1], hi[1], ku02, ku13));
    v128_t v = HAddPairs16(MulAdd16(lo[0], hi[0], kv02, kv13),
                           MulAdd16(lo[1], hi[1], kv02, kv13));
    v128_t uv = wasm_u8x16_narrow_i16x8(SubShr8(bias, u), SubShr8(bias, v));
    if (kInterleavedNV12) {
      v128_t inter = wasm_i8x16_shuffle(uv, uv, 0, 8, 1, 9, 2, 10, 3, 11, 4, 12,
                                        5, 13, 6, 14, 7, 15);
      wasm_v128_store(dst_a, inter);
      dst_a += 16;
    } else {
      wasm_v128_store64_lane(dst_a, uv, 0);
      wasm_v128_store64_lane(dst_b, uv, 1);
      dst_a += 8;
      dst_b += 8;
    }
    src_rgb += 48;
    src_next += 48;
    width -= 16;
  } while (width > 0);
}

}  // namespace

void YUY2ToRGB24Row_WASMSIMD(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  Packed422ToRGB24_Wasm</*kIsUyvy=*/false>(src_yuy2, dst_rgb24, yuvconstants,
                                           width);
}

void UYVYToRGB24Row_WASMSIMD(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  Packed422ToRGB24_Wasm</*kIsUyvy=*/true>(src_uyvy, dst_rgb24, yuvconstants,
                                          width);
}

void I400ToRGB24Row_WASMSIMD(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  if (width <= 0) {
    return;
  }
  YuvCoefsWasm c;
  LoadYuvCoefs(yuvconstants, &c);
  v128_t m0 = LoadConst(kGrayToRgb24Swizzle);
  v128_t m1 = LoadConst(kGrayToRgb24Swizzle + 16);
  v128_t m2 = LoadConst(kGrayToRgb24Swizzle + 32);
  do {
    __asm__("" : "+r"(dst_rgb24));
    v128_t y = wasm_v128_load(src_y);
    v128_t y0 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_low_u8x16(y), &c), 6);
    v128_t y1 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_high_u8x16(y), &c), 6);
    v128_t gray = wasm_u8x16_narrow_i16x8(y0, y1);
    wasm_v128_store(dst_rgb24, wasm_i8x16_swizzle(gray, m0));
    wasm_v128_store(dst_rgb24 + 16, wasm_i8x16_swizzle(gray, m1));
    wasm_v128_store(dst_rgb24 + 32, wasm_i8x16_swizzle(gray, m2));
    src_y += 16;
    dst_rgb24 += 48;
    width -= 16;
  } while (width > 0);
}

void J400ToRGB24Row_WASMSIMD(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width) {
  if (width <= 0) {
    return;
  }
  v128_t m0 = LoadConst(kGrayToRgb24Swizzle);
  v128_t m1 = LoadConst(kGrayToRgb24Swizzle + 16);
  v128_t m2 = LoadConst(kGrayToRgb24Swizzle + 32);
  do {
    __asm__("" : "+r"(dst_rgb24));
    v128_t y = wasm_v128_load(src_y);
    wasm_v128_store(dst_rgb24, wasm_i8x16_swizzle(y, m0));
    wasm_v128_store(dst_rgb24 + 16, wasm_i8x16_swizzle(y, m1));
    wasm_v128_store(dst_rgb24 + 32, wasm_i8x16_swizzle(y, m2));
    src_y += 16;
    dst_rgb24 += 48;
    width -= 16;
  } while (width > 0);
}

void RGBToYRow_WASMSIMD(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  v128_t m[4];
  for (int i = 0; i < 4; ++i) {
    m[i] = LoadConst(kRgbToPlanarSwizzle + i * 16);
  }
  v128_t k02 = Splat4x2(static_cast<int16_t>(argbconstants->kRGBToY[0]),
                        static_cast<int16_t>(argbconstants->kRGBToY[2]));
  v128_t k13 = Splat4x2(static_cast<int16_t>(argbconstants->kRGBToY[1]), 0);
  v128_t bias = SplatConst16(static_cast<int16_t>(argbconstants->kAddY[0]));
  do {
    __asm__("" : "+r"(src_rgb));
    v128_t t[4];
    for (int i = 0; i < 4; ++i) {
      v128_t s = wasm_v128_load(src_rgb + (i == 3 ? 32 : i * 12));
      t[i] = MulAdd16(wasm_i8x16_swizzle(s, m[i == 3 ? 2 : 0]),
                      wasm_i8x16_swizzle(s, m[i == 3 ? 3 : 1]), k02, k13);
    }
    v128_t y0 = wasm_i16x8_add(HAddHalves64(t[0], t[1]), bias);
    v128_t y1 = wasm_i16x8_add(HAddHalves64(t[2], t[3]), bias);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(wasm_u16x8_shr(y0, 8),
                                                   wasm_u16x8_shr(y1, 8)));
    src_rgb += 48;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void RGBToNV12UVRow_WASMSIMD(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width) {
  RGBToUVImpl_Wasm</*kInterleavedNV12=*/true>(src_rgb, src_stride_rgb, dst_uv,
                                              nullptr, argbconstants, width);
}

void RGBToUVRow_WASMSIMD(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  RGBToUVImpl_Wasm</*kInterleavedNV12=*/false>(src_rgb, src_stride_rgb, dst_u,
                                               dst_v, argbconstants, width);
}

void UYVYToYRow_WASMSIMD(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  do {
    __asm__("" : "+r"(src_uyvy));
    v128_t s0 = wasm_v128_load(src_uyvy);
    v128_t s1 = wasm_v128_load(src_uyvy + 16);
    wasm_v128_store(dst_y, wasm_i8x16_shuffle(s0, s1, 1, 3, 5, 7, 9, 11, 13, 15,
                                              17, 19, 21, 23, 25, 27, 29, 31));
    src_uyvy += 32;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void YUY2ToYRow_WASMSIMD(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  if (width <= 0) {
    return;
  }
  do {
    __asm__("" : "+r"(src_yuy2));
    v128_t s0 = wasm_v128_load(src_yuy2);
    v128_t s1 = wasm_v128_load(src_yuy2 + 16);
    wasm_v128_store(dst_y, wasm_i8x16_shuffle(s0, s1, 0, 2, 4, 6, 8, 10, 12, 14,
                                              16, 18, 20, 22, 24, 26, 28, 30));
    src_yuy2 += 32;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void I400ToJ400Row_WASMSIMD(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width) {
  if (width <= 0) {
    return;
  }
  YuvCoefsWasm c;
  LoadYuvCoefs(yuvconstants, &c);
  do {
    __asm__("" : "+r"(src_y), "+r"(dst_y));
    v128_t y = wasm_v128_load(src_y);
    v128_t y0 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_low_u8x16(y), &c), 6);
    v128_t y1 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_high_u8x16(y), &c), 6);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(y0, y1));
    src_y += 16;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void UYVYToJ400Row_WASMSIMD(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width) {
  if (width <= 0) {
    return;
  }
  YuvCoefsWasm c;
  LoadYuvCoefs(yuvconstants, &c);
  do {
    __asm__("" : "+r"(src_uyvy), "+r"(dst_y));
    v128_t s0 = wasm_v128_load(src_uyvy);
    v128_t s1 = wasm_v128_load(src_uyvy + 16);
    v128_t y = wasm_i8x16_shuffle(s0, s1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                  21, 23, 25, 27, 29, 31);
    v128_t y0 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_low_u8x16(y), &c), 6);
    v128_t y1 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_high_u8x16(y), &c), 6);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(y0, y1));
    src_uyvy += 32;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void YUY2ToJ400Row_WASMSIMD(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width) {
  if (width <= 0) {
    return;
  }
  YuvCoefsWasm c;
  LoadYuvCoefs(yuvconstants, &c);
  do {
    __asm__("" : "+r"(src_yuy2), "+r"(dst_y));
    v128_t s0 = wasm_v128_load(src_yuy2);
    v128_t s1 = wasm_v128_load(src_yuy2 + 16);
    v128_t y = wasm_i8x16_shuffle(s0, s1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
                                  20, 22, 24, 26, 28, 30);
    v128_t y0 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_low_u8x16(y), &c), 6);
    v128_t y1 = wasm_i16x8_shr(YToRgb(wasm_u16x8_extend_high_u8x16(y), &c), 6);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(y0, y1));
    src_yuy2 += 32;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void J400ToI400Row_WASMSIMD(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  if (width <= 0) {
    return;
  }
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  v128_t v_scale = SplatConst16(scale);
  v128_t v_add = SplatConst16(static_cast<int16_t>(argbconstants->kAddY[0]));
  do {
    __asm__("" : "+r"(src_y), "+r"(dst_y));
    v128_t y = wasm_v128_load(src_y);
    v128_t y0 = wasm_u16x8_shr(
        wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_low_u8x16(y), v_scale),
                       v_add),
        8);
    v128_t y1 = wasm_u16x8_shr(
        wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_high_u8x16(y), v_scale),
                       v_add),
        8);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(y0, y1));
    src_y += 16;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void UYVYToI400MatrixRow_WASMSIMD(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  v128_t v_scale = SplatConst16(scale);
  v128_t v_add = SplatConst16(static_cast<int16_t>(argbconstants->kAddY[0]));
  do {
    __asm__("" : "+r"(src_uyvy), "+r"(dst_y));
    v128_t s0 = wasm_v128_load(src_uyvy);
    v128_t s1 = wasm_v128_load(src_uyvy + 16);
    v128_t y = wasm_i8x16_shuffle(s0, s1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                  21, 23, 25, 27, 29, 31);
    v128_t y0 = wasm_u16x8_shr(
        wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_low_u8x16(y), v_scale),
                       v_add),
        8);
    v128_t y1 = wasm_u16x8_shr(
        wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_high_u8x16(y), v_scale),
                       v_add),
        8);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(y0, y1));
    src_uyvy += 32;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void YUY2ToI400MatrixRow_WASMSIMD(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const int16_t scale = static_cast<int16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  v128_t v_scale = SplatConst16(scale);
  v128_t v_add = SplatConst16(static_cast<int16_t>(argbconstants->kAddY[0]));
  do {
    __asm__("" : "+r"(src_yuy2), "+r"(dst_y));
    v128_t s0 = wasm_v128_load(src_yuy2);
    v128_t s1 = wasm_v128_load(src_yuy2 + 16);
    v128_t y = wasm_i8x16_shuffle(s0, s1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
                                  20, 22, 24, 26, 28, 30);
    v128_t y0 = wasm_u16x8_shr(
        wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_low_u8x16(y), v_scale),
                       v_add),
        8);
    v128_t y1 = wasm_u16x8_shr(
        wasm_i16x8_add(wasm_i16x8_mul(wasm_u16x8_extend_high_u8x16(y), v_scale),
                       v_add),
        8);
    wasm_v128_store(dst_y, wasm_u8x16_narrow_i16x8(y0, y1));
    src_yuy2 += 32;
    dst_y += 16;
    width -= 16;
  } while (width > 0);
}

void UYVYToNVUVRow_WASMSIMD(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  do {
    __asm__("" : "+r"(src_uyvy), "+r"(src_next));
    v128_t r0 = wasm_u8x16_avgr(wasm_v128_load(src_uyvy),
                                wasm_v128_load(src_next));
    v128_t r1 = wasm_u8x16_avgr(wasm_v128_load(src_uyvy + 16),
                                wasm_v128_load(src_next + 16));
    wasm_v128_store(
        dst_uv, wasm_i8x16_shuffle(r0, r1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
                                   20, 22, 24, 26, 28, 30));
    src_uyvy += 32;
    src_next += 32;
    dst_uv += 16;
    width -= 16;
  } while (width > 0);
}

void UYVYToNV12Row_WASMSIMD(const uint8_t* src_uyvy,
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
  do {
    __asm__("" : "+r"(src_uyvy), "+r"(src_next));
    v128_t a0 = wasm_v128_load(src_uyvy);
    v128_t a1 = wasm_v128_load(src_uyvy + 16);
    v128_t b0 = wasm_v128_load(src_next);
    v128_t b1 = wasm_v128_load(src_next + 16);
    v128_t y0 = wasm_i8x16_shuffle(a0, a1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                   21, 23, 25, 27, 29, 31);
    v128_t y1 = wasm_i8x16_shuffle(b0, b1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                   21, 23, 25, 27, 29, 31);
    v128_t avg0 = wasm_u8x16_avgr(a0, b0);
    v128_t avg1 = wasm_u8x16_avgr(a1, b1);
    v128_t uv = wasm_i8x16_shuffle(avg0, avg1, 0, 2, 4, 6, 8, 10, 12, 14, 16,
                                   18, 20, 22, 24, 26, 28, 30);
    wasm_v128_store(dst_y, y0);
    wasm_v128_store(dst_y_next, y1);
    wasm_v128_store(dst_uv, uv);
    src_uyvy += 32;
    src_next += 32;
    dst_y += 16;
    dst_y_next += 16;
    dst_uv += 16;
    width -= 16;
  } while (width > 0);
}

void YUY2ToNVUVRow_WASMSIMD(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  do {
    __asm__("" : "+r"(src_yuy2), "+r"(src_next));
    v128_t r0 = wasm_u8x16_avgr(wasm_v128_load(src_yuy2),
                                wasm_v128_load(src_next));
    v128_t r1 = wasm_u8x16_avgr(wasm_v128_load(src_yuy2 + 16),
                                wasm_v128_load(src_next + 16));
    wasm_v128_store(
        dst_uv, wasm_i8x16_shuffle(r0, r1, 1, 3, 5, 7, 9, 11, 13, 15, 17, 19,
                                   21, 23, 25, 27, 29, 31));
    src_yuy2 += 32;
    src_next += 32;
    dst_uv += 16;
    width -= 16;
  } while (width > 0);
}

void YUY2ToNV12Row_WASMSIMD(const uint8_t* src_yuy2,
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
  do {
    __asm__("" : "+r"(src_yuy2), "+r"(src_next));
    v128_t a0 = wasm_v128_load(src_yuy2);
    v128_t a1 = wasm_v128_load(src_yuy2 + 16);
    v128_t b0 = wasm_v128_load(src_next);
    v128_t b1 = wasm_v128_load(src_next + 16);
    v128_t y0 = wasm_i8x16_shuffle(a0, a1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
                                   20, 22, 24, 26, 28, 30);
    v128_t y1 = wasm_i8x16_shuffle(b0, b1, 0, 2, 4, 6, 8, 10, 12, 14, 16, 18,
                                   20, 22, 24, 26, 28, 30);
    v128_t avg0 = wasm_u8x16_avgr(a0, b0);
    v128_t avg1 = wasm_u8x16_avgr(a1, b1);
    v128_t uv = wasm_i8x16_shuffle(avg0, avg1, 1, 3, 5, 7, 9, 11, 13, 15, 17,
                                   19, 21, 23, 25, 27, 29, 31);
    wasm_v128_store(dst_y, y0);
    wasm_v128_store(dst_y_next, y1);
    wasm_v128_store(dst_uv, uv);
    src_yuy2 += 32;
    src_next += 32;
    dst_y += 16;
    dst_y_next += 16;
    dst_uv += 16;
    width -= 16;
  } while (width > 0);
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_WASMSIMD)
