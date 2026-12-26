#include "kernels.h"

// RISC-V Vector (RVV 1.0) intrinsics backend. Compiled in a dedicated
// -march=rv64gcv translation unit; arbitrary tail widths are handled natively
// via vsetvl without _Any_ wrappers. Matches libyuv's compact ARM/RISC-V
// YuvConstants and ArgbConstants layouts.
#if defined(LYE_ENABLE_RVV) && defined(__riscv_vector)

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

namespace {

inline vuint8m1_t ClampShift6ToU8_RVV(vint32m4_t v, size_t vl) {
  vint32m4_t shifted = __riscv_vsra_vx_i32m4(v, 6, vl);
  shifted = __riscv_vmax_vx_i32m4(shifted, 0, vl);
  shifted = __riscv_vmin_vx_i32m4(shifted, 255, vl);
  vuint16m2_t u16 = __riscv_vncvt_x_x_w_u16m2(
      __riscv_vreinterpret_v_i32m4_u32m4(shifted), vl);
  return __riscv_vncvt_x_x_w_u8m1(u16, vl);
}

template <bool kIsUyvy>
inline void Packed422ToRGB24_RVV(
    const uint8_t* src,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  const uint8_t ub = yuvconstants->kUVCoeff[0];
  const uint8_t vr = yuvconstants->kUVCoeff[1];
  const uint8_t ug = yuvconstants->kUVCoeff[2];
  const uint8_t vg = yuvconstants->kUVCoeff[3];
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t bb = yuvconstants->kRGBCoeffBias[1];
  const int32_t bg = yuvconstants->kRGBCoeffBias[2];
  const int32_t br = yuvconstants->kRGBCoeffBias[3];

  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    // Select chroma-pair count first (matching upstream row_rvv.cc READYUV422)
    // so every non-final strip has even vl and aligns to whole 4:2:2 pairs.
    const size_t vl_pairs = __riscv_vsetvl_e8mf2((w + 1u) >> 1);
    const size_t vl = (vl_pairs * 2u < w) ? (vl_pairs * 2u) : w;

    const vuint8mf2x4_t seg = __riscv_vlseg4e8_v_u8mf2x4(src, vl_pairs);
    const vuint8mf2_t s0 = __riscv_vget_v_u8mf2x4_u8mf2(seg, 0);
    const vuint8mf2_t s1 = __riscv_vget_v_u8mf2x4_u8mf2(seg, 1);
    const vuint8mf2_t s2 = __riscv_vget_v_u8mf2x4_u8mf2(seg, 2);
    const vuint8mf2_t s3 = __riscv_vget_v_u8mf2x4_u8mf2(seg, 3);

    const vuint8mf2_t y_even = kIsUyvy ? s1 : s0;
    const vuint8mf2_t y_odd = kIsUyvy ? s3 : s2;
    const vuint8mf2_t u_half = kIsUyvy ? s0 : s1;
    const vuint8mf2_t v_half = kIsUyvy ? s2 : s3;

    // Interleave y_even/y_odd and duplicate u_half/v_half into e8m1 (2*pairs).
    const vuint16m1_t y_inter = __riscv_vor_vv_u16m1(
        __riscv_vzext_vf2_u16m1(y_even, vl_pairs),
        __riscv_vsll_vx_u16m1(__riscv_vzext_vf2_u16m1(y_odd, vl_pairs), 8,
                              vl_pairs),
        vl_pairs);
    const vuint16m1_t u16_half = __riscv_vzext_vf2_u16m1(u_half, vl_pairs);
    const vuint16m1_t v16_half = __riscv_vzext_vf2_u16m1(v_half, vl_pairs);
    const vuint16m1_t u_dup = __riscv_vor_vv_u16m1(
        u16_half, __riscv_vsll_vx_u16m1(u16_half, 8, vl_pairs), vl_pairs);
    const vuint16m1_t v_dup = __riscv_vor_vv_u16m1(
        v16_half, __riscv_vsll_vx_u16m1(v16_half, 8, vl_pairs), vl_pairs);

    const vuint8m1_t vy = __riscv_vreinterpret_v_u16m1_u8m1(y_inter);
    const vuint8m1_t vu = __riscv_vreinterpret_v_u16m1_u8m1(u_dup);
    const vuint8m1_t vv = __riscv_vreinterpret_v_u16m1_u8m1(v_dup);

    const vuint16m2_t y_w = __riscv_vzext_vf2_u16m2(vy, vl);
    const vuint16m2_t y_0101 = __riscv_vor_vv_u16m2(
        y_w, __riscv_vsll_vx_u16m2(y_w, 8, vl), vl);
    const vint32m4_t y1 = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vzext_vf2_u32m4(__riscv_vmulhu_vx_u16m2(y_0101, yg, vl), vl));

    const vint32m4_t ub_u = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vzext_vf2_u32m4(__riscv_vwmulu_vx_u16m2(vu, ub, vl), vl));
    const vint32m4_t vr_v = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vzext_vf2_u32m4(__riscv_vwmulu_vx_u16m2(vv, vr, vl), vl));
    const vint32m4_t ug_u = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vzext_vf2_u32m4(__riscv_vwmulu_vx_u16m2(vu, ug, vl), vl));
    const vint32m4_t vg_v = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vzext_vf2_u32m4(__riscv_vwmulu_vx_u16m2(vv, vg, vl), vl));

    const vint32m4_t b32 =
        __riscv_vsub_vx_i32m4(__riscv_vadd_vv_i32m4(y1, ub_u, vl), bb, vl);
    const vint32m4_t g32 = __riscv_vsub_vv_i32m4(
        __riscv_vadd_vx_i32m4(y1, bg, vl),
        __riscv_vadd_vv_i32m4(ug_u, vg_v, vl), vl);
    const vint32m4_t r32 =
        __riscv_vsub_vx_i32m4(__riscv_vadd_vv_i32m4(y1, vr_v, vl), br, vl);

    const vuint8m1_t b8 = ClampShift6ToU8_RVV(b32, vl);
    const vuint8m1_t g8 = ClampShift6ToU8_RVV(g32, vl);
    const vuint8m1_t r8 = ClampShift6ToU8_RVV(r32, vl);

    __riscv_vsseg3e8_v_u8m1x3(dst_rgb24, __riscv_vcreate_v_u8m1x3(b8, g8, r8),
                              vl);

    src += vl_pairs * 4u;
    dst_rgb24 += vl * 3u;
    w -= vl;
  }
}

inline uint8_t RgbSampleToChroma_Scalar(uint8_t c0,
                                        uint8_t c1,
                                        uint8_t c2,
                                        int16_t w0,
                                        int16_t w1,
                                        int16_t w2,
                                        int32_t add_uv) {
  const int32_t dot = static_cast<int32_t>(w0) * c0 +
                      static_cast<int32_t>(w1) * c1 +
                      static_cast<int32_t>(w2) * c2;
  return static_cast<uint8_t>((add_uv - dot) >> 8);
}

template <bool kInterleavedNV12>
inline void RGBToUVImpl_RVV(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_a,
                            uint8_t* dst_b,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  const int16_t u0 = argbconstants->kRGBToU[0];
  const int16_t u1 = argbconstants->kRGBToU[1];
  const int16_t u2 = argbconstants->kRGBToU[2];
  const int16_t v0 = argbconstants->kRGBToV[0];
  const int16_t v1 = argbconstants->kRGBToV[1];
  const int16_t v2 = argbconstants->kRGBToV[2];
  const int32_t add_uv = static_cast<int32_t>(argbconstants->kAddUV[0]);

  size_t pairs = static_cast<size_t>(width >> 1);
  while (pairs > 0) {
    const size_t vl = __riscv_vsetvl_e8m1(pairs);
    const vuint8m1x6_t r0 = __riscv_vlseg6e8_v_u8m1x6(src_rgb, vl);
    const vuint8m1x6_t r1 = __riscv_vlseg6e8_v_u8m1x6(src_next, vl);

    vuint16m2_t s0 = __riscv_vwaddu_vv_u16m2(
        __riscv_vget_v_u8m1x6_u8m1(r0, 0), __riscv_vget_v_u8m1x6_u8m1(r0, 3),
        vl);
    s0 = __riscv_vwaddu_wv_u16m2(s0, __riscv_vget_v_u8m1x6_u8m1(r1, 0), vl);
    s0 = __riscv_vwaddu_wv_u16m2(s0, __riscv_vget_v_u8m1x6_u8m1(r1, 3), vl);
    const vint16m2_t c0 = __riscv_vreinterpret_v_u16m2_i16m2(
        __riscv_vsrl_vx_u16m2(__riscv_vadd_vx_u16m2(s0, 2u, vl), 2, vl));

    vuint16m2_t s1 = __riscv_vwaddu_vv_u16m2(
        __riscv_vget_v_u8m1x6_u8m1(r0, 1), __riscv_vget_v_u8m1x6_u8m1(r0, 4),
        vl);
    s1 = __riscv_vwaddu_wv_u16m2(s1, __riscv_vget_v_u8m1x6_u8m1(r1, 1), vl);
    s1 = __riscv_vwaddu_wv_u16m2(s1, __riscv_vget_v_u8m1x6_u8m1(r1, 4), vl);
    const vint16m2_t c1 = __riscv_vreinterpret_v_u16m2_i16m2(
        __riscv_vsrl_vx_u16m2(__riscv_vadd_vx_u16m2(s1, 2u, vl), 2, vl));

    vuint16m2_t s2 = __riscv_vwaddu_vv_u16m2(
        __riscv_vget_v_u8m1x6_u8m1(r0, 2), __riscv_vget_v_u8m1x6_u8m1(r0, 5),
        vl);
    s2 = __riscv_vwaddu_wv_u16m2(s2, __riscv_vget_v_u8m1x6_u8m1(r1, 2), vl);
    s2 = __riscv_vwaddu_wv_u16m2(s2, __riscv_vget_v_u8m1x6_u8m1(r1, 5), vl);
    const vint16m2_t c2 = __riscv_vreinterpret_v_u16m2_i16m2(
        __riscv_vsrl_vx_u16m2(__riscv_vadd_vx_u16m2(s2, 2u, vl), 2, vl));

    vint32m4_t dot_u = __riscv_vwmul_vx_i32m4(c0, u0, vl);
    dot_u = __riscv_vwmacc_vx_i32m4(dot_u, u1, c1, vl);
    dot_u = __riscv_vwmacc_vx_i32m4(dot_u, u2, c2, vl);
    const vint32m4_t u32 =
        __riscv_vsra_vx_i32m4(__riscv_vrsub_vx_i32m4(dot_u, add_uv, vl), 8, vl);
    const vuint8m1_t u8 = __riscv_vncvt_x_x_w_u8m1(
        __riscv_vncvt_x_x_w_u16m2(__riscv_vreinterpret_v_i32m4_u32m4(u32), vl),
        vl);

    vint32m4_t dot_v = __riscv_vwmul_vx_i32m4(c0, v0, vl);
    dot_v = __riscv_vwmacc_vx_i32m4(dot_v, v1, c1, vl);
    dot_v = __riscv_vwmacc_vx_i32m4(dot_v, v2, c2, vl);
    const vint32m4_t v32 =
        __riscv_vsra_vx_i32m4(__riscv_vrsub_vx_i32m4(dot_v, add_uv, vl), 8, vl);
    const vuint8m1_t v8 = __riscv_vncvt_x_x_w_u8m1(
        __riscv_vncvt_x_x_w_u16m2(__riscv_vreinterpret_v_i32m4_u32m4(v32), vl),
        vl);

    if (kInterleavedNV12) {
      __riscv_vsseg2e8_v_u8m1x2(dst_a, __riscv_vcreate_v_u8m1x2(u8, v8), vl);
      dst_a += vl * 2u;
    } else {
      __riscv_vse8_v_u8m1(dst_a, u8, vl);
      __riscv_vse8_v_u8m1(dst_b, v8, vl);
      dst_a += vl;
      dst_b += vl;
    }

    src_rgb += vl * 6u;
    src_next += vl * 6u;
    pairs -= vl;
  }

  if ((width & 1) != 0) {
    const uint8_t c0 =
        static_cast<uint8_t>((src_rgb[0] + src_next[0] + 1) >> 1);
    const uint8_t c1 =
        static_cast<uint8_t>((src_rgb[1] + src_next[1] + 1) >> 1);
    const uint8_t c2 =
        static_cast<uint8_t>((src_rgb[2] + src_next[2] + 1) >> 1);
    const uint8_t u_val =
        RgbSampleToChroma_Scalar(c0, c1, c2, u0, u1, u2, add_uv);
    const uint8_t v_val =
        RgbSampleToChroma_Scalar(c0, c1, c2, v0, v1, v2, add_uv);
    if (kInterleavedNV12) {
      dst_a[0] = u_val;
      dst_a[1] = v_val;
    } else {
      dst_a[0] = u_val;
      dst_b[0] = v_val;
    }
  }
}

}  // namespace

void YUY2ToRGB24Row_RVV(const uint8_t* src_yuy2,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  Packed422ToRGB24_RVV</*kIsUyvy=*/false>(src_yuy2, dst_rgb24, yuvconstants,
                                          width);
}

void UYVYToRGB24Row_RVV(const uint8_t* src_uyvy,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  Packed422ToRGB24_RVV</*kIsUyvy=*/true>(src_uyvy, dst_rgb24, yuvconstants,
                                         width);
}

void I400ToRGB24Row_RVV(const uint8_t* src_y,
                        uint8_t* dst_rgb24,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int32_t yb = yuvconstants->kRGBCoeffBias[4];
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m1(w);
    const vuint8m1_t vy = __riscv_vle8_v_u8m1(src_y, vl);
    const vuint16m2_t y_w = __riscv_vzext_vf2_u16m2(vy, vl);
    const vuint16m2_t y_0101 =
        __riscv_vor_vv_u16m2(y_w, __riscv_vsll_vx_u16m2(y_w, 8, vl), vl);
    const vint32m4_t y1 = __riscv_vreinterpret_v_u32m4_i32m4(
        __riscv_vzext_vf2_u32m4(__riscv_vmulhu_vx_u16m2(y_0101, yg, vl), vl));
    const vuint8m1_t g8 =
        ClampShift6ToU8_RVV(__riscv_vadd_vx_i32m4(y1, yb, vl), vl);
    __riscv_vsseg3e8_v_u8m1x3(dst_rgb24, __riscv_vcreate_v_u8m1x3(g8, g8, g8),
                              vl);
    src_y += vl;
    dst_rgb24 += vl * 3u;
    w -= vl;
  }
}

void J400ToRGB24Row_RVV(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2_t vy = __riscv_vle8_v_u8m2(src_y, vl);
    __riscv_vsseg3e8_v_u8m2x3(dst_rgb24, __riscv_vcreate_v_u8m2x3(vy, vy, vy),
                              vl);
    src_y += vl;
    dst_rgb24 += vl * 3u;
    w -= vl;
  }
}

void RGBToYRow_RVV(const uint8_t* src_rgb,
                   uint8_t* dst_y,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width) {
  const uint8_t y0 = argbconstants->kRGBToY[0];
  const uint8_t y1 = argbconstants->kRGBToY[1];
  const uint8_t y2 = argbconstants->kRGBToY[2];
  const uint16_t add_y = argbconstants->kAddY[0];
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x3_t rgb = __riscv_vlseg3e8_v_u8m2x3(src_rgb, vl);
    vuint16m4_t sum =
        __riscv_vwmulu_vx_u16m4(__riscv_vget_v_u8m2x3_u8m2(rgb, 0), y0, vl);
    sum = __riscv_vwmaccu_vx_u16m4(sum, y1, __riscv_vget_v_u8m2x3_u8m2(rgb, 1),
                                   vl);
    sum = __riscv_vwmaccu_vx_u16m4(sum, y2, __riscv_vget_v_u8m2x3_u8m2(rgb, 2),
                                   vl);
    sum = __riscv_vadd_vx_u16m4(sum, add_y, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vnsrl_wx_u8m2(sum, 8, vl), vl);
    src_rgb += vl * 3u;
    dst_y += vl;
    w -= vl;
  }
}

void RGBToNV12UVRow_RVV(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_uv,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  RGBToUVImpl_RVV</*kInterleavedNV12=*/true>(src_rgb, src_stride_rgb, dst_uv,
                                             nullptr, argbconstants, width);
}

void RGBToUVRow_RVV(const uint8_t* src_rgb,
                    int src_stride_rgb,
                    uint8_t* dst_u,
                    uint8_t* dst_v,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
  RGBToUVImpl_RVV</*kInterleavedNV12=*/false>(src_rgb, src_stride_rgb, dst_u,
                                              dst_v, argbconstants, width);
}

void UYVYToYRow_RVV(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x2_t seg = __riscv_vlseg2e8_v_u8m2x2(src_uyvy, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vget_v_u8m2x2_u8m2(seg, 1), vl);
    src_uyvy += vl * 2u;
    dst_y += vl;
    w -= vl;
  }
}

void YUY2ToYRow_RVV(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x2_t seg = __riscv_vlseg2e8_v_u8m2x2(src_yuy2, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vget_v_u8m2x2_u8m2(seg, 0), vl);
    src_yuy2 += vl * 2u;
    dst_y += vl;
    w -= vl;
  }
}

void UYVYToNVUVRow_RVV(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_uv,
                       int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  size_t uv_bytes = static_cast<size_t>((width + 1) & ~1);
  while (uv_bytes > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(uv_bytes);
    const vuint8m2x2_t s0 = __riscv_vlseg2e8_v_u8m2x2(src_uyvy, vl);
    const vuint8m2x2_t s1 = __riscv_vlseg2e8_v_u8m2x2(src_next, vl);
    const vuint8m2_t uv = __riscv_vaaddu_vv_u8m2(
        __riscv_vget_v_u8m2x2_u8m2(s0, 0), __riscv_vget_v_u8m2x2_u8m2(s1, 0),
        __RISCV_VXRM_RNU, vl);
    __riscv_vse8_v_u8m2(dst_uv, uv, vl);
    src_uyvy += vl * 2u;
    src_next += vl * 2u;
    dst_uv += vl;
    uv_bytes -= vl;
  }
}

void UYVYToNV12Row_RVV(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_y,
                       int dst_stride_y,
                       uint8_t* dst_uv,
                       int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  size_t even_w = static_cast<size_t>(width & ~1);
  while (even_w > 0) {
    size_t vl = __riscv_vsetvl_e8m2(even_w);
    if (vl < even_w) {
      vl &= ~size_t(1);
    }
    const vuint8m2x2_t s0 = __riscv_vlseg2e8_v_u8m2x2(src_uyvy, vl);
    const vuint8m2x2_t s1 = __riscv_vlseg2e8_v_u8m2x2(src_next, vl);
    const vuint8m2_t uv = __riscv_vaaddu_vv_u8m2(
        __riscv_vget_v_u8m2x2_u8m2(s0, 0), __riscv_vget_v_u8m2x2_u8m2(s1, 0),
        __RISCV_VXRM_RNU, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vget_v_u8m2x2_u8m2(s0, 1), vl);
    __riscv_vse8_v_u8m2(dst_y_next, __riscv_vget_v_u8m2x2_u8m2(s1, 1), vl);
    __riscv_vse8_v_u8m2(dst_uv, uv, vl);
    src_uyvy += vl * 2u;
    src_next += vl * 2u;
    dst_y += vl;
    dst_y_next += vl;
    dst_uv += vl;
    even_w -= vl;
  }
  if ((width & 1) != 0) {
    dst_y[0] = src_uyvy[1];
    dst_y_next[0] = src_next[1];
    dst_uv[0] = static_cast<uint8_t>((src_uyvy[0] + src_next[0] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_uyvy[2] + src_next[2] + 1) >> 1);
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_RVV) && defined(__riscv_vector)
