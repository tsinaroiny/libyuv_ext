#include "kernels.h"

// RISC-V Vector (RVV 1.0) intrinsics backend. Compiled in a dedicated
// -march=rv64gcv translation unit; arbitrary tail widths are handled natively
// via vsetvl without _Any_ wrappers. Matches libyuv's compact ARM/RISC-V
// YuvConstants/ArgbConstants layouts and 16-bit (e16) arithmetic pipeline
// (vssubu + vnclipu with RDN truncation, vlseg3e8 rather than vlseg6e8).
#if defined(LYE_ENABLE_RVV) && defined(__riscv_vector)

#include <riscv_vector.h>
#include <stddef.h>
#include <stdint.h>

namespace libyuv_ext {
namespace internal {

namespace {

template <bool kIsUyvy>
inline void Packed422ToRGB24_RVV(
    const uint8_t* src,
    uint8_t* dst_rgb24,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t ub = yuvconstants->kUVCoeff[0];
  const uint8_t vr = yuvconstants->kUVCoeff[1];
  const uint8_t ug = yuvconstants->kUVCoeff[2];
  const uint8_t vg = yuvconstants->kUVCoeff[3];
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const uint16_t bb = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[1]);
  const uint16_t bg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[2]);
  const uint16_t br = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[3]);

  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    // Select chroma-pair count first (matching upstream row_rvv.cc READYUV422)
    // so every non-final strip has even vl and aligns to whole 4:2:2 pairs.
    const size_t vl_pairs = __riscv_vsetvl_e8m1((w + 1u) >> 1);
    const size_t vl = (vl_pairs * 2u < w) ? (vl_pairs * 2u) : w;

    const vuint8m1x4_t seg = __riscv_vlseg4e8_v_u8m1x4(src, vl_pairs);
    const vuint8m1_t s0 = __riscv_vget_v_u8m1x4_u8m1(seg, 0);
    const vuint8m1_t s1 = __riscv_vget_v_u8m1x4_u8m1(seg, 1);
    const vuint8m1_t s2 = __riscv_vget_v_u8m1x4_u8m1(seg, 2);
    const vuint8m1_t s3 = __riscv_vget_v_u8m1x4_u8m1(seg, 3);

    const vuint8m1_t y_even = kIsUyvy ? s1 : s0;
    const vuint8m1_t y_odd = kIsUyvy ? s3 : s2;
    const vuint8m1_t u_half = kIsUyvy ? s0 : s1;
    const vuint8m1_t v_half = kIsUyvy ? s2 : s3;

    // Interleave y_even/y_odd and duplicate u_half/v_half into e8m2 (2*pairs).
    const vuint16m2_t y_inter = __riscv_vor_vv_u16m2(
        __riscv_vzext_vf2_u16m2(y_even, vl_pairs),
        __riscv_vsll_vx_u16m2(__riscv_vzext_vf2_u16m2(y_odd, vl_pairs), 8,
                              vl_pairs),
        vl_pairs);
    const vuint16m2_t u_dup = __riscv_vmul_vx_u16m2(
        __riscv_vzext_vf2_u16m2(u_half, vl_pairs), 0x0101u, vl_pairs);
    const vuint16m2_t v_dup = __riscv_vmul_vx_u16m2(
        __riscv_vzext_vf2_u16m2(v_half, vl_pairs), 0x0101u, vl_pairs);

    const vuint8m2_t vy = __riscv_vreinterpret_v_u16m2_u8m2(y_inter);
    const vuint8m2_t vu = __riscv_vreinterpret_v_u16m2_u8m2(u_dup);
    const vuint8m2_t vv = __riscv_vreinterpret_v_u16m2_u8m2(v_dup);

    // Pure 16-bit (e16m4) YUV -> RGB pipeline matching upstream row_rvv.cc:
    // y1 = mulhu(y * 0x0101, yg), then unsigned saturating subtract + vnclipu.
    const vuint16m4_t y_0101 = __riscv_vmul_vx_u16m4(
        __riscv_vzext_vf2_u16m4(vy, vl), 0x0101u, vl);
    const vuint16m4_t y1 = __riscv_vmulhu_vx_u16m4(y_0101, yg, vl);

    vuint16m4_t ug_vg = __riscv_vwmulu_vx_u16m4(vu, ug, vl);
    ug_vg = __riscv_vwmaccu_vx_u16m4(ug_vg, vg, vv, vl);

    const vuint16m4_t b16 = __riscv_vssubu_vx_u16m4(
        __riscv_vwmaccu_vx_u16m4(y1, ub, vu, vl), bb, vl);
    const vuint16m4_t g16 = __riscv_vssubu_vv_u16m4(
        __riscv_vadd_vx_u16m4(y1, bg, vl), ug_vg, vl);
    const vuint16m4_t r16 = __riscv_vssubu_vx_u16m4(
        __riscv_vwmaccu_vx_u16m4(y1, vr, vv, vl), br, vl);

    const vuint8m2_t b8 = __riscv_vnclipu_wx_u8m2(b16, 6, __RISCV_VXRM_RDN, vl);
    const vuint8m2_t g8 = __riscv_vnclipu_wx_u8m2(g16, 6, __RISCV_VXRM_RDN, vl);
    const vuint8m2_t r8 = __riscv_vnclipu_wx_u8m2(r16, 6, __RISCV_VXRM_RDN, vl);

    __riscv_vsseg3e8_v_u8m2x3(dst_rgb24, __riscv_vcreate_v_u8m2x3(b8, g8, r8),
                              vl);

    src += vl_pairs * 4u;
    dst_rgb24 += vl * 3u;
    w -= vl;
  }
}

inline vuint16m2_t Avg2x2Channel_RVV(vuint8m2_t row0,
                                     vuint8m2_t row1,
                                     size_t vl_pairs) {
  const vuint16m2_t a16 = __riscv_vreinterpret_v_u8m2_u16m2(row0);
  const vuint16m2_t b16 = __riscv_vreinterpret_v_u8m2_u16m2(row1);
  vuint16m2_t sum = __riscv_vadd_vv_u16m2(
      __riscv_vand_vx_u16m2(a16, 0x00ffu, vl_pairs),
      __riscv_vsrl_vx_u16m2(a16, 8, vl_pairs), vl_pairs);
  sum = __riscv_vadd_vv_u16m2(
      sum, __riscv_vand_vx_u16m2(b16, 0x00ffu, vl_pairs), vl_pairs);
  sum = __riscv_vadd_vv_u16m2(
      sum, __riscv_vsrl_vx_u16m2(b16, 8, vl_pairs), vl_pairs);
  // (sum + 2) >> 2 via rounding shift-right-logical (VXRM_RNU adds 1 << 1).
  return __riscv_vssrl_vx_u16m2(sum, 2, __RISCV_VXRM_RNU, vl_pairs);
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
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  const int16_t u0_s = argbconstants->kRGBToU[0];
  const int16_t u1_s = argbconstants->kRGBToU[1];
  const int16_t u2_s = argbconstants->kRGBToU[2];
  const int16_t v0_s = argbconstants->kRGBToV[0];
  const int16_t v1_s = argbconstants->kRGBToV[1];
  const int16_t v2_s = argbconstants->kRGBToV[2];
  const uint16_t u0 = static_cast<uint16_t>(u0_s);
  const uint16_t u1 = static_cast<uint16_t>(u1_s);
  const uint16_t u2 = static_cast<uint16_t>(u2_s);
  const uint16_t v0 = static_cast<uint16_t>(v0_s);
  const uint16_t v1 = static_cast<uint16_t>(v1_s);
  const uint16_t v2 = static_cast<uint16_t>(v2_s);
  const uint16_t add_uv = argbconstants->kAddUV[0];

  size_t pairs = static_cast<size_t>(width >> 1);
  while (pairs > 0) {
    // Load 2 * vl pixels via vlseg3e8 (NFIELDS=3) instead of vlseg6e8, then
    // fold adjacent pairs and evaluate (add_uv - dot) >> 8 entirely in e16m2
    // two's-complement modulo 2^16 arithmetic (no 32-bit widening).
    const size_t vl = __riscv_vsetvl_e8m1(pairs);
    const size_t vl_px = vl * 2u;
    const vuint8m2x3_t r0 = __riscv_vlseg3e8_v_u8m2x3(src_rgb, vl_px);
    const vuint8m2x3_t r1 = __riscv_vlseg3e8_v_u8m2x3(src_next, vl_px);

    const vuint16m2_t c0 = Avg2x2Channel_RVV(
        __riscv_vget_v_u8m2x3_u8m2(r0, 0),
        __riscv_vget_v_u8m2x3_u8m2(r1, 0), vl);
    const vuint16m2_t c1 = Avg2x2Channel_RVV(
        __riscv_vget_v_u8m2x3_u8m2(r0, 1),
        __riscv_vget_v_u8m2x3_u8m2(r1, 1), vl);
    const vuint16m2_t c2 = Avg2x2Channel_RVV(
        __riscv_vget_v_u8m2x3_u8m2(r0, 2),
        __riscv_vget_v_u8m2x3_u8m2(r1, 2), vl);

    vuint16m2_t acc_u = __riscv_vmv_v_x_u16m2(add_uv, vl);
    acc_u = __riscv_vnmsac_vx_u16m2(acc_u, u0, c0, vl);
    acc_u = __riscv_vnmsac_vx_u16m2(acc_u, u1, c1, vl);
    acc_u = __riscv_vnmsac_vx_u16m2(acc_u, u2, c2, vl);
    const vuint8m1_t u8 = __riscv_vnsrl_wx_u8m1(acc_u, 8, vl);

    vuint16m2_t acc_v = __riscv_vmv_v_x_u16m2(add_uv, vl);
    acc_v = __riscv_vnmsac_vx_u16m2(acc_v, v0, c0, vl);
    acc_v = __riscv_vnmsac_vx_u16m2(acc_v, v1, c1, vl);
    acc_v = __riscv_vnmsac_vx_u16m2(acc_v, v2, c2, vl);
    const vuint8m1_t v8 = __riscv_vnsrl_wx_u8m1(acc_v, 8, vl);

    if (kInterleavedNV12) {
      __riscv_vsseg2e8_v_u8m1x2(dst_a, __riscv_vcreate_v_u8m1x2(u8, v8), vl);
      dst_a += vl * 2u;
    } else {
      __riscv_vse8_v_u8m1(dst_a, u8, vl);
      __riscv_vse8_v_u8m1(dst_b, v8, vl);
      dst_a += vl;
      dst_b += vl;
    }

    src_rgb += vl_px * 3u;
    src_next += vl_px * 3u;
    pairs -= vl;
  }

  if ((width & 1) != 0) {
    const uint8_t c0 =
        static_cast<uint8_t>((src_rgb[0] + src_next[0] + 1) >> 1);
    const uint8_t c1 =
        static_cast<uint8_t>((src_rgb[1] + src_next[1] + 1) >> 1);
    const uint8_t c2 =
        static_cast<uint8_t>((src_rgb[2] + src_next[2] + 1) >> 1);
    const int32_t add_uv32 = static_cast<int32_t>(add_uv);
    const uint8_t u_val =
        RgbSampleToChroma_Scalar(c0, c1, c2, u0_s, u1_s, u2_s, add_uv32);
    const uint8_t v_val =
        RgbSampleToChroma_Scalar(c0, c1, c2, v0_s, v1_s, v2_s, add_uv32);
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
  if (width <= 0) {
    return;
  }
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int16_t yb = yuvconstants->kRGBCoeffBias[4];
  const bool yb_nonneg = (yb >= 0);
  const uint16_t yb_mag = yb_nonneg
                              ? static_cast<uint16_t>(yb)
                              : static_cast<uint16_t>(-static_cast<int32_t>(yb));

  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2_t vy = __riscv_vle8_v_u8m2(src_y, vl);
    const vuint16m4_t y_0101 = __riscv_vmul_vx_u16m4(
        __riscv_vzext_vf2_u16m4(vy, vl), 0x0101u, vl);
    vuint16m4_t y1 = __riscv_vmulhu_vx_u16m4(y_0101, yg, vl);
    y1 = yb_nonneg ? __riscv_vsaddu_vx_u16m4(y1, yb_mag, vl)
                   : __riscv_vssubu_vx_u16m4(y1, yb_mag, vl);
    const vuint8m2_t g8 = __riscv_vnclipu_wx_u8m2(y1, 6, __RISCV_VXRM_RDN, vl);
    __riscv_vsseg3e8_v_u8m2x3(dst_rgb24, __riscv_vcreate_v_u8m2x3(g8, g8, g8),
                              vl);
    src_y += vl;
    dst_rgb24 += vl * 3u;
    w -= vl;
  }
}

void J400ToRGB24Row_RVV(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  if (width <= 0) {
    return;
  }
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
  if (width <= 0) {
    return;
  }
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
  if (width <= 0) {
    return;
  }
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
  if (width <= 0) {
    return;
  }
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

void I400ToJ400Row_RVV(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int16_t yb = yuvconstants->kRGBCoeffBias[4];
  const bool yb_nonneg = (yb >= 0);
  const uint16_t yb_mag = yb_nonneg
                              ? static_cast<uint16_t>(yb)
                              : static_cast<uint16_t>(-static_cast<int32_t>(yb));
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2_t vy = __riscv_vle8_v_u8m2(src_y, vl);
    const vuint16m4_t y_0101 = __riscv_vmul_vx_u16m4(
        __riscv_vzext_vf2_u16m4(vy, vl), 0x0101u, vl);
    vuint16m4_t y1 = __riscv_vmulhu_vx_u16m4(y_0101, yg, vl);
    y1 = yb_nonneg ? __riscv_vsaddu_vx_u16m4(y1, yb_mag, vl)
                   : __riscv_vssubu_vx_u16m4(y1, yb_mag, vl);
    __riscv_vse8_v_u8m2(
        dst_y, __riscv_vnclipu_wx_u8m2(y1, 6, __RISCV_VXRM_RDN, vl), vl);
    src_y += vl;
    dst_y += vl;
    w -= vl;
  }
}

void UYVYToJ400Row_RVV(const uint8_t* src_uyvy,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int16_t yb = yuvconstants->kRGBCoeffBias[4];
  const bool yb_nonneg = (yb >= 0);
  const uint16_t yb_mag = yb_nonneg
                              ? static_cast<uint16_t>(yb)
                              : static_cast<uint16_t>(-static_cast<int32_t>(yb));
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x2_t seg = __riscv_vlseg2e8_v_u8m2x2(src_uyvy, vl);
    const vuint8m2_t vy = __riscv_vget_v_u8m2x2_u8m2(seg, 1);
    const vuint16m4_t y_0101 = __riscv_vmul_vx_u16m4(
        __riscv_vzext_vf2_u16m4(vy, vl), 0x0101u, vl);
    vuint16m4_t y1 = __riscv_vmulhu_vx_u16m4(y_0101, yg, vl);
    y1 = yb_nonneg ? __riscv_vsaddu_vx_u16m4(y1, yb_mag, vl)
                   : __riscv_vssubu_vx_u16m4(y1, yb_mag, vl);
    __riscv_vse8_v_u8m2(
        dst_y, __riscv_vnclipu_wx_u8m2(y1, 6, __RISCV_VXRM_RDN, vl), vl);
    src_uyvy += vl * 2u;
    dst_y += vl;
    w -= vl;
  }
}

void YUY2ToJ400Row_RVV(const uint8_t* src_yuy2,
                       uint8_t* dst_y,
                       const struct libyuv::YuvConstants* yuvconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint16_t yg = static_cast<uint16_t>(yuvconstants->kRGBCoeffBias[0]);
  const int16_t yb = yuvconstants->kRGBCoeffBias[4];
  const bool yb_nonneg = (yb >= 0);
  const uint16_t yb_mag = yb_nonneg
                              ? static_cast<uint16_t>(yb)
                              : static_cast<uint16_t>(-static_cast<int32_t>(yb));
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x2_t seg = __riscv_vlseg2e8_v_u8m2x2(src_yuy2, vl);
    const vuint8m2_t vy = __riscv_vget_v_u8m2x2_u8m2(seg, 0);
    const vuint16m4_t y_0101 = __riscv_vmul_vx_u16m4(
        __riscv_vzext_vf2_u16m4(vy, vl), 0x0101u, vl);
    vuint16m4_t y1 = __riscv_vmulhu_vx_u16m4(y_0101, yg, vl);
    y1 = yb_nonneg ? __riscv_vsaddu_vx_u16m4(y1, yb_mag, vl)
                   : __riscv_vssubu_vx_u16m4(y1, yb_mag, vl);
    __riscv_vse8_v_u8m2(
        dst_y, __riscv_vnclipu_wx_u8m2(y1, 6, __RISCV_VXRM_RDN, vl), vl);
    src_yuy2 += vl * 2u;
    dst_y += vl;
    w -= vl;
  }
}

void J400ToI400Row_RVV(const uint8_t* src_y,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t scale = static_cast<uint8_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2_t vy = __riscv_vle8_v_u8m2(src_y, vl);
    vuint16m4_t sum = __riscv_vwmulu_vx_u16m4(vy, scale, vl);
    sum = __riscv_vadd_vx_u16m4(sum, add_y, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vnsrl_wx_u8m2(sum, 8, vl), vl);
    src_y += vl;
    dst_y += vl;
    w -= vl;
  }
}

void UYVYToI400MatrixRow_RVV(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t scale = static_cast<uint8_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x2_t seg = __riscv_vlseg2e8_v_u8m2x2(src_uyvy, vl);
    vuint16m4_t sum =
        __riscv_vwmulu_vx_u16m4(__riscv_vget_v_u8m2x2_u8m2(seg, 1), scale, vl);
    sum = __riscv_vadd_vx_u16m4(sum, add_y, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vnsrl_wx_u8m2(sum, 8, vl), vl);
    src_uyvy += vl * 2u;
    dst_y += vl;
    w -= vl;
  }
}

void YUY2ToI400MatrixRow_RVV(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t scale = static_cast<uint8_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  size_t w = static_cast<size_t>(width);
  while (w > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(w);
    const vuint8m2x2_t seg = __riscv_vlseg2e8_v_u8m2x2(src_yuy2, vl);
    vuint16m4_t sum =
        __riscv_vwmulu_vx_u16m4(__riscv_vget_v_u8m2x2_u8m2(seg, 0), scale, vl);
    sum = __riscv_vadd_vx_u16m4(sum, add_y, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vnsrl_wx_u8m2(sum, 8, vl), vl);
    src_yuy2 += vl * 2u;
    dst_y += vl;
    w -= vl;
  }
}

void UYVYToNVUVRow_RVV(const uint8_t* src_uyvy,
                       int src_stride_uyvy,
                       uint8_t* dst_uv,
                       int width) {
  if (width <= 0) {
    return;
  }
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
  if (width <= 0) {
    return;
  }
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

void YUY2ToNVUVRow_RVV(const uint8_t* src_yuy2,
                       int src_stride_yuy2,
                       uint8_t* dst_uv,
                       int width) {
  if (width <= 0) {
    return;
  }
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  size_t uv_bytes = static_cast<size_t>((width + 1) & ~1);
  while (uv_bytes > 0) {
    const size_t vl = __riscv_vsetvl_e8m2(uv_bytes);
    const vuint8m2x2_t s0 = __riscv_vlseg2e8_v_u8m2x2(src_yuy2, vl);
    const vuint8m2x2_t s1 = __riscv_vlseg2e8_v_u8m2x2(src_next, vl);
    const vuint8m2_t uv = __riscv_vaaddu_vv_u8m2(
        __riscv_vget_v_u8m2x2_u8m2(s0, 1), __riscv_vget_v_u8m2x2_u8m2(s1, 1),
        __RISCV_VXRM_RNU, vl);
    __riscv_vse8_v_u8m2(dst_uv, uv, vl);
    src_yuy2 += vl * 2u;
    src_next += vl * 2u;
    dst_uv += vl;
    uv_bytes -= vl;
  }
}

void YUY2ToNV12Row_RVV(const uint8_t* src_yuy2,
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
  size_t even_w = static_cast<size_t>(width & ~1);
  while (even_w > 0) {
    size_t vl = __riscv_vsetvl_e8m2(even_w);
    if (vl < even_w) {
      vl &= ~size_t(1);
    }
    const vuint8m2x2_t s0 = __riscv_vlseg2e8_v_u8m2x2(src_yuy2, vl);
    const vuint8m2x2_t s1 = __riscv_vlseg2e8_v_u8m2x2(src_next, vl);
    const vuint8m2_t uv = __riscv_vaaddu_vv_u8m2(
        __riscv_vget_v_u8m2x2_u8m2(s0, 1), __riscv_vget_v_u8m2x2_u8m2(s1, 1),
        __RISCV_VXRM_RNU, vl);
    __riscv_vse8_v_u8m2(dst_y, __riscv_vget_v_u8m2x2_u8m2(s0, 0), vl);
    __riscv_vse8_v_u8m2(dst_y_next, __riscv_vget_v_u8m2x2_u8m2(s1, 0), vl);
    __riscv_vse8_v_u8m2(dst_uv, uv, vl);
    src_yuy2 += vl * 2u;
    src_next += vl * 2u;
    dst_y += vl;
    dst_y_next += vl;
    dst_uv += vl;
    even_w -= vl;
  }
  if ((width & 1) != 0) {
    dst_y[0] = src_yuy2[0];
    dst_y_next[0] = src_next[0];
    dst_uv[0] = static_cast<uint8_t>((src_yuy2[1] + src_next[1] + 1) >> 1);
    dst_uv[1] = static_cast<uint8_t>((src_yuy2[3] + src_next[3] + 1) >> 1);
  }
}

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_RVV) && defined(__riscv_vector)
