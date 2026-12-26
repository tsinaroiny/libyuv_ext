#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <cstring>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv/row.h"
#include "libyuv_ext/libyuv_ext.h"

extern "C" int VerifyC11AbiSmokeTest(void);

namespace {

constexpr uint8_t kGuardByte = 0xA5u;
constexpr int kGuardPad = 32;

struct YuvMatrixEntry {
  const char* name;
  const struct libyuv::YuvConstants* constants;
  bool is_v2020;
};

struct ArgbMatrixEntry {
  const char* name;
  const struct libyuv::ArgbConstants* constants;
  bool is_abgr;
};

struct IsaTier {
  const char* name;
  int mask;
};

const YuvMatrixEntry kAllYuvMatrices[] = {
    {"kYuvI601", &libyuv::kYuvI601Constants, false},
    {"kYuvJPEG", &libyuv::kYuvJPEGConstants, false},
    {"kYuvH709", &libyuv::kYuvH709Constants, false},
    {"kYuvF709", &libyuv::kYuvF709Constants, false},
    {"kYuv2020", &libyuv::kYuv2020Constants, false},
    {"kYuvV2020", &libyuv::kYuvV2020Constants, true},
    {"kYvuI601", &libyuv::kYvuI601Constants, false},
    {"kYvuJPEG", &libyuv::kYvuJPEGConstants, false},
    {"kYvuH709", &libyuv::kYvuH709Constants, false},
    {"kYvuF709", &libyuv::kYvuF709Constants, false},
    {"kYvu2020", &libyuv::kYvu2020Constants, false},
    {"kYvuV2020", &libyuv::kYvuV2020Constants, true},
};

const ArgbMatrixEntry kAllArgbMatrices[] = {
    {"kArgbI601", &libyuv::kArgbI601Constants, false},
    {"kArgbJPEG", &libyuv::kArgbJPEGConstants, false},
    {"kArgbH709", &libyuv::kArgbH709Constants, false},
    {"kArgbF709", &libyuv::kArgbF709Constants, false},
    {"kArgbU2020", &libyuv::kArgbU2020Constants, false},
    {"kArgbV2020", &libyuv::kArgbV2020Constants, false},
    {"kAbgrI601", &libyuv::kAbgrI601Constants, true},
    {"kAbgrJPEG", &libyuv::kAbgrJPEGConstants, true},
    {"kAbgrH709", &libyuv::kAbgrH709Constants, true},
    {"kAbgrF709", &libyuv::kAbgrF709Constants, true},
    {"kAbgrU2020", &libyuv::kAbgrU2020Constants, true},
    {"kAbgrV2020", &libyuv::kAbgrV2020Constants, true},
};

std::vector<IsaTier> DetectAvailableIsaTiers() {
  libyuv::MaskCpuFlags(-1);
  const int kInit = libyuv::kCpuInitialized;
  std::vector<IsaTier> tiers;
  tiers.push_back({"C", kInit});
#if defined(__x86_64__) || defined(__i386__)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3)) {
    tiers.push_back({"SSSE3", kInit | libyuv::kCpuHasSSSE3});
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2)) {
    tiers.push_back(
        {"AVX2", kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2});
  }
#if defined(__x86_64__)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    const int kAvx512BwVl = kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2 |
                            libyuv::kCpuHasAVX512BW | libyuv::kCpuHasAVX512VL;
    tiers.push_back({"AVX512BW", kAvx512BwVl});
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
      tiers.push_back({"AVX512VBMI", kAvx512BwVl | libyuv::kCpuHasAVX512VBMI});
    }
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI)) {
      tiers.push_back({"AVX512VNNIVBMI", kAvx512BwVl |
                                             libyuv::kCpuHasAVX512VBMI |
                                             libyuv::kCpuHasAVX512VNNI});
    }
  }
#endif
#elif defined(__aarch64__)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    tiers.push_back({"NEON", kInit | libyuv::kCpuHasNEON});
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNeonDotProd)) {
    tiers.push_back({"NEON_DotProd",
                     kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasNeonDotProd});
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSVE2)) {
    tiers.push_back({"SVE2", kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasSVE |
                                 libyuv::kCpuHasSVE2});
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    tiers.push_back({"SME", kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasSVE |
                                libyuv::kCpuHasSVE2 | libyuv::kCpuHasSME});
  }
#elif defined(__arm__)
  if (libyuv::TestCpuFlag(libyuv::kCpuHasNEON)) {
    tiers.push_back({"ARM32_NEON", kInit | libyuv::kCpuHasNEON});
  }
#endif
  return tiers;
}

struct GuardedPlane {
  std::vector<uint8_t> raw;
  int row_bytes = 0;
  int stride = 0;
  int rows = 0;

  GuardedPlane(int row_b, int r, int pad_bytes)
      : raw(static_cast<size_t>(kGuardPad * 2 + (row_b + pad_bytes) * r),
            kGuardByte),
        row_bytes(row_b),
        stride(row_b + pad_bytes),
        rows(r) {}

  uint8_t* data() { return raw.data() + kGuardPad; }
  const uint8_t* data() const { return raw.data() + kGuardPad; }

  void FillDeterministic(uint32_t seed) {
    uint32_t s = seed;
    for (int y = 0; y < rows; ++y) {
      uint8_t* row = data() + y * stride;
      for (int x = 0; x < row_bytes; ++x) {
        s = s * 1664525u + 1013904223u;
        row[x] = static_cast<uint8_t>(s >> 24);
      }
    }
  }

  bool CheckGuards(const char* label) const {
    for (int i = 0; i < kGuardPad; ++i) {
      if (raw[static_cast<size_t>(i)] != kGuardByte ||
          raw[raw.size() - 1u - static_cast<size_t>(i)] != kGuardByte) {
        fprintf(stderr, "FAIL: guard corruption on %s\n", label);
        return false;
      }
    }
    for (int y = 0; y < rows; ++y) {
      const uint8_t* row = data() + y * stride;
      for (int x = row_bytes; x < stride; ++x) {
        if (row[x] != kGuardByte) {
          fprintf(stderr, "FAIL: stride pad overwrite on %s row=%d col=%d\n",
                  label, y, x);
          return false;
        }
      }
    }
    return true;
  }
};

bool ComparePlanesExact(const GuardedPlane& actual,
                        const GuardedPlane& expected,
                        const char* tag) {
  if (!actual.CheckGuards(tag)) {
    return false;
  }
  for (int y = 0; y < actual.rows; ++y) {
    const uint8_t* a = actual.data() + y * actual.stride;
    const uint8_t* e = expected.data() + y * expected.stride;
    for (int x = 0; x < actual.row_bytes; ++x) {
      if (a[x] != e[x]) {
        fprintf(stderr, "FAIL: %s mismatch at (%d,%d): actual=%u expected=%u\n",
                tag, x, y, a[x], e[x]);
        return false;
      }
    }
  }
  return true;
}

bool TestForwardYuvToRGB24(const std::vector<IsaTier>& tiers,
                           int width,
                           int height_param,
                           int pad) {
  const int abs_h = height_param < 0 ? -height_param : height_param;
  const int packed_422_bytes = ((width + 1) >> 1) * 4;

  GuardedPlane src_yuy2(packed_422_bytes, abs_h, pad);
  GuardedPlane src_uyvy(packed_422_bytes, abs_h, pad);
  GuardedPlane src_y(width, abs_h, pad);
  src_yuy2.FillDeterministic(0x1100u + static_cast<uint32_t>(width * 7));
  src_uyvy.FillDeterministic(0x2200u + static_cast<uint32_t>(width * 11));
  src_y.FillDeterministic(0x3300u + static_cast<uint32_t>(width * 13));

  std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                static_cast<size_t>(abs_h));

  // 1. J400ToRGB24 against upstream J400ToARGB + ARGBToRGB24
  {
    libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
    GuardedPlane ref_rgb24(width * 3, abs_h, pad);
    if (libyuv::J400ToARGB(src_y.data(), src_y.stride, tmp_argb.data(),
                           width * 4, width, height_param) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                            ref_rgb24.stride, width, abs_h) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      libyuv::MaskCpuFlags(tier.mask);
      GuardedPlane out_rgb24(width * 3, abs_h, pad);
      if (libyuv_ext::J400ToRGB24(src_y.data(), src_y.stride, out_rgb24.data(),
                                  out_rgb24.stride, width, height_param) != 0) {
        return false;
      }
      if (!ComparePlanesExact(out_rgb24, ref_rgb24, tier.name)) {
        fprintf(stderr, "  in J400ToRGB24 %dx%d\n", width, height_param);
        return false;
      }
    }
  }

  // 2. YUY2 / UYVY / I400 -> RGB24 across all 12 YuvConstants / YvuConstants.
  for (const auto& m : kAllYuvMatrices) {
    // YUY2ToRGB24Matrix
    {
      libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
      GuardedPlane ref_rgb24(width * 3, abs_h, pad);
      if (libyuv::YUY2ToARGBMatrix(src_yuy2.data(), src_yuy2.stride,
                                   tmp_argb.data(), width * 4, m.constants,
                                   width, height_param) != 0 ||
          libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                              ref_rgb24.stride, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_rgb24(width * 3, abs_h, pad);
        if (libyuv_ext::YUY2ToRGB24Matrix(
                src_yuy2.data(), src_yuy2.stride, out_rgb24.data(),
                out_rgb24.stride, m.constants, width, height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_rgb24, ref_rgb24, tier.name)) {
          fprintf(stderr, "  in YUY2ToRGB24Matrix %s %dx%d\n", m.name, width,
                  height_param);
          return false;
        }
      }
    }

    // UYVYToRGB24Matrix
    {
      libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
      GuardedPlane ref_rgb24(width * 3, abs_h, pad);
      if (libyuv::UYVYToARGBMatrix(src_uyvy.data(), src_uyvy.stride,
                                   tmp_argb.data(), width * 4, m.constants,
                                   width, height_param) != 0 ||
          libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                              ref_rgb24.stride, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_rgb24(width * 3, abs_h, pad);
        if (libyuv_ext::UYVYToRGB24Matrix(
                src_uyvy.data(), src_uyvy.stride, out_rgb24.data(),
                out_rgb24.stride, m.constants, width, height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_rgb24, ref_rgb24, tier.name)) {
          fprintf(stderr, "  in UYVYToRGB24Matrix %s %dx%d\n", m.name, width,
                  height_param);
          return false;
        }
      }
    }

    // I400ToRGB24Matrix
    {
      libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
      GuardedPlane ref_rgb24(width * 3, abs_h, pad);
      if (libyuv::I400ToARGBMatrix(src_y.data(), src_y.stride, tmp_argb.data(),
                                   width * 4, m.constants, width,
                                   height_param) != 0 ||
          libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                              ref_rgb24.stride, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_rgb24(width * 3, abs_h, pad);
        if (libyuv_ext::I400ToRGB24Matrix(
                src_y.data(), src_y.stride, out_rgb24.data(), out_rgb24.stride,
                m.constants, width, height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_rgb24, ref_rgb24, tier.name)) {
          fprintf(stderr, "  in I400ToRGB24Matrix %s %dx%d\n", m.name, width,
                  height_param);
          return false;
        }
      }
    }
  }
  return true;
}

bool TestReverseRGB24ToYuv(const std::vector<IsaTier>& tiers,
                           int width,
                           int height_param,
                           int pad) {
  const int abs_h = height_param < 0 ? -height_param : height_param;
  const int half_w = (width + 1) >> 1;
  const int half_h = (abs_h + 1) >> 1;
  const int packed_422_bytes = half_w * 4;

  GuardedPlane src_rgb(width * 3, abs_h, pad);
  src_rgb.FillDeterministic(0x5500u + static_cast<uint32_t>(width * 19));

  std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                static_cast<size_t>(abs_h));

  for (const auto& m : kAllArgbMatrices) {
    // Build upstream scalar reference via RGB24ToARGB (or RAWToARGB) ->
    // ARGBTo*Matrix. Note: when m.is_abgr is true, src_rgb is interpreted in
    // R,G,B order (matching RAWToARGB + kArgb* or direct kAbgr*).
    libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
    if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                            width * 4, width, height_param) != 0) {
      return false;
    }

    // 1. RGB24ToI420Matrix
    {
      GuardedPlane ref_y(width, abs_h, pad);
      GuardedPlane ref_u(half_w, half_h, pad);
      GuardedPlane ref_v(half_w, half_h, pad);
      if (libyuv::ARGBToI420Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                   ref_y.stride, ref_u.data(), ref_u.stride,
                                   ref_v.data(), ref_v.stride, m.constants,
                                   width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_y(width, abs_h, pad);
        GuardedPlane out_u(half_w, half_h, pad);
        GuardedPlane out_v(half_w, half_h, pad);
        if (libyuv_ext::RGB24ToI420Matrix(
                src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
                out_u.data(), out_u.stride, out_v.data(), out_v.stride,
                m.constants, width, height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_y, ref_y, tier.name) ||
            !ComparePlanesExact(out_u, ref_u, tier.name) ||
            !ComparePlanesExact(out_v, ref_v, tier.name)) {
          fprintf(stderr, "  in RGB24ToI420Matrix %s %dx%d\n", m.name, width,
                  height_param);
          return false;
        }
      }
    }

    // 2. RGB24ToNV21Matrix
    {
      libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
      GuardedPlane ref_y(width, abs_h, pad);
      GuardedPlane ref_vu(half_w * 2, half_h, pad);
      if (libyuv::ARGBToNV21Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                   ref_y.stride, ref_vu.data(), ref_vu.stride,
                                   m.constants, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_y(width, abs_h, pad);
        GuardedPlane out_vu(half_w * 2, half_h, pad);
        if (libyuv_ext::RGB24ToNV21Matrix(
                src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
                out_vu.data(), out_vu.stride, m.constants, width,
                height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_y, ref_y, tier.name) ||
            !ComparePlanesExact(out_vu, ref_vu, tier.name)) {
          fprintf(stderr, "  in RGB24ToNV21Matrix %s %dx%d\n", m.name, width,
                  height_param);
          return false;
        }
      }
    }

    // 3. RGB24ToYUY2Matrix & RGB24ToUYVYMatrix
    {
      libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
      GuardedPlane ref_y(width, abs_h, pad);
      GuardedPlane ref_u(half_w, abs_h, pad);
      GuardedPlane ref_v(half_w, abs_h, pad);
      GuardedPlane ref_yuy2(packed_422_bytes, abs_h, pad);
      GuardedPlane ref_uyvy(packed_422_bytes, abs_h, pad);
      if (libyuv::ARGBToI422Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                   ref_y.stride, ref_u.data(), ref_u.stride,
                                   ref_v.data(), ref_v.stride, m.constants,
                                   width, abs_h) != 0 ||
          libyuv::I422ToYUY2(ref_y.data(), ref_y.stride, ref_u.data(),
                             ref_u.stride, ref_v.data(), ref_v.stride,
                             ref_yuy2.data(), ref_yuy2.stride, width,
                             abs_h) != 0 ||
          libyuv::I422ToUYVY(ref_y.data(), ref_y.stride, ref_u.data(),
                             ref_u.stride, ref_v.data(), ref_v.stride,
                             ref_uyvy.data(), ref_uyvy.stride, width,
                             abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_yuy2(packed_422_bytes, abs_h, pad);
        GuardedPlane out_uyvy(packed_422_bytes, abs_h, pad);
        if (libyuv_ext::RGB24ToYUY2Matrix(
                src_rgb.data(), src_rgb.stride, out_yuy2.data(),
                out_yuy2.stride, m.constants, width, height_param) != 0 ||
            libyuv_ext::RGB24ToUYVYMatrix(
                src_rgb.data(), src_rgb.stride, out_uyvy.data(),
                out_uyvy.stride, m.constants, width, height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
            !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name)) {
          fprintf(stderr, "  in RGB24ToYUY2/UYVYMatrix %s %dx%d\n", m.name,
                  width, height_param);
          return false;
        }
      }
    }

    // 4. RGB24ToI400Matrix
    {
      libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
      GuardedPlane ref_y(width, abs_h, pad);
      GuardedPlane dummy_u(half_w, half_h, pad);
      GuardedPlane dummy_v(half_w, half_h, pad);
      if (libyuv::ARGBToI420Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                   ref_y.stride, dummy_u.data(), dummy_u.stride,
                                   dummy_v.data(), dummy_v.stride, m.constants,
                                   width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        libyuv::MaskCpuFlags(tier.mask);
        GuardedPlane out_y(width, abs_h, pad);
        if (libyuv_ext::RGB24ToI400Matrix(
                src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
                m.constants, width, height_param) != 0) {
          return false;
        }
        if (!ComparePlanesExact(out_y, ref_y, tier.name)) {
          fprintf(stderr, "  in RGB24ToI400Matrix %s %dx%d\n", m.name, width,
                  height_param);
          return false;
        }
      }
    }
  }
  return true;
}

bool TestInvalidArgs() {
  uint8_t buf[64] = {0};
  if (libyuv_ext::YUY2ToRGB24Matrix(nullptr, 16, buf, 24,
                                    &libyuv::kYuvI601Constants, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::YUY2ToRGB24Matrix(buf, 16, buf, 24, nullptr, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::RGB24ToI420Matrix(buf, 24, buf, 8, buf, 4, buf, 4,
                                    &libyuv::kRgbaI601Constants, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::RGB24ToI400Matrix(buf, 24, buf, 8,
                                    &libyuv::kArgbI601Constants, 0, 2) != -1) {
    return false;
  }
  if (libyuv_ext::J400ToRGB24(buf, 8, buf, 24, 8, 0) != -1) {
    return false;
  }
  if (libyuv_ext::J400ToRGB24(buf, 8, buf, 24, 8, INT_MIN) != -1) {
    return false;
  }
  return true;
}

bool TestCustomMatrices(const std::vector<IsaTier>& tiers) {
  // Stack-allocated custom YuvConstants and ArgbConstants with non-standard
  // weights distinct from all 12 built-in libyuv tables (verifies direct
  // struct reads and zero pointer/content lookup across static & .so builds).
  struct libyuv::YuvConstants custom_yuv;
  std::memset(&custom_yuv, 0, sizeof(custom_yuv));
  constexpr uint8_t kUB = 114;
  constexpr uint8_t kUG = 20;
  constexpr uint8_t kVG = 44;
  constexpr uint8_t kVR = 92;
  constexpr int16_t kYG = 16320;
  constexpr int16_t kYB = 36;
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  custom_yuv.kUVCoeff[0] = kUB;
  custom_yuv.kUVCoeff[1] = kVR;
  custom_yuv.kUVCoeff[2] = kUG;
  custom_yuv.kUVCoeff[3] = kVG;
  custom_yuv.kRGBCoeffBias[0] = kYG;
  custom_yuv.kRGBCoeffBias[1] = static_cast<int16_t>(kUB * 128 - kYB);
  custom_yuv.kRGBCoeffBias[2] = static_cast<int16_t>((kUG + kVG) * 128 + kYB);
  custom_yuv.kRGBCoeffBias[3] = static_cast<int16_t>(kVR * 128 - kYB);
  custom_yuv.kRGBCoeffBias[4] = kYB;
#else
  for (int i = 0; i < 32; i += 2) {
    custom_yuv.kUVToB[i] = kUB;
    custom_yuv.kUVToB[i + 1] = 0;
    custom_yuv.kUVToG[i] = kUG;
    custom_yuv.kUVToG[i + 1] = kVG;
    custom_yuv.kUVToR[i] = 0;
    custom_yuv.kUVToR[i + 1] = kVR;
  }
  for (int i = 0; i < 16; ++i) {
    custom_yuv.kYToRgb[i] = kYG;
    custom_yuv.kYBiasToRgb[i] = kYB;
  }
#endif

  struct libyuv::ArgbConstants custom_argb;
  std::memset(&custom_argb, 0, sizeof(custom_argb));
  constexpr uint8_t kY[4] = {20, 140, 70, 0};
  constexpr int8_t kU[4] = {-110, 75, 35, 0};
  constexpr int8_t kV[4] = {15, 95, -110, 0};
  constexpr uint16_t kAddY = 2048;
  constexpr uint16_t kAddUV = 32768;
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  constexpr int kVecBytes = 16;
  constexpr int kVecWords = 8;
#else
  constexpr int kVecBytes = 32;
  constexpr int kVecWords = 16;
#endif
  for (int i = 0; i < kVecBytes; ++i) {
    custom_argb.kRGBToY[i] = kY[i & 3];
    custom_argb.kRGBToU[i] = kU[i & 3];
    custom_argb.kRGBToV[i] = kV[i & 3];
  }
  for (int i = 0; i < kVecWords; ++i) {
    custom_argb.kAddY[i] = kAddY;
    custom_argb.kAddUV[i] = kAddUV;
  }

  constexpr int kW = 73;
  constexpr int kH = 5;
  constexpr int kHalfW = (kW + 1) >> 1;
  constexpr int kHalfH = (kH + 1) >> 1;
  GuardedPlane src_yuy2(kHalfW * 4, kH, 7);
  GuardedPlane src_y(kW, kH, 7);
  GuardedPlane src_rgb(kW * 3, kH, 7);
  src_yuy2.FillDeterministic(0x5151u);
  src_y.FillDeterministic(0x6262u);
  src_rgb.FillDeterministic(0x7373u);

  std::vector<uint8_t> tmp_argb(static_cast<size_t>(kW) * 4u * kH);
  libyuv::MaskCpuFlags(libyuv::kCpuInitialized);

  GuardedPlane ref_rgb(kW * 3, kH, 7);
  GuardedPlane ref_i400_rgb(kW * 3, kH, 7);
  if (libyuv::YUY2ToARGBMatrix(src_yuy2.data(), src_yuy2.stride,
                               tmp_argb.data(), kW * 4, &custom_yuv, kW,
                               kH) != 0 ||
      libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_rgb.data(),
                          ref_rgb.stride, kW, kH) != 0 ||
      libyuv::I400ToARGBMatrix(src_y.data(), src_y.stride, tmp_argb.data(),
                               kW * 4, &custom_yuv, kW, kH) != 0 ||
      libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_i400_rgb.data(),
                          ref_i400_rgb.stride, kW, kH) != 0) {
    return false;
  }

  GuardedPlane ref_y(kW, kH, 7);
  GuardedPlane ref_vu(kHalfW * 2, kHalfH, 7);
  if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          kW * 4, kW, kH) != 0 ||
      libyuv::ARGBToNV21Matrix(tmp_argb.data(), kW * 4, ref_y.data(),
                               ref_y.stride, ref_vu.data(), ref_vu.stride,
                               &custom_argb, kW, kH) != 0) {
    return false;
  }

  for (const auto& tier : tiers) {
    libyuv::MaskCpuFlags(tier.mask);
    GuardedPlane out_rgb(kW * 3, kH, 7);
    GuardedPlane out_i400_rgb(kW * 3, kH, 7);
    GuardedPlane out_y(kW, kH, 7);
    GuardedPlane out_vu(kHalfW * 2, kHalfH, 7);
    if (libyuv_ext::YUY2ToRGB24Matrix(src_yuy2.data(), src_yuy2.stride,
                                      out_rgb.data(), out_rgb.stride,
                                      &custom_yuv, kW, kH) != 0 ||
        libyuv_ext::I400ToRGB24Matrix(src_y.data(), src_y.stride,
                                      out_i400_rgb.data(), out_i400_rgb.stride,
                                      &custom_yuv, kW, kH) != 0 ||
        libyuv_ext::RGB24ToNV21Matrix(
            src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
            out_vu.data(), out_vu.stride, &custom_argb, kW, kH) != 0 ||
        !ComparePlanesExact(out_rgb, ref_rgb, tier.name) ||
        !ComparePlanesExact(out_i400_rgb, ref_i400_rgb, tier.name) ||
        !ComparePlanesExact(out_y, ref_y, tier.name) ||
        !ComparePlanesExact(out_vu, ref_vu, tier.name)) {
      fprintf(stderr, "  in TestCustomMatrices tier=%s\n", tier.name);
      return false;
    }
  }
  return true;
}

#if defined(__linux__)
// Places buffer flush against a hardware PROT_NONE guard page at its end (and
// preceded by a PROT_NONE guard page) so any 1-byte over-read or over-write
// immediately triggers SIGSEGV.
class HardwareGuardedBuf {
 public:
  explicit HardwareGuardedBuf(size_t max_bytes) {
    page_size_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    data_pages_ = (max_bytes + page_size_ - 1u) / page_size_;
    if (data_pages_ == 0) {
      data_pages_ = 1;
    }
    total_size_ = (data_pages_ + 2u) * page_size_;
    void* p = mmap(nullptr, total_size_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      abort();
    }
    base_ = static_cast<uint8_t*>(p);
    if (mprotect(base_, page_size_, PROT_NONE) != 0 ||
        mprotect(base_ + (data_pages_ + 1u) * page_size_, page_size_,
                 PROT_NONE) != 0) {
      abort();
    }
  }

  ~HardwareGuardedBuf() { munmap(base_, total_size_); }

  uint8_t* EndAligned(size_t bytes) {
    return base_ + (data_pages_ + 1u) * page_size_ - bytes;
  }

 private:
  uint8_t* base_ = nullptr;
  size_t page_size_ = 0;
  size_t data_pages_ = 0;
  size_t total_size_ = 0;
};

bool TestHardwareGuardPages(const std::vector<IsaTier>& tiers) {
  HardwareGuardedBuf src_buf(130u * 3u * 3u);
  HardwareGuardedBuf dst_buf_a(130u * 3u * 3u);
  HardwareGuardedBuf dst_buf_b(130u * 3u);
  HardwareGuardedBuf dst_buf_c(130u * 3u);

  for (const auto& tier : tiers) {
    libyuv::MaskCpuFlags(tier.mask);
    for (int w = 1; w <= 130; ++w) {
      const int half_w = (w + 1) >> 1;
      for (int h = 1; h <= 2; ++h) {
        const int half_h = (h + 1) >> 1;
        const size_t yuv422_bytes = static_cast<size_t>(half_w * 4) * h;
        const size_t rgb_bytes = static_cast<size_t>(w * 3) * h;
        const size_t y_bytes = static_cast<size_t>(w) * h;
        const size_t uv_bytes = static_cast<size_t>(half_w) * half_h;
        const size_t nv_uv_bytes = static_cast<size_t>(half_w * 2) * half_h;

        uint8_t* s422 = src_buf.EndAligned(yuv422_bytes);
        uint8_t* drgb = dst_buf_a.EndAligned(rgb_bytes);
        std::memset(s422, 0x7Au, yuv422_bytes);
        if (libyuv_ext::YUY2ToRGB24Matrix(s422, half_w * 4, drgb, w * 3,
                                          &libyuv::kYuvH709Constants, w,
                                          h) != 0 ||
            libyuv_ext::UYVYToRGB24Matrix(s422, half_w * 4, drgb, w * 3,
                                          &libyuv::kYuv2020Constants, w,
                                          h) != 0) {
          return false;
        }

        uint8_t* sy = src_buf.EndAligned(y_bytes);
        std::memset(sy, 0x6Cu, y_bytes);
        if (libyuv_ext::I400ToRGB24Matrix(
                sy, w, drgb, w * 3, &libyuv::kYuvI601Constants, w, h) != 0 ||
            libyuv_ext::J400ToRGB24(sy, w, drgb, w * 3, w, h) != 0) {
          return false;
        }

        uint8_t* srgb = src_buf.EndAligned(rgb_bytes);
        uint8_t* dy = dst_buf_a.EndAligned(y_bytes);
        uint8_t* du = dst_buf_b.EndAligned(uv_bytes);
        uint8_t* dv = dst_buf_c.EndAligned(uv_bytes);
        uint8_t* dvu = dst_buf_b.EndAligned(nv_uv_bytes);
        std::memset(srgb, 0x53u, rgb_bytes);
        if (libyuv_ext::RGB24ToI420Matrix(srgb, w * 3, dy, w, du, half_w, dv,
                                          half_w, &libyuv::kArgbH709Constants,
                                          w, h) != 0 ||
            libyuv_ext::RGB24ToNV21Matrix(srgb, w * 3, dy, w, dvu, half_w * 2,
                                          &libyuv::kArgbJPEGConstants, w,
                                          h) != 0 ||
            libyuv_ext::RGB24ToI400Matrix(
                srgb, w * 3, dy, w, &libyuv::kArgbI601Constants, w, h) != 0) {
          return false;
        }
      }
    }
  }
  return true;
}
#endif  // defined(__linux__)

}  // namespace

int main() {
  const std::vector<IsaTier> tiers = DetectAvailableIsaTiers();
  printf("Testing RGB24 extensions across %zu ISA tiers:", tiers.size());
  for (const auto& t : tiers) {
    printf(" %s", t.name);
  }
  printf("\n");

  if (VerifyC11AbiSmokeTest() != 0) {
    fprintf(stderr, "FAIL: C11 ABI smoke test failed\n");
    return 1;
  }
  if (!TestInvalidArgs()) {
    fprintf(stderr, "FAIL: invalid argument checks failed\n");
    return 1;
  }
  if (!TestCustomMatrices(tiers)) {
    fprintf(stderr, "FAIL: custom matrix checks failed\n");
    return 1;
  }
#if defined(__linux__)
  if (!TestHardwareGuardPages(tiers)) {
    fprintf(stderr, "FAIL: hardware guard-page boundary checks failed\n");
    return 1;
  }
#endif

  const struct {
    int width;
    int height;
    int pad;
  } kCases[] = {
      {1, 1, 0},   {1, 3, 7},    {2, 2, 0},   {3, 3, 5},   {7, 5, 9},
      {8, 4, 0},   {15, 7, 11},  {16, 4, 0},  {17, 5, 13}, {31, 5, 7},
      {32, 4, 0},  {33, 5, 15},  {63, 3, 9},  {64, 4, 0},  {65, 5, 17},
      {129, 3, 7}, {65, -5, 11}, {16, -4, 0},
  };

  for (const auto& tc : kCases) {
    if (!TestForwardYuvToRGB24(tiers, tc.width, tc.height, tc.pad)) {
      return 1;
    }
    if (!TestReverseRGB24ToYuv(tiers, tc.width, tc.height, tc.pad)) {
      return 1;
    }
  }

  // Test non-Matrix default shortcuts (BT.601 limited) + coalesced rows.
  libyuv::MaskCpuFlags(-1);
  if (!TestForwardYuvToRGB24(tiers, 256, 4, 0)) {
    return 1;
  }

  printf("PASS: all RGB24 multi-ISA bit-exact tests passed.\n");
  return 0;
}
