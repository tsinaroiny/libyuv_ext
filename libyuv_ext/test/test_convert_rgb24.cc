#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <cstring>
#include <vector>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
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
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW)) {
    tiers.push_back({"AVX512BW", kInit | libyuv::kCpuHasSSSE3 |
                                     libyuv::kCpuHasAVX2 |
                                     libyuv::kCpuHasAVX512BW});
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI)) {
    tiers.push_back({"AVX512VBMI",
                     kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2 |
                         libyuv::kCpuHasAVX512BW | libyuv::kCpuHasAVX512VBMI});
  }
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI)) {
    tiers.push_back({"AVX512VNNIVBMI",
                     kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2 |
                         libyuv::kCpuHasAVX512BW | libyuv::kCpuHasAVX512VBMI |
                         libyuv::kCpuHasAVX512VNNI});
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
