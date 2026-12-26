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
#include "libyuv/row.h"
#include "libyuv_ext/libyuv_ext.h"
#include "test_isa_tiers.h"
#if !defined(LYE_USING_SHARED_LIBRARY)
#include "../src/kernels.h"
#endif

extern "C" int VerifyC11AbiSmokeTest(void);

namespace {

using libyuv_ext_test::ApplyIsaTier;
using libyuv_ext_test::ApplyScalarC;
using libyuv_ext_test::DetectAvailableIsaTiers;
using libyuv_ext_test::IsaDiscoveryResult;
using libyuv_ext_test::IsaTier;
using libyuv_ext_test::PrintIsaSummary;
#if defined(__linux__)
using libyuv_ext_test::HardwareGuardedBuf;
#endif

constexpr uint8_t kGuardByte = 0xA5u;
constexpr int kGuardPad = 32;

struct YuvMatrixEntry {
  const char* name;
  const struct libyuv::YuvConstants* constants;
};

struct ArgbMatrixEntry {
  const char* name;
  const struct libyuv::ArgbConstants* constants;
};

const YuvMatrixEntry kAllYuvMatrices[] = {
    {"kYuvI601", &libyuv::kYuvI601Constants},
    {"kYuvJPEG", &libyuv::kYuvJPEGConstants},
    {"kYuvH709", &libyuv::kYuvH709Constants},
    {"kYuvF709", &libyuv::kYuvF709Constants},
    {"kYuv2020", &libyuv::kYuv2020Constants},
    {"kYuvV2020", &libyuv::kYuvV2020Constants},
    {"kYvuI601", &libyuv::kYvuI601Constants},
    {"kYvuJPEG", &libyuv::kYvuJPEGConstants},
    {"kYvuH709", &libyuv::kYvuH709Constants},
    {"kYvuF709", &libyuv::kYvuF709Constants},
    {"kYvu2020", &libyuv::kYvu2020Constants},
    {"kYvuV2020", &libyuv::kYvuV2020Constants},
};

const ArgbMatrixEntry kAllArgbMatrices[] = {
    {"kArgbI601", &libyuv::kArgbI601Constants},
    {"kArgbJPEG", &libyuv::kArgbJPEGConstants},
    {"kArgbH709", &libyuv::kArgbH709Constants},
    {"kArgbF709", &libyuv::kArgbF709Constants},
    {"kArgbU2020", &libyuv::kArgbU2020Constants},
    {"kArgbV2020", &libyuv::kArgbV2020Constants},
    {"kAbgrI601", &libyuv::kAbgrI601Constants},
    {"kAbgrJPEG", &libyuv::kAbgrJPEGConstants},
    {"kAbgrH709", &libyuv::kAbgrH709Constants},
    {"kAbgrF709", &libyuv::kAbgrF709Constants},
    {"kAbgrU2020", &libyuv::kAbgrU2020Constants},
    {"kAbgrV2020", &libyuv::kAbgrV2020Constants},
};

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
    ApplyScalarC();
    GuardedPlane ref_rgb24(width * 3, abs_h, pad);
    if (libyuv::J400ToARGB(src_y.data(), src_y.stride, tmp_argb.data(),
                           width * 4, width, height_param) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                            ref_rgb24.stride, width, abs_h) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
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
      ApplyScalarC();
      GuardedPlane ref_rgb24(width * 3, abs_h, pad);
      if (libyuv::YUY2ToARGBMatrix(src_yuy2.data(), src_yuy2.stride,
                                   tmp_argb.data(), width * 4, m.constants,
                                   width, height_param) != 0 ||
          libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                              ref_rgb24.stride, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        ApplyIsaTier(tier);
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
      ApplyScalarC();
      GuardedPlane ref_rgb24(width * 3, abs_h, pad);
      if (libyuv::UYVYToARGBMatrix(src_uyvy.data(), src_uyvy.stride,
                                   tmp_argb.data(), width * 4, m.constants,
                                   width, height_param) != 0 ||
          libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                              ref_rgb24.stride, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        ApplyIsaTier(tier);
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
      ApplyScalarC();
      GuardedPlane ref_rgb24(width * 3, abs_h, pad);
      if (libyuv::I400ToARGBMatrix(src_y.data(), src_y.stride, tmp_argb.data(),
                                   width * 4, m.constants, width,
                                   height_param) != 0 ||
          libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                              ref_rgb24.stride, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        ApplyIsaTier(tier);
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
    // Build upstream scalar reference via RGB24ToARGB -> ARGBTo*Matrix.
    // Channel ordering (RGB24 vs RAW) is encoded in ArgbConstants (kArgb* vs
    // kAbgr*), matching upstream libyuv's ARGBTo*Matrix semantics.
    ApplyScalarC();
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
        ApplyIsaTier(tier);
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
      ApplyScalarC();
      GuardedPlane ref_y(width, abs_h, pad);
      GuardedPlane ref_vu(half_w * 2, half_h, pad);
      if (libyuv::ARGBToNV21Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                   ref_y.stride, ref_vu.data(), ref_vu.stride,
                                   m.constants, width, abs_h) != 0) {
        return false;
      }
      for (const auto& tier : tiers) {
        ApplyIsaTier(tier);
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
      ApplyScalarC();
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
        ApplyIsaTier(tier);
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
      ApplyScalarC();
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
        ApplyIsaTier(tier);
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
  // Reject nullptr color-matrix constants across all *Matrix APIs.
  if (libyuv_ext::YUY2ToRGB24Matrix(buf, 16, buf, 24, nullptr, 8, 2) != -1 ||
      libyuv_ext::UYVYToRGB24Matrix(buf, 16, buf, 24, nullptr, 8, 2) != -1 ||
      libyuv_ext::I400ToRGB24Matrix(buf, 8, buf, 24, nullptr, 8, 2) != -1 ||
      libyuv_ext::RGB24ToI420Matrix(buf, 24, buf, 8, buf, 4, buf, 4, nullptr, 8,
                                    2) != -1 ||
      libyuv_ext::RGB24ToNV21Matrix(buf, 24, buf, 8, buf, 8, nullptr, 8, 2) !=
          -1 ||
      libyuv_ext::RGB24ToYUY2Matrix(buf, 24, buf, 16, nullptr, 8, 2) != -1 ||
      libyuv_ext::RGB24ToUYVYMatrix(buf, 24, buf, 16, nullptr, 8, 2) != -1 ||
      libyuv_ext::RGB24ToI400Matrix(buf, 24, buf, 8, nullptr, 8, 2) != -1) {
    return false;
  }
  // Reject all 12 four-channel (RGBA/BGRA, lane-3 non-zero) ArgbConstants
  // across every reverse RGB24To*Matrix entry point.
  const struct libyuv::ArgbConstants* const kInvalid4ChMatrices[] = {
      &libyuv::kRgbaI601Constants, &libyuv::kRgbaJPEGConstants,
      &libyuv::kRgbaH709Constants, &libyuv::kRgbaF709Constants,
      &libyuv::kRgbaU2020Constants, &libyuv::kRgbaV2020Constants,
      &libyuv::kBgraI601Constants, &libyuv::kBgraJPEGConstants,
      &libyuv::kBgraH709Constants, &libyuv::kBgraF709Constants,
      &libyuv::kBgraU2020Constants, &libyuv::kBgraV2020Constants,
  };
  for (const auto* invalid_c : kInvalid4ChMatrices) {
    if (libyuv_ext::RGB24ToI420Matrix(buf, 24, buf, 8, buf, 4, buf, 4,
                                      invalid_c, 8, 2) != -1 ||
        libyuv_ext::RGB24ToNV21Matrix(buf, 24, buf, 8, buf, 8, invalid_c, 8,
                                      2) != -1 ||
        libyuv_ext::RGB24ToYUY2Matrix(buf, 24, buf, 16, invalid_c, 8, 2) !=
            -1 ||
        libyuv_ext::RGB24ToUYVYMatrix(buf, 24, buf, 16, invalid_c, 8, 2) !=
            -1 ||
        libyuv_ext::RGB24ToI400Matrix(buf, 24, buf, 8, invalid_c, 8, 2) != -1) {
      return false;
    }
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
  // INT_MIN source stride must be rejected to prevent -src_stride overflow UB.
  if (libyuv_ext::YUY2ToRGB24Matrix(buf, INT_MIN, buf, 24,
                                    &libyuv::kYuvI601Constants, 8, -2) != -1 ||
      libyuv_ext::UYVYToRGB24Matrix(buf, INT_MIN, buf, 24,
                                    &libyuv::kYuvI601Constants, 8, -2) != -1 ||
      libyuv_ext::I400ToRGB24Matrix(buf, INT_MIN, buf, 24,
                                    &libyuv::kYuvI601Constants, 8, -2) != -1 ||
      libyuv_ext::J400ToRGB24(buf, INT_MIN, buf, 24, 8, -2) != -1 ||
      libyuv_ext::RGB24ToI420Matrix(buf, INT_MIN, buf, 8, buf, 4, buf, 4,
                                    &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::RGB24ToNV21Matrix(buf, INT_MIN, buf, 8, buf, 8,
                                    &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::RGB24ToYUY2Matrix(buf, INT_MIN, buf, 16,
                                    &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::RGB24ToUYVYMatrix(buf, INT_MIN, buf, 16,
                                    &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::RGB24ToI400Matrix(buf, INT_MIN, buf, 8,
                                    &libyuv::kArgbI601Constants, 8, -2) != -1) {
    return false;
  }
  return true;
}

struct libyuv::ArgbConstants BuildCustomNonZeroSumArgbConstants() {
  struct libyuv::ArgbConstants custom_argb;
  std::memset(&custom_argb, 0, sizeof(custom_argb));
  // Deliberately choose non-zero-sum UV weights of opposite signs (sum(kU) =
  // -30, sum(kV) = +35, lane 3 = 0) while keeping add_uv - dot strictly within
  // [0, 65535] for all 8-bit inputs. Standard BT.601/709/2020 tables all have
  // sum(w) == 0, so non-zero sums are required to exercise signed bias folding
  // (e.g. ARM64 DotProd sdot(0x80, w) folded into add_uv).
  constexpr uint8_t kY[4] = {20, 140, 70, 0};
  constexpr int8_t kU[4] = {-90, 50, 10, 0};
  constexpr int8_t kV[4] = {45, 70, -80, 0};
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
  return custom_argb;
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

  // Dedicated independent kRGBCoeffBias[4] (yb) test: deliberately diverges
  // from 128*UB - BB by +960 (+15 after >> 6) to catch any kernel that ignores
  // kRGBCoeffBias[4] and fakes U=V=128 via 3-channel YUV math.
  struct libyuv::YuvConstants custom_i400_indep_yb = custom_yuv;
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
  custom_i400_indep_yb.kRGBCoeffBias[4] = static_cast<int16_t>(kYB + 960);
#else
  for (int i = 0; i < 16; ++i) {
    custom_i400_indep_yb.kYBiasToRgb[i] = static_cast<int16_t>(kYB + 960);
  }
#endif

  const struct libyuv::ArgbConstants custom_argb =
      BuildCustomNonZeroSumArgbConstants();

  // Test both padded odd dimensions and contiguous even dimensions (exercising
  // RGB24ToPacked422Matrix's 1D strip fast path as well as 2D strided paths).
  const struct {
    int w;
    int h;
    int pad;
  } kCustomCases[] = {
      {73, 5, 7},
      {64, 4, 0},
  };

  for (const auto& tc : kCustomCases) {
    const int kW = tc.w;
    const int kH = tc.h;
    const int kPad = tc.pad;
    const int kHalfW = (kW + 1) >> 1;
    const int kHalfH = (kH + 1) >> 1;
    const int kPacked422 = kHalfW * 4;
    GuardedPlane src_yuy2(kPacked422, kH, kPad);
    GuardedPlane src_uyvy(kPacked422, kH, kPad);
    GuardedPlane src_y(kW, kH, kPad);
    GuardedPlane src_rgb(kW * 3, kH, kPad);
    src_yuy2.FillDeterministic(0x5151u + static_cast<uint32_t>(kW));
    src_uyvy.FillDeterministic(0x5959u + static_cast<uint32_t>(kW));
    src_y.FillDeterministic(0x6262u + static_cast<uint32_t>(kW));
    src_rgb.FillDeterministic(0x7373u + static_cast<uint32_t>(kW));

    std::vector<uint8_t> tmp_argb(static_cast<size_t>(kW) * 4u * kH);
    ApplyScalarC();

    GuardedPlane ref_yuy2_rgb(kW * 3, kH, kPad);
    GuardedPlane ref_uyvy_rgb(kW * 3, kH, kPad);
    GuardedPlane ref_i400_rgb(kW * 3, kH, kPad);
    GuardedPlane ref_i400_indep(kW * 3, kH, kPad);
    if (libyuv::YUY2ToARGBMatrix(src_yuy2.data(), src_yuy2.stride,
                                 tmp_argb.data(), kW * 4, &custom_yuv, kW,
                                 kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_yuy2_rgb.data(),
                            ref_yuy2_rgb.stride, kW, kH) != 0 ||
        libyuv::UYVYToARGBMatrix(src_uyvy.data(), src_uyvy.stride,
                                 tmp_argb.data(), kW * 4, &custom_yuv, kW,
                                 kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_uyvy_rgb.data(),
                            ref_uyvy_rgb.stride, kW, kH) != 0 ||
        libyuv::I400ToARGBMatrix(src_y.data(), src_y.stride, tmp_argb.data(),
                                 kW * 4, &custom_yuv, kW, kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_i400_rgb.data(),
                            ref_i400_rgb.stride, kW, kH) != 0 ||
        libyuv::I400ToARGBMatrix(src_y.data(), src_y.stride, tmp_argb.data(),
                                 kW * 4, &custom_i400_indep_yb, kW, kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_i400_indep.data(),
                            ref_i400_indep.stride, kW, kH) != 0) {
      return false;
    }

    GuardedPlane ref_y(kW, kH, kPad);
    GuardedPlane ref_u(kHalfW, kHalfH, kPad);
    GuardedPlane ref_v(kHalfW, kHalfH, kPad);
    GuardedPlane ref_vu(kHalfW * 2, kHalfH, kPad);
    GuardedPlane ref_y_422(kW, kH, kPad);
    GuardedPlane ref_u_422(kHalfW, kH, kPad);
    GuardedPlane ref_v_422(kHalfW, kH, kPad);
    GuardedPlane ref_yuy2(kPacked422, kH, kPad);
    GuardedPlane ref_uyvy(kPacked422, kH, kPad);
    if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                            kW * 4, kW, kH) != 0 ||
        libyuv::ARGBToI420Matrix(tmp_argb.data(), kW * 4, ref_y.data(),
                                 ref_y.stride, ref_u.data(), ref_u.stride,
                                 ref_v.data(), ref_v.stride, &custom_argb, kW,
                                 kH) != 0 ||
        libyuv::ARGBToNV21Matrix(tmp_argb.data(), kW * 4, ref_y.data(),
                                 ref_y.stride, ref_vu.data(), ref_vu.stride,
                                 &custom_argb, kW, kH) != 0 ||
        libyuv::ARGBToI422Matrix(tmp_argb.data(), kW * 4, ref_y_422.data(),
                                 ref_y_422.stride, ref_u_422.data(),
                                 ref_u_422.stride, ref_v_422.data(),
                                 ref_v_422.stride, &custom_argb, kW, kH) != 0 ||
        libyuv::I422ToYUY2(ref_y_422.data(), ref_y_422.stride, ref_u_422.data(),
                           ref_u_422.stride, ref_v_422.data(), ref_v_422.stride,
                           ref_yuy2.data(), ref_yuy2.stride, kW, kH) != 0 ||
        libyuv::I422ToUYVY(ref_y_422.data(), ref_y_422.stride, ref_u_422.data(),
                           ref_u_422.stride, ref_v_422.data(), ref_v_422.stride,
                           ref_uyvy.data(), ref_uyvy.stride, kW, kH) != 0) {
      return false;
    }

    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_yuy2_rgb(kW * 3, kH, kPad);
      GuardedPlane out_uyvy_rgb(kW * 3, kH, kPad);
      GuardedPlane out_i400_rgb(kW * 3, kH, kPad);
      GuardedPlane out_i400_indep(kW * 3, kH, kPad);
      GuardedPlane out_i420_y(kW, kH, kPad);
      GuardedPlane out_i420_u(kHalfW, kHalfH, kPad);
      GuardedPlane out_i420_v(kHalfW, kHalfH, kPad);
      GuardedPlane out_nv21_y(kW, kH, kPad);
      GuardedPlane out_nv21_vu(kHalfW * 2, kHalfH, kPad);
      GuardedPlane out_yuy2(kPacked422, kH, kPad);
      GuardedPlane out_uyvy(kPacked422, kH, kPad);
      GuardedPlane out_i400_y(kW, kH, kPad);
      if (libyuv_ext::YUY2ToRGB24Matrix(src_yuy2.data(), src_yuy2.stride,
                                        out_yuy2_rgb.data(),
                                        out_yuy2_rgb.stride, &custom_yuv, kW,
                                        kH) != 0 ||
          libyuv_ext::UYVYToRGB24Matrix(src_uyvy.data(), src_uyvy.stride,
                                        out_uyvy_rgb.data(),
                                        out_uyvy_rgb.stride, &custom_yuv, kW,
                                        kH) != 0 ||
          libyuv_ext::I400ToRGB24Matrix(src_y.data(), src_y.stride,
                                        out_i400_rgb.data(),
                                        out_i400_rgb.stride, &custom_yuv, kW,
                                        kH) != 0 ||
          libyuv_ext::I400ToRGB24Matrix(
              src_y.data(), src_y.stride, out_i400_indep.data(),
              out_i400_indep.stride, &custom_i400_indep_yb, kW, kH) != 0 ||
          libyuv_ext::RGB24ToI420Matrix(
              src_rgb.data(), src_rgb.stride, out_i420_y.data(),
              out_i420_y.stride, out_i420_u.data(), out_i420_u.stride,
              out_i420_v.data(), out_i420_v.stride, &custom_argb, kW,
              kH) != 0 ||
          libyuv_ext::RGB24ToNV21Matrix(
              src_rgb.data(), src_rgb.stride, out_nv21_y.data(),
              out_nv21_y.stride, out_nv21_vu.data(), out_nv21_vu.stride,
              &custom_argb, kW, kH) != 0 ||
          libyuv_ext::RGB24ToYUY2Matrix(src_rgb.data(), src_rgb.stride,
                                        out_yuy2.data(), out_yuy2.stride,
                                        &custom_argb, kW, kH) != 0 ||
          libyuv_ext::RGB24ToUYVYMatrix(src_rgb.data(), src_rgb.stride,
                                        out_uyvy.data(), out_uyvy.stride,
                                        &custom_argb, kW, kH) != 0 ||
          libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                        out_i400_y.data(), out_i400_y.stride,
                                        &custom_argb, kW, kH) != 0 ||
          !ComparePlanesExact(out_yuy2_rgb, ref_yuy2_rgb, tier.name) ||
          !ComparePlanesExact(out_uyvy_rgb, ref_uyvy_rgb, tier.name) ||
          !ComparePlanesExact(out_i400_rgb, ref_i400_rgb, tier.name) ||
          !ComparePlanesExact(out_i400_indep, ref_i400_indep, tier.name) ||
          !ComparePlanesExact(out_i420_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_i420_u, ref_u, tier.name) ||
          !ComparePlanesExact(out_i420_v, ref_v, tier.name) ||
          !ComparePlanesExact(out_nv21_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_nv21_vu, ref_vu, tier.name) ||
          !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
          !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name) ||
          !ComparePlanesExact(out_i400_y, ref_y, tier.name)) {
        fprintf(stderr, "  in TestCustomMatrices %dx%d pad=%d tier=%s\n", kW,
                kH, kPad, tier.name);
        return false;
      }
    }
  }
  return true;
}

// Verifies saturation/clamping and rounding corner cases (0x00, 0xFF, 0x01,
// 0xFE, 0x7F, 0x80, 16, 235, 240, pure primaries, and 0/255 checkerboard)
// across all 12 YuvConstants and all 12 ArgbConstants on every ISA tier.
bool TestExtremePixelValues(const std::vector<IsaTier>& tiers) {
  constexpr int kW = 70;
  constexpr int kH = 4;
  constexpr int kHalfW = (kW + 1) >> 1;
  constexpr int kHalfH = (kH + 1) >> 1;
  constexpr int kPacked422 = kHalfW * 4;

  static const uint8_t kCornerVals[] = {
      0, 1, 15, 16, 17, 127, 128, 129, 234, 235, 236, 240, 254, 255,
  };
  constexpr size_t kNumVals = sizeof(kCornerVals) / sizeof(kCornerVals[0]);

  GuardedPlane src_yuy2(kPacked422, kH, 0);
  GuardedPlane src_uyvy(kPacked422, kH, 0);
  GuardedPlane src_y(kW, kH, 0);
  GuardedPlane src_rgb(kW * 3, kH, 0);

  for (int y = 0; y < kH; ++y) {
    uint8_t* ryuy2 = src_yuy2.data() + y * src_yuy2.stride;
    uint8_t* ruyvy = src_uyvy.data() + y * src_uyvy.stride;
    uint8_t* rgray = src_y.data() + y * src_y.stride;
    uint8_t* rrgb = src_rgb.data() + y * src_rgb.stride;
    for (int x = 0; x < kW; ++x) {
      const size_t idx = static_cast<size_t>(y * kW + x);
      const uint8_t c0 = (y == 3) ? ((x & 1) ? 255u : 0u)
                                  : kCornerVals[idx % kNumVals];
      const uint8_t c1 = (y == 3) ? (((x + y) & 1) ? 0u : 255u)
                                  : kCornerVals[(idx / kNumVals) % kNumVals];
      const uint8_t c2 = (y == 3) ? 255u
                                  : kCornerVals[(idx * 5u + 3u) % kNumVals];
      rgray[x] = c0;
      rrgb[x * 3 + 0] = c0;
      rrgb[x * 3 + 1] = c1;
      rrgb[x * 3 + 2] = c2;
    }
    for (int x = 0; x < kHalfW; ++x) {
      const size_t idx = static_cast<size_t>(y * kHalfW + x);
      const uint8_t y0 = kCornerVals[idx % kNumVals];
      const uint8_t y1 = kCornerVals[(idx + 7u) % kNumVals];
      const uint8_t u = kCornerVals[(idx / kNumVals) % kNumVals];
      const uint8_t v = kCornerVals[(idx * 3u + 1u) % kNumVals];
      ryuy2[x * 4 + 0] = y0;
      ryuy2[x * 4 + 1] = u;
      ryuy2[x * 4 + 2] = y1;
      ryuy2[x * 4 + 3] = v;
      ruyvy[x * 4 + 0] = u;
      ruyvy[x * 4 + 1] = y0;
      ruyvy[x * 4 + 2] = v;
      ruyvy[x * 4 + 3] = y1;
    }
  }

  std::vector<uint8_t> tmp_argb(static_cast<size_t>(kW) * 4u * kH);

  for (const auto& m : kAllYuvMatrices) {
    ApplyScalarC();
    GuardedPlane ref_yuy2(kW * 3, kH, 0);
    GuardedPlane ref_uyvy(kW * 3, kH, 0);
    GuardedPlane ref_i400(kW * 3, kH, 0);
    if (libyuv::YUY2ToARGBMatrix(src_yuy2.data(), src_yuy2.stride,
                                 tmp_argb.data(), kW * 4, m.constants, kW,
                                 kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_yuy2.data(),
                            ref_yuy2.stride, kW, kH) != 0 ||
        libyuv::UYVYToARGBMatrix(src_uyvy.data(), src_uyvy.stride,
                                 tmp_argb.data(), kW * 4, m.constants, kW,
                                 kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_uyvy.data(),
                            ref_uyvy.stride, kW, kH) != 0 ||
        libyuv::I400ToARGBMatrix(src_y.data(), src_y.stride, tmp_argb.data(),
                                 kW * 4, m.constants, kW, kH) != 0 ||
        libyuv::ARGBToRGB24(tmp_argb.data(), kW * 4, ref_i400.data(),
                            ref_i400.stride, kW, kH) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_yuy2(kW * 3, kH, 0);
      GuardedPlane out_uyvy(kW * 3, kH, 0);
      GuardedPlane out_i400(kW * 3, kH, 0);
      if (libyuv_ext::YUY2ToRGB24Matrix(src_yuy2.data(), src_yuy2.stride,
                                        out_yuy2.data(), out_yuy2.stride,
                                        m.constants, kW, kH) != 0 ||
          libyuv_ext::UYVYToRGB24Matrix(src_uyvy.data(), src_uyvy.stride,
                                        out_uyvy.data(), out_uyvy.stride,
                                        m.constants, kW, kH) != 0 ||
          libyuv_ext::I400ToRGB24Matrix(src_y.data(), src_y.stride,
                                        out_i400.data(), out_i400.stride,
                                        m.constants, kW, kH) != 0 ||
          !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
          !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name) ||
          !ComparePlanesExact(out_i400, ref_i400, tier.name)) {
        fprintf(stderr, "  in TestExtremePixelValues forward %s tier=%s\n",
                m.name, tier.name);
        return false;
      }
    }
  }

  ApplyScalarC();
  if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          kW * 4, kW, kH) != 0) {
    return false;
  }
  for (const auto& m : kAllArgbMatrices) {
    ApplyScalarC();
    GuardedPlane ref_y(kW, kH, 0);
    GuardedPlane ref_u(kHalfW, kHalfH, 0);
    GuardedPlane ref_v(kHalfW, kHalfH, 0);
    GuardedPlane ref_vu(kHalfW * 2, kHalfH, 0);
    GuardedPlane ref_y422(kW, kH, 0);
    GuardedPlane ref_u422(kHalfW, kH, 0);
    GuardedPlane ref_v422(kHalfW, kH, 0);
    GuardedPlane ref_yuy2(kPacked422, kH, 0);
    GuardedPlane ref_uyvy(kPacked422, kH, 0);
    if (libyuv::ARGBToI420Matrix(tmp_argb.data(), kW * 4, ref_y.data(),
                                 ref_y.stride, ref_u.data(), ref_u.stride,
                                 ref_v.data(), ref_v.stride, m.constants, kW,
                                 kH) != 0 ||
        libyuv::ARGBToNV21Matrix(tmp_argb.data(), kW * 4, ref_y.data(),
                                 ref_y.stride, ref_vu.data(), ref_vu.stride,
                                 m.constants, kW, kH) != 0 ||
        libyuv::ARGBToI422Matrix(tmp_argb.data(), kW * 4, ref_y422.data(),
                                 ref_y422.stride, ref_u422.data(),
                                 ref_u422.stride, ref_v422.data(),
                                 ref_v422.stride, m.constants, kW, kH) != 0 ||
        libyuv::I422ToYUY2(ref_y422.data(), ref_y422.stride, ref_u422.data(),
                           ref_u422.stride, ref_v422.data(), ref_v422.stride,
                           ref_yuy2.data(), ref_yuy2.stride, kW, kH) != 0 ||
        libyuv::I422ToUYVY(ref_y422.data(), ref_y422.stride, ref_u422.data(),
                           ref_u422.stride, ref_v422.data(), ref_v422.stride,
                           ref_uyvy.data(), ref_uyvy.stride, kW, kH) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_y(kW, kH, 0);
      GuardedPlane out_u(kHalfW, kHalfH, 0);
      GuardedPlane out_v(kHalfW, kHalfH, 0);
      GuardedPlane out_vu(kHalfW * 2, kHalfH, 0);
      GuardedPlane out_yuy2(kPacked422, kH, 0);
      GuardedPlane out_uyvy(kPacked422, kH, 0);
      GuardedPlane out_i400(kW, kH, 0);
      if (libyuv_ext::RGB24ToI420Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_u.data(), out_u.stride, out_v.data(), out_v.stride,
              m.constants, kW, kH) != 0 ||
          libyuv_ext::RGB24ToNV21Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_vu.data(), out_vu.stride, m.constants, kW, kH) != 0 ||
          libyuv_ext::RGB24ToYUY2Matrix(src_rgb.data(), src_rgb.stride,
                                        out_yuy2.data(), out_yuy2.stride,
                                        m.constants, kW, kH) != 0 ||
          libyuv_ext::RGB24ToUYVYMatrix(src_rgb.data(), src_rgb.stride,
                                        out_uyvy.data(), out_uyvy.stride,
                                        m.constants, kW, kH) != 0 ||
          libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                        out_i400.data(), out_i400.stride,
                                        m.constants, kW, kH) != 0 ||
          !ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_u, ref_u, tier.name) ||
          !ComparePlanesExact(out_v, ref_v, tier.name) ||
          !ComparePlanesExact(out_vu, ref_vu, tier.name) ||
          !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
          !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name) ||
          !ComparePlanesExact(out_i400, ref_y, tier.name)) {
        fprintf(stderr, "  in TestExtremePixelValues reverse %s tier=%s\n",
                m.name, tier.name);
        return false;
      }
    }
  }
  return true;
}

// Exercises RGB24ToPacked422Matrix's heap-allocation fallback path (width >
// kStackRowWidthPixels = 4096 AND row_total > sizeof(stack_buf) = 8384) for
// both YUY2 and UYVY across all ISA tiers (C/SSSE3/etc. enter L1TwoStep
// malloc/free directly, while ARM64 NEON / x86_64 AVX2/AVX-VNNI exercise the
// fused path on the same odd >4096 width).
bool TestWidePacked422HeapFallback(const std::vector<IsaTier>& tiers) {
  constexpr int kWideW = 4225;
  constexpr int kH = 2;
  constexpr int kPad = 7;
  constexpr int kHalfW = (kWideW + 1) >> 1;
  constexpr int kPackedBytes = kHalfW * 4;

  GuardedPlane src_rgb(kWideW * 3, kH, kPad);
  src_rgb.FillDeterministic(0x8842u);

  std::vector<uint8_t> tmp_argb(static_cast<size_t>(kWideW) * 4u * kH);
  GuardedPlane ref_y(kWideW, kH, kPad);
  GuardedPlane ref_u(kHalfW, kH, kPad);
  GuardedPlane ref_v(kHalfW, kH, kPad);
  GuardedPlane ref_yuy2(kPackedBytes, kH, kPad);
  GuardedPlane ref_uyvy(kPackedBytes, kH, kPad);

  ApplyScalarC();
  if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          kWideW * 4, kWideW, kH) != 0 ||
      libyuv::ARGBToI422Matrix(tmp_argb.data(), kWideW * 4, ref_y.data(),
                               ref_y.stride, ref_u.data(), ref_u.stride,
                               ref_v.data(), ref_v.stride,
                               &libyuv::kArgbH709Constants, kWideW, kH) != 0 ||
      libyuv::I422ToYUY2(ref_y.data(), ref_y.stride, ref_u.data(), ref_u.stride,
                         ref_v.data(), ref_v.stride, ref_yuy2.data(),
                         ref_yuy2.stride, kWideW, kH) != 0 ||
      libyuv::I422ToUYVY(ref_y.data(), ref_y.stride, ref_u.data(), ref_u.stride,
                         ref_v.data(), ref_v.stride, ref_uyvy.data(),
                         ref_uyvy.stride, kWideW, kH) != 0) {
    return false;
  }

  for (const auto& tier : tiers) {
    ApplyIsaTier(tier);
    GuardedPlane out_yuy2(kPackedBytes, kH, kPad);
    GuardedPlane out_uyvy(kPackedBytes, kH, kPad);
    if (libyuv_ext::RGB24ToYUY2Matrix(
            src_rgb.data(), src_rgb.stride, out_yuy2.data(), out_yuy2.stride,
            &libyuv::kArgbH709Constants, kWideW, kH) != 0 ||
        libyuv_ext::RGB24ToUYVYMatrix(
            src_rgb.data(), src_rgb.stride, out_uyvy.data(), out_uyvy.stride,
            &libyuv::kArgbH709Constants, kWideW, kH) != 0 ||
        !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
        !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name)) {
      fprintf(stderr, "  in TestWidePacked422HeapFallback tier=%s\n",
              tier.name);
      return false;
    }
  }
  return true;
}

// Verifies all 7 non-*Matrix inline BT.601 limited shortcuts in
// convert_rgb24.h across coalesced (pad=0) and padded/odd dimensions.
bool TestDefaultShortcuts(const std::vector<IsaTier>& tiers) {
  const struct {
    int width;
    int height;
    int pad;
  } kCases[] = {
      {256, 4, 0},
      {65, 5, 7},
      {65, -5, 9},
  };

  for (const auto& tc : kCases) {
    const int width = tc.width;
    const int height_param = tc.height;
    const int abs_h = height_param < 0 ? -height_param : height_param;
    const int pad = tc.pad;
    const int half_w = (width + 1) >> 1;
    const int half_h = (abs_h + 1) >> 1;
    const int packed_bytes = half_w * 4;

    GuardedPlane src_yuy2(packed_bytes, abs_h, pad);
    GuardedPlane src_uyvy(packed_bytes, abs_h, pad);
    GuardedPlane src_y(width, abs_h, pad);
    GuardedPlane src_rgb(width * 3, abs_h, pad);
    src_yuy2.FillDeterministic(0x9101u + static_cast<uint32_t>(width));
    src_uyvy.FillDeterministic(0x9202u + static_cast<uint32_t>(width));
    src_y.FillDeterministic(0x9303u + static_cast<uint32_t>(width));
    src_rgb.FillDeterministic(0x9404u + static_cast<uint32_t>(width));

    GuardedPlane ref_yuy2_rgb(width * 3, abs_h, pad);
    GuardedPlane ref_uyvy_rgb(width * 3, abs_h, pad);
    GuardedPlane ref_i400_rgb(width * 3, abs_h, pad);
    GuardedPlane ref_nv21_y(width, abs_h, pad);
    GuardedPlane ref_nv21_vu(half_w * 2, half_h, pad);
    GuardedPlane ref_yuy2(packed_bytes, abs_h, pad);
    GuardedPlane ref_uyvy(packed_bytes, abs_h, pad);
    GuardedPlane ref_i400_y(width, abs_h, pad);

    ApplyScalarC();
    if (libyuv_ext::YUY2ToRGB24Matrix(
            src_yuy2.data(), src_yuy2.stride, ref_yuy2_rgb.data(),
            ref_yuy2_rgb.stride, &libyuv::kYuvI601Constants, width,
            height_param) != 0 ||
        libyuv_ext::UYVYToRGB24Matrix(
            src_uyvy.data(), src_uyvy.stride, ref_uyvy_rgb.data(),
            ref_uyvy_rgb.stride, &libyuv::kYuvI601Constants, width,
            height_param) != 0 ||
        libyuv_ext::I400ToRGB24Matrix(
            src_y.data(), src_y.stride, ref_i400_rgb.data(),
            ref_i400_rgb.stride, &libyuv::kYuvI601Constants, width,
            height_param) != 0 ||
        libyuv_ext::RGB24ToNV21Matrix(
            src_rgb.data(), src_rgb.stride, ref_nv21_y.data(),
            ref_nv21_y.stride, ref_nv21_vu.data(), ref_nv21_vu.stride,
            &libyuv::kArgbI601Constants, width, height_param) != 0 ||
        libyuv_ext::RGB24ToYUY2Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_yuy2.data(), ref_yuy2.stride,
                                      &libyuv::kArgbI601Constants, width,
                                      height_param) != 0 ||
        libyuv_ext::RGB24ToUYVYMatrix(src_rgb.data(), src_rgb.stride,
                                      ref_uyvy.data(), ref_uyvy.stride,
                                      &libyuv::kArgbI601Constants, width,
                                      height_param) != 0 ||
        libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_i400_y.data(), ref_i400_y.stride,
                                      &libyuv::kArgbI601Constants, width,
                                      height_param) != 0) {
      return false;
    }

    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_yuy2_rgb(width * 3, abs_h, pad);
      GuardedPlane out_uyvy_rgb(width * 3, abs_h, pad);
      GuardedPlane out_i400_rgb(width * 3, abs_h, pad);
      GuardedPlane out_nv21_y(width, abs_h, pad);
      GuardedPlane out_nv21_vu(half_w * 2, half_h, pad);
      GuardedPlane out_yuy2(packed_bytes, abs_h, pad);
      GuardedPlane out_uyvy(packed_bytes, abs_h, pad);
      GuardedPlane out_i400_y(width, abs_h, pad);

      if (libyuv_ext::YUY2ToRGB24(src_yuy2.data(), src_yuy2.stride,
                                  out_yuy2_rgb.data(), out_yuy2_rgb.stride,
                                  width, height_param) != 0 ||
          libyuv_ext::UYVYToRGB24(src_uyvy.data(), src_uyvy.stride,
                                  out_uyvy_rgb.data(), out_uyvy_rgb.stride,
                                  width, height_param) != 0 ||
          libyuv_ext::I400ToRGB24(src_y.data(), src_y.stride,
                                  out_i400_rgb.data(), out_i400_rgb.stride,
                                  width, height_param) != 0 ||
          libyuv_ext::RGB24ToNV21(src_rgb.data(), src_rgb.stride,
                                  out_nv21_y.data(), out_nv21_y.stride,
                                  out_nv21_vu.data(), out_nv21_vu.stride, width,
                                  height_param) != 0 ||
          libyuv_ext::RGB24ToYUY2(src_rgb.data(), src_rgb.stride,
                                  out_yuy2.data(), out_yuy2.stride, width,
                                  height_param) != 0 ||
          libyuv_ext::RGB24ToUYVY(src_rgb.data(), src_rgb.stride,
                                  out_uyvy.data(), out_uyvy.stride, width,
                                  height_param) != 0 ||
          libyuv_ext::RGB24ToI400(src_rgb.data(), src_rgb.stride,
                                  out_i400_y.data(), out_i400_y.stride, width,
                                  height_param) != 0 ||
          !ComparePlanesExact(out_yuy2_rgb, ref_yuy2_rgb, tier.name) ||
          !ComparePlanesExact(out_uyvy_rgb, ref_uyvy_rgb, tier.name) ||
          !ComparePlanesExact(out_i400_rgb, ref_i400_rgb, tier.name) ||
          !ComparePlanesExact(out_nv21_y, ref_nv21_y, tier.name) ||
          !ComparePlanesExact(out_nv21_vu, ref_nv21_vu, tier.name) ||
          !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
          !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name) ||
          !ComparePlanesExact(out_i400_y, ref_i400_y, tier.name)) {
        fprintf(stderr, "  in TestDefaultShortcuts %dx%d tier=%s\n", width,
                height_param, tier.name);
        return false;
      }
    }
  }
  return true;
}

#if defined(__linux__)
bool TestHardwareGuardPages(const std::vector<IsaTier>& tiers) {
  HardwareGuardedBuf src_buf(130u * 3u * 3u);
  HardwareGuardedBuf dst_buf_a(130u * 3u * 3u);
  HardwareGuardedBuf dst_buf_b(130u * 3u);
  HardwareGuardedBuf dst_buf_c(130u * 3u);

  for (const auto& tier : tiers) {
    ApplyIsaTier(tier);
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
        uint8_t* d422 = dst_buf_a.EndAligned(yuv422_bytes);
        std::memset(srgb, 0x53u, rgb_bytes);
        if (libyuv_ext::RGB24ToI420Matrix(srgb, w * 3, dy, w, du, half_w, dv,
                                          half_w, &libyuv::kArgbH709Constants,
                                          w, h) != 0 ||
            libyuv_ext::RGB24ToNV21Matrix(srgb, w * 3, dy, w, dvu, half_w * 2,
                                          &libyuv::kArgbJPEGConstants, w,
                                          h) != 0 ||
            libyuv_ext::RGB24ToYUY2Matrix(srgb, w * 3, d422, half_w * 4,
                                          &libyuv::kArgbH709Constants, w,
                                          h) != 0 ||
            libyuv_ext::RGB24ToUYVYMatrix(srgb, w * 3, d422, half_w * 4,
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
#else
bool TestCanaryGuardWidths(const std::vector<IsaTier>& tiers) {
  for (const auto& tier : tiers) {
    ApplyIsaTier(tier);
    for (int w = 1; w <= 130; ++w) {
      const int half_w = (w + 1) >> 1;
      for (int h = 1; h <= 2; ++h) {
        const int half_h = (h + 1) >> 1;
        GuardedPlane s422(half_w * 4, h, 0);
        GuardedPlane sy(w, h, 0);
        GuardedPlane srgb(w * 3, h, 0);
        GuardedPlane drgb(w * 3, h, 0);
        GuardedPlane dy(w, h, 0);
        GuardedPlane du(half_w, half_h, 0);
        GuardedPlane dv(half_w, half_h, 0);
        GuardedPlane dvu(half_w * 2, half_h, 0);
        GuardedPlane d422(half_w * 4, h, 0);
        s422.FillDeterministic(0xA100u + static_cast<uint32_t>(w));
        sy.FillDeterministic(0xA200u + static_cast<uint32_t>(w));
        srgb.FillDeterministic(0xA300u + static_cast<uint32_t>(w));
        if (libyuv_ext::YUY2ToRGB24Matrix(s422.data(), s422.stride, drgb.data(),
                                          drgb.stride,
                                          &libyuv::kYuvH709Constants, w,
                                          h) != 0 ||
            !drgb.CheckGuards("Canary YUY2ToRGB24") ||
            libyuv_ext::UYVYToRGB24Matrix(s422.data(), s422.stride, drgb.data(),
                                          drgb.stride,
                                          &libyuv::kYuv2020Constants, w,
                                          h) != 0 ||
            !drgb.CheckGuards("Canary UYVYToRGB24") ||
            libyuv_ext::I400ToRGB24Matrix(sy.data(), sy.stride, drgb.data(),
                                          drgb.stride,
                                          &libyuv::kYuvI601Constants, w,
                                          h) != 0 ||
            !drgb.CheckGuards("Canary I400ToRGB24") ||
            libyuv_ext::J400ToRGB24(sy.data(), sy.stride, drgb.data(),
                                    drgb.stride, w, h) != 0 ||
            !drgb.CheckGuards("Canary J400ToRGB24") ||
            libyuv_ext::RGB24ToI420Matrix(srgb.data(), srgb.stride, dy.data(),
                                          dy.stride, du.data(), du.stride,
                                          dv.data(), dv.stride,
                                          &libyuv::kArgbH709Constants, w,
                                          h) != 0 ||
            !dy.CheckGuards("Canary RGB24ToI420 Y") ||
            !du.CheckGuards("Canary RGB24ToI420 U") ||
            !dv.CheckGuards("Canary RGB24ToI420 V") ||
            libyuv_ext::RGB24ToNV21Matrix(srgb.data(), srgb.stride, dy.data(),
                                          dy.stride, dvu.data(), dvu.stride,
                                          &libyuv::kArgbJPEGConstants, w,
                                          h) != 0 ||
            !dvu.CheckGuards("Canary RGB24ToNV21 VU") ||
            libyuv_ext::RGB24ToYUY2Matrix(srgb.data(), srgb.stride, d422.data(),
                                          d422.stride,
                                          &libyuv::kArgbH709Constants, w,
                                          h) != 0 ||
            !d422.CheckGuards("Canary RGB24ToYUY2") ||
            libyuv_ext::RGB24ToUYVYMatrix(srgb.data(), srgb.stride, d422.data(),
                                          d422.stride,
                                          &libyuv::kArgbJPEGConstants, w,
                                          h) != 0 ||
            !d422.CheckGuards("Canary RGB24ToUYVY") ||
            libyuv_ext::RGB24ToI400Matrix(srgb.data(), srgb.stride, dy.data(),
                                          dy.stride,
                                          &libyuv::kArgbI601Constants, w,
                                          h) != 0 ||
            !dy.CheckGuards("Canary RGB24ToI400")) {
          return false;
        }
      }
    }
  }
  return true;
}
#endif  // defined(__linux__)

// Verifies representative production resolutions across L1, L2, and L3/DRAM
// working sets (AI small frames, 720p/1080p video, non-64B-aligned 5MP, 4K
// UHD, and >4096 stack-fallback odd widths) bit-exact across all ISA tiers.
bool TestProductionResolutions(const std::vector<IsaTier>& tiers) {
  const struct {
    int width;
    int height;
    int pad;
  } kResolutions[] = {
      {112, 112, 0},
      {112, 112, 13},
      {256, 160, 0},
      {640, 640, 7},
      {1280, 720, 0},
      {1920, 1080, 0},
      {2592, 1800, 11},
      {3840, 2160, 0},
      {4225, 2, 15},
  };

  for (const auto& tc : kResolutions) {
    const int w = tc.width;
    const int h = tc.height;
    const int pad = tc.pad;
    const int half_w = (w + 1) >> 1;
    const int half_h = (h + 1) >> 1;
    const int packed_bytes = half_w * 4;

    GuardedPlane src_422(packed_bytes, h, pad);
    GuardedPlane src_y(w, h, pad);
    GuardedPlane src_rgb(w * 3, h, pad);
    src_422.FillDeterministic(0x5100u + static_cast<uint32_t>(w));
    src_y.FillDeterministic(0x5200u + static_cast<uint32_t>(w));
    src_rgb.FillDeterministic(0x5300u + static_cast<uint32_t>(w));

    GuardedPlane ref_yuy2_rgb(w * 3, h, pad);
    GuardedPlane ref_uyvy_rgb(w * 3, h, pad);
    GuardedPlane ref_i400_rgb(w * 3, h, pad);
    GuardedPlane ref_j400_rgb(w * 3, h, pad);
    GuardedPlane ref_y(w, h, pad);
    GuardedPlane ref_u(half_w, half_h, pad);
    GuardedPlane ref_v(half_w, half_h, pad);
    GuardedPlane ref_vu(half_w * 2, half_h, pad);
    GuardedPlane ref_yuy2(packed_bytes, h, pad);
    GuardedPlane ref_uyvy(packed_bytes, h, pad);
    GuardedPlane ref_i400(w, h, pad);

    ApplyScalarC();
    if (libyuv_ext::YUY2ToRGB24Matrix(
            src_422.data(), src_422.stride, ref_yuy2_rgb.data(),
            ref_yuy2_rgb.stride, &libyuv::kYuvH709Constants, w, h) != 0 ||
        libyuv_ext::UYVYToRGB24Matrix(
            src_422.data(), src_422.stride, ref_uyvy_rgb.data(),
            ref_uyvy_rgb.stride, &libyuv::kYuv2020Constants, w, h) != 0 ||
        libyuv_ext::I400ToRGB24Matrix(
            src_y.data(), src_y.stride, ref_i400_rgb.data(),
            ref_i400_rgb.stride, &libyuv::kYuvH709Constants, w, h) != 0 ||
        libyuv_ext::J400ToRGB24(src_y.data(), src_y.stride, ref_j400_rgb.data(),
                                ref_j400_rgb.stride, w, h) != 0 ||
        libyuv_ext::RGB24ToI420Matrix(
            src_rgb.data(), src_rgb.stride, ref_y.data(), ref_y.stride,
            ref_u.data(), ref_u.stride, ref_v.data(), ref_v.stride,
            &libyuv::kArgbH709Constants, w, h) != 0 ||
        libyuv_ext::RGB24ToNV21Matrix(
            src_rgb.data(), src_rgb.stride, ref_y.data(), ref_y.stride,
            ref_vu.data(), ref_vu.stride, &libyuv::kArgbH709Constants, w,
            h) != 0 ||
        libyuv_ext::RGB24ToYUY2Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_yuy2.data(), ref_yuy2.stride,
                                      &libyuv::kArgbH709Constants, w, h) != 0 ||
        libyuv_ext::RGB24ToUYVYMatrix(src_rgb.data(), src_rgb.stride,
                                      ref_uyvy.data(), ref_uyvy.stride,
                                      &libyuv::kArgbJPEGConstants, w, h) != 0 ||
        libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_i400.data(), ref_i400.stride,
                                      &libyuv::kArgbH709Constants, w, h) != 0) {
      return false;
    }

    GuardedPlane out_rgb(w * 3, h, pad);
    GuardedPlane out_y(w, h, pad);
    GuardedPlane out_u(half_w, half_h, pad);
    GuardedPlane out_v(half_w, half_h, pad);
    GuardedPlane out_vu(half_w * 2, half_h, pad);
    GuardedPlane out_422(packed_bytes, h, pad);

    for (const auto& tier : tiers) {
      if (tier.required_flag == 0) {
        continue;
      }
      ApplyIsaTier(tier);
      if (libyuv_ext::YUY2ToRGB24Matrix(
              src_422.data(), src_422.stride, out_rgb.data(), out_rgb.stride,
              &libyuv::kYuvH709Constants, w, h) != 0 ||
          !ComparePlanesExact(out_rgb, ref_yuy2_rgb, tier.name) ||
          libyuv_ext::UYVYToRGB24Matrix(
              src_422.data(), src_422.stride, out_rgb.data(), out_rgb.stride,
              &libyuv::kYuv2020Constants, w, h) != 0 ||
          !ComparePlanesExact(out_rgb, ref_uyvy_rgb, tier.name) ||
          libyuv_ext::I400ToRGB24Matrix(
              src_y.data(), src_y.stride, out_rgb.data(), out_rgb.stride,
              &libyuv::kYuvH709Constants, w, h) != 0 ||
          !ComparePlanesExact(out_rgb, ref_i400_rgb, tier.name) ||
          libyuv_ext::J400ToRGB24(src_y.data(), src_y.stride, out_rgb.data(),
                                  out_rgb.stride, w, h) != 0 ||
          !ComparePlanesExact(out_rgb, ref_j400_rgb, tier.name) ||
          libyuv_ext::RGB24ToI420Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_u.data(), out_u.stride, out_v.data(), out_v.stride,
              &libyuv::kArgbH709Constants, w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_u, ref_u, tier.name) ||
          !ComparePlanesExact(out_v, ref_v, tier.name) ||
          libyuv_ext::RGB24ToNV21Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_vu.data(), out_vu.stride, &libyuv::kArgbH709Constants, w,
              h) != 0 ||
          !ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_vu, ref_vu, tier.name) ||
          libyuv_ext::RGB24ToYUY2Matrix(
              src_rgb.data(), src_rgb.stride, out_422.data(), out_422.stride,
              &libyuv::kArgbH709Constants, w, h) != 0 ||
          !ComparePlanesExact(out_422, ref_yuy2, tier.name) ||
          libyuv_ext::RGB24ToUYVYMatrix(
              src_rgb.data(), src_rgb.stride, out_422.data(), out_422.stride,
              &libyuv::kArgbJPEGConstants, w, h) != 0 ||
          !ComparePlanesExact(out_422, ref_uyvy, tier.name) ||
          libyuv_ext::RGB24ToI400Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              &libyuv::kArgbH709Constants, w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_i400, tier.name)) {
        fprintf(stderr, "  in TestProductionResolutions %dx%d pad=%d tier=%s\n",
                w, h, pad, tier.name);
        return false;
      }
    }
  }
  return true;
}

#if !defined(LYE_USING_SHARED_LIBRARY)
// Directly exercises internal 2-row RGBToUVRow_* and RGBToNV12UVRow_* kernels
// with distinct rows (src_stride_rgb != 0, positive & negative, plus stride 0)
// across every compiled ISA tier, including tiers whose public 4:2:0 APIs
// prefer single-pass fused kernels on even rows (ARM64 NEON_DotProd /
// NEON_I8MM and x86_64 AVX2 / AVXVNNI).
bool TestDirect2RowRgbToUvKernels(const std::vector<IsaTier>& tiers) {
  const int kWidths[] = {1,  2,  3,  7,  8,  15, 16, 17, 31,
                         32, 33, 47, 48, 63, 64, 65, 129};
  const struct libyuv::ArgbConstants custom_argb =
      BuildCustomNonZeroSumArgbConstants();
  const struct libyuv::ArgbConstants* kMatrices[] = {
      &libyuv::kArgbI601Constants,
      &libyuv::kArgbH709Constants,
      &libyuv::kAbgrJPEGConstants,
      &libyuv::kArgbU2020Constants,
      &custom_argb,
  };
  constexpr int kPad = 13;

  for (int w : kWidths) {
    const int half_w = (w + 1) >> 1;
    GuardedPlane src_rgb(w * 3, 2, kPad);
    src_rgb.FillDeterministic(0x7300u + static_cast<uint32_t>(w * 19));

    for (const struct libyuv::ArgbConstants* c : kMatrices) {
      const int strides[3] = {src_rgb.stride, -src_rgb.stride, 0};
      for (int si = 0; si < 3; ++si) {
        const int stride = strides[si];
        const uint8_t* row0 =
            (stride < 0) ? (src_rgb.data() + src_rgb.stride) : src_rgb.data();

        GuardedPlane ref_u(half_w, 1, kPad);
        GuardedPlane ref_v(half_w, 1, kPad);
        GuardedPlane ref_uv(half_w * 2, 1, kPad);
        libyuv_ext::internal::RGBToUVRow_C(row0, stride, ref_u.data(),
                                           ref_v.data(), c, w);
        libyuv_ext::internal::RGBToNV12UVRow_C(row0, stride, ref_uv.data(), c,
                                               w);

        for (const auto& tier : tiers) {
          ApplyIsaTier(tier);
          const libyuv_ext::internal::RGBToUVRowFn uv_fn =
              libyuv_ext::internal::SelectRGBToUVRow(w);
          const libyuv_ext::internal::RGBToNV12UVRowFn nv12_uv_fn =
              libyuv_ext::internal::SelectRGBToNV12UVRow(w);

          GuardedPlane out_u(half_w, 1, kPad);
          GuardedPlane out_v(half_w, 1, kPad);
          GuardedPlane out_uv(half_w * 2, 1, kPad);
          uv_fn(row0, stride, out_u.data(), out_v.data(), c, w);
          nv12_uv_fn(row0, stride, out_uv.data(), c, w);

          if (!ComparePlanesExact(out_u, ref_u, tier.name) ||
              !ComparePlanesExact(out_v, ref_v, tier.name) ||
              !ComparePlanesExact(out_uv, ref_uv, tier.name)) {
            fprintf(stderr,
                    "  in TestDirect2RowRgbToUvKernels w=%d stride=%d "
                    "tier=%s\n",
                    w, stride, tier.name);
            return false;
          }
        }
      }
    }
  }

#if defined(__linux__)
  // Hardware PROT_NONE guard-page verification for direct 2-row UV kernels
  // across w = 1..130 with two distinct rows flush against the guard page.
  constexpr int kMaxW = 130;
  HardwareGuardedBuf g_src(static_cast<size_t>(kMaxW) * 3u * 2u);
  HardwareGuardedBuf g_u(static_cast<size_t>((kMaxW + 1) >> 1));
  HardwareGuardedBuf g_v(static_cast<size_t>((kMaxW + 1) >> 1));
  HardwareGuardedBuf g_uv(static_cast<size_t>((kMaxW + 1) >> 1) * 2u);

  for (const auto& tier : tiers) {
    ApplyIsaTier(tier);
    for (int w = 1; w <= kMaxW; ++w) {
      const int row_bytes = w * 3;
      const int half_w = (w + 1) >> 1;
      uint8_t* src = g_src.EndAligned(static_cast<size_t>(row_bytes) * 2u);
      uint8_t* u = g_u.EndAligned(static_cast<size_t>(half_w));
      uint8_t* v = g_v.EndAligned(static_cast<size_t>(half_w));
      uint8_t* uv = g_uv.EndAligned(static_cast<size_t>(half_w) * 2u);
      for (int i = 0; i < row_bytes * 2; ++i) {
        src[i] = static_cast<uint8_t>((i * 29 + w * 7) & 0xFF);
      }
      libyuv_ext::internal::SelectRGBToUVRow(w)(
          src, row_bytes, u, v, &libyuv::kArgbH709Constants, w);
      libyuv_ext::internal::SelectRGBToNV12UVRow(w)(
          src, row_bytes, uv, &libyuv::kArgbH709Constants, w);
    }
  }
#endif  // defined(__linux__)
  return true;
}
#endif  // !defined(LYE_USING_SHARED_LIBRARY)

}  // namespace

int main() {
  const IsaDiscoveryResult isa_info =
      DetectAvailableIsaTiers(/*include_vbmi_only=*/true);
  const std::vector<IsaTier>& tiers = isa_info.tested;
  PrintIsaSummary("RGB24 extensions", isa_info);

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
  if (!TestExtremePixelValues(tiers)) {
    fprintf(stderr, "FAIL: extreme pixel value matrix checks failed\n");
    return 1;
  }
  if (!TestWidePacked422HeapFallback(tiers)) {
    fprintf(stderr, "FAIL: wide packed-422 heap-fallback checks failed\n");
    return 1;
  }
#if !defined(LYE_USING_SHARED_LIBRARY)
  if (!TestDirect2RowRgbToUvKernels(tiers)) {
    fprintf(stderr, "FAIL: direct 2-row RGBToUV/RGBToNV12UV checks failed\n");
    return 1;
  }
#endif
#if defined(__linux__)
  if (!TestHardwareGuardPages(tiers)) {
    fprintf(stderr, "FAIL: hardware guard-page boundary checks failed\n");
    return 1;
  }
#else
  if (!TestCanaryGuardWidths(tiers)) {
    fprintf(stderr, "FAIL: canary guard-width boundary checks failed\n");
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

  if (!TestDefaultShortcuts(tiers)) {
    fprintf(stderr, "FAIL: default non-Matrix shortcut checks failed\n");
    return 1;
  }
  if (!TestProductionResolutions(tiers)) {
    fprintf(stderr, "FAIL: production multi-resolution checks failed\n");
    return 1;
  }

  printf("PASS: all RGB24 multi-ISA bit-exact tests passed.\n");
  return 0;
}
