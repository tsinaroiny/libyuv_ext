#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <cstring>
#include <vector>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv/row.h"
#include "libyuv_ext/libyuv_ext.h"
#include "test_isa_tiers.h"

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

const YuvMatrixEntry kAllYuvMatrices[] = {
    {"kYuvI601", &libyuv::kYuvI601Constants},
    {"kYuvJPEG", &libyuv::kYuvJPEGConstants},
    {"kYuvH709", &libyuv::kYuvH709Constants},
    {"kYuvF709", &libyuv::kYuvF709Constants},
    {"kYuv2020", &libyuv::kYuv2020Constants},
    {"kYuvV2020", &libyuv::kYuvV2020Constants},
};

struct ArgbMatrixEntry {
  const char* name;
  const struct libyuv::ArgbConstants* constants;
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

bool TestNv12Case(const std::vector<IsaTier>& tiers,
                  int width,
                  int height_param,
                  int pad) {
  const int abs_h = height_param < 0 ? -height_param : height_param;
  const int half_w = (width + 1) >> 1;
  const int half_h = (abs_h + 1) >> 1;
  const int packed422_row_bytes = half_w * 4;

  GuardedPlane src_uyvy(packed422_row_bytes, abs_h, pad);
  GuardedPlane src_y(width, abs_h, pad);
  GuardedPlane src_rgb(width * 3, abs_h, pad);
  src_uyvy.FillDeterministic(0xA001u + static_cast<uint32_t>(width * 3));
  src_y.FillDeterministic(0xB002u + static_cast<uint32_t>(width * 5));
  src_rgb.FillDeterministic(0xC003u + static_cast<uint32_t>(width * 7));

  // 1. UYVYToNV12 vs upstream libyuv::UYVYToNV12
  {
    ApplyScalarC();
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::UYVYToNV12(src_uyvy.data(), src_uyvy.stride, ref_y.data(),
                           ref_y.stride, ref_uv.data(), ref_uv.stride, width,
                           height_param) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_y(width, abs_h, pad);
      GuardedPlane out_uv(half_w * 2, half_h, pad);
      if (libyuv_ext::UYVYToNV12(src_uyvy.data(), src_uyvy.stride, out_y.data(),
                                 out_y.stride, out_uv.data(), out_uv.stride,
                                 width, height_param) != 0) {
        return false;
      }
      if (!ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_uv, tier.name)) {
        fprintf(stderr, "  in UYVYToNV12 %dx%d\n", width, height_param);
        return false;
      }
    }
  }

  // 1a. YUY2ToNV12 vs upstream libyuv::YUY2ToNV12
  {
    GuardedPlane src_yuy2(packed422_row_bytes, abs_h, pad);
    src_yuy2.FillDeterministic(0xA551u + static_cast<uint32_t>(width * 13));
    ApplyScalarC();
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::YUY2ToNV12(src_yuy2.data(), src_yuy2.stride, ref_y.data(),
                           ref_y.stride, ref_uv.data(), ref_uv.stride, width,
                           height_param) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_y(width, abs_h, pad);
      GuardedPlane out_uv(half_w * 2, half_h, pad);
      if (libyuv_ext::YUY2ToNV12(src_yuy2.data(), src_yuy2.stride, out_y.data(),
                                 out_y.stride, out_uv.data(), out_uv.stride,
                                 width, height_param) != 0) {
        return false;
      }
      if (!ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_uv, tier.name)) {
        fprintf(stderr, "  in YUY2ToNV12 %dx%d\n", width, height_param);
        return false;
      }
    }
  }

  // 1b. UYVYToI400 & YUY2ToI400 vs upstream UYVYToI420 / YUY2ToI420 Y plane
  // (exercises both padded rows and contiguous-row coalescing when pad == 0).
  {
    GuardedPlane src_yuy2(packed422_row_bytes, abs_h, pad);
    src_yuy2.FillDeterministic(0xD004u + static_cast<uint32_t>(width * 11));
    std::vector<uint8_t> dummy_u(static_cast<size_t>(half_w) * half_h);
    std::vector<uint8_t> dummy_v(static_cast<size_t>(half_w) * half_h);

    ApplyScalarC();
    GuardedPlane ref_uyvy_y(width, abs_h, pad);
    GuardedPlane ref_yuy2_y(width, abs_h, pad);
    if (libyuv::UYVYToI420(src_uyvy.data(), src_uyvy.stride, ref_uyvy_y.data(),
                           ref_uyvy_y.stride, dummy_u.data(), half_w,
                           dummy_v.data(), half_w, width, height_param) != 0 ||
        libyuv::YUY2ToI420(src_yuy2.data(), src_yuy2.stride, ref_yuy2_y.data(),
                           ref_yuy2_y.stride, dummy_u.data(), half_w,
                           dummy_v.data(), half_w, width, height_param) != 0) {
      return false;
    }

    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_uyvy_y(width, abs_h, pad);
      GuardedPlane out_yuy2_y(width, abs_h, pad);
      if (libyuv_ext::UYVYToI400(src_uyvy.data(), src_uyvy.stride,
                                 out_uyvy_y.data(), out_uyvy_y.stride, width,
                                 height_param) != 0 ||
          !ComparePlanesExact(out_uyvy_y, ref_uyvy_y, tier.name)) {
        fprintf(stderr, "  in UYVYToI400 %dx%d pad=%d\n", width, height_param,
                pad);
        return false;
      }
      if (libyuv_ext::YUY2ToI400(src_yuy2.data(), src_yuy2.stride,
                                 out_yuy2_y.data(), out_yuy2_y.stride, width,
                                 height_param) != 0 ||
          !ComparePlanesExact(out_yuy2_y, ref_yuy2_y, tier.name)) {
        fprintf(stderr, "  in YUY2ToI400 %dx%d pad=%d\n", width, height_param,
                pad);
        return false;
      }
    }
  }

  // 2. I400ToNV12 (including dst_y == nullptr skip-Y mode)
  {
    ApplyScalarC();
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::I400ToNV21(src_y.data(), src_y.stride, ref_y.data(),
                           ref_y.stride, ref_uv.data(), ref_uv.stride, width,
                           height_param) != 0) {
      return false;
    }
    ApplyIsaTier(tiers.back());
    GuardedPlane out_y(width, abs_h, pad);
    GuardedPlane out_uv(half_w * 2, half_h, pad);
    if (libyuv_ext::I400ToNV12(src_y.data(), src_y.stride, out_y.data(),
                               out_y.stride, out_uv.data(), out_uv.stride,
                               width, height_param) != 0 ||
        !ComparePlanesExact(out_y, ref_y, "I400ToNV12 Y") ||
        !ComparePlanesExact(out_uv, ref_uv, "I400ToNV12 UV")) {
      return false;
    }
    GuardedPlane skip_uv(half_w * 2, half_h, pad);
    if (libyuv_ext::I400ToNV12(nullptr, 0, nullptr, 0, skip_uv.data(),
                               skip_uv.stride, width, height_param) != 0 ||
        !ComparePlanesExact(skip_uv, ref_uv, "I400ToNV12 skip-Y")) {
      return false;
    }
  }

  // 2a. I400ToJ400Matrix / UYVYToJ400Matrix / YUY2ToJ400Matrix across all 6
  // upstream YuvConstants (bit-exact vs upstream I420ToARGBMatrix on neutral
  // U=V=128 chroma, plus in-place check for I400ToJ400Matrix).
  {
    GuardedPlane src_yuy2(packed422_row_bytes, abs_h, pad);
    src_yuy2.FillDeterministic(0xE105u + static_cast<uint32_t>(width * 17));
    std::vector<uint8_t> neutral_uv(static_cast<size_t>(half_w) * half_h, 128u);
    std::vector<uint8_t> argb_buf(static_cast<size_t>(width) * 4u *
                                  static_cast<size_t>(abs_h));

    auto extract_y = [&](const GuardedPlane& src_422, int offset,
                         GuardedPlane* out_plain) {
      for (int y = 0; y < abs_h; ++y) {
        const uint8_t* s = src_422.data() + y * src_422.stride;
        uint8_t* d = out_plain->data() + y * out_plain->stride;
        for (int x = 0; x < width; ++x) {
          d[x] = s[x * 2 + offset];
        }
      }
    };
    GuardedPlane plain_uyvy_y(width, abs_h, 0);
    GuardedPlane plain_yuy2_y(width, abs_h, 0);
    extract_y(src_uyvy, 1, &plain_uyvy_y);
    extract_y(src_yuy2, 0, &plain_yuy2_y);

    auto make_j400_ref = [&](const GuardedPlane& plain_y,
                             const struct libyuv::YuvConstants* yc,
                             GuardedPlane* ref) -> bool {
      ApplyScalarC();
      if (libyuv::I420ToARGBMatrix(plain_y.data(), plain_y.stride,
                                   neutral_uv.data(), half_w,
                                   neutral_uv.data(), half_w, argb_buf.data(),
                                   width * 4, yc, width, height_param) != 0) {
        return false;
      }
      for (int y = 0; y < abs_h; ++y) {
        const uint8_t* s = argb_buf.data() + static_cast<size_t>(y) * width * 4;
        uint8_t* d = ref->data() + y * ref->stride;
        for (int x = 0; x < width; ++x) {
          d[x] = s[x * 4];
        }
      }
      return true;
    };

    for (const auto& ym : kAllYuvMatrices) {
      GuardedPlane ref_i400(width, abs_h, pad);
      GuardedPlane ref_uyvy(width, abs_h, pad);
      GuardedPlane ref_yuy2(width, abs_h, pad);
      if (!make_j400_ref(src_y, ym.constants, &ref_i400) ||
          !make_j400_ref(plain_uyvy_y, ym.constants, &ref_uyvy) ||
          !make_j400_ref(plain_yuy2_y, ym.constants, &ref_yuy2)) {
        return false;
      }
      for (const auto& tier : tiers) {
        ApplyIsaTier(tier);
        GuardedPlane out_i400(width, abs_h, pad);
        GuardedPlane out_uyvy(width, abs_h, pad);
        GuardedPlane out_yuy2(width, abs_h, pad);
        if (libyuv_ext::I400ToJ400Matrix(src_y.data(), src_y.stride,
                                         out_i400.data(), out_i400.stride,
                                         ym.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(out_i400, ref_i400, tier.name) ||
            libyuv_ext::UYVYToJ400Matrix(src_uyvy.data(), src_uyvy.stride,
                                         out_uyvy.data(), out_uyvy.stride,
                                         ym.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name) ||
            libyuv_ext::YUY2ToJ400Matrix(src_yuy2.data(), src_yuy2.stride,
                                         out_yuy2.data(), out_yuy2.stride,
                                         ym.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name)) {
          fprintf(stderr, "  in *ToJ400Matrix %s %dx%d pad=%d\n", ym.name,
                  width, height_param, pad);
          return false;
        }
        if (height_param > 0) {
          GuardedPlane inplace(width, abs_h, pad);
          for (int y = 0; y < abs_h; ++y) {
            std::memcpy(inplace.data() + y * inplace.stride,
                        src_y.data() + y * src_y.stride,
                        static_cast<size_t>(width));
          }
          if (libyuv_ext::I400ToJ400Matrix(inplace.data(), inplace.stride,
                                           inplace.data(), inplace.stride,
                                           ym.constants, width,
                                           height_param) != 0 ||
              !ComparePlanesExact(inplace, ref_i400, tier.name)) {
            fprintf(stderr, "  in I400ToJ400Matrix in-place %s %dx%d\n",
                    ym.name, width, height_param);
            return false;
          }
        }
      }
      if (ym.constants == &libyuv::kYuvI601Constants) {
        ApplyIsaTier(tiers.back());
        GuardedPlane s0(width, abs_h, pad);
        GuardedPlane s1(width, abs_h, pad);
        GuardedPlane s2(width, abs_h, pad);
        if (libyuv_ext::I400ToJ400(src_y.data(), src_y.stride, s0.data(),
                                   s0.stride, width, height_param) != 0 ||
            !ComparePlanesExact(s0, ref_i400, "I400ToJ400 shortcut") ||
            libyuv_ext::UYVYToJ400(src_uyvy.data(), src_uyvy.stride, s1.data(),
                                   s1.stride, width, height_param) != 0 ||
            !ComparePlanesExact(s1, ref_uyvy, "UYVYToJ400 shortcut") ||
            libyuv_ext::YUY2ToJ400(src_yuy2.data(), src_yuy2.stride, s2.data(),
                                   s2.stride, width, height_param) != 0 ||
            !ComparePlanesExact(s2, ref_yuy2, "YUY2ToJ400 shortcut")) {
          return false;
        }
      }
    }

    // 2b. J400ToI400Matrix / UYVYToI400Matrix / YUY2ToI400Matrix /
    // J400ToNV12Matrix across all 12 upstream ArgbConstants (bit-exact vs
    // upstream ARGBToI420Matrix on neutral gray (y,y,y,255)).
    auto make_i400_ref = [&](const GuardedPlane& plain_y,
                             const struct libyuv::ArgbConstants* ac,
                             GuardedPlane* ref) -> bool {
      for (int y = 0; y < abs_h; ++y) {
        const uint8_t* s = plain_y.data() + y * plain_y.stride;
        uint8_t* d = argb_buf.data() + static_cast<size_t>(y) * width * 4;
        for (int x = 0; x < width; ++x) {
          d[x * 4 + 0] = s[x];
          d[x * 4 + 1] = s[x];
          d[x * 4 + 2] = s[x];
          d[x * 4 + 3] = 255u;
        }
      }
      ApplyScalarC();
      std::vector<uint8_t> tmp_u(static_cast<size_t>(half_w) * half_h);
      std::vector<uint8_t> tmp_v(static_cast<size_t>(half_w) * half_h);
      return libyuv::ARGBToI420Matrix(argb_buf.data(), width * 4, ref->data(),
                                      ref->stride, tmp_u.data(), half_w,
                                      tmp_v.data(), half_w, ac, width,
                                      height_param) == 0;
    };

    GuardedPlane ref_neutral_uv(half_w * 2, half_h, pad);
    for (int y = 0; y < half_h; ++y) {
      std::memset(ref_neutral_uv.data() + y * ref_neutral_uv.stride, 128,
                  static_cast<size_t>(half_w * 2));
    }

    for (const auto& am : kAllArgbMatrices) {
      GuardedPlane ref_j400(width, abs_h, pad);
      GuardedPlane ref_uyvy(width, abs_h, pad);
      GuardedPlane ref_yuy2(width, abs_h, pad);
      if (!make_i400_ref(src_y, am.constants, &ref_j400) ||
          !make_i400_ref(plain_uyvy_y, am.constants, &ref_uyvy) ||
          !make_i400_ref(plain_yuy2_y, am.constants, &ref_yuy2)) {
        return false;
      }
      for (const auto& tier : tiers) {
        ApplyIsaTier(tier);
        GuardedPlane out_j400(width, abs_h, pad);
        GuardedPlane out_uyvy(width, abs_h, pad);
        GuardedPlane out_yuy2(width, abs_h, pad);
        GuardedPlane out_nv_y(width, abs_h, pad);
        GuardedPlane out_nv_uv(half_w * 2, half_h, pad);
        if (libyuv_ext::J400ToI400Matrix(src_y.data(), src_y.stride,
                                         out_j400.data(), out_j400.stride,
                                         am.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(out_j400, ref_j400, tier.name) ||
            libyuv_ext::UYVYToI400Matrix(src_uyvy.data(), src_uyvy.stride,
                                         out_uyvy.data(), out_uyvy.stride,
                                         am.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(out_uyvy, ref_uyvy, tier.name) ||
            libyuv_ext::YUY2ToI400Matrix(src_yuy2.data(), src_yuy2.stride,
                                         out_yuy2.data(), out_yuy2.stride,
                                         am.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(out_yuy2, ref_yuy2, tier.name) ||
            libyuv_ext::J400ToNV12Matrix(
                src_y.data(), src_y.stride, out_nv_y.data(), out_nv_y.stride,
                out_nv_uv.data(), out_nv_uv.stride, am.constants, width,
                height_param) != 0 ||
            !ComparePlanesExact(out_nv_y, ref_j400, tier.name) ||
            !ComparePlanesExact(out_nv_uv, ref_neutral_uv, tier.name)) {
          fprintf(stderr, "  in *ToI400/NV12Matrix %s %dx%d pad=%d\n", am.name,
                  width, height_param, pad);
          return false;
        }
        if (height_param > 0) {
          GuardedPlane inplace(width, abs_h, pad);
          for (int y = 0; y < abs_h; ++y) {
            std::memcpy(inplace.data() + y * inplace.stride,
                        src_y.data() + y * src_y.stride,
                        static_cast<size_t>(width));
          }
          if (libyuv_ext::J400ToI400Matrix(inplace.data(), inplace.stride,
                                           inplace.data(), inplace.stride,
                                           am.constants, width,
                                           height_param) != 0 ||
              !ComparePlanesExact(inplace, ref_j400, tier.name)) {
            fprintf(stderr, "  in J400ToI400Matrix in-place %s %dx%d\n",
                    am.name, width, height_param);
            return false;
          }
        }
      }
      if (am.constants == &libyuv::kArgbI601Constants) {
        ApplyIsaTier(tiers.back());
        GuardedPlane s0(width, abs_h, pad);
        GuardedPlane s1_y(width, abs_h, pad);
        GuardedPlane s1_uv(half_w * 2, half_h, pad);
        GuardedPlane skip_uv(half_w * 2, half_h, pad);
        if (libyuv_ext::J400ToI400(src_y.data(), src_y.stride, s0.data(),
                                   s0.stride, width, height_param) != 0 ||
            !ComparePlanesExact(s0, ref_j400, "J400ToI400 shortcut") ||
            libyuv_ext::J400ToNV12(src_y.data(), src_y.stride, s1_y.data(),
                                   s1_y.stride, s1_uv.data(), s1_uv.stride,
                                   width, height_param) != 0 ||
            !ComparePlanesExact(s1_y, ref_j400, "J400ToNV12 shortcut Y") ||
            !ComparePlanesExact(s1_uv, ref_neutral_uv,
                                "J400ToNV12 shortcut UV") ||
            libyuv_ext::J400ToNV12Matrix(nullptr, 0, nullptr, 0, skip_uv.data(),
                                         skip_uv.stride, am.constants, width,
                                         height_param) != 0 ||
            !ComparePlanesExact(skip_uv, ref_neutral_uv,
                                "J400ToNV12Matrix skip-Y")) {
          return false;
        }
      }
    }
  }

  // 2c. Inline RGB24ToJ400 / RAWToI400 / RAWToJ400 shortcuts.
  {
    ApplyIsaTier(tiers.back());
    GuardedPlane ref_rgb_j(width, abs_h, pad);
    GuardedPlane ref_raw_i(width, abs_h, pad);
    GuardedPlane ref_raw_j(width, abs_h, pad);
    GuardedPlane out_rgb_j(width, abs_h, pad);
    GuardedPlane out_raw_i(width, abs_h, pad);
    GuardedPlane out_raw_j(width, abs_h, pad);
    if (libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_rgb_j.data(), ref_rgb_j.stride,
                                      &libyuv::kArgbJPEGConstants, width,
                                      height_param) != 0 ||
        libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_raw_i.data(), ref_raw_i.stride,
                                      &libyuv::kAbgrI601Constants, width,
                                      height_param) != 0 ||
        libyuv_ext::RGB24ToI400Matrix(src_rgb.data(), src_rgb.stride,
                                      ref_raw_j.data(), ref_raw_j.stride,
                                      &libyuv::kAbgrJPEGConstants, width,
                                      height_param) != 0 ||
        libyuv_ext::RGB24ToJ400(src_rgb.data(), src_rgb.stride,
                                out_rgb_j.data(), out_rgb_j.stride, width,
                                height_param) != 0 ||
        libyuv_ext::RAWToI400(src_rgb.data(), src_rgb.stride, out_raw_i.data(),
                              out_raw_i.stride, width, height_param) != 0 ||
        libyuv_ext::RAWToJ400(src_rgb.data(), src_rgb.stride, out_raw_j.data(),
                              out_raw_j.stride, width, height_param) != 0 ||
        !ComparePlanesExact(out_rgb_j, ref_rgb_j, "RGB24ToJ400 shortcut") ||
        !ComparePlanesExact(out_raw_i, ref_raw_i, "RAWToI400 shortcut") ||
        !ComparePlanesExact(out_raw_j, ref_raw_j, "RAWToJ400 shortcut")) {
      return false;
    }
  }

  // 3. RGB24ToNV12Matrix across all 12 ArgbConstants (kArgb* for RGB24 and
  // kAbgr* for RAW, matching upstream ARGBToNV12Matrix).
  std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                static_cast<size_t>(abs_h));
  ApplyScalarC();
  if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          width * 4, width, height_param) != 0) {
    return false;
  }

  for (const auto& m : kAllArgbMatrices) {
    ApplyScalarC();
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                 ref_y.stride, ref_uv.data(), ref_uv.stride,
                                 m.constants, width, abs_h) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_y(width, abs_h, pad);
      GuardedPlane out_uv(half_w * 2, half_h, pad);
      if (libyuv_ext::RGB24ToNV12Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_uv.data(), out_uv.stride, m.constants, width,
              height_param) != 0) {
        return false;
      }
      if (!ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_uv, tier.name)) {
        fprintf(stderr, "  in RGB24ToNV12Matrix %s %dx%d\n", m.name, width,
                height_param);
        return false;
      }
    }
  }

  // Verify default non-Matrix shortcuts match upstream RGB24ToNV12 and
  // RAWToARGB + ARGBToNV12 (BT.601 limited).
  {
    ApplyScalarC();
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    GuardedPlane ref_raw_y(width, abs_h, pad);
    GuardedPlane ref_raw_uv(half_w * 2, half_h, pad);
    if (libyuv::RGB24ToNV12(src_rgb.data(), src_rgb.stride, ref_y.data(),
                            ref_y.stride, ref_uv.data(), ref_uv.stride, width,
                            height_param) != 0 ||
        libyuv::RAWToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          width * 4, width, height_param) != 0 ||
        libyuv::ARGBToNV12(tmp_argb.data(), width * 4, ref_raw_y.data(),
                           ref_raw_y.stride, ref_raw_uv.data(),
                           ref_raw_uv.stride, width, abs_h) != 0) {
      return false;
    }
    ApplyIsaTier(tiers.back());
    GuardedPlane out_y(width, abs_h, pad);
    GuardedPlane out_uv(half_w * 2, half_h, pad);
    GuardedPlane raw_y(width, abs_h, pad);
    GuardedPlane raw_uv(half_w * 2, half_h, pad);
    if (libyuv_ext::RGB24ToNV12(src_rgb.data(), src_rgb.stride, out_y.data(),
                                out_y.stride, out_uv.data(), out_uv.stride,
                                width, height_param) != 0 ||
        libyuv_ext::RAWToNV12(src_rgb.data(), src_rgb.stride, raw_y.data(),
                              raw_y.stride, raw_uv.data(), raw_uv.stride, width,
                              height_param) != 0 ||
        !ComparePlanesExact(out_y, ref_y, "RGB24ToNV12 shortcut Y") ||
        !ComparePlanesExact(out_uv, ref_uv, "RGB24ToNV12 shortcut UV") ||
        !ComparePlanesExact(raw_y, ref_raw_y, "RAWToNV12 shortcut Y") ||
        !ComparePlanesExact(raw_uv, ref_raw_uv, "RAWToNV12 shortcut UV")) {
      return false;
    }
  }
  return true;
}

bool TestInvalidArgs() {
  uint8_t buf[64] = {0};
  if (libyuv_ext::UYVYToNV12(nullptr, 16, buf, 8, buf, 8, 8, 2) != -1 ||
      libyuv_ext::YUY2ToNV12(nullptr, 16, buf, 8, buf, 8, 8, 2) != -1 ||
      libyuv_ext::YUY2ToNV12(buf, 16, nullptr, 8, buf, 8, 8, 2) != -1 ||
      libyuv_ext::YUY2ToNV12(buf, 16, buf, 8, nullptr, 8, 8, 2) != -1 ||
      libyuv_ext::YUY2ToNV12(buf, 16, buf, 8, buf, 8, 0, 2) != -1 ||
      libyuv_ext::YUY2ToNV12(buf, 16, buf, 8, buf, 8, 8, INT_MIN) != -1) {
    return false;
  }
  if (libyuv_ext::RGB24ToNV12Matrix(buf, 24, buf, 8, buf, 8, nullptr, 8, 2) !=
      -1) {
    return false;
  }
  const struct libyuv::ArgbConstants* const kInvalid4ChMatrices[] = {
      &libyuv::kRgbaI601Constants, &libyuv::kRgbaJPEGConstants,
      &libyuv::kRgbaH709Constants, &libyuv::kRgbaF709Constants,
      &libyuv::kRgbaU2020Constants, &libyuv::kRgbaV2020Constants,
      &libyuv::kBgraI601Constants, &libyuv::kBgraJPEGConstants,
      &libyuv::kBgraH709Constants, &libyuv::kBgraF709Constants,
      &libyuv::kBgraU2020Constants, &libyuv::kBgraV2020Constants,
  };
  for (const auto* invalid_c : kInvalid4ChMatrices) {
    if (libyuv_ext::RGB24ToNV12Matrix(buf, 24, buf, 8, buf, 8, invalid_c, 8,
                                      2) != -1 ||
        libyuv_ext::J400ToI400Matrix(buf, 8, buf, 8, invalid_c, 8, 2) != -1 ||
        libyuv_ext::UYVYToI400Matrix(buf, 16, buf, 8, invalid_c, 8, 2) != -1 ||
        libyuv_ext::YUY2ToI400Matrix(buf, 16, buf, 8, invalid_c, 8, 2) != -1 ||
        libyuv_ext::J400ToNV12Matrix(buf, 8, buf, 8, buf, 8, invalid_c, 8, 2) !=
            -1) {
      return false;
    }
  }
  if (libyuv_ext::I400ToJ400Matrix(nullptr, 8, buf, 8,
                                   &libyuv::kYuvI601Constants, 8, 2) != -1 ||
      libyuv_ext::I400ToJ400Matrix(buf, 8, nullptr, 8,
                                   &libyuv::kYuvI601Constants, 8, 2) != -1 ||
      libyuv_ext::I400ToJ400Matrix(buf, 8, buf, 8, nullptr, 8, 2) != -1 ||
      libyuv_ext::I400ToJ400Matrix(buf, 8, buf, 8, &libyuv::kYuvI601Constants,
                                   0, 2) != -1 ||
      libyuv_ext::I400ToJ400Matrix(buf, 8, buf, 8, &libyuv::kYuvI601Constants,
                                   8, INT_MIN) != -1 ||
      libyuv_ext::I400ToJ400Matrix(buf, INT_MIN, buf, 8,
                                   &libyuv::kYuvI601Constants, 8, -2) != -1 ||
      libyuv_ext::UYVYToJ400Matrix(nullptr, 16, buf, 8,
                                   &libyuv::kYuvI601Constants, 8, 2) != -1 ||
      libyuv_ext::UYVYToJ400Matrix(buf, 16, buf, 8, nullptr, 8, 2) != -1 ||
      libyuv_ext::UYVYToJ400Matrix(buf, INT_MIN, buf, 8,
                                   &libyuv::kYuvI601Constants, 8, -2) != -1 ||
      libyuv_ext::YUY2ToJ400Matrix(nullptr, 16, buf, 8,
                                   &libyuv::kYuvI601Constants, 8, 2) != -1 ||
      libyuv_ext::YUY2ToJ400Matrix(buf, 16, buf, 8, nullptr, 8, 2) != -1 ||
      libyuv_ext::YUY2ToJ400Matrix(buf, INT_MIN, buf, 8,
                                   &libyuv::kYuvI601Constants, 8, -2) != -1 ||
      libyuv_ext::J400ToI400Matrix(nullptr, 8, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, 2) != -1 ||
      libyuv_ext::J400ToI400Matrix(buf, 8, nullptr, 8,
                                   &libyuv::kArgbI601Constants, 8, 2) != -1 ||
      libyuv_ext::J400ToI400Matrix(buf, 8, buf, 8, nullptr, 8, 2) != -1 ||
      libyuv_ext::J400ToI400Matrix(buf, INT_MIN, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::UYVYToI400Matrix(nullptr, 16, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, 2) != -1 ||
      libyuv_ext::UYVYToI400Matrix(buf, 16, buf, 8, nullptr, 8, 2) != -1 ||
      libyuv_ext::UYVYToI400Matrix(buf, INT_MIN, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::YUY2ToI400Matrix(nullptr, 16, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, 2) != -1 ||
      libyuv_ext::YUY2ToI400Matrix(buf, 16, buf, 8, nullptr, 8, 2) != -1 ||
      libyuv_ext::YUY2ToI400Matrix(buf, INT_MIN, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, -2) != -1 ||
      libyuv_ext::J400ToNV12Matrix(nullptr, 8, buf, 8, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, 2) != -1 ||
      libyuv_ext::J400ToNV12Matrix(buf, 8, buf, 8, nullptr, 8,
                                   &libyuv::kArgbI601Constants, 8, 2) != -1 ||
      libyuv_ext::J400ToNV12Matrix(buf, 8, buf, 8, buf, 8, nullptr, 8, 2) !=
          -1 ||
      libyuv_ext::J400ToNV12Matrix(buf, INT_MIN, buf, 8, buf, 8,
                                   &libyuv::kArgbI601Constants, 8, -2) != -1) {
    return false;
  }
  if (libyuv_ext::I400ToNV12(nullptr, 8, buf, 8, buf, 8, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::I400ToNV12(buf, 8, buf, 8, buf, 8, 8, INT_MIN) != -1) {
    return false;
  }
  if (libyuv_ext::UYVYToI400(nullptr, 16, buf, 8, 8, 2) != -1 ||
      libyuv_ext::UYVYToI400(buf, 16, nullptr, 8, 8, 2) != -1 ||
      libyuv_ext::UYVYToI400(buf, 16, buf, 8, 0, 2) != -1 ||
      libyuv_ext::UYVYToI400(buf, 16, buf, 8, 8, 0) != -1 ||
      libyuv_ext::UYVYToI400(buf, 16, buf, 8, 8, INT_MIN) != -1 ||
      libyuv_ext::YUY2ToI400(nullptr, 16, buf, 8, 8, 2) != -1 ||
      libyuv_ext::YUY2ToI400(buf, 16, nullptr, 8, 8, 2) != -1 ||
      libyuv_ext::YUY2ToI400(buf, 16, buf, 8, 0, 2) != -1 ||
      libyuv_ext::YUY2ToI400(buf, 16, buf, 8, 8, 0) != -1 ||
      libyuv_ext::YUY2ToI400(buf, 16, buf, 8, 8, INT_MIN) != -1) {
    return false;
  }
  if (libyuv_ext::UYVYToNV12(buf, INT_MIN, buf, 8, buf, 8, 8, -2) != -1 ||
      libyuv_ext::YUY2ToNV12(buf, INT_MIN, buf, 8, buf, 8, 8, -2) != -1 ||
      libyuv_ext::I400ToNV12(buf, INT_MIN, buf, 8, buf, 8, 8, -2) != -1 ||
      libyuv_ext::UYVYToI400(buf, INT_MIN, buf, 8, 8, -2) != -1 ||
      libyuv_ext::YUY2ToI400(buf, INT_MIN, buf, 8, 8, -2) != -1 ||
      libyuv_ext::RGB24ToNV12Matrix(buf, INT_MIN, buf, 8, buf, 8,
                                    &libyuv::kArgbI601Constants, 8, -2) != -1) {
    return false;
  }
  return true;
}

bool TestCustomAndExtremeMatrices(const std::vector<IsaTier>& tiers) {
  // 1. Non-zero-sum custom ArgbConstants (sum(kU) = -30, sum(kV) = +35)
  // exercising RGB24ToNV12Matrix direct struct reads and signed bias folding.
  struct libyuv::ArgbConstants custom_argb;
  std::memset(&custom_argb, 0, sizeof(custom_argb));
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

  constexpr int kW = 73;
  constexpr int kH = 5;
  constexpr int kHalfW = (kW + 1) >> 1;
  constexpr int kHalfH = (kH + 1) >> 1;
  static const uint8_t kCornerVals[] = {
      0, 1, 15, 16, 17, 127, 128, 129, 234, 235, 236, 240, 254, 255,
  };
  constexpr size_t kNumVals = sizeof(kCornerVals) / sizeof(kCornerVals[0]);

  GuardedPlane src_rgb(kW * 3, kH, 7);
  for (int y = 0; y < kH; ++y) {
    uint8_t* row = src_rgb.data() + y * src_rgb.stride;
    for (int x = 0; x < kW; ++x) {
      const size_t idx = static_cast<size_t>(y * kW + x);
      row[x * 3 + 0] = (y == 3) ? ((x & 1) ? 255u : 0u)
                                : kCornerVals[idx % kNumVals];
      row[x * 3 + 1] = (y == 3) ? (((x + y) & 1) ? 0u : 255u)
                                : kCornerVals[(idx / kNumVals) % kNumVals];
      row[x * 3 + 2] = (y == 3) ? 255u
                                : kCornerVals[(idx * 5u + 3u) % kNumVals];
    }
  }

  std::vector<uint8_t> tmp_argb(static_cast<size_t>(kW) * 4u * kH);
  ApplyScalarC();
  if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          kW * 4, kW, kH) != 0) {
    return false;
  }

  auto check_matrix = [&](const char* name,
                          const struct libyuv::ArgbConstants* c) -> bool {
    ApplyScalarC();
    GuardedPlane ref_y(kW, kH, 7);
    GuardedPlane ref_uv(kHalfW * 2, kHalfH, 7);
    if (libyuv::ARGBToNV12Matrix(tmp_argb.data(), kW * 4, ref_y.data(),
                                 ref_y.stride, ref_uv.data(), ref_uv.stride, c,
                                 kW, kH) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane out_y(kW, kH, 7);
      GuardedPlane out_uv(kHalfW * 2, kHalfH, 7);
      if (libyuv_ext::RGB24ToNV12Matrix(src_rgb.data(), src_rgb.stride,
                                        out_y.data(), out_y.stride,
                                        out_uv.data(), out_uv.stride, c, kW,
                                        kH) != 0 ||
          !ComparePlanesExact(out_y, ref_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_uv, tier.name)) {
        fprintf(stderr, "  in TestCustomAndExtremeMatrices %s tier=%s\n", name,
                tier.name);
        return false;
      }
    }
    return true;
  };

  if (!check_matrix("custom_nonzero_sum", &custom_argb)) {
    return false;
  }
  for (const auto& m : kAllArgbMatrices) {
    if (!check_matrix(m.name, m.constants)) {
      return false;
    }
  }

  // 2. Exhaustive 0..255 luma ramp across custom YuvConstants (negative clamp
  // + >255 saturation + positive bias) and custom ArgbConstants (SIMD-eligible,
  // uint16 max boundary 255*255+510==65535, and overflow C-fallback s==260).
  constexpr int kRampW = 256;
  GuardedPlane ramp_y(kRampW, 1, 7);
  GuardedPlane ramp_uyvy(kRampW * 2, 1, 7);
  GuardedPlane ramp_yuy2(kRampW * 2, 1, 7);
  for (int x = 0; x < kRampW; ++x) {
    const uint8_t v = static_cast<uint8_t>(x);
    ramp_y.data()[x] = v;
    ramp_uyvy.data()[x * 2 + 0] = static_cast<uint8_t>(255 - x);
    ramp_uyvy.data()[x * 2 + 1] = v;
    ramp_yuy2.data()[x * 2 + 0] = v;
    ramp_yuy2.data()[x * 2 + 1] = static_cast<uint8_t>((x * 7) & 255);
  }

  auto make_custom_yuv = [](uint16_t yg, int16_t yb) {
    struct libyuv::YuvConstants yc;
    std::memset(&yc, 0, sizeof(yc));
#if defined(__aarch64__) || defined(__arm__) || defined(__riscv)
    yc.kRGBCoeffBias[0] = static_cast<int16_t>(yg);
    yc.kRGBCoeffBias[4] = yb;
#else
    for (int i = 0; i < 16; ++i) {
      yc.kYToRgb[i] = static_cast<int16_t>(yg);
      yc.kYBiasToRgb[i] = yb;
    }
#endif
    return yc;
  };
  const struct libyuv::YuvConstants kCustomYuvs[] = {
      make_custom_yuv(21000u, -1800),
      make_custom_yuv(14000u, 900),
      make_custom_yuv(40000u, -3000),  // yg > 32767 (NEON scalar fallback)
  };
  for (const auto& cy : kCustomYuvs) {
    ApplyScalarC();
    GuardedPlane ref_j(kRampW, 1, 7);
    if (libyuv_ext::I400ToJ400Matrix(ramp_y.data(), ramp_y.stride, ref_j.data(),
                                     ref_j.stride, &cy, kRampW, 1) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane o0(kRampW, 1, 7);
      GuardedPlane o1(kRampW, 1, 7);
      GuardedPlane o2(kRampW, 1, 7);
      if (libyuv_ext::I400ToJ400Matrix(ramp_y.data(), ramp_y.stride, o0.data(),
                                       o0.stride, &cy, kRampW, 1) != 0 ||
          !ComparePlanesExact(o0, ref_j, tier.name) ||
          libyuv_ext::UYVYToJ400Matrix(ramp_uyvy.data(), ramp_uyvy.stride,
                                       o1.data(), o1.stride, &cy, kRampW,
                                       1) != 0 ||
          !ComparePlanesExact(o1, ref_j, tier.name) ||
          libyuv_ext::YUY2ToJ400Matrix(ramp_yuy2.data(), ramp_yuy2.stride,
                                       o2.data(), o2.stride, &cy, kRampW,
                                       1) != 0 ||
          !ComparePlanesExact(o2, ref_j, tier.name)) {
        fprintf(stderr, "  in custom YuvConstants ramp tier=%s\n", tier.name);
        return false;
      }
    }
  }

  auto make_custom_argb = [&](uint8_t c0, uint8_t c1, uint8_t c2,
                              uint16_t ay) {
    struct libyuv::ArgbConstants ac;
    std::memset(&ac, 0, sizeof(ac));
    const uint8_t ky[4] = {c0, c1, c2, 0};
    for (int i = 0; i < kVecBytes; ++i) {
      ac.kRGBToY[i] = ky[i & 3];
    }
    for (int i = 0; i < kVecWords; ++i) {
      ac.kAddY[i] = ay;
    }
    return ac;
  };
  const struct libyuv::ArgbConstants kCustomGrayArgbs[] = {
      custom_argb,                        // s = 230, ay = 2048 (SIMD)
      make_custom_argb(85, 85, 85, 510),  // s = 255, ay = 510 (u16 max 65535)
      make_custom_argb(90, 90, 80, 128),  // s = 260 > 255 (C fallback)
  };
  GuardedPlane ref_nv_uv(kRampW, 1, 7);
  std::memset(ref_nv_uv.data(), 128, kRampW);
  for (const auto& ca : kCustomGrayArgbs) {
    ApplyScalarC();
    GuardedPlane ref_i(kRampW, 1, 7);
    if (libyuv_ext::J400ToI400Matrix(ramp_y.data(), ramp_y.stride, ref_i.data(),
                                     ref_i.stride, &ca, kRampW, 1) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      ApplyIsaTier(tier);
      GuardedPlane o0(kRampW, 1, 7);
      GuardedPlane o1(kRampW, 1, 7);
      GuardedPlane o2(kRampW, 1, 7);
      GuardedPlane o3_y(kRampW, 1, 7);
      GuardedPlane o3_uv(kRampW, 1, 7);
      if (libyuv_ext::J400ToI400Matrix(ramp_y.data(), ramp_y.stride, o0.data(),
                                       o0.stride, &ca, kRampW, 1) != 0 ||
          !ComparePlanesExact(o0, ref_i, tier.name) ||
          libyuv_ext::UYVYToI400Matrix(ramp_uyvy.data(), ramp_uyvy.stride,
                                       o1.data(), o1.stride, &ca, kRampW,
                                       1) != 0 ||
          !ComparePlanesExact(o1, ref_i, tier.name) ||
          libyuv_ext::YUY2ToI400Matrix(ramp_yuy2.data(), ramp_yuy2.stride,
                                       o2.data(), o2.stride, &ca, kRampW,
                                       1) != 0 ||
          !ComparePlanesExact(o2, ref_i, tier.name) ||
          libyuv_ext::J400ToNV12Matrix(ramp_y.data(), ramp_y.stride,
                                       o3_y.data(), o3_y.stride, o3_uv.data(),
                                       o3_uv.stride, &ca, kRampW, 1) != 0 ||
          !ComparePlanesExact(o3_y, ref_i, tier.name) ||
          !ComparePlanesExact(o3_uv, ref_nv_uv, tier.name)) {
        fprintf(stderr, "  in custom ArgbConstants ramp tier=%s\n", tier.name);
        return false;
      }
    }
  }
  return true;
}

#if defined(__linux__)
bool TestHardwareGuardPages(const std::vector<IsaTier>& tiers) {
  HardwareGuardedBuf src_buf(130u * 3u * 4u);
  HardwareGuardedBuf dst_y_buf(130u * 4u);
  HardwareGuardedBuf dst_uv_buf(130u * 4u);

  for (const auto& tier : tiers) {
    ApplyIsaTier(tier);
    for (int w = 1; w <= 130; ++w) {
      const int half_w = (w + 1) >> 1;
      for (int h = 1; h <= 3; ++h) {
        const int half_h = (h + 1) >> 1;
        const size_t packed422_bytes = static_cast<size_t>(half_w * 4) * h;
        const size_t rgb_bytes = static_cast<size_t>(w * 3) * h;
        const size_t y_bytes = static_cast<size_t>(w) * h;
        const size_t uv_bytes = static_cast<size_t>(half_w * 2) * half_h;

        uint8_t* spacked = src_buf.EndAligned(packed422_bytes);
        uint8_t* dy = dst_y_buf.EndAligned(y_bytes);
        uint8_t* duv = dst_uv_buf.EndAligned(uv_bytes);
        std::memset(spacked, 0x84u, packed422_bytes);
        if (libyuv_ext::UYVYToNV12(spacked, half_w * 4, dy, w, duv, half_w * 2,
                                   w, h) != 0 ||
            libyuv_ext::YUY2ToNV12(spacked, half_w * 4, dy, w, duv, half_w * 2,
                                   w, h) != 0 ||
            libyuv_ext::UYVYToI400(spacked, half_w * 4, dy, w, w, h) != 0 ||
            libyuv_ext::YUY2ToI400(spacked, half_w * 4, dy, w, w, h) != 0 ||
            libyuv_ext::UYVYToJ400Matrix(spacked, half_w * 4, dy, w,
                                         &libyuv::kYuvH709Constants, w,
                                         h) != 0 ||
            libyuv_ext::YUY2ToJ400Matrix(spacked, half_w * 4, dy, w,
                                         &libyuv::kYuv2020Constants, w,
                                         h) != 0 ||
            libyuv_ext::UYVYToI400Matrix(spacked, half_w * 4, dy, w,
                                         &libyuv::kArgbI601Constants, w,
                                         h) != 0 ||
            libyuv_ext::YUY2ToI400Matrix(spacked, half_w * 4, dy, w,
                                         &libyuv::kArgbU2020Constants, w,
                                         h) != 0) {
          return false;
        }

        uint8_t* sy = src_buf.EndAligned(y_bytes);
        std::memset(sy, 0x73u, y_bytes);
        if (libyuv_ext::I400ToJ400Matrix(sy, w, dy, w,
                                         &libyuv::kYuvI601Constants, w,
                                         h) != 0 ||
            libyuv_ext::I400ToJ400Matrix(sy, w, dy, w,
                                         &libyuv::kYuvJPEGConstants, w,
                                         h) != 0 ||
            libyuv_ext::J400ToI400Matrix(sy, w, dy, w,
                                         &libyuv::kArgbH709Constants, w,
                                         h) != 0 ||
            libyuv_ext::J400ToI400Matrix(sy, w, dy, w,
                                         &libyuv::kArgbJPEGConstants, w,
                                         h) != 0 ||
            libyuv_ext::J400ToNV12Matrix(sy, w, dy, w, duv, half_w * 2,
                                         &libyuv::kArgbI601Constants, w,
                                         h) != 0) {
          return false;
        }

        uint8_t* srgb = src_buf.EndAligned(rgb_bytes);
        std::memset(srgb, 0x4Du, rgb_bytes);
        if (libyuv_ext::RGB24ToNV12Matrix(srgb, w * 3, dy, w, duv, half_w * 2,
                                          &libyuv::kArgbH709Constants, w,
                                          h) != 0) {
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
        GuardedPlane spacked(half_w * 4, h, 0);
        GuardedPlane srgb(w * 3, h, 0);
        GuardedPlane sy(w, h, 0);
        GuardedPlane dy(w, h, 0);
        GuardedPlane duv(half_w * 2, half_h, 0);
        spacked.FillDeterministic(0xB100u + static_cast<uint32_t>(w));
        srgb.FillDeterministic(0xB200u + static_cast<uint32_t>(w));
        sy.FillDeterministic(0xB300u + static_cast<uint32_t>(w));
        if (libyuv_ext::UYVYToNV12(spacked.data(), spacked.stride, dy.data(),
                                   dy.stride, duv.data(), duv.stride, w,
                                   h) != 0 ||
            !dy.CheckGuards("Canary UYVYToNV12 Y") ||
            !duv.CheckGuards("Canary UYVYToNV12 UV") ||
            libyuv_ext::YUY2ToNV12(spacked.data(), spacked.stride, dy.data(),
                                   dy.stride, duv.data(), duv.stride, w,
                                   h) != 0 ||
            !dy.CheckGuards("Canary YUY2ToNV12 Y") ||
            !duv.CheckGuards("Canary YUY2ToNV12 UV") ||
            libyuv_ext::UYVYToI400(spacked.data(), spacked.stride, dy.data(),
                                   dy.stride, w, h) != 0 ||
            !dy.CheckGuards("Canary UYVYToI400") ||
            libyuv_ext::YUY2ToI400(spacked.data(), spacked.stride, dy.data(),
                                   dy.stride, w, h) != 0 ||
            !dy.CheckGuards("Canary YUY2ToI400") ||
            libyuv_ext::I400ToJ400Matrix(sy.data(), sy.stride, dy.data(),
                                         dy.stride, &libyuv::kYuvI601Constants,
                                         w, h) != 0 ||
            !dy.CheckGuards("Canary I400ToJ400Matrix") ||
            libyuv_ext::UYVYToJ400Matrix(spacked.data(), spacked.stride,
                                         dy.data(), dy.stride,
                                         &libyuv::kYuvH709Constants, w,
                                         h) != 0 ||
            !dy.CheckGuards("Canary UYVYToJ400Matrix") ||
            libyuv_ext::YUY2ToJ400Matrix(spacked.data(), spacked.stride,
                                         dy.data(), dy.stride,
                                         &libyuv::kYuv2020Constants, w,
                                         h) != 0 ||
            !dy.CheckGuards("Canary YUY2ToJ400Matrix") ||
            libyuv_ext::J400ToI400Matrix(sy.data(), sy.stride, dy.data(),
                                         dy.stride, &libyuv::kArgbI601Constants,
                                         w, h) != 0 ||
            !dy.CheckGuards("Canary J400ToI400Matrix") ||
            libyuv_ext::UYVYToI400Matrix(spacked.data(), spacked.stride,
                                         dy.data(), dy.stride,
                                         &libyuv::kArgbH709Constants, w,
                                         h) != 0 ||
            !dy.CheckGuards("Canary UYVYToI400Matrix") ||
            libyuv_ext::YUY2ToI400Matrix(spacked.data(), spacked.stride,
                                         dy.data(), dy.stride,
                                         &libyuv::kArgbU2020Constants, w,
                                         h) != 0 ||
            !dy.CheckGuards("Canary YUY2ToI400Matrix") ||
            libyuv_ext::J400ToNV12Matrix(sy.data(), sy.stride, dy.data(),
                                         dy.stride, duv.data(), duv.stride,
                                         &libyuv::kArgbI601Constants, w,
                                         h) != 0 ||
            !dy.CheckGuards("Canary J400ToNV12Matrix Y") ||
            !duv.CheckGuards("Canary J400ToNV12Matrix UV") ||
            libyuv_ext::RGB24ToNV12Matrix(srgb.data(), srgb.stride, dy.data(),
                                          dy.stride, duv.data(), duv.stride,
                                          &libyuv::kArgbH709Constants, w,
                                          h) != 0 ||
            !dy.CheckGuards("Canary RGB24ToNV12 Y") ||
            !duv.CheckGuards("Canary RGB24ToNV12 UV")) {
          return false;
        }
      }
    }
  }
  return true;
}
#endif  // defined(__linux__)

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
      {4101, 2, 15},
  };

  for (const auto& tc : kResolutions) {
    const int w = tc.width;
    const int h = tc.height;
    const int pad = tc.pad;
    const int half_w = (w + 1) >> 1;
    const int half_h = (h + 1) >> 1;
    const int packed_bytes = half_w * 4;

    GuardedPlane src_rgb(w * 3, h, pad);
    GuardedPlane src_422(packed_bytes, h, pad);
    GuardedPlane src_y(w, h, pad);
    src_rgb.FillDeterministic(0x6100u + static_cast<uint32_t>(w));
    src_422.FillDeterministic(0x6200u + static_cast<uint32_t>(w));
    src_y.FillDeterministic(0x6300u + static_cast<uint32_t>(w));

    GuardedPlane ref_rgb_y(w, h, pad);
    GuardedPlane ref_rgb_uv(half_w * 2, half_h, pad);
    GuardedPlane ref_raw_y(w, h, pad);
    GuardedPlane ref_raw_uv(half_w * 2, half_h, pad);
    GuardedPlane ref_uyvy_nv12_y(w, h, pad);
    GuardedPlane ref_uyvy_nv12_uv(half_w * 2, half_h, pad);
    GuardedPlane ref_yuy2_nv12_y(w, h, pad);
    GuardedPlane ref_yuy2_nv12_uv(half_w * 2, half_h, pad);
    GuardedPlane ref_i400_y(w, h, pad);
    GuardedPlane ref_i400_uv(half_w * 2, half_h, pad);
    GuardedPlane ref_yuy2_i400_y(w, h, pad);
    GuardedPlane ref_i400_j400(w, h, pad);
    GuardedPlane ref_uyvy_j400(w, h, pad);
    GuardedPlane ref_yuy2_j400(w, h, pad);
    GuardedPlane ref_j400_i400(w, h, pad);
    GuardedPlane ref_uyvy_i400m(w, h, pad);
    GuardedPlane ref_yuy2_i400m(w, h, pad);

    ApplyScalarC();
    if (libyuv_ext::RGB24ToNV12Matrix(
            src_rgb.data(), src_rgb.stride, ref_rgb_y.data(), ref_rgb_y.stride,
            ref_rgb_uv.data(), ref_rgb_uv.stride, &libyuv::kArgbH709Constants,
            w, h) != 0 ||
        libyuv_ext::RGB24ToNV12Matrix(
            src_rgb.data(), src_rgb.stride, ref_raw_y.data(), ref_raw_y.stride,
            ref_raw_uv.data(), ref_raw_uv.stride, &libyuv::kAbgrJPEGConstants,
            w, h) != 0 ||
        libyuv_ext::UYVYToNV12(src_422.data(), src_422.stride,
                               ref_uyvy_nv12_y.data(), ref_uyvy_nv12_y.stride,
                               ref_uyvy_nv12_uv.data(), ref_uyvy_nv12_uv.stride,
                               w, h) != 0 ||
        libyuv_ext::YUY2ToNV12(src_422.data(), src_422.stride,
                               ref_yuy2_nv12_y.data(), ref_yuy2_nv12_y.stride,
                               ref_yuy2_nv12_uv.data(),
                               ref_yuy2_nv12_uv.stride, w, h) != 0 ||
        libyuv_ext::I400ToNV12(src_y.data(), src_y.stride, ref_i400_y.data(),
                               ref_i400_y.stride, ref_i400_uv.data(),
                               ref_i400_uv.stride, w, h) != 0 ||
        libyuv_ext::YUY2ToI400(src_422.data(), src_422.stride,
                               ref_yuy2_i400_y.data(), ref_yuy2_i400_y.stride,
                               w, h) != 0 ||
        libyuv_ext::I400ToJ400Matrix(src_y.data(), src_y.stride,
                                     ref_i400_j400.data(), ref_i400_j400.stride,
                                     &libyuv::kYuvH709Constants, w, h) != 0 ||
        libyuv_ext::UYVYToJ400Matrix(src_422.data(), src_422.stride,
                                     ref_uyvy_j400.data(), ref_uyvy_j400.stride,
                                     &libyuv::kYuvI601Constants, w, h) != 0 ||
        libyuv_ext::YUY2ToJ400Matrix(src_422.data(), src_422.stride,
                                     ref_yuy2_j400.data(), ref_yuy2_j400.stride,
                                     &libyuv::kYuv2020Constants, w, h) != 0 ||
        libyuv_ext::J400ToI400Matrix(src_y.data(), src_y.stride,
                                     ref_j400_i400.data(), ref_j400_i400.stride,
                                     &libyuv::kArgbI601Constants, w, h) != 0 ||
        libyuv_ext::UYVYToI400Matrix(src_422.data(), src_422.stride,
                                     ref_uyvy_i400m.data(),
                                     ref_uyvy_i400m.stride,
                                     &libyuv::kArgbH709Constants, w, h) != 0 ||
        libyuv_ext::YUY2ToI400Matrix(src_422.data(), src_422.stride,
                                     ref_yuy2_i400m.data(),
                                     ref_yuy2_i400m.stride,
                                     &libyuv::kArgbU2020Constants, w, h) != 0) {
      return false;
    }

    GuardedPlane out_y(w, h, pad);
    GuardedPlane out_uv(half_w * 2, half_h, pad);
    for (const auto& tier : tiers) {
      if (tier.required_flag == 0) {
        continue;
      }
      ApplyIsaTier(tier);
      if (libyuv_ext::RGB24ToNV12Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_uv.data(), out_uv.stride, &libyuv::kArgbH709Constants, w,
              h) != 0 ||
          !ComparePlanesExact(out_y, ref_rgb_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_rgb_uv, tier.name) ||
          libyuv_ext::RGB24ToNV12Matrix(
              src_rgb.data(), src_rgb.stride, out_y.data(), out_y.stride,
              out_uv.data(), out_uv.stride, &libyuv::kAbgrJPEGConstants, w,
              h) != 0 ||
          !ComparePlanesExact(out_y, ref_raw_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_raw_uv, tier.name) ||
          libyuv_ext::UYVYToNV12(src_422.data(), src_422.stride, out_y.data(),
                                 out_y.stride, out_uv.data(), out_uv.stride, w,
                                 h) != 0 ||
          !ComparePlanesExact(out_y, ref_uyvy_nv12_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_uyvy_nv12_uv, tier.name) ||
          libyuv_ext::YUY2ToNV12(src_422.data(), src_422.stride, out_y.data(),
                                 out_y.stride, out_uv.data(), out_uv.stride, w,
                                 h) != 0 ||
          !ComparePlanesExact(out_y, ref_yuy2_nv12_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_yuy2_nv12_uv, tier.name) ||
          libyuv_ext::I400ToNV12(src_y.data(), src_y.stride, out_y.data(),
                                 out_y.stride, out_uv.data(), out_uv.stride, w,
                                 h) != 0 ||
          !ComparePlanesExact(out_y, ref_i400_y, tier.name) ||
          !ComparePlanesExact(out_uv, ref_i400_uv, tier.name) ||
          libyuv_ext::UYVYToI400(src_422.data(), src_422.stride, out_y.data(),
                                 out_y.stride, w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_uyvy_nv12_y, tier.name) ||
          libyuv_ext::YUY2ToI400(src_422.data(), src_422.stride, out_y.data(),
                                 out_y.stride, w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_yuy2_i400_y, tier.name) ||
          libyuv_ext::I400ToJ400Matrix(src_y.data(), src_y.stride, out_y.data(),
                                       out_y.stride, &libyuv::kYuvH709Constants,
                                       w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_i400_j400, tier.name) ||
          libyuv_ext::UYVYToJ400Matrix(src_422.data(), src_422.stride,
                                       out_y.data(), out_y.stride,
                                       &libyuv::kYuvI601Constants, w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_uyvy_j400, tier.name) ||
          libyuv_ext::YUY2ToJ400Matrix(src_422.data(), src_422.stride,
                                       out_y.data(), out_y.stride,
                                       &libyuv::kYuv2020Constants, w, h) != 0 ||
          !ComparePlanesExact(out_y, ref_yuy2_j400, tier.name) ||
          libyuv_ext::J400ToI400Matrix(src_y.data(), src_y.stride, out_y.data(),
                                       out_y.stride,
                                       &libyuv::kArgbI601Constants, w,
                                       h) != 0 ||
          !ComparePlanesExact(out_y, ref_j400_i400, tier.name) ||
          libyuv_ext::UYVYToI400Matrix(src_422.data(), src_422.stride,
                                       out_y.data(), out_y.stride,
                                       &libyuv::kArgbH709Constants, w,
                                       h) != 0 ||
          !ComparePlanesExact(out_y, ref_uyvy_i400m, tier.name) ||
          libyuv_ext::YUY2ToI400Matrix(src_422.data(), src_422.stride,
                                       out_y.data(), out_y.stride,
                                       &libyuv::kArgbU2020Constants, w,
                                       h) != 0 ||
          !ComparePlanesExact(out_y, ref_yuy2_i400m, tier.name) ||
          libyuv_ext::J400ToNV12Matrix(src_y.data(), src_y.stride, out_y.data(),
                                       out_y.stride, out_uv.data(),
                                       out_uv.stride,
                                       &libyuv::kArgbI601Constants, w,
                                       h) != 0 ||
          !ComparePlanesExact(out_y, ref_j400_i400, tier.name) ||
          !ComparePlanesExact(out_uv, ref_i400_uv, tier.name)) {
        fprintf(stderr, "  in TestProductionResolutions %dx%d pad=%d tier=%s\n",
                w, h, pad, tier.name);
        return false;
      }
    }
  }
  return true;
}

}  // namespace

int main() {
  const IsaDiscoveryResult isa_info =
      DetectAvailableIsaTiers(/*include_vbmi_only=*/false);
  const std::vector<IsaTier>& tiers = isa_info.tested;
  PrintIsaSummary("NV12/I400 extensions", isa_info);

  if (VerifyC11AbiSmokeTest() != 0) {
    fprintf(stderr, "FAIL: C11 ABI smoke test failed\n");
    return 1;
  }
  if (!TestInvalidArgs()) {
    fprintf(stderr, "FAIL: invalid argument checks failed\n");
    return 1;
  }
  if (!TestCustomAndExtremeMatrices(tiers)) {
    fprintf(stderr, "FAIL: custom/extreme NV12 matrix checks failed\n");
    return 1;
  }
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
      {1, 1, 0},   {1, 3, 7},    {2, 2, 0},   {3, 3, 5},    {7, 5, 9},
      {8, 4, 0},   {15, 7, 11},  {16, 4, 0},  {17, 5, 13},  {31, 5, 7},
      {32, 4, 0},  {33, 4, 0},   {33, 5, 15}, {62, 6, 0},   {63, 3, 9},
      {64, 4, 0},  {65, 5, 17},  {129, 3, 7}, {65, -5, 11}, {16, -4, 0},
      {62, -4, 0}, {2050, 4, 6},
  };

  for (const auto& tc : kCases) {
    if (!TestNv12Case(tiers, tc.width, tc.height, tc.pad)) {
      return 1;
    }
  }
  if (!TestProductionResolutions(tiers)) {
    fprintf(stderr, "FAIL: production multi-resolution checks failed\n");
    return 1;
  }

  printf("PASS: all NV12/I400 multi-ISA bit-exact tests passed.\n");
  return 0;
}
