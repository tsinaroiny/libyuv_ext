#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv_ext/convert_rgb24.h"

extern "C" int RunPureCAbiSmokeTest(void);

namespace {

using libyuv_ext::ColorSpace;
using libyuv_ext::ConstPlanes;
using libyuv_ext::FilterMode;
using libyuv_ext::PixelFormat;
using libyuv_ext::Planes;

constexpr uint8_t kGuardByte = 0xA5;
constexpr size_t kGuardPadding = 64;

constexpr ColorSpace kAllColorSpaces[] = {
    ColorSpace::kBT601Limited,  ColorSpace::kBT601Full,
    ColorSpace::kBT709Limited,  ColorSpace::kBT709Full,
    ColorSpace::kBT2020Limited, ColorSpace::kBT2020Full,
};

struct TestDim {
  int width;
  int height;
  int extra_stride;
};

constexpr TestDim kTestDims[] = {
    {1, 1, 0},    {2, 2, 0},    {7, 5, 11},   {8, 4, 0},
    {13, 9, 7},   {16, 16, 0},  {17, 13, 19}, {31, 19, 5},
    {32, 16, 16}, {63, 37, 13}, {128, 64, 0}, {2050, 4, 14},
};

const struct libyuv::YuvConstants* UpstreamYuvConstants(
    ColorSpace color_space) {
  switch (color_space) {
    case ColorSpace::kBT601Limited:
      return &libyuv::kYuvI601Constants;
    case ColorSpace::kBT601Full:
      return &libyuv::kYuvJPEGConstants;
    case ColorSpace::kBT709Limited:
      return &libyuv::kYuvH709Constants;
    case ColorSpace::kBT709Full:
      return &libyuv::kYuvF709Constants;
    case ColorSpace::kBT2020Limited:
      return &libyuv::kYuv2020Constants;
    case ColorSpace::kBT2020Full:
      return &libyuv::kYuvV2020Constants;
  }
  return nullptr;
}

const struct libyuv::ArgbConstants* UpstreamArgbConstants(
    ColorSpace color_space) {
  switch (color_space) {
    case ColorSpace::kBT601Limited:
      return &libyuv::kArgbI601Constants;
    case ColorSpace::kBT601Full:
      return &libyuv::kArgbJPEGConstants;
    case ColorSpace::kBT709Limited:
      return &libyuv::kArgbH709Constants;
    case ColorSpace::kBT709Full:
      return &libyuv::kArgbF709Constants;
    case ColorSpace::kBT2020Limited:
      return &libyuv::kArgbU2020Constants;
    case ColorSpace::kBT2020Full:
      return &libyuv::kArgbV2020Constants;
  }
  return nullptr;
}

void FillDeterministicPattern(std::vector<uint8_t>& buffer, uint32_t seed) {
  uint32_t state = seed;
  for (size_t i = 0; i < buffer.size(); ++i) {
    state = state * 1664525u + 1013904223u;
    buffer[i] = static_cast<uint8_t>((state >> 24) & 0xFFu);
  }
}

// Guarded 2D plane buffer with leading/trailing guard bytes AND row-padding
// guard bytes to catch any 1-byte out-of-bounds write.
struct GuardedPlane {
  int row_bytes;
  int stride;
  int height;
  std::vector<uint8_t> storage;

  GuardedPlane(int row_bytes_in, int stride_in, int height_in)
      : row_bytes(row_bytes_in),
        stride(stride_in),
        height(height_in),
        storage(kGuardPadding * 2 + static_cast<size_t>(stride_in) *
                                        static_cast<size_t>(height_in),
                kGuardByte) {}

  uint8_t* data() { return storage.data() + kGuardPadding; }
  const uint8_t* data() const { return storage.data() + kGuardPadding; }

  bool CheckGuards(const char* label) const {
    for (size_t i = 0; i < kGuardPadding; ++i) {
      if (storage[i] != kGuardByte ||
          storage[storage.size() - 1 - i] != kGuardByte) {
        fprintf(stderr, "FAIL [%s]: outer guard overwritten at offset %zu\n",
                label, i);
        return false;
      }
    }
    const uint8_t* base = data();
    for (int y = 0; y < height; ++y) {
      for (int x = row_bytes; x < stride; ++x) {
        if (base[y * stride + x] != kGuardByte) {
          fprintf(stderr,
                  "FAIL [%s]: row padding overwritten at row=%d col=%d\n",
                  label, y, x);
          return false;
        }
      }
    }
    return true;
  }
};

int MaxPlaneDiff(const uint8_t* plane_a,
                 int stride_a,
                 const uint8_t* plane_b,
                 int stride_b,
                 int row_bytes,
                 int height) {
  int max_diff = 0;
  for (int y = 0; y < height; ++y) {
    for (int x = 0; x < row_bytes; ++x) {
      const int diff = std::abs(static_cast<int>(plane_a[y * stride_a + x]) -
                                static_cast<int>(plane_b[y * stride_b + x]));
      if (diff > max_diff) {
        max_diff = diff;
      }
    }
  }
  return max_diff;
}

#define CHECK(cond, msg)                                                \
  do {                                                                  \
    if (!(cond)) {                                                      \
      fprintf(stderr, "FAIL (%s:%d): %s\n", __FILE__, __LINE__, (msg)); \
      return false;                                                     \
    }                                                                   \
  } while (0)

bool TestForwardYUY2AndUYVY() {
  for (const ColorSpace color_space : kAllColorSpaces) {
    const struct libyuv::YuvConstants* yuvconstants =
        UpstreamYuvConstants(color_space);
    for (const TestDim& dim : kTestDims) {
      const int width = dim.width;
      const int height = dim.height;
      const int src_row_bytes = ((width + 1) >> 1) * 4;
      const int src_stride = src_row_bytes + dim.extra_stride;
      const int dst_row_bytes = width * 3;
      const int dst_stride = dst_row_bytes + dim.extra_stride;

      std::vector<uint8_t> src_packed(static_cast<size_t>(src_stride) *
                                      static_cast<size_t>(height));
      FillDeterministicPattern(src_packed,
                               1001u + static_cast<uint32_t>(width));

      for (int height_sign : {1, -1}) {
        const int signed_height = height * height_sign;

        // --- YUY2 -> RGB24 ---
        GuardedPlane dst_opt(dst_row_bytes, dst_stride, height);
        GuardedPlane dst_c(dst_row_bytes, dst_stride, height);
        std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                      static_cast<size_t>(height));
        std::vector<uint8_t> ref_rgb24(static_cast<size_t>(dst_stride) *
                                       static_cast<size_t>(height));

        libyuv_ext::SetForceC(false);
        CHECK(libyuv_ext::YUY2ToRGB24Matrix(
                  src_packed.data(), src_stride, dst_opt.data(), dst_stride,
                  color_space, width, signed_height) == 0,
              "YUY2ToRGB24Matrix opt failed");
        CHECK(dst_opt.CheckGuards("YUY2ToRGB24Matrix opt"),
              "YUY2ToRGB24Matrix opt guard");

        libyuv_ext::SetForceC(true);
        CHECK(libyuv_ext::YUY2ToRGB24Matrix(
                  src_packed.data(), src_stride, dst_c.data(), dst_stride,
                  color_space, width, signed_height) == 0,
              "YUY2ToRGB24Matrix C failed");
        CHECK(dst_c.CheckGuards("YUY2ToRGB24Matrix C"),
              "YUY2ToRGB24Matrix C guard");
        libyuv_ext::SetForceC(false);

        CHECK(libyuv::YUY2ToARGBMatrix(src_packed.data(), src_stride,
                                       tmp_argb.data(), width * 4, yuvconstants,
                                       width, signed_height) == 0,
              "upstream YUY2ToARGBMatrix failed");
        CHECK(libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                                  dst_stride, width, height) == 0,
              "upstream ARGBToRGB24 failed");

        const int diff_c =
            MaxPlaneDiff(dst_opt.data(), dst_stride, dst_c.data(), dst_stride,
                         dst_row_bytes, height);
        const int diff_ref =
            MaxPlaneDiff(dst_opt.data(), dst_stride, ref_rgb24.data(),
                         dst_stride, dst_row_bytes, height);
        if (diff_c != 0 || diff_ref != 0) {
          fprintf(stderr,
                  "FAIL YUY2ToRGB24Matrix cs=%d %dx%d diff_c=%d diff_ref=%d\n",
                  static_cast<int>(color_space), width, signed_height, diff_c,
                  diff_ref);
          return false;
        }

        // --- UYVY -> RGB24 ---
        GuardedPlane dst_uyvy_opt(dst_row_bytes, dst_stride, height);
        GuardedPlane dst_uyvy_c(dst_row_bytes, dst_stride, height);

        libyuv_ext::SetForceC(false);
        CHECK(libyuv_ext::UYVYToRGB24Matrix(
                  src_packed.data(), src_stride, dst_uyvy_opt.data(),
                  dst_stride, color_space, width, signed_height) == 0,
              "UYVYToRGB24Matrix opt failed");
        CHECK(dst_uyvy_opt.CheckGuards("UYVYToRGB24Matrix opt"),
              "UYVYToRGB24Matrix opt guard");

        libyuv_ext::SetForceC(true);
        CHECK(libyuv_ext::UYVYToRGB24Matrix(
                  src_packed.data(), src_stride, dst_uyvy_c.data(), dst_stride,
                  color_space, width, signed_height) == 0,
              "UYVYToRGB24Matrix C failed");
        CHECK(dst_uyvy_c.CheckGuards("UYVYToRGB24Matrix C"),
              "UYVYToRGB24Matrix C guard");
        libyuv_ext::SetForceC(false);

        CHECK(libyuv::UYVYToARGBMatrix(src_packed.data(), src_stride,
                                       tmp_argb.data(), width * 4, yuvconstants,
                                       width, signed_height) == 0,
              "upstream UYVYToARGBMatrix failed");
        CHECK(libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                                  dst_stride, width, height) == 0,
              "upstream ARGBToRGB24 failed");

        const int uyvy_diff_c =
            MaxPlaneDiff(dst_uyvy_opt.data(), dst_stride, dst_uyvy_c.data(),
                         dst_stride, dst_row_bytes, height);
        const int uyvy_diff_ref =
            MaxPlaneDiff(dst_uyvy_opt.data(), dst_stride, ref_rgb24.data(),
                         dst_stride, dst_row_bytes, height);
        if (uyvy_diff_c != 0 || uyvy_diff_ref != 0) {
          fprintf(stderr,
                  "FAIL UYVYToRGB24Matrix cs=%d %dx%d diff_c=%d diff_ref=%d\n",
                  static_cast<int>(color_space), width, signed_height,
                  uyvy_diff_c, uyvy_diff_ref);
          return false;
        }
      }
    }
  }
  return true;
}

bool TestForwardI400AndJ400() {
  for (const TestDim& dim : kTestDims) {
    const int width = dim.width;
    const int height = dim.height;
    const int src_stride = width + dim.extra_stride;
    const int dst_row_bytes = width * 3;
    const int dst_stride = dst_row_bytes + dim.extra_stride;

    std::vector<uint8_t> src_y(static_cast<size_t>(src_stride) *
                               static_cast<size_t>(height));
    FillDeterministicPattern(src_y, 2002u + static_cast<uint32_t>(width));

    for (int height_sign : {1, -1}) {
      const int signed_height = height * height_sign;

      // J400 -> RGB24
      GuardedPlane dst_j400_opt(dst_row_bytes, dst_stride, height);
      GuardedPlane dst_j400_c(dst_row_bytes, dst_stride, height);

      libyuv_ext::SetForceC(false);
      CHECK(
          libyuv_ext::J400ToRGB24(src_y.data(), src_stride, dst_j400_opt.data(),
                                  dst_stride, width, signed_height) == 0,
          "J400ToRGB24 opt failed");
      CHECK(dst_j400_opt.CheckGuards("J400ToRGB24 opt"), "J400ToRGB24 guard");

      libyuv_ext::SetForceC(true);
      CHECK(libyuv_ext::J400ToRGB24(src_y.data(), src_stride, dst_j400_c.data(),
                                    dst_stride, width, signed_height) == 0,
            "J400ToRGB24 C failed");
      libyuv_ext::SetForceC(false);

      CHECK(MaxPlaneDiff(dst_j400_opt.data(), dst_stride, dst_j400_c.data(),
                         dst_stride, dst_row_bytes, height) == 0,
            "J400ToRGB24 opt vs C mismatch");

      // Verify exact B=G=R=Y pixel-by-pixel.
      for (int y = 0; y < height; ++y) {
        const int src_y_row = (height_sign < 0) ? (height - 1 - y) : y;
        for (int x = 0; x < width; ++x) {
          const uint8_t expected = src_y[src_y_row * src_stride + x];
          const uint8_t* pixel = dst_j400_opt.data() + y * dst_stride + x * 3;
          if (pixel[0] != expected || pixel[1] != expected ||
              pixel[2] != expected) {
            fprintf(stderr,
                    "FAIL J400ToRGB24 value mismatch at %dx%d (%d,%d)\n", width,
                    signed_height, x, y);
            return false;
          }
        }
      }

      // I400 -> RGB24 across all 6 color spaces
      for (const ColorSpace color_space : kAllColorSpaces) {
        GuardedPlane dst_i400_opt(dst_row_bytes, dst_stride, height);
        GuardedPlane dst_i400_c(dst_row_bytes, dst_stride, height);
        std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                      static_cast<size_t>(height));
        std::vector<uint8_t> ref_rgb24(static_cast<size_t>(dst_stride) *
                                       static_cast<size_t>(height));

        libyuv_ext::SetForceC(false);
        CHECK(libyuv_ext::I400ToRGB24Matrix(
                  src_y.data(), src_stride, dst_i400_opt.data(), dst_stride,
                  color_space, width, signed_height) == 0,
              "I400ToRGB24Matrix opt failed");
        CHECK(dst_i400_opt.CheckGuards("I400ToRGB24Matrix opt"),
              "I400ToRGB24Matrix guard");

        libyuv_ext::SetForceC(true);
        CHECK(libyuv_ext::I400ToRGB24Matrix(
                  src_y.data(), src_stride, dst_i400_c.data(), dst_stride,
                  color_space, width, signed_height) == 0,
              "I400ToRGB24Matrix C failed");
        libyuv_ext::SetForceC(false);

#if defined(__aarch64__)
        // Upstream libyuv I400ToARGBRow_SVE_SC (row_sve.h) executes
        // `mla z6.h, p0/m, z31.h, z1.h` on byte-replicated z31 (VG), which
        // corrupts bit 15 of the green offset when VG is odd (V2020 VG=37).
        // Mask SVE2/SME solely for the upstream reference oracle on V2020 so
        // libyuv_ext::I400ToRGB24Matrix is verified against libyuv's NEON/C
        // math.
        const bool mask_sve_oracle = (color_space == ColorSpace::kBT2020Full);
        if (mask_sve_oracle) {
          libyuv::MaskCpuFlags(~(libyuv::kCpuHasSVE2 | libyuv::kCpuHasSME));
        }
#endif
        const int ref_i400_rc = libyuv::I400ToARGBMatrix(
            src_y.data(), src_stride, tmp_argb.data(), width * 4,
            UpstreamYuvConstants(color_space), width, signed_height);
#if defined(__aarch64__)
        if (mask_sve_oracle) {
          libyuv::MaskCpuFlags(-1);
        }
#endif
        CHECK(ref_i400_rc == 0, "upstream I400ToARGBMatrix failed");
        CHECK(libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, ref_rgb24.data(),
                                  dst_stride, width, height) == 0,
              "upstream ARGBToRGB24 failed");

        const int diff_c =
            MaxPlaneDiff(dst_i400_opt.data(), dst_stride, dst_i400_c.data(),
                         dst_stride, dst_row_bytes, height);
        const int diff_ref =
            MaxPlaneDiff(dst_i400_opt.data(), dst_stride, ref_rgb24.data(),
                         dst_stride, dst_row_bytes, height);
        if (diff_c != 0 || diff_ref != 0) {
          fprintf(stderr,
                  "FAIL I400ToRGB24Matrix cs=%d %dx%d diff_c=%d diff_ref=%d\n",
                  static_cast<int>(color_space), width, signed_height, diff_c,
                  diff_ref);
          return false;
        }
      }
    }
  }
  return true;
}

bool TestForward420AndRAW() {
  for (const ColorSpace color_space : kAllColorSpaces) {
    const struct libyuv::YuvConstants* yuvconstants =
        UpstreamYuvConstants(color_space);
    for (const TestDim& dim : kTestDims) {
      const int width = dim.width;
      const int height = dim.height;
      const int half_w = (width + 1) >> 1;
      const int half_h = (height + 1) >> 1;
      const int stride_y = width + dim.extra_stride;
      const int stride_u = half_w + dim.extra_stride;
      const int stride_uv = half_w * 2 + dim.extra_stride;
      const int dst_row_bytes = width * 3;
      const int dst_stride = dst_row_bytes + dim.extra_stride;

      std::vector<uint8_t> src_y(static_cast<size_t>(stride_y) *
                                 static_cast<size_t>(height));
      std::vector<uint8_t> src_u(static_cast<size_t>(stride_u) *
                                 static_cast<size_t>(half_h));
      std::vector<uint8_t> src_v(static_cast<size_t>(stride_u) *
                                 static_cast<size_t>(half_h));
      std::vector<uint8_t> src_uv(static_cast<size_t>(stride_uv) *
                                  static_cast<size_t>(half_h));
      FillDeterministicPattern(src_y, 3001u);
      FillDeterministicPattern(src_u, 3002u);
      FillDeterministicPattern(src_v, 3003u);
      FillDeterministicPattern(src_uv, 3004u);

      // NV12
      GuardedPlane dst_nv12(dst_row_bytes, dst_stride, height);
      std::vector<uint8_t> ref_nv12(static_cast<size_t>(dst_stride) *
                                    static_cast<size_t>(height));
      CHECK(libyuv_ext::NV12ToRGB24Matrix(
                src_y.data(), stride_y, src_uv.data(), stride_uv,
                dst_nv12.data(), dst_stride, color_space, width, height) == 0,
            "NV12ToRGB24Matrix failed");
      CHECK(dst_nv12.CheckGuards("NV12ToRGB24Matrix"),
            "NV12ToRGB24Matrix guard");
      CHECK(libyuv::NV12ToRGB24Matrix(src_y.data(), stride_y, src_uv.data(),
                                      stride_uv, ref_nv12.data(), dst_stride,
                                      yuvconstants, width, height) == 0,
            "upstream NV12ToRGB24Matrix failed");
      CHECK(MaxPlaneDiff(dst_nv12.data(), dst_stride, ref_nv12.data(),
                         dst_stride, dst_row_bytes, height) == 0,
            "NV12ToRGB24Matrix mismatch");

      // NV21
      GuardedPlane dst_nv21(dst_row_bytes, dst_stride, height);
      std::vector<uint8_t> ref_nv21(static_cast<size_t>(dst_stride) *
                                    static_cast<size_t>(height));
      CHECK(libyuv_ext::NV21ToRGB24Matrix(
                src_y.data(), stride_y, src_uv.data(), stride_uv,
                dst_nv21.data(), dst_stride, color_space, width, height) == 0,
            "NV21ToRGB24Matrix failed");
      CHECK(dst_nv21.CheckGuards("NV21ToRGB24Matrix"),
            "NV21ToRGB24Matrix guard");
      CHECK(libyuv::NV21ToRGB24Matrix(src_y.data(), stride_y, src_uv.data(),
                                      stride_uv, ref_nv21.data(), dst_stride,
                                      yuvconstants, width, height) == 0,
            "upstream NV21ToRGB24Matrix failed");
      CHECK(MaxPlaneDiff(dst_nv21.data(), dst_stride, ref_nv21.data(),
                         dst_stride, dst_row_bytes, height) == 0,
            "NV21ToRGB24Matrix mismatch");

      // I420 (point-sampled + bilinear)
      for (FilterMode filter :
           {FilterMode::kFilterNone, FilterMode::kFilterBilinear}) {
        GuardedPlane dst_i420(dst_row_bytes, dst_stride, height);
        std::vector<uint8_t> ref_i420(static_cast<size_t>(dst_stride) *
                                      static_cast<size_t>(height));
        CHECK(libyuv_ext::I420ToRGB24MatrixFilter(
                  src_y.data(), stride_y, src_u.data(), stride_u, src_v.data(),
                  stride_u, dst_i420.data(), dst_stride, color_space, width,
                  height, filter) == 0,
              "I420ToRGB24MatrixFilter failed");
        CHECK(dst_i420.CheckGuards("I420ToRGB24MatrixFilter"),
              "I420ToRGB24MatrixFilter guard");
        CHECK(libyuv::I420ToRGB24MatrixFilter(
                  src_y.data(), stride_y, src_u.data(), stride_u, src_v.data(),
                  stride_u, ref_i420.data(), dst_stride, yuvconstants, width,
                  height,
                  filter == FilterMode::kFilterBilinear
                      ? libyuv::kFilterBilinear
                      : libyuv::kFilterNone) == 0,
              "upstream I420ToRGB24MatrixFilter failed");
        CHECK(MaxPlaneDiff(dst_i420.data(), dst_stride, ref_i420.data(),
                           dst_stride, dst_row_bytes, height) == 0,
              "I420ToRGB24MatrixFilter mismatch");
      }
    }
  }

  // RAW <-> RGB24 symmetry
  for (const TestDim& dim : kTestDims) {
    const int width = dim.width;
    const int height = dim.height;
    const int row_bytes = width * 3;
    const int stride = row_bytes + dim.extra_stride;
    std::vector<uint8_t> src_raw(static_cast<size_t>(stride) *
                                 static_cast<size_t>(height));
    FillDeterministicPattern(src_raw, 4001u);

    GuardedPlane dst_rgb24(row_bytes, stride, height);
    GuardedPlane dst_raw(row_bytes, stride, height);
    CHECK(libyuv_ext::RAWToRGB24(src_raw.data(), stride, dst_rgb24.data(),
                                 stride, width, height) == 0,
          "RAWToRGB24 failed");
    CHECK(dst_rgb24.CheckGuards("RAWToRGB24"), "RAWToRGB24 guard");
    for (int y = 0; y < height; ++y) {
      for (int x = 0; x < width; ++x) {
        const uint8_t* sp = src_raw.data() + y * stride + x * 3;
        const uint8_t* dp = dst_rgb24.data() + y * stride + x * 3;
        CHECK(dp[0] == sp[2] && dp[1] == sp[1] && dp[2] == sp[0],
              "RAWToRGB24 channel swap mismatch");
      }
    }
    CHECK(libyuv_ext::RGB24ToRAW(dst_rgb24.data(), stride, dst_raw.data(),
                                 stride, width, height) == 0,
          "RGB24ToRAW failed");
    CHECK(MaxPlaneDiff(src_raw.data(), stride, dst_raw.data(), stride,
                       row_bytes, height) == 0,
          "RAW->RGB24->RAW roundtrip mismatch");
  }
  return true;
}

bool TestReverseRGB24ToAllFormats() {
  for (const ColorSpace color_space : kAllColorSpaces) {
    const struct libyuv::ArgbConstants* argbconstants =
        UpstreamArgbConstants(color_space);
    for (const TestDim& dim : kTestDims) {
      const int width = dim.width;
      const int height = dim.height;
      const int half_w = (width + 1) >> 1;
      const int half_h = (height + 1) >> 1;
      const int src_stride = width * 3 + dim.extra_stride;

      std::vector<uint8_t> src_rgb24(static_cast<size_t>(src_stride) *
                                     static_cast<size_t>(height));
      FillDeterministicPattern(src_rgb24, 5001u + static_cast<uint32_t>(width));

      for (int height_sign : {1, -1}) {
        const int signed_height = height * height_sign;

        // Build full-frame ARGB reference via upstream RGB24ToARGB.
        std::vector<uint8_t> ref_argb(static_cast<size_t>(width) * 4u *
                                      static_cast<size_t>(height));
        CHECK(libyuv::RGB24ToARGB(src_rgb24.data(), src_stride, ref_argb.data(),
                                  width * 4, width, signed_height) == 0,
              "upstream RGB24ToARGB failed");

        // --- RGB24 -> I420 ---
        {
          const int sy = width + dim.extra_stride;
          const int suv = half_w + dim.extra_stride;
          GuardedPlane dy(width, sy, height);
          GuardedPlane du(half_w, suv, half_h);
          GuardedPlane dv(half_w, suv, half_h);
          std::vector<uint8_t> ry(static_cast<size_t>(sy) *
                                  static_cast<size_t>(height));
          std::vector<uint8_t> ru(static_cast<size_t>(suv) *
                                  static_cast<size_t>(half_h));
          std::vector<uint8_t> rv(static_cast<size_t>(suv) *
                                  static_cast<size_t>(half_h));

          CHECK(libyuv_ext::RGB24ToI420Matrix(
                    src_rgb24.data(), src_stride, dy.data(), sy, du.data(), suv,
                    dv.data(), suv, color_space, width, signed_height) == 0,
                "RGB24ToI420Matrix failed");
          CHECK(dy.CheckGuards("RGB24ToI420Matrix Y") &&
                    du.CheckGuards("RGB24ToI420Matrix U") &&
                    dv.CheckGuards("RGB24ToI420Matrix V"),
                "RGB24ToI420Matrix guards");

          CHECK(libyuv::ARGBToI420Matrix(ref_argb.data(), width * 4, ry.data(),
                                         sy, ru.data(), suv, rv.data(), suv,
                                         argbconstants, width, height) == 0,
                "upstream ARGBToI420Matrix failed");

          CHECK(MaxPlaneDiff(dy.data(), sy, ry.data(), sy, width, height) == 0,
                "RGB24ToI420Matrix Y mismatch");
          CHECK(
              MaxPlaneDiff(du.data(), suv, ru.data(), suv, half_w, half_h) == 0,
              "RGB24ToI420Matrix U mismatch");
          CHECK(
              MaxPlaneDiff(dv.data(), suv, rv.data(), suv, half_w, half_h) == 0,
              "RGB24ToI420Matrix V mismatch");
        }

        // --- RGB24 -> NV12 & NV21 ---
        for (bool is_nv21 : {false, true}) {
          const int sy = width + dim.extra_stride;
          const int suv = half_w * 2 + dim.extra_stride;
          GuardedPlane dy(width, sy, height);
          GuardedPlane duv(half_w * 2, suv, half_h);
          std::vector<uint8_t> ry(static_cast<size_t>(sy) *
                                  static_cast<size_t>(height));
          std::vector<uint8_t> ruv(static_cast<size_t>(suv) *
                                   static_cast<size_t>(half_h));

          const int rc =
              is_nv21 ? libyuv_ext::RGB24ToNV21Matrix(
                            src_rgb24.data(), src_stride, dy.data(), sy,
                            duv.data(), suv, color_space, width, signed_height)
                      : libyuv_ext::RGB24ToNV12Matrix(
                            src_rgb24.data(), src_stride, dy.data(), sy,
                            duv.data(), suv, color_space, width, signed_height);
          CHECK(rc == 0, is_nv21 ? "RGB24ToNV21Matrix failed"
                                 : "RGB24ToNV12Matrix failed");
          CHECK(
              dy.CheckGuards("RGB24ToNV Y") && duv.CheckGuards("RGB24ToNV UV"),
              "RGB24ToNV guards");

          const int ref_rc =
              is_nv21 ? libyuv::ARGBToNV21Matrix(ref_argb.data(), width * 4,
                                                 ry.data(), sy, ruv.data(), suv,
                                                 argbconstants, width, height)
                      : libyuv::ARGBToNV12Matrix(ref_argb.data(), width * 4,
                                                 ry.data(), sy, ruv.data(), suv,
                                                 argbconstants, width, height);
          CHECK(ref_rc == 0, "upstream ARGBToNVMatrix failed");

          CHECK(MaxPlaneDiff(dy.data(), sy, ry.data(), sy, width, height) == 0,
                "RGB24ToNV Y mismatch");
          CHECK(MaxPlaneDiff(duv.data(), suv, ruv.data(), suv, half_w * 2,
                             half_h) == 0,
                "RGB24ToNV UV mismatch");
        }

        // --- RGB24 -> YUY2 & UYVY ---
        for (bool is_uyvy : {false, true}) {
          const int row_bytes = half_w * 4;
          const int dst_stride = row_bytes + dim.extra_stride;
          GuardedPlane dst_packed(row_bytes, dst_stride, height);
          std::vector<uint8_t> ref_y422(static_cast<size_t>(width) *
                                        static_cast<size_t>(height));
          std::vector<uint8_t> ref_u422(static_cast<size_t>(half_w) *
                                        static_cast<size_t>(height));
          std::vector<uint8_t> ref_v422(static_cast<size_t>(half_w) *
                                        static_cast<size_t>(height));
          std::vector<uint8_t> ref_packed(static_cast<size_t>(dst_stride) *
                                          static_cast<size_t>(height));

          const int rc =
              is_uyvy ? libyuv_ext::RGB24ToUYVYMatrix(
                            src_rgb24.data(), src_stride, dst_packed.data(),
                            dst_stride, color_space, width, signed_height)
                      : libyuv_ext::RGB24ToYUY2Matrix(
                            src_rgb24.data(), src_stride, dst_packed.data(),
                            dst_stride, color_space, width, signed_height);
          CHECK(rc == 0, is_uyvy ? "RGB24ToUYVYMatrix failed"
                                 : "RGB24ToYUY2Matrix failed");
          CHECK(dst_packed.CheckGuards("RGB24ToPacked422"),
                "RGB24ToPacked422 guard");

          CHECK(libyuv::ARGBToI422Matrix(
                    ref_argb.data(), width * 4, ref_y422.data(), width,
                    ref_u422.data(), half_w, ref_v422.data(), half_w,
                    argbconstants, width, height) == 0,
                "upstream ARGBToI422Matrix failed");
          const int ref_rc =
              is_uyvy
                  ? libyuv::I422ToUYVY(ref_y422.data(), width, ref_u422.data(),
                                       half_w, ref_v422.data(), half_w,
                                       ref_packed.data(), dst_stride, width,
                                       height)
                  : libyuv::I422ToYUY2(ref_y422.data(), width, ref_u422.data(),
                                       half_w, ref_v422.data(), half_w,
                                       ref_packed.data(), dst_stride, width,
                                       height);
          CHECK(ref_rc == 0, "upstream I422ToPacked422 failed");

          CHECK(MaxPlaneDiff(dst_packed.data(), dst_stride, ref_packed.data(),
                             dst_stride, row_bytes, height) == 0,
                "RGB24ToPacked422 mismatch");
        }

        // --- RGB24 -> I400 ---
        {
          const int sy = width + dim.extra_stride;
          GuardedPlane dy_opt(width, sy, height);
          GuardedPlane dy_c(width, sy, height);
          std::vector<uint8_t> ry(static_cast<size_t>(sy) *
                                  static_cast<size_t>(height));
          std::vector<uint8_t> ru(static_cast<size_t>(half_w) *
                                  static_cast<size_t>(half_h));
          std::vector<uint8_t> rv(static_cast<size_t>(half_w) *
                                  static_cast<size_t>(half_h));

          libyuv_ext::SetForceC(false);
          CHECK(libyuv_ext::RGB24ToI400Matrix(src_rgb24.data(), src_stride,
                                              dy_opt.data(), sy, color_space,
                                              width, signed_height) == 0,
                "RGB24ToI400Matrix opt failed");
          CHECK(dy_opt.CheckGuards("RGB24ToI400Matrix opt"),
                "RGB24ToI400Matrix opt guard");

          libyuv_ext::SetForceC(true);
          CHECK(libyuv_ext::RGB24ToI400Matrix(src_rgb24.data(), src_stride,
                                              dy_c.data(), sy, color_space,
                                              width, signed_height) == 0,
                "RGB24ToI400Matrix C failed");
          CHECK(dy_c.CheckGuards("RGB24ToI400Matrix C"),
                "RGB24ToI400Matrix C guard");
          libyuv_ext::SetForceC(false);

          CHECK(
              libyuv::ARGBToI420Matrix(ref_argb.data(), width * 4, ry.data(),
                                       sy, ru.data(), half_w, rv.data(), half_w,
                                       argbconstants, width, height) == 0,
              "upstream ARGBToI420Matrix failed");
          CHECK(MaxPlaneDiff(dy_opt.data(), sy, dy_c.data(), sy, width,
                             height) == 0,
                "RGB24ToI400Matrix opt vs C mismatch");
          CHECK(MaxPlaneDiff(dy_opt.data(), sy, ry.data(), sy, width, height) ==
                    0,
                "RGB24ToI400Matrix vs upstream mismatch");
        }
      }
    }
  }
  return true;
}

bool TestUnifiedDispatcherAndErrorChecks() {
  const int width = 34;
  const int height = 18;
  const int rgb24_stride = width * 3 + 6;
  std::vector<uint8_t> src_rgb24(static_cast<size_t>(rgb24_stride) *
                                 static_cast<size_t>(height));
  FillDeterministicPattern(src_rgb24, 9001u);

  std::vector<uint8_t> dst_rgb24(static_cast<size_t>(rgb24_stride) *
                                 static_cast<size_t>(height));
  ConstPlanes rgb24_src = {{src_rgb24.data(), nullptr, nullptr},
                           {rgb24_stride, 0, 0}};
  CHECK(libyuv_ext::ConvertToRGB24(rgb24_src, PixelFormat::kRGB24,
                                   ColorSpace::kBT709Limited, dst_rgb24.data(),
                                   rgb24_stride, width, height) == 0,
        "ConvertToRGB24(RGB24) failed");
  CHECK(MaxPlaneDiff(src_rgb24.data(), rgb24_stride, dst_rgb24.data(),
                     rgb24_stride, width * 3, height) == 0,
        "ConvertToRGB24(RGB24) copy mismatch");

  Planes rgb24_dst = {{dst_rgb24.data(), nullptr, nullptr},
                      {rgb24_stride, 0, 0}};
  CHECK(libyuv_ext::ConvertFromRGB24(
            src_rgb24.data(), rgb24_stride, rgb24_dst, PixelFormat::kRGB24,
            ColorSpace::kBT709Limited, width, height) == 0,
        "ConvertFromRGB24(RGB24) failed");

  // Verify default BT.601 non-Matrix C++ convenience wrappers.
  const int half_w = (width + 1) >> 1;
  const int half_h = (height + 1) >> 1;
  std::vector<uint8_t> dst_y(static_cast<size_t>(width) * height);
  std::vector<uint8_t> dst_uv(static_cast<size_t>(half_w) * 2 * half_h);
  std::vector<uint8_t> ref_y(static_cast<size_t>(width) * height);
  std::vector<uint8_t> ref_uv(static_cast<size_t>(half_w) * 2 * half_h);
  CHECK(libyuv_ext::RGB24ToNV12(src_rgb24.data(), rgb24_stride, dst_y.data(),
                                width, dst_uv.data(), half_w * 2, width,
                                height) == 0,
        "RGB24ToNV12 default wrapper failed");
  CHECK(libyuv_ext::RGB24ToNV12Matrix(
            src_rgb24.data(), rgb24_stride, ref_y.data(), width, ref_uv.data(),
            half_w * 2, ColorSpace::kBT601Limited, width, height) == 0,
        "RGB24ToNV12Matrix BT.601 failed");
  CHECK(dst_y == ref_y && dst_uv == ref_uv,
        "RGB24ToNV12 default vs BT.601 mismatch");

  // Error handling checks
  CHECK(libyuv_ext::YUY2ToRGB24Matrix(nullptr, 0, dst_rgb24.data(),
                                      rgb24_stride, ColorSpace::kBT601Limited,
                                      width, height) == -1,
        "null src should fail");
  CHECK(libyuv_ext::YUY2ToRGB24Matrix(src_rgb24.data(), rgb24_stride, nullptr,
                                      rgb24_stride, ColorSpace::kBT601Limited,
                                      width, height) == -1,
        "null dst should fail");
  CHECK(libyuv_ext::YUY2ToRGB24Matrix(
            src_rgb24.data(), rgb24_stride, dst_rgb24.data(), rgb24_stride,
            ColorSpace::kBT601Limited, 0, height) == -1,
        "zero width should fail");
  CHECK(libyuv_ext::YUY2ToRGB24Matrix(
            src_rgb24.data(), rgb24_stride, dst_rgb24.data(), rgb24_stride,
            ColorSpace::kBT601Limited, width, 0) == -1,
        "zero height should fail");
  CHECK(libyuv_ext::YUY2ToRGB24Matrix(
            src_rgb24.data(), rgb24_stride, dst_rgb24.data(), rgb24_stride,
            ColorSpace::kBT601Limited, width, INT_MIN) == -1,
        "INT_MIN height should fail");
  CHECK(::lye_YUY2ToRGB24Matrix(
            src_rgb24.data(), rgb24_stride, dst_rgb24.data(), rgb24_stride,
            static_cast<LyeColorSpace>(99), width, height) == -1,
        "invalid colorspace should fail");
  CHECK(::lye_ConvertToRGB24(&rgb24_src, static_cast<LyePixelFormat>(99),
                             LYE_CS_BT601_LIMITED, dst_rgb24.data(),
                             rgb24_stride, width, height) == -1,
        "invalid format should fail");
  return true;
}

}  // namespace

int main() {
  printf("libyuv_ext unit test (linked libyuv version: %d)\n",
         libyuv_ext::LibyuvVersion());

  if (RunPureCAbiSmokeTest() != 0) {
    fprintf(stderr, "FAIL: RunPureCAbiSmokeTest\n");
    return 1;
  }
  printf("  [PASS] Pure C11 ABI smoke test\n");

  if (!TestForwardYUY2AndUYVY()) {
    return 1;
  }
  printf(
      "  [PASS] Forward YUY2/UYVY -> RGB24 (all 6 color spaces, bit-exact)\n");

  if (!TestForwardI400AndJ400()) {
    return 1;
  }
  printf(
      "  [PASS] Forward I400/J400 -> RGB24 (all 6 color spaces, bit-exact)\n");

  if (!TestForward420AndRAW()) {
    return 1;
  }
  printf("  [PASS] Forward NV12/NV21/I420(Filter)/RAW -> RGB24 (bit-exact)\n");

  if (!TestReverseRGB24ToAllFormats()) {
    return 1;
  }
  printf(
      "  [PASS] Reverse RGB24 -> I420/NV12/NV21/YUY2/UYVY/I400 (all 6 color "
      "spaces, bit-exact)\n");

  if (!TestUnifiedDispatcherAndErrorChecks()) {
    return 1;
  }
  printf("  [PASS] Unified dispatcher & invalid argument checks\n");

  printf("ALL TESTS PASSED.\n");
  return 0;
}
