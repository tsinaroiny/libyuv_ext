#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <algorithm>
#include <cstring>
#include <vector>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/planar_functions.h"
#include "libyuv_ext/libyuv_ext.h"

extern "C" int RunPureCAbiSmokeTest(void);

namespace {

using libyuv_ext::ColorSpace;
using libyuv_ext::ConstPlanes;
using libyuv_ext::PixelFormat;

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

bool TestRGB24AndRAWToNV12() {
  for (const ColorSpace color_space : kAllColorSpaces) {
    const struct libyuv::ArgbConstants* argbconstants =
        UpstreamArgbConstants(color_space);
    for (const TestDim& dim : kTestDims) {
      const int width = dim.width;
      const int height = dim.height;
      const int half_w = (width + 1) >> 1;
      const int half_h = (height + 1) >> 1;
      const int src_stride = width * 3 + dim.extra_stride;
      const int dst_stride_y = width + dim.extra_stride;
      const int dst_stride_uv = half_w * 2 + dim.extra_stride;

      std::vector<uint8_t> src_24bit(static_cast<size_t>(src_stride) *
                                     static_cast<size_t>(height));
      FillDeterministicPattern(src_24bit, 6101u + static_cast<uint32_t>(width));

      for (int height_sign : {1, -1}) {
        const int signed_height = height * height_sign;

        // --- RGB24 -> NV12 ---
        {
          GuardedPlane dy_opt(width, dst_stride_y, height);
          GuardedPlane duv_opt(half_w * 2, dst_stride_uv, half_h);
          GuardedPlane dy_c(width, dst_stride_y, height);
          GuardedPlane duv_c(half_w * 2, dst_stride_uv, half_h);
          std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                        static_cast<size_t>(height));
          std::vector<uint8_t> ref_y(static_cast<size_t>(dst_stride_y) *
                                     static_cast<size_t>(height));
          std::vector<uint8_t> ref_uv(static_cast<size_t>(dst_stride_uv) *
                                      static_cast<size_t>(half_h));

          libyuv_ext::SetForceC(false);
          CHECK(libyuv_ext::RGB24ToNV12Matrix(
                    src_24bit.data(), src_stride, dy_opt.data(), dst_stride_y,
                    duv_opt.data(), dst_stride_uv, color_space, width,
                    signed_height) == 0,
                "RGB24ToNV12Matrix opt failed");
          CHECK(dy_opt.CheckGuards("RGB24ToNV12 opt Y") &&
                    duv_opt.CheckGuards("RGB24ToNV12 opt UV"),
                "RGB24ToNV12 opt guards");

          libyuv_ext::SetForceC(true);
          CHECK(libyuv_ext::RGB24ToNV12Matrix(
                    src_24bit.data(), src_stride, dy_c.data(), dst_stride_y,
                    duv_c.data(), dst_stride_uv, color_space, width,
                    signed_height) == 0,
                "RGB24ToNV12Matrix C failed");
          CHECK(dy_c.CheckGuards("RGB24ToNV12 C Y") &&
                    duv_c.CheckGuards("RGB24ToNV12 C UV"),
                "RGB24ToNV12 C guards");
          libyuv_ext::SetForceC(false);

          CHECK(
              libyuv::RGB24ToARGB(src_24bit.data(), src_stride, tmp_argb.data(),
                                  width * 4, width, signed_height) == 0,
              "upstream RGB24ToARGB failed");
          CHECK(libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4,
                                         ref_y.data(), dst_stride_y,
                                         ref_uv.data(), dst_stride_uv,
                                         argbconstants, width, height) == 0,
                "upstream ARGBToNV12Matrix failed");

          const int diff_y_c =
              MaxPlaneDiff(dy_opt.data(), dst_stride_y, dy_c.data(),
                           dst_stride_y, width, height);
          const int diff_uv_c =
              MaxPlaneDiff(duv_opt.data(), dst_stride_uv, duv_c.data(),
                           dst_stride_uv, half_w * 2, half_h);
          const int diff_y_ref =
              MaxPlaneDiff(dy_opt.data(), dst_stride_y, ref_y.data(),
                           dst_stride_y, width, height);
          const int diff_uv_ref =
              MaxPlaneDiff(duv_opt.data(), dst_stride_uv, ref_uv.data(),
                           dst_stride_uv, half_w * 2, half_h);
          if (diff_y_c != 0 || diff_uv_c != 0 || diff_y_ref != 0 ||
              diff_uv_ref != 0) {
            fprintf(stderr,
                    "FAIL RGB24ToNV12Matrix cs=%d %dx%d diff_c=(%d,%d) "
                    "diff_ref=(%d,%d)\n",
                    static_cast<int>(color_space), width, signed_height,
                    diff_y_c, diff_uv_c, diff_y_ref, diff_uv_ref);
            return false;
          }
        }

        // --- RAW -> NV12 ---
        {
          GuardedPlane dy_opt(width, dst_stride_y, height);
          GuardedPlane duv_opt(half_w * 2, dst_stride_uv, half_h);
          GuardedPlane dy_c(width, dst_stride_y, height);
          GuardedPlane duv_c(half_w * 2, dst_stride_uv, half_h);
          std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                        static_cast<size_t>(height));
          std::vector<uint8_t> ref_y(static_cast<size_t>(dst_stride_y) *
                                     static_cast<size_t>(height));
          std::vector<uint8_t> ref_uv(static_cast<size_t>(dst_stride_uv) *
                                      static_cast<size_t>(half_h));

          libyuv_ext::SetForceC(false);
          CHECK(libyuv_ext::RAWToNV12Matrix(
                    src_24bit.data(), src_stride, dy_opt.data(), dst_stride_y,
                    duv_opt.data(), dst_stride_uv, color_space, width,
                    signed_height) == 0,
                "RAWToNV12Matrix opt failed");
          CHECK(dy_opt.CheckGuards("RAWToNV12 opt Y") &&
                    duv_opt.CheckGuards("RAWToNV12 opt UV"),
                "RAWToNV12 opt guards");

          libyuv_ext::SetForceC(true);
          CHECK(libyuv_ext::RAWToNV12Matrix(
                    src_24bit.data(), src_stride, dy_c.data(), dst_stride_y,
                    duv_c.data(), dst_stride_uv, color_space, width,
                    signed_height) == 0,
                "RAWToNV12Matrix C failed");
          CHECK(dy_c.CheckGuards("RAWToNV12 C Y") &&
                    duv_c.CheckGuards("RAWToNV12 C UV"),
                "RAWToNV12 C guards");
          libyuv_ext::SetForceC(false);

          CHECK(libyuv::RAWToARGB(src_24bit.data(), src_stride, tmp_argb.data(),
                                  width * 4, width, signed_height) == 0,
                "upstream RAWToARGB failed");
          CHECK(libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4,
                                         ref_y.data(), dst_stride_y,
                                         ref_uv.data(), dst_stride_uv,
                                         argbconstants, width, height) == 0,
                "upstream ARGBToNV12Matrix (RAW) failed");

          const int diff_y_c =
              MaxPlaneDiff(dy_opt.data(), dst_stride_y, dy_c.data(),
                           dst_stride_y, width, height);
          const int diff_uv_c =
              MaxPlaneDiff(duv_opt.data(), dst_stride_uv, duv_c.data(),
                           dst_stride_uv, half_w * 2, half_h);
          const int diff_y_ref =
              MaxPlaneDiff(dy_opt.data(), dst_stride_y, ref_y.data(),
                           dst_stride_y, width, height);
          const int diff_uv_ref =
              MaxPlaneDiff(duv_opt.data(), dst_stride_uv, ref_uv.data(),
                           dst_stride_uv, half_w * 2, half_h);
          if (diff_y_c != 0 || diff_uv_c != 0 || diff_y_ref != 0 ||
              diff_uv_ref != 0) {
            fprintf(stderr,
                    "FAIL RAWToNV12Matrix cs=%d %dx%d diff_c=(%d,%d) "
                    "diff_ref=(%d,%d)\n",
                    static_cast<int>(color_space), width, signed_height,
                    diff_y_c, diff_uv_c, diff_y_ref, diff_uv_ref);
            return false;
          }
        }
      }
    }
  }
  return true;
}

bool TestPacked422ToNV12() {
  for (const TestDim& dim : kTestDims) {
    const int width = dim.width;
    const int height = dim.height;
    const int half_w = (width + 1) >> 1;
    const int half_h = (height + 1) >> 1;
    const int src_row_bytes = half_w * 4;
    const int src_stride = src_row_bytes + dim.extra_stride;
    const int dst_stride_y = width + dim.extra_stride;
    const int dst_stride_uv = half_w * 2 + dim.extra_stride;

    std::vector<uint8_t> src_packed(static_cast<size_t>(src_stride) *
                                    static_cast<size_t>(height));
    FillDeterministicPattern(src_packed, 7201u + static_cast<uint32_t>(width));

    for (int height_sign : {1, -1}) {
      const int signed_height = height * height_sign;

      // --- YUY2 -> NV12 ---
      {
        GuardedPlane dy(width, dst_stride_y, height);
        GuardedPlane duv(half_w * 2, dst_stride_uv, half_h);
        std::vector<uint8_t> ref_y(static_cast<size_t>(dst_stride_y) *
                                   static_cast<size_t>(height));
        std::vector<uint8_t> ref_uv(static_cast<size_t>(dst_stride_uv) *
                                    static_cast<size_t>(half_h));

        CHECK(libyuv_ext::YUY2ToNV12(src_packed.data(), src_stride, dy.data(),
                                     dst_stride_y, duv.data(), dst_stride_uv,
                                     width, signed_height) == 0,
              "YUY2ToNV12 failed");
        CHECK(
            dy.CheckGuards("YUY2ToNV12 Y") && duv.CheckGuards("YUY2ToNV12 UV"),
            "YUY2ToNV12 guards");
        CHECK(libyuv::YUY2ToNV12(src_packed.data(), src_stride, ref_y.data(),
                                 dst_stride_y, ref_uv.data(), dst_stride_uv,
                                 width, signed_height) == 0,
              "upstream YUY2ToNV12 failed");
        CHECK(MaxPlaneDiff(dy.data(), dst_stride_y, ref_y.data(), dst_stride_y,
                           width, height) == 0,
              "YUY2ToNV12 Y mismatch");
        CHECK(MaxPlaneDiff(duv.data(), dst_stride_uv, ref_uv.data(),
                           dst_stride_uv, half_w * 2, half_h) == 0,
              "YUY2ToNV12 UV mismatch");
      }

      // --- UYVY -> NV12 (opt vs scalar C vs upstream) ---
      {
        GuardedPlane dy_opt(width, dst_stride_y, height);
        GuardedPlane duv_opt(half_w * 2, dst_stride_uv, half_h);
        GuardedPlane dy_c(width, dst_stride_y, height);
        GuardedPlane duv_c(half_w * 2, dst_stride_uv, half_h);
        std::vector<uint8_t> ref_y(static_cast<size_t>(dst_stride_y) *
                                   static_cast<size_t>(height));
        std::vector<uint8_t> ref_uv(static_cast<size_t>(dst_stride_uv) *
                                    static_cast<size_t>(half_h));

        libyuv_ext::SetForceC(false);
        CHECK(libyuv_ext::UYVYToNV12(
                  src_packed.data(), src_stride, dy_opt.data(), dst_stride_y,
                  duv_opt.data(), dst_stride_uv, width, signed_height) == 0,
              "UYVYToNV12 opt failed");
        CHECK(dy_opt.CheckGuards("UYVYToNV12 opt Y") &&
                  duv_opt.CheckGuards("UYVYToNV12 opt UV"),
              "UYVYToNV12 opt guards");

        libyuv_ext::SetForceC(true);
        CHECK(libyuv_ext::UYVYToNV12(src_packed.data(), src_stride, dy_c.data(),
                                     dst_stride_y, duv_c.data(), dst_stride_uv,
                                     width, signed_height) == 0,
              "UYVYToNV12 C failed");
        CHECK(dy_c.CheckGuards("UYVYToNV12 C Y") &&
                  duv_c.CheckGuards("UYVYToNV12 C UV"),
              "UYVYToNV12 C guards");
        libyuv_ext::SetForceC(false);

        CHECK(libyuv::UYVYToNV12(src_packed.data(), src_stride, ref_y.data(),
                                 dst_stride_y, ref_uv.data(), dst_stride_uv,
                                 width, signed_height) == 0,
              "upstream UYVYToNV12 failed");

        if (MaxPlaneDiff(dy_opt.data(), dst_stride_y, dy_c.data(), dst_stride_y,
                         width, height) != 0 ||
            MaxPlaneDiff(duv_opt.data(), dst_stride_uv, duv_c.data(),
                         dst_stride_uv, half_w * 2, half_h) != 0 ||
            MaxPlaneDiff(dy_opt.data(), dst_stride_y, ref_y.data(),
                         dst_stride_y, width, height) != 0 ||
            MaxPlaneDiff(duv_opt.data(), dst_stride_uv, ref_uv.data(),
                         dst_stride_uv, half_w * 2, half_h) != 0) {
          fprintf(stderr, "FAIL UYVYToNV12 %dx%d mismatch\n", width,
                  signed_height);
          return false;
        }
      }
    }
  }
  return true;
}

bool TestPlanarAndGreyToNV12() {
  for (const TestDim& dim : kTestDims) {
    const int width = dim.width;
    const int height = dim.height;
    const int half_w = (width + 1) >> 1;
    const int half_h = (height + 1) >> 1;
    const int stride_y = width + dim.extra_stride;
    const int stride_u = half_w + dim.extra_stride;
    const int stride_uv = half_w * 2 + dim.extra_stride;

    std::vector<uint8_t> src_y(static_cast<size_t>(stride_y) *
                               static_cast<size_t>(height));
    std::vector<uint8_t> src_u(static_cast<size_t>(stride_u) *
                               static_cast<size_t>(half_h));
    std::vector<uint8_t> src_v(static_cast<size_t>(stride_u) *
                               static_cast<size_t>(half_h));
    std::vector<uint8_t> src_uv(static_cast<size_t>(stride_uv) *
                                static_cast<size_t>(half_h));
    FillDeterministicPattern(src_y, 8301u + static_cast<uint32_t>(width));
    FillDeterministicPattern(src_u, 8302u);
    FillDeterministicPattern(src_v, 8303u);
    FillDeterministicPattern(src_uv, 8304u);

    for (int height_sign : {1, -1}) {
      const int signed_height = height * height_sign;

      // NV12Copy
      {
        GuardedPlane dy(width, stride_y, height);
        GuardedPlane duv(half_w * 2, stride_uv, half_h);
        std::vector<uint8_t> ry(static_cast<size_t>(stride_y) *
                                static_cast<size_t>(height));
        std::vector<uint8_t> ruv(static_cast<size_t>(stride_uv) *
                                 static_cast<size_t>(half_h));
        CHECK(libyuv_ext::NV12Copy(src_y.data(), stride_y, src_uv.data(),
                                   stride_uv, dy.data(), stride_y, duv.data(),
                                   stride_uv, width, signed_height) == 0,
              "NV12Copy failed");
        CHECK(dy.CheckGuards("NV12Copy Y") && duv.CheckGuards("NV12Copy UV"),
              "NV12Copy guards");
        CHECK(libyuv::NV12Copy(src_y.data(), stride_y, src_uv.data(), stride_uv,
                               ry.data(), stride_y, ruv.data(), stride_uv,
                               width, signed_height) == 0,
              "upstream NV12Copy failed");
        CHECK(MaxPlaneDiff(dy.data(), stride_y, ry.data(), stride_y, width,
                           height) == 0 &&
                  MaxPlaneDiff(duv.data(), stride_uv, ruv.data(), stride_uv,
                               half_w * 2, half_h) == 0,
              "NV12Copy mismatch");
      }

      // NV21 -> NV12 (including macro coexistence with libyuv/planar_functions)
      {
        GuardedPlane dy(width, stride_y, height);
        GuardedPlane duv(half_w * 2, stride_uv, half_h);
        std::vector<uint8_t> ry(static_cast<size_t>(stride_y) *
                                static_cast<size_t>(height));
        std::vector<uint8_t> ruv(static_cast<size_t>(stride_uv) *
                                 static_cast<size_t>(half_h));
        CHECK(libyuv_ext::NV21ToNV12(src_y.data(), stride_y, src_uv.data(),
                                     stride_uv, dy.data(), stride_y, duv.data(),
                                     stride_uv, width, signed_height) == 0,
              "NV21ToNV12 failed");
        CHECK(
            dy.CheckGuards("NV21ToNV12 Y") && duv.CheckGuards("NV21ToNV12 UV"),
            "NV21ToNV12 guards");
        CHECK(libyuv::NV21ToNV12(src_y.data(), stride_y, src_uv.data(),
                                 stride_uv, ry.data(), stride_y, ruv.data(),
                                 stride_uv, width, signed_height) == 0,
              "upstream NV21ToNV12 failed");
        CHECK(MaxPlaneDiff(dy.data(), stride_y, ry.data(), stride_y, width,
                           height) == 0 &&
                  MaxPlaneDiff(duv.data(), stride_uv, ruv.data(), stride_uv,
                               half_w * 2, half_h) == 0,
              "NV21ToNV12 mismatch");

        // Skip-Y mode (dst_y == nullptr)
        GuardedPlane duv_only(half_w * 2, stride_uv, half_h);
        CHECK(libyuv_ext::NV21ToNV12(nullptr, 0, src_uv.data(), stride_uv,
                                     nullptr, 0, duv_only.data(), stride_uv,
                                     width, signed_height) == 0,
              "NV21ToNV12 skip-Y failed");
        CHECK(MaxPlaneDiff(duv_only.data(), stride_uv, ruv.data(), stride_uv,
                           half_w * 2, half_h) == 0,
              "NV21ToNV12 skip-Y mismatch");
      }

      // I420 -> NV12
      {
        GuardedPlane dy(width, stride_y, height);
        GuardedPlane duv(half_w * 2, stride_uv, half_h);
        std::vector<uint8_t> ry(static_cast<size_t>(stride_y) *
                                static_cast<size_t>(height));
        std::vector<uint8_t> ruv(static_cast<size_t>(stride_uv) *
                                 static_cast<size_t>(half_h));
        CHECK(libyuv_ext::I420ToNV12(src_y.data(), stride_y, src_u.data(),
                                     stride_u, src_v.data(), stride_u,
                                     dy.data(), stride_y, duv.data(), stride_uv,
                                     width, signed_height) == 0,
              "I420ToNV12 failed");
        CHECK(
            dy.CheckGuards("I420ToNV12 Y") && duv.CheckGuards("I420ToNV12 UV"),
            "I420ToNV12 guards");
        CHECK(libyuv::I420ToNV12(src_y.data(), stride_y, src_u.data(), stride_u,
                                 src_v.data(), stride_u, ry.data(), stride_y,
                                 ruv.data(), stride_uv, width,
                                 signed_height) == 0,
              "upstream I420ToNV12 failed");
        CHECK(MaxPlaneDiff(dy.data(), stride_y, ry.data(), stride_y, width,
                           height) == 0 &&
                  MaxPlaneDiff(duv.data(), stride_uv, ruv.data(), stride_uv,
                               half_w * 2, half_h) == 0,
              "I420ToNV12 mismatch");
      }

      // I400 -> NV12 & J400 -> JNV12
      {
        GuardedPlane dy_i400(width, stride_y, height);
        GuardedPlane duv_i400(half_w * 2, stride_uv, half_h);
        GuardedPlane dy_j400(width, stride_y, height);
        GuardedPlane duv_j400(half_w * 2, stride_uv, half_h);

        CHECK(libyuv_ext::I400ToNV12(src_y.data(), stride_y, dy_i400.data(),
                                     stride_y, duv_i400.data(), stride_uv,
                                     width, signed_height) == 0,
              "I400ToNV12 failed");
        CHECK(dy_i400.CheckGuards("I400ToNV12 Y") &&
                  duv_i400.CheckGuards("I400ToNV12 UV"),
              "I400ToNV12 guards");

        CHECK(libyuv_ext::J400ToJNV12(src_y.data(), stride_y, dy_j400.data(),
                                      stride_y, duv_j400.data(), stride_uv,
                                      width, signed_height) == 0,
              "J400ToJNV12 failed");
        CHECK(dy_j400.CheckGuards("J400ToJNV12 Y") &&
                  duv_j400.CheckGuards("J400ToJNV12 UV"),
              "J400ToJNV12 guards");

        for (int y = 0; y < height; ++y) {
          const int src_row = (height_sign < 0) ? (height - 1 - y) : y;
          for (int x = 0; x < width; ++x) {
            const uint8_t expected_y = src_y[src_row * stride_y + x];
            CHECK(dy_i400.data()[y * stride_y + x] == expected_y &&
                      dy_j400.data()[y * stride_y + x] == expected_y,
                  "I400/J400 Y value mismatch");
          }
        }
        for (int y = 0; y < half_h; ++y) {
          for (int x = 0; x < half_w * 2; ++x) {
            CHECK(duv_i400.data()[y * stride_uv + x] == 128 &&
                      duv_j400.data()[y * stride_uv + x] == 128,
                  "I400/J400 UV neutral 128 mismatch");
          }
        }

        // Skip-Y mode (dst_y == nullptr)
        GuardedPlane duv_only(half_w * 2, stride_uv, half_h);
        CHECK(libyuv_ext::I400ToNV12(nullptr, 0, nullptr, 0, duv_only.data(),
                                     stride_uv, width, signed_height) == 0,
              "I400ToNV12 skip-Y failed");
        CHECK(duv_only.CheckGuards("I400ToNV12 skip-Y UV"),
              "I400ToNV12 skip-Y guard");
      }
    }
  }
  return true;
}

bool TestUnifiedDispatcherAndWrappers() {
  const int width = 34;
  const int height = 18;
  const int half_w = (width + 1) >> 1;
  const int half_h = (height + 1) >> 1;
  const int stride_24 = width * 3 + 6;
  const int stride_y = width + 6;
  const int stride_uv = half_w * 2 + 6;

  std::vector<uint8_t> src_24(static_cast<size_t>(stride_24) * height);
  FillDeterministicPattern(src_24, 9501u);

  // Verify non-Matrix BT.601 limited / full convenience wrappers.
  std::vector<uint8_t> dy1(static_cast<size_t>(stride_y) * height);
  std::vector<uint8_t> duv1(static_cast<size_t>(stride_uv) * half_h);
  std::vector<uint8_t> dy2(static_cast<size_t>(stride_y) * height);
  std::vector<uint8_t> duv2(static_cast<size_t>(stride_uv) * half_h);

  CHECK(libyuv_ext::RAWToNV12(src_24.data(), stride_24, dy1.data(), stride_y,
                              duv1.data(), stride_uv, width, height) == 0,
        "RAWToNV12 failed");
  CHECK(libyuv_ext::RAWToNV12Matrix(
            src_24.data(), stride_24, dy2.data(), stride_y, duv2.data(),
            stride_uv, ColorSpace::kBT601Limited, width, height) == 0,
        "RAWToNV12Matrix BT.601 failed");
  CHECK(MaxPlaneDiff(dy1.data(), stride_y, dy2.data(), stride_y, width,
                     height) == 0 &&
            MaxPlaneDiff(duv1.data(), stride_uv, duv2.data(), stride_uv,
                         half_w * 2, half_h) == 0,
        "RAWToNV12 default mismatch");

  CHECK(libyuv_ext::RAWToJNV12(src_24.data(), stride_24, dy1.data(), stride_y,
                               duv1.data(), stride_uv, width, height) == 0,
        "RAWToJNV12 failed");
  CHECK(libyuv_ext::RAWToNV12Matrix(src_24.data(), stride_24, dy2.data(),
                                    stride_y, duv2.data(), stride_uv,
                                    ColorSpace::kBT601Full, width, height) == 0,
        "RAWToNV12Matrix BT.601 full failed");
  CHECK(MaxPlaneDiff(dy1.data(), stride_y, dy2.data(), stride_y, width,
                     height) == 0 &&
            MaxPlaneDiff(duv1.data(), stride_uv, duv2.data(), stride_uv,
                         half_w * 2, half_h) == 0,
        "RAWToJNV12 mismatch");

  CHECK(libyuv_ext::RGB24ToJNV12(src_24.data(), stride_24, dy1.data(), stride_y,
                                 duv1.data(), stride_uv, width, height) == 0,
        "RGB24ToJNV12 failed");
  CHECK(libyuv_ext::RGB24ToNV12Matrix(
            src_24.data(), stride_24, dy2.data(), stride_y, duv2.data(),
            stride_uv, ColorSpace::kBT601Full, width, height) == 0,
        "RGB24ToNV12Matrix BT.601 full failed");
  CHECK(MaxPlaneDiff(dy1.data(), stride_y, dy2.data(), stride_y, width,
                     height) == 0 &&
            MaxPlaneDiff(duv1.data(), stride_uv, duv2.data(), stride_uv,
                         half_w * 2, half_h) == 0,
        "RGB24ToJNV12 mismatch");

  // Unified ConvertToNV12 dispatcher checks across RAW & RGB24.
  ConstPlanes src_planes = {{src_24.data(), nullptr, nullptr},
                            {stride_24, 0, 0}};
  CHECK(libyuv_ext::ConvertToNV12(
            src_planes, PixelFormat::kRAW, ColorSpace::kBT709Limited,
            dy1.data(), stride_y, duv1.data(), stride_uv, width, height) == 0,
        "ConvertToNV12(RAW) failed");
  CHECK(libyuv_ext::RAWToNV12Matrix(
            src_24.data(), stride_24, dy2.data(), stride_y, duv2.data(),
            stride_uv, ColorSpace::kBT709Limited, width, height) == 0,
        "RAWToNV12Matrix BT.709 failed");
  CHECK(MaxPlaneDiff(dy1.data(), stride_y, dy2.data(), stride_y, width,
                     height) == 0 &&
            MaxPlaneDiff(duv1.data(), stride_uv, duv2.data(), stride_uv,
                         half_w * 2, half_h) == 0,
        "ConvertToNV12(RAW) mismatch");

  // Invalid argument checks
  CHECK(libyuv_ext::RAWToNV12Matrix(
            nullptr, 0, dy1.data(), stride_y, duv1.data(), stride_uv,
            ColorSpace::kBT709Limited, width, height) == -1,
        "null src_raw should fail");
  CHECK(libyuv_ext::RAWToNV12Matrix(
            src_24.data(), stride_24, dy1.data(), stride_y, nullptr, stride_uv,
            ColorSpace::kBT709Limited, width, height) == -1,
        "null dst_uv should fail");
  CHECK(libyuv_ext::RAWToNV12Matrix(src_24.data(), stride_24, dy1.data(),
                                    stride_y, duv1.data(), stride_uv,
                                    ColorSpace::kBT709Limited, 0, height) == -1,
        "zero width should fail");
  CHECK(libyuv_ext::RAWToNV12Matrix(
            src_24.data(), stride_24, dy1.data(), stride_y, duv1.data(),
            stride_uv, ColorSpace::kBT709Limited, width, INT_MIN) == -1,
        "INT_MIN height should fail");
  CHECK(::lye_RAWToNV12Matrix(
            src_24.data(), stride_24, dy1.data(), stride_y, duv1.data(),
            stride_uv, static_cast<LyeColorSpace>(99), width, height) == -1,
        "invalid color_space should fail");
  CHECK(::lye_ConvertToNV12(&src_planes, static_cast<LyePixelFormat>(99),
                            LYE_CS_BT709_LIMITED, dy1.data(), stride_y,
                            duv1.data(), stride_uv, width, height) == -1,
        "invalid src_format should fail");
  return true;
}

}  // namespace

int main() {
  printf("libyuv_ext NV12 unit test (linked libyuv version: %d)\n",
         libyuv_ext::LibyuvVersion());

  if (RunPureCAbiSmokeTest() != 0) {
    fprintf(stderr, "FAIL: RunPureCAbiSmokeTest\n");
    return 1;
  }
  printf("  [PASS] Pure C11 ABI smoke test\n");

  if (!TestRGB24AndRAWToNV12()) {
    return 1;
  }
  printf("  [PASS] RGB24 / RAW -> NV12 (all 6 color spaces, bit-exact)\n");

  if (!TestPacked422ToNV12()) {
    return 1;
  }
  printf("  [PASS] YUY2 / UYVY -> NV12 (bit-exact)\n");

  if (!TestPlanarAndGreyToNV12()) {
    return 1;
  }
  printf("  [PASS] NV12 / NV21 / I420 / I400 / J400 -> NV12 (bit-exact)\n");

  if (!TestUnifiedDispatcherAndWrappers()) {
    return 1;
  }
  printf(
      "  [PASS] Unified ConvertToNV12, wrappers & invalid argument checks\n");

  printf("ALL NV12 TESTS PASSED.\n");
  return 0;
}
