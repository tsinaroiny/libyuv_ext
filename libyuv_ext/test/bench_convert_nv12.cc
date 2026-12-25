#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <vector>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/planar_functions.h"
#include "libyuv_ext/convert_nv12.h"
#include "libyuv_ext/convert_rgb24.h"

namespace {

using Clock = std::chrono::steady_clock;

template <typename Fn>
double MeasureMsPerFrame(Fn&& fn, int warmup_iters, int bench_iters) {
  for (int i = 0; i < warmup_iters; ++i) {
    fn();
  }
  const auto t0 = Clock::now();
  for (int i = 0; i < bench_iters; ++i) {
    fn();
  }
  const auto t1 = Clock::now();
  const double total_ms =
      std::chrono::duration<double, std::milli>(t1 - t0).count();
  return total_ms / static_cast<double>(bench_iters);
}

void PrintRow(const char* name, double ext_ms, double ref_ms) {
  const double speedup = (ext_ms > 0.0) ? (ref_ms / ext_ms) : 0.0;
  printf(
      "  %-32s | ext: %6.3f ms (%6.1f FPS) | baseline: %6.3f ms | speedup: "
      "%.2fx\n",
      name, ext_ms, 1000.0 / ext_ms, ref_ms, speedup);
}

}  // namespace

int main(int argc, char** argv) {
  const int width = 1920;
  const int height = 1080;
  const int bench_iters = (argc > 1) ? std::atoi(argv[1]) : 100;
  const int warmup_iters = (bench_iters >= 10) ? 10 : 2;
  const int half_w = (width + 1) >> 1;
  const int half_h = (height + 1) >> 1;

  std::vector<uint8_t> src_24bit(static_cast<size_t>(width) * 3 * height, 100);
  std::vector<uint8_t> src_packed(static_cast<size_t>(width) * 2 * height, 128);
  std::vector<uint8_t> src_y(static_cast<size_t>(width) * height, 120);
  std::vector<uint8_t> src_u(static_cast<size_t>(half_w) * half_h, 110);
  std::vector<uint8_t> src_v(static_cast<size_t>(half_w) * half_h, 140);
  std::vector<uint8_t> src_uv(static_cast<size_t>(half_w) * 2 * half_h, 128);
  std::vector<uint8_t> dst_y(static_cast<size_t>(width) * height, 0);
  std::vector<uint8_t> dst_uv(static_cast<size_t>(half_w) * 2 * half_h, 0);
  std::vector<uint8_t> argb_tmp(static_cast<size_t>(width) * 4 * height, 0);

  printf("libyuv_ext NV12 1080p (%dx%d, %d iters, libyuv v%d)\n", width, height,
         bench_iters, libyuv_ext::LibyuvVersion());

  // RGB24 -> NV12 (BT.709 Limited) vs 2-step ARGB
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::RGB24ToNV12Matrix(
              src_24bit.data(), width * 3, dst_y.data(), width, dst_uv.data(),
              half_w * 2, libyuv_ext::ColorSpace::kBT709Limited, width, height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::RGB24ToARGB(src_24bit.data(), width * 3, argb_tmp.data(),
                              width * 4, width, height);
          libyuv::ARGBToNV12Matrix(argb_tmp.data(), width * 4, dst_y.data(),
                                   width, dst_uv.data(), half_w * 2,
                                   &libyuv::kArgbH709Constants, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("RGB24 -> NV12 (BT.709)", ext_ms, ref_ms);
  }

  // RAW -> NV12 (BT.709 Limited) vs 2-step ARGB
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::RAWToNV12Matrix(
              src_24bit.data(), width * 3, dst_y.data(), width, dst_uv.data(),
              half_w * 2, libyuv_ext::ColorSpace::kBT709Limited, width, height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::RAWToARGB(src_24bit.data(), width * 3, argb_tmp.data(),
                            width * 4, width, height);
          libyuv::ARGBToNV12Matrix(argb_tmp.data(), width * 4, dst_y.data(),
                                   width, dst_uv.data(), half_w * 2,
                                   &libyuv::kArgbH709Constants, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("RAW -> NV12 (BT.709)", ext_ms, ref_ms);
  }

  // UYVY -> NV12 vs upstream libyuv::UYVYToNV12
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::UYVYToNV12(src_packed.data(), width * 2, dst_y.data(),
                                 width, dst_uv.data(), half_w * 2, width,
                                 height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::UYVYToNV12(src_packed.data(), width * 2, dst_y.data(), width,
                             dst_uv.data(), half_w * 2, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("UYVY -> NV12", ext_ms, ref_ms);
  }

  // YUY2 -> NV12 vs upstream libyuv::YUY2ToNV12
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::YUY2ToNV12(src_packed.data(), width * 2, dst_y.data(),
                                 width, dst_uv.data(), half_w * 2, width,
                                 height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::YUY2ToNV12(src_packed.data(), width * 2, dst_y.data(), width,
                             dst_uv.data(), half_w * 2, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("YUY2 -> NV12", ext_ms, ref_ms);
  }

  // I420 -> NV12 vs upstream libyuv::I420ToNV12
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::I420ToNV12(src_y.data(), width, src_u.data(), half_w,
                                 src_v.data(), half_w, dst_y.data(), width,
                                 dst_uv.data(), half_w * 2, width, height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::I420ToNV12(src_y.data(), width, src_u.data(), half_w,
                             src_v.data(), half_w, dst_y.data(), width,
                             dst_uv.data(), half_w * 2, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("I420 -> NV12", ext_ms, ref_ms);
  }

  // NV21 -> NV12 vs upstream libyuv::NV21ToNV12
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::NV21ToNV12(src_y.data(), width, src_uv.data(), half_w * 2,
                                 dst_y.data(), width, dst_uv.data(), half_w * 2,
                                 width, height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::NV21ToNV12(src_y.data(), width, src_uv.data(), half_w * 2,
                             dst_y.data(), width, dst_uv.data(), half_w * 2,
                             width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("NV21 -> NV12", ext_ms, ref_ms);
  }

  // J400 -> JNV12 vs 2-step J400ToARGB + ARGBToNV12
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::J400ToJNV12(src_y.data(), width, dst_y.data(), width,
                                  dst_uv.data(), half_w * 2, width, height);
        },
        warmup_iters, bench_iters);
    const double ref_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::J400ToARGB(src_y.data(), width, argb_tmp.data(), width * 4,
                             width, height);
          libyuv::ARGBToNV12Matrix(argb_tmp.data(), width * 4, dst_y.data(),
                                   width, dst_uv.data(), half_w * 2,
                                   &libyuv::kArgbJPEGConstants, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("J400 -> JNV12", ext_ms, ref_ms);
  }

  return 0;
}
