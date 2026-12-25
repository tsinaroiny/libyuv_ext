#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <vector>

#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/planar_functions.h"
#include "libyuv_ext/convert_bgr.h"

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

void PrintRow(const char* name, double ext_ms, double naive_ms) {
  const double speedup = (ext_ms > 0.0) ? (naive_ms / ext_ms) : 0.0;
  printf(
      "  %-32s | ext: %6.3f ms (%6.1f FPS) | 2-step ARGB: %6.3f ms | speedup: "
      "%.2fx\n",
      name, ext_ms, 1000.0 / ext_ms, naive_ms, speedup);
}

}  // namespace

int main(int argc, char** argv) {
  const int width = 1920;
  const int height = 1080;
  const int bench_iters = (argc > 1) ? std::atoi(argv[1]) : 100;
  const int warmup_iters = (bench_iters >= 10) ? 10 : 2;
  const int half_w = (width + 1) >> 1;
  const int half_h = (height + 1) >> 1;

  std::vector<uint8_t> y_plane(static_cast<size_t>(width) * height, 120);
  std::vector<uint8_t> uv_plane(static_cast<size_t>(half_w) * 2 * half_h, 128);
  std::vector<uint8_t> u_plane(static_cast<size_t>(half_w) * half_h, 110);
  std::vector<uint8_t> v_plane(static_cast<size_t>(half_w) * half_h, 140);
  std::vector<uint8_t> yuy2(static_cast<size_t>(width) * 2 * height, 128);
  std::vector<uint8_t> bgr(static_cast<size_t>(width) * 3 * height, 100);
  std::vector<uint8_t> argb_tmp(static_cast<size_t>(width) * 4 * height, 0);

  printf("libyuv_ext 1080p (%dx%d, %d iters, libyuv v%d)\n", width, height,
         bench_iters, libyuv_ext::LibyuvVersion());

  // YUY2 -> BGR (BT.709 Limited)
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::YUY2ToBGR(yuy2.data(), width * 2, bgr.data(), width * 3,
                                libyuv_ext::ColorSpace::kBT709Limited, width,
                                height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::YUY2ToARGBMatrix(yuy2.data(), width * 2, argb_tmp.data(),
                                   width * 4, &libyuv::kYuvH709Constants, width,
                                   height);
          libyuv::ARGBToRGB24(argb_tmp.data(), width * 4, bgr.data(), width * 3,
                              width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("YUY2 -> BGR (BT.709)", ext_ms, naive_ms);
  }

  // UYVY -> BGR (BT.709 Limited)
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::UYVYToBGR(yuy2.data(), width * 2, bgr.data(), width * 3,
                                libyuv_ext::ColorSpace::kBT709Limited, width,
                                height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::UYVYToARGBMatrix(yuy2.data(), width * 2, argb_tmp.data(),
                                   width * 4, &libyuv::kYuvH709Constants, width,
                                   height);
          libyuv::ARGBToRGB24(argb_tmp.data(), width * 4, bgr.data(), width * 3,
                              width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("UYVY -> BGR (BT.709)", ext_ms, naive_ms);
  }

  // I400 -> BGR (BT.709 Limited)
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::I400ToBGR(y_plane.data(), width, bgr.data(), width * 3,
                                libyuv_ext::ColorSpace::kBT709Limited, width,
                                height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::I400ToARGBMatrix(y_plane.data(), width, argb_tmp.data(),
                                   width * 4, &libyuv::kYuvH709Constants, width,
                                   height);
          libyuv::ARGBToRGB24(argb_tmp.data(), width * 4, bgr.data(), width * 3,
                              width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("I400 -> BGR (BT.709)", ext_ms, naive_ms);
  }

  // J400 -> BGR (Full Gray)
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::J400ToBGR(y_plane.data(), width, bgr.data(), width * 3,
                                width, height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::J400ToARGB(y_plane.data(), width, argb_tmp.data(), width * 4,
                             width, height);
          libyuv::ARGBToRGB24(argb_tmp.data(), width * 4, bgr.data(), width * 3,
                              width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("J400 -> BGR (Full Gray)", ext_ms, naive_ms);
  }

  // NV12 -> BGR (BT.709 Limited, Tier 1 upstream direct)
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::NV12ToBGR(
              y_plane.data(), width, uv_plane.data(), half_w * 2, bgr.data(),
              width * 3, libyuv_ext::ColorSpace::kBT709Limited, width, height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::NV12ToARGBMatrix(y_plane.data(), width, uv_plane.data(),
                                   half_w * 2, argb_tmp.data(), width * 4,
                                   &libyuv::kYuvH709Constants, width, height);
          libyuv::ARGBToRGB24(argb_tmp.data(), width * 4, bgr.data(), width * 3,
                              width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("NV12 -> BGR (BT.709)", ext_ms, naive_ms);
  }

  // BGR -> NV12 (BT.709 Limited)
  {
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::BGRToNV12(
              bgr.data(), width * 3, y_plane.data(), width, uv_plane.data(),
              half_w * 2, libyuv_ext::ColorSpace::kBT709Limited, width, height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::RGB24ToARGB(bgr.data(), width * 3, argb_tmp.data(), width * 4,
                              width, height);
          libyuv::ARGBToNV12Matrix(argb_tmp.data(), width * 4, y_plane.data(),
                                   width, uv_plane.data(), half_w * 2,
                                   &libyuv::kArgbH709Constants, width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("BGR -> NV12 (BT.709)", ext_ms, naive_ms);
  }

  // BGR -> YUY2 (BT.709 Limited)
  {
    std::vector<uint8_t> u_422(static_cast<size_t>(half_w) * height, 128);
    std::vector<uint8_t> v_422(static_cast<size_t>(half_w) * height, 128);
    const double ext_ms = MeasureMsPerFrame(
        [&]() {
          libyuv_ext::BGRToYUY2(bgr.data(), width * 3, yuy2.data(), width * 2,
                                libyuv_ext::ColorSpace::kBT709Limited, width,
                                height);
        },
        warmup_iters, bench_iters);
    const double naive_ms = MeasureMsPerFrame(
        [&]() {
          libyuv::RGB24ToARGB(bgr.data(), width * 3, argb_tmp.data(), width * 4,
                              width, height);
          libyuv::ARGBToI422Matrix(argb_tmp.data(), width * 4, y_plane.data(),
                                   width, u_422.data(), half_w, v_422.data(),
                                   half_w, &libyuv::kArgbH709Constants, width,
                                   height);
          libyuv::I422ToYUY2(y_plane.data(), width, u_422.data(), half_w,
                             v_422.data(), half_w, yuy2.data(), width * 2,
                             width, height);
        },
        warmup_iters, bench_iters);
    PrintRow("BGR -> YUY2 (BT.709)", ext_ms, naive_ms);
  }

  return 0;
}
