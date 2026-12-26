#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <vector>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv_ext/libyuv_ext.h"

namespace {

template <typename Fn>
double MeasureMs(int iters, Fn&& fn) {
  for (int i = 0; i < 5; ++i) {
    fn();
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
}

}  // namespace

int main(int argc, char** argv) {
  const int iters = argc > 1 ? atoi(argv[1]) : 100;
  const int width = 1920;
  const int height = 1080;

  std::vector<uint8_t> src_rgb(static_cast<size_t>(width) * 3u * height, 0x55u);
  std::vector<uint8_t> src_uyvy(static_cast<size_t>(width) * 2u * height,
                                0x80u);
  std::vector<uint8_t> src_yuy2(static_cast<size_t>(width) * 2u * height,
                                0x80u);
  std::vector<uint8_t> src_y(static_cast<size_t>(width) * height, 0x70u);
  std::vector<uint8_t> dst_y(static_cast<size_t>(width) * height);
  std::vector<uint8_t> dst_u(static_cast<size_t>(width / 2) * (height / 2));
  std::vector<uint8_t> dst_v(static_cast<size_t>(width / 2) * (height / 2));
  std::vector<uint8_t> dst_uv(static_cast<size_t>(width) * (height / 2));
  std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u * height);

  libyuv::MaskCpuFlags(-1);
  printf("1080p NV12/I400 Extension Benchmark (%d iters, full SIMD auto-detect)\n",
         iters);
  printf("%-34s | %10s | %10s | %7s\n", "Conversion", "libyuv_ext", "Baseline",
         "Speedup");
  printf("-----------------------------------+------------+------------+--------\n");

  auto report = [&](const char* name, double t_ext, double t_ref) {
    printf("%-34s | %7.3f ms | %7.3f ms | %6.2fx\n", name, t_ext, t_ref,
           t_ref / t_ext);
  };

  report("RGB24 -> NV12 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV12Matrix(
                         src_rgb.data(), width * 3, dst_y.data(), width,
                         dst_uv.data(), width, &libyuv::kArgbH709Constants,
                         width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), width,
                                    &libyuv::kArgbH709Constants, width, height);
         }));

  report("RGB24 -> NV12 (BT.601 vs upst)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV12(src_rgb.data(), width * 3,
                                             dst_y.data(), width, dst_uv.data(),
                                             width, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToNV12(src_rgb.data(), width * 3, dst_y.data(), width,
                               dst_uv.data(), width, width, height);
         }));

  report("RAW -> NV12 (BT.709, kAbgr)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV12Matrix(
                         src_rgb.data(), width * 3, dst_y.data(), width,
                         dst_uv.data(), width, &libyuv::kAbgrH709Constants,
                         width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RAWToARGB(src_rgb.data(), width * 3, tmp_argb.data(),
                             width * 4, width, height);
           libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), width,
                                    &libyuv::kArgbH709Constants, width, height);
         }));

  report("UYVY -> NV12 (fused vs upst)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::UYVYToNV12(src_uyvy.data(), width * 2,
                                            dst_y.data(), width, dst_uv.data(),
                                            width, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::UYVYToNV12(src_uyvy.data(), width * 2, dst_y.data(), width,
                              dst_uv.data(), width, width, height);
         }));

  report("I400/J400 -> NV12",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::I400ToNV12(src_y.data(), width, dst_y.data(),
                                            width, dst_uv.data(), width, width,
                                            height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::J400ToARGB(src_y.data(), width, tmp_argb.data(), width * 4,
                              width, height);
           libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), width,
                                    &libyuv::kArgbJPEGConstants, width, height);
         }));

  report("UYVY -> I400 (vs UYVYToI420)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::UYVYToI400(src_uyvy.data(), width * 2,
                                            dst_y.data(), width, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::UYVYToI420(src_uyvy.data(), width * 2, dst_y.data(), width,
                              dst_u.data(), width / 2, dst_v.data(), width / 2,
                              width, height);
         }));

  report("YUY2 -> I400 (vs YUY2ToI420)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::YUY2ToI400(src_yuy2.data(), width * 2,
                                            dst_y.data(), width, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::YUY2ToI420(src_yuy2.data(), width * 2, dst_y.data(), width,
                              dst_u.data(), width / 2, dst_v.data(), width / 2,
                              width, height);
         }));

  return 0;
}
