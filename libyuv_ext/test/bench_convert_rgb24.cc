#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <vector>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from.h"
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

  std::vector<uint8_t> src_422(static_cast<size_t>(width) * 2u * height, 0x80u);
  std::vector<uint8_t> src_y(static_cast<size_t>(width) * height, 0x70u);
  std::vector<uint8_t> src_rgb24(static_cast<size_t>(width) * 3u * height,
                                 0x55u);
  std::vector<uint8_t> dst_rgb24(static_cast<size_t>(width) * 3u * height);
  std::vector<uint8_t> dst_y(static_cast<size_t>(width) * height);
  std::vector<uint8_t> dst_u(static_cast<size_t>(width / 2) * (height / 2));
  std::vector<uint8_t> dst_v(static_cast<size_t>(width / 2) * (height / 2));
  std::vector<uint8_t> dst_u_422(static_cast<size_t>(width / 2) * height);
  std::vector<uint8_t> dst_v_422(static_cast<size_t>(width / 2) * height);
  std::vector<uint8_t> dst_uv(static_cast<size_t>(width) * (height / 2));
  std::vector<uint8_t> dst_422(static_cast<size_t>(width) * 2u * height);
  std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u * height);

  libyuv::MaskCpuFlags(-1);
  printf("1080p RGB24 Extension Benchmark (%d iters, full SIMD auto-detect)\n",
         iters);
  printf("%-36s | %10s | %10s | %7s\n", "Conversion", "libyuv_ext", "Upstream",
         "Speedup");
  printf("-------------------------------------+------------+------------+--------\n");

  auto report = [&](const char* name, double t_ext, double t_ref) {
    printf("%-36s | %7.3f ms | %7.3f ms | %6.2fx\n", name, t_ext, t_ref,
           t_ref / t_ext);
  };

  report("YUY2 -> RGB24 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::YUY2ToRGB24Matrix(
                         src_422.data(), width * 2, dst_rgb24.data(), width * 3,
                         &libyuv::kYuvH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::YUY2ToARGBMatrix(src_422.data(), width * 2, tmp_argb.data(),
                                    width * 4, &libyuv::kYuvH709Constants,
                                    width, height);
           libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, dst_rgb24.data(),
                               width * 3, width, height);
         }));

  report("UYVY -> RGB24 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::UYVYToRGB24Matrix(
                         src_422.data(), width * 2, dst_rgb24.data(), width * 3,
                         &libyuv::kYuvH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::UYVYToARGBMatrix(src_422.data(), width * 2, tmp_argb.data(),
                                    width * 4, &libyuv::kYuvH709Constants,
                                    width, height);
           libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, dst_rgb24.data(),
                               width * 3, width, height);
         }));

  report("I400 -> RGB24 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::I400ToRGB24Matrix(
                         src_y.data(), width, dst_rgb24.data(), width * 3,
                         &libyuv::kYuvH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::I400ToARGBMatrix(src_y.data(), width, tmp_argb.data(),
                                    width * 4, &libyuv::kYuvH709Constants,
                                    width, height);
           libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, dst_rgb24.data(),
                               width * 3, width, height);
         }));

  report("J400 -> RGB24 (Full)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::J400ToRGB24(src_y.data(), width,
                                             dst_rgb24.data(), width * 3, width,
                                             height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::J400ToARGB(src_y.data(), width, tmp_argb.data(), width * 4,
                              width, height);
           libyuv::ARGBToRGB24(tmp_argb.data(), width * 4, dst_rgb24.data(),
                               width * 3, width, height);
         }));

  report("RGB24 -> I420 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToI420Matrix(
                         src_rgb24.data(), width * 3, dst_y.data(), width,
                         dst_u.data(), width / 2, dst_v.data(), width / 2,
                         &libyuv::kArgbH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb24.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToI420Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_u.data(), width / 2,
                                    dst_v.data(), width / 2,
                                    &libyuv::kArgbH709Constants, width, height);
         }));

  report("RGB24 -> NV21 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV21Matrix(
                         src_rgb24.data(), width * 3, dst_y.data(), width,
                         dst_uv.data(), width, &libyuv::kArgbH709Constants,
                         width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb24.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToNV21Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), width,
                                    &libyuv::kArgbH709Constants, width, height);
         }));

  report("RGB24 -> YUY2 (BT.709, L1 2-step)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToYUY2Matrix(
                         src_rgb24.data(), width * 3, dst_422.data(), width * 2,
                         &libyuv::kArgbH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb24.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToI422Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_u_422.data(), width / 2,
                                    dst_v_422.data(), width / 2,
                                    &libyuv::kArgbH709Constants, width, height);
           libyuv::I422ToYUY2(dst_y.data(), width, dst_u_422.data(), width / 2,
                              dst_v_422.data(), width / 2, dst_422.data(),
                              width * 2, width, height);
         }));

  report("RGB24 -> UYVY (BT.709, L1 2-step)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToUYVYMatrix(
                         src_rgb24.data(), width * 3, dst_422.data(), width * 2,
                         &libyuv::kArgbH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb24.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToI422Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_u_422.data(), width / 2,
                                    dst_v_422.data(), width / 2,
                                    &libyuv::kArgbH709Constants, width, height);
           libyuv::I422ToUYVY(dst_y.data(), width, dst_u_422.data(), width / 2,
                              dst_v_422.data(), width / 2, dst_422.data(),
                              width * 2, width, height);
         }));

  report("RGB24 -> I400 (BT.709)",
         MeasureMs(iters,
                   [&] {
                     libyuv_ext::RGB24ToI400Matrix(
                         src_rgb24.data(), width * 3, dst_y.data(), width,
                         &libyuv::kArgbH709Constants, width, height);
                   }),
         MeasureMs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb24.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToI400(tmp_argb.data(), width * 4, dst_y.data(), width,
                              width, height);
         }));

  return 0;
}
