#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <chrono>
#include <cstring>
#include <string>
#include <vector>

#if defined(__QNX__)
#include <sys/neutrino.h>
#include <sys/syspage.h>
#endif

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv_ext/libyuv_ext.h"
#include "test_isa_tiers.h"

namespace {

using libyuv_ext_test::ApplyIsaTier;
using libyuv_ext_test::DetectAvailableIsaTiers;
using libyuv_ext_test::IsaDiscoveryResult;
using libyuv_ext_test::IsaTier;

struct Resolution {
  int width;
  int height;
  const char* label;
};

struct AlignedBuf {
  std::vector<uint8_t> raw;
  uint8_t* ptr = nullptr;

  AlignedBuf(size_t bytes, uint8_t fill) : raw(bytes + 64u, fill) {
    const uintptr_t addr = reinterpret_cast<uintptr_t>(raw.data());
    ptr = reinterpret_cast<uint8_t*>((addr + 63u) & ~static_cast<uintptr_t>(63u));
  }
  uint8_t* data() { return ptr; }
};

template <typename Fn>
double MeasureUs(int iters, Fn&& fn) {
  const int warmup = iters >= 20 ? 10 : 3;
  for (int i = 0; i < warmup; ++i) {
    fn();
  }
#if defined(__QNX__)
  // QNX 7.0 std::chrono::steady_clock ticks at ClockPeriod (~1 ms), causing
  // microsecond-scale small-frame benchmarks to quantize to 0.00 us. Use
  // hardware ClockCycles() for sub-microsecond timing on QNX 7.0 / 7.1.
  const uint64_t cps = SYSPAGE_ENTRY(qtime)->cycles_per_sec;
  const uint64_t t0 = ClockCycles();
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  const uint64_t t1 = ClockCycles();
  return (static_cast<double>(t1 - t0) * 1e6 / static_cast<double>(cps)) /
         static_cast<double>(iters);
#else
  const auto t0 = std::chrono::steady_clock::now();
  for (int i = 0; i < iters; ++i) {
    fn();
  }
  const auto t1 = std::chrono::steady_clock::now();
  return std::chrono::duration<double, std::micro>(t1 - t0).count() / iters;
#endif
}

int ScaleIters(int base_iters, int width, int height, bool exact_iters) {
  if (exact_iters) {
    return base_iters > 0 ? base_iters : 1;
  }
  const double ref_px = 1920.0 * 1080.0;
  const double cur_px = static_cast<double>(width) * static_cast<double>(height);
  const double scaled = static_cast<double>(base_iters) * (ref_px / cur_px);
  int out = static_cast<int>(scaled + 0.5);
  if (out < base_iters) {
    out = base_iters;
  }
  if (out > 20000) {
    out = 20000;
  }
  return out;
}

void RunResolutionSuite(const Resolution& res,
                        const char* tier_name,
                        int iters) {
  const int width = res.width;
  const int height = res.height;
  const int half_w = (width + 1) >> 1;
  const int half_h = (height + 1) >> 1;
  const int stride_422 = half_w * 4;

  AlignedBuf src_rgb(static_cast<size_t>(width) * 3u * height, 0x55u);
  AlignedBuf src_uyvy(static_cast<size_t>(stride_422) * height, 0x80u);
  AlignedBuf src_yuy2(static_cast<size_t>(stride_422) * height, 0x80u);
  AlignedBuf src_y(static_cast<size_t>(width) * height, 0x70u);
  AlignedBuf dst_y(static_cast<size_t>(width) * height, 0u);
  AlignedBuf dst_u(static_cast<size_t>(half_w) * half_h, 0u);
  AlignedBuf dst_v(static_cast<size_t>(half_w) * half_h, 0u);
  AlignedBuf dst_uv(static_cast<size_t>(half_w) * 2u * half_h, 0u);
  AlignedBuf tmp_argb(static_cast<size_t>(width) * 4u * height, 0u);

  printf("\n=== NV12/I400 Bench | %dx%d (%s) | ISA: %s | %d iters ===\n", width,
         height, res.label, tier_name, iters);
  printf("%-34s | %11s | %11s | %7s\n", "Conversion", "libyuv_ext", "Baseline",
         "Speedup");
  printf("-----------------------------------+-------------+-------------+--------\n");

  auto report = [&](const char* name, double t_ext, double t_ref) {
    printf("%-34s | %8.2f us | %8.2f us | %6.2fx\n", name, t_ext, t_ref,
           t_ref / t_ext);
  };

  report("RGB24 -> NV12 (BT.709)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV12Matrix(
                         src_rgb.data(), width * 3, dst_y.data(), width,
                         dst_uv.data(), half_w * 2, &libyuv::kArgbH709Constants,
                         width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::RGB24ToARGB(src_rgb.data(), width * 3, tmp_argb.data(),
                               width * 4, width, height);
           libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), half_w * 2,
                                    &libyuv::kArgbH709Constants, width, height);
         }));

  report("RGB24 -> NV12 (BT.601 vs upst)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV12(src_rgb.data(), width * 3,
                                             dst_y.data(), width, dst_uv.data(),
                                             half_w * 2, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::RGB24ToNV12(src_rgb.data(), width * 3, dst_y.data(), width,
                               dst_uv.data(), half_w * 2, width, height);
         }));

  report("RAW -> NV12 (BT.709, kAbgr)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::RGB24ToNV12Matrix(
                         src_rgb.data(), width * 3, dst_y.data(), width,
                         dst_uv.data(), half_w * 2, &libyuv::kAbgrH709Constants,
                         width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::RAWToARGB(src_rgb.data(), width * 3, tmp_argb.data(),
                             width * 4, width, height);
           libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), half_w * 2,
                                    &libyuv::kArgbH709Constants, width, height);
         }));

  report("UYVY -> NV12 (fused vs upst)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::UYVYToNV12(src_uyvy.data(), stride_422,
                                            dst_y.data(), width, dst_uv.data(),
                                            half_w * 2, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::UYVYToNV12(src_uyvy.data(), stride_422, dst_y.data(), width,
                              dst_uv.data(), half_w * 2, width, height);
         }));

  report("YUY2 -> NV12 (fused vs upst)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::YUY2ToNV12(src_yuy2.data(), stride_422,
                                            dst_y.data(), width, dst_uv.data(),
                                            half_w * 2, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::YUY2ToNV12(src_yuy2.data(), stride_422, dst_y.data(), width,
                              dst_uv.data(), half_w * 2, width, height);
         }));

  report("I400/J400 -> NV12",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::I400ToNV12(src_y.data(), width, dst_y.data(),
                                            width, dst_uv.data(), half_w * 2,
                                            width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::J400ToARGB(src_y.data(), width, tmp_argb.data(), width * 4,
                              width, height);
           libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, dst_y.data(),
                                    width, dst_uv.data(), half_w * 2,
                                    &libyuv::kArgbJPEGConstants, width, height);
         }));

  report("UYVY -> I400 (vs UYVYToI420)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::UYVYToI400(src_uyvy.data(), stride_422,
                                            dst_y.data(), width, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::UYVYToI420(src_uyvy.data(), stride_422, dst_y.data(), width,
                              dst_u.data(), half_w, dst_v.data(), half_w, width,
                              height);
         }));

  report("YUY2 -> I400 (vs YUY2ToI420)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::YUY2ToI400(src_yuy2.data(), stride_422,
                                            dst_y.data(), width, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::YUY2ToI420(src_yuy2.data(), stride_422, dst_y.data(), width,
                              dst_u.data(), half_w, dst_v.data(), half_w, width,
                              height);
         }));

  report("I400 -> J400 (BT.601 lim->full)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::I400ToJ400(src_y.data(), width, dst_y.data(),
                                            width, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::I400ToARGB(src_y.data(), width, tmp_argb.data(), width * 4,
                              width, height);
           libyuv::ARGBToJ400(tmp_argb.data(), width * 4, dst_y.data(), width,
                              width, height);
         }));

  report("UYVY -> J400 (BT.601 lim->full)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::UYVYToJ400(src_uyvy.data(), stride_422,
                                            dst_y.data(), width, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::UYVYToARGB(src_uyvy.data(), stride_422, tmp_argb.data(),
                              width * 4, width, height);
           libyuv::ARGBToJ400(tmp_argb.data(), width * 4, dst_y.data(), width,
                              width, height);
         }));

  report("YUY2 -> J400 (BT.601 lim->full)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::YUY2ToJ400(src_yuy2.data(), stride_422,
                                            dst_y.data(), width, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::YUY2ToARGB(src_yuy2.data(), stride_422, tmp_argb.data(),
                              width * 4, width, height);
           libyuv::ARGBToJ400(tmp_argb.data(), width * 4, dst_y.data(), width,
                              width, height);
         }));

  report("J400 -> I400 (BT.601 full->lim)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::J400ToI400(src_y.data(), width, dst_y.data(),
                                            width, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::J400ToARGB(src_y.data(), width, tmp_argb.data(), width * 4,
                              width, height);
           libyuv::ARGBToI400(tmp_argb.data(), width * 4, dst_y.data(), width,
                              width, height);
         }));

  report("UYVY -> I400Matrix (full->lim)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::UYVYToI400Matrix(
                         src_uyvy.data(), stride_422, dst_y.data(), width,
                         &libyuv::kArgbI601Constants, width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::UYVYToARGB(src_uyvy.data(), stride_422, tmp_argb.data(),
                              width * 4, width, height);
           libyuv::ARGBToI400(tmp_argb.data(), width * 4, dst_y.data(), width,
                              width, height);
         }));

  report("J400 -> NV12 (BT.601 full->lim)",
         MeasureUs(iters,
                   [&] {
                     libyuv_ext::J400ToNV12(src_y.data(), width, dst_y.data(),
                                            width, dst_uv.data(), half_w * 2,
                                            width, height);
                   }),
         MeasureUs(iters, [&] {
           libyuv::J400ToARGB(src_y.data(), width, tmp_argb.data(), width * 4,
                              width, height);
           libyuv::ARGBToNV12(tmp_argb.data(), width * 4, dst_y.data(), width,
                              dst_uv.data(), half_w * 2, width, height);
         }));
}

void PrintUsage(const char* prog) {
  printf(
      "Usage: %s [iters] [--iters N] [--width W --height H | --res WxH]\n"
      "          [--tier auto|all|<ISA_NAME>] [--exact-iters]\n",
      prog);
}

}  // namespace

int main(int argc, char** argv) {
  int base_iters = 100;
  int custom_w = 0;
  int custom_h = 0;
  bool exact_iters = false;
  std::string tier_arg = "auto";

  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--help") == 0 ||
        std::strcmp(argv[i], "-h") == 0) {
      PrintUsage(argv[0]);
      return 0;
    } else if (std::strcmp(argv[i], "--iters") == 0 && i + 1 < argc) {
      base_iters = atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--width") == 0 && i + 1 < argc) {
      custom_w = atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--height") == 0 && i + 1 < argc) {
      custom_h = atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--res") == 0 && i + 1 < argc) {
      if (sscanf(argv[++i], "%dx%d", &custom_w, &custom_h) != 2) {
        fprintf(stderr, "Invalid --res format (expected WxH)\n");
        return 1;
      }
    } else if (std::strcmp(argv[i], "--tier") == 0 && i + 1 < argc) {
      tier_arg = argv[++i];
    } else if (std::strcmp(argv[i], "--all-tiers") == 0) {
      tier_arg = "all";
    } else if (std::strcmp(argv[i], "--exact-iters") == 0) {
      exact_iters = true;
    } else if (argv[i][0] != '-') {
      base_iters = atoi(argv[i]);
    } else {
      fprintf(stderr, "Unknown option: %s\n", argv[i]);
      PrintUsage(argv[0]);
      return 1;
    }
  }

  std::vector<Resolution> resolutions;
  if (custom_w > 0 && custom_h > 0) {
    resolutions.push_back({custom_w, custom_h, "custom"});
  } else {
    resolutions = {
        {80, 40, "DMS eye ROI"},
        {96, 48, "DMS gaze/eye ROI"},
        {112, 112, "DMS face attr ROI"},
        {128, 128, "DMS/OMS top-1 ROI"},
        {192, 96, "DMS mouth/drink ROI"},
        {192, 192, "OMS hand/kpt ROI"},
        {225, 150, "DMS lip odd-width ROI"},
        {256, 160, "DMS/OMS classic det"},
        {416, 288, "OMS lost-item det"},
        {512, 320, "OMS HOI/hand det"},
        {512, 416, "OMS/DMS #1 det"},
        {640, 544, "OMS large det"},
        {1280, 720, "720p HD"},
        {1920, 1080, "1080p FHD"},
        {2592, 1800, "5MP non-64B-aligned"},
    };
  }

  const IsaDiscoveryResult isa_info =
      DetectAvailableIsaTiers(/*include_vbmi_only=*/false);

  std::vector<IsaTier> selected_tiers;
  if (tier_arg == "auto") {
    selected_tiers.push_back(isa_info.tested.back());
  } else if (tier_arg == "all") {
    for (const auto& t : isa_info.tested) {
      if (t.required_flag != 0 || isa_info.tested.size() == 1) {
        selected_tiers.push_back(t);
      }
    }
  } else {
    for (const auto& t : isa_info.tested) {
      if (tier_arg == t.name) {
        selected_tiers.push_back(t);
        break;
      }
    }
    if (selected_tiers.empty()) {
      fprintf(stderr, "Requested ISA tier '%s' not available on this host.\n",
              tier_arg.c_str());
      return 1;
    }
  }

  for (const auto& tier : selected_tiers) {
    ApplyIsaTier(tier);
    for (const auto& res : resolutions) {
      const int iters =
          ScaleIters(base_iters, res.width, res.height, exact_iters);
      RunResolutionSuite(res, tier.name, iters);
    }
  }

  return 0;
}
