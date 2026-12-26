#include <limits.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <cstring>
#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#endif

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/cpu_id.h"
#include "libyuv/planar_functions.h"
#include "libyuv_ext/libyuv_ext.h"

extern "C" int VerifyC11AbiSmokeTest(void);

namespace {

constexpr uint8_t kGuardByte = 0xA5u;
constexpr int kGuardPad = 32;

struct ArgbMatrixEntry {
  const char* name;
  const struct libyuv::ArgbConstants* constants;
};

struct IsaTier {
  const char* name;
  int mask;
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
  if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) &&
      libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL)) {
    const int kAvx512BwVl = kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2 |
                            libyuv::kCpuHasAVX512BW | libyuv::kCpuHasAVX512VL;
    tiers.push_back({"AVX512BW", kAvx512BwVl});
    if (libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI) &&
        libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI)) {
      tiers.push_back({"AVX512VNNIVBMI", kAvx512BwVl |
                                             libyuv::kCpuHasAVX512VBMI |
                                             libyuv::kCpuHasAVX512VNNI});
    }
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
  if (libyuv::TestCpuFlag(libyuv::kCpuHasSME)) {
    tiers.push_back({"SME", kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasSVE |
                                libyuv::kCpuHasSVE2 | libyuv::kCpuHasSME});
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

bool TestNv12Case(const std::vector<IsaTier>& tiers,
                  int width,
                  int height_param,
                  int pad) {
  const int abs_h = height_param < 0 ? -height_param : height_param;
  const int half_w = (width + 1) >> 1;
  const int half_h = (abs_h + 1) >> 1;
  const int uyvy_row_bytes = half_w * 4;

  GuardedPlane src_uyvy(uyvy_row_bytes, abs_h, pad);
  GuardedPlane src_y(width, abs_h, pad);
  GuardedPlane src_rgb(width * 3, abs_h, pad);
  src_uyvy.FillDeterministic(0xA001u + static_cast<uint32_t>(width * 3));
  src_y.FillDeterministic(0xB002u + static_cast<uint32_t>(width * 5));
  src_rgb.FillDeterministic(0xC003u + static_cast<uint32_t>(width * 7));

  // 1. UYVYToNV12 vs upstream libyuv::UYVYToNV12
  {
    libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::UYVYToNV12(src_uyvy.data(), src_uyvy.stride, ref_y.data(),
                           ref_y.stride, ref_uv.data(), ref_uv.stride, width,
                           height_param) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      libyuv::MaskCpuFlags(tier.mask);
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

  // 2. I400ToNV12 & J400ToJNV12 (including dst_y == nullptr skip-Y mode)
  {
    libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::I400ToNV21(src_y.data(), src_y.stride, ref_y.data(),
                           ref_y.stride, ref_uv.data(), ref_uv.stride, width,
                           height_param) != 0) {
      return false;
    }
    libyuv::MaskCpuFlags(-1);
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

  // 3. RGB24ToNV12Matrix across all 12 ArgbConstants (kArgb* for RGB24 and
  // kAbgr* for RAW, matching upstream ARGBToNV12Matrix).
  std::vector<uint8_t> tmp_argb(static_cast<size_t>(width) * 4u *
                                static_cast<size_t>(abs_h));
  libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
  if (libyuv::RGB24ToARGB(src_rgb.data(), src_rgb.stride, tmp_argb.data(),
                          width * 4, width, height_param) != 0) {
    return false;
  }

  for (const auto& m : kAllArgbMatrices) {
    libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
    GuardedPlane ref_y(width, abs_h, pad);
    GuardedPlane ref_uv(half_w * 2, half_h, pad);
    if (libyuv::ARGBToNV12Matrix(tmp_argb.data(), width * 4, ref_y.data(),
                                 ref_y.stride, ref_uv.data(), ref_uv.stride,
                                 m.constants, width, abs_h) != 0) {
      return false;
    }
    for (const auto& tier : tiers) {
      libyuv::MaskCpuFlags(tier.mask);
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
    libyuv::MaskCpuFlags(libyuv::kCpuInitialized);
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
    libyuv::MaskCpuFlags(-1);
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
  if (libyuv_ext::UYVYToNV12(nullptr, 16, buf, 8, buf, 8, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::RGB24ToNV12Matrix(buf, 24, buf, 8, buf, 8, nullptr, 8, 2) !=
      -1) {
    return false;
  }
  if (libyuv_ext::RGB24ToNV12Matrix(buf, 24, buf, 8, buf, 8,
                                    &libyuv::kBgraI601Constants, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::I400ToNV12(nullptr, 8, buf, 8, buf, 8, 8, 2) != -1) {
    return false;
  }
  if (libyuv_ext::I400ToNV12(buf, 8, buf, 8, buf, 8, 8, INT_MIN) != -1) {
    return false;
  }
  return true;
}

#if defined(__linux__)
class HardwareGuardedBuf {
 public:
  explicit HardwareGuardedBuf(size_t max_bytes) {
    page_size_ = static_cast<size_t>(sysconf(_SC_PAGESIZE));
    data_pages_ = (max_bytes + page_size_ - 1u) / page_size_;
    if (data_pages_ == 0) {
      data_pages_ = 1;
    }
    total_size_ = (data_pages_ + 2u) * page_size_;
    void* p = mmap(nullptr, total_size_, PROT_READ | PROT_WRITE,
                   MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) {
      abort();
    }
    base_ = static_cast<uint8_t*>(p);
    if (mprotect(base_, page_size_, PROT_NONE) != 0 ||
        mprotect(base_ + (data_pages_ + 1u) * page_size_, page_size_,
                 PROT_NONE) != 0) {
      abort();
    }
  }

  ~HardwareGuardedBuf() { munmap(base_, total_size_); }

  uint8_t* EndAligned(size_t bytes) {
    return base_ + (data_pages_ + 1u) * page_size_ - bytes;
  }

 private:
  uint8_t* base_ = nullptr;
  size_t page_size_ = 0;
  size_t data_pages_ = 0;
  size_t total_size_ = 0;
};

bool TestHardwareGuardPages(const std::vector<IsaTier>& tiers) {
  HardwareGuardedBuf src_buf(130u * 3u * 3u);
  HardwareGuardedBuf dst_y_buf(130u * 3u);
  HardwareGuardedBuf dst_uv_buf(130u * 3u);

  for (const auto& tier : tiers) {
    libyuv::MaskCpuFlags(tier.mask);
    for (int w = 1; w <= 130; ++w) {
      const int half_w = (w + 1) >> 1;
      for (int h = 1; h <= 2; ++h) {
        const int half_h = (h + 1) >> 1;
        const size_t uyvy_bytes = static_cast<size_t>(half_w * 4) * h;
        const size_t rgb_bytes = static_cast<size_t>(w * 3) * h;
        const size_t y_bytes = static_cast<size_t>(w) * h;
        const size_t uv_bytes = static_cast<size_t>(half_w * 2) * half_h;

        uint8_t* suyvy = src_buf.EndAligned(uyvy_bytes);
        uint8_t* dy = dst_y_buf.EndAligned(y_bytes);
        uint8_t* duv = dst_uv_buf.EndAligned(uv_bytes);
        std::memset(suyvy, 0x84u, uyvy_bytes);
        if (libyuv_ext::UYVYToNV12(suyvy, half_w * 4, dy, w, duv, half_w * 2, w,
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
#endif  // defined(__linux__)

}  // namespace

int main() {
  const std::vector<IsaTier> tiers = DetectAvailableIsaTiers();
  printf("Testing NV12 extensions across %zu ISA tiers:", tiers.size());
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
#if defined(__linux__)
  if (!TestHardwareGuardPages(tiers)) {
    fprintf(stderr, "FAIL: hardware guard-page boundary checks failed\n");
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
      {32, 4, 0},  {33, 5, 15},  {63, 3, 9},  {64, 4, 0},   {65, 5, 17},
      {129, 3, 7}, {65, -5, 11}, {16, -4, 0}, {2050, 4, 6},
  };

  for (const auto& tc : kCases) {
    if (!TestNv12Case(tiers, tc.width, tc.height, tc.pad)) {
      return 1;
    }
  }

  printf("PASS: all NV12 multi-ISA bit-exact tests passed.\n");
  return 0;
}
