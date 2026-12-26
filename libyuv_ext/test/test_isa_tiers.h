#ifndef LIBYUV_EXT_TEST_TEST_ISA_TIERS_H_
#define LIBYUV_EXT_TEST_TEST_ISA_TIERS_H_

#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

#include <vector>

#if defined(__linux__)
#include <sys/mman.h>
#include <unistd.h>
#if defined(__arm__)
#include <sys/auxv.h>
#endif
#endif

#include "libyuv/cpu_id.h"
#include "libyuv/cpu_support.h"

#if defined(__wasm__) && !defined(__cpp_exceptions)
// Some distro wasm32-wasi libc++abi packages (e.g. Ubuntu llvm-18) disable EH
// while libc++.a's operator new still references __cxa_allocate_exception /
// __cxa_throw on OOM. Weak aborting stubs keep -fno-exceptions test binaries
// linkable without overriding real EH runtimes (Emscripten / wasi-sdk).
extern "C" __attribute__((weak)) void* __cxa_allocate_exception(size_t) {
  abort();
}
extern "C" __attribute__((weak)) void __cxa_throw(void*,
                                                  void*,
                                                  void (*)(void*)) {
  abort();
}
#endif

namespace libyuv_ext_test {

// Mirrors the exact compile-time enable rules in src/kernels.h (using only
// public libyuv/cpu_support.h and CMake feature definitions so tests never
// depend on internal headers).
#if !defined(LIBYUV_DISABLE_NEON) && !defined(_MSC_VER) &&                   \
    (defined(__aarch64__) || defined(__ARM_NEON__) || defined(__ARM_NEON) || \
     defined(LYE_HAS_ARM32_NEON_KERNELS))
#define LYE_TEST_ENABLE_NEON 1
#endif

#if defined(LYE_TEST_ENABLE_NEON) && defined(LYE_HAS_NEON_DOTPROD_KERNELS) && \
    defined(__aarch64__)
#define LYE_TEST_ENABLE_NEON_DOTPROD 1
#endif

#if defined(LYE_TEST_ENABLE_NEON) && defined(LYE_HAS_NEON_I8MM_KERNELS) && \
    defined(__aarch64__)
#define LYE_TEST_ENABLE_NEON_I8MM 1
#endif

#if defined(LYE_HAS_SVE2_KERNELS) && !defined(LIBYUV_DISABLE_SVE) && \
    !defined(_MSC_VER) && defined(__aarch64__)
#define LYE_TEST_ENABLE_SVE2 1
#endif

#if defined(LYE_HAS_SME_KERNELS) && !defined(LIBYUV_DISABLE_SME) && \
    !defined(_MSC_VER) && defined(__aarch64__)
#define LYE_TEST_ENABLE_SME 1
#endif

#if !defined(LIBYUV_DISABLE_X86) &&                                 \
    (defined(__x86_64__) || defined(__i386__) || defined(_M_X64) || \
     defined(_M_IX86))
#define LYE_TEST_ENABLE_X86 1
#if (defined(_MSC_VER) && !defined(__clang__)) || defined(LIBYUV_ENABLE_ROWWIN)
#define LYE_TEST_USE_ROWWIN 1
#endif
#endif

#if defined(LYE_TEST_ENABLE_X86) && defined(LYE_HAS_AVXVNNI_KERNELS) && \
    !defined(LYE_TEST_USE_ROWWIN)
#define LYE_TEST_ENABLE_AVXVNNI 1
#endif

#if defined(LYE_TEST_ENABLE_X86) && defined(__x86_64__) && \
    !defined(LYE_TEST_USE_ROWWIN)
#define LYE_TEST_ENABLE_AVX512 1
#endif

#if defined(LYE_HAS_RVV_KERNELS) && !defined(LIBYUV_DISABLE_RVV) && \
    defined(__riscv) && (__riscv_xlen == 64)
#define LYE_TEST_ENABLE_RVV 1
#endif

#if defined(LYE_HAS_LSX_KERNELS) && !defined(LIBYUV_DISABLE_LSX) && \
    defined(__loongarch_lp64)
#define LYE_TEST_ENABLE_LSX 1
#endif

#if defined(LYE_HAS_LASX_KERNELS) && !defined(LIBYUV_DISABLE_LASX) && \
    defined(__loongarch_lp64)
#define LYE_TEST_ENABLE_LASX 1
#endif

#if defined(LYE_HAS_WASMSIMD_KERNELS) && !defined(LIBYUV_DISABLE_WASMSIMD) && \
    defined(__wasm_simd128__)
#define LYE_TEST_ENABLE_WASMSIMD 1
#endif

struct IsaTier {
  const char* name;
  int flags;
  int required_flag;
  bool use_set_cpu_flags;
};

struct IsaDiscoveryResult {
  std::vector<IsaTier> tested;
  std::vector<const char*> skipped_not_compiled;
  bool arm32_neon_via_auxv = false;
};

inline void ApplyIsaTier(const IsaTier& tier) {
  if (tier.use_set_cpu_flags) {
    libyuv::SetCpuFlags(tier.flags);
  } else {
    libyuv::MaskCpuFlags(tier.flags);
  }
  if (tier.required_flag != 0 &&
      libyuv::TestCpuFlag(tier.required_flag) != tier.required_flag) {
    fprintf(stderr,
            "FAIL: ISA tier %s expected flag 0x%x to be active, got 0x%x\n",
            tier.name, tier.required_flag,
            libyuv::TestCpuFlag(tier.required_flag));
    abort();
  }
}

inline void ApplyScalarC() {
  libyuv::SetCpuFlags(libyuv::kCpuInitialized);
}

inline IsaDiscoveryResult DetectAvailableIsaTiers(bool include_vbmi_only) {
  libyuv::MaskCpuFlags(0);
  libyuv::MaskCpuFlags(-1);
  const int kInit = libyuv::kCpuInitialized;
  IsaDiscoveryResult res;
  res.tested.push_back({"C", kInit, 0, false});

#if defined(__x86_64__) || defined(__i386__)
  const bool has_ssse3 = libyuv::TestCpuFlag(libyuv::kCpuHasSSSE3) != 0;
  const bool has_avx2 = libyuv::TestCpuFlag(libyuv::kCpuHasAVX2) != 0;
  const bool has_avxvnni =
      has_avx2 && libyuv::TestCpuFlag(libyuv::kCpuHasAVXVNNI) != 0;
#if defined(LYE_TEST_ENABLE_X86)
  if (has_ssse3) {
    res.tested.push_back(
        {"SSSE3", kInit | libyuv::kCpuHasSSSE3, libyuv::kCpuHasSSSE3, false});
  }
  if (has_avx2) {
    res.tested.push_back({"AVX2",
                          kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2,
                          libyuv::kCpuHasAVX2, false});
  }
#if defined(LYE_TEST_ENABLE_AVXVNNI)
  if (has_avxvnni) {
    res.tested.push_back({"AVXVNNI",
                          kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2 |
                              libyuv::kCpuHasAVXVNNI,
                          libyuv::kCpuHasAVXVNNI, false});
  }
#else
  if (has_avxvnni) {
    res.skipped_not_compiled.push_back("AVXVNNI");
  }
#endif
#else
  if (has_ssse3) {
    res.skipped_not_compiled.push_back("SSSE3");
  }
  if (has_avx2) {
    res.skipped_not_compiled.push_back("AVX2");
  }
  if (has_avxvnni) {
    res.skipped_not_compiled.push_back("AVXVNNI");
  }
#endif

#if defined(__x86_64__)
  const bool has_avx512bw = has_avx2 &&
                            libyuv::TestCpuFlag(libyuv::kCpuHasAVX512BW) != 0 &&
                            libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VL) != 0;
  const bool has_vbmi =
      has_avx512bw && libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VBMI) != 0;
  const bool has_vnnivbmi =
      has_vbmi && libyuv::TestCpuFlag(libyuv::kCpuHasAVX512VNNI) != 0;
#if defined(LYE_TEST_ENABLE_AVX512)
  if (has_avx512bw) {
    const int kAvx512BwVl = kInit | libyuv::kCpuHasSSSE3 | libyuv::kCpuHasAVX2 |
                            libyuv::kCpuHasAVX512BW | libyuv::kCpuHasAVX512VL;
    res.tested.push_back({"AVX512BW", kAvx512BwVl,
                          libyuv::kCpuHasAVX512BW | libyuv::kCpuHasAVX512VL,
                          false});
    if (include_vbmi_only && has_vbmi) {
      res.tested.push_back({"AVX512VBMI",
                            kAvx512BwVl | libyuv::kCpuHasAVX512VBMI,
                            libyuv::kCpuHasAVX512VBMI, false});
    }
    if (has_vnnivbmi) {
      res.tested.push_back(
          {"AVX512VNNIVBMI",
           kAvx512BwVl | libyuv::kCpuHasAVX512VBMI | libyuv::kCpuHasAVX512VNNI,
           libyuv::kCpuHasAVX512VBMI | libyuv::kCpuHasAVX512VNNI, false});
    }
  }
#else
  if (has_avx512bw) {
    res.skipped_not_compiled.push_back("AVX512BW");
  }
  if (include_vbmi_only && has_vbmi) {
    res.skipped_not_compiled.push_back("AVX512VBMI");
  }
  if (has_vnnivbmi) {
    res.skipped_not_compiled.push_back("AVX512VNNIVBMI");
  }
#endif
#endif

#elif defined(__aarch64__)
  (void)include_vbmi_only;
  const bool has_neon = libyuv::TestCpuFlag(libyuv::kCpuHasNEON) != 0;
  const bool has_dotprod =
      libyuv::TestCpuFlag(libyuv::kCpuHasNeonDotProd) != 0;
  const bool has_i8mm = libyuv::TestCpuFlag(libyuv::kCpuHasNeonI8MM) != 0;
  const bool has_sve2 = libyuv::TestCpuFlag(libyuv::kCpuHasSVE2) != 0;
  const bool has_sme = libyuv::TestCpuFlag(libyuv::kCpuHasSME) != 0;

  if (has_neon) {
#if defined(LYE_TEST_ENABLE_NEON)
    res.tested.push_back(
        {"NEON", kInit | libyuv::kCpuHasNEON, libyuv::kCpuHasNEON, false});
#else
    res.skipped_not_compiled.push_back("NEON");
#endif
  }
  if (has_dotprod) {
#if defined(LYE_TEST_ENABLE_NEON_DOTPROD)
    res.tested.push_back(
        {"NEON_DotProd",
         kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasNeonDotProd,
         libyuv::kCpuHasNeonDotProd, false});
#else
    res.skipped_not_compiled.push_back("NEON_DotProd");
#endif
  }
  if (has_i8mm) {
#if defined(LYE_TEST_ENABLE_NEON_I8MM)
    res.tested.push_back(
        {"NEON_I8MM",
         kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasNeonDotProd |
             libyuv::kCpuHasNeonI8MM,
         libyuv::kCpuHasNeonI8MM, false});
#else
    res.skipped_not_compiled.push_back("NEON_I8MM");
#endif
  }
  if (has_sve2) {
#if defined(LYE_TEST_ENABLE_SVE2)
    res.tested.push_back(
        {"SVE2",
         kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasSVE | libyuv::kCpuHasSVE2,
         libyuv::kCpuHasSVE2, false});
#else
    res.skipped_not_compiled.push_back("SVE2");
#endif
  }
  if (has_sme) {
#if defined(LYE_TEST_ENABLE_SME)
    res.tested.push_back(
        {"SME",
         kInit | libyuv::kCpuHasNEON | libyuv::kCpuHasSVE |
             libyuv::kCpuHasSVE2 | libyuv::kCpuHasSME,
         libyuv::kCpuHasSME, false});
#else
    res.skipped_not_compiled.push_back("SME");
#endif
  }

#elif defined(__arm__)
  (void)include_vbmi_only;
  bool has_neon = libyuv::TestCpuFlag(libyuv::kCpuHasNEON) != 0;
  bool detected_via_auxv = false;
#if defined(__linux__)
  // Under qemu-arm user-mode emulation on an x86 host, upstream
  // ArmCpuCaps("/proc/cpuinfo") reads the host x86 /proc/cpuinfo and misses
  // NEON, whereas AT_HWCAP (HWCAP_NEON = 1 << 12) reflects the emulated ARM
  // CPU accurately. Activate NEON via upstream's SetCpuFlags() API so
  // kernels_neon32.cc is truly executed and verified under qemu-arm.
  constexpr unsigned long kArmHwcapNeon = 1UL << 12;
  if (!has_neon && (getauxval(AT_HWCAP) & kArmHwcapNeon) != 0) {
    has_neon = true;
    detected_via_auxv = true;
  }
#endif
  if (has_neon) {
#if defined(LYE_TEST_ENABLE_NEON)
    res.arm32_neon_via_auxv = detected_via_auxv;
    res.tested.push_back({"ARM32_NEON",
                          kInit | libyuv::kCpuHasARM | libyuv::kCpuHasNEON,
                          libyuv::kCpuHasNEON, detected_via_auxv});
#else
    (void)detected_via_auxv;
    res.skipped_not_compiled.push_back("ARM32_NEON");
#endif
  }
#elif defined(__riscv) && (__riscv_xlen == 64)
  (void)include_vbmi_only;
  const bool has_rvv = libyuv::TestCpuFlag(libyuv::kCpuHasRVV) != 0;
  if (has_rvv) {
#if defined(LYE_TEST_ENABLE_RVV)
    res.tested.push_back({"RVV",
                          kInit | libyuv::kCpuHasRISCV | libyuv::kCpuHasRVV,
                          libyuv::kCpuHasRVV, false});
#else
    res.skipped_not_compiled.push_back("RVV");
#endif
  }
#elif defined(__loongarch_lp64)
  (void)include_vbmi_only;
  const bool has_lsx = libyuv::TestCpuFlag(libyuv::kCpuHasLSX) != 0;
  const bool has_lasx = libyuv::TestCpuFlag(libyuv::kCpuHasLASX) != 0;
  if (has_lsx) {
#if defined(LYE_TEST_ENABLE_LSX)
    res.tested.push_back(
        {"LSX", kInit | libyuv::kCpuHasLOONGARCH | libyuv::kCpuHasLSX,
         libyuv::kCpuHasLSX, false});
#else
    res.skipped_not_compiled.push_back("LSX");
#endif
  }
  if (has_lasx) {
#if defined(LYE_TEST_ENABLE_LASX)
    res.tested.push_back(
        {"LASX",
         kInit | libyuv::kCpuHasLOONGARCH | libyuv::kCpuHasLSX |
             libyuv::kCpuHasLASX,
         libyuv::kCpuHasLASX, false});
#else
    res.skipped_not_compiled.push_back("LASX");
#endif
  }
#elif defined(__wasm__)
  (void)include_vbmi_only;
  const bool has_wasmsimd = libyuv::TestCpuFlag(libyuv::kCpuHasWASMSIMD) != 0;
#if defined(LYE_TEST_ENABLE_WASMSIMD)
  if (has_wasmsimd) {
    res.tested.push_back(
        {"WASMSIMD", kInit | libyuv::kCpuHasWASM | libyuv::kCpuHasWASMSIMD,
         libyuv::kCpuHasWASMSIMD, false});
  }
#elif defined(__wasm_simd128__)
  (void)has_wasmsimd;
  res.skipped_not_compiled.push_back("WASMSIMD");
#else
  (void)has_wasmsimd;
#endif
#else
  (void)include_vbmi_only;
#endif
  return res;
}

inline void PrintIsaSummary(const char* suite_name,
                            const IsaDiscoveryResult& info) {
  printf("Testing %s across %zu ISA tiers:", suite_name, info.tested.size());
  for (const auto& t : info.tested) {
    printf(" %s", t.name);
  }
  if (info.arm32_neon_via_auxv) {
    printf(" [ARM32_NEON enabled via AT_HWCAP+SetCpuFlags]");
  }
  printf("\n");
  if (!info.skipped_not_compiled.empty()) {
    printf("  skipped (not compiled):");
    for (const char* name : info.skipped_not_compiled) {
      printf(" %s", name);
    }
    printf("\n");
  }
}

#if defined(__linux__)
// Places buffer flush against a hardware PROT_NONE guard page at its end (and
// preceded by a PROT_NONE guard page) so any 1-byte over-read or over-write
// immediately triggers SIGSEGV.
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
#endif  // defined(__linux__)

}  // namespace libyuv_ext_test

#endif  // LIBYUV_EXT_TEST_TEST_ISA_TIERS_H_
