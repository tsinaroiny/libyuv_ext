# libyuv_ext

面向板端视觉（OpenCV `RGB24`）与硬件编码器（`NV12`）场景的 **`libyuv` 补缺单步扩展库**，与上游 `libyuv` 解耦共存，**零第三方依赖**（仅依赖 C/C++ 标准库与 `libyuv`）。

## 设计原则（严格对齐上游 `libyuv`）

1. **零自创类型与语法糖**：不定义 `ConvertToNV12` / `LyeColorSpace` / `LyePixelFormat` 等封装，所有 `*Matrix` 接口直接复用上游 `const struct YuvConstants*`（全部 12 组 `kYuv*` / `kYvu*`）与 `const struct ArgbConstants*`（全部 12 组 `kArgb*` / `kAbgr*`）。
2. **仅补齐上游缺口或升级为 1-step 零分配实现**：上游已具备高效 1-step 实现的接口（如 `NV12ToRGB24Matrix`、`I420ToNV12`、`YUY2ToNV12`、`RAWToRGB24`、`RGB24ToRAW`、`RGB24ToJ400` 等）不作透传包装，直接调用 `libyuv::*`；同时通过 CMake 自动探测上游未来新增的原生 `*Matrix` API。
3. **7 大 SIMD 架构 1-step 行内核全覆盖**：通过 `libyuv::TestCpuFlag(kCpuHas...)` 与上游共享运行时调度，覆盖 **ARM32 NEON、ARM64 NEON、ARM64 DotProd、ARM64 SVE2、x86 SSSE3、x86 AVX2、x86_64 AVX-512 (BW/VBMI/VNNI)**，全部内核与标量参考位精确一致（diff = 0）。
4. **严格 C ABI 边界**：`libyuv_ext.so` 仅导出 14 个 `lye_*` C 符号（`-fvisibility=hidden` + `-Wl,--exclude-libs,ALL`），`namespace libyuv_ext` 全部为头文件 `inline` 包装，与上游 `libyuv` 零符号/宏冲突。

## 仓库结构

```text
.
├── CMakeLists.txt                   # 顶层构建：默认开启 -DLIBYUV_UNLIMITED_DATA
├── cmake/
│   ├── toolchain-aarch64.cmake      # ARM64 (AArch64) 交叉编译工具链
│   └── toolchain-armhf.cmake        # ARM32 (ARMv7 NEON) 交叉编译工具链
├── libyuv/                          # git submodule -> tsinaroiny/libyuv（保持 100% 干净）
└── libyuv_ext/
    ├── CMakeLists.txt               # 静态库/隐藏符号动态库、多 ISA 探测、单测、基准测试
    ├── include/libyuv_ext/
    │   ├── export.h                 # LYE_API 导出宏
    │   ├── convert_rgb24.h          # RGB24 补缺接口（lye_* C ABI + inline C++）
    │   ├── convert_nv12.h           # NV12 补缺接口（lye_* C ABI + inline C++）
    │   └── libyuv_ext.h             # 总入口头文件（对应 libyuv.h）
    ├── src/
    │   ├── color_constants.h        # 统一 192B 对齐 ARM/x86 矩阵常量表与上游指针映射
    │   ├── kernels.h                # 9 个行内核的跨架构声明与调度辅助
    │   ├── kernels_c.cc             # 标量 C 参考实现
    │   ├── kernels_neon32.cc        # ARM32 NEON 1-step 汇编内核（-mfpu=neon）
    │   ├── kernels_neon64.cc        # ARM64 NEON 1-step 汇编内核
    │   ├── kernels_neon64_dotprod.cc# ARM64 DotProd (udot) 内核（-march=armv8.2-a+dotprod）
    │   ├── kernels_sve2.cc          # ARM64 SVE2 (ld2b/ld3b/st3b/addhnb) 内核（-march=armv8.5-a+sve2）
    │   ├── kernels_x86.cc           # x86 SSSE3 / AVX2 + x86_64 AVX-512 (BW/VBMI/VNNI) 内核
    │   ├── convert_rgb24.cc         # RGB24 补缺函数多 ISA 调度器
    │   └── convert_nv12.cc          # NV12 补缺函数多 ISA 调度器
    └── test/
        ├── test_c_abi.c             # 严格 C11 纯 C ABI 兼容测试
        ├── test_convert_rgb24.cc    # RGB24 全 ISA / 全 12 组矩阵位精确单测
        ├── test_convert_nv12.cc     # NV12 全 ISA / 全 12 组矩阵位精确单测
        ├── bench_convert_rgb24.cc   # 1080p RGB24 性能基准
        └── bench_convert_nv12.cc    # 1080p NV12 性能基准
```

## 导出接口清单（14 个 `lye_*` C ABI 符号）

- **YUV / Grey → `RGB24`**（[convert_rgb24.h](libyuv_ext/include/libyuv_ext/convert_rgb24.h)）：
  - `lye_YUY2ToRGB24Matrix` / `libyuv_ext::YUY2ToRGB24Matrix`（含 `YUY2ToRGB24` 默认 BT.601 快捷重载）
  - `lye_UYVYToRGB24Matrix` / `libyuv_ext::UYVYToRGB24Matrix`（含 `UYVYToRGB24`）
  - `lye_I400ToRGB24Matrix` / `libyuv_ext::I400ToRGB24Matrix`（含 `I400ToRGB24`）
  - `lye_J400ToRGB24` / `libyuv_ext::J400ToRGB24`（Full Range 0–255 灰度直通）
- **`RGB24` → YUV / Grey**（[convert_rgb24.h](libyuv_ext/include/libyuv_ext/convert_rgb24.h)）：
  - `lye_RGB24ToI420Matrix` / `libyuv_ext::RGB24ToI420Matrix`（支持全 12 组 `kArgb*`/`kAbgr*`）
  - `lye_RGB24ToNV12Matrix` / `libyuv_ext::RGB24ToNV12Matrix`（含 `RGB24ToNV12` / `RGB24ToJNV12`）
  - `lye_RGB24ToNV21Matrix` / `libyuv_ext::RGB24ToNV21Matrix`（含 `RGB24ToNV21` / `RGB24ToJNV21`）
  - `lye_RGB24ToYUY2Matrix` / `libyuv_ext::RGB24ToYUY2Matrix`（含 `RGB24ToYUY2`）
  - `lye_RGB24ToUYVYMatrix` / `libyuv_ext::RGB24ToUYVYMatrix`（含 `RGB24ToUYVY`）
  - `lye_RGB24ToI400Matrix` / `libyuv_ext::RGB24ToI400Matrix`（含 `RGB24ToI400`）
- **补齐 / 1-step 升级 → `NV12`**（[convert_nv12.h](libyuv_ext/include/libyuv_ext/convert_nv12.h)）：
  - `lye_RAWToNV12Matrix` / `libyuv_ext::RAWToNV12Matrix`（`RAW` = R,G,B 内存序，配合 `kAbgr*`；含 `RAWToNV12` / `RAWToJNV12`）
  - `lye_UYVYToNV12` / `libyuv_ext::UYVYToNV12`（1-step 零堆分配直接交织 UV，升级上游的 `UYVY -> I420 -> NV12`）
  - `lye_I400ToNV12` / `libyuv_ext::I400ToNV12`（Limited → Limited，支持 `dst_y == nullptr` 仅填中性 UV）
  - `lye_J400ToJNV12` / `libyuv_ext::J400ToJNV12`（Full → Full，遵循上游 `J400ToJ420` 语义）

## SIMD 架构覆盖矩阵

| 架构 / 扩展 | 实现文件 | 尾像素处理 | 关键指令 |
| --- | --- | --- | --- |
| Scalar C | `kernels_c.cc` | 直接循环 | 严格匹配上游定点数位精确参考 |
| ARM32 NEON | `kernels_neon32.cc` | `_Any_` 包装 | `vld2.8` / `vld3.8` / `vst3.8` / `vst2.8` / `vrhadd.u8` |
| ARM64 NEON | `kernels_neon64.cc` | `_Any_` 包装 | `ld2` / `ld3` / `st3` / `st2` / `urhadd` / `umull` |
| ARM64 DotProd | `kernels_neon64_dotprod.cc` | `_Any_` 包装 | `udot` (`RGBToYRow_NEON_DotProd`) |
| ARM64 SVE2 | `kernels_sve2.cc` | 原生 `whilelt` 谓词 | `ld2b` / `ld3b` / `st3b` / `addhnb` / `urhadd`（支持 128/256/512-bit VL） |
| x86 SSSE3 | `kernels_x86.cc` | `_Any_` 包装 | `pshufb` / `pmaddubsw` / `pavgb` |
| x86 AVX2 | `kernels_x86.cc` | `_Any_` 包装 | `vpshufb` / `vpmaddubsw` / `vpavgb` |
| x86_64 AVX-512 | `kernels_x86.cc` | 原生 `k1`–`k7` 掩码（无 `_Any_`） | `vpermb` / `vpermt2b` / `vpdpbusd` / `vpmovwb`（BW / VBMI / VNNI） |

## 编译与测试

```bash
# 拉取代码（含 libyuv submodule）
git clone --recursive https://github.com/tsinaroiny/libyuv_ext.git
cd libyuv_ext

# 1. 本机 x86_64（GCC 或 Clang）编译并测试全部可用 ISA 层级
cmake -S . -B build-x86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-x86 -j$(nproc)
ctest --test-dir build-x86 --output-on-failure
./build-x86/libyuv_ext/libyuv_ext_bench 100
./build-x86/libyuv_ext/libyuv_ext_nv12_bench 100

# 2. ARM64 交叉编译（覆盖 NEON + DotProd + SVE2；QEMU 可验证 128/256/512-bit SVE2）
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64.cmake
cmake --build build-arm64 -j$(nproc)
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max,sve-default-vector-length=16 ./build-arm64/libyuv_ext/libyuv_ext_test
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max,sve-default-vector-length=16 ./build-arm64/libyuv_ext/libyuv_ext_nv12_test

# 3. ARM32 NEON 交叉编译
cmake -S . -B build-arm32 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-armhf.cmake
cmake --build build-arm32 -j$(nproc)
qemu-arm -L /usr/arm-linux-gnueabihf ./build-arm32/libyuv_ext/libyuv_ext_test
qemu-arm -L /usr/arm-linux-gnueabihf ./build-arm32/libyuv_ext/libyuv_ext_nv12_test
```

## 同步上游 libyuv 更新

```bash
git -C libyuv fetch origin main
git -C libyuv checkout origin/main
cmake --build build-x86 -j$(nproc) && ctest --test-dir build-x86 --output-on-failure
git add libyuv && git commit -m "chore: bump libyuv submodule"
```
