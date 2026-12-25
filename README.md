# libyuv_ext

面向板端视觉与硬件编解码场景的 **`RGB24`（内存序 B, G, R）与 `NV12` 双核心枢纽一步转换扩展库**，与上游 `libyuv` 解耦共存，命名与量化范围语义 100% 遵循 `libyuv` 约定（`RGB24` / `RAW` / `I400` / `J400` / `JNV12` / `*Matrix` / `*MatrixFilter`），**零第三方依赖**（仅依赖 C/C++ 标准库与 `libyuv` 本身）。

## 仓库结构

```text
.
├── CMakeLists.txt                # 顶层构建：默认开启 -DLIBYUV_UNLIMITED_DATA
├── cmake/
│   ├── toolchain-aarch64.cmake   # ARM64 (AArch64 NEON) 交叉编译工具链
│   └── toolchain-armhf.cmake     # ARM32 (ARMv7 NEON) 交叉编译工具链
├── libyuv/                       # git submodule -> tsinaroiny/libyuv（保持 100% 干净）
└── libyuv_ext/
    ├── CMakeLists.txt            # 静态库/隐藏符号动态库、上游能力探测、单测、基准测试
    ├── include/libyuv_ext/
    │   ├── export.h              # LYE_API 导出宏
    │   ├── types.h               # LyeColorSpace / LyePixelFormat / LyeFilterMode
    │   ├── convert_rgb24.h       # RGB24 核心枢纽双向互转（lye_* C ABI + inline C++）
    │   ├── convert_nv12.h        # NV12 核心枢纽一步转换（lye_* C ABI + inline C++）
    │   └── libyuv_ext.h          # 总入口头文件（对应 libyuv.h）
    ├── src/
    │   ├── color_constants.h     # 自包含 6 套 YUV<->RGB24/RAW 色彩矩阵（UNLIMITED_DATA）
    │   ├── kernels.h             # 内部行内核、行带引擎与公共调度声明
    │   ├── kernels_c.cc          # 标量 C 参考实现
    │   ├── kernels_neon64.cc     # ARM64 NEON 1-step st3 / ld3 / st2 / ld2 汇编内核
    │   ├── kernels_neon32.cc     # ARM32 NEON 1-step vst3.8 / vld3.8 / vst2.8 / vld2.8 汇编内核
    │   ├── strip_pipeline.cc     # 基于上游零-malloc 公开 API 的 L1 行带缓存引擎
    │   ├── convert_rgb24.cc      # RGB24 枢纽三级混合调度器
    │   └── convert_nv12.cc       # NV12 枢纽三级混合调度器
    └── test/
        ├── test_c_abi.c          # 严格 C11 纯 C ABI 兼容测试
        ├── test_convert_rgb24.cc # RGB24 枢纽全格式/全 6 色域位精确单测
        ├── test_convert_nv12.cc  # NV12 枢纽全格式/全 6 色域位精确单测
        ├── bench_convert_rgb24.cc# 1080p RGB24 性能基准
        └── bench_convert_nv12.cc # 1080p NV12 性能基准
```

## 命名与范围语义（严格对齐 `libyuv`）

- **`RGB24`（`FOURCC_24BG`）**：小端 RGB24，内存字节序为 `B, G, R`
- **`RAW`（`FOURCC_RAW`）**：大端 RGB24，内存字节序为 `R, G, B`
- **`I400` / `J400`**：Limited Range 单通道亮度 / JPEG Full Range（0–255）灰度；`I400ToNV12`（Limited → Limited）与 `J400ToJNV12`（Full → Full）保持原量化范围，遵循上游 `J400ToJ420` 语义
- **`*Matrix` / `*MatrixFilter`**：显式指定 6 套色彩空间（`BT.601 / BT.709 / BT.2020` × `Limited / Full`）；C++ 命名空间同步提供与 `libyuv` 对齐的默认 BT.601 非 Matrix 重载（如 `RAWToNV12`、`RAWToJNV12`、`RGB24ToNV12`、`RGB24ToJNV12`）

## 支持矩阵

- **像素格式**：`NV12`、`NV21`、`I420`（支持 `kFilterNone` / `kFilterBilinear`）、`YUY2`、`UYVY`、`I400`、`J400`、`RAW`、`RGB24`
- **双核心枢纽**：
  - **`↔ RGB24`**（[convert_rgb24.h](libyuv_ext/include/libyuv_ext/convert_rgb24.h)）：全格式与 `RGB24` 双向一步互转，支持全 6 套色彩空间；
  - **`→ NV12`**（[convert_nv12.h](libyuv_ext/include/libyuv_ext/convert_nv12.h)）：面向硬件编码器输入，任意格式一步转换至 `NV12`，含 `RGB24ToNV12Matrix`、`RAWToNV12Matrix`（全 6 色域）、`UYVYToNV12`、`YUY2ToNV12`、`I420ToNV12`、`NV21ToNV12`、`I400ToNV12`、`J400ToJNV12` 及统一分发器 `ConvertToNV12`；
- **三级混合架构**：
  - **Tier 1（上游直通）**：`NV12/NV21/I420/RAW → RGB24`、`NV12/NV21/I420/YUY2/I400 → NV12` 等直接转发上游 `LIBYUV_API`，CMake 自动探测上游未来新增的原生 `*Matrix` API；
  - **Tier 2（自包含 NEON 1-step）**：ARM64 / ARM32 针对 `YUY2/UYVY/I400/J400 → RGB24`（`st3`/`vst3.8`）、`RGB24 → I400`（`ld3`/`vld3.8`）、**`RGB24/RAW → NV12` 全 6 色域**（`ld3` + `st2`/`vst2.8` 直接写出交织 UV，零临时缓冲）及 **`UYVY → NV12`**（`ld2` + `urhadd`/`vrhadd`，零 `malloc` 免 `memcpy`）提供原生单步汇编内核；
  - **Tier 3（零-malloc L1 行带引擎）**：x86_64 等其他架构通过 2 行 L1 栈缓冲（≤2048 宽零堆分配）串联上游零-malloc 公开 API，自动继承上游 AVX2 / AVX-512 / DotProd / SVE2 / SME 优化；
  - **ABI 隔离**：二进制仅导出 `lye_*` 前缀 C 符号（`-fvisibility=hidden` + `-Wl,--exclude-libs,ALL`），`namespace libyuv_ext` 全为头文件 `inline` 包装，并与 `libyuv` 宏别名（`RGB24ToRAW`、`NV21ToNV12`）在任意 `#include` 顺序下无冲突共存。

## 编译与测试

```bash
# 拉取代码（含 libyuv submodule）
git clone --recursive https://github.com/tsinaroiny/libyuv_ext.git
cd libyuv_ext

# 1. 本机 x86_64 编译并运行全部单测与 1080p 基准
cmake -S . -B build-x86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-x86
ctest --test-dir build-x86 --output-on-failure
./build-x86/libyuv_ext/libyuv_ext_bench 100
./build-x86/libyuv_ext/libyuv_ext_nv12_bench 100

# 2. ARM64 (AArch64 NEON) 交叉编译（可用 qemu-aarch64 运行验证）
cmake -S . -B build-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64.cmake
cmake --build build-arm64
qemu-aarch64 -L /usr/aarch64-linux-gnu ./build-arm64/libyuv_ext/libyuv_ext_test
qemu-aarch64 -L /usr/aarch64-linux-gnu ./build-arm64/libyuv_ext/libyuv_ext_nv12_test

# 3. ARM32 (ARMv7 NEON) 交叉编译（可用 qemu-arm 运行验证）
cmake -S . -B build-arm32 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-armhf.cmake
cmake --build build-arm32
qemu-arm -L /usr/arm-linux-gnueabihf ./build-arm32/libyuv_ext/libyuv_ext_test
qemu-arm -L /usr/arm-linux-gnueabihf ./build-arm32/libyuv_ext/libyuv_ext_nv12_test
```

## 同步上游 libyuv 更新

```bash
# 1. 在镜像仓或 submodule 内拉取上游最新 main
git -C libyuv fetch origin main
git -C libyuv checkout origin/main

# 2. 重新编译跑通全量测试（CMake 会自动探测上游是否新增原生 Matrix API）
cmake --build build-x86 && ctest --test-dir build-x86 --output-on-failure

# 3. 提交 submodule 指针更新
git add libyuv && git commit -m "chore: bump libyuv submodule"
```
