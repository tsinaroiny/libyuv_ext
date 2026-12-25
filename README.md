# libyuv_ext

面向板端视觉与编解码场景的 **`RGB24`（内存序 B, G, R）核心枢纽一步互转换扩展库**，与上游 `libyuv` 解耦共存，命名体系完全遵循 `libyuv` 约定（`RGB24` / `RAW` / `I400` / `J400` / `*Matrix` / `*MatrixFilter`），**零第三方依赖**（仅依赖 C/C++ 标准库与 `libyuv` 本身）。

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
    │   └── convert_rgb24.h       # 带 lye_* 前缀的稳定 C ABI + inline C++ namespace libyuv_ext
    ├── src/
    │   ├── color_constants.h     # 自包含 6 套色彩矩阵（UNLIMITED_DATA 精确系数）
    │   ├── kernels.h             # 内部行内核声明
    │   ├── kernels_c.cc          # 标量 C 参考实现
    │   ├── kernels_neon64.cc     # ARM64 NEON 1-step st3 / ld3 汇编内核
    │   ├── kernels_neon32.cc     # ARM32 NEON 1-step vst3.8 / vld3.8 汇编内核
    │   ├── strip_pipeline.cc     # 基于上游零-malloc 公开 API 的 L1 行带缓存引擎
    │   └── convert_rgb24.cc      # 三级混合调度器与 lye_* 入口
    └── test/
        ├── test_c_abi.c          # 严格 C11 纯 C ABI 兼容测试
        ├── test_convert_rgb24.cc # 全格式/全 6 色域/边界宽高/越界哨兵/倒置位精确单测
        └── bench_convert_rgb24.cc# 1080p 性能基准测试（对比整帧 2-step ARGB）
```

## 命名约定（严格对齐 `libyuv`）

- **`RGB24`（`FOURCC_24BG`）**：小端 RGB24，内存字节序为 `B, G, R`
- **`RAW`（`FOURCC_RAW`）**：大端 RGB24，内存字节序为 `R, G, B`
- **`I400` / `J400`**：单通道亮度（Limited 矩阵映射） / JPEG 全范围灰度（0–255）
- **`*Matrix` / `*MatrixFilter`**：显式指定色彩空间（及 UV 插值滤波）版本；C++ 命名空间同时提供与 `libyuv` 对齐的默认 BT.601 Limited 非 Matrix 重载

## 支持矩阵

- **像素格式（双向互转 `↔ RGB24`）**：`NV12`、`NV21`、`I420`（支持 `kFilterNone` / `kFilterBilinear` UV 上采样）、`YUY2`、`UYVY`、`I400`、`J400`、`RAW`、`RGB24`
- **色彩空间（全 6 套预设）**：`BT.601 / BT.709 / BT.2020` × `Limited / Full`
- **架构策略**：
  - **Tier 1（上游直通）**：`NV12/NV21/I420/RAW → RGB24`、`RGB24 → RAW` 及 BT.601 原生路径，直接转发上游 `LIBYUV_API`，自动享受上游未来全部 SIMD 优化；
  - **Tier 2（自包含 NEON 1-step）**：ARM64 / ARM32 针对 `YUY2/UYVY/I400/J400 → RGB24` 与 `RGB24 → I400` 提供原生 `st3` / `ld3`（`vst3.8` / `vld3.8`）单步交织/解交织内核；
  - **Tier 3（零-malloc L1 行带引擎）**：x86_64 等其他架构正向路径与反向全 6 色域矩阵，通过 2 行 L1 栈缓冲（≤2048 宽零堆分配）串联上游零-malloc 公开 API，消除 61%–67% DRAM 带宽并自动继承上游 AVX2 / AVX-512 / DotProd / SVE2 / SME 优化；
  - **ABI 隔离**：二进制仅导出 `lye_*` 前缀 C 符号（`-fvisibility=hidden` + `-Wl,--exclude-libs,ALL`），`namespace libyuv_ext` 全为头文件 `inline` 包装，永不与上游符号冲突、无 C++ ABI 兼容隐患。

## 编译与测试

```bash
# 拉取代码（含 libyuv submodule）
git clone --recursive https://github.com/tsinaroiny/libyuv_ext.git
cd libyuv_ext

# 1. 本机 x86_64 编译并运行单测与 1080p 基准
cmake -S . -B build-x86 -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build-x86
ctest --test-dir build-x86 --output-on-failure
./build-x86/libyuv_ext/libyuv_ext_bench 100

# 2. ARM64 (AArch64 NEON) 交叉编译（可用 qemu-aarch64 运行验证）
cmake -S . -B build-arm64 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-aarch64.cmake
cmake --build build-arm64
qemu-aarch64 -L /usr/aarch64-linux-gnu ./build-arm64/libyuv_ext/libyuv_ext_test

# 3. ARM32 (ARMv7 NEON) 交叉编译（可用 qemu-arm 运行验证）
cmake -S . -B build-arm32 -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-armhf.cmake
cmake --build build-arm32
qemu-arm -L /usr/arm-linux-gnueabihf ./build-arm32/libyuv_ext/libyuv_ext_test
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
