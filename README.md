# libyuv_ext

面向板端视觉（OpenCV `RGB24`）、灰度处理（`I400`/`GRAY`）与硬件编码器（`NV12`）场景的 **`libyuv` 补缺扩展库**，与上游 `libyuv` 解耦共存，**零第三方依赖**（仅依赖 C/C++ 标准库与 `libyuv`）。

## 设计原则（严格对齐上游 `libyuv`）

1. **零自创类型与语法糖**：不定义 `ConvertToNV12` / `LyeColorSpace` / `LyePixelFormat` 等封装，也不造 `JNV12`/`JNV21` 或易引发红蓝反色的重复 `RAWTo*Matrix` 接口。所有 `*Matrix` 接口直接复用上游 `const struct YuvConstants*` 与 `const struct ArgbConstants*`：
   - **直接按偏移读取上游常量结构体**（无任何指针地址查表或内部复制表），天然支持全部上游 `kYuv*`/`kYvu*`/`kArgb*`/`kAbgr*` 常量、用户自定义矩阵，并自动跟随宿主 `libyuv` 的 `LIBYUV_UNLIMITED_DATA` 编译配置（顶层默认 `OFF`，与上游一致）。
   - 与上游 `ARGBToNV12Matrix` / `ARGBToI420Matrix` 一致：`RGB24To*Matrix` 的通道字节序与色域范围唯一由 `ArgbConstants*` 决定（`RGB24` 传 `kArgb*`，`RAW` 传 `kAbgr*`，Full Range 传 `kArgbJPEGConstants` / `kAbgrJPEGConstants`）。
2. **仅补齐上游缺口或升级为单遍融合 1-step，并严格界定实现分层**：
   - 上游已具备 1-step 实现的接口不作透传包装，直接调用 `libyuv::*`（例如 `NV12`/`NV21 -> GRAY` 直接调用 `libyuv::CopyPlane(src_y, ...)`，`I420 -> GRAY` 直接调用 `libyuv::I420ToI400`，`NV12`/`NV21`/`I420 -> RGB24` 直接调用 `libyuv::*ToRGB24Matrix`，`I420`/`YUY2`/`NV21 -> NV12` 直接调用 `libyuv::*`）。
   - 本库所有接口严格按三档实现口径标注，绝不将行级缓冲两步实现混称为真 1-step：
     - **单遍寄存器融合 1-step（Single-pass register-fused 1-step）**：单遍扫描源数据、零中间缓冲，全部算子在寄存器内融合直出目标平面；
     - **零中间缓冲分面 1-step（Zero-intermediate-buffer planar 1-step）**：对齐上游 `ARGBToNV12`/`ARGBToI420` 范式，零中间缓冲、零堆分配，按平面直写 Y 与 UV/U/V；
     - **L1 行级 2-step（L1-strip 2-step）**：使用 L1 栈上单行缓冲（`width > 4096` 时自动堆回退）中转单行 Y/U/V 再打包输出，无整帧 `ARGB` 临时缓冲，但明确区分为 L1 行级 2-step。
   - CMake 自动探测上游未来新增的原生 API（含 `UYVYToI400` / `YUY2ToI400`）。
3. **8 大 SIMD 架构全覆盖**：通过 `libyuv::TestCpuFlag(kCpuHas...)` 与上游共享运行时调度，覆盖 **ARM32 NEON、ARM64 NEON、ARM64 DotProd、ARM64 SVE2、ARMv9 SME (Streaming SVE)、x86 SSSE3、x86 AVX2、x86_64 AVX-512 (BW+VL / VBMI / VNNI)**，全部内核通过 `width = 1..130` 硬件 `PROT_NONE` 保护页边界验证与位精确对拍（diff = 0）。
4. **按需选择静/动态链接并根绝 ODR**：
   - 通过 `LYE_BUILD_STATIC` / `LYE_BUILD_SHARED`（默认兼容 `BUILD_SHARED_LIBS`，未设置时同时构建两者）和外部目标注入 `LYE_LIBYUV_TARGET` 自由选择链接形态，绝不强制动态链接；
   - 严格保持“静态库 `libyuv_ext.a` 配静态 `libyuv.a`，动态库 `libyuv_ext.so` 配动态 `libyuv.so`”（CMake 显式拒绝将静态 `libyuv` 打包进 `libyuv_ext.so`），与宿主进程共享唯一的 `libyuv::cpu_info_` 全局状态且零 ODR 重复；`libyuv_ext.so` 通过 `-fvisibility=hidden` 精确导出 14 个 `lye_*` C 符号，`namespace libyuv_ext` 全为头文件 `inline` 包装。

## 8 种常用格式 → `GRAY` / `RGB24` / `NV12` 1-step 全覆盖闭环

| 源格式 | → `GRAY` (`I400`/`J400`) | → `RGB24` (OpenCV `BGR`) | → `NV12` (硬件编码输入) |
| --- | --- | --- | --- |
| `GRAY` (`I400`/`J400`) | `libyuv::CopyPlane` | `libyuv_ext::I400ToRGB24Matrix` / `J400ToRGB24`（单遍 1-step） | `libyuv_ext::I400ToNV12`（单遍 1-step） |
| `BGR` (`RGB24`) | `libyuv_ext::RGB24ToI400Matrix` / `libyuv::RGB24ToJ400`（单遍 1-step） | `libyuv::CopyPlane` | `libyuv_ext::RGB24ToNV12Matrix`（分面 1-step） |
| `RGB` (`RAW`) | `libyuv_ext::RGB24ToI400Matrix(..., kAbgr*)` / `libyuv::RAWToJ400`（单遍 1-step） | `libyuv::RAWToRGB24`（上游 1-step） | `libyuv_ext::RGB24ToNV12Matrix(..., kAbgr*)`（分面 1-step） |
| `I420` | `libyuv::I420ToI400`（上游 1-step） | `libyuv::I420ToRGB24Matrix`（上游 1-step） | `libyuv::I420ToNV12`（上游 1-step） |
| `NV12` | `libyuv::CopyPlane(src_y, ...)`（上游 1-step） | `libyuv::NV12ToRGB24Matrix`（上游 1-step） | `libyuv::NV12Copy`（上游 1-step） |
| `NV21` | `libyuv::CopyPlane(src_y, ...)`（上游 1-step） | `libyuv::NV21ToRGB24Matrix`（上游 1-step） | `libyuv::NV21ToNV12`（上游 1-step） |
| `UYVY` | `libyuv_ext::UYVYToI400`（单遍 1-step） | `libyuv_ext::UYVYToRGB24Matrix`（单遍 1-step） | `libyuv_ext::UYVYToNV12`（单遍双行融合 1-step） |
| `YUYV` (`YUY2`) | `libyuv_ext::YUY2ToI400`（单遍 1-step） | `libyuv_ext::YUY2ToRGB24Matrix`（单遍 1-step） | `libyuv::YUY2ToNV12`（上游 1-step） |

> 注：`NV12` / `NV21 -> GRAY` 只需提取 Y 平面，按仓库不透传上游已有 1-step 能力的原则，直接调用上游 `libyuv::CopyPlane(src_y, src_stride_y, dst_y, dst_stride_y, width, height)` 即可。

## 仓库结构

```text
.
├── CMakeLists.txt                   # 顶层构建：LIBYUV_UNLIMITED_DATA 默认 OFF（对齐上游）
├── cmake/
│   ├── toolchain-aarch64.cmake      # ARM64 (AArch64) 交叉编译工具链
│   └── toolchain-armhf.cmake        # ARM32 (ARMv7-A NEON) 交叉编译工具链
├── libyuv/                          # git submodule -> tsinaroiny/libyuv（保持 100% 干净）
└── libyuv_ext/
    ├── CMakeLists.txt               # LYE_BUILD_STATIC/SHARED、LYE_LIBYUV_TARGET、多 ISA 与 SME 探测
    ├── include/libyuv_ext/
    │   ├── export.h                 # LYE_API 导出宏
    │   ├── convert_i400.h           # UYVY/YUY2 -> I400 单遍 1-step 接口（lye_* C ABI + inline C++）
    │   ├── convert_rgb24.h          # RGB24 补缺接口（lye_* C ABI + inline C++）
    │   ├── convert_nv12.h           # NV12 补缺与融合升级接口（lye_* C ABI + inline C++）
    │   └── libyuv_ext.h             # 总入口头文件（对应 libyuv.h）
    ├── src/
    │   ├── kernels.h                # 上游常量布局 static_assert、统一派生宏 LYE_ENABLE_* 与行核声明
    │   ├── kernels_c.cc             # 标量 C 参考实现
    │   ├── kernels_neon32.cc        # ARM32 NEON 汇编内核（-mfpu=neon）
    │   ├── kernels_neon64.cc        # ARM64 NEON 汇编内核
    │   ├── kernels_neon64_dotprod.cc# ARM64 DotProd (ld1 + 4x tbl + udot) 内核
    │   ├── kernels_sve.h            # SVE2 / SME 共享的 __arm_streaming_compatible 内核
    │   ├── kernels_sve2.cc          # ARM64 SVE2 入口（-march=armv8.5-a+sve2）
    │   ├── kernels_sme.cc           # ARMv9 SME (__arm_locally_streaming) 入口
    │   ├── kernels_x86.cc           # x86 SSSE3 / AVX2 + x86_64 AVX-512 内核
    │   ├── convert_i400.cc          # UYVYToI400 / YUY2ToI400 调度器
    │   ├── convert_rgb24.cc         # RGB24 补缺函数多 ISA 调度器
    │   └── convert_nv12.cc          # NV12 补缺与单遍融合 UYVYToNV12 调度器
    └── test/
        ├── test_isa_tiers.h         # 编译期 + 运行时 ISA 档位核验与硬件 PROT_NONE 保护页封装
        ├── test_c_abi.c             # 严格 C11 纯 C ABI 兼容测试（覆盖全部 14 个 lye_* 符号）
        ├── test_convert_rgb24.cc    # RGB24 全 ISA / 12 矩阵 / 自定义矩阵 / 硬件保护页 / 快捷包装测试
        ├── test_convert_nv12.cc     # NV12 + UYVY/YUY2->I400 全 ISA / 12 矩阵 / 硬件保护页测试
        ├── bench_convert_rgb24.cc   # 1080p RGB24 性能基准（含 YUY2/UYVY L1 行级 2-step）
        └── bench_convert_nv12.cc    # 1080p NV12 + UYVY/YUY2->I400 性能基准
```

## 导出接口清单（14 个 `lye_*` C ABI 符号，按实现分层标注）

- **单遍寄存器融合 1-step（单遍访存，零中间缓冲）**：
  - `lye_YUY2ToRGB24Matrix` / `libyuv_ext::YUY2ToRGB24Matrix`（含 `YUY2ToRGB24`）
  - `lye_UYVYToRGB24Matrix` / `libyuv_ext::UYVYToRGB24Matrix`（含 `UYVYToRGB24`）
  - `lye_I400ToRGB24Matrix` / `libyuv_ext::I400ToRGB24Matrix`（含 `I400ToRGB24`）
  - `lye_J400ToRGB24` / `libyuv_ext::J400ToRGB24`（Full Range 0–255 灰度直通）
  - `lye_RGB24ToI400Matrix` / `libyuv_ext::RGB24ToI400Matrix`（含 `RGB24ToI400`）
  - `lye_UYVYToI400` / `libyuv_ext::UYVYToI400`（`convert_i400.h`）
  - `lye_YUY2ToI400` / `libyuv_ext::YUY2ToI400`（`convert_i400.h`）
  - `lye_UYVYToNV12` / `libyuv_ext::UYVYToNV12`（单遍双行融合核：1 遍加载两行 UYVY，寄存器内直出 `dst_y0`/`dst_y1`/`dst_uv`）
  - `lye_I400ToNV12` / `libyuv_ext::I400ToNV12`（复制 Y 并填中性 UV=128，对齐上游 `I400ToNV21` / `J400ToJ420` 语义，支持 `dst_y == nullptr`）
- **零中间缓冲分面 1-step（对齐上游 `ARGBToNV12`/`ARGBToI420` 范式，由 `kArgb*`/`kAbgr*` 决定字节序与量化范围）**：
  - `lye_RGB24ToI420Matrix` / `libyuv_ext::RGB24ToI420Matrix`
  - `lye_RGB24ToNV12Matrix` / `libyuv_ext::RGB24ToNV12Matrix`（含 BT.601 默认快捷 `RGB24ToNV12`、`RAWToNV12`）
  - `lye_RGB24ToNV21Matrix` / `libyuv_ext::RGB24ToNV21Matrix`（含 `RGB24ToNV21`）
- **L1 行级 2-step（L1-strip 2-step，无整帧 `ARGB` 临时缓冲，但使用单行 Y/U/V 栈上缓冲再打包）**：
  - `lye_RGB24ToYUY2Matrix` / `libyuv_ext::RGB24ToYUY2Matrix`（含 `RGB24ToYUY2`）
  - `lye_RGB24ToUYVYMatrix` / `libyuv_ext::RGB24ToUYVYMatrix`（含 `RGB24ToUYVY`）

## SIMD 架构覆盖矩阵（8 大加速后端 + Scalar C）

| 架构 / 扩展 | 实现文件 | 尾像素处理 | 关键指令与调度条件 |
| --- | --- | --- | --- |
| Scalar C | `kernels_c.cc` | 直接循环 | 严格匹配上游定点数位精确参考（MSVC 当前回退此路径，尚未提供对应上游 `row_win.cc` 的 intrinsics 实现） |
| ARM32 NEON | `kernels_neon32.cc` | `_Any_` 包装 | `vld2.8` / `vld3.8` / `vst3.8` / `vst2.8` / `vrhadd.u8`（`kCpuHasNEON`） |
| ARM64 NEON | `kernels_neon64.cc` | `_Any_` 包装 | `ld2` / `ld3` / `st3` / `st2` / `urhadd` / `umull`（`kCpuHasNEON`） |
| ARM64 DotProd | `kernels_neon64_dotprod.cc` | `_Any_` 包装 | 零越界 `ld1` + 4×`tbl` + `udot`（`kCpuHasNeonDotProd`） |
| ARM64 SVE2 | `kernels_sve.h` + `kernels_sve2.cc` | 原生 `whilelt` 谓词 | `ld2b` / `ld3b` / `st3b` / `addhnb` / `urhadd`（`kCpuHasSVE2`，VL 无关） |
| ARMv9 SME | `kernels_sve.h` + `kernels_sme.cc` | 原生 `whilelt` 谓词 | `__arm_locally_streaming` Streaming SVE（`kCpuHasSME`，SVL 128/256/512-bit） |
| x86 SSSE3 | `kernels_x86.cc` | `_Any_` 包装 | `pshufb` / `pmaddubsw` / `pavgb`（`kCpuHasSSSE3`，无 VEX/EVEX 污染） |
| x86 AVX2 | `kernels_x86.cc` | `_Any_` 包装 | `vpshufb` / `vpmaddubsw` / `vpavgb` + `vzeroupper`（`kCpuHasAVX2`） |
| x86_64 AVX-512 | `kernels_x86.cc` | 原生 `k1`–`k7` 掩码 | `vpermb` / `vpermt2b` / `vpdpbusd` / `vpmovwb` + BMI2 `bzhi`/`shlx`（严格校验 `AVX2+AVX512BW+AVX512VL` 及 `VBMI`/`VNNI`；所有支持该组合的 x86_64 处理器架构上均必带 BMI2） |

> **编译器说明**：
> - **GCC / Clang**：支持全部上述 SIMD 后端；未编译的高阶 ISA（例如 GCC 12/13 尚不支持 SME）在单元测试中会明确打印 `skipped (not compiled)`，不会静默回退并虚报通过。
> - **MSVC**：当前暂未提供对应上游 `row_win.cc` 的 C++ intrinsics 实现，自动回退至 `kernels_c.cc` 标量 C 路径。

## 编译与测试

常用 CMake 选项：
- `LYE_BUILD_STATIC=ON|OFF` / `LYE_BUILD_SHARED=ON|OFF`：按需构建静态库（`yuv_ext`）与/或动态库（`yuv_ext_shared`），未显式指定时遵循 `BUILD_SHARED_LIBS`（均未指定时默认同时构建两者）。
- `LYE_LIBYUV_TARGET=<target>`：外部项目单独引入 `libyuv_ext/` 时可注入已有的 `libyuv` CMake 目标（静态 `yuv_ext` 配静态目标，动态 `yuv_ext_shared` 必须配动态目标）。
- `LYE_ENABLE_LIBYUV_UNLIMITED_DATA=OFF|ON`：与上游 `LIBYUV_UNLIMITED_DATA` 对齐（默认 `OFF`）。

```bash
# 1. 本机 x86_64（GCC 或 Clang；可追加 -DLYE_BUILD_SHARED=OFF 做纯静态构建）
cmake -S . -B build-x86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-x86 -j$(nproc)
ctest --test-dir build-x86 --output-on-failure   # 含 static、NV12 与 .so 动态库测试
./build-x86/libyuv_ext/libyuv_ext_bench 100
./build-x86/libyuv_ext/libyuv_ext_nv12_bench 100

# 2. ARM64 交叉编译（Clang 18+ / GCC 15+ 自动启用 NEON + DotProd + SVE2 + SME）
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=clang -DCMAKE_CXX_COMPILER=clang++ \
  -DCMAKE_C_COMPILER_TARGET=aarch64-linux-gnu \
  -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
  -DCMAKE_C_FLAGS="--gcc-toolchain=/usr" -DCMAKE_CXX_FLAGS="--gcc-toolchain=/usr"
cmake --build build-arm64 -j$(nproc)
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max,sve-default-vector-length=16,sme-default-vector-length=64 \
  ./build-arm64/libyuv_ext/libyuv_ext_test
qemu-aarch64 -L /usr/aarch64-linux-gnu -E LD_LIBRARY_PATH=build-arm64/libyuv:build-arm64/libyuv_ext \
  -cpu max ./build-arm64/libyuv_ext/libyuv_ext_shared_test

# 3. ARM32 NEON 交叉编译（qemu-arm 下通过 AT_HWCAP+SetCpuFlags 真实执行 ARM32_NEON 全量内核）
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
