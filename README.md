# libyuv_ext

面向板端视觉（`RGB24`）、灰度处理（`I400`/`J400`）与硬件编码器（`NV12`）场景的 **`libyuv` 补缺扩展库**，与上游 `libyuv` 解耦共存，**零第三方依赖**（仅依赖 C/C++ 标准库与 `libyuv`）。

## 设计原则（严格对齐上游 `libyuv`）

1. **零自创类型与严格 `*Matrix` 命名契约**：
   - 不定义 `ConvertToNV12` / `LyeColorSpace` / `LyePixelFormat` 等封装，也不造 `JNV12`/`JNV21` 或易引发红蓝反色的重复 `RAWTo*Matrix` 接口。
   - **严守“有 `Matrix` 必含色域/范围映射，无 `Matrix` 必不改值域”的唯一契约**：
     - 凡涉及色域转换或量化范围（Limited `[16, 235]` ↔ Full `[0, 255]`）重映射的接口，**一律且仅提供带 `*Matrix` 后缀的完整名称**，显式接收上游 `const libyuv::YuvConstants*` 或 `const libyuv::ArgbConstants*`，**不提供隐式默认 BT.601 的无 `Matrix` 快捷包装**。
     - 凡不带 `*Matrix` 后缀的接口（`libyuv_ext::J400ToRGB24`、`libyuv_ext::I400ToNV12`、`libyuv_ext::UYVYToNV12`、`libyuv_ext::YUY2ToNV12`），只做纯像素重排或拷贝，**绝不改变量化范围**。
   - **直接按偏移读取上游常量结构体**（无任何指针地址查表或内部复制表），天然支持全部上游 `kYuv*`/`kYvu*`/`kArgb*`/`kAbgr*` 常量、用户自定义矩阵，并自动跟随宿主 `libyuv` 的 `LIBYUV_UNLIMITED_DATA` 编译配置（顶层默认 `OFF`，与上游一致）。与上游 `ARGBToNV12Matrix` / `ARGBToI420Matrix` 一致：`RGB24To*Matrix` 的通道字节序与色域范围唯一由 `ArgbConstants*` 决定（`RGB24` 传 `kArgb*`，`RAW` 传 `kAbgr*`，Full Range 传 `kArgbJPEGConstants` / `kAbgrJPEGConstants` 等）。
2. **仅补齐上游缺口或升级为单遍融合 1-step，并严格界定实现分层**：
   - 上游已具备单遍 1-step 实现的接口不作重复包装，直接调用 `libyuv::*`（例如 `UYVY`/`YUY2 -> I400` 同范围直接调用 `libyuv::UYVYToY` / `libyuv::YUY2ToY`，`NV12`/`NV21 -> I400` 直接调用 `libyuv::CopyPlane(src_y, ...)`，`I420 -> I400` 直接调用 `libyuv::I420ToI400`，`I420 -> RGB24` 直接调用 `libyuv::I420ToRGB24Matrix`，`I420 -> NV12` 直接调用 `libyuv::I420ToNV12`，`NV21 -> NV12` 直接调用 `libyuv::NV12ToNV21`，`UYVY <-> YUY2` 直接调用 `libyuv::ARGBShuffle` 并传入完整 16 字节置换表，见下表注记）。
   - 本库及全景表严格按三档实现口径标注，绝不将行级缓冲两步实现混称为真 1-step：
     - **✅ 单遍寄存器融合 1-step（Single-pass register-fused 1-step）**：单遍扫描源数据、零中间缓冲，全部算子在寄存器内融合直出目标平面；
     - **🔹 零中间缓冲分面 1-step（Zero-intermediate-buffer planar 1-step）**：对齐上游 4:2:0（如 `ARGBToNV12`/`ARGBToI420`/`UYVYToI420`）标准范式，零中间缓冲、零堆分配，按平面直写 Y 与 UV/U/V；其中 `RGB24/RAW -> I420/NV12/NV21` 在 ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 上进一步升级为单遍双行寄存器融合核；
     - **⚠️ L1 行级 2-step / 混合单遍（L1-strip 2-step / hybrid）**：包括两类情况——① 本库 `libyuv_ext::RGB24ToYUY2Matrix` / `libyuv_ext::RGB24ToUYVYMatrix` 在 ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 上已升级为单遍零缓冲直写 1-step，其余后端走 8 KB L1 栈上多行缓冲（`width > 4096` 自动堆回退，无整帧 `ARGB` 临时缓冲）；② 上游 `libyuv::NV12ToRGB24Matrix` / `libyuv::NV21ToRGB24Matrix` 在 ARM/LoongArch/WASM/x86_64 AVX-512VBMI（及开启 `LIBYUV_USE_VLSEG` 的 RVV）上为单遍 1-step，但在 x86 SSSE3/AVX2 上走 2 KB L1 `ARGB` 行缓冲（`libyuv/source/row_common.cc`，`MAXTWIDTH=512`），默认 RVV（未开 `LIBYUV_USE_VLSEG`）走 1 KB 栈缓冲（`libyuv/source/row_rvv.cc`，`RVV_MAXTWIDTH=256`）。全平台口径下均如实标注为 `⚠️`。
3. **全平台 SIMD 架构覆盖**：通过 `libyuv::TestCpuFlag(kCpuHas...)` 与上游共享运行时调度，覆盖主流 Arm / x86（含 AVX-VNNI）/ RISC-V / LoongArch / WebAssembly SIMD 后端，全部内核通过 `width = 1..130` 保护页边界验证、多分辨率矩阵测试与位精确对拍（diff = 0）。
4. **按需选择静/动态链接并根绝 ODR**：
   - 通过 `LYE_BUILD_STATIC` / `LYE_BUILD_SHARED`（默认兼容 `BUILD_SHARED_LIBS`，未设置时同时构建两者）和外部目标注入 `LYE_LIBYUV_TARGET` 自由选择链接形态，绝不强制动态链接；
   - 严格保持“静态库 `libyuv_ext.a` 配静态 `libyuv.a`，动态库 `libyuv_ext.so` 配动态 `libyuv.so`”（CMake 显式拒绝将静态 `libyuv` 打包进 `libyuv_ext.so`），与宿主进程共享唯一的 `libyuv::cpu_info_` 全局状态且零 ODR 重复；`libyuv_ext.so` 通过 `-fvisibility=hidden` 精确导出 **19 个 `lye_*` C 符号**，`namespace libyuv_ext` 与其 **1:1 严格对应**且全为头文件 `inline` 包装。
5. **零 C++ 运行时与轻量二进制卫生（对齐上游）**：
   - 库源码（`libyuv_ext/src/`）零 `new`/`delete`、零 C++ 异常与跨调用非平凡析构对象（回退堆分配统一采用纯 C `std::malloc`/`std::free` 64 字节对齐），无需强加 `-fno-exceptions -fno-rtti` 即可保持 **0 个 `__gxx_personality_v0`/`_Unwind_Resume`/`libc++abi`/`libunwind` 依赖**，确保 Android `c++_static` / QNX 7.0 等工具链下动态库极简无膨胀；完整工程与评审门禁见 `AGENTS.md`。

## 9×9 常用格式（72 对）n-step 能力全景表（拆分 `I400` Limited 与 `J400` Full，全名零缩写）

图例（共 72 个非对角转换对，按全平台最保守口径汇总；`I400` / `J400` / `NV12` 三大核心目标全平台 **100% 真 1-step 闭环**，`RGB24` 在 ARM / LoongArch / WASM / AVX-512VBMI 为 **100% 真 1-step**；另注：上游 `I420 -> RGB24/RAW` 在 x86/ARM/LoongArch/WASM 均为真 1-step，仅 RVV 默认未开 `LIBYUV_USE_VLSEG` 时为避开 `vsseg3e8` 慢速而走 1 KB 栈缓冲）：
- **真 1-step（52 对）**：`✅` 单遍融合 1-step（**44 对**）｜ `🔹` 零缓冲分面 1-step（**8 对**；其中 `RGB24/RAW -> I420/NV12/NV21` 在 ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 为单遍双行融合）
- **非 1-step / 混合（20 对）**：`⚠️` L1 行级 2-step / 混合单遍（**8 对**：`RGB24/RAW -> UYVY/YUY2` 4 对在 ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 已升级为单遍零缓冲 1-step；上游 `NV12/NV21 -> RGB24/RAW` 4 对在 ARM/LoongArch/WASM/AVX-512VBMI 为单遍 1-step，在 x86 SSSE3/AVX2 走 2 KB L1 ARGB 行缓冲、默认未开 `LIBYUV_USE_VLSEG` 的 RVV 走 1 KB 栈缓冲）｜ `❌` 暂无 1-step，需上游 2-step 拼装（**12 对**）
- **接口归属标识**：`libyuv::*` = 上游原生接口；`libyuv_ext::*` = 本库新增接口（其中仅 `libyuv_ext::UYVYToNV12` 与 `libyuv_ext::YUY2ToNV12` 与上游同名，为单遍双行融合升级版）。
- **矩阵常量口径**：`kYuv*` 与 `kYvu*` 同属 `const libyuv::YuvConstants*`，`kArgb*` 与 `kAbgr*` 同属 `const libyuv::ArgbConstants*`（常量全名统一以 `Constants` 结尾，见下表注记）。纯亮度转换不涉及色度与红蓝通道顺序，此时 `kYuv*` 与 `kYvu*` 等价、`kArgb*` 与 `kAbgr*` 等价，表内统一列出调用时推荐传入的常量组。

| 源 \ 目标 | `I400` (Limited 16–235) | `J400` (Full 0–255) | `RGB24` (Full BGR) | `RAW` (Full RGB) | `I420` | `NV12` | `NV21` | `UYVY` | `YUY2` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`I400`** | — (`libyuv::CopyPlane`) | ✅ `libyuv_ext::I400ToJ400Matrix` (`kYuv*`) | ✅ `libyuv_ext::I400ToRGB24Matrix` (`kYuv*`) | ✅ `libyuv_ext::I400ToRGB24Matrix` (`kYuv*`) | ✅ `libyuv::I400ToI420` | ✅ `libyuv_ext::I400ToNV12` | ✅ `libyuv::I400ToNV21` | ❌ 经 `I420` | ❌ 经 `I420` |
| **`J400`** | ✅ `libyuv_ext::J400ToI400Matrix` (`kArgb*`) | — (`libyuv::CopyPlane`) | ✅ `libyuv_ext::J400ToRGB24` | ✅ `libyuv_ext::J400ToRGB24` | ✅ `libyuv_ext::J400ToI420Matrix` (`kArgb*`；同范围 Full 目标传 `kArgbJPEGConstants` 或用 `libyuv::I400ToI420`) | ✅ `libyuv_ext::J400ToNV12Matrix` (`kArgb*`；同范围 Full 目标传 `kArgbJPEGConstants` 或用 `libyuv_ext::I400ToNV12`) | ✅ `libyuv_ext::J400ToNV12Matrix` (`kArgb*`，中性 UV=VU=128) | ❌ 经 `I420` | ❌ 经 `I420` |
| **`RGB24`** | ✅ `libyuv_ext::RGB24ToI400Matrix` (`kArgbI601Constants` / `kArgbH709Constants` / `kArgbU2020Constants`) | ✅ `libyuv_ext::RGB24ToI400Matrix` (`kArgbJPEGConstants` / `kArgbF709Constants` / `kArgbV2020Constants`) | — (`libyuv::CopyPlane`) | ✅ `libyuv::RAWToRGB24` | 🔹 `libyuv_ext::RGB24ToI420Matrix` (`kArgb*`) | 🔹 `libyuv_ext::RGB24ToNV12Matrix` (`kArgb*`) | 🔹 `libyuv_ext::RGB24ToNV21Matrix` (`kArgb*`) | ⚠️ `libyuv_ext::RGB24ToUYVYMatrix` (`kArgb*`) | ⚠️ `libyuv_ext::RGB24ToYUY2Matrix` (`kArgb*`) |
| **`RAW`** | ✅ `libyuv_ext::RGB24ToI400Matrix` (`kAbgrI601Constants` / `kAbgrH709Constants` / `kAbgrU2020Constants`) | ✅ `libyuv_ext::RGB24ToI400Matrix` (`kAbgrJPEGConstants` / `kAbgrF709Constants` / `kAbgrV2020Constants`) | ✅ `libyuv::RAWToRGB24` | — (`libyuv::CopyPlane`) | 🔹 `libyuv_ext::RGB24ToI420Matrix` (`kAbgr*`) | 🔹 `libyuv_ext::RGB24ToNV12Matrix` (`kAbgr*`) | 🔹 `libyuv_ext::RGB24ToNV21Matrix` (`kAbgr*`) | ⚠️ `libyuv_ext::RGB24ToUYVYMatrix` (`kAbgr*`) | ⚠️ `libyuv_ext::RGB24ToYUY2Matrix` (`kAbgr*`) |
| **`I420`** | ✅ `libyuv::I420ToI400`（同范围；Full 源压缩用 `libyuv_ext::J400ToI400Matrix`） | ✅ `libyuv_ext::I400ToJ400Matrix` (`src_y`, `kYuv*`) | ✅ `libyuv::I420ToRGB24Matrix` (`kYuv*`) | ✅ `libyuv::I420ToRGB24Matrix` (`v, u, kYvu*`) | — (`libyuv::I420Copy`) | ✅ `libyuv::I420ToNV12` | ✅ `libyuv::I420ToNV21` | ✅ `libyuv::I420ToUYVY` | ✅ `libyuv::I420ToYUY2` |
| **`NV12`** | ✅ `libyuv::CopyPlane`（`src_y` 同范围；Full 源压缩用 `libyuv_ext::J400ToI400Matrix`） | ✅ `libyuv_ext::I400ToJ400Matrix` (`src_y`, `kYuv*`) | ⚠️ `libyuv::NV12ToRGB24Matrix` (`kYuv*`) | ⚠️ `libyuv::NV21ToRGB24Matrix` (`kYvu*`) | ✅ `libyuv::NV12ToI420` | — (`libyuv::NV12Copy`) | ✅ `libyuv::NV12ToNV21` | ❌ 经 `I420` | ❌ 经 `I420` |
| **`NV21`** | ✅ `libyuv::CopyPlane`（`src_y` 同范围；Full 源压缩用 `libyuv_ext::J400ToI400Matrix`） | ✅ `libyuv_ext::I400ToJ400Matrix` (`src_y`, `kYuv*`) | ⚠️ `libyuv::NV21ToRGB24Matrix` (`kYuv*`) | ⚠️ `libyuv::NV12ToRGB24Matrix` (`kYvu*`) | ✅ `libyuv::NV21ToI420` | ✅ `libyuv::NV12ToNV21` | — (`libyuv::NV21Copy`) | ❌ 经 `I420` | ❌ 经 `I420` |
| **`UYVY`** | ✅ `libyuv::UYVYToY`（上游同范围单遍 SIMD） | ✅ `libyuv_ext::UYVYToJ400Matrix` (`kYuv*`) | ✅ `libyuv_ext::UYVYToRGB24Matrix` (`kYuv*`) | ❌ 经 `RGB24` 或 `I420` | 🔹 `libyuv::UYVYToI420` | ✅ `libyuv_ext::UYVYToNV12`（同名融合升级） | ❌ 经 `NV12` 或 `I420` | — (`libyuv::CopyPlane`) | ✅ `libyuv::ARGBShuffle`（16B 置换表，见注记） |
| **`YUY2`** | ✅ `libyuv::YUY2ToY`（上游同范围单遍 SIMD） | ✅ `libyuv_ext::YUY2ToJ400Matrix` (`kYuv*`) | ✅ `libyuv_ext::YUY2ToRGB24Matrix` (`kYuv*`) | ❌ 经 `RGB24` 或 `I420` | 🔹 `libyuv::YUY2ToI420` | ✅ `libyuv_ext::YUY2ToNV12`（同名融合升级） | ❌ 经 `NV12` 或 `I420` | ✅ `libyuv::ARGBShuffle`（16B 置换表，见注记） | — (`libyuv::CopyPlane`) |

> **命名对照与上游宏别名注记**：OpenCV 常用俗称对照——`RGB24` = BGR（内存序 B,G,R）、`RAW` = RGB（内存序 R,G,B）、`YUY2` = YUYV、`I400` = Limited GRAY (`[16, 235]`)、`J400` = Full GRAY (`[0, 255]`)；上游头文件另提供预处理宏别名 `#define RGB24ToRAW RAWToRGB24` 与 `#define J400ToJ420 I400ToI420`。
>
> **所有 YUV ↔ YUV 转换均保持原量化范围**：表中 `I420`、`NV12`、`NV21`、`UYVY`、`YUY2` 互相转换以及 `I400 -> I420/NV12/NV21`、`UYVY/YUY2 -> I400` 均只做像素布局重排或平面拷贝，**不做 Limited ↔ Full 范围重映射**（由上游视频/相机流的元数据决定范围，绝不暗中改变数值）。
>
> **`UYVY <-> YUY2` 使用 `libyuv::ARGBShuffle` 的正确写法（必须 16 字节置换表）**：
> ```cpp
> // libyuv::ARGBShuffleRow_NEON / SSSE3 / AVX2 会一次性加载 16 字节置换表；
> // 只传 4 字节 {1, 0, 3, 2} 会越界读 12 字节并破坏后 3 组像素！
> static const uint8_t kSwap422Shuffler[16] = {
>     1, 0, 3, 2,  5, 4, 7, 6,  9, 8, 11, 10,  13, 12, 15, 14};
> libyuv::ARGBShuffle(src_422, src_stride_422, dst_422, dst_stride_422,
>                     kSwap422Shuffler, (width + 1) / 2, height);
> ```
>
> **上游 `libyuv` 官方 Color Space / Range 约定与板端/回灌一致性说明**：
> - **严格区分 `I400` 与 `J400`**：对齐上游 `libyuv/docs/formats.md`——`I400` 为 Limited Range 亮度 `[16, 235]`，`J400` 为 Full Range 亮度 `[0, 255]`。
> - **消除板端推理与离线训练/视频回灌的范围漂移**：当 ISP/Sensor 输出 Limited Range `UYVY` / `NV12` 时，离线视频链路（`UYVY → NV12 → H.264 (默认 Limited) → FFmpeg/libswscale → BGR → GRAY`）会把 `[16, 235]` 展开为 `[0, 255]`。板端直接调用单遍 1-step `libyuv_ext::UYVYToJ400Matrix(..., &kYuvI601Constants)` / `libyuv_ext::I400ToJ400Matrix(nv12_y, ..., &kYuvI601Constants)` 即可零中间缓冲输出与训练/回灌完全对齐的 `[0, 255]` `J400`（数学上与上游 `I400ToARGB` / `YPixel` 位精确一致）；若输入本就是 Full Range，传入 `kYuvJPEGConstants` / `kYuvF709Constants` / `kYuvV2020Constants` 将自动按字段值识别并走零乘法直通快路径。
> - **Full 灰度 → Limited 编码器输入（`libyuv_ext::J400ToI400Matrix` / `libyuv_ext::J400ToNV12Matrix` / `libyuv_ext::J400ToI420Matrix`）**：接受上游 `const libyuv::ArgbConstants*`，按单通道中性灰公式 `((y * (kRGBToY[0]+kRGBToY[1]+kRGBToY[2]) + kAddY[0]) >> 8)` 与 `libyuv_ext::RGB24ToI400Matrix` 在中性灰上保持位精确一致——传入 `kArgbI601Constants` / `kArgbH709Constants` / `kArgbU2020Constants` 映射 `[0, 255] → [16, 235]`，传入 `kArgbJPEGConstants` / `kArgbF709Constants` / `kArgbV2020Constants` 自动走零乘法直通快路径；`I400ToJ400Matrix` 与 `J400ToI400Matrix` 均支持原地转换（`src_y == dst_y && src_stride_y == dst_stride_y` 且 `height > 0`）。
> - **彩色与灰度互转的 Matrix 含义**：
>   - **灰度 → `RGB24` 或 YUV → `J400`（纯亮度范围映射）**：灰度不含色度或仅抽取 Y 通道，矩阵的色度权重不参与计算，因此 `I601` / `H709`（以及 `2020` 的微差）主要体现量化范围（Limited vs Full）；
>   - **`RGB24`/`RAW` → `I400`/`J400`（同时依赖 Color Space 与 Range）**：彩色求亮度 $Y = (w_R R + w_G G + w_B B + \mathrm{add}_Y) \gg 8$ 的三原色权重随色域（BT.601 / BT.709 / BT.2020）变化，范围与偏置随 Limited（`kArgbI601Constants` / `kArgbH709Constants` / `kArgbU2020Constants`）vs Full（`kArgbJPEGConstants` / `kArgbF709Constants` / `kArgbV2020Constants`）变化（`RAW` 对应 `kAbgr*Constants`），均由传入的 `ArgbConstants*` 统一决定。

## 导出接口全景表（19 个 `lye_*` C ABI 符号，与 `libyuv_ext::*` 1:1 严格对应）

### A. 无 `Matrix` 后缀（4 个：纯像素重排 / 同范围拷贝，绝不改变值域）

| C++ 接口（`libyuv_ext::*`） | C ABI 符号 | 与上游 `libyuv` 关系 | 实现分层与说明 |
| --- | --- | --- | --- |
| `libyuv_ext::J400ToRGB24` | `lye_J400ToRGB24` | 新增（补上游缺失） | ✅ 单遍寄存器融合 1-step（Full Range 0–255 灰度直出 RGB24/RAW） |
| `libyuv_ext::I400ToNV12` | `lye_I400ToNV12` | 新增（补上游缺失，对齐 `libyuv::I400ToNV21`） | ✅ 单遍 1-step（同范围复制 Y + 填中性 UV=128，支持 `dst_y == nullptr`） |
| `libyuv_ext::UYVYToNV12` | `lye_UYVYToNV12` | **同名融合升级**（替换上游双遍读源） | ✅ 单遍双行寄存器融合 1-step（1 遍加载两行 UYVY 直出 `dst_y0`/`dst_y1`/`dst_uv`） |
| `libyuv_ext::YUY2ToNV12` | `lye_YUY2ToNV12` | **同名融合升级**（替换上游双遍读源） | ✅ 单遍双行寄存器融合 1-step（1 遍加载两行 YUY2 直出 `dst_y0`/`dst_y1`/`dst_uv`） |

### B. 带 `*Matrix` 且接收 `const libyuv::YuvConstants*`（6 个：全部新增，无上游同名冲突）

| C++ 接口（`libyuv_ext::*`） | C ABI 符号 | 常量参数 | 实现分层与说明 |
| --- | --- | --- | --- |
| `libyuv_ext::YUY2ToRGB24Matrix` | `lye_YUY2ToRGB24Matrix` | `const libyuv::YuvConstants*`（仅传 `kYuv*`） | ✅ 单遍寄存器融合 1-step |
| `libyuv_ext::UYVYToRGB24Matrix` | `lye_UYVYToRGB24Matrix` | `const libyuv::YuvConstants*`（仅传 `kYuv*`） | ✅ 单遍寄存器融合 1-step |
| `libyuv_ext::I400ToRGB24Matrix` | `lye_I400ToRGB24Matrix` | `const libyuv::YuvConstants*` | ✅ 单遍寄存器融合 1-step（Full 常量自动零乘法直通，超界自定义矩阵自动标量兜底） |
| `libyuv_ext::I400ToJ400Matrix` | `lye_I400ToJ400Matrix` | `const libyuv::YuvConstants*` | ✅ 单遍寄存器融合 1-step（支持 `I420`/`NV12`/`NV21` Y 平面与原地操作，Full 常量直通） |
| `libyuv_ext::UYVYToJ400Matrix` | `lye_UYVYToJ400Matrix` | `const libyuv::YuvConstants*` | ✅ 单遍寄存器融合 1-step（抽 Y + 范围映射，Full 常量自动零乘法抽 Y） |
| `libyuv_ext::YUY2ToJ400Matrix` | `lye_YUY2ToJ400Matrix` | `const libyuv::YuvConstants*` | ✅ 单遍寄存器融合 1-step（抽 Y + 范围映射，Full 常量自动零乘法抽 Y） |

### C. 带 `*Matrix` 且接收 `const libyuv::ArgbConstants*`（9 个：全部新增，无上游同名冲突）

| C++ 接口（`libyuv_ext::*`） | C ABI 符号 | 常量参数 | 实现分层与说明 |
| --- | --- | --- | --- |
| `libyuv_ext::RGB24ToI400Matrix` | `lye_RGB24ToI400Matrix` | `const libyuv::ArgbConstants*` | ✅ 单遍寄存器融合 1-step（`kArgb*`=`RGB24`，`kAbgr*`=`RAW`，`kArgbJPEGConstants`/`kArgbF709Constants`/`kArgbV2020Constants` 等 Full 常量输出 `J400`） |
| `libyuv_ext::J400ToI400Matrix` | `lye_J400ToI400Matrix` | `const libyuv::ArgbConstants*` | ✅ 单遍寄存器融合 1-step（支持原地操作，Full 常量零乘法直通） |
| `libyuv_ext::J400ToNV12Matrix` | `lye_J400ToNV12Matrix` | `const libyuv::ArgbConstants*` | ✅ 单遍 1-step（映射 Y + 填中性 UV=128，NV12/NV21 通用，支持 `dst_y == nullptr`） |
| `libyuv_ext::J400ToI420Matrix` | `lye_J400ToI420Matrix` | `const libyuv::ArgbConstants*` | ✅ 单遍 1-step（映射 Y + 填中性 U=V=128，支持 `dst_y == nullptr`） |
| `libyuv_ext::RGB24ToI420Matrix` | `lye_RGB24ToI420Matrix` | `const libyuv::ArgbConstants*` | 🔹 零缓冲分面 1-step（ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 升级为单遍双行融合核） |
| `libyuv_ext::RGB24ToNV12Matrix` | `lye_RGB24ToNV12Matrix` | `const libyuv::ArgbConstants*` | 🔹 零缓冲分面 1-step（ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 升级为单遍双行融合核） |
| `libyuv_ext::RGB24ToNV21Matrix` | `lye_RGB24ToNV21Matrix` | `const libyuv::ArgbConstants*` | 🔹 零缓冲分面 1-step（ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 升级为单遍双行融合核） |
| `libyuv_ext::RGB24ToYUY2Matrix` | `lye_RGB24ToYUY2Matrix` | `const libyuv::ArgbConstants*` | ⚠️ ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 单遍零缓冲 1-step；其余 8 KB L1 行级 2-step（`width > 4096` 堆回退） |
| `libyuv_ext::RGB24ToUYVYMatrix` | `lye_RGB24ToUYVYMatrix` | `const libyuv::ArgbConstants*` | ⚠️ ARM64 NEON 与 x86_64 AVX2 / AVX-VNNI 单遍零缓冲 1-step；其余 8 KB L1 行级 2-step（`width > 4096` 堆回退） |

## 仓库结构

```text
.
├── AGENTS.md                            # 工程开发、二进制卫生与提交前评审门禁规范
├── CMakeLists.txt                       # 顶层构建：LYE_ENABLE_LIBYUV_UNLIMITED_DATA 默认 OFF（对齐上游 LIBYUV_UNLIMITED_DATA）
├── cmake/
│   ├── bridge_upstream_libyuv.cmake     # 旧版 ARM64 工具链上游 libyuv 构建期无侵入桥接（保持 libyuv/ 0 修改）
│   ├── toolchain-aarch64.cmake          # ARM64 (AArch64) 交叉编译工具链
│   ├── toolchain-armhf.cmake            # ARM32 (ARMv7-A NEON) 交叉编译工具链
│   ├── toolchain-riscv64.cmake          # RISC-V 64 (RVV 1.0, -march=rv64gcv) 交叉编译工具链
│   ├── toolchain-loongarch64.cmake      # LoongArch64 (LSX/LASX) 交叉编译工具链
│   └── toolchain-wasm32-wasi.cmake      # WebAssembly SIMD128 (wasm32-wasi, -msimd128) 工具链
├── patches/
│   └── libyuv-arm64-legacy-toolchain.patch  # 构建目录内按需应用的旧 ARM64 工具链上游补丁（保留完整 NEON/DotProd）
├── scripts/
│   └── check_upstream_patch.sh          # 上游 libyuv 升级门禁（补丁洁净度、语义不变量与双档编译验证）
├── libyuv/                              # git submodule -> tsinaroiny/libyuv（保持 100% 干净）
└── libyuv_ext/
    ├── CMakeLists.txt                   # LYE_BUILD_STATIC/SHARED、LYE_LIBYUV_TARGET、全 ISA 探测
    ├── libyuv_ext.map                   # ELF 动态库符号版本脚本（仅导出 lye_*）
    ├── include/libyuv_ext/
    │   ├── export.h                     # LYE_API 导出宏
    │   ├── convert_i400.h               # I400/J400 与 UYVY/YUY2 灰度单遍 1-step 接口（lye_* C ABI + 1:1 inline C++）
    │   ├── convert_rgb24.h              # RGB24 补缺接口（lye_* C ABI + 1:1 inline C++）
    │   ├── convert_nv12.h               # NV12 补缺与融合升级接口（含 J400ToNV12Matrix，lye_* C ABI + 1:1 inline C++）
    │   └── libyuv_ext.h                 # 总入口头文件（对应 libyuv.h）
    ├── src/
    │   ├── kernels.h                    # 上游常量布局 static_assert、统一派生宏 LYE_ENABLE_* 与行核声明
    │   ├── kernels_any.cc               # 统一定宽 SIMD 尾像素 _Any_ 与 AVX2->SSSE3 降档宏模板
    │   ├── kernels_c.cc                 # 标量 C 参考实现
    │   ├── kernels_neon32.cc            # ARM32 NEON 汇编内核（-mfpu=neon，标量 lane 乘法 + 16px 展开 + 零 callee-saved 溢出）
    │   ├── kernels_neon64.cc            # ARM64 NEON 汇编内核（2x/4x 展开 + RGB24->NV12/I420/YUY2/UYVY 与 UYVY/YUY2->NV12 单遍融合）
    │   ├── kernels_neon64_dotprod.cc    # ARM64 DotProd (Y + UV 乘加密集内核)
    │   ├── kernels_neon64_i8mm.cc       # ARM64 I8MM (UV usdot + st2 内核)
    │   ├── kernels_sve.h                # SVE2 / SME 共享的 __arm_streaming_compatible 内核
    │   ├── kernels_sve2.cc              # ARM64 SVE2 入口（-march=armv8.5-a+sve2）
    │   ├── kernels_sme.cc               # ARMv9 SME (__arm_locally_streaming) 入口
    │   ├── kernels_x86.cc               # GCC/Clang x86 SSSE3 / AVX2 / AVX-VNNI + x86_64 AVX-512 内核
    │   ├── kernels_win.cc               # MSVC / -DLIBYUV_ENABLE_ROWWIN x86 SSSE3 / AVX2 intrinsics 内核
    │   ├── kernels_rvv.cc               # RISC-V RVV 1.0 intrinsics 内核（原生 vsetvl 尾处理）
    │   ├── kernels_lsx.cc               # LoongArch64 LSX (128-bit) 内联汇编内核（-mlsx）
    │   ├── kernels_lasx.cc              # LoongArch64 LASX (256-bit) 内联汇编内核（-mlasx）
    │   ├── kernels_wasm.cc              # WebAssembly SIMD128 intrinsics 内核（-msimd128）
    │   ├── convert_i400.cc              # I400/J400/UYVY/YUY2 灰度范围映射调度器（含 J400ToI420Matrix）
    │   ├── convert_rgb24.cc             # RGB24 补缺函数多 ISA 调度器
    │   └── convert_nv12.cc              # NV12 补缺与单遍融合 UYVYToNV12 / YUY2ToNV12 调度器
    └── test/
        ├── test_isa_tiers.h             # 编译期 + 运行时 ISA 档位核验与硬件 PROT_NONE 保护页封装
        ├── test_c_abi.c                 # 严格 C11 纯 C ABI 兼容测试（覆盖全部 19 个 lye_* 符号）
        ├── test_convert_rgb24.cc        # RGB24 全 ISA / 12 矩阵 / 自定义矩阵 / 保护页 / 多分辨率矩阵测试
        ├── test_convert_nv12.cc         # NV12 + I400/J400 全 ISA / 保护页 / 多分辨率矩阵测试
        ├── bench_convert_rgb24.cc       # 多分辨率 & 多 ISA 档位 RGB24 基准测试（支持 --res / --tier all）
        └── bench_convert_nv12.cc        # 多分辨率 & 多 ISA 档位 NV12/I400/J400 基准测试（支持 --res / --tier all）
```

## SIMD 架构覆盖矩阵（15 大加速后端 + Scalar C，对齐上游 `libyuv`）

| 架构 / 扩展 | 实现文件 | 尾像素处理 | 关键指令、宏控与验证深度 |
| --- | --- | --- | --- |
| Scalar C | `kernels_c.cc` | 直接循环 | 严格匹配上游定点数位精确参考（全架构兜底） |
| x86 SSSE3 (GCC/Clang) | `kernels_x86.cc` | `kernels_any.cc` | `pshufb` / `pmaddubsw` / `pavgb`（`kCpuHasSSSE3`，0 条 VEX/EVEX 泄露；**真机实测**） |
| x86 AVX2 (GCC/Clang) | `kernels_x86.cc` | `kernels_any.cc`（降档至 SSSE3） | `vpshufb` / `vpmaddubsw` / `vpavgb` + `RGB24To{NV12,I420,YUY2,UYVY}Row` 单遍融合 + `vzeroupper`（`kCpuHasAVX2`；**真机实测**） |
| x86 AVX-VNNI (GCC/Clang) | `kernels_x86.cc` | `kernels_any.cc`（降档至 SSSE3） | `%{vex%} vpdpbusd`（0 条 EVEX 泄露、`kCpuHasAVXVNNI`、CMake 自动探测），覆盖 `RGBToY`/`RGBToUV`/`RGBToNV12UV` 及 64-bit `RGB24To{NV12,I420,YUY2,UYVY}Row` 单遍融合（Intel 13th Gen **真机实测**） |
| x86_64 AVX-512 (BW/VBMI/VNNI) | `kernels_x86.cc` | 原生 `k1`–`k7` 掩码 | `vpermb` / `vpermt2b` / `vpdpbusd` / `vpmovwb` + BMI2 `bzhi`（严格校验 `AVX2+AVX512BW+AVX512VL` 及 `VBMI`/`VNNI`；**真机实测**） |
| x86 SSSE3 / AVX2 (MSVC / ROWWIN) | `kernels_win.cc` | `kernels_any.cc` | `<tmmintrin.h>` / `<immintrin.h>` 全 17 算子 intrinsics，支持 `-DLIBYUV_ENABLE_ROWWIN`（Linux Clang + ASan/UBSan **真机实测**；MSVC 路径语义对齐） |
| ARM32 NEON | `kernels_neon32.cc` | `kernels_any.cc` | `vld2.8`/`vld3.8`/`vst3.8`/`vst2.8`/`vrhadd.u8` + `vmul/vmla.s16 d6/d7[lane]` + 16-px 展开 + 零 callee-saved 溢出 + 双行 `pld`（`kCpuHasNEON`；**真机实测**） |
| ARM64 NEON | `kernels_neon64.cc` | `kernels_any.cc` | 2×/4× 展开 `ld2`/`ld3`/`ld4`/`st3{16b}`/`st4{16b}`/`st2`/`urhadd`/`umull` + `RGB24To{NV12,I420,YUY2,UYVY}Row` 与 `{UYVY,YUY2}ToNV12Row` 单遍融合 + 双行 `prfm` + 全文件零 `v8`–`v15` 压栈（`kCpuHasNEON`；**真机实测**） |
| ARM64 DotProd | `kernels_neon64_dotprod.cc` | `kernels_any.cc` | 2× 展开 `RGBToY` (`udot`) + `RGBToNV12UV`/`RGBToUV`（`sdot` 偏置折叠 + 双行 `prfm`，零 `v8`–`v15`；4:2:0 偶数行优先走更快的融合 `NEON` 核，单行 `RGB24->I400` 与奇数底行直达 `DotProd`，且 2-row 路径已做行核直测与保护页验证；**真机实测**） |
| ARM64 I8MM | `kernels_neon64_i8mm.cc` | `kernels_any.cc` | 2× 展开 `usdot` + `st2` + 双行 `prfm`，零 `v8`–`v15`（`-march=armv8.2-a+i8mm`，`kCpuHasNeonI8MM`；4:2:0 偶数行优先走更快的融合 `NEON` 核，奇数底行直达 `I8MM`，且 2-row 路径已做行核直测与保护页验证；**真机实测**） |
| ARM64 SVE2 | `kernels_sve.h` + `kernels_sve2.cc` | 原生 `whilelt` 谓词 | `ld2b` / `ld3b` / `st3b` / `addhnb` / `urhadd`（`kCpuHasSVE2`，VL 128/256/512-bit；QEMU 仿真验功能与保护页） |
| ARMv9 SME | `kernels_sve.h` + `kernels_sme.cc` | 原生 `whilelt` 谓词 | `__arm_locally_streaming` Streaming SVE（`kCpuHasSME`，SVL 128/256/512-bit；QEMU 仿真验功能与保护页） |
| RISC-V RVV 1.0 | `kernels_rvv.cc` | 原生 `vsetvl` | `<riscv_vector.h>` `vlseg2/3` / `vsseg3` / `vwmaccu`（`-march=rv64gcv`，`kCpuHasRVV`，VLEN 128/256/512-bit；QEMU 仿真验功能与保护页） |
| LoongArch64 LSX | `kernels_lsx.cc` | `kernels_any.cc` | 128-bit `vshuf.b` / `vmaddwev/wod` / `vavgr.bu`（`-mlsx`，`kCpuHasLSX`，0 条 LASX 泄露；QEMU 仿真验功能与保护页） |
| LoongArch64 LASX | `kernels_lasx.cc` | `kernels_any.cc` | 256-bit `xvshuf.b` / `xvmaddwev/wod` / `xvavgr.bu`（`-mlasx`，`kCpuHasLASX`；QEMU 仿真验功能与保护页） |
| WebAssembly SIMD128 | `kernels_wasm.cc` | `kernels_any.cc` | `<wasm_simd128.h>` `i8x16_swizzle` / `i16x8_extmul` / `u8x16_avgr`（`-msimd128`，`kCpuHasWASMSIMD`；Node `node:wasi` 仿真验功能与边界哨兵） |

> **验证分层诚实说明**：
> - **真机性能实测**：
>   - **x86_64**（SSSE3 / AVX2 / **AVX-VNNI** / AVX-512BW / AVX-512VBMI / AVX-512VNNIVBMI 及 Clang `-DLIBYUV_ENABLE_ROWWIN`、ASan/UBSan）；
>   - **ARM64**（Apple M2 Pro macOS：`NEON` / `NEON_DotProd` / `NEON_I8MM` + ASan/UBSan；高通 SA8295P Android 12 & QNX 7.1.0、SA8155P Android 11 & QNX 7.0.X：`NEON` / `NEON_DotProd`，大小核绑核实测）；
>   - **ARM32**（SigmaStar Cortex-A53 Linux：`ARM32_NEON`）。
> - **导出符号与二进制卫生门禁核验**（macOS Clang / Linux GCC & Clang / Android NDK r25c / SigmaStar GCC 9.1 / QNX 7.0 & 7.1）：动态库严格仅导出 **19 个 `lye_*` C 符号**，静态库 0 C++ 运行时符号，ARM64 0 `d8`–`d15` 压栈，ARM32 0 `vpush` 溢出。
> - **仿真功能验证**：ARM64 SVE2 / SME、RISC-V RVV、LoongArch64（LSX / LASX）与 WebAssembly SIMD128 当前在 QEMU / Node WASI 下完成 100% 位精确与边界保护验证；**仿真仅验功能与保护页，性能基准已就绪待目标真机实测**（绝不以仿真耗时冒充真机性能）。
> - **旧版 ARM64 工具链兼容（QNX 7.0/7.1、Android NDK r21e、Linaro GCC 7.3）**：上游 `libyuv` 硬编码了 `-march=armv8.2-a+dotprod+i8mm` 与 `-march=armv8.5-a+i8mm+sve2` 及源码级 `+dotprod+i8mm` pragma。顶层 `CMakeLists.txt` 已通过 `cmake/bridge_upstream_libyuv.cmake` 自动探测编译器能力：现代工具链（macOS Clang、NDK r25c+、GCC 11+）零开销直编 `libyuv/`；旧版 ARM64 工具链自动在构建目录（`<build>/_lye_libyuv_compat`）内应用 `patches/libyuv-arm64-legacy-toolchain.patch`，**保持 `libyuv/` 子模块 0 修改**的同时为上游 `libyuv` 完整保留 ARM64 `NEON`（QNX 7.0）或 `NEON + DotProd`（QNX 7.1 / NDK r21e / Linaro GCC 7.3），无需外部 wrapper 脚本。另注：上游 `libyuv/source/cpu_id.cc` 在 `__QNX__` 路径当前仅默认置位 `kCpuHasNEON`（不探测 `DotProd`）；基准程序在 `__QNX__` 下自动使用硬件 `ClockCycles()` 规避 QNX 7.0 `steady_clock` 1 ms tick 量化。
> - 未编译的高阶 ISA（如 GCC 12/13 不支持 SME 或显式 `-DLIBYUV_DISABLE_*=1`）在单测中会透明打印 `skipped (not compiled)`，杜绝假阳性 PASS。

## 编译、测试与多分辨率基准

常用 CMake 选项：
- `LYE_BUILD_STATIC=ON|OFF` / `LYE_BUILD_SHARED=ON|OFF`：按需构建静态库（`yuv_ext`）与/或动态库（`yuv_ext_shared`），未显式指定时遵循 `BUILD_SHARED_LIBS`（均未指定时默认同时构建两者）。
- `LYE_LIBYUV_TARGET=<target>`：外部项目单独引入 `libyuv_ext/` 时可注入已有的 `libyuv` CMake 目标（静态 `yuv_ext` 配静态目标，动态 `yuv_ext_shared` 必须配动态目标）。
- `LYE_ENABLE_LIBYUV_UNLIMITED_DATA=OFF|ON`：与上游 `LIBYUV_UNLIMITED_DATA` 对齐（默认 `OFF`）。
- `LYE_BRIDGE_UPSTREAM_LEGACY_ARM64=ON|OFF`：当检测到旧版 AArch64 编译器不支持 `+i8mm`/`+dotprod` 时，是否在构建目录内透明应用 `patches/libyuv-arm64-legacy-toolchain.patch` 以保住上游 `NEON`/`DotProd` 并保持 `libyuv/` 0 修改（默认 `ON`）。
- `LYE_ALLOW_UPSTREAM_SCALAR_FALLBACK=OFF|ON`：当未来上游大幅改版导致上述补丁暂未适配时，是否允许显式将上游 `libyuv` 降级为标量 C（`libyuv_ext` 仍启用 `NEON`/`DotProd`）；默认 `OFF`，防止静默性能退化。
- 上游原生 CMake ISA 禁用选项（直接传给 `cmake`）：`-DLIBYUV_DISABLE_LSX=ON` / `-DLIBYUV_DISABLE_LASX=ON` / `-DLIBYUV_DISABLE_WASMSIMD=ON`。
- C/C++ 编译器预处理宏开关（**必须通过 `-DCMAKE_C_FLAGS="..." -DCMAKE_CXX_FLAGS="..."` 传入**，直接传给 `cmake -D...` 无效）：
  - 禁用指定后端：`-DLIBYUV_DISABLE_X86=1` / `-DLIBYUV_DISABLE_NEON=1` / `-DLIBYUV_DISABLE_SVE=1` / `-DLIBYUV_DISABLE_SME=1` / `-DLIBYUV_DISABLE_RVV=1`
  - 启用 `kernels_win.cc` intrinsics 后端：`-DLIBYUV_ENABLE_ROWWIN`

```bash
# 1. 本机 x86_64（GCC / Clang；如需测 kernels_win.cc intrinsics，配置时追加：
#    -DCMAKE_C_FLAGS="-DLIBYUV_ENABLE_ROWWIN" -DCMAKE_CXX_FLAGS="-DLIBYUV_ENABLE_ROWWIN"）
cmake -S . -B build-x86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-x86 -j$(nproc)
ctest --test-dir build-x86 --output-on-failure
# 多分辨率（覆盖 DMS/OMS 典型 ROI 80x40..640x544 + 720p/1080p/5MP 共 15 档）× 全 ISA 档位基准：
# 异构大小核平台请绑定目标核执行（Linux/Android: taskset；QNX: on -C <core>；macOS E 核: taskpolicy -b）
./build-x86/libyuv_ext/libyuv_ext_bench --iters 60 --tier all
./build-x86/libyuv_ext/libyuv_ext_nv12_bench --iters 60 --tier all
# 或指定单分辨率与档位：
./build-x86/libyuv_ext/libyuv_ext_bench --res 2592x1800 --tier AVX2 --iters 100

# 2. ARM64（Clang 18+ 启用 NEON + DotProd + I8MM + SVE2 + SME）
cmake -S . -B build-arm64 -DCMAKE_BUILD_TYPE=Release \
  -DCMAKE_SYSTEM_NAME=Linux -DCMAKE_SYSTEM_PROCESSOR=aarch64 \
  -DCMAKE_C_COMPILER=clang-18 -DCMAKE_CXX_COMPILER=clang++-18 \
  -DCMAKE_C_COMPILER_TARGET=aarch64-linux-gnu -DCMAKE_CXX_COMPILER_TARGET=aarch64-linux-gnu \
  -DCMAKE_C_FLAGS="--gcc-toolchain=/usr" -DCMAKE_CXX_FLAGS="--gcc-toolchain=/usr"
cmake --build build-arm64 -j$(nproc)
qemu-aarch64 -L /usr/aarch64-linux-gnu -cpu max,sve-default-vector-length=16,sme-default-vector-length=64 \
  ./build-arm64/libyuv_ext/libyuv_ext_test

# 3. ARM32 NEON
cmake -S . -B build-arm32 -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-armhf.cmake
cmake --build build-arm32 -j$(nproc)
qemu-arm -L /usr/arm-linux-gnueabihf ./build-arm32/libyuv_ext/libyuv_ext_test

# 4. RISC-V 64 RVV 1.0
cmake -S . -B build-rvv -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-riscv64.cmake
cmake --build build-rvv -j$(nproc)
qemu-riscv64 -L /usr/riscv64-linux-gnu -cpu rv64,v=true,vlen=256 ./build-rvv/libyuv_ext/libyuv_ext_test

# 5. LoongArch64 LSX + LASX
cmake -S . -B build-la -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-loongarch64.cmake
cmake --build build-la -j$(nproc)
qemu-loongarch64 -L /usr/loongarch64-linux-gnu -cpu max ./build-la/libyuv_ext/libyuv_ext_test

# 6. WebAssembly SIMD128 (wasm32-wasi)
cmake -S . -B build-wasm -DCMAKE_BUILD_TYPE=Release -DCMAKE_TOOLCHAIN_FILE=cmake/toolchain-wasm32-wasi.cmake
cmake --build build-wasm -j$(nproc)
node -e 'const fs=require("fs"),{WASI}=require("wasi");const w=new WASI({version:"preview1"});WebAssembly.instantiate(fs.readFileSync(process.argv[1]),w.getImportObject()).then(r=>w.start(r.instance));' \
  build-wasm/libyuv_ext/libyuv_ext_test.wasm
```

## 同步上游 libyuv 更新

```bash
git -C libyuv fetch origin main
git -C libyuv checkout origin/main
./scripts/check_upstream_patch.sh
cmake -S . -B build-x86 -DCMAKE_BUILD_TYPE=Release
cmake --build build-x86 -j$(nproc) && ctest --test-dir build-x86 --output-on-failure
git add libyuv && git commit -m "chore: bump libyuv submodule"
```
