# libyuv_ext 工程开发与评审规范

本规范适用于 `libyuv_ext` 仓库内的全部代码修改、代码评审与发布验证。

## 1. 上游对齐与零侵入红线

- **上游子模块零修改**：`libyuv/` 为独立 git submodule，任何任务中严禁修改其内容。对不支持 `+i8mm`/`+sve2`/`+dotprod` 的旧版 AArch64 工具链（QNX 7.0 GCC 5.4、QNX 7.1 GCC 8.3、Android NDK r21e、Linaro GCC 7.3），统一由顶层 `cmake/bridge_upstream_libyuv.cmake` 在构建目录内透明暂存并应用 `patches/libyuv-arm64-legacy-toolchain.patch` 弥合编译错误，源树 `libyuv/` 始终保持 0 修改。同步升级 `libyuv/` 子模块后若旧工具链补丁失配，应更新 `patches/libyuv-arm64-legacy-toolchain.patch`（而非直接修改 `libyuv/`）。
- **不自创格式与类型**：不新增业务枚举或包装类；所有 `*Matrix` 接口直接按偏移读取上游 `const struct YuvConstants*` / `const struct ArgbConstants*`（自动兼容 `LIBYUV_UNLIMITED_DATA` 与自定义矩阵）；格式命名严格对齐上游（`RGB24`/`RAW`/`YUY2`/`UYVY`/`I400`/`J400`/`NV12`/`NV21`/`I420`）。
- **复用上游运行时探测**：通过 `libyuv::TestCpuFlag(kCpuHas...)` 与 `LIBYUV_DISABLE_*` 开关对齐上游，所有架构启用条件统一经 `libyuv_ext/src/kernels.h` 中的 `LYE_ENABLE_*` 派生，严禁在各源文件中分散手写条件宏。
- **诚实标注 1-step 口径**：严格区分“单遍寄存器融合 1-step / 零缓冲分面 1-step / L1 行级 2-step”，禁止将行级缓冲两步实现宣传为单遍 1-step。

## 2. 零 C++ 运行时与二进制体积红线（对齐上游 `libyuv`）

- **库源码禁 C++ 异常与堆 RAII 运行时**：`libyuv_ext/src/` 下全部目标文件（不含 `test/`）**禁止**使用 `new`/`delete`、`try`/`catch`/`throw`、`dynamic_cast`/`typeid`、STL 容器/流（`<memory>`/`<new>`/`<vector>`/`<string>` 等），也**禁止**声明跨越外部函数或函数指针调用的非平凡析构局部对象（如 `std::unique_ptr` 或自定义析构 guard）。
- **纯 C 回退堆分配**：确需超大宽度回退堆缓冲时，统一采用与上游 `align_buffer_64` / `free_aligned_buffer_64` 一致的纯 C `std::malloc` / `std::free`（64 字节对齐、配整数溢出守卫，且分配后到 `std::free` 间保持单出口防泄漏）。
- **不强行改写全局异常开关**：与上游 `libyuv/CMakeLists.txt` 一致，不在 `libyuv_ext/CMakeLists.txt` 强制附加 `-fno-exceptions -fno-rtti`，而是靠源码本身做到零 C++ 运行时符号依赖（兼容 AOSP 等显式传入 `-fexceptions` 的外部构建系统）。
- **静态/动态库符号门禁**：
  - `libyuv_ext/src/` 编译出的全部 `.o` 与 `libyuv_ext.a` 在 `nm -u` 下必须保持 **0 个** `__gxx_personality_v0`、`_Unwind_Resume`、`_Zn*`（`operator new`）、`_Zd*`（`operator delete`）、`__cxa_*`、`__cxa_demangle` 引用，避免在 Android NDK（`ANDROID_STL=c++_static`）下静态链入 ~175 KB `libc++abi`/`libunwind`/`itanium_demangle` 或在 QNX 7.0 下链入 ~28 KB `libgcc` unwind。
  - 动态库 `libyuv_ext.so` / `libyuv_ext.dylib` 严格使用 `-fvisibility=hidden`（ELF 平台配 `-Wl,--exclude-libs,ALL` + `libyuv_ext/libyuv_ext.map`），仅导出规定的 15 个 `lye_*` C 符号；严禁将静态 `libyuv.a` 打包进 `libyuv_ext.so`。

## 3. 宏与代码卫生红线

- **严禁静默重复 `#define`**：C++ 预处理规则（`[cpp.replace]`）允许宏体完全一致的 `#define` 重复定义且 `-Wall -Wextra -Wpedantic -Werror` 不会报警。凡修改 `kernels_any.cc` 或含大量宏定义的文件，提交前必须执行自动化扫描，确认无任何非 `#if/#else` 互斥分支内的同名宏重复定义。
- **严格零警告与溢出防御**：`libyuv_ext/src/` 在 GCC/Clang 下必须通过 `-Wall -Wextra -Wpedantic -Wconversion -Wsign-conversion -Werror`（MSVC `/W4 /WX`），并严防 `INT_MIN` 取负、`stride * 2` 或 `width * bpp` 有符号 `int` 溢出。

## 4. SIMD 汇编与微架构规范

- **寄存器与指令编码隔离**：
  - 内联汇编必须具备完整 clobber list；
  - x86 `*SSSE3` 核保持 **0 条** VEX/EVEX 泄露；`*AVX2` 与 `*AVXVNNI` 核保持 **0 条** EVEX（`0x62`）泄露（`AVX-VNNI` 使用 `%{vex%} vpdpbusd`）；全部 `*AVX2` / `*AVXVNNI` / `*AVX512*`（含 `kernels_win.cc`）出口必做 `vzeroupper` / `_mm256_zeroupper()`；
  - ARM64 NEON / DotProd / I8MM 热核严禁触碰 callee-saved `v8`–`v15`（目标文件 0 条 `d8`–`d15` 压栈），ARM32 NEON 热核严禁触碰 `q4`–`q7`（`d8`–`d15`，目标文件 0 条 `vpush` 溢出）。
- **单遍融合核遮蔽防护与预取真机校验**：
  - 仅在双行步长算子中使用双路软件预取（`prfm`/`pld #448`），单行线性算子不加软件预取；
  - 若单遍融合核在偶数行上遮蔽了分面 2-row 内核（如 ARM64 `RGB24To{NV12,I420}Row_NEON` 遮蔽 `RGBTo{NV12UV,UV}Row_NEON_{DotProd,I8MM}`，或 x86_64 融合核遮蔽 `RGBTo{NV12UV,UV}Row_{AVX2,AVXVNNI}`），**必须**为被遮蔽的 2-row 内核保留行核级直接单元测试（覆盖正/负非零 `src_stride_rgb` 与硬件 `PROT_NONE` 保护页），且在文档/基准说明中诚实披露实际命中的内核；
  - 新增多写流融合核必须在目标真机（含大小核绑核、非 64B 对齐 stride 大图如 `2592×1800`、L2-hot 中图如 `640×480`、以及浅 Store Buffer 顺序核如 Cortex-A53）实测对比，明确记录任何微架构倒退边界。

## 5. 提交前强制验证清单与协作口径

提交前按需执行以下门禁（全部实跑记录，不臆测）：

```bash
# 1. 上游子模块 0 修改
git -C libyuv status --short

# 2. 非互斥重复 #define 扫描（应无异常重复）
python3 -c '
import glob, re
for p in sorted(glob.glob("libyuv_ext/src/*")):
    seen = {}
    for i, line in enumerate(open(p), 1):
        m = re.match(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)", line)
        if m: seen.setdefault(m.group(1), []).append(i)
    dups = {k: v for k, v in seen.items() if len(v) > 1}
    if dups: print(p, dups)
'

# 3. 零 C++ 运行时/异常符号门禁（针对 libyuv_ext.a，输出应为空）
nm -u <build>/libyuv_ext/libyuv_ext.a | grep -E '(_Unwind_|__gxx_personality|_Zn|_Zd|__cxa_|nothrow)'

# 4. 动态库导出符号门禁（仅 15 个 lye_* 符号）
# Linux/Android/QNX: nm -D --defined-only <build>/libyuv_ext/libyuv_ext.so | awk '$2=="T"{print $3}'
# macOS:             nm -gU <build>/libyuv_ext/libyuv_ext.dylib | awk '$2=="T"{print $3}'

# 5. ARM64/ARM32 NEON 零 callee-saved 压栈门禁（输出应为空）
# ARM64: objdump -d <build>/.../kernels_neon64*.cc.o | grep -E '(stp|str)\s+d(8|9|1[0-5])\b'
# ARM32: objdump -d <build>/.../kernels_neon32.cc.o  | grep -E 'vpush'

# 6. 全路径位精确单测 + 保护页（未编译 ISA 须透明打印 skipped (not compiled)）
ctest --test-dir <build> --output-on-failure
```

- **协作与汇报约定**：文件引用统一使用纯文本相对路径 + 行号（如 `libyuv_ext/src/kernels_any.cc:280`），不附网页链接或 `file://` 本地路径；测试结论严格区分**真机性能实测 / QEMU 仿真功能验证 / 仅交叉编译通过**。
