#include "kernels.h"

#if defined(LYE_ENABLE_X86) && !defined(LYE_USE_ROWWIN)

#include <stddef.h>
#include <stdint.h>

#include <cstring>

namespace libyuv_ext {
namespace internal {

#if defined(LYE_ENABLE_AVXVNNI)
#define LYE_TARGET_AVXVNNI __attribute__((target("avxvnni,avx2")))
#endif

#if defined(LYE_ENABLE_AVX512)
// Function-level target attributes match upstream libyuv/include/libyuv/
// cpu_support.h (LIBYUV_TARGET_AVX512*): AVX-512 tail masking uses BMI2
// (bzhi/shlx), which is architecturally mandatory on every x86_64 CPU that
// implements AVX2 + AVX-512BW + AVX-512VL.
#define LYE_TARGET_AVX512BW \
  __attribute__((target("avx512bw,avx512vl,avx512f,bmi2")))
#define LYE_TARGET_AVX512VBMI \
  __attribute__((target("avx512vbmi,avx512bw,avx512vl,avx512f,bmi2")))
#define LYE_TARGET_AVX512VNNIVBMI \
  __attribute__((                 \
      target("avx512vnni,avx512vbmi,avx512bw,avx512vl,avx512f,bmi2")))
#endif

namespace {

// --- Shared shuffle / permute tables ---

alignas(16) const uint8_t kShuffleYUY2Y[16] = {
    0, 0, 2, 2, 4, 4, 6, 6, 8, 8, 10, 10, 12, 12, 14, 14};
alignas(16) const uint8_t kShuffleYUY2UV[16] = {
    1, 3, 1, 3, 5, 7, 5, 7, 9, 11, 9, 11, 13, 15, 13, 15};
alignas(16) const uint8_t kShuffleUYVYY[16] = {
    1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15};
alignas(16) const uint8_t kShuffleUYVYUV[16] = {
    0, 2, 0, 2, 4, 6, 4, 6, 8, 10, 8, 10, 12, 14, 12, 14};

alignas(16) const uint8_t kShuffleARGBToRGB24_0[16] = {
    0u, 1u, 2u, 4u, 5u, 6u, 8u, 9u, 10u, 12u, 13u, 14u, 128u, 128u, 128u, 128u};
alignas(16) const uint8_t kShuffleARGBToRGB24_1[16] = {
    0u, 1u, 2u, 4u, 5u, 6u, 8u, 9u, 128u, 128u, 128u, 128u, 10u, 12u, 13u, 14u};

// 16 gray bytes -> 48 RGB24 bytes via 3x pshufb (SSSE3 / AVX2).
alignas(16) const uint8_t kShuffleGrayToRGB24_0[16] = {
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5};
alignas(16) const uint8_t kShuffleGrayToRGB24_1[16] = {
    5, 5, 6, 6, 6, 7, 7, 7, 8, 8, 8, 9, 9, 9, 10, 10};
alignas(16) const uint8_t kShuffleGrayToRGB24_2[16] = {
    10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15};

alignas(32) const uint8_t kShuffleRGB24ToY_0[32] = {
    0, 1, 2, 128u, 3, 4, 5, 128u, 6, 7, 8, 128u, 9, 10, 11, 128u,
    0, 1, 2, 128u, 3, 4, 5, 128u, 6, 7, 8, 128u, 9, 10, 11, 128u};
alignas(32) const uint8_t kShuffleRGB24ToY_1[32] = {
    4, 5, 6, 128u, 7, 8, 9, 128u, 10, 11, 12, 128u, 13, 14, 15, 128u,
    4, 5, 6, 128u, 7, 8, 9, 128u, 10, 11, 12, 128u, 13, 14, 15, 128u};
alignas(32) const uint8_t kShuffleRGB24ToY_Mixed[32] = {
    0, 1, 2, 128u, 3, 4, 5, 128u, 6,  7,  8,  128u, 9,  10, 11, 128u,
    4, 5, 6, 128u, 7, 8, 9, 128u, 10, 11, 12, 128u, 13, 14, 15, 128u};
alignas(32) const uint32_t kPermdARGBToY_AVX2[8] = {0, 4, 1, 5,
                                                    2, 6, 3, 7};

alignas(32) const uint8_t kShuffleRGB24Pairs_0[32] = {
    0, 3, 1, 4, 2, 5, 128u, 128u, 6, 9, 7, 10, 8, 11, 128u, 128u,
    0, 3, 1, 4, 2, 5, 128u, 128u, 6, 9, 7, 10, 8, 11, 128u, 128u};
alignas(32) const uint8_t kShuffleRGB24Pairs_1[32] = {
    0, 3, 1, 4, 2, 5, 128u, 128u, 6,  9,  7,  10, 8,  11, 128u, 128u,
    4, 7, 5, 8, 6, 9, 128u, 128u, 10, 13, 11, 14, 12, 15, 128u, 128u};
alignas(16) const uint8_t kShuffleRGB24Pairs_SSSE3_1[16] = {
    4, 7, 5, 8, 6, 9, 128u, 128u, 10, 13, 11, 14, 12, 15, 128u, 128u};

#if defined(LYE_ENABLE_AVX512)
// AVX-512BW RGB24 store stitch masks (32 pixels = 96 bytes).
alignas(64) const uint64_t kStitchRGB24_0[8] = {0,  8,  9, 2,
                                                10, 11, 4, 12};
alignas(64) const uint64_t kStitchRGB24_1[8] = {13, 6, 14, 15,
                                                0,  0, 0,  0};

// AVX-512VBMI YUV -> RGB24 store masks (32 pixels = 96 bytes).
alignas(64) const uint8_t kMaskBG_VBMI[64] = {
    0x00, 0x40, 0x01, 0x41, 0x02, 0x42, 0x03, 0x43, 0x04, 0x44, 0x05,
    0x45, 0x06, 0x46, 0x07, 0x47, 0x10, 0x50, 0x11, 0x51, 0x12, 0x52,
    0x13, 0x53, 0x14, 0x54, 0x15, 0x55, 0x16, 0x56, 0x17, 0x57, 0x20,
    0x60, 0x21, 0x61, 0x22, 0x62, 0x23, 0x63, 0x24, 0x64, 0x25, 0x65,
    0x26, 0x66, 0x27, 0x67, 0x30, 0x70, 0x31, 0x71, 0x32, 0x72, 0x33,
    0x73, 0x34, 0x74, 0x35, 0x75, 0x36, 0x76, 0x37, 0x77};
alignas(64) const uint8_t kMaskDST0_VBMI[64] = {
    0x00, 0x01, 0x40, 0x02, 0x03, 0x41, 0x04, 0x05, 0x42, 0x06, 0x07,
    0x43, 0x08, 0x09, 0x44, 0x0a, 0x0b, 0x45, 0x0c, 0x0d, 0x46, 0x0e,
    0x0f, 0x47, 0x10, 0x11, 0x50, 0x12, 0x13, 0x51, 0x14, 0x15, 0x52,
    0x16, 0x17, 0x53, 0x18, 0x19, 0x54, 0x1a, 0x1b, 0x55, 0x1c, 0x1d,
    0x56, 0x1e, 0x1f, 0x57, 0x20, 0x21, 0x60, 0x22, 0x23, 0x61, 0x24,
    0x25, 0x62, 0x26, 0x27, 0x63, 0x28, 0x29, 0x64, 0x2a};
alignas(64) const uint8_t kMaskDST1_VBMI[64] = {
    0x2b, 0x65, 0x2c, 0x2d, 0x66, 0x2e, 0x2f, 0x67, 0x30, 0x31, 0x70,
    0x32, 0x33, 0x71, 0x34, 0x35, 0x72, 0x36, 0x37, 0x73, 0x38, 0x39,
    0x74, 0x3a, 0x3b, 0x75, 0x3c, 0x3d, 0x76, 0x3e, 0x3f, 0x77, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
    0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};

// AVX-512BW 32 gray bytes -> 96 RGB24 bytes helpers.
alignas(64) const uint64_t kPermqDup4Q_AVX512BW[8] = {0, 0, 1, 1,
                                                      2, 2, 3, 3};
alignas(16) const uint8_t kShuffleGray8ToRGB24_A[16] = {
    0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5};
alignas(16) const uint8_t kShuffleGray8ToRGB24_B[16] = {
    5, 5, 6, 6, 6, 7, 7, 7, 0, 0, 0, 0, 0, 0, 0, 0};
alignas(64) const uint64_t kStitchGray32_0[8] = {0, 1,  8, 2,
                                                 3, 10, 4, 5};
alignas(64) const uint64_t kStitchGray32_1[8] = {12, 6, 7, 14,
                                                 0,  0, 0, 0};

// AVX-512VBMI gray -> RGB24 byte replication tables (64 bytes -> 192 bytes).
alignas(64) const uint8_t kPermGray64ToRGB24_0[64] = {
    0,  0,  0,  1,  1,  1,  2,  2,  2,  3,  3,  3,  4,  4,  4,  5,
    5,  5,  6,  6,  6,  7,  7,  7,  8,  8,  8,  9,  9,  9,  10, 10,
    10, 11, 11, 11, 12, 12, 12, 13, 13, 13, 14, 14, 14, 15, 15, 15,
    16, 16, 16, 17, 17, 17, 18, 18, 18, 19, 19, 19, 20, 20, 20, 21};
alignas(64) const uint8_t kPermGray64ToRGB24_1[64] = {
    21, 21, 22, 22, 22, 23, 23, 23, 24, 24, 24, 25, 25, 25, 26, 26,
    26, 27, 27, 27, 28, 28, 28, 29, 29, 29, 30, 30, 30, 31, 31, 31,
    32, 32, 32, 33, 33, 33, 34, 34, 34, 35, 35, 35, 36, 36, 36, 37,
    37, 37, 38, 38, 38, 39, 39, 39, 40, 40, 40, 41, 41, 41, 42, 42};
alignas(64) const uint8_t kPermGray64ToRGB24_2[64] = {
    42, 43, 43, 43, 44, 44, 44, 45, 45, 45, 46, 46, 46, 47, 47, 47,
    48, 48, 48, 49, 49, 49, 50, 50, 50, 51, 51, 51, 52, 52, 52, 53,
    53, 53, 54, 54, 54, 55, 55, 55, 56, 56, 56, 57, 57, 57, 58, 58,
    58, 59, 59, 59, 60, 60, 60, 61, 61, 61, 62, 62, 62, 63, 63, 63};

// AVX-512BW RGB24 -> ARGB / Y / UV tables.
alignas(64) const uint64_t kPermqRGB24To4Px_0[8] = {0, 1, 1, 2,
                                                    3, 4, 4, 5};
alignas(64) const uint64_t kPermqRGB24To4Px_1[8] = {6, 7,  7,  8,
                                                    9, 10, 10, 11};
alignas(64) const uint64_t kPermqRGB24To4Px_2[8] = {4, 5, 5, 6,
                                                    7, 8, 8, 9};
alignas(64) const uint64_t kPermqRGB24To4Px_3[8] = {2, 3, 3, 4,
                                                    5, 6, 6, 7};
alignas(32) const uint8_t kShuffleRGB24ToARGB_256[32] = {
    0u,   1u,   2u,  128u, 3u,   4u,   5u,  128u, 6u,   7u,  8u,
    128u, 9u,   10u, 11u,  128u, 4u,   5u,  6u,   128u, 7u,  8u,
    9u,   128u, 10u, 11u,  12u,  128u, 13u, 14u,  15u,  128u};
alignas(64) const uint32_t kPermdARGBToY_AVX512BW[16] = {
    0, 4, 8, 12, 1, 5, 9, 13, 2, 6, 10, 14, 3, 7, 11, 15};

alignas(64) const uint16_t kPermwPlanarUV_AVX512BW[32] = {
    0, 1, 8,  9,  16, 17, 24, 25, 2, 3, 10, 11, 18, 19, 26, 27,
    4, 5, 12, 13, 20, 21, 28, 29, 6, 7, 14, 15, 22, 23, 30, 31};
alignas(64) const uint16_t kPermwNV12UV_AVX512BW[32] = {
    0, 4, 1, 5, 8,  12, 9,  13, 16, 20, 17, 21, 24, 28, 25, 29,
    2, 6, 3, 7, 10, 14, 11, 15, 18, 22, 19, 23, 26, 30, 27, 31};

// AVX-512VNNI+VBMI RGB24 -> Y / UV tables.
alignas(64) const uint8_t kPermRGB24ToARGB_0[64] = {
    0,  1,  2,  0, 3,  4,  5,  0, 6,  7,  8,  0, 9,  10, 11, 0,
    12, 13, 14, 0, 15, 16, 17, 0, 18, 19, 20, 0, 21, 22, 23, 0,
    24, 25, 26, 0, 27, 28, 29, 0, 30, 31, 32, 0, 33, 34, 35, 0,
    36, 37, 38, 0, 39, 40, 41, 0, 42, 43, 44, 0, 45, 46, 47, 0};
alignas(64) const uint8_t kPermRGB24ToARGB_1[64] = {
    48, 49, 50, 0, 51, 52, 53, 0, 54, 55, 56, 0, 57, 58, 59, 0,
    60, 61, 62, 0, 63, 64, 65, 0, 66, 67, 68, 0, 69, 70, 71, 0,
    72, 73, 74, 0, 75, 76, 77, 0, 78, 79, 80, 0, 81, 82, 83, 0,
    84, 85, 86, 0, 87, 88, 89, 0, 90, 91, 92, 0, 93, 94, 95, 0};
alignas(64) const uint8_t kPermRGB24ToARGB_2[64] = {
    32, 33, 34, 0, 35, 36, 37, 0, 38, 39, 40, 0, 41, 42, 43, 0,
    44, 45, 46, 0, 47, 48, 49, 0, 50, 51, 52, 0, 53, 54, 55, 0,
    56, 57, 58, 0, 59, 60, 61, 0, 62, 63, 64, 0, 65, 66, 67, 0,
    68, 69, 70, 0, 71, 72, 73, 0, 74, 75, 76, 0, 77, 78, 79, 0};
alignas(64) const uint8_t kPermRGB24ToARGB_3[64] = {
    16, 17, 18, 0, 19, 20, 21, 0, 22, 23, 24, 0, 25, 26, 27, 0,
    28, 29, 30, 0, 31, 32, 33, 0, 34, 35, 36, 0, 37, 38, 39, 0,
    40, 41, 42, 0, 43, 44, 45, 0, 46, 47, 48, 0, 49, 50, 51, 0,
    52, 53, 54, 0, 55, 56, 57, 0, 58, 59, 60, 0, 61, 62, 63, 0};
alignas(32) const uint8_t kPermbDWordByte1[32] = {
    1,  5,  9,  13, 17, 21, 25, 29, 33, 37,  41,  45,  49,  53,  57,  61,
    65, 69, 73, 77, 81, 85, 89, 93, 97, 101, 105, 109, 113, 117, 121, 125};

alignas(64) const uint8_t kPermRGBToPairs0_VBMI[64] = {
    0,  3,  1,  4,  2,  5,  0, 0, 6,  9,  7,  10, 8,  11, 0, 0,
    12, 15, 13, 16, 14, 17, 0, 0, 18, 21, 19, 22, 20, 23, 0, 0,
    24, 27, 25, 28, 26, 29, 0, 0, 30, 33, 31, 34, 32, 35, 0, 0,
    36, 39, 37, 40, 38, 41, 0, 0, 42, 45, 43, 46, 44, 47, 0, 0};
alignas(64) const uint8_t kPermRGBToPairs1_VBMI[64] = {
    48, 51, 49, 52, 50, 53, 0, 0, 54, 57, 55, 58, 56, 59, 0, 0,
    60, 63, 61, 64, 62, 65, 0, 0, 66, 69, 67, 70, 68, 71, 0, 0,
    72, 75, 73, 76, 74, 77, 0, 0, 78, 81, 79, 82, 80, 83, 0, 0,
    84, 87, 85, 88, 86, 89, 0, 0, 90, 93, 91, 94, 92, 95, 0, 0};
alignas(32) const uint8_t kPermbPlanarUVByte1[32] = {
    1,  5,  17, 21, 33, 37,  49,  53,  9,  13, 25, 29, 41,  45,  57,  61,
    65, 69, 81, 85, 97, 101, 113, 117, 73, 77, 89, 93, 105, 109, 121, 125};
alignas(32) const uint8_t kPermbNV12UVByte1[32] = {
    1, 65, 5,  69, 17, 81, 21, 85, 33, 97,  37, 101, 49, 113, 53, 117,
    9, 73, 13, 77, 25, 89, 29, 93, 41, 105, 45, 109, 57, 121, 61, 125};
#endif  // defined(LYE_ENABLE_AVX512)

}  // namespace

// ============================================================================
// Internal x86 YUV -> RGB24 macros (libyuv::YuvConstants x86 offsets: 0..128)
// ============================================================================

#if defined(__x86_64__)
#define LYE_YUVTORGB_SETUP_SSSE3                              \
  "pcmpeqb     %%xmm13,%%xmm13                            \n" \
  "movdqu      0(%[c]),%%xmm8                            \n"  \
  "pxor        %%xmm12,%%xmm12                            \n" \
  "movdqu      32(%[c]),%%xmm9                            \n" \
  "pavgb       %%xmm12,%%xmm13                            \n" \
  "movdqu      64(%[c]),%%xmm10                           \n" \
  "movdqu      96(%[c]),%%xmm11                          \n"  \
  "movdqu      128(%[c]),%%xmm12                          \n"

#define LYE_YUVTORGB_SSSE3                                    \
  "psubb       %%xmm13,%%xmm3                             \n" \
  "pmulhuw     %%xmm11,%%xmm4                             \n" \
  "movdqa      %%xmm8,%%xmm0                              \n" \
  "movdqa      %%xmm9,%%xmm1                              \n" \
  "movdqa      %%xmm10,%%xmm2                             \n" \
  "paddw       %%xmm12,%%xmm4                             \n" \
  "pmaddubsw   %%xmm3,%%xmm0                              \n" \
  "pmaddubsw   %%xmm3,%%xmm1                              \n" \
  "pmaddubsw   %%xmm3,%%xmm2                              \n" \
  "paddsw      %%xmm4,%%xmm0                              \n" \
  "paddsw      %%xmm4,%%xmm2                              \n" \
  "psubsw      %%xmm1,%%xmm4                              \n" \
  "movdqa      %%xmm4,%%xmm1                              \n" \
  "psraw       $0x6,%%xmm0                                \n" \
  "psraw       $0x6,%%xmm1                                \n" \
  "psraw       $0x6,%%xmm2                                \n" \
  "packuswb    %%xmm0,%%xmm0                              \n" \
  "packuswb    %%xmm1,%%xmm1                              \n" \
  "packuswb    %%xmm2,%%xmm2                              \n"

#define LYE_YUVTORGB_REGS_SSSE3 \
  "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",

#define LYE_YUVTORGB_SETUP_AVX2                               \
  "vpcmpeqb    %%ymm13,%%ymm13,%%ymm13                    \n" \
  "vmovdqu     0(%[c]),%%ymm8                            \n"  \
  "vpabsb      %%ymm13,%%ymm13                            \n" \
  "vmovdqu     32(%[c]),%%ymm9                            \n" \
  "vpsllw      $7,%%ymm13,%%ymm13                         \n" \
  "vmovdqu     64(%[c]),%%ymm10                           \n" \
  "vmovdqu     96(%[c]),%%ymm11                          \n"  \
  "vmovdqu     128(%[c]),%%ymm12                          \n"

#define LYE_YUVTORGB_AVX2                                     \
  "vpsubb      %%ymm13,%%ymm3,%%ymm3                      \n" \
  "vpmulhuw    %%ymm11,%%ymm4,%%ymm4                      \n" \
  "vpmaddubsw  %%ymm3,%%ymm8,%%ymm0                       \n" \
  "vpmaddubsw  %%ymm3,%%ymm9,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm3,%%ymm10,%%ymm2                      \n" \
  "vpaddw      %%ymm4,%%ymm12,%%ymm4                      \n" \
  "vpaddsw     %%ymm4,%%ymm0,%%ymm0                       \n" \
  "vpsubsw     %%ymm1,%%ymm4,%%ymm1                       \n" \
  "vpaddsw     %%ymm4,%%ymm2,%%ymm2                       \n" \
  "vpsraw      $0x6,%%ymm0,%%ymm0                         \n" \
  "vpsraw      $0x6,%%ymm1,%%ymm1                         \n" \
  "vpsraw      $0x6,%%ymm2,%%ymm2                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vpackuswb   %%ymm1,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm2,%%ymm2,%%ymm2                       \n"

#define LYE_YUVTORGB_REGS_AVX2 \
  "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13",

#else  // 32-bit x86

#define LYE_YUVTORGB_SETUP_SSSE3
#define LYE_YUVTORGB_SSSE3                                    \
  "movdqu      96(%[c]),%%xmm0                           \n"  \
  "pmulhuw     %%xmm0,%%xmm4                              \n" \
  "pcmpeqb     %%xmm0,%%xmm0                              \n" \
  "pabsb       %%xmm0,%%xmm0                              \n" \
  "psllw       $7,%%xmm0                                  \n" \
  "psubb       %%xmm0,%%xmm3                              \n" \
  "movdqu      0(%[c]),%%xmm0                            \n"  \
  "movdqu      32(%[c]),%%xmm1                            \n" \
  "movdqu      64(%[c]),%%xmm2                            \n" \
  "pmaddubsw   %%xmm3,%%xmm0                              \n" \
  "pmaddubsw   %%xmm3,%%xmm1                              \n" \
  "pmaddubsw   %%xmm3,%%xmm2                              \n" \
  "movdqu      128(%[c]),%%xmm3                           \n" \
  "paddw       %%xmm3,%%xmm4                              \n" \
  "paddsw      %%xmm4,%%xmm0                              \n" \
  "paddsw      %%xmm4,%%xmm2                              \n" \
  "psubsw      %%xmm1,%%xmm4                              \n" \
  "movdqa      %%xmm4,%%xmm1                              \n" \
  "psraw       $0x6,%%xmm0                                \n" \
  "psraw       $0x6,%%xmm1                                \n" \
  "psraw       $0x6,%%xmm2                                \n" \
  "packuswb    %%xmm0,%%xmm0                              \n" \
  "packuswb    %%xmm1,%%xmm1                              \n" \
  "packuswb    %%xmm2,%%xmm2                              \n"
#define LYE_YUVTORGB_REGS_SSSE3

#define LYE_YUVTORGB_SETUP_AVX2
#define LYE_YUVTORGB_AVX2                                     \
  "vpcmpeqb    %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vpabsb      %%ymm0,%%ymm0                              \n" \
  "vpsllw      $7,%%ymm0,%%ymm0                           \n" \
  "vpsubb      %%ymm0,%%ymm3,%%ymm3                       \n" \
  "vpmulhuw    96(%[c]),%%ymm4,%%ymm4                    \n"  \
  "vmovdqu     0(%[c]),%%ymm0                            \n"  \
  "vmovdqu     32(%[c]),%%ymm1                            \n" \
  "vmovdqu     64(%[c]),%%ymm2                            \n" \
  "vpmaddubsw  %%ymm3,%%ymm0,%%ymm0                       \n" \
  "vpmaddubsw  %%ymm3,%%ymm1,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm3,%%ymm2,%%ymm2                       \n" \
  "vmovdqu     128(%[c]),%%ymm3                           \n" \
  "vpaddw      %%ymm4,%%ymm3,%%ymm4                       \n" \
  "vpaddsw     %%ymm4,%%ymm0,%%ymm0                       \n" \
  "vpsubsw     %%ymm1,%%ymm4,%%ymm1                       \n" \
  "vpaddsw     %%ymm4,%%ymm2,%%ymm2                       \n" \
  "vpsraw      $0x6,%%ymm0,%%ymm0                         \n" \
  "vpsraw      $0x6,%%ymm1,%%ymm1                         \n" \
  "vpsraw      $0x6,%%ymm2,%%ymm2                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vpackuswb   %%ymm1,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm2,%%ymm2,%%ymm2                       \n"
#define LYE_YUVTORGB_REGS_AVX2
#endif  // defined(__x86_64__)

#define LYE_STORERGB24_SSSE3                                  \
  "punpcklbw   %%xmm1,%%xmm0                              \n" \
  "punpcklbw   %%xmm2,%%xmm2                              \n" \
  "movdqa      %%xmm0,%%xmm1                              \n" \
  "punpcklwd   %%xmm2,%%xmm0                              \n" \
  "punpckhwd   %%xmm2,%%xmm1                              \n" \
  "pshufb      %%xmm5,%%xmm0                              \n" \
  "pshufb      %%xmm6,%%xmm1                              \n" \
  "palignr     $0xc,%%xmm0,%%xmm1                         \n" \
  "movq        %%xmm0,(%[dst])                            \n" \
  "movdqu      %%xmm1,0x8(%[dst])                         \n" \
  "lea         0x18(%[dst]),%[dst]                        \n"

#define LYE_STORERGB24_AVX2                                   \
  "vpunpcklbw   %%ymm1,%%ymm0,%%ymm0                      \n" \
  "vpunpcklbw   %%ymm2,%%ymm2,%%ymm2                      \n" \
  "vmovdqa      %%ymm0,%%ymm1                             \n" \
  "vpunpcklwd   %%ymm2,%%ymm0,%%ymm0                      \n" \
  "vpunpckhwd   %%ymm2,%%ymm1,%%ymm1                      \n" \
  "vpshufb      %%ymm5,%%ymm0,%%ymm0                      \n" \
  "vpshufb      %%ymm6,%%ymm1,%%ymm1                      \n" \
  "vpalignr     $0xc,%%ymm0,%%ymm1,%%ymm1                 \n" \
  "vextracti128 $1,%%ymm0,%%xmm2                          \n" \
  "vextracti128 $1,%%ymm1,%%xmm3                          \n" \
  "vpunpcklqdq  %%xmm1,%%xmm0,%%xmm0                      \n" \
  "vpalignr     $8,%%xmm1,%%xmm2,%%xmm2                   \n" \
  "vmovdqu      %%xmm0,(%[dst])                           \n" \
  "vmovdqu      %%xmm2,0x10(%[dst])                       \n" \
  "vmovdqu      %%xmm3,0x20(%[dst])                       \n" \
  "lea          0x30(%[dst]),%[dst]                       \n"

// ============================================================================
// 1-2. YUY2ToRGB24Row & UYVYToRGB24Row (SSSE3 / AVX2 / AVX512BW / AVX512VBMI)
// ============================================================================

namespace {

template <const uint8_t (&kShufY)[16], const uint8_t (&kShufUV)[16]>
inline void Packed422ToRGB24Row_SSSE3(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
#if defined(__x86_64__)
  asm volatile(
      LYE_YUVTORGB_SETUP_SSSE3
      "movdqu      %[shuf1],%%xmm5                        \n"
      "movdqu      %[shuf0],%%xmm6                        \n"
      "movdqu      %[shuf_y],%%xmm14                      \n"
      "movdqu      %[shuf_uv],%%xmm15                     \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm4                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "movdqa      %%xmm4,%%xmm3                          \n"
      "pshufb      %%xmm14,%%xmm4                         \n"
      "pshufb      %%xmm15,%%xmm3                         "
      "\n" LYE_YUVTORGB_SSSE3 LYE_STORERGB24_SSSE3
      "sub         $0x8,%[width]                          \n"
      "jg          1b                                     \n"
      : [src] "+r"(src), [dst] "+r"(dst), [width] "+r"(width)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY), [shuf_uv] "m"(kShufUV),
        [shuf0] "m"(kShuffleARGBToRGB24_0), [shuf1] "m"(kShuffleARGBToRGB24_1)
      : "memory", "cc", LYE_YUVTORGB_REGS_SSSE3 "xmm0", "xmm1", "xmm2", "xmm3",
        "xmm4", "xmm5", "xmm6", "xmm14", "xmm15");
#else
  asm volatile(
      LYE_YUVTORGB_SETUP_SSSE3
      "movdqu      %[shuf1],%%xmm5                        \n"
      "movdqu      %[shuf0],%%xmm6                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm4                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "movdqa      %%xmm4,%%xmm3                          \n"
      "pshufb      %[shuf_y],%%xmm4                       \n"
      "pshufb      %[shuf_uv],%%xmm3                      "
      "\n" LYE_YUVTORGB_SSSE3 LYE_STORERGB24_SSSE3
      "subl        $0x8,%[width]                          \n"
      "jg          1b                                     \n"
      : [src] "+r"(src), [dst] "+r"(dst), [width] "+m"(width)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY), [shuf_uv] "m"(kShufUV),
        [shuf0] "m"(kShuffleARGBToRGB24_0), [shuf1] "m"(kShuffleARGBToRGB24_1)
      : "memory", "cc", LYE_YUVTORGB_REGS_SSSE3 "xmm0", "xmm1", "xmm2", "xmm3",
        "xmm4", "xmm5", "xmm6");
#endif
}

template <const uint8_t (&kShufY)[16], const uint8_t (&kShufUV)[16]>
inline void Packed422ToRGB24Row_AVX2(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
#if defined(__x86_64__)
  asm volatile(
      LYE_YUVTORGB_SETUP_AVX2
      "vbroadcasti128 %[shuf1],%%ymm5                     \n"
      "vbroadcasti128 %[shuf0],%%ymm6                     \n"
      "vbroadcasti128 %[shuf_y],%%ymm7                    \n"
      "vbroadcasti128 %[shuf_uv],%%ymm14                  \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm4                        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "vpshufb     %%ymm14,%%ymm4,%%ymm3                  \n"
      "vpshufb     %%ymm7,%%ymm4,%%ymm4                   "
      "\n" LYE_YUVTORGB_AVX2 LYE_STORERGB24_AVX2
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src), [dst] "+r"(dst), [width] "+r"(width)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY), [shuf_uv] "m"(kShufUV),
        [shuf0] "m"(kShuffleARGBToRGB24_0), [shuf1] "m"(kShuffleARGBToRGB24_1)
      : "memory", "cc", LYE_YUVTORGB_REGS_AVX2 "xmm0", "xmm1", "xmm2", "xmm3",
        "xmm4", "xmm5", "xmm6", "xmm7", "xmm14");
#else
  asm volatile(
      LYE_YUVTORGB_SETUP_AVX2
      "vbroadcasti128 %[shuf1],%%ymm5                     \n"
      "vbroadcasti128 %[shuf0],%%ymm6                     \n"
      "vbroadcasti128 %[shuf_y],%%ymm7                    \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm4                        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "vbroadcasti128 %[shuf_uv],%%ymm3                   \n"
      "vpshufb     %%ymm3,%%ymm4,%%ymm3                   \n"
      "vpshufb     %%ymm7,%%ymm4,%%ymm4                   "
      "\n" LYE_YUVTORGB_AVX2 LYE_STORERGB24_AVX2
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src), [dst] "+r"(dst), [width] "+m"(width)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY), [shuf_uv] "m"(kShufUV),
        [shuf0] "m"(kShuffleARGBToRGB24_0), [shuf1] "m"(kShuffleARGBToRGB24_1)
      : "memory", "cc", LYE_YUVTORGB_REGS_AVX2 "xmm0", "xmm1", "xmm2", "xmm3",
        "xmm4", "xmm5", "xmm6", "xmm7");
#endif
}

}  // namespace

void YUY2ToRGB24Row_SSSE3(const uint8_t* src_yuy2,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width) {
  Packed422ToRGB24Row_SSSE3<kShuffleYUY2Y, kShuffleYUY2UV>(
      src_yuy2, dst_rgb24, yuvconstants, width);
}

void UYVYToRGB24Row_SSSE3(const uint8_t* src_uyvy,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width) {
  Packed422ToRGB24Row_SSSE3<kShuffleUYVYY, kShuffleUYVYUV>(
      src_uyvy, dst_rgb24, yuvconstants, width);
}

void YUY2ToRGB24Row_AVX2(const uint8_t* src_yuy2,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  Packed422ToRGB24Row_AVX2<kShuffleYUY2Y, kShuffleYUY2UV>(
      src_yuy2, dst_rgb24, yuvconstants, width);
}

void UYVYToRGB24Row_AVX2(const uint8_t* src_uyvy,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  Packed422ToRGB24Row_AVX2<kShuffleUYVYY, kShuffleUYVYUV>(
      src_uyvy, dst_rgb24, yuvconstants, width);
}

#if defined(LYE_ENABLE_AVX512)
#define LYE_YUVTORGB_SETUP_AVX512BW                           \
  "vpternlogd  $0xff,%%zmm13,%%zmm13,%%zmm13              \n" \
  "vpbroadcastq 0(%[c]),%%zmm8                           \n"  \
  "vpabsb      %%zmm13,%%zmm13                            \n" \
  "vpsllw      $7,%%zmm13,%%zmm13                         \n" \
  "vpbroadcastq 32(%[c]),%%zmm9                           \n" \
  "vpbroadcastq 64(%[c]),%%zmm10                          \n" \
  "vpbroadcastq 96(%[c]),%%zmm11                         \n"  \
  "vpbroadcastq 128(%[c]),%%zmm12                         \n"

#define LYE_YUVTORGB_AVX512BW                                 \
  "vpsubb      %%zmm13,%%zmm3,%%zmm3                      \n" \
  "vpmulhuw    %%zmm11,%%zmm4,%%zmm4                      \n" \
  "vpmaddubsw  %%zmm3,%%zmm8,%%zmm0                       \n" \
  "vpmaddubsw  %%zmm3,%%zmm9,%%zmm1                       \n" \
  "vpmaddubsw  %%zmm3,%%zmm10,%%zmm2                      \n" \
  "vpaddw      %%zmm4,%%zmm12,%%zmm4                      \n" \
  "vpaddsw     %%zmm4,%%zmm0,%%zmm0                       \n" \
  "vpsubsw     %%zmm1,%%zmm4,%%zmm1                       \n" \
  "vpaddsw     %%zmm4,%%zmm2,%%zmm2                       \n" \
  "vpsraw      $0x6,%%zmm0,%%zmm0                         \n" \
  "vpsraw      $0x6,%%zmm1,%%zmm1                         \n" \
  "vpsraw      $0x6,%%zmm2,%%zmm2                         \n" \
  "vpackuswb   %%zmm0,%%zmm0,%%zmm0                       \n" \
  "vpackuswb   %%zmm1,%%zmm1,%%zmm1                       \n" \
  "vpackuswb   %%zmm2,%%zmm2,%%zmm2                       \n"

// Converts zmm1 (32 packed 4:2:2 pixels) into 96 RGB24 bytes in zmm3 (0..63)
// and ymm4 (64..95). Shared by AVX-512BW main loop and tail path.
#define LYE_PACKED422_TO_RGB24_AVX512BW_BODY               \
  "vpshufb     %%zmm14,%%zmm1,%%zmm4                   \n" \
  "vpshufb     %%zmm15,%%zmm1,%%zmm3                   \n" \
  LYE_YUVTORGB_AVX512BW                                    \
  "vpunpcklbw  %%zmm1,%%zmm0,%%zmm0                    \n" \
  "vpunpcklbw  %%zmm2,%%zmm2,%%zmm2                    \n" \
  "vmovdqa64   %%zmm0,%%zmm1                           \n" \
  "vpunpcklwd  %%zmm2,%%zmm0,%%zmm0                    \n" \
  "vpunpckhwd  %%zmm2,%%zmm1,%%zmm1                    \n" \
  "vpshufb     %%zmm5,%%zmm0,%%zmm0                    \n" \
  "vpshufb     %%zmm6,%%zmm1,%%zmm1                    \n" \
  "vpalignr    $0xc,%%zmm0,%%zmm1,%%zmm1               \n" \
  "vmovdqa64   %%zmm20,%%zmm3                          \n" \
  "vpermi2q    %%zmm1,%%zmm0,%%zmm3                    \n" \
  "vmovdqa64   %%zmm21,%%zmm4                          \n" \
  "vpermi2q    %%zmm1,%%zmm0,%%zmm4                    \n"

// Converts zmm1 (32 packed 4:2:2 pixels) into 96 RGB24 bytes in zmm3 (0..63)
// and ymm0 (64..95). Shared by AVX-512VBMI main loop and tail path.
#define LYE_PACKED422_TO_RGB24_AVX512VBMI_BODY             \
  "vpshufb     %%zmm14,%%zmm1,%%zmm4                   \n" \
  "vpshufb     %%zmm15,%%zmm1,%%zmm3                   \n" \
  LYE_YUVTORGB_AVX512BW                                    \
  "vpermt2b    %%zmm1,%%zmm20,%%zmm0                   \n" \
  "vmovdqa64   %%zmm0,%%zmm3                           \n" \
  "vpermt2b    %%zmm2,%%zmm21,%%zmm3                   \n" \
  "vpermt2b    %%zmm2,%%zmm22,%%zmm0                   \n"

namespace {

template <const uint8_t (&kShufY)[16], const uint8_t (&kShufUV)[16]>
LYE_TARGET_AVX512BW inline void Packed422ToRGB24Row_AVX512BW(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      LYE_YUVTORGB_SETUP_AVX512BW
      "vbroadcasti32x4 %[shuf_y],%%zmm14                  \n"
      "vbroadcasti32x4 %[shuf_uv],%%zmm15                 \n"
      "vbroadcasti32x4 %[shuf1],%%zmm5                    \n"
      "vbroadcasti32x4 %[shuf0],%%zmm6                    \n"
      "vmovdqu64   %[stitch0],%%zmm20                     \n"
      "vmovdqu64   %[stitch1],%%zmm21                     \n"
      "sub         $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu32   (%[src]),%%zmm1                        \n"
      "lea         0x40(%[src]),%[src]                    "
      "\n" LYE_PACKED422_TO_RGB24_AVX512BW_BODY
      "vmovdqu8    %%zmm3,(%[dst])                        \n"
      "vmovdqu8    %%ymm4,0x40(%[dst])                    \n"
      "lea         0x60(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "lea         1(%q[width]),%[mask]                   \n"
      "shr         $1,%[mask]                             \n"
      "bzhi        %[mask],%[temp],%[mask]                \n"
      "kmovw       %k[mask],%%k2                          \n"
      "vmovdqu32   (%[src]),%%zmm1%{%%k2%}%{z%}           "
      "\n" LYE_PACKED422_TO_RGB24_AVX512BW_BODY
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k3                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovd       %k[mask],%%k4                          \n"
      "vmovdqu8    %%zmm3,(%[dst])%{%%k3%}                \n"
      "vmovdqu8    %%ymm4,0x40(%[dst])%{%%k4%}            \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src), [dst] "+r"(dst), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY), [shuf_uv] "m"(kShufUV),
        [shuf0] "m"(kShuffleARGBToRGB24_0), [shuf1] "m"(kShuffleARGBToRGB24_1),
        [stitch0] "m"(kStitchRGB24_0), [stitch1] "m"(kStitchRGB24_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15",
        "xmm20", "xmm21", "k2", "k3", "k4");
}

template <const uint8_t (&kShufY)[16], const uint8_t (&kShufUV)[16]>
LYE_TARGET_AVX512VBMI inline void Packed422ToRGB24Row_AVX512VBMI(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      LYE_YUVTORGB_SETUP_AVX512BW
      "vbroadcasti32x4 %[shuf_y],%%zmm14                  \n"
      "vbroadcasti32x4 %[shuf_uv],%%zmm15                 \n"
      "vmovdqu8    %[mask_bg],%%zmm20                     \n"
      "vmovdqu8    %[mask_dst0],%%zmm21                   \n"
      "vmovdqu8    %[mask_dst1],%%zmm22                   \n"
      "sub         $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu32   (%[src]),%%zmm1                        \n"
      "lea         0x40(%[src]),%[src]                    "
      "\n" LYE_PACKED422_TO_RGB24_AVX512VBMI_BODY
      "vmovdqu8    %%zmm3,(%[dst])                        \n"
      "vmovdqu8    %%ymm0,0x40(%[dst])                    \n"
      "lea         0x60(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "lea         1(%q[width]),%[mask]                   \n"
      "shr         $1,%[mask]                             \n"
      "bzhi        %[mask],%[temp],%[mask]                \n"
      "kmovw       %k[mask],%%k2                          \n"
      "vmovdqu32   (%[src]),%%zmm1%{%%k2%}%{z%}           "
      "\n" LYE_PACKED422_TO_RGB24_AVX512VBMI_BODY
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k3                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovd       %k[mask],%%k4                          \n"
      "vmovdqu8    %%zmm3,(%[dst])%{%%k3%}                \n"
      "vmovdqu8    %%ymm0,0x40(%[dst])%{%%k4%}            \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src), [dst] "+r"(dst), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY), [shuf_uv] "m"(kShufUV),
        [mask_bg] "m"(kMaskBG_VBMI), [mask_dst0] "m"(kMaskDST0_VBMI),
        [mask_dst1] "m"(kMaskDST1_VBMI)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm8", "xmm9",
        "xmm10", "xmm11", "xmm12", "xmm13", "xmm14", "xmm15", "xmm20", "xmm21",
        "xmm22", "k2", "k3", "k4");
}

}  // namespace

LYE_TARGET_AVX512BW
void YUY2ToRGB24Row_AVX512BW(const uint8_t* src_yuy2,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  Packed422ToRGB24Row_AVX512BW<kShuffleYUY2Y, kShuffleYUY2UV>(
      src_yuy2, dst_rgb24, yuvconstants, width);
}

LYE_TARGET_AVX512VBMI
void YUY2ToRGB24Row_AVX512VBMI(const uint8_t* src_yuy2,
                               uint8_t* dst_rgb24,
                               const struct libyuv::YuvConstants* yuvconstants,
                               int width) {
  Packed422ToRGB24Row_AVX512VBMI<kShuffleYUY2Y, kShuffleYUY2UV>(
      src_yuy2, dst_rgb24, yuvconstants, width);
}

LYE_TARGET_AVX512BW
void UYVYToRGB24Row_AVX512BW(const uint8_t* src_uyvy,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  Packed422ToRGB24Row_AVX512BW<kShuffleUYVYY, kShuffleUYVYUV>(
      src_uyvy, dst_rgb24, yuvconstants, width);
}

LYE_TARGET_AVX512VBMI
void UYVYToRGB24Row_AVX512VBMI(const uint8_t* src_uyvy,
                               uint8_t* dst_rgb24,
                               const struct libyuv::YuvConstants* yuvconstants,
                               int width) {
  Packed422ToRGB24Row_AVX512VBMI<kShuffleUYVYY, kShuffleUYVYUV>(
      src_uyvy, dst_rgb24, yuvconstants, width);
}

#undef LYE_PACKED422_TO_RGB24_AVX512VBMI_BODY
#undef LYE_PACKED422_TO_RGB24_AVX512BW_BODY
#undef LYE_YUVTORGB_AVX512BW
#undef LYE_YUVTORGB_SETUP_AVX512BW
#endif  // defined(LYE_ENABLE_AVX512)

#undef LYE_STORERGB24_AVX2
#undef LYE_STORERGB24_SSSE3
#undef LYE_YUVTORGB_REGS_AVX2
#undef LYE_YUVTORGB_AVX2
#undef LYE_YUVTORGB_SETUP_AVX2
#undef LYE_YUVTORGB_REGS_SSSE3
#undef LYE_YUVTORGB_SSSE3
#undef LYE_YUVTORGB_SETUP_SSSE3

// ============================================================================
// 3-4. I400ToRGB24Row & J400ToRGB24Row (SSSE3 / AVX2 / AVX512BW / AVX512VBMI)
// ============================================================================

void I400ToRGB24Row_SSSE3(const uint8_t* src_y,
                          uint8_t* dst_rgb24,
                          const struct libyuv::YuvConstants* yuvconstants,
                          int width) {
  asm volatile(
      "movdqu      96(%[c]),%%xmm4                       \n"   // YG
      "movdqu      128(%[c]),%%xmm5                       \n"  // YB
      "movdqu      %[shuf0],%%xmm6                        \n"
      "movdqu      %[shuf1],%%xmm7                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "movdqa      %%xmm0,%%xmm1                          \n"
      "punpcklbw   %%xmm0,%%xmm0                          \n"
      "punpckhbw   %%xmm1,%%xmm1                          \n"
      "pmulhuw     %%xmm4,%%xmm0                          \n"
      "pmulhuw     %%xmm4,%%xmm1                          \n"
      "paddsw      %%xmm5,%%xmm0                          \n"
      "paddsw      %%xmm5,%%xmm1                          \n"
      "psraw       $0x6,%%xmm0                            \n"
      "psraw       $0x6,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"  // 16 Y_out
      "movdqa      %%xmm0,%%xmm1                          \n"
      "movdqa      %%xmm0,%%xmm2                          \n"
      "pshufb      %%xmm6,%%xmm0                          \n"
      "pshufb      %%xmm7,%%xmm1                          \n"
      "pshufb      %[shuf2],%%xmm2                        \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "movdqu      %%xmm1,0x10(%[dst])                    \n"
      "movdqu      %%xmm2,0x20(%[dst])                    \n"
      "lea         0x30(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+rm"(width)
      : [c] "r"(yuvconstants), [shuf0] "m"(kShuffleGrayToRGB24_0),
        [shuf1] "m"(kShuffleGrayToRGB24_1), [shuf2] "m"(kShuffleGrayToRGB24_2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm4", "xmm5", "xmm6", "xmm7");
}

void I400ToRGB24Row_AVX2(const uint8_t* src_y,
                         uint8_t* dst_rgb24,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  asm volatile(
      "vmovdqu     96(%[c]),%%ymm4                       \n"   // YG
      "vmovdqu     128(%[c]),%%ymm5                       \n"  // YB
      "vmovdqu     %[shuf0],%%xmm6                        \n"
      "vmovdqu     %[shuf1],%%xmm7                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%xmm0                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vpunpcklbw  %%ymm0,%%ymm0,%%ymm0                   \n"
      "vpmulhuw    %%ymm4,%%ymm0,%%ymm0                   \n"
      "vpaddsw     %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpsraw      $0x6,%%ymm0,%%ymm0                     \n"
      "vpackuswb   %%ymm0,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"  // xmm0 = 16 px
      "vpshufb     %%xmm6,%%xmm0,%%xmm1                   \n"
      "vpshufb     %%xmm7,%%xmm0,%%xmm2                   \n"
      "vpshufb     %[shuf2],%%xmm0,%%xmm0                 \n"
      "vmovdqu     %%xmm1,(%[dst])                        \n"
      "vmovdqu     %%xmm2,0x10(%[dst])                    \n"
      "vmovdqu     %%xmm0,0x20(%[dst])                    \n"
      "lea         0x30(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+rm"(width)
      : [c] "r"(yuvconstants), [shuf0] "m"(kShuffleGrayToRGB24_0),
        [shuf1] "m"(kShuffleGrayToRGB24_1), [shuf2] "m"(kShuffleGrayToRGB24_2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm4", "xmm5", "xmm6", "xmm7");
}

void J400ToRGB24Row_SSSE3(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  asm volatile(
      "movdqu      %[shuf0],%%xmm4                        \n"
      "movdqu      %[shuf1],%%xmm5                        \n"
      "movdqu      %[shuf2],%%xmm6                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "movdqa      %%xmm0,%%xmm1                          \n"
      "movdqa      %%xmm0,%%xmm2                          \n"
      "pshufb      %%xmm4,%%xmm0                          \n"
      "pshufb      %%xmm5,%%xmm1                          \n"
      "pshufb      %%xmm6,%%xmm2                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "movdqu      %%xmm1,0x10(%[dst])                    \n"
      "movdqu      %%xmm2,0x20(%[dst])                    \n"
      "lea         0x30(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+rm"(width)
      : [shuf0] "m"(kShuffleGrayToRGB24_0), [shuf1] "m"(kShuffleGrayToRGB24_1),
        [shuf2] "m"(kShuffleGrayToRGB24_2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm4", "xmm5", "xmm6");
}

void J400ToRGB24Row_AVX2(const uint8_t* src_y, uint8_t* dst_rgb24, int width) {
  asm volatile(
      "vbroadcasti128 %[shuf0],%%ymm4                     \n"
      "vbroadcasti128 %[shuf1],%%ymm5                     \n"
      "vbroadcasti128 %[shuf2],%%ymm6                     \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "vpshufb     %%ymm4,%%ymm0,%%ymm1                   \n"
      "vpshufb     %%ymm5,%%ymm0,%%ymm2                   \n"
      "vpshufb     %%ymm6,%%ymm0,%%ymm3                   \n"
      "vmovdqu     %%xmm1,(%[dst])                        \n"
      "vmovdqu     %%xmm2,0x10(%[dst])                    \n"
      "vmovdqu     %%xmm3,0x20(%[dst])                    \n"
      "vextracti128 $1,%%ymm1,0x30(%[dst])                \n"
      "vextracti128 $1,%%ymm2,0x40(%[dst])                \n"
      "vextracti128 $1,%%ymm3,0x50(%[dst])                \n"
      "lea         0x60(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+rm"(width)
      : [shuf0] "m"(kShuffleGrayToRGB24_0), [shuf1] "m"(kShuffleGrayToRGB24_1),
        [shuf2] "m"(kShuffleGrayToRGB24_2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
}

#if defined(LYE_ENABLE_AVX512)
// Converts 32 zero-extended u16 Y samples in zmm0 to 32 clamped gray bytes in
// ymm0. Shared by I400ToRGB24Row_AVX512BW and I400ToRGB24Row_AVX512VBMI.
#define LYE_I400_MATH_AVX512                               \
  "vpsllw      $8,%%zmm0,%%zmm1                        \n" \
  "vporq       %%zmm1,%%zmm0,%%zmm0                    \n" \
  "vpmulhuw    %%zmm11,%%zmm0,%%zmm0                   \n" \
  "vpaddsw     %%zmm12,%%zmm0,%%zmm0                   \n" \
  "vpsraw      $6,%%zmm0,%%zmm0                        \n" \
  "vpmaxsw     %%zmm13,%%zmm0,%%zmm0                   \n" \
  "vpminsw     %%zmm14,%%zmm0,%%zmm0                   \n" \
  "vpmovwb     %%zmm0,%%ymm0                           \n"

// Expands 32 linear gray bytes in ymm0 into 96 RGB24 bytes in zmm4 (0..63) and
// ymm5 (64..95). Shared by I400ToRGB24Row_AVX512BW and J400ToRGB24Row_AVX512BW.
#define LYE_GRAY32_TO_RGB24_AVX512BW_BODY                  \
  "vpermq      %%zmm0,%%zmm18,%%zmm1                   \n" \
  "vpshufb     %%zmm19,%%zmm1,%%zmm2                   \n" \
  "vpshufb     %%zmm20,%%zmm1,%%zmm3                   \n" \
  "vmovdqa64   %%zmm21,%%zmm4                          \n" \
  "vpermi2q    %%zmm3,%%zmm2,%%zmm4                    \n" \
  "vmovdqa64   %%zmm22,%%zmm5                          \n" \
  "vpermi2q    %%zmm3,%%zmm2,%%zmm5                    \n"

// Expands 32 gray bytes in ymm0 into 96 RGB24 bytes in zmm1 (0..63) and ymm2
// (64..95) via VBMI vpermb.
#define LYE_GRAY32_TO_RGB24_AVX512VBMI_BODY                \
  "vpermb      %%zmm0,%%zmm20,%%zmm1                   \n" \
  "vpermb      %%zmm0,%%zmm21,%%zmm2                   \n"

// Expands 64 gray bytes in zmm0 into 192 RGB24 bytes in zmm1..zmm3 via VBMI.
#define LYE_GRAY64_TO_RGB24_AVX512VBMI_BODY                \
  "vpermb      %%zmm0,%%zmm20,%%zmm1                   \n" \
  "vpermb      %%zmm0,%%zmm21,%%zmm2                   \n" \
  "vpermb      %%zmm0,%%zmm22,%%zmm3                   \n"

LYE_TARGET_AVX512BW
void I400ToRGB24Row_AVX512BW(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             const struct libyuv::YuvConstants* yuvconstants,
                             int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastq 96(%[c]),%%zmm11                     \n"   // YG
      "vpbroadcastq 128(%[c]),%%zmm12                     \n"  // YB
      "vpxorq      %%zmm13,%%zmm13,%%zmm13                \n"  // 0
      "vpternlogd  $0xff,%%zmm14,%%zmm14,%%zmm14          \n"
      "vpsrlw      $8,%%zmm14,%%zmm14                     \n"  // 255
      "vmovdqu64   %[dup4q],%%zmm18                       \n"
      "vbroadcasti32x4 %[shuf_a],%%zmm19                  \n"
      "vbroadcasti32x4 %[shuf_b],%%zmm20                  \n"
      "vmovdqu64   %[stitch0],%%zmm21                     \n"
      "vmovdqu64   %[stitch1],%%zmm22                     \n"
      "sub         $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vpmovzxbw   (%[src]),%%zmm0                        \n"
      "lea         0x20(%[src]),%[src]                    "
      "\n" LYE_I400_MATH_AVX512 LYE_GRAY32_TO_RGB24_AVX512BW_BODY
      "vmovdqu8    %%zmm4,(%[dst])                        \n"
      "vmovdqu8    %%ymm5,0x40(%[dst])                    \n"
      "lea         0x60(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "vmovdqu8    (%[src]),%%ymm0%{%%k1%}%{z%}           \n"
      "vpmovzxbw   %%ymm0,%%zmm0                          "
      "\n" LYE_I400_MATH_AVX512 LYE_GRAY32_TO_RGB24_AVX512BW_BODY
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k2                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovd       %k[mask],%%k3                          \n"
      "vmovdqu8    %%zmm4,(%[dst])%{%%k2%}                \n"
      "vmovdqu8    %%ymm5,0x40(%[dst])%{%%k3%}            \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants), [dup4q] "m"(kPermqDup4Q_AVX512BW),
        [shuf_a] "m"(kShuffleGray8ToRGB24_A),
        [shuf_b] "m"(kShuffleGray8ToRGB24_B), [stitch0] "m"(kStitchGray32_0),
        [stitch1] "m"(kStitchGray32_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm11",
        "xmm12", "xmm13", "xmm14", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22",
        "k1", "k2", "k3");
}

LYE_TARGET_AVX512VBMI
void I400ToRGB24Row_AVX512VBMI(const uint8_t* src_y,
                               uint8_t* dst_rgb24,
                               const struct libyuv::YuvConstants* yuvconstants,
                               int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastq 96(%[c]),%%zmm11                     \n"   // YG
      "vpbroadcastq 128(%[c]),%%zmm12                     \n"  // YB
      "vpxorq      %%zmm13,%%zmm13,%%zmm13                \n"  // 0
      "vpternlogd  $0xff,%%zmm14,%%zmm14,%%zmm14          \n"
      "vpsrlw      $8,%%zmm14,%%zmm14                     \n"  // 255
      "vmovdqu8    %[p0],%%zmm20                          \n"
      "vmovdqu8    %[p1],%%zmm21                          \n"
      "sub         $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vpmovzxbw   (%[src]),%%zmm0                        \n"
      "lea         0x20(%[src]),%[src]                    "
      "\n" LYE_I400_MATH_AVX512 LYE_GRAY32_TO_RGB24_AVX512VBMI_BODY
      "vmovdqu8    %%zmm1,(%[dst])                        \n"
      "vmovdqu8    %%ymm2,0x40(%[dst])                    \n"
      "lea         0x60(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "vmovdqu8    (%[src]),%%ymm0%{%%k1%}%{z%}           \n"
      "vpmovzxbw   %%ymm0,%%zmm0                          "
      "\n" LYE_I400_MATH_AVX512 LYE_GRAY32_TO_RGB24_AVX512VBMI_BODY
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k2                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovd       %k[mask],%%k3                          \n"
      "vmovdqu8    %%zmm1,(%[dst])%{%%k2%}                \n"
      "vmovdqu8    %%ymm2,0x40(%[dst])%{%%k3%}            \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants), [p0] "m"(kPermGray64ToRGB24_0),
        [p1] "m"(kPermGray64ToRGB24_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm11", "xmm12", "xmm13",
        "xmm14", "xmm20", "xmm21", "k1", "k2", "k3");
}

LYE_TARGET_AVX512BW
void J400ToRGB24Row_AVX512BW(const uint8_t* src_y,
                             uint8_t* dst_rgb24,
                             int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu64   %[dup4q],%%zmm18                       \n"
      "vbroadcasti32x4 %[shuf_a],%%zmm19                  \n"
      "vbroadcasti32x4 %[shuf_b],%%zmm20                  \n"
      "vmovdqu64   %[stitch0],%%zmm21                     \n"
      "vmovdqu64   %[stitch1],%%zmm22                     \n"
      "sub         $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%ymm0                        \n"
      "lea         0x20(%[src]),%[src]                    "
      "\n" LYE_GRAY32_TO_RGB24_AVX512BW_BODY
      "vmovdqu8    %%zmm4,(%[dst])                        \n"
      "vmovdqu8    %%ymm5,0x40(%[dst])                    \n"
      "lea         0x60(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "vmovdqu8    (%[src]),%%ymm0%{%%k1%}%{z%}           "
      "\n" LYE_GRAY32_TO_RGB24_AVX512BW_BODY
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k2                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovd       %k[mask],%%k3                          \n"
      "vmovdqu8    %%zmm4,(%[dst])%{%%k2%}                \n"
      "vmovdqu8    %%ymm5,0x40(%[dst])%{%%k3%}            \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [dup4q] "m"(kPermqDup4Q_AVX512BW), [shuf_a] "m"(kShuffleGray8ToRGB24_A),
        [shuf_b] "m"(kShuffleGray8ToRGB24_B), [stitch0] "m"(kStitchGray32_0),
        [stitch1] "m"(kStitchGray32_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm18",
        "xmm19", "xmm20", "xmm21", "xmm22", "k1", "k2", "k3");
}

LYE_TARGET_AVX512VBMI
void J400ToRGB24Row_AVX512VBMI(const uint8_t* src_y,
                               uint8_t* dst_rgb24,
                               int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu8    %[p0],%%zmm20                          \n"
      "vmovdqu8    %[p1],%%zmm21                          \n"
      "vmovdqu8    %[p2],%%zmm22                          \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "lea         0x40(%[src]),%[src]                    "
      "\n" LYE_GRAY64_TO_RGB24_AVX512VBMI_BODY
      "vmovdqu8    %%zmm1,(%[dst])                        \n"
      "vmovdqu8    %%zmm2,0x40(%[dst])                    \n"
      "vmovdqu8    %%zmm3,0x80(%[dst])                    \n"
      "lea         0xc0(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k4                           \n"
      "vmovdqu8    (%[src]),%%zmm0%{%%k4%}%{z%}           "
      "\n" LYE_GRAY64_TO_RGB24_AVX512VBMI_BODY
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k1                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovq       %[mask],%%k2                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovq       %[mask],%%k3                           \n"
      "vmovdqu8    %%zmm1,(%[dst])%{%%k1%}                \n"
      "vmovdqu8    %%zmm2,0x40(%[dst])%{%%k2%}            \n"
      "vmovdqu8    %%zmm3,0x80(%[dst])%{%%k3%}            \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_rgb24), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [p0] "m"(kPermGray64ToRGB24_0), [p1] "m"(kPermGray64ToRGB24_1),
        [p2] "m"(kPermGray64ToRGB24_2)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm20", "xmm21",
        "xmm22", "k1", "k2", "k3", "k4");
}

#undef LYE_GRAY64_TO_RGB24_AVX512VBMI_BODY
#undef LYE_GRAY32_TO_RGB24_AVX512VBMI_BODY
#undef LYE_GRAY32_TO_RGB24_AVX512BW_BODY
#undef LYE_I400_MATH_AVX512
#endif  // defined(LYE_ENABLE_AVX512)

// ============================================================================
// 5. RGBToYRow (SSSE3 / AVX2 / AVX512BW / AVX512VNNIVBMI)
// libyuv::ArgbConstants x86 offsets: 0=kRGBToY, 32=kRGBToU, 64=kRGBToV,
//                                    96=kAddY, 128=kAddUV
// ============================================================================

void RGBToYRow_SSSE3(const uint8_t* src_rgb,
                     uint8_t* dst_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
#if defined(__x86_64__)
  // On x86_64, keep shuf0/shuf1 resident in xmm8/xmm9 and split rgb_to_y
  // copies across xmm6/xmm10/xmm11/xmm12 to eliminate per-iteration shuf0
  // reloads and break false dependencies on xmm6.
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psllw       $15,%%xmm5                             \n"
      "packsswb    %%xmm5,%%xmm5                          \n"  // 0x80
      "movdqu      0(%[c]),%%xmm4                         \n"  // rgb_to_y
      "movdqu      96(%[c]),%%xmm7                        \n"  // add_y
      "movdqa      %%xmm4,%%xmm6                          \n"
      "pmaddubsw   %%xmm5,%%xmm6                          \n"
      "phaddw      %%xmm6,%%xmm6                          \n"
      "psubw       %%xmm6,%%xmm7                          \n"  // adjusted bias
      "movdqu      %[shuf0],%%xmm8                        \n"
      "movdqu      %[shuf1],%%xmm9                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      12(%[src]),%%xmm1                      \n"
      "movdqu      24(%[src]),%%xmm2                      \n"
      "movdqu      32(%[src]),%%xmm3                      \n"
      "lea         48(%[src]),%[src]                      \n"
      "pshufb      %%xmm8,%%xmm0                          \n"
      "pshufb      %%xmm8,%%xmm1                          \n"
      "pshufb      %%xmm8,%%xmm2                          \n"
      "pshufb      %%xmm9,%%xmm3                          \n"
      "psubb       %%xmm5,%%xmm0                          \n"
      "psubb       %%xmm5,%%xmm1                          \n"
      "psubb       %%xmm5,%%xmm2                          \n"
      "psubb       %%xmm5,%%xmm3                          \n"
      "movdqa      %%xmm4,%%xmm6                          \n"
      "movdqa      %%xmm4,%%xmm10                         \n"
      "movdqa      %%xmm4,%%xmm11                         \n"
      "movdqa      %%xmm4,%%xmm12                         \n"
      "pmaddubsw   %%xmm0,%%xmm6                          \n"
      "pmaddubsw   %%xmm1,%%xmm10                         \n"
      "pmaddubsw   %%xmm2,%%xmm11                         \n"
      "pmaddubsw   %%xmm3,%%xmm12                         \n"
      "phaddw      %%xmm10,%%xmm6                         \n"
      "phaddw      %%xmm12,%%xmm11                        \n"
      "paddw       %%xmm7,%%xmm6                          \n"
      "paddw       %%xmm7,%%xmm11                         \n"
      "psrlw       $0x8,%%xmm6                            \n"
      "psrlw       $0x8,%%xmm11                           \n"
      "packuswb    %%xmm11,%%xmm6                         \n"
      "movdqu      %%xmm6,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24ToY_0),
        [shuf1] "m"(kShuffleRGB24ToY_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12");
#else
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psllw       $15,%%xmm5                             \n"
      "packsswb    %%xmm5,%%xmm5                          \n"  // 0x80
      "movdqu      0(%[c]),%%xmm4                         \n"  // rgb_to_y
      "movdqu      96(%[c]),%%xmm7                        \n"  // add_y
      "movdqa      %%xmm4,%%xmm6                          \n"
      "pmaddubsw   %%xmm5,%%xmm6                          \n"
      "phaddw      %%xmm6,%%xmm6                          \n"
      "psubw       %%xmm6,%%xmm7                          \n"  // adjusted bias
      "movdqu      %[shuf0],%%xmm6                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      12(%[src]),%%xmm1                      \n"
      "movdqu      24(%[src]),%%xmm2                      \n"
      "movdqu      32(%[src]),%%xmm3                      \n"
      "lea         48(%[src]),%[src]                      \n"
      "pshufb      %%xmm6,%%xmm0                          \n"
      "pshufb      %%xmm6,%%xmm1                          \n"
      "pshufb      %%xmm6,%%xmm2                          \n"
      "pshufb      %[shuf1],%%xmm3                        \n"
      "psubb       %%xmm5,%%xmm0                          \n"
      "psubb       %%xmm5,%%xmm1                          \n"
      "psubb       %%xmm5,%%xmm2                          \n"
      "psubb       %%xmm5,%%xmm3                          \n"
      "movdqa      %%xmm4,%%xmm6                          \n"
      "pmaddubsw   %%xmm0,%%xmm6                          \n"
      "movdqa      %%xmm6,%%xmm0                          \n"
      "movdqa      %%xmm4,%%xmm6                          \n"
      "pmaddubsw   %%xmm1,%%xmm6                          \n"
      "movdqa      %%xmm6,%%xmm1                          \n"
      "movdqa      %%xmm4,%%xmm6                          \n"
      "pmaddubsw   %%xmm2,%%xmm6                          \n"
      "movdqa      %%xmm6,%%xmm2                          \n"
      "movdqa      %%xmm4,%%xmm6                          \n"
      "pmaddubsw   %%xmm3,%%xmm6                          \n"
      "phaddw      %%xmm1,%%xmm0                          \n"
      "phaddw      %%xmm6,%%xmm2                          \n"
      "paddw       %%xmm7,%%xmm0                          \n"
      "paddw       %%xmm7,%%xmm2                          \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm2                            \n"
      "packuswb    %%xmm2,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "movdqu      %[shuf0],%%xmm6                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24ToY_0),
        [shuf1] "m"(kShuffleRGB24ToY_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

void RGBToYRow_AVX2(const uint8_t* src_rgb,
                    uint8_t* dst_y,
                    const struct libyuv::ArgbConstants* argbconstants,
                    int width) {
#if defined(__x86_64__)
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsllw      $15,%%ymm5,%%ymm5                      \n"
      "vpacksswb   %%ymm5,%%ymm5,%%ymm5                   \n"  // 0x80
      "vbroadcasti128 0(%[c]),%%ymm4                     \n"   // rgb_to_y
      "vbroadcasti128 96(%[c]),%%ymm7                    \n"   // add_y
      "vpmaddubsw  %%ymm5,%%ymm4,%%ymm6                   \n"
      "vphaddw     %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpsubw      %%ymm6,%%ymm7,%%ymm7                   \n"
      "vmovdqa     %[perm],%%ymm6                         \n"
      "vmovdqa     %[shuf0],%%ymm8                        \n"
      "vmovdqa     %[shuf1],%%ymm9                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%xmm0                        \n"
      "vinserti128 $1,12(%[src]),%%ymm0,%%ymm0            \n"
      "vmovdqu     24(%[src]),%%xmm1                      \n"
      "vinserti128 $1,36(%[src]),%%ymm1,%%ymm1            \n"
      "vmovdqu     48(%[src]),%%xmm2                      \n"
      "vinserti128 $1,60(%[src]),%%ymm2,%%ymm2            \n"
      "vmovdqu     68(%[src]),%%xmm3                      \n"
      "vinserti128 $1,80(%[src]),%%ymm3,%%ymm3            \n"
      "lea         96(%[src]),%[src]                      \n"
      "vpshufb     %%ymm8,%%ymm0,%%ymm0                   \n"
      "vpshufb     %%ymm8,%%ymm1,%%ymm1                   \n"
      "vpshufb     %%ymm8,%%ymm2,%%ymm2                   \n"
      "vpshufb     %%ymm9,%%ymm3,%%ymm3                   \n"
      "vpsubb      %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpsubb      %%ymm5,%%ymm1,%%ymm1                   \n"
      "vpsubb      %%ymm5,%%ymm2,%%ymm2                   \n"
      "vpsubb      %%ymm5,%%ymm3,%%ymm3                   \n"
      "vpmaddubsw  %%ymm0,%%ymm4,%%ymm0                   \n"
      "vpmaddubsw  %%ymm1,%%ymm4,%%ymm1                   \n"
      "vpmaddubsw  %%ymm2,%%ymm4,%%ymm2                   \n"
      "vpmaddubsw  %%ymm3,%%ymm4,%%ymm3                   \n"
      "vphaddw     %%ymm1,%%ymm0,%%ymm0                   \n"
      "vphaddw     %%ymm3,%%ymm2,%%ymm2                   \n"
      "vpaddw      %%ymm7,%%ymm0,%%ymm0                   \n"
      "vpaddw      %%ymm7,%%ymm2,%%ymm2                   \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm2,%%ymm2                     \n"
      "vpackuswb   %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpermd      %%ymm0,%%ymm6,%%ymm0                   \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y), [width] "+r"(width)
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf0] "m"(kShuffleRGB24ToY_0), [shuf1] "m"(kShuffleRGB24ToY_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9");
#else
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsllw      $15,%%ymm5,%%ymm5                      \n"
      "vpacksswb   %%ymm5,%%ymm5,%%ymm5                   \n"  // 0x80
      "vbroadcasti128 0(%[c]),%%ymm4                     \n"   // rgb_to_y
      "vbroadcasti128 96(%[c]),%%ymm7                    \n"   // add_y
      "vpmaddubsw  %%ymm5,%%ymm4,%%ymm6                   \n"
      "vphaddw     %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpsubw      %%ymm6,%%ymm7,%%ymm7                   \n"
      "vmovdqa     %[perm],%%ymm6                         \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%xmm0                        \n"
      "vinserti128 $1,12(%[src]),%%ymm0,%%ymm0            \n"
      "vmovdqu     24(%[src]),%%xmm1                      \n"
      "vinserti128 $1,36(%[src]),%%ymm1,%%ymm1            \n"
      "vmovdqu     48(%[src]),%%xmm2                      \n"
      "vinserti128 $1,60(%[src]),%%ymm2,%%ymm2            \n"
      "vmovdqu     68(%[src]),%%xmm3                      \n"
      "vinserti128 $1,80(%[src]),%%ymm3,%%ymm3            \n"
      "lea         96(%[src]),%[src]                      \n"
      "vpshufb     %[shuf0],%%ymm0,%%ymm0                 \n"
      "vpshufb     %[shuf0],%%ymm1,%%ymm1                 \n"
      "vpshufb     %[shuf0],%%ymm2,%%ymm2                 \n"
      "vpshufb     %[shuf1],%%ymm3,%%ymm3                 \n"
      "vpsubb      %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpsubb      %%ymm5,%%ymm1,%%ymm1                   \n"
      "vpsubb      %%ymm5,%%ymm2,%%ymm2                   \n"
      "vpsubb      %%ymm5,%%ymm3,%%ymm3                   \n"
      "vpmaddubsw  %%ymm0,%%ymm4,%%ymm0                   \n"
      "vpmaddubsw  %%ymm1,%%ymm4,%%ymm1                   \n"
      "vpmaddubsw  %%ymm2,%%ymm4,%%ymm2                   \n"
      "vpmaddubsw  %%ymm3,%%ymm4,%%ymm3                   \n"
      "vphaddw     %%ymm1,%%ymm0,%%ymm0                   \n"
      "vphaddw     %%ymm3,%%ymm2,%%ymm2                   \n"
      "vpaddw      %%ymm7,%%ymm0,%%ymm0                   \n"
      "vpaddw      %%ymm7,%%ymm2,%%ymm2                   \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm2,%%ymm2                     \n"
      "vpackuswb   %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpermd      %%ymm0,%%ymm6,%%ymm0                   \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf0] "m"(kShuffleRGB24ToY_0), [shuf1] "m"(kShuffleRGB24ToY_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

#if defined(LYE_ENABLE_AVXVNNI)
// 32 pixels/iter RGB24/RAW -> Y via 256-bit VEX-encoded vpdpbusd (eliminates
// vpmaddubsw + vphaddw on Alder Lake / Raptor Lake / Zen 4+ CPUs without
// AVX-512). Uses mandatory %{vex%} prefix so assemblers never emit EVEX.
LYE_TARGET_AVXVNNI
void RGBToYRow_AVXVNNI(const uint8_t* src_rgb,
                       uint8_t* dst_y,
                       const struct libyuv::ArgbConstants* argbconstants,
                       int width) {
  asm volatile(
      "vbroadcasti128 0(%[c]),%%ymm4                     \n"  // rgb_to_y (u8)
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                  \n"
      "vpsllw      $15,%%ymm5,%%ymm5                     \n"
      "vpacksswb   %%ymm5,%%ymm5,%%ymm5                  \n"  // 0x80 (s8)
      "vpmovzxwd   96(%[c]),%%ymm6                       \n"  // add_y (u32)
      "vpxor       %%ymm0,%%ymm0,%%ymm0                  \n"
      "%{vex%} vpdpbusd %%ymm5,%%ymm4,%%ymm0             \n"
      "vpsubd      %%ymm0,%%ymm6,%%ymm6                  \n"  // add_y adj
#if defined(__x86_64__)
      "vmovdqa     %[shuf0],%%ymm8                       \n"
      "vmovdqa     %[shuf1],%%ymm9                       \n"
      "vmovdqa     %[perm],%%ymm10                       \n"
#endif
      ".p2align    4                                     \n"
      "1:                                                \n"
      "vmovdqu     (%[src]),%%xmm7                       \n"
      "vinserti128 $1,12(%[src]),%%ymm7,%%ymm7           \n"
#if defined(__x86_64__)
      "vpshufb     %%ymm8,%%ymm7,%%ymm7                  \n"
#else
      "vpshufb     %[shuf0],%%ymm7,%%ymm7                \n"
#endif
      "vpxor       %%ymm5,%%ymm7,%%ymm7                  \n"
      "vmovdqa     %%ymm6,%%ymm0                         \n"
      "%{vex%} vpdpbusd %%ymm7,%%ymm4,%%ymm0             \n"
      "vmovdqu     24(%[src]),%%xmm7                     \n"
      "vinserti128 $1,36(%[src]),%%ymm7,%%ymm7           \n"
#if defined(__x86_64__)
      "vpshufb     %%ymm8,%%ymm7,%%ymm7                  \n"
#else
      "vpshufb     %[shuf0],%%ymm7,%%ymm7                \n"
#endif
      "vpxor       %%ymm5,%%ymm7,%%ymm7                  \n"
      "vmovdqa     %%ymm6,%%ymm1                         \n"
      "%{vex%} vpdpbusd %%ymm7,%%ymm4,%%ymm1             \n"
      "vpackusdw   %%ymm1,%%ymm0,%%ymm0                  \n"
      "vmovdqu     48(%[src]),%%xmm7                     \n"
      "vinserti128 $1,60(%[src]),%%ymm7,%%ymm7           \n"
#if defined(__x86_64__)
      "vpshufb     %%ymm8,%%ymm7,%%ymm7                  \n"
#else
      "vpshufb     %[shuf0],%%ymm7,%%ymm7                \n"
#endif
      "vpxor       %%ymm5,%%ymm7,%%ymm7                  \n"
      "vmovdqa     %%ymm6,%%ymm2                         \n"
      "%{vex%} vpdpbusd %%ymm7,%%ymm4,%%ymm2             \n"
      "vmovdqu     68(%[src]),%%xmm7                     \n"
      "vinserti128 $1,80(%[src]),%%ymm7,%%ymm7           \n"
#if defined(__x86_64__)
      "vpshufb     %%ymm9,%%ymm7,%%ymm7                  \n"
#else
      "vpshufb     %[shuf1],%%ymm7,%%ymm7                \n"
#endif
      "vpxor       %%ymm5,%%ymm7,%%ymm7                  \n"
      "vmovdqa     %%ymm6,%%ymm3                         \n"
      "%{vex%} vpdpbusd %%ymm7,%%ymm4,%%ymm3             \n"
      "vpackusdw   %%ymm3,%%ymm2,%%ymm2                  \n"
      "lea         96(%[src]),%[src]                     \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                    \n"
      "vpsrlw      $0x8,%%ymm2,%%ymm2                    \n"
      "vpackuswb   %%ymm2,%%ymm0,%%ymm0                  \n"
#if defined(__x86_64__)
      "vpermd      %%ymm0,%%ymm10,%%ymm0                 \n"
#else
      "vmovdqa     %[perm],%%ymm7                        \n"
      "vpermd      %%ymm0,%%ymm7,%%ymm0                  \n"
#endif
      "vmovdqu     %%ymm0,(%[dst])                       \n"
      "lea         0x20(%[dst]),%[dst]                   \n"
      "subl        $0x20,%[width]                        \n"
      "jg          1b                                    \n"
      "vzeroupper                                        \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y),
#if defined(__x86_64__)
        [width] "+r"(width)
#else
        [width] "+rm"(width)
#endif
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf0] "m"(kShuffleRGB24ToY_0), [shuf1] "m"(kShuffleRGB24ToY_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7"
#if defined(__x86_64__)
        ,
        "xmm8", "xmm9", "xmm10"
#endif
  );
}
#endif  // defined(LYE_ENABLE_AVXVNNI)

#if defined(LYE_ENABLE_AVX512)
// Converts 192 RGB24 bytes in zmm0..zmm2 into 64 linear Y bytes in zmm0.
// Shared by RGBToYRow_AVX512BW main loop and tail path.
#define LYE_RGBTOY_AVX512BW_BODY                           \
  "vpermq      %%zmm2,%%zmm23,%%zmm3                   \n" \
  "vmovdqa64   %%zmm0,%%zmm19                          \n" \
  "vpermt2q    %%zmm1,%%zmm21,%%zmm19                  \n" \
  "vpermt2q    %%zmm2,%%zmm22,%%zmm1                   \n" \
  "vpermq      %%zmm0,%%zmm20,%%zmm0                   \n" \
  "vpshufb     %%zmm24,%%zmm0,%%zmm0                   \n" \
  "vpshufb     %%zmm24,%%zmm19,%%zmm19                 \n" \
  "vpshufb     %%zmm24,%%zmm1,%%zmm2                   \n" \
  "vpshufb     %%zmm24,%%zmm3,%%zmm3                   \n" \
  "vpsubb      %%zmm5,%%zmm0,%%zmm0                    \n" \
  "vpsubb      %%zmm5,%%zmm19,%%zmm19                  \n" \
  "vpsubb      %%zmm5,%%zmm2,%%zmm2                    \n" \
  "vpsubb      %%zmm5,%%zmm3,%%zmm3                    \n" \
  "vpmaddubsw  %%zmm0,%%zmm4,%%zmm0                    \n" \
  "vpmaddubsw  %%zmm19,%%zmm4,%%zmm19                  \n" \
  "vpmaddubsw  %%zmm2,%%zmm4,%%zmm2                    \n" \
  "vpmaddubsw  %%zmm3,%%zmm4,%%zmm3                    \n" \
  "vpmaddwd    %%zmm16,%%zmm0,%%zmm0                   \n" \
  "vpmaddwd    %%zmm16,%%zmm19,%%zmm19                 \n" \
  "vpackssdw   %%zmm19,%%zmm0,%%zmm0                   \n" \
  "vpmaddwd    %%zmm16,%%zmm2,%%zmm2                   \n" \
  "vpmaddwd    %%zmm16,%%zmm3,%%zmm3                   \n" \
  "vpackssdw   %%zmm3,%%zmm2,%%zmm2                    \n" \
  "vpaddw      %%zmm17,%%zmm0,%%zmm0                   \n" \
  "vpaddw      %%zmm17,%%zmm2,%%zmm2                   \n" \
  "vpsrlw      $0x8,%%zmm0,%%zmm0                      \n" \
  "vpsrlw      $0x8,%%zmm2,%%zmm2                      \n" \
  "vpackuswb   %%zmm2,%%zmm0,%%zmm0                    \n" \
  "vpermd      %%zmm0,%%zmm25,%%zmm0                   \n"

// Converts 192 RGB24 bytes in zmm0..zmm2 into 64 linear Y bytes in ymm18
// (0..31) and ymm24 (32..63). Shared by RGBToYRow_AVX512VNNIVBMI main & tail.
#define LYE_RGBTOY_AVX512VNNIVBMI_BODY                     \
  "vpermb      %%zmm0,%%zmm20,%%zmm3%{%%k7%}%{z%}      \n" \
  "vpermt2b    %%zmm1,%%zmm21,%%zmm0%{%%k7%}%{z%}      \n" \
  "vpermt2b    %%zmm2,%%zmm22,%%zmm1%{%%k7%}%{z%}      \n" \
  "vpermb      %%zmm2,%%zmm23,%%zmm2%{%%k7%}%{z%}      \n" \
  "vpxorq      %%zmm5,%%zmm3,%%zmm3                    \n" \
  "vmovdqa64   %%zmm17,%%zmm18                         \n" \
  "vpdpbusd    %%zmm3,%%zmm4,%%zmm18                   \n" \
  "vpxorq      %%zmm5,%%zmm0,%%zmm0                    \n" \
  "vmovdqa64   %%zmm17,%%zmm19                         \n" \
  "vpdpbusd    %%zmm0,%%zmm4,%%zmm19                   \n" \
  "vpxorq      %%zmm5,%%zmm1,%%zmm1                    \n" \
  "vmovdqa64   %%zmm17,%%zmm24                         \n" \
  "vpdpbusd    %%zmm1,%%zmm4,%%zmm24                   \n" \
  "vpxorq      %%zmm5,%%zmm2,%%zmm2                    \n" \
  "vmovdqa64   %%zmm17,%%zmm25                         \n" \
  "vpdpbusd    %%zmm2,%%zmm4,%%zmm25                   \n" \
  "vpermt2b    %%zmm19,%%zmm16,%%zmm18                 \n" \
  "vpermt2b    %%zmm25,%%zmm16,%%zmm24                 \n"

LYE_TARGET_AVX512BW
void RGBToYRow_AVX512BW(const uint8_t* src_rgb,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu64   %[q0],%%zmm20                          \n"
      "vmovdqu64   %[q1],%%zmm21                          \n"
      "vmovdqu64   %[q2],%%zmm22                          \n"
      "vmovdqu64   %[q3],%%zmm23                          \n"
      "vbroadcasti64x4 %[shuf],%%zmm24                    \n"
      "vpternlogd  $0xff,%%zmm16,%%zmm16,%%zmm16          \n"
      "vpsllw      $15,%%zmm16,%%zmm5                     \n"
      "vpacksswb   %%zmm5,%%zmm5,%%zmm5                   \n"  // 0x80
      "vpabsw      %%zmm16,%%zmm16                        \n"  // 1
      "vbroadcasti32x4 0(%[c]),%%zmm4                    \n"   // rgb_to_y
      "vbroadcasti32x4 96(%[c]),%%zmm17                  \n"   // add_y
      "vpmaddubsw  %%zmm5,%%zmm4,%%zmm19                  \n"
      "vpmaddwd    %%zmm16,%%zmm19,%%zmm19                \n"
      "vpackssdw   %%zmm19,%%zmm19,%%zmm19                \n"
      "vpsubw      %%zmm19,%%zmm17,%%zmm17                \n"
      "vmovdqu32   %[perm],%%zmm25                        \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    64(%[src]),%%zmm1                      \n"
      "vmovdqu8    128(%[src]),%%zmm2                     \n"
      "lea         192(%[src]),%[src]                     "
      "\n" LYE_RGBTOY_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])                        \n"
      "lea         0x40(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k4                           \n"
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k1                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovq       %[mask],%%k2                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovq       %[mask],%%k3                           \n"
      "vmovdqu8    (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu8    64(%[src]),%%zmm1%{%%k2%}%{z%}         \n"
      "vmovdqu8    128(%[src]),%%zmm2%{%%k3%}%{z%}        "
      "\n" LYE_RGBTOY_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k4%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(argbconstants), [q0] "m"(kPermqRGB24To4Px_0),
        [q1] "m"(kPermqRGB24To4Px_1), [q2] "m"(kPermqRGB24To4Px_2),
        [q3] "m"(kPermqRGB24To4Px_3), [shuf] "m"(kShuffleRGB24ToARGB_256),
        [perm] "m"(kPermdARGBToY_AVX512BW)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm16",
        "xmm17", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24", "xmm25",
        "k1", "k2", "k3", "k4");
}

LYE_TARGET_AVX512VNNIVBMI
void RGBToYRow_AVX512VNNIVBMI(const uint8_t* src_rgb,
                              uint8_t* dst_y,
                              const struct libyuv::ArgbConstants* argbconstants,
                              int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu8    %[p0],%%zmm20                          \n"
      "vmovdqu8    %[p1],%%zmm21                          \n"
      "vmovdqu8    %[p2],%%zmm22                          \n"
      "vmovdqu8    %[p3],%%zmm23                          \n"
      "movabs      $0x7777777777777777,%[temp]            \n"
      "kmovq       %[temp],%%k7                           \n"
      "vpternlogd  $0xff,%%zmm16,%%zmm16,%%zmm16          \n"
      "vpsllw      $15,%%zmm16,%%zmm5                     \n"
      "vpacksswb   %%zmm5,%%zmm5,%%zmm5                   \n"  // 0x80
      "vbroadcasti32x4 0(%[c]),%%zmm4                    \n"   // rgb_to_y
      "vpmovzxwd   96(%[c]),%%zmm17                      \n"   // add_y (u32)
      "vpxorq      %%zmm0,%%zmm0,%%zmm0                   \n"
      "vpdpbusd    %%zmm5,%%zmm4,%%zmm0                   \n"
      "vpsubd      %%zmm0,%%zmm17,%%zmm17                 \n"
      "vbroadcasti64x4 %[perm],%%zmm16                    \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    64(%[src]),%%zmm1                      \n"
      "vmovdqu8    128(%[src]),%%zmm2                     \n"
      "lea         192(%[src]),%[src]                     "
      "\n" LYE_RGBTOY_AVX512VNNIVBMI_BODY
      "vmovdqu8    %%ymm18,(%[dst])                       \n"
      "vmovdqu8    %%ymm24,0x20(%[dst])                   \n"
      "lea         0x40(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k4                           \n"
      "kshiftrq    $32,%%k4,%%k5                          \n"
      "lea         (%q[width],%q[width],2),%k[width]      \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovq       %[mask],%%k1                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovq       %[mask],%%k2                           \n"
      "xor         %k[mask],%k[mask]                      \n"
      "sub         $0x40,%k[width]                        \n"
      "cmovg       %[temp],%[mask]                        \n"
      "bzhi        %q[width],%[mask],%[mask]              \n"
      "kmovq       %[mask],%%k3                           \n"
      "vmovdqu8    (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu8    64(%[src]),%%zmm1%{%%k2%}%{z%}         \n"
      "vmovdqu8    128(%[src]),%%zmm2%{%%k3%}%{z%}        "
      "\n" LYE_RGBTOY_AVX512VNNIVBMI_BODY
      "vmovdqu8    %%ymm18,(%[dst])%{%%k4%}               \n"
      "vmovdqu8    %%ymm24,0x20(%[dst])%{%%k5%}           \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(argbconstants), [p0] "m"(kPermRGB24ToARGB_0),
        [p1] "m"(kPermRGB24ToARGB_1), [p2] "m"(kPermRGB24ToARGB_2),
        [p3] "m"(kPermRGB24ToARGB_3), [perm] "m"(kPermbDWordByte1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm16",
        "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23", "xmm24",
        "xmm25", "k1", "k2", "k3", "k4", "k5", "k7");
}

#undef LYE_RGBTOY_AVX512VNNIVBMI_BODY
#undef LYE_RGBTOY_AVX512BW_BODY
#endif  // defined(LYE_ENABLE_AVX512)

// ============================================================================
// 6-7. RGBToNV12UVRow & RGBToUVRow (SSSE3 / AVX2 / AVX512BW / AVX512VNNIVBMI)
// ============================================================================

// Shared SSSE3 8x2 -> 4 U (bytes 0..3) and 4 V (bytes 4..7) in xmm2.
#define LYE_RGBTOUV_SSSE3_CORE(add_uv_op)                     \
  "movdqu      (%[src]),%%xmm0                            \n" \
  "movdqu      8(%[src]),%%xmm1                           \n" \
  "movdqu      0x00(%[src],%[stride],1),%%xmm2            \n" \
  "movdqu      8(%[src],%[stride],1),%%xmm3               \n" \
  "pshufb      %%xmm7,%%xmm0                              \n" \
  "pshufb      %[shuf1],%%xmm1                            \n" \
  "pshufb      %%xmm7,%%xmm2                              \n" \
  "pshufb      %[shuf1],%%xmm3                            \n" \
  "pmaddubsw   %%xmm6,%%xmm0                              \n" \
  "pmaddubsw   %%xmm6,%%xmm1                              \n" \
  "pmaddubsw   %%xmm6,%%xmm2                              \n" \
  "pmaddubsw   %%xmm6,%%xmm3                              \n" \
  "paddw       %%xmm2,%%xmm0                              \n" \
  "paddw       %%xmm3,%%xmm1                              \n" \
  "pxor        %%xmm2,%%xmm2                              \n" \
  "psrlw       $1,%%xmm0                                  \n" \
  "psrlw       $1,%%xmm1                                  \n" \
  "pavgw       %%xmm2,%%xmm0                              \n" \
  "pavgw       %%xmm2,%%xmm1                              \n" \
  "packuswb    %%xmm1,%%xmm0                              \n" \
  "movdqu      " add_uv_op ",%%xmm2                       \n" \
  "movdqa      %%xmm0,%%xmm1                              \n" \
  "pmaddubsw   %%xmm4,%%xmm0                              \n" \
  "pmaddubsw   %%xmm5,%%xmm1                              \n" \
  "phaddw      %%xmm1,%%xmm0                              \n" \
  "psubw       %%xmm0,%%xmm2                              \n" \
  "psrlw       $0x8,%%xmm2                                \n" \
  "packuswb    %%xmm2,%%xmm2                              \n"

void RGBToNV12UVRow_SSSE3(const uint8_t* src_rgb,
                          int src_stride_rgb,
                          uint8_t* dst_uv,
                          const struct libyuv::ArgbConstants* argbconstants,
                          int width) {
#if defined(__x86_64__)
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "movdqu      32(%[c]),%%xmm4                        \n"  // rgb_to_u
      "movdqu      64(%[c]),%%xmm5                        \n"  // rgb_to_v
      "pcmpeqb     %%xmm6,%%xmm6                          \n"
      "pabsb       %%xmm6,%%xmm6                          \n"  // 0x0101
      "movdqu      %[shuf0],%%xmm7                        \n"
      "movdqu      128(%[c]),%%xmm8                       \n"  // add_uv
      "movdqu      %[shuf1],%%xmm9                        \n"
      "pxor        %%xmm10,%%xmm10                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src0]),%%xmm0                       \n"
      "movdqu      8(%[src0]),%%xmm1                      \n"
      "movdqu      (%[src1]),%%xmm2                       \n"
      "movdqu      8(%[src1]),%%xmm3                      \n"
      "pshufb      %%xmm7,%%xmm0                          \n"
      "pshufb      %%xmm9,%%xmm1                          \n"
      "pshufb      %%xmm7,%%xmm2                          \n"
      "pshufb      %%xmm9,%%xmm3                          \n"
      "pmaddubsw   %%xmm6,%%xmm0                          \n"
      "pmaddubsw   %%xmm6,%%xmm1                          \n"
      "pmaddubsw   %%xmm6,%%xmm2                          \n"
      "pmaddubsw   %%xmm6,%%xmm3                          \n"
      "paddw       %%xmm2,%%xmm0                          \n"
      "paddw       %%xmm3,%%xmm1                          \n"
      "psrlw       $1,%%xmm0                              \n"
      "psrlw       $1,%%xmm1                              \n"
      "pavgw       %%xmm10,%%xmm0                         \n"
      "pavgw       %%xmm10,%%xmm1                         \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqa      %%xmm8,%%xmm2                          \n"
      "movdqa      %%xmm0,%%xmm1                          \n"
      "pmaddubsw   %%xmm4,%%xmm0                          \n"
      "pmaddubsw   %%xmm5,%%xmm1                          \n"
      "phaddw      %%xmm1,%%xmm0                          \n"
      "psubw       %%xmm0,%%xmm2                          \n"
      "psrlw       $0x8,%%xmm2                            \n"
      "packuswb    %%xmm2,%%xmm2                          \n"
      "movdqa      %%xmm2,%%xmm0                          \n"
      "psrldq      $4,%%xmm0                              \n"
      "punpcklbw   %%xmm0,%%xmm2                          \n"
      "movq        %%xmm2,(%[dst])                        \n"
      "lea         0x18(%[src0]),%[src0]                  \n"
      "lea         0x18(%[src1]),%[src1]                  \n"
      "lea         0x8(%[dst]),%[dst]                     \n"
      "sub         $0x8,%[width]                          \n"
      "jg          1b                                     \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst] "+r"(dst_uv),
        [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_SSSE3_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10");
#else
  asm volatile(
      "movdqu      32(%[c]),%%xmm4                        \n"  // rgb_to_u
      "movdqu      64(%[c]),%%xmm5                        \n"  // rgb_to_v
      "pcmpeqb     %%xmm6,%%xmm6                          \n"
      "pabsb       %%xmm6,%%xmm6                          \n"  // 0x0101
      "movdqu      %[shuf0],%%xmm7                        \n"
      ".p2align    4                                      \n"
      "1:                                                 "
      "\n" LYE_RGBTOUV_SSSE3_CORE("128(%[c])")
      // xmm2 low 8 bytes: U0 U1 U2 U3 V0 V1 V2 V3
      "movdqa      %%xmm2,%%xmm0                          \n"
      "psrldq      $4,%%xmm0                              \n"  // V0 V1 V2 V3
      "punpcklbw   %%xmm0,%%xmm2                          \n"  // U0 V0..U3 V3
      "movq        %%xmm2,(%[dst])                        \n"
      "lea         0x18(%[src]),%[src]                    \n"
      "lea         0x8(%[dst]),%[dst]                     \n"
      "subl        $0x8,%[width]                          \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uv), [width] "+m"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_SSSE3_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

void RGBToUVRow_SSSE3(const uint8_t* src_rgb,
                      int src_stride_rgb,
                      uint8_t* dst_u,
                      uint8_t* dst_v,
                      const struct libyuv::ArgbConstants* argbconstants,
                      int width) {
#if defined(__x86_64__)
  // Single-row 4:2:2 / odd-height fast path: (2*(p0+p1)+2)>>2 == (p0+p1+1)>>1.
  // Eliminates redundant second-row loads, shuffles, pmaddubsw, paddw, psrlw.
  if (src_stride_rgb == 0) {
    asm volatile(
        "movdqu      32(%[c]),%%xmm4                        \n"  // rgb_to_u
        "movdqu      64(%[c]),%%xmm5                        \n"  // rgb_to_v
        "pcmpeqb     %%xmm6,%%xmm6                          \n"
        "pabsb       %%xmm6,%%xmm6                          \n"  // 0x0101
        "movdqu      %[shuf0],%%xmm7                        \n"
        "movdqu      128(%[c]),%%xmm8                       \n"  // add_uv
        "movdqu      %[shuf1],%%xmm9                        \n"
        "pxor        %%xmm10,%%xmm10                        \n"
        ".p2align    4                                      \n"
        "1:                                                 \n"
        "movdqu      (%[src0]),%%xmm0                       \n"
        "movdqu      8(%[src0]),%%xmm1                      \n"
        "pshufb      %%xmm7,%%xmm0                          \n"
        "pshufb      %%xmm9,%%xmm1                          \n"
        "pmaddubsw   %%xmm6,%%xmm0                          \n"
        "pmaddubsw   %%xmm6,%%xmm1                          \n"
        "pavgw       %%xmm10,%%xmm0                         \n"
        "pavgw       %%xmm10,%%xmm1                         \n"
        "packuswb    %%xmm1,%%xmm0                          \n"
        "movdqa      %%xmm8,%%xmm2                          \n"
        "movdqa      %%xmm0,%%xmm1                          \n"
        "pmaddubsw   %%xmm4,%%xmm0                          \n"
        "pmaddubsw   %%xmm5,%%xmm1                          \n"
        "phaddw      %%xmm1,%%xmm0                          \n"
        "psubw       %%xmm0,%%xmm2                          \n"
        "psrlw       $0x8,%%xmm2                            \n"
        "packuswb    %%xmm2,%%xmm2                          \n"
        "movd        %%xmm2,(%[dst_u])                      \n"
        "psrldq      $4,%%xmm2                              \n"
        "movd        %%xmm2,(%[dst_v])                      \n"
        "lea         0x18(%[src0]),%[src0]                  \n"
        "lea         0x4(%[dst_u]),%[dst_u]                 \n"
        "lea         0x4(%[dst_v]),%[dst_v]                 \n"
        "sub         $0x8,%[width]                          \n"
        "jg          1b                                     \n"
        : [src0] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
          [width] "+r"(width)
        : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
          [shuf1] "m"(kShuffleRGB24Pairs_SSSE3_1)
        : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm4", "xmm5", "xmm6",
          "xmm7", "xmm8", "xmm9", "xmm10");
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "movdqu      32(%[c]),%%xmm4                        \n"  // rgb_to_u
      "movdqu      64(%[c]),%%xmm5                        \n"  // rgb_to_v
      "pcmpeqb     %%xmm6,%%xmm6                          \n"
      "pabsb       %%xmm6,%%xmm6                          \n"  // 0x0101
      "movdqu      %[shuf0],%%xmm7                        \n"
      "movdqu      128(%[c]),%%xmm8                       \n"  // add_uv
      "movdqu      %[shuf1],%%xmm9                        \n"
      "pxor        %%xmm10,%%xmm10                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src0]),%%xmm0                       \n"
      "movdqu      8(%[src0]),%%xmm1                      \n"
      "movdqu      (%[src1]),%%xmm2                       \n"
      "movdqu      8(%[src1]),%%xmm3                      \n"
      "pshufb      %%xmm7,%%xmm0                          \n"
      "pshufb      %%xmm9,%%xmm1                          \n"
      "pshufb      %%xmm7,%%xmm2                          \n"
      "pshufb      %%xmm9,%%xmm3                          \n"
      "pmaddubsw   %%xmm6,%%xmm0                          \n"
      "pmaddubsw   %%xmm6,%%xmm1                          \n"
      "pmaddubsw   %%xmm6,%%xmm2                          \n"
      "pmaddubsw   %%xmm6,%%xmm3                          \n"
      "paddw       %%xmm2,%%xmm0                          \n"
      "paddw       %%xmm3,%%xmm1                          \n"
      "psrlw       $1,%%xmm0                              \n"
      "psrlw       $1,%%xmm1                              \n"
      "pavgw       %%xmm10,%%xmm0                         \n"
      "pavgw       %%xmm10,%%xmm1                         \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqa      %%xmm8,%%xmm2                          \n"
      "movdqa      %%xmm0,%%xmm1                          \n"
      "pmaddubsw   %%xmm4,%%xmm0                          \n"
      "pmaddubsw   %%xmm5,%%xmm1                          \n"
      "phaddw      %%xmm1,%%xmm0                          \n"
      "psubw       %%xmm0,%%xmm2                          \n"
      "psrlw       $0x8,%%xmm2                            \n"
      "packuswb    %%xmm2,%%xmm2                          \n"
      "movd        %%xmm2,(%[dst_u])                      \n"
      "psrldq      $4,%%xmm2                              \n"
      "movd        %%xmm2,(%[dst_v])                      \n"
      "lea         0x18(%[src0]),%[src0]                  \n"
      "lea         0x18(%[src1]),%[src1]                  \n"
      "lea         0x4(%[dst_u]),%[dst_u]                 \n"
      "lea         0x4(%[dst_v]),%[dst_v]                 \n"
      "sub         $0x8,%[width]                          \n"
      "jg          1b                                     \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_SSSE3_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10");
#else
  // Stage the 3 small ArgbConstants vectors on the stack so the asm block
  // needs only 4 GPRs (safe under -m32 -fPIC -fno-omit-frame-pointer).
  alignas(16) int8_t rgb_to_u[16];
  alignas(16) int8_t rgb_to_v[16];
  alignas(16) uint16_t add_uv[8];
  std::memcpy(rgb_to_u, argbconstants->kRGBToU, sizeof(rgb_to_u));
  std::memcpy(rgb_to_v, argbconstants->kRGBToV, sizeof(rgb_to_v));
  std::memcpy(add_uv, argbconstants->kAddUV, sizeof(add_uv));
  asm volatile(
      "movdqu      %[rgb_to_u],%%xmm4                     \n"
      "movdqu      %[rgb_to_v],%%xmm5                     \n"
      "pcmpeqb     %%xmm6,%%xmm6                          \n"
      "pabsb       %%xmm6,%%xmm6                          \n"
      "movdqu      %[shuf0],%%xmm7                        \n"
      "sub         %[dst_u],%[dst_v]                      \n"
      ".p2align    4                                      \n"
      "1:                                                 "
      "\n" LYE_RGBTOUV_SSSE3_CORE("%[add_uv]")
      "movd        %%xmm2,(%[dst_u])                      \n"
      "psrldq      $4,%%xmm2                              \n"
      "movd        %%xmm2,0x00(%[dst_u],%[dst_v],1)       \n"
      "lea         0x18(%[src]),%[src]                    \n"
      "lea         0x4(%[dst_u]),%[dst_u]                 \n"
      "subl        $0x8,%[width]                          \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+m"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [rgb_to_u] "m"(rgb_to_u), [rgb_to_v] "m"(rgb_to_v),
        [add_uv] "m"(add_uv), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_SSSE3_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

#undef LYE_RGBTOUV_SSSE3_CORE

#if defined(__x86_64__)
// Shared x86_64 AVX2 16x2 -> 8 U (xmm0 low 8 B) and 8 V (ymm0 high lane low
// 8 B), keeping add_uv (ymm8), shuf1 (ymm9), and zero (ymm10) resident and
// using dedicated src0/src1 pointers to avoid indexed-load unlamination.
#define LYE_RGBTOUV_AVX2_X64_CORE                             \
  "vmovdqu     (%[src0]),%%xmm0                           \n" \
  "vinserti128 $1,12(%[src0]),%%ymm0,%%ymm0               \n" \
  "vmovdqu     24(%[src0]),%%xmm1                         \n" \
  "vinserti128 $1,32(%[src0]),%%ymm1,%%ymm1               \n" \
  "vmovdqu     (%[src1]),%%xmm2                           \n" \
  "vinserti128 $1,12(%[src1]),%%ymm2,%%ymm2               \n" \
  "vmovdqu     24(%[src1]),%%xmm3                         \n" \
  "vinserti128 $1,32(%[src1]),%%ymm3,%%ymm3               \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm0                       \n" \
  "vpshufb     %%ymm9,%%ymm1,%%ymm1                       \n" \
  "vpshufb     %%ymm7,%%ymm2,%%ymm2                       \n" \
  "vpshufb     %%ymm9,%%ymm3,%%ymm3                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm0,%%ymm0                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm1,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm2,%%ymm2                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm3,%%ymm3                       \n" \
  "vpaddw      %%ymm0,%%ymm2,%%ymm0                       \n" \
  "vpaddw      %%ymm1,%%ymm3,%%ymm1                       \n" \
  "vpsrlw      $1,%%ymm0,%%ymm0                           \n" \
  "vpsrlw      $1,%%ymm1,%%ymm1                           \n" \
  "vpavgw      %%ymm10,%%ymm0,%%ymm0                      \n" \
  "vpavgw      %%ymm10,%%ymm1,%%ymm1                      \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                        \n" \
  "vpmaddubsw  %%ymm5,%%ymm0,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm4,%%ymm0,%%ymm0                       \n" \
  "vphaddw     %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                        \n" \
  "vpsubw      %%ymm0,%%ymm8,%%ymm0                       \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n"
#else
// Shared 32-bit AVX2 16x2 -> 8 U (xmm0 low 8 B) and 8 V (ymm0 high lane low
// 8 B) within the 8-XMM / low-GPR 32-bit x86 PIC register budget.
#define LYE_RGBTOUV_AVX2_CORE(add_uv_op)                      \
  "vmovdqu     (%[src]),%%xmm0                            \n" \
  "vinserti128 $1,12(%[src]),%%ymm0,%%ymm0                \n" \
  "vmovdqu     24(%[src]),%%xmm1                          \n" \
  "vinserti128 $1,32(%[src]),%%ymm1,%%ymm1                \n" \
  "vmovdqu     0x00(%[src],%[stride],1),%%xmm2            \n" \
  "vinserti128 $1,12(%[src],%[stride],1),%%ymm2,%%ymm2    \n" \
  "vmovdqu     24(%[src],%[stride],1),%%xmm3              \n" \
  "vinserti128 $1,32(%[src],%[stride],1),%%ymm3,%%ymm3    \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm0                       \n" \
  "vpshufb     %[shuf1],%%ymm1,%%ymm1                     \n" \
  "vpshufb     %%ymm7,%%ymm2,%%ymm2                       \n" \
  "vpshufb     %[shuf1],%%ymm3,%%ymm3                     \n" \
  "vpmaddubsw  %%ymm6,%%ymm0,%%ymm0                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm1,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm2,%%ymm2                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm3,%%ymm3                       \n" \
  "vpaddw      %%ymm0,%%ymm2,%%ymm0                       \n" \
  "vpaddw      %%ymm1,%%ymm3,%%ymm1                       \n" \
  "vpxor       %%ymm2,%%ymm2,%%ymm2                       \n" \
  "vpsrlw      $1,%%ymm0,%%ymm0                           \n" \
  "vpsrlw      $1,%%ymm1,%%ymm1                           \n" \
  "vpavgw      %%ymm2,%%ymm0,%%ymm0                       \n" \
  "vpavgw      %%ymm2,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                        \n" \
  "vmovdqu     " add_uv_op ",%%ymm2                       \n" \
  "vpmaddubsw  %%ymm5,%%ymm0,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm4,%%ymm0,%%ymm0                       \n" \
  "vphaddw     %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                        \n" \
  "vpsubw      %%ymm0,%%ymm2,%%ymm0                       \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n"
#endif

void RGBToNV12UVRow_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
#if defined(__x86_64__)
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "vbroadcasti128 32(%[c]),%%ymm4                     \n"  // rgb_to_u
      "vbroadcasti128 64(%[c]),%%ymm5                     \n"  // rgb_to_v
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"  // 0x0101
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      "vmovdqu     128(%[c]),%%ymm8                       \n"  // add_uv
      "vmovdqa     %[shuf1],%%ymm9                        \n"
      "vpxor       %%ymm10,%%ymm10,%%ymm10                \n"
      ".p2align    4                                      \n"
      "1:                                                 "
      "\n" LYE_RGBTOUV_AVX2_X64_CORE
      "vextracti128 $1,%%ymm0,%%xmm1                      \n"
      "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                   \n"
      "vmovdqu     %%xmm0,(%[dst])                        \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst] "+r"(dst_uv),
        [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10");
#else
  asm volatile(
      "vbroadcasti128 32(%[c]),%%ymm4                     \n"  // rgb_to_u
      "vbroadcasti128 64(%[c]),%%ymm5                     \n"  // rgb_to_v
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"  // 0x0101
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      ".p2align    4                                      \n"
      "1:                                                 "
      "\n" LYE_RGBTOUV_AVX2_CORE("128(%[c])")
      "vextracti128 $1,%%ymm0,%%xmm1                      \n"
      "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                   \n"
      "vmovdqu     %%xmm0,(%[dst])                        \n"
      "lea         0x30(%[src]),%[src]                    \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uv), [width] "+m"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

#if defined(LYE_ENABLE_RGB24_FUSED_AVX2)
// Shared x86_64 AVX2 constant setup for single-pass fused RGB24 -> 4:2:0/4:2:2
// kernels (keeps ymm6..ymm15 resident).
#define LYE_AVX2_RGB24_FUSED_SETUP                            \
  "vpcmpeqb    %%ymm15,%%ymm15,%%ymm15                    \n" \
  "vpsllw      $15,%%ymm15,%%ymm15                        \n" \
  "vpacksswb   %%ymm15,%%ymm15,%%ymm15                    \n" \
  "vbroadcasti128 0(%[c]),%%ymm14                         \n" \
  "vbroadcasti128 96(%[c]),%%ymm13                        \n" \
  "vpmaddubsw  %%ymm15,%%ymm14,%%ymm0                     \n" \
  "vphaddw     %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vpsubw      %%ymm0,%%ymm13,%%ymm13                     \n" \
  "vbroadcasti128 32(%[c]),%%ymm12                        \n" \
  "vbroadcasti128 64(%[c]),%%ymm11                        \n" \
  "vpcmpeqb    %%ymm10,%%ymm10,%%ymm10                    \n" \
  "vpabsb      %%ymm10,%%ymm10                            \n" \
  "vmovdqu     128(%[c]),%%ymm9                           \n" \
  "vmovdqa     %[perm],%%ymm8                             \n" \
  "vmovdqa     %[shuf_y0],%%ymm7                          \n" \
  "vpxor       %%ymm6,%%ymm6,%%ymm6                       \n"

// Shared single-pass 2-row 16 px x 2 rows/iter core (zero over-read): writes
// 16 Y bytes each to dst_y0/dst_y1 and leaves 8 U bytes in xmm0[0..7] + 8 V
// bytes in ymm0_hi[0..7].
#define LYE_AVX2_RGB24_TO_420_CORE                            \
  "vmovdqu     (%[src0]),%%xmm0                           \n" \
  "vinserti128 $1,12(%[src0]),%%ymm0,%%ymm0               \n" \
  "vmovdqu     24(%[src0]),%%xmm1                         \n" \
  "vinserti128 $1,32(%[src0]),%%ymm1,%%ymm1               \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm2                       \n" \
  "vpshufb     %[shuf_y1],%%ymm1,%%ymm3                   \n" \
  "vpsubb      %%ymm15,%%ymm2,%%ymm2                      \n" \
  "vpsubb      %%ymm15,%%ymm3,%%ymm3                      \n" \
  "vpmaddubsw  %%ymm2,%%ymm14,%%ymm2                      \n" \
  "vpmaddubsw  %%ymm3,%%ymm14,%%ymm3                      \n" \
  "vphaddw     %%ymm3,%%ymm2,%%ymm2                       \n" \
  "vpaddw      %%ymm13,%%ymm2,%%ymm2                      \n" \
  "vpsrlw      $0x8,%%ymm2,%%ymm2                         \n" \
  "vpackuswb   %%ymm2,%%ymm2,%%ymm2                       \n" \
  "vpermd      %%ymm2,%%ymm8,%%ymm2                       \n" \
  "vmovdqu     %%xmm2,(%[dst_y0])                         \n" \
  "vpshufb     %[shuf_p0],%%ymm0,%%ymm4                   \n" \
  "vpshufb     %[shuf_p1],%%ymm1,%%ymm5                   \n" \
  "vpmaddubsw  %%ymm10,%%ymm4,%%ymm4                      \n" \
  "vpmaddubsw  %%ymm10,%%ymm5,%%ymm5                      \n" \
  "vmovdqu     (%[src1]),%%xmm0                           \n" \
  "vinserti128 $1,12(%[src1]),%%ymm0,%%ymm0               \n" \
  "vmovdqu     24(%[src1]),%%xmm1                         \n" \
  "vinserti128 $1,32(%[src1]),%%ymm1,%%ymm1               \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm2                       \n" \
  "vpshufb     %[shuf_y1],%%ymm1,%%ymm3                   \n" \
  "vpsubb      %%ymm15,%%ymm2,%%ymm2                      \n" \
  "vpsubb      %%ymm15,%%ymm3,%%ymm3                      \n" \
  "vpmaddubsw  %%ymm2,%%ymm14,%%ymm2                      \n" \
  "vpmaddubsw  %%ymm3,%%ymm14,%%ymm3                      \n" \
  "vphaddw     %%ymm3,%%ymm2,%%ymm2                       \n" \
  "vpaddw      %%ymm13,%%ymm2,%%ymm2                      \n" \
  "vpsrlw      $0x8,%%ymm2,%%ymm2                         \n" \
  "vpackuswb   %%ymm2,%%ymm2,%%ymm2                       \n" \
  "vpermd      %%ymm2,%%ymm8,%%ymm2                       \n" \
  "vmovdqu     %%xmm2,(%[dst_y1])                         \n" \
  "vpshufb     %[shuf_p0],%%ymm0,%%ymm0                   \n" \
  "vpshufb     %[shuf_p1],%%ymm1,%%ymm1                   \n" \
  "vpmaddubsw  %%ymm10,%%ymm0,%%ymm0                      \n" \
  "vpmaddubsw  %%ymm10,%%ymm1,%%ymm1                      \n" \
  "vpaddw      %%ymm4,%%ymm0,%%ymm0                       \n" \
  "vpaddw      %%ymm5,%%ymm1,%%ymm1                       \n" \
  "vpsrlw      $1,%%ymm0,%%ymm0                           \n" \
  "vpsrlw      $1,%%ymm1,%%ymm1                           \n" \
  "vpavgw      %%ymm6,%%ymm0,%%ymm0                       \n" \
  "vpavgw      %%ymm6,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                        \n" \
  "vpmaddubsw  %%ymm11,%%ymm0,%%ymm1                      \n" \
  "vpmaddubsw  %%ymm12,%%ymm0,%%ymm0                      \n" \
  "vphaddw     %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                        \n" \
  "vpsubw      %%ymm0,%%ymm9,%%ymm0                       \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n"

// Single-pass 2-row register-fused RGB24/RAW -> NV12 (16 px x 2 rows/iter,
// zero over-read).
void RGB24ToNV12Row_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      LYE_AVX2_RGB24_FUSED_SETUP
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_AVX2_RGB24_TO_420_CORE
      "vextracti128 $1,%%ymm0,%%xmm1                      \n"
      "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                   \n"
      "vmovdqu     %%xmm0,(%[dst_uv])                     \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x10(%[dst_y0]),%[dst_y0]              \n"
      "lea         0x10(%[dst_y1]),%[dst_y1]              \n"
      "lea         0x10(%[dst_uv]),%[dst_uv]              \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

// Single-pass 2-row register-fused RGB24/RAW -> I420 (16 px x 2 rows/iter,
// zero over-read).
void RGB24ToI420Row_AVX2(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      LYE_AVX2_RGB24_FUSED_SETUP
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_AVX2_RGB24_TO_420_CORE
      "vmovq       %%xmm0,(%[dst_u])                      \n"
      "vextracti128 $1,%%ymm0,%%xmm0                      \n"
      "vmovq       %%xmm0,(%[dst_v])                      \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x10(%[dst_y0]),%[dst_y0]              \n"
      "lea         0x10(%[dst_y1]),%[dst_y1]              \n"
      "lea         0x8(%[dst_u]),%[dst_u]                 \n"
      "lea         0x8(%[dst_v]),%[dst_v]                 \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+r"(width)
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

// Single-pass zero-buffer RGB24/RAW -> packed 4:2:2 (YUY2 or UYVY), 16 px/iter
// (48 B load -> 32 B store, zero over-read). In AT&T syntax,
// vpunpck{l,h}bw SECOND, FIRST, DST yields [FIRST[i], SECOND[i], ...].
#define LYE_AVX2_RGB24_TO_422_BODY(FIRST_XMM, SECOND_XMM)       \
  LYE_AVX2_RGB24_FUSED_SETUP                                    \
  "vmovdqa     %[shuf_p0],%%ymm4                            \n" \
  "vmovdqa     %[shuf_p1],%%ymm5                            \n" \
  ".p2align    4                                            \n" \
  "1:                                                       \n" \
  "vmovdqu     (%[src]),%%xmm0                              \n" \
  "vinserti128 $1,12(%[src]),%%ymm0,%%ymm0                  \n" \
  "vmovdqu     24(%[src]),%%xmm1                            \n" \
  "vinserti128 $1,32(%[src]),%%ymm1,%%ymm1                  \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm2                         \n" \
  "vpshufb     %[shuf_y1],%%ymm1,%%ymm3                     \n" \
  "vpsubb      %%ymm15,%%ymm2,%%ymm2                        \n" \
  "vpsubb      %%ymm15,%%ymm3,%%ymm3                        \n" \
  "vpmaddubsw  %%ymm2,%%ymm14,%%ymm2                        \n" \
  "vpmaddubsw  %%ymm3,%%ymm14,%%ymm3                        \n" \
  "vphaddw     %%ymm3,%%ymm2,%%ymm2                         \n" \
  "vpaddw      %%ymm13,%%ymm2,%%ymm2                        \n" \
  "vpsrlw      $0x8,%%ymm2,%%ymm2                           \n" \
  "vpackuswb   %%ymm2,%%ymm2,%%ymm2                         \n" \
  "vpermd      %%ymm2,%%ymm8,%%ymm2                         \n" \
  "vpshufb     %%ymm4,%%ymm0,%%ymm0                         \n" \
  "vpshufb     %%ymm5,%%ymm1,%%ymm1                         \n" \
  "vpmaddubsw  %%ymm10,%%ymm0,%%ymm0                        \n" \
  "vpmaddubsw  %%ymm10,%%ymm1,%%ymm1                        \n" \
  "vpavgw      %%ymm6,%%ymm0,%%ymm0                         \n" \
  "vpavgw      %%ymm6,%%ymm1,%%ymm1                         \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                         \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                          \n" \
  "vpmaddubsw  %%ymm11,%%ymm0,%%ymm1                        \n" \
  "vpmaddubsw  %%ymm12,%%ymm0,%%ymm0                        \n" \
  "vphaddw     %%ymm1,%%ymm0,%%ymm0                         \n" \
  "vpermq      $0xd8,%%ymm0,%%ymm0                          \n" \
  "vpsubw      %%ymm0,%%ymm9,%%ymm0                         \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                           \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                         \n" \
  "vextracti128 $1,%%ymm0,%%xmm1                            \n" \
  "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                         \n" \
  "vpunpcklbw  " SECOND_XMM "," FIRST_XMM ",%%xmm1          \n" \
  "vpunpckhbw  " SECOND_XMM "," FIRST_XMM ",%%xmm3          \n" \
  "vinserti128 $1,%%xmm3,%%ymm1,%%ymm1                      \n" \
  "vmovdqu     %%ymm1,(%[dst])                              \n" \
  "lea         0x30(%[src]),%[src]                          \n" \
  "lea         0x20(%[dst]),%[dst]                          \n" \
  "sub         $0x10,%[width]                               \n" \
  "jg          1b                                           \n" \
  "vzeroupper                                               \n"

void RGB24ToYUY2Row_AVX2(const uint8_t* src_rgb,
                         uint8_t* dst_yuy2,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  asm volatile(
      LYE_AVX2_RGB24_TO_422_BODY("%%xmm2", "%%xmm0")
      : [src] "+r"(src_rgb), [dst] "+r"(dst_yuy2), [width] "+r"(width)
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

void RGB24ToUYVYRow_AVX2(const uint8_t* src_rgb,
                         uint8_t* dst_uyvy,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  asm volatile(
      LYE_AVX2_RGB24_TO_422_BODY("%%xmm0", "%%xmm2")
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uyvy), [width] "+r"(width)
      : [c] "r"(argbconstants), [perm] "m"(kPermdARGBToY_AVX2),
        [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

#undef LYE_AVX2_RGB24_FUSED_SETUP
#undef LYE_AVX2_RGB24_TO_420_CORE
#undef LYE_AVX2_RGB24_TO_422_BODY
#endif  // defined(LYE_ENABLE_RGB24_FUSED_AVX2)

void RGBToUVRow_AVX2(const uint8_t* src_rgb,
                     int src_stride_rgb,
                     uint8_t* dst_u,
                     uint8_t* dst_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width) {
#if defined(__x86_64__)
  // Single-row 4:2:2 / odd-height fast path: (2*(p0+p1)+2)>>2 == (p0+p1+1)>>1.
  if (src_stride_rgb == 0) {
    asm volatile(
        "vbroadcasti128 32(%[c]),%%ymm4                     \n"  // rgb_to_u
        "vbroadcasti128 64(%[c]),%%ymm5                     \n"  // rgb_to_v
        "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
        "vpabsb      %%ymm6,%%ymm6                          \n"  // 0x0101
        "vmovdqa     %[shuf0],%%ymm7                        \n"
        "vmovdqu     128(%[c]),%%ymm8                       \n"  // add_uv
        "vmovdqa     %[shuf1],%%ymm9                        \n"
        "vpxor       %%ymm10,%%ymm10,%%ymm10                \n"
        ".p2align    4                                      \n"
        "1:                                                 \n"
        "vmovdqu     (%[src0]),%%xmm0                       \n"
        "vinserti128 $1,12(%[src0]),%%ymm0,%%ymm0           \n"
        "vmovdqu     24(%[src0]),%%xmm1                     \n"
        "vinserti128 $1,32(%[src0]),%%ymm1,%%ymm1           \n"
        "vpshufb     %%ymm7,%%ymm0,%%ymm0                   \n"
        "vpshufb     %%ymm9,%%ymm1,%%ymm1                   \n"
        "vpmaddubsw  %%ymm6,%%ymm0,%%ymm0                   \n"
        "vpmaddubsw  %%ymm6,%%ymm1,%%ymm1                   \n"
        "vpavgw      %%ymm10,%%ymm0,%%ymm0                  \n"
        "vpavgw      %%ymm10,%%ymm1,%%ymm1                  \n"
        "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
        "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
        "vpmaddubsw  %%ymm5,%%ymm0,%%ymm1                   \n"
        "vpmaddubsw  %%ymm4,%%ymm0,%%ymm0                   \n"
        "vphaddw     %%ymm1,%%ymm0,%%ymm0                   \n"
        "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
        "vpsubw      %%ymm0,%%ymm8,%%ymm0                   \n"
        "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
        "vpackuswb   %%ymm0,%%ymm0,%%ymm0                   \n"
        "vmovq       %%xmm0,(%[dst_u])                      \n"
        "vextracti128 $1,%%ymm0,%%xmm0                      \n"
        "vmovq       %%xmm0,(%[dst_v])                      \n"
        "lea         0x30(%[src0]),%[src0]                  \n"
        "lea         0x8(%[dst_u]),%[dst_u]                 \n"
        "lea         0x8(%[dst_v]),%[dst_v]                 \n"
        "sub         $0x10,%[width]                         \n"
        "jg          1b                                     \n"
        "vzeroupper                                         \n"
        : [src0] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
          [width] "+r"(width)
        : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
          [shuf1] "m"(kShuffleRGB24Pairs_1)
        : "memory", "cc", "xmm0", "xmm1", "xmm4", "xmm5", "xmm6", "xmm7",
          "xmm8", "xmm9", "xmm10");
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "vbroadcasti128 32(%[c]),%%ymm4                     \n"  // rgb_to_u
      "vbroadcasti128 64(%[c]),%%ymm5                     \n"  // rgb_to_v
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"  // 0x0101
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      "vmovdqu     128(%[c]),%%ymm8                       \n"  // add_uv
      "vmovdqa     %[shuf1],%%ymm9                        \n"
      "vpxor       %%ymm10,%%ymm10,%%ymm10                \n"
      ".p2align    4                                      \n"
      "1:                                                 "
      "\n" LYE_RGBTOUV_AVX2_X64_CORE
      "vmovq       %%xmm0,(%[dst_u])                      \n"
      "vextracti128 $1,%%ymm0,%%xmm0                      \n"
      "vmovq       %%xmm0,(%[dst_v])                      \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x8(%[dst_u]),%[dst_u]                 \n"
      "lea         0x8(%[dst_v]),%[dst_v]                 \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10");
#else
  // Stage the 3 small ArgbConstants vectors on the stack so the asm block
  // needs only 4 GPRs (safe under -m32 -fPIC -fno-omit-frame-pointer).
  alignas(16) int8_t rgb_to_u[16];
  alignas(16) int8_t rgb_to_v[16];
  alignas(32) uint16_t add_uv[16];
  std::memcpy(rgb_to_u, argbconstants->kRGBToU, sizeof(rgb_to_u));
  std::memcpy(rgb_to_v, argbconstants->kRGBToV, sizeof(rgb_to_v));
  std::memcpy(add_uv, argbconstants->kAddUV, sizeof(add_uv));
  asm volatile(
      "vbroadcasti128 %[rgb_to_u],%%ymm4                  \n"
      "vbroadcasti128 %[rgb_to_v],%%ymm5                  \n"
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      "sub         %[dst_u],%[dst_v]                      \n"
      ".p2align    4                                      \n"
      "1:                                                 "
      "\n" LYE_RGBTOUV_AVX2_CORE("%[add_uv]")
      "vmovq       %%xmm0,(%[dst_u])                      \n"
      "vextracti128 $1,%%ymm0,%%xmm0                      \n"
      "vmovq       %%xmm0,0x00(%[dst_u],%[dst_v],1)       \n"
      "lea         0x30(%[src]),%[src]                    \n"
      "lea         0x8(%[dst_u]),%[dst_u]                 \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+m"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [rgb_to_u] "m"(rgb_to_u), [rgb_to_v] "m"(rgb_to_v),
        [add_uv] "m"(add_uv), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

#if defined(__x86_64__)
#undef LYE_RGBTOUV_AVX2_X64_CORE
#else
#undef LYE_RGBTOUV_AVX2_CORE
#endif

#if defined(LYE_ENABLE_AVXVNNI)
// Shared AVX-VNNI 16x2 -> 8 U (xmm0[0..7]) and 8 V (xmm0[8..15]) via VEX
// vpdpbusd (eliminates vpmaddubsw + vphaddw + 2x cross-lane vpermq).
#if defined(__x86_64__)
#define LYE_RGBTOUV_AVXVNNI_X64_CORE                          \
  "vmovdqu     (%[src0]),%%xmm0                           \n" \
  "vinserti128 $1,12(%[src0]),%%ymm0,%%ymm0               \n" \
  "vmovdqu     24(%[src0]),%%xmm1                         \n" \
  "vinserti128 $1,32(%[src0]),%%ymm1,%%ymm1               \n" \
  "vmovdqu     (%[src1]),%%xmm2                           \n" \
  "vinserti128 $1,12(%[src1]),%%ymm2,%%ymm2               \n" \
  "vmovdqu     24(%[src1]),%%xmm3                         \n" \
  "vinserti128 $1,32(%[src1]),%%ymm3,%%ymm3               \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm0                       \n" \
  "vpshufb     %%ymm9,%%ymm1,%%ymm1                       \n" \
  "vpshufb     %%ymm7,%%ymm2,%%ymm2                       \n" \
  "vpshufb     %%ymm9,%%ymm3,%%ymm3                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm0,%%ymm0                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm1,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm2,%%ymm2                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm3,%%ymm3                       \n" \
  "vpaddw      %%ymm0,%%ymm2,%%ymm0                       \n" \
  "vpaddw      %%ymm1,%%ymm3,%%ymm1                       \n" \
  "vpxor       %%ymm2,%%ymm2,%%ymm2                       \n" \
  "vpsrlw      $1,%%ymm0,%%ymm0                           \n" \
  "vpsrlw      $1,%%ymm1,%%ymm1                           \n" \
  "vpavgw      %%ymm2,%%ymm0,%%ymm0                       \n" \
  "vpavgw      %%ymm2,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpxor       %%ymm1,%%ymm1,%%ymm1                       \n" \
  "%{vex%} vpdpbusd %%ymm4,%%ymm0,%%ymm2                  \n" \
  "%{vex%} vpdpbusd %%ymm5,%%ymm0,%%ymm1                  \n" \
  "vpackssdw   %%ymm1,%%ymm2,%%ymm0                       \n" \
  "vpsubw      %%ymm0,%%ymm8,%%ymm0                       \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vextracti128 $1,%%ymm0,%%xmm1                          \n" \
  "vpunpcklwd  %%xmm1,%%xmm0,%%xmm0                       \n"
#else
#define LYE_RGBTOUV_AVXVNNI_CORE(add_uv_op)                   \
  "vmovdqu     (%[src]),%%xmm0                            \n" \
  "vinserti128 $1,12(%[src]),%%ymm0,%%ymm0                \n" \
  "vmovdqu     24(%[src]),%%xmm1                          \n" \
  "vinserti128 $1,32(%[src]),%%ymm1,%%ymm1                \n" \
  "vmovdqu     0x00(%[src],%[stride],1),%%xmm2            \n" \
  "vinserti128 $1,12(%[src],%[stride],1),%%ymm2,%%ymm2    \n" \
  "vmovdqu     24(%[src],%[stride],1),%%xmm3              \n" \
  "vinserti128 $1,32(%[src],%[stride],1),%%ymm3,%%ymm3    \n" \
  "vpshufb     %%ymm7,%%ymm0,%%ymm0                       \n" \
  "vpshufb     %[shuf1],%%ymm1,%%ymm1                     \n" \
  "vpshufb     %%ymm7,%%ymm2,%%ymm2                       \n" \
  "vpshufb     %[shuf1],%%ymm3,%%ymm3                     \n" \
  "vpmaddubsw  %%ymm6,%%ymm0,%%ymm0                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm1,%%ymm1                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm2,%%ymm2                       \n" \
  "vpmaddubsw  %%ymm6,%%ymm3,%%ymm3                       \n" \
  "vpaddw      %%ymm0,%%ymm2,%%ymm0                       \n" \
  "vpaddw      %%ymm1,%%ymm3,%%ymm1                       \n" \
  "vpxor       %%ymm2,%%ymm2,%%ymm2                       \n" \
  "vpsrlw      $1,%%ymm0,%%ymm0                           \n" \
  "vpsrlw      $1,%%ymm1,%%ymm1                           \n" \
  "vpavgw      %%ymm2,%%ymm0,%%ymm0                       \n" \
  "vpavgw      %%ymm2,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpxor       %%ymm1,%%ymm1,%%ymm1                       \n" \
  "%{vex%} vpdpbusd %%ymm4,%%ymm0,%%ymm2                  \n" \
  "%{vex%} vpdpbusd %%ymm5,%%ymm0,%%ymm1                  \n" \
  "vpackssdw   %%ymm1,%%ymm2,%%ymm0                       \n" \
  "vmovdqu     " add_uv_op ",%%ymm2                       \n" \
  "vpsubw      %%ymm0,%%ymm2,%%ymm0                       \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vextracti128 $1,%%ymm0,%%xmm1                          \n" \
  "vpunpcklwd  %%xmm1,%%xmm0,%%xmm0                       \n"
#endif

LYE_TARGET_AVXVNNI
void RGBToNV12UVRow_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_uv,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
#if defined(__x86_64__)
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "vbroadcasti128 32(%[c]),%%ymm4                     \n"  // rgb_to_u
      "vbroadcasti128 64(%[c]),%%ymm5                     \n"  // rgb_to_v
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"  // 0x0101
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      "vmovdqu     128(%[c]),%%ymm8                       \n"  // add_uv
      "vmovdqa     %[shuf1],%%ymm9                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_RGBTOUV_AVXVNNI_X64_CORE
      "vpsrldq     $8,%%xmm0,%%xmm1                       \n"
      "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                   \n"
      "vmovdqu     %%xmm0,(%[dst])                        \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst] "+r"(dst_uv),
        [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9");
#else
  asm volatile(
      "vbroadcasti128 32(%[c]),%%ymm4                     \n"
      "vbroadcasti128 64(%[c]),%%ymm5                     \n"
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_RGBTOUV_AVXVNNI_CORE("128(%[c])")
      "vpsrldq     $8,%%xmm0,%%xmm1                       \n"
      "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                   \n"
      "vmovdqu     %%xmm0,(%[dst])                        \n"
      "lea         0x30(%[src]),%[src]                    \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uv), [width] "+m"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

LYE_TARGET_AVXVNNI
void RGBToUVRow_AVXVNNI(const uint8_t* src_rgb,
                        int src_stride_rgb,
                        uint8_t* dst_u,
                        uint8_t* dst_v,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
#if defined(__x86_64__)
  if (src_stride_rgb == 0) {
    asm volatile(
        "vbroadcasti128 32(%[c]),%%ymm4                     \n"
        "vbroadcasti128 64(%[c]),%%ymm5                     \n"
        "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
        "vpabsb      %%ymm6,%%ymm6                          \n"
        "vmovdqa     %[shuf0],%%ymm7                        \n"
        "vmovdqu     128(%[c]),%%ymm8                       \n"
        "vmovdqa     %[shuf1],%%ymm9                        \n"
        ".p2align    4                                      \n"
        "1:                                                 \n"
        "vmovdqu     (%[src0]),%%xmm0                       \n"
        "vinserti128 $1,12(%[src0]),%%ymm0,%%ymm0           \n"
        "vmovdqu     24(%[src0]),%%xmm1                     \n"
        "vinserti128 $1,32(%[src0]),%%ymm1,%%ymm1           \n"
        "vpshufb     %%ymm7,%%ymm0,%%ymm0                   \n"
        "vpshufb     %%ymm9,%%ymm1,%%ymm1                   \n"
        "vpmaddubsw  %%ymm6,%%ymm0,%%ymm0                   \n"
        "vpmaddubsw  %%ymm6,%%ymm1,%%ymm1                   \n"
        "vpxor       %%ymm2,%%ymm2,%%ymm2                   \n"
        "vpavgw      %%ymm2,%%ymm0,%%ymm0                   \n"
        "vpavgw      %%ymm2,%%ymm1,%%ymm1                   \n"
        "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
        "vpxor       %%ymm1,%%ymm1,%%ymm1                   \n"
        "%{vex%} vpdpbusd %%ymm4,%%ymm0,%%ymm2              \n"
        "%{vex%} vpdpbusd %%ymm5,%%ymm0,%%ymm1              \n"
        "vpackssdw   %%ymm1,%%ymm2,%%ymm0                   \n"
        "vpsubw      %%ymm0,%%ymm8,%%ymm0                   \n"
        "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
        "vpackuswb   %%ymm0,%%ymm0,%%ymm0                   \n"
        "vextracti128 $1,%%ymm0,%%xmm1                      \n"
        "vpunpcklwd  %%xmm1,%%xmm0,%%xmm0                   \n"
        "vmovq       %%xmm0,(%[dst_u])                      \n"
        "vmovhps     %%xmm0,(%[dst_v])                      \n"
        "lea         0x30(%[src0]),%[src0]                  \n"
        "lea         0x8(%[dst_u]),%[dst_u]                 \n"
        "lea         0x8(%[dst_v]),%[dst_v]                 \n"
        "sub         $0x10,%[width]                         \n"
        "jg          1b                                     \n"
        "vzeroupper                                         \n"
        : [src0] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
          [width] "+r"(width)
        : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
          [shuf1] "m"(kShuffleRGB24Pairs_1)
        : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm4", "xmm5", "xmm6",
          "xmm7", "xmm8", "xmm9");
    return;
  }
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  asm volatile(
      "vbroadcasti128 32(%[c]),%%ymm4                     \n"
      "vbroadcasti128 64(%[c]),%%ymm5                     \n"
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      "vmovdqu     128(%[c]),%%ymm8                       \n"
      "vmovdqa     %[shuf1],%%ymm9                        \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_RGBTOUV_AVXVNNI_X64_CORE
      "vmovq       %%xmm0,(%[dst_u])                      \n"
      "vmovhps     %%xmm0,(%[dst_v])                      \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x8(%[dst_u]),%[dst_u]                 \n"
      "lea         0x8(%[dst_v]),%[dst_v]                 \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_u] "+r"(dst_u),
        [dst_v] "+r"(dst_v), [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9");
#else
  alignas(16) int8_t rgb_to_u[16];
  alignas(16) int8_t rgb_to_v[16];
  alignas(32) uint16_t add_uv[16];
  std::memcpy(rgb_to_u, argbconstants->kRGBToU, sizeof(rgb_to_u));
  std::memcpy(rgb_to_v, argbconstants->kRGBToV, sizeof(rgb_to_v));
  std::memcpy(add_uv, argbconstants->kAddUV, sizeof(add_uv));
  asm volatile(
      "vbroadcasti128 %[rgb_to_u],%%ymm4                  \n"
      "vbroadcasti128 %[rgb_to_v],%%ymm5                  \n"
      "vpcmpeqb    %%ymm6,%%ymm6,%%ymm6                   \n"
      "vpabsb      %%ymm6,%%ymm6                          \n"
      "vmovdqa     %[shuf0],%%ymm7                        \n"
      "sub         %[dst_u],%[dst_v]                      \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_RGBTOUV_AVXVNNI_CORE("%[add_uv]")
      "vmovq       %%xmm0,(%[dst_u])                      \n"
      "vmovhps     %%xmm0,0x00(%[dst_u],%[dst_v],1)       \n"
      "lea         0x30(%[src]),%[src]                    \n"
      "lea         0x8(%[dst_u]),%[dst_u]                 \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+m"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [rgb_to_u] "m"(rgb_to_u), [rgb_to_v] "m"(rgb_to_v),
        [add_uv] "m"(add_uv), [shuf0] "m"(kShuffleRGB24Pairs_0),
        [shuf1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7");
#endif
}

#if defined(__x86_64__)
#undef LYE_RGBTOUV_AVXVNNI_X64_CORE
#else
#undef LYE_RGBTOUV_AVXVNNI_CORE
#endif

#if defined(LYE_ENABLE_RGB24_FUSED_AVXVNNI)
// Shared x86_64 AVX-VNNI constant setup for single-pass fused RGB24 -> 4:2:0 /
// 4:2:2 kernels: keeps ymm7..ymm15 resident (no vpermd table needed, so shuf_y1
// stays register-resident in ymm8).
#define LYE_AVXVNNI_RGB24_FUSED_SETUP                         \
  "vpcmpeqb    %%ymm15,%%ymm15,%%ymm15                    \n" \
  "vpsllw      $15,%%ymm15,%%ymm15                        \n" \
  "vpacksswb   %%ymm15,%%ymm15,%%ymm15                    \n" \
  "vbroadcasti128 0(%[c]),%%ymm14                         \n" \
  "vpmovzxwd   96(%[c]),%%ymm13                           \n" \
  "vpxor       %%ymm0,%%ymm0,%%ymm0                       \n" \
  "%{vex%} vpdpbusd %%ymm15,%%ymm14,%%ymm0                \n" \
  "vpsubd      %%ymm0,%%ymm13,%%ymm13                     \n" \
  "vbroadcasti128 32(%[c]),%%ymm12                        \n" \
  "vbroadcasti128 64(%[c]),%%ymm11                        \n" \
  "vpcmpeqb    %%ymm10,%%ymm10,%%ymm10                    \n" \
  "vpabsb      %%ymm10,%%ymm10                            \n" \
  "vmovdqu     128(%[c]),%%ymm9                           \n" \
  "vmovdqa     %[shuf_y1],%%ymm8                          \n" \
  "vmovdqa     %[shuf_y0],%%ymm7                          \n"

// Computes 16 linear Y bytes into xmm2 from raw 16 RGB24 pixels in ymm0/ymm1
// using VEX vpdpbusd (preserves ymm0/ymm1 for UV; clobbers ymm2, ymm3, ymm6).
#define LYE_AVXVNNI_RGB16_TO_Y_XMM2                           \
  "vpshufb     %%ymm7,%%ymm0,%%ymm2                       \n" \
  "vpshufb     %%ymm8,%%ymm1,%%ymm3                       \n" \
  "vpxor       %%ymm15,%%ymm2,%%ymm2                      \n" \
  "vpxor       %%ymm15,%%ymm3,%%ymm3                      \n" \
  "vmovdqa     %%ymm13,%%ymm6                             \n" \
  "%{vex%} vpdpbusd %%ymm2,%%ymm14,%%ymm6                 \n" \
  "vmovdqa     %%ymm13,%%ymm2                             \n" \
  "%{vex%} vpdpbusd %%ymm3,%%ymm14,%%ymm2                 \n" \
  "vpackusdw   %%ymm2,%%ymm6,%%ymm2                       \n" \
  "vpsrlw      $0x8,%%ymm2,%%ymm2                         \n" \
  "vpackuswb   %%ymm2,%%ymm2,%%ymm2                       \n" \
  "vextracti128 $1,%%ymm2,%%xmm3                          \n" \
  "vpunpckldq  %%xmm3,%%xmm2,%%xmm2                       \n"

// Shared single-pass 2-row 16 px x 2 rows/iter AVX-VNNI core: writes 16 Y bytes
// each to dst_y0/dst_y1 and leaves [U0..U7, V0..V7] in xmm0.
#define LYE_AVXVNNI_RGB24_TO_420_CORE                         \
  "vmovdqu     (%[src0]),%%xmm0                           \n" \
  "vinserti128 $1,12(%[src0]),%%ymm0,%%ymm0               \n" \
  "vmovdqu     24(%[src0]),%%xmm1                         \n" \
  "vinserti128 $1,32(%[src0]),%%ymm1,%%ymm1               \n" \
  LYE_AVXVNNI_RGB16_TO_Y_XMM2                                 \
  "vmovdqu     %%xmm2,(%[dst_y0])                         \n" \
  "vpshufb     %[shuf_p0],%%ymm0,%%ymm4                   \n" \
  "vpshufb     %[shuf_p1],%%ymm1,%%ymm5                   \n" \
  "vpmaddubsw  %%ymm10,%%ymm4,%%ymm4                      \n" \
  "vpmaddubsw  %%ymm10,%%ymm5,%%ymm5                      \n" \
  "vmovdqu     (%[src1]),%%xmm0                           \n" \
  "vinserti128 $1,12(%[src1]),%%ymm0,%%ymm0               \n" \
  "vmovdqu     24(%[src1]),%%xmm1                         \n" \
  "vinserti128 $1,32(%[src1]),%%ymm1,%%ymm1               \n" \
  LYE_AVXVNNI_RGB16_TO_Y_XMM2                                 \
  "vmovdqu     %%xmm2,(%[dst_y1])                         \n" \
  "vpshufb     %[shuf_p0],%%ymm0,%%ymm0                   \n" \
  "vpshufb     %[shuf_p1],%%ymm1,%%ymm1                   \n" \
  "vpmaddubsw  %%ymm10,%%ymm0,%%ymm0                      \n" \
  "vpmaddubsw  %%ymm10,%%ymm1,%%ymm1                      \n" \
  "vpaddw      %%ymm4,%%ymm0,%%ymm0                       \n" \
  "vpaddw      %%ymm5,%%ymm1,%%ymm1                       \n" \
  "vpxor       %%ymm6,%%ymm6,%%ymm6                       \n" \
  "vpsrlw      $1,%%ymm0,%%ymm0                           \n" \
  "vpsrlw      $1,%%ymm1,%%ymm1                           \n" \
  "vpavgw      %%ymm6,%%ymm0,%%ymm0                       \n" \
  "vpavgw      %%ymm6,%%ymm1,%%ymm1                       \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                       \n" \
  "vpxor       %%ymm1,%%ymm1,%%ymm1                       \n" \
  "%{vex%} vpdpbusd %%ymm12,%%ymm0,%%ymm6                 \n" \
  "%{vex%} vpdpbusd %%ymm11,%%ymm0,%%ymm1                 \n" \
  "vpackssdw   %%ymm1,%%ymm6,%%ymm0                       \n" \
  "vpsubw      %%ymm0,%%ymm9,%%ymm0                       \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                         \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                       \n" \
  "vextracti128 $1,%%ymm0,%%xmm1                          \n" \
  "vpunpcklwd  %%xmm1,%%xmm0,%%xmm0                       \n"

LYE_TARGET_AVXVNNI
void RGB24ToNV12Row_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      LYE_AVXVNNI_RGB24_FUSED_SETUP
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_AVXVNNI_RGB24_TO_420_CORE
      "vpsrldq     $8,%%xmm0,%%xmm1                       \n"
      "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                   \n"
      "vmovdqu     %%xmm0,(%[dst_uv])                     \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x10(%[dst_y0]),%[dst_y0]              \n"
      "lea         0x10(%[dst_y1]),%[dst_y1]              \n"
      "lea         0x10(%[dst_uv]),%[dst_uv]              \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

LYE_TARGET_AVXVNNI
void RGB24ToI420Row_AVXVNNI(const uint8_t* src_rgb,
                            int src_stride_rgb,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_u,
                            uint8_t* dst_v,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  const uint8_t* src_next = src_rgb + static_cast<ptrdiff_t>(src_stride_rgb);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      LYE_AVXVNNI_RGB24_FUSED_SETUP
      ".p2align    4                                      \n"
      "1:                                                 \n"
      LYE_AVXVNNI_RGB24_TO_420_CORE
      "vmovq       %%xmm0,(%[dst_u])                      \n"
      "vmovhps     %%xmm0,(%[dst_v])                      \n"
      "lea         0x30(%[src0]),%[src0]                  \n"
      "lea         0x30(%[src1]),%[src1]                  \n"
      "lea         0x10(%[dst_y0]),%[dst_y0]              \n"
      "lea         0x10(%[dst_y1]),%[dst_y1]              \n"
      "lea         0x8(%[dst_u]),%[dst_u]                 \n"
      "lea         0x8(%[dst_v]),%[dst_v]                 \n"
      "sub         $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_rgb), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

// Single-pass zero-buffer AVX-VNNI RGB24/RAW -> packed 4:2:2 (YUY2 or UYVY),
// 16 px/iter (48 B load -> 32 B store, zero constant loads in loop).
#define LYE_AVXVNNI_RGB24_TO_422_BODY(FIRST_XMM, SECOND_XMM)    \
  LYE_AVXVNNI_RGB24_FUSED_SETUP                                 \
  "vmovdqa     %[shuf_p0],%%ymm4                            \n" \
  "vmovdqa     %[shuf_p1],%%ymm5                            \n" \
  ".p2align    4                                            \n" \
  "1:                                                       \n" \
  "vmovdqu     (%[src]),%%xmm0                              \n" \
  "vinserti128 $1,12(%[src]),%%ymm0,%%ymm0                  \n" \
  "vmovdqu     24(%[src]),%%xmm1                            \n" \
  "vinserti128 $1,32(%[src]),%%ymm1,%%ymm1                  \n" \
  LYE_AVXVNNI_RGB16_TO_Y_XMM2                                   \
  "vpshufb     %%ymm4,%%ymm0,%%ymm0                         \n" \
  "vpshufb     %%ymm5,%%ymm1,%%ymm1                         \n" \
  "vpmaddubsw  %%ymm10,%%ymm0,%%ymm0                        \n" \
  "vpmaddubsw  %%ymm10,%%ymm1,%%ymm1                        \n" \
  "vpxor       %%ymm6,%%ymm6,%%ymm6                         \n" \
  "vpavgw      %%ymm6,%%ymm0,%%ymm0                         \n" \
  "vpavgw      %%ymm6,%%ymm1,%%ymm1                         \n" \
  "vpackuswb   %%ymm1,%%ymm0,%%ymm0                         \n" \
  "vpxor       %%ymm1,%%ymm1,%%ymm1                         \n" \
  "%{vex%} vpdpbusd %%ymm12,%%ymm0,%%ymm6                   \n" \
  "%{vex%} vpdpbusd %%ymm11,%%ymm0,%%ymm1                   \n" \
  "vpackssdw   %%ymm1,%%ymm6,%%ymm0                         \n" \
  "vpsubw      %%ymm0,%%ymm9,%%ymm0                         \n" \
  "vpsrlw      $0x8,%%ymm0,%%ymm0                           \n" \
  "vpackuswb   %%ymm0,%%ymm0,%%ymm0                         \n" \
  "vextracti128 $1,%%ymm0,%%xmm1                            \n" \
  "vpunpcklwd  %%xmm1,%%xmm0,%%xmm0                         \n" \
  "vpsrldq     $8,%%xmm0,%%xmm1                             \n" \
  "vpunpcklbw  %%xmm1,%%xmm0,%%xmm0                         \n" \
  "vpunpcklbw  " SECOND_XMM "," FIRST_XMM ",%%xmm1          \n" \
  "vpunpckhbw  " SECOND_XMM "," FIRST_XMM ",%%xmm3          \n" \
  "vinserti128 $1,%%xmm3,%%ymm1,%%ymm1                      \n" \
  "vmovdqu     %%ymm1,(%[dst])                              \n" \
  "lea         0x30(%[src]),%[src]                          \n" \
  "lea         0x20(%[dst]),%[dst]                          \n" \
  "sub         $0x10,%[width]                               \n" \
  "jg          1b                                           \n" \
  "vzeroupper                                               \n"

LYE_TARGET_AVXVNNI
void RGB24ToYUY2Row_AVXVNNI(const uint8_t* src_rgb,
                            uint8_t* dst_yuy2,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  asm volatile(
      LYE_AVXVNNI_RGB24_TO_422_BODY("%%xmm2", "%%xmm0")
      : [src] "+r"(src_rgb), [dst] "+r"(dst_yuy2), [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

LYE_TARGET_AVXVNNI
void RGB24ToUYVYRow_AVXVNNI(const uint8_t* src_rgb,
                            uint8_t* dst_uyvy,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  asm volatile(
      LYE_AVXVNNI_RGB24_TO_422_BODY("%%xmm0", "%%xmm2")
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uyvy), [width] "+r"(width)
      : [c] "r"(argbconstants), [shuf_y0] "m"(kShuffleRGB24ToY_0),
        [shuf_y1] "m"(kShuffleRGB24ToY_Mixed),
        [shuf_p0] "m"(kShuffleRGB24Pairs_0), [shuf_p1] "m"(kShuffleRGB24Pairs_1)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm8", "xmm9", "xmm10", "xmm11", "xmm12", "xmm13", "xmm14",
        "xmm15");
}

#undef LYE_AVXVNNI_RGB24_FUSED_SETUP
#undef LYE_AVXVNNI_RGB16_TO_Y_XMM2
#undef LYE_AVXVNNI_RGB24_TO_420_CORE
#undef LYE_AVXVNNI_RGB24_TO_422_BODY
#endif  // defined(LYE_ENABLE_RGB24_FUSED_AVXVNNI)
#endif  // defined(LYE_ENABLE_AVXVNNI)

#if defined(LYE_ENABLE_AVX512)
// Pure AVX512BW (no VBMI/VNNI) 32x2 -> 16 U and 16 V into ymm1 permuted by
// zmm25 (either kPermwNV12UV_AVX512BW or kPermwPlanarUV_AVX512BW).
#define LYE_RGBTOUV_AVX512BW_UNPACK                           \
  "vmovdqa64   %%zmm0,%%zmm4                              \n" \
  "vpermt2q    %%zmm1,%%zmm23,%%zmm0                      \n" \
  "vpermq      %%zmm4,%%zmm22,%%zmm4                      \n" \
  "vpshufb     %%zmm24,%%zmm4,%%zmm4                      \n" \
  "vpshufb     %%zmm24,%%zmm0,%%zmm0                      \n" \
  "vmovdqa64   %%zmm2,%%zmm5                              \n" \
  "vpermt2q    %%zmm3,%%zmm23,%%zmm2                      \n" \
  "vpermq      %%zmm5,%%zmm22,%%zmm5                      \n" \
  "vpshufb     %%zmm24,%%zmm5,%%zmm5                      \n" \
  "vpshufb     %%zmm24,%%zmm2,%%zmm2                      \n"

#define LYE_RGBTOUV_AVX512BW_MATH                             \
  "vpmaddubsw  %%zmm20,%%zmm4,%%zmm4                      \n" \
  "vpmaddubsw  %%zmm20,%%zmm0,%%zmm0                      \n" \
  "vpmaddubsw  %%zmm20,%%zmm5,%%zmm5                      \n" \
  "vpmaddubsw  %%zmm20,%%zmm2,%%zmm2                      \n" \
  "vpaddw      %%zmm5,%%zmm4,%%zmm4                       \n" \
  "vpaddw      %%zmm2,%%zmm0,%%zmm0                       \n" \
  "vpsrlw      $1,%%zmm4,%%zmm4                           \n" \
  "vpsrlw      $1,%%zmm0,%%zmm0                           \n" \
  "vpavgw      %%zmm21,%%zmm4,%%zmm4                      \n" \
  "vpavgw      %%zmm21,%%zmm0,%%zmm0                      \n" \
  "vpackuswb   %%zmm0,%%zmm4,%%zmm0                       \n" \
  "vpmaddubsw  %%zmm16,%%zmm0,%%zmm1                      \n" \
  "vpmaddubsw  %%zmm17,%%zmm0,%%zmm3                      \n" \
  "vpmaddwd    %%zmm18,%%zmm1,%%zmm1                      \n" \
  "vpmaddwd    %%zmm18,%%zmm3,%%zmm3                      \n" \
  "vpackssdw   %%zmm3,%%zmm1,%%zmm1                       \n" \
  "vpsubw      %%zmm1,%%zmm19,%%zmm1                      \n" \
  "vpsrlw      $8,%%zmm1,%%zmm1                           \n" \
  "vpermw      %%zmm1,%%zmm25,%%zmm1                      \n" \
  "vpmovwb     %%zmm1,%%ymm1                              \n"

// Duplicates the final pixel into the odd slot when tail width is odd.
// Uses BMI2 shlx (architecturally guaranteed alongside AVX2 + AVX-512BW/VL).
#define LYE_RGBTOUV_AVX512_ODD_DUP                            \
  "mov         %k[width],%k[temp]                         \n" \
  "and         $1,%k[temp]                                \n" \
  "mov         %k[width],%k[mask]                         \n" \
  "shr         $1,%k[mask]                                \n" \
  "shlx        %q[mask],%q[temp],%q[temp]                 \n" \
  "kmovw       %k[temp],%%k5                              \n" \
  "shr         $8,%k[temp]                                \n" \
  "kmovw       %k[temp],%%k6                              \n" \
  "vpsllw      $8,%%zmm4,%%zmm6                           \n" \
  "vporq       %%zmm6,%%zmm4,%%zmm4%{%%k5%}               \n" \
  "vpsllw      $8,%%zmm0,%%zmm6                           \n" \
  "vporq       %%zmm6,%%zmm0,%%zmm0%{%%k6%}               \n" \
  "vpsllw      $8,%%zmm5,%%zmm6                           \n" \
  "vporq       %%zmm6,%%zmm5,%%zmm5%{%%k5%}               \n" \
  "vpsllw      $8,%%zmm2,%%zmm6                           \n" \
  "vporq       %%zmm6,%%zmm2,%%zmm2%{%%k6%}               \n"

// 64-byte aligned destination peel + 64-px (64B full-cache-line store) main
// loop + 32-px step + 1..31-px masked tail for RGBToNV12UVRow_AVX512*.
#define LYE_RGBTONV12UV_AVX512_BODY(UNPACK_MACRO, MATH_MACRO)               \
  "cmp         $0x80,%[width]                             \n"               \
  "jl          10f                                        \n"               \
  "mov         %[dst],%[mask]                             \n"               \
  "and         $0x3f,%[mask]                              \n"               \
  "jz          10f                                        \n"               \
  "test        $1,%[mask]                                 \n"               \
  "jnz         10f                                        \n"               \
  "mov         $0x40,%[peel]                              \n"               \
  "sub         %[mask],%[peel]                            \n"               \
  "cmp         $0x20,%[peel]                              \n"               \
  "jl          4f                                         \n"               \
  "vmovdqu8    (%[src]),%%zmm0                            \n"               \
  "vmovdqu8    0x40(%[src]),%%ymm1                        \n"               \
  "vmovdqu8    (%[src],%[stride],1),%%zmm2                \n"               \
  "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3            \n" UNPACK_MACRO  \
      MATH_MACRO                                                            \
  "vmovdqu8    %%ymm1,(%[dst])                            \n"               \
  "lea         0x60(%[src]),%[src]                        \n"               \
  "lea         0x20(%[dst]),%[dst]                        \n"               \
  "subl        $0x20,%[width]                             \n"               \
  "sub         $0x20,%[peel]                              \n"               \
  "jz          10f                                        \n"               \
  "4:                                                     \n"               \
  "mov         $-1,%[temp]                                \n"               \
  "lea         (%q[peel],%q[peel],2),%k[mask]             \n"               \
  "bzhi        %q[mask],%[temp],%[temp]                   \n"               \
  "kmovq       %[temp],%%k1                               \n"               \
  "xor         %k[temp],%k[temp]                          \n"               \
  "sub         $0x40,%k[mask]                             \n"               \
  "jle         5f                                         \n"               \
  "mov         $-1,%[temp]                                \n"               \
  "bzhi        %q[mask],%[temp],%[temp]                   \n"               \
  "5:                                                     \n"               \
  "kmovd       %k[temp],%%k2                              \n"               \
  "vmovdqu8    (%[src]),%%zmm0%{%%k1%}%{z%}               \n"               \
  "vmovdqu8    0x40(%[src]),%%ymm1%{%%k2%}%{z%}           \n"               \
  "vmovdqu8    (%[src],%[stride],1),%%zmm2%{%%k1%}%{z%}   \n"               \
  "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3%{%%k2%}%{z%}\n" UNPACK_MACRO \
      MATH_MACRO                                                            \
  "mov         $-1,%[temp]                                \n"               \
  "bzhi        %q[peel],%[temp],%[temp]                   \n"               \
  "kmovd       %k[temp],%%k1                              \n"               \
  "vmovdqu8    %%ymm1,(%[dst])%{%%k1%}                    \n"               \
  "lea         (%[src],%[peel],2),%[src]                  \n"               \
  "add         %[peel],%[src]                             \n"               \
  "add         %[peel],%[dst]                             \n"               \
  "subl        %k[peel],%[width]                          \n"               \
  "10:                                                    \n"               \
  "subl        $0x40,%[width]                             \n"               \
  "jl          11f                                        \n"               \
  ".p2align    4                                          \n"               \
  "1:                                                     \n"               \
  "vmovdqu8    (%[src]),%%zmm0                            \n"               \
  "vmovdqu8    0x40(%[src]),%%ymm1                        \n"               \
  "vmovdqu8    (%[src],%[stride],1),%%zmm2                \n"               \
  "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3            \n" UNPACK_MACRO  \
      MATH_MACRO                                                            \
  "vmovdqa     %%ymm1,%%ymm7                              \n"               \
  "vmovdqu8    0x60(%[src]),%%zmm0                        \n"               \
  "vmovdqu8    0xa0(%[src]),%%ymm1                        \n"               \
  "vmovdqu8    0x60(%[src],%[stride],1),%%zmm2            \n"               \
  "vmovdqu8    0xa0(%[src],%[stride],1),%%ymm3            \n" UNPACK_MACRO  \
      MATH_MACRO                                                            \
  "vinserti64x4 $1,%%ymm1,%%zmm7,%%zmm7                   \n"               \
  "vmovdqu8    %%zmm7,(%[dst])                            \n"               \
  "lea         0xc0(%[src]),%[src]                        \n"               \
  "lea         0x40(%[dst]),%[dst]                        \n"               \
  "subl        $0x40,%[width]                             \n"               \
  "jge         1b                                         \n"               \
  "11:                                                    \n"               \
  "addl        $0x40,%[width]                             \n"               \
  "cmp         $0x20,%[width]                             \n"               \
  "jl          2f                                         \n"               \
  "vmovdqu8    (%[src]),%%zmm0                            \n"               \
  "vmovdqu8    0x40(%[src]),%%ymm1                        \n"               \
  "vmovdqu8    (%[src],%[stride],1),%%zmm2                \n"               \
  "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3            \n" UNPACK_MACRO  \
      MATH_MACRO                                                            \
  "vmovdqu8    %%ymm1,(%[dst])                            \n"               \
  "lea         0x60(%[src]),%[src]                        \n"               \
  "lea         0x20(%[dst]),%[dst]                        \n"               \
  "subl        $0x20,%[width]                             \n"               \
  "2:                                                     \n"               \
  "testl       %[width],%[width]                          \n"               \
  "jle         99f                                        \n"               \
  "mov         $-1,%[temp]                                \n"               \
  "lea         (%q[width],%q[width],2),%k[mask]           \n"               \
  "bzhi        %q[mask],%[temp],%[temp]                   \n"               \
  "kmovq       %[temp],%%k1                               \n"               \
  "xor         %k[temp],%k[temp]                          \n"               \
  "sub         $0x40,%k[mask]                             \n"               \
  "jle         3f                                         \n"               \
  "mov         $-1,%[temp]                                \n"               \
  "bzhi        %q[mask],%[temp],%[temp]                   \n"               \
  "3:                                                     \n"               \
  "kmovd       %k[temp],%%k2                              \n"               \
  "vmovdqu8    (%[src]),%%zmm0%{%%k1%}%{z%}               \n"               \
  "vmovdqu8    0x40(%[src]),%%ymm1%{%%k2%}%{z%}           \n"               \
  "vmovdqu8    (%[src],%[stride],1),%%zmm2%{%%k1%}%{z%}   \n"               \
  "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3%{%%k2%}%{z%}\n" UNPACK_MACRO \
      LYE_RGBTOUV_AVX512_ODD_DUP MATH_MACRO                                 \
  "addl        $1,%[width]                                \n"               \
  "andl        $-2,%[width]                               \n"               \
  "mov         $-1,%[temp]                                \n"               \
  "bzhi        %q[width],%[temp],%[temp]                  \n"               \
  "kmovd       %k[temp],%%k1                              \n"               \
  "vmovdqu8    %%ymm1,(%[dst])%{%%k1%}                    \n"               \
  "99:                                                    \n"               \
  "vzeroupper                                             \n"

LYE_TARGET_AVX512BW
void RGBToNV12UVRow_AVX512BW(const uint8_t* src_rgb,
                             int src_stride_rgb,
                             uint8_t* dst_uv,
                             const struct libyuv::ArgbConstants* argbconstants,
                             int width) {
  uintptr_t temp;
  uintptr_t mask;
  uintptr_t peel;
  asm volatile(
      "vmovdqu64   %[q0],%%zmm22                          \n"
      "vmovdqu64   %[q1],%%zmm23                          \n"
      "vbroadcasti64x4 %[shuf],%%zmm24                    \n"
      "vmovdqu16   %[permw],%%zmm25                       \n"
      "vbroadcasti32x4 32(%[c]),%%zmm16                   \n"  // rgb_to_u
      "vbroadcasti32x4 64(%[c]),%%zmm17                   \n"  // rgb_to_v
      "vpternlogd  $0xff,%%zmm20,%%zmm20,%%zmm20          \n"
      "vpabsw      %%zmm20,%%zmm18                        \n"  // 0x0001 (i16)
      "vpabsb      %%zmm20,%%zmm20                        \n"  // 0x0101 (i8)
      "vbroadcasti32x4 128(%[c]),%%zmm19                  \n"  // add_uv (u16)
      "vpxorq      %%zmm21,%%zmm21,%%zmm21                \n"
      LYE_RGBTONV12UV_AVX512_BODY(LYE_RGBTOUV_AVX512BW_UNPACK,
                                  LYE_RGBTOUV_AVX512BW_MATH)
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uv), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask), [peel] "=&r"(peel)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [q0] "m"(kPermqRGB24To4Px_0),
        [q1] "m"(kPermqRGB24To4Px_1), [shuf] "m"(kShuffleRGB24Pairs_1),
        [permw] "m"(kPermwNV12UV_AVX512BW)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22",
        "xmm23", "xmm24", "xmm25", "k1", "k2", "k5", "k6");
}

LYE_TARGET_AVX512BW
void RGBToUVRow_AVX512BW(const uint8_t* src_rgb,
                         int src_stride_rgb,
                         uint8_t* dst_u,
                         uint8_t* dst_v,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu64   %[q0],%%zmm22                          \n"
      "vmovdqu64   %[q1],%%zmm23                          \n"
      "vbroadcasti64x4 %[shuf],%%zmm24                    \n"
      "vmovdqu16   %[permw],%%zmm25                       \n"
      "vbroadcasti32x4 32(%[c]),%%zmm16                   \n"  // rgb_to_u
      "vbroadcasti32x4 64(%[c]),%%zmm17                   \n"  // rgb_to_v
      "vpternlogd  $0xff,%%zmm20,%%zmm20,%%zmm20          \n"
      "vpabsw      %%zmm20,%%zmm18                        \n"  // 0x0001 (i16)
      "vpabsb      %%zmm20,%%zmm20                        \n"  // 0x0101 (i8)
      "vbroadcasti32x4 128(%[c]),%%zmm19                  \n"  // add_uv (u16)
      "vpxorq      %%zmm21,%%zmm21,%%zmm21                \n"
      "sub         %[dst_u],%[dst_v]                      \n"
      "subl        $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    0x40(%[src]),%%ymm1                    \n"
      "vmovdqu8    (%[src],%[stride],1),%%zmm2            \n"
      "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3        "
      "\n" LYE_RGBTOUV_AVX512BW_UNPACK LYE_RGBTOUV_AVX512BW_MATH
      "vmovdqu     %%xmm1,(%[dst_u])                      \n"
      "vextracti32x4 $1,%%ymm1,(%[dst_u],%[dst_v],1)      \n"
      "lea         0x60(%[src]),%[src]                    \n"
      "lea         0x10(%[dst_u]),%[dst_u]                \n"
      "subl        $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "addl        $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "lea         (%q[width],%q[width],2),%k[mask]       \n"
      "bzhi        %q[mask],%[temp],%[temp]               \n"
      "kmovq       %[temp],%%k1                           \n"
      "xor         %k[temp],%k[temp]                      \n"
      "sub         $0x40,%k[mask]                         \n"
      "jle         3f                                     \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[mask],%[temp],%[temp]               \n"
      "3:                                                 \n"
      "kmovd       %k[temp],%%k2                          \n"
      "vmovdqu8    (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu8    0x40(%[src]),%%ymm1%{%%k2%}%{z%}       \n"
      "vmovdqu8    (%[src],%[stride],1),%%zmm2%{%%k1%}%{z%} \n"
      "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3%{%%k2%}%{z%} "
      "\n" LYE_RGBTOUV_AVX512BW_UNPACK
          LYE_RGBTOUV_AVX512_ODD_DUP LYE_RGBTOUV_AVX512BW_MATH
      "addl        $1,%[width]                            \n"
      "shrl        $1,%[width]                            \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovw       %k[temp],%%k1                          \n"
      "vmovdqu8    %%xmm1,(%[dst_u])%{%%k1%}              \n"
      "vextracti32x4 $1,%%ymm1,%%xmm1                     \n"
      "vmovdqu8    %%xmm1,(%[dst_u],%[dst_v],1)%{%%k1%}   \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+r"(width), [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [q0] "m"(kPermqRGB24To4Px_0),
        [q1] "m"(kPermqRGB24To4Px_1), [shuf] "m"(kShuffleRGB24Pairs_1),
        [permw] "m"(kPermwPlanarUV_AVX512BW)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23",
        "xmm24", "xmm25", "k1", "k2", "k5", "k6");
}

#define LYE_RGBTOUV_AVX512VNNIVBMI_UNPACK                     \
  "vpermb      %%zmm0,%%zmm22,%%zmm4%{%%k7%}%{z%}         \n" \
  "vpermt2b    %%zmm1,%%zmm23,%%zmm0%{%%k7%}%{z%}         \n" \
  "vpermb      %%zmm2,%%zmm22,%%zmm5%{%%k7%}%{z%}         \n" \
  "vpermt2b    %%zmm3,%%zmm23,%%zmm2%{%%k7%}%{z%}         \n"

#define LYE_RGBTOUV_AVX512VNNIVBMI_MATH                       \
  "vpmaddubsw  %%zmm20,%%zmm4,%%zmm4                      \n" \
  "vpmaddubsw  %%zmm20,%%zmm0,%%zmm0                      \n" \
  "vpmaddubsw  %%zmm20,%%zmm5,%%zmm5                      \n" \
  "vpmaddubsw  %%zmm20,%%zmm2,%%zmm2                      \n" \
  "vpaddw      %%zmm5,%%zmm4,%%zmm4                       \n" \
  "vpaddw      %%zmm2,%%zmm0,%%zmm0                       \n" \
  "vpsrlw      $1,%%zmm4,%%zmm4                           \n" \
  "vpsrlw      $1,%%zmm0,%%zmm0                           \n" \
  "vpavgw      %%zmm21,%%zmm4,%%zmm4                      \n" \
  "vpavgw      %%zmm21,%%zmm0,%%zmm0                      \n" \
  "vpackuswb   %%zmm0,%%zmm4,%%zmm0                       \n" \
  "vmovdqa64   %%zmm18,%%zmm1                             \n" \
  "vmovdqa64   %%zmm18,%%zmm3                             \n" \
  "vpdpbusd    %%zmm16,%%zmm0,%%zmm1                      \n" \
  "vpdpbusd    %%zmm17,%%zmm0,%%zmm3                      \n" \
  "vpermt2b    %%zmm3,%%zmm19,%%zmm1                      \n" \
  "vpternlogd  $0x55,%%ymm1,%%ymm1,%%ymm1                 \n"

LYE_TARGET_AVX512VNNIVBMI
void RGBToNV12UVRow_AVX512VNNIVBMI(
    const uint8_t* src_rgb,
    int src_stride_rgb,
    uint8_t* dst_uv,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  uintptr_t temp;
  uintptr_t mask;
  uintptr_t peel;
  asm volatile(
      "vmovdqu8    %[p0],%%zmm22                          \n"
      "vmovdqu8    %[p1],%%zmm23                          \n"
      "movabs      $0x3f3f3f3f3f3f3f3f,%[temp]            \n"
      "kmovq       %[temp],%%k7                           \n"
      "vbroadcasti32x4 32(%[c]),%%zmm16                   \n"  // rgb_to_u
      "vbroadcasti32x4 64(%[c]),%%zmm17                   \n"  // rgb_to_v
      "vpternlogd  $0xff,%%zmm20,%%zmm20,%%zmm20          \n"
      "vpabsb      %%zmm20,%%zmm20                        \n"  // 0x0101
      "vpmovzxwd   128(%[c]),%%zmm18                      \n"  // add_uv (u32)
      "vpternlogd  $0x55,%%zmm18,%%zmm18,%%zmm18          \n"  // ~add_uv
      "vbroadcasti64x4 %[permb],%%zmm19                   \n"
      "vpxorq      %%zmm21,%%zmm21,%%zmm21                \n"
      LYE_RGBTONV12UV_AVX512_BODY(LYE_RGBTOUV_AVX512VNNIVBMI_UNPACK,
                                  LYE_RGBTOUV_AVX512VNNIVBMI_MATH)
      : [src] "+r"(src_rgb), [dst] "+r"(dst_uv), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask), [peel] "=&r"(peel)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [permb] "m"(kPermbNV12UVByte1),
        [p0] "m"(kPermRGBToPairs0_VBMI), [p1] "m"(kPermRGBToPairs1_VBMI)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm7", "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22",
        "xmm23", "k1", "k2", "k5", "k6", "k7");
}

LYE_TARGET_AVX512VNNIVBMI
void RGBToUVRow_AVX512VNNIVBMI(const uint8_t* src_rgb,
                               int src_stride_rgb,
                               uint8_t* dst_u,
                               uint8_t* dst_v,
                               const struct libyuv::ArgbConstants* argbconstants,
                               int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu8    %[p0],%%zmm22                          \n"
      "vmovdqu8    %[p1],%%zmm23                          \n"
      "movabs      $0x3f3f3f3f3f3f3f3f,%[temp]            \n"
      "kmovq       %[temp],%%k7                           \n"
      "vbroadcasti32x4 32(%[c]),%%zmm16                   \n"  // rgb_to_u
      "vbroadcasti32x4 64(%[c]),%%zmm17                   \n"  // rgb_to_v
      "vpternlogd  $0xff,%%zmm20,%%zmm20,%%zmm20          \n"
      "vpabsb      %%zmm20,%%zmm20                        \n"  // 0x0101
      "vpmovzxwd   128(%[c]),%%zmm18                      \n"  // add_uv (u32)
      "vpternlogd  $0x55,%%zmm18,%%zmm18,%%zmm18          \n"  // ~add_uv
      "vbroadcasti64x4 %[permb],%%zmm19                   \n"
      "vpxorq      %%zmm21,%%zmm21,%%zmm21                \n"
      "sub         %[dst_u],%[dst_v]                      \n"
      "subl        $0x20,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    0x40(%[src]),%%ymm1                    \n"
      "vmovdqu8    (%[src],%[stride],1),%%zmm2            \n"
      "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3        "
      "\n" LYE_RGBTOUV_AVX512VNNIVBMI_UNPACK LYE_RGBTOUV_AVX512VNNIVBMI_MATH
      "vmovdqu     %%xmm1,(%[dst_u])                      \n"
      "vextracti32x4 $1,%%ymm1,(%[dst_u],%[dst_v],1)      \n"
      "lea         0x60(%[src]),%[src]                    \n"
      "lea         0x10(%[dst_u]),%[dst_u]                \n"
      "subl        $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "addl        $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "lea         (%q[width],%q[width],2),%k[mask]       \n"
      "bzhi        %q[mask],%[temp],%[temp]               \n"
      "kmovq       %[temp],%%k1                           \n"
      "xor         %k[temp],%k[temp]                      \n"
      "sub         $0x40,%k[mask]                         \n"
      "jle         3f                                     \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[mask],%[temp],%[temp]               \n"
      "3:                                                 \n"
      "kmovd       %k[temp],%%k2                          \n"
      "vmovdqu8    (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu8    0x40(%[src]),%%ymm1%{%%k2%}%{z%}       \n"
      "vmovdqu8    (%[src],%[stride],1),%%zmm2%{%%k1%}%{z%} \n"
      "vmovdqu8    0x40(%[src],%[stride],1),%%ymm3%{%%k2%}%{z%} "
      "\n" LYE_RGBTOUV_AVX512VNNIVBMI_UNPACK
          LYE_RGBTOUV_AVX512_ODD_DUP LYE_RGBTOUV_AVX512VNNIVBMI_MATH
      "addl        $1,%[width]                            \n"
      "shrl        $1,%[width]                            \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovw       %k[temp],%%k1                          \n"
      "vmovdqu8    %%xmm1,(%[dst_u])%{%%k1%}              \n"
      "vextracti32x4 $1,%%ymm1,%%xmm1                     \n"
      "vmovdqu8    %%xmm1,(%[dst_u],%[dst_v],1)%{%%k1%}   \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_rgb), [dst_u] "+r"(dst_u), [dst_v] "+r"(dst_v),
        [width] "+r"(width), [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_rgb)),
        [c] "r"(argbconstants), [permb] "m"(kPermbPlanarUVByte1),
        [p0] "m"(kPermRGBToPairs0_VBMI), [p1] "m"(kPermRGBToPairs1_VBMI)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6",
        "xmm16", "xmm17", "xmm18", "xmm19", "xmm20", "xmm21", "xmm22", "xmm23",
        "k1", "k2", "k5", "k6", "k7");
}

#undef LYE_RGBTONV12UV_AVX512_BODY

#undef LYE_RGBTOUV_AVX512VNNIVBMI_MATH
#undef LYE_RGBTOUV_AVX512VNNIVBMI_UNPACK
#undef LYE_RGBTOUV_AVX512_ODD_DUP
#undef LYE_RGBTOUV_AVX512BW_MATH
#undef LYE_RGBTOUV_AVX512BW_UNPACK
#endif  // defined(LYE_ENABLE_AVX512)

// ============================================================================
// 8-11. UYVYToYRow, YUY2ToYRow, UYVYToNVUVRow, and fused UYVYToNV12Row
//       (SSSE3 / AVX2 / AVX512BW)
// ============================================================================

void UYVYToYRow_SSSE3(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  asm volatile(
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+rm"(width)
      :
      : "memory", "cc", "xmm0", "xmm1");
}

void YUY2ToYRow_SSSE3(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psrlw       $0x8,%%xmm5                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "pand        %%xmm5,%%xmm0                          \n"
      "pand        %%xmm5,%%xmm1                          \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+rm"(width)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm5");
}

void UYVYToNVUVRow_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_uv,
                         int width) {
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psrlw       $0x8,%%xmm5                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "movdqu      0x00(%[src],%[stride],1),%%xmm2        \n"
      "movdqu      0x10(%[src],%[stride],1),%%xmm3        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "pavgb       %%xmm2,%%xmm0                          \n"
      "pavgb       %%xmm3,%%xmm1                          \n"
      "pand        %%xmm5,%%xmm0                          \n"
      "pand        %%xmm5,%%xmm1                          \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_uv), [width] "+rm"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_uyvy))
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm5");
}

void UYVYToNV12Row_SSSE3(const uint8_t* src_uyvy,
                         int src_stride_uyvy,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int width) {
#if defined(__x86_64__)
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psrlw       $0x8,%%xmm5                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src0]),%%xmm0                       \n"
      "movdqu      0x10(%[src0]),%%xmm1                   \n"
      "movdqu      (%[src1]),%%xmm2                       \n"
      "movdqu      0x10(%[src1]),%%xmm3                   \n"
      "lea         0x20(%[src0]),%[src0]                  \n"
      "lea         0x20(%[src1]),%[src1]                  \n"
      "movdqa      %%xmm0,%%xmm4                          \n"
      "movdqa      %%xmm1,%%xmm6                          \n"
      "pavgb       %%xmm2,%%xmm4                          \n"
      "pavgb       %%xmm3,%%xmm6                          \n"
      "pand        %%xmm5,%%xmm4                          \n"
      "pand        %%xmm5,%%xmm6                          \n"
      "packuswb    %%xmm6,%%xmm4                          \n"
      "movdqu      %%xmm4,(%[dst_uv])                     \n"
      "lea         0x10(%[dst_uv]),%[dst_uv]              \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst_y0])                     \n"
      "lea         0x10(%[dst_y0]),%[dst_y0]              \n"
      "psrlw       $0x8,%%xmm2                            \n"
      "psrlw       $0x8,%%xmm3                            \n"
      "packuswb    %%xmm3,%%xmm2                          \n"
      "movdqu      %%xmm2,(%[dst_y1])                     \n"
      "lea         0x10(%[dst_y1]),%[dst_y1]              \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#else
  // 32-bit x86 PIC + frame-pointer safe (4 GPRs + 3 stack operands).
  const ptrdiff_t src_s = static_cast<ptrdiff_t>(src_stride_uyvy);
  const ptrdiff_t dst_s = static_cast<ptrdiff_t>(dst_stride_y);
  ptrdiff_t tmp;
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psrlw       $0x8,%%xmm5                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "mov         %[src_s],%[tmp]                        \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "movdqu      0x00(%[src],%[tmp],1),%%xmm2           \n"
      "movdqu      0x10(%[src],%[tmp],1),%%xmm3           \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "movdqa      %%xmm0,%%xmm4                          \n"
      "movdqa      %%xmm1,%%xmm6                          \n"
      "pavgb       %%xmm2,%%xmm4                          \n"
      "pavgb       %%xmm3,%%xmm6                          \n"
      "pand        %%xmm5,%%xmm4                          \n"
      "pand        %%xmm5,%%xmm6                          \n"
      "packuswb    %%xmm6,%%xmm4                          \n"
      "movdqu      %%xmm4,(%[dst_uv])                     \n"
      "lea         0x10(%[dst_uv]),%[dst_uv]              \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst_y])                      \n"
      "mov         %[dst_s],%[tmp]                        \n"
      "psrlw       $0x8,%%xmm2                            \n"
      "psrlw       $0x8,%%xmm3                            \n"
      "packuswb    %%xmm3,%%xmm2                          \n"
      "movdqu      %%xmm2,0x00(%[dst_y],%[tmp],1)         \n"
      "lea         0x10(%[dst_y]),%[dst_y]                \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [dst_uv] "+r"(dst_uv),
        [tmp] "=&r"(tmp), [width] "+m"(width)
      : [src_s] "m"(src_s), [dst_s] "m"(dst_s)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#endif
}

void YUY2ToNVUVRow_SSSE3(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_uv,
                         int width) {
  asm volatile(
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "movdqu      0x00(%[src],%[stride],1),%%xmm2        \n"
      "movdqu      0x10(%[src],%[stride],1),%%xmm3        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "pavgb       %%xmm2,%%xmm0                          \n"
      "pavgb       %%xmm3,%%xmm1                          \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_uv), [width] "+rm"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_yuy2))
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3");
}

void YUY2ToNV12Row_SSSE3(const uint8_t* src_yuy2,
                         int src_stride_yuy2,
                         uint8_t* dst_y,
                         int dst_stride_y,
                         uint8_t* dst_uv,
                         int width) {
#if defined(__x86_64__)
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psrlw       $0x8,%%xmm5                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src0]),%%xmm0                       \n"
      "movdqu      0x10(%[src0]),%%xmm1                   \n"
      "movdqu      (%[src1]),%%xmm2                       \n"
      "movdqu      0x10(%[src1]),%%xmm3                   \n"
      "lea         0x20(%[src0]),%[src0]                  \n"
      "lea         0x20(%[src1]),%[src1]                  \n"
      "movdqa      %%xmm0,%%xmm4                          \n"
      "movdqa      %%xmm1,%%xmm6                          \n"
      "pavgb       %%xmm2,%%xmm4                          \n"
      "pavgb       %%xmm3,%%xmm6                          \n"
      "psrlw       $0x8,%%xmm4                            \n"
      "psrlw       $0x8,%%xmm6                            \n"
      "packuswb    %%xmm6,%%xmm4                          \n"
      "movdqu      %%xmm4,(%[dst_uv])                     \n"
      "lea         0x10(%[dst_uv]),%[dst_uv]              \n"
      "pand        %%xmm5,%%xmm0                          \n"
      "pand        %%xmm5,%%xmm1                          \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst_y0])                     \n"
      "lea         0x10(%[dst_y0]),%[dst_y0]              \n"
      "pand        %%xmm5,%%xmm2                          \n"
      "pand        %%xmm5,%%xmm3                          \n"
      "packuswb    %%xmm3,%%xmm2                          \n"
      "movdqu      %%xmm2,(%[dst_y1])                     \n"
      "lea         0x10(%[dst_y1]),%[dst_y1]              \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#else
  // 32-bit x86 PIC + frame-pointer safe (4 GPRs + 3 stack operands).
  const ptrdiff_t src_s = static_cast<ptrdiff_t>(src_stride_yuy2);
  const ptrdiff_t dst_s = static_cast<ptrdiff_t>(dst_stride_y);
  ptrdiff_t tmp;
  asm volatile(
      "pcmpeqb     %%xmm5,%%xmm5                          \n"
      "psrlw       $0x8,%%xmm5                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "mov         %[src_s],%[tmp]                        \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "movdqu      0x00(%[src],%[tmp],1),%%xmm2           \n"
      "movdqu      0x10(%[src],%[tmp],1),%%xmm3           \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "movdqa      %%xmm0,%%xmm4                          \n"
      "movdqa      %%xmm1,%%xmm6                          \n"
      "pavgb       %%xmm2,%%xmm4                          \n"
      "pavgb       %%xmm3,%%xmm6                          \n"
      "psrlw       $0x8,%%xmm4                            \n"
      "psrlw       $0x8,%%xmm6                            \n"
      "packuswb    %%xmm6,%%xmm4                          \n"
      "movdqu      %%xmm4,(%[dst_uv])                     \n"
      "lea         0x10(%[dst_uv]),%[dst_uv]              \n"
      "pand        %%xmm5,%%xmm0                          \n"
      "pand        %%xmm5,%%xmm1                          \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst_y])                      \n"
      "mov         %[dst_s],%[tmp]                        \n"
      "pand        %%xmm5,%%xmm2                          \n"
      "pand        %%xmm5,%%xmm3                          \n"
      "packuswb    %%xmm3,%%xmm2                          \n"
      "movdqu      %%xmm2,0x00(%[dst_y],%[tmp],1)         \n"
      "lea         0x10(%[dst_y]),%[dst_y]                \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [dst_uv] "+r"(dst_uv),
        [tmp] "=&r"(tmp), [width] "+m"(width)
      : [src_s] "m"(src_s), [dst_s] "m"(dst_s)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#endif
}

// --- I400/J400/UYVY/YUY2 single-pass range-mapping kernels (SSSE3) ---

void I400ToJ400Row_SSSE3(const uint8_t* src_y,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "movdqu      96(%[c]),%%xmm2                        \n"  // YG
      "movdqu      128(%[c]),%%xmm3                       \n"  // YB
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "movdqa      %%xmm0,%%xmm1                          \n"
      "punpcklbw   %%xmm0,%%xmm0                          \n"
      "punpckhbw   %%xmm1,%%xmm1                          \n"
      "pmulhuw     %%xmm2,%%xmm0                          \n"
      "pmulhuw     %%xmm2,%%xmm1                          \n"
      "paddsw      %%xmm3,%%xmm0                          \n"
      "paddsw      %%xmm3,%%xmm1                          \n"
      "psraw       $0x6,%%xmm0                            \n"
      "psraw       $0x6,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [c] "r"(yuvconstants)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3");
}

namespace {

template <const uint8_t (&kShufY)[16]>
inline void Packed422ToJ400Row_SSSE3(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "movdqu      96(%[c]),%%xmm2                        \n"  // YG
      "movdqu      128(%[c]),%%xmm3                       \n"  // YB
      "movdqu      %[shuf_y],%%xmm4                       \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "pshufb      %%xmm4,%%xmm0                          \n"
      "pshufb      %%xmm4,%%xmm1                          \n"
      "pmulhuw     %%xmm2,%%xmm0                          \n"
      "pmulhuw     %%xmm2,%%xmm1                          \n"
      "paddsw      %%xmm3,%%xmm0                          \n"
      "paddsw      %%xmm3,%%xmm1                          \n"
      "psraw       $0x6,%%xmm0                            \n"
      "psraw       $0x6,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src), [dst] "+r"(dst),
#if defined(__x86_64__)
        [width] "+r"(width)
#else
        [width] "+m"(width)
#endif
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");
}

}  // namespace

void UYVYToJ400Row_SSSE3(const uint8_t* src_uyvy,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  Packed422ToJ400Row_SSSE3<kShuffleUYVYY>(src_uyvy, dst_y, yuvconstants, width);
}

void YUY2ToJ400Row_SSSE3(const uint8_t* src_yuy2,
                         uint8_t* dst_y,
                         const struct libyuv::YuvConstants* yuvconstants,
                         int width) {
  Packed422ToJ400Row_SSSE3<kShuffleYUY2Y>(src_yuy2, dst_y, yuvconstants, width);
}

void J400ToI400Row_SSSE3(const uint8_t* src_y,
                         uint8_t* dst_y,
                         const struct libyuv::ArgbConstants* argbconstants,
                         int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t scale32 =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y32 = static_cast<uint32_t>(argbconstants->kAddY[0]);
  asm volatile(
      "movd        %[scale],%%xmm2                        \n"
      "pshuflw     $0x0,%%xmm2,%%xmm2                     \n"
      "pshufd      $0x0,%%xmm2,%%xmm2                     \n"
      "movd        %[add_y],%%xmm3                        \n"
      "pshuflw     $0x0,%%xmm3,%%xmm3                     \n"
      "pshufd      $0x0,%%xmm3,%%xmm3                     \n"
      "pxor        %%xmm4,%%xmm4                          \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "lea         0x10(%[src]),%[src]                    \n"
      "movdqa      %%xmm0,%%xmm1                          \n"
      "punpcklbw   %%xmm4,%%xmm0                          \n"
      "punpckhbw   %%xmm4,%%xmm1                          \n"
      "pmullw      %%xmm2,%%xmm0                          \n"
      "pmullw      %%xmm2,%%xmm1                          \n"
      "paddw       %%xmm3,%%xmm0                          \n"
      "paddw       %%xmm3,%%xmm1                          \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [scale] "m"(scale32), [add_y] "m"(add_y32)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");
}

void UYVYToI400MatrixRow_SSSE3(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t scale32 =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y32 = static_cast<uint32_t>(argbconstants->kAddY[0]);
  asm volatile(
      "movd        %[scale],%%xmm2                        \n"
      "pshuflw     $0x0,%%xmm2,%%xmm2                     \n"
      "pshufd      $0x0,%%xmm2,%%xmm2                     \n"
      "movd        %[add_y],%%xmm3                        \n"
      "pshuflw     $0x0,%%xmm3,%%xmm3                     \n"
      "pshufd      $0x0,%%xmm3,%%xmm3                     \n"
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "pmullw      %%xmm2,%%xmm0                          \n"
      "pmullw      %%xmm2,%%xmm1                          \n"
      "paddw       %%xmm3,%%xmm0                          \n"
      "paddw       %%xmm3,%%xmm1                          \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [scale] "m"(scale32), [add_y] "m"(add_y32)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3");
}

void YUY2ToI400MatrixRow_SSSE3(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint32_t scale32 =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y32 = static_cast<uint32_t>(argbconstants->kAddY[0]);
  asm volatile(
      "movd        %[scale],%%xmm2                        \n"
      "pshuflw     $0x0,%%xmm2,%%xmm2                     \n"
      "pshufd      $0x0,%%xmm2,%%xmm2                     \n"
      "movd        %[add_y],%%xmm3                        \n"
      "pshuflw     $0x0,%%xmm3,%%xmm3                     \n"
      "pshufd      $0x0,%%xmm3,%%xmm3                     \n"
      "pcmpeqb     %%xmm4,%%xmm4                          \n"
      "psrlw       $0x8,%%xmm4                            \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "movdqu      (%[src]),%%xmm0                        \n"
      "movdqu      0x10(%[src]),%%xmm1                    \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "pand        %%xmm4,%%xmm0                          \n"
      "pand        %%xmm4,%%xmm1                          \n"
      "pmullw      %%xmm2,%%xmm0                          \n"
      "pmullw      %%xmm2,%%xmm1                          \n"
      "paddw       %%xmm3,%%xmm0                          \n"
      "paddw       %%xmm3,%%xmm1                          \n"
      "psrlw       $0x8,%%xmm0                            \n"
      "psrlw       $0x8,%%xmm1                            \n"
      "packuswb    %%xmm1,%%xmm0                          \n"
      "movdqu      %%xmm0,(%[dst])                        \n"
      "lea         0x10(%[dst]),%[dst]                    \n"
      "subl        $0x10,%[width]                         \n"
      "jg          1b                                     \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [scale] "m"(scale32), [add_y] "m"(add_y32)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");
}

void UYVYToYRow_AVX2(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  asm volatile(
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+rm"(width)
      :
      : "memory", "cc", "xmm0", "xmm1");
}

void YUY2ToYRow_AVX2(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsrlw      $0x8,%%ymm5,%%ymm5                     \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpand       %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpand       %%ymm5,%%ymm1,%%ymm1                   \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+rm"(width)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm5");
}

void UYVYToNVUVRow_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_uv,
                        int width) {
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsrlw      $0x8,%%ymm5,%%ymm5                     \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "vpavgb      0x00(%[src],%[stride],1),%%ymm0,%%ymm0 \n"
      "vpavgb      0x20(%[src],%[stride],1),%%ymm1,%%ymm1 \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpand       %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpand       %%ymm5,%%ymm1,%%ymm1                   \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_uv), [width] "+rm"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_uyvy))
      : "memory", "cc", "xmm0", "xmm1", "xmm5");
}

void UYVYToNV12Row_AVX2(const uint8_t* src_uyvy,
                        int src_stride_uyvy,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  const ptrdiff_t src_s = static_cast<ptrdiff_t>(src_stride_uyvy);
  const ptrdiff_t dst_s = static_cast<ptrdiff_t>(dst_stride_y);
#if defined(__x86_64__)
  const uint8_t* src_next = src_uyvy + src_s;
  uint8_t* dst_y_next = dst_y + dst_s;
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsrlw      $0x8,%%ymm5,%%ymm5                     \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src0]),%%ymm0                       \n"
      "vmovdqu     0x20(%[src0]),%%ymm1                   \n"
      "vmovdqu     (%[src1]),%%ymm2                       \n"
      "vmovdqu     0x20(%[src1]),%%ymm3                   \n"
      "lea         0x40(%[src0]),%[src0]                  \n"
      "lea         0x40(%[src1]),%[src1]                  \n"
      "vpavgb      %%ymm2,%%ymm0,%%ymm4                   \n"
      "vpavgb      %%ymm3,%%ymm1,%%ymm6                   \n"
      "vpand       %%ymm5,%%ymm4,%%ymm4                   \n"
      "vpand       %%ymm5,%%ymm6,%%ymm6                   \n"
      "vpackuswb   %%ymm6,%%ymm4,%%ymm4                   \n"
      "vpermq      $0xd8,%%ymm4,%%ymm4                    \n"
      "vmovdqu     %%ymm4,(%[dst_uv])                     \n"
      "lea         0x20(%[dst_uv]),%[dst_uv]              \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst_y0])                     \n"
      "lea         0x20(%[dst_y0]),%[dst_y0]              \n"
      "vpsrlw      $0x8,%%ymm2,%%ymm2                     \n"
      "vpsrlw      $0x8,%%ymm3,%%ymm3                     \n"
      "vpackuswb   %%ymm3,%%ymm2,%%ymm2                   \n"
      "vpermq      $0xd8,%%ymm2,%%ymm2                    \n"
      "vmovdqu     %%ymm2,(%[dst_y1])                     \n"
      "lea         0x20(%[dst_y1]),%[dst_y1]              \n"
      "sub         $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#else
  // 32-bit x86 PIC + frame-pointer safe (4 GPRs + 3 stack operands).
  ptrdiff_t tmp;
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsrlw      $0x8,%%ymm5,%%ymm5                     \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "mov         %[src_s],%[tmp]                        \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "vmovdqu     0x00(%[src],%[tmp],1),%%ymm2           \n"
      "vmovdqu     0x20(%[src],%[tmp],1),%%ymm3           \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpavgb      %%ymm2,%%ymm0,%%ymm4                   \n"
      "vpavgb      %%ymm3,%%ymm1,%%ymm6                   \n"
      "vpand       %%ymm5,%%ymm4,%%ymm4                   \n"
      "vpand       %%ymm5,%%ymm6,%%ymm6                   \n"
      "vpackuswb   %%ymm6,%%ymm4,%%ymm4                   \n"
      "vpermq      $0xd8,%%ymm4,%%ymm4                    \n"
      "vmovdqu     %%ymm4,(%[dst_uv])                     \n"
      "lea         0x20(%[dst_uv]),%[dst_uv]              \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst_y])                      \n"
      "mov         %[dst_s],%[tmp]                        \n"
      "vpsrlw      $0x8,%%ymm2,%%ymm2                     \n"
      "vpsrlw      $0x8,%%ymm3,%%ymm3                     \n"
      "vpackuswb   %%ymm3,%%ymm2,%%ymm2                   \n"
      "vpermq      $0xd8,%%ymm2,%%ymm2                    \n"
      "vmovdqu     %%ymm2,0x00(%[dst_y],%[tmp],1)         \n"
      "lea         0x20(%[dst_y]),%[dst_y]                \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst_y] "+r"(dst_y), [dst_uv] "+r"(dst_uv),
        [tmp] "=&r"(tmp), [width] "+m"(width)
      : [src_s] "m"(src_s), [dst_s] "m"(dst_s)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#endif
}

void YUY2ToNVUVRow_AVX2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_uv,
                        int width) {
  asm volatile(
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "vpavgb      0x00(%[src],%[stride],1),%%ymm0,%%ymm0 \n"
      "vpavgb      0x20(%[src],%[stride],1),%%ymm1,%%ymm1 \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_uv), [width] "+rm"(width)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_yuy2))
      : "memory", "cc", "xmm0", "xmm1");
}

void YUY2ToNV12Row_AVX2(const uint8_t* src_yuy2,
                        int src_stride_yuy2,
                        uint8_t* dst_y,
                        int dst_stride_y,
                        uint8_t* dst_uv,
                        int width) {
  const ptrdiff_t src_s = static_cast<ptrdiff_t>(src_stride_yuy2);
  const ptrdiff_t dst_s = static_cast<ptrdiff_t>(dst_stride_y);
#if defined(__x86_64__)
  const uint8_t* src_next = src_yuy2 + src_s;
  uint8_t* dst_y_next = dst_y + dst_s;
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsrlw      $0x8,%%ymm5,%%ymm5                     \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src0]),%%ymm0                       \n"
      "vmovdqu     0x20(%[src0]),%%ymm1                   \n"
      "vmovdqu     (%[src1]),%%ymm2                       \n"
      "vmovdqu     0x20(%[src1]),%%ymm3                   \n"
      "lea         0x40(%[src0]),%[src0]                  \n"
      "lea         0x40(%[src1]),%[src1]                  \n"
      "vpavgb      %%ymm2,%%ymm0,%%ymm4                   \n"
      "vpavgb      %%ymm3,%%ymm1,%%ymm6                   \n"
      "vpsrlw      $0x8,%%ymm4,%%ymm4                     \n"
      "vpsrlw      $0x8,%%ymm6,%%ymm6                     \n"
      "vpackuswb   %%ymm6,%%ymm4,%%ymm4                   \n"
      "vpermq      $0xd8,%%ymm4,%%ymm4                    \n"
      "vmovdqu     %%ymm4,(%[dst_uv])                     \n"
      "lea         0x20(%[dst_uv]),%[dst_uv]              \n"
      "vpand       %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpand       %%ymm5,%%ymm1,%%ymm1                   \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst_y0])                     \n"
      "lea         0x20(%[dst_y0]),%[dst_y0]              \n"
      "vpand       %%ymm5,%%ymm2,%%ymm2                   \n"
      "vpand       %%ymm5,%%ymm3,%%ymm3                   \n"
      "vpackuswb   %%ymm3,%%ymm2,%%ymm2                   \n"
      "vpermq      $0xd8,%%ymm2,%%ymm2                    \n"
      "vmovdqu     %%ymm2,(%[dst_y1])                     \n"
      "lea         0x20(%[dst_y1]),%[dst_y1]              \n"
      "sub         $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#else
  // 32-bit x86 PIC + frame-pointer safe (4 GPRs + 3 stack operands).
  ptrdiff_t tmp;
  asm volatile(
      "vpcmpeqb    %%ymm5,%%ymm5,%%ymm5                   \n"
      "vpsrlw      $0x8,%%ymm5,%%ymm5                     \n"  // 0x00ff
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "mov         %[src_s],%[tmp]                        \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "vmovdqu     0x00(%[src],%[tmp],1),%%ymm2           \n"
      "vmovdqu     0x20(%[src],%[tmp],1),%%ymm3           \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpavgb      %%ymm2,%%ymm0,%%ymm4                   \n"
      "vpavgb      %%ymm3,%%ymm1,%%ymm6                   \n"
      "vpsrlw      $0x8,%%ymm4,%%ymm4                     \n"
      "vpsrlw      $0x8,%%ymm6,%%ymm6                     \n"
      "vpackuswb   %%ymm6,%%ymm4,%%ymm4                   \n"
      "vpermq      $0xd8,%%ymm4,%%ymm4                    \n"
      "vmovdqu     %%ymm4,(%[dst_uv])                     \n"
      "lea         0x20(%[dst_uv]),%[dst_uv]              \n"
      "vpand       %%ymm5,%%ymm0,%%ymm0                   \n"
      "vpand       %%ymm5,%%ymm1,%%ymm1                   \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst_y])                      \n"
      "mov         %[dst_s],%[tmp]                        \n"
      "vpand       %%ymm5,%%ymm2,%%ymm2                   \n"
      "vpand       %%ymm5,%%ymm3,%%ymm3                   \n"
      "vpackuswb   %%ymm3,%%ymm2,%%ymm2                   \n"
      "vpermq      $0xd8,%%ymm2,%%ymm2                    \n"
      "vmovdqu     %%ymm2,0x00(%[dst_y],%[tmp],1)         \n"
      "lea         0x20(%[dst_y]),%[dst_y]                \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst_y] "+r"(dst_y), [dst_uv] "+r"(dst_uv),
        [tmp] "=&r"(tmp), [width] "+m"(width)
      : [src_s] "m"(src_s), [dst_s] "m"(dst_s)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "xmm6");
#endif
}

// --- I400/J400/UYVY/YUY2 single-pass range-mapping kernels (AVX2) ---

void I400ToJ400Row_AVX2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "vmovdqu     96(%[c]),%%ymm2                        \n"  // YG
      "vmovdqu     128(%[c]),%%ymm3                       \n"  // YB
      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "vpunpcklbw  %%ymm0,%%ymm0,%%ymm1                   \n"
      "vpunpckhbw  %%ymm0,%%ymm0,%%ymm0                   \n"
      "vpmulhuw    %%ymm2,%%ymm1,%%ymm1                   \n"
      "vpmulhuw    %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpaddsw     %%ymm3,%%ymm1,%%ymm1                   \n"
      "vpaddsw     %%ymm3,%%ymm0,%%ymm0                   \n"
      "vpsraw      $0x6,%%ymm1,%%ymm1                     \n"
      "vpsraw      $0x6,%%ymm0,%%ymm0                     \n"
      "vpackuswb   %%ymm0,%%ymm1,%%ymm0                   \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [c] "r"(yuvconstants)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3");
}

namespace {

template <const uint8_t (&kShufY)[16]>
inline void Packed422ToJ400Row_AVX2(
    const uint8_t* src,
    uint8_t* dst,
    const struct libyuv::YuvConstants* yuvconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  asm volatile(
      "vmovdqu        96(%[c]),%%ymm2                     \n"  // YG
      "vmovdqu        128(%[c]),%%ymm3                    \n"  // YB
      "vbroadcasti128 %[shuf_y],%%ymm4                    \n"
      ".p2align       4                                   \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpshufb     %%ymm4,%%ymm0,%%ymm0                   \n"
      "vpshufb     %%ymm4,%%ymm1,%%ymm1                   \n"
      "vpmulhuw    %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpmulhuw    %%ymm2,%%ymm1,%%ymm1                   \n"
      "vpaddsw     %%ymm3,%%ymm0,%%ymm0                   \n"
      "vpaddsw     %%ymm3,%%ymm1,%%ymm1                   \n"
      "vpsraw      $0x6,%%ymm0,%%ymm0                     \n"
      "vpsraw      $0x6,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src), [dst] "+r"(dst),
#if defined(__x86_64__)
        [width] "+r"(width)
#else
        [width] "+m"(width)
#endif
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShufY)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");
}

}  // namespace

void UYVYToJ400Row_AVX2(const uint8_t* src_uyvy,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  Packed422ToJ400Row_AVX2<kShuffleUYVYY>(src_uyvy, dst_y, yuvconstants, width);
}

void YUY2ToJ400Row_AVX2(const uint8_t* src_yuy2,
                        uint8_t* dst_y,
                        const struct libyuv::YuvConstants* yuvconstants,
                        int width) {
  Packed422ToJ400Row_AVX2<kShuffleYUY2Y>(src_yuy2, dst_y, yuvconstants, width);
}

void J400ToI400Row_AVX2(const uint8_t* src_y,
                        uint8_t* dst_y,
                        const struct libyuv::ArgbConstants* argbconstants,
                        int width) {
  if (width <= 0) {
    return;
  }
  const uint16_t scale = static_cast<uint16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vpbroadcastw %[scale],%%ymm2                       \n"
      "vpbroadcastw %[add_y],%%ymm3                       \n"
      "vpxor        %%ymm4,%%ymm4,%%ymm4                  \n"
      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "vpunpcklbw  %%ymm4,%%ymm0,%%ymm1                   \n"
      "vpunpckhbw  %%ymm4,%%ymm0,%%ymm0                   \n"
      "vpmullw     %%ymm2,%%ymm1,%%ymm1                   \n"
      "vpmullw     %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpaddw      %%ymm3,%%ymm1,%%ymm1                   \n"
      "vpaddw      %%ymm3,%%ymm0,%%ymm0                   \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpackuswb   %%ymm0,%%ymm1,%%ymm0                   \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [scale] "m"(scale), [add_y] "m"(add_y)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");
}

void UYVYToI400MatrixRow_AVX2(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint16_t scale = static_cast<uint16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vpbroadcastw %[scale],%%ymm2                       \n"
      "vpbroadcastw %[add_y],%%ymm3                       \n"
      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpmullw     %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpmullw     %%ymm2,%%ymm1,%%ymm1                   \n"
      "vpaddw      %%ymm3,%%ymm0,%%ymm0                   \n"
      "vpaddw      %%ymm3,%%ymm1,%%ymm1                   \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [scale] "m"(scale), [add_y] "m"(add_y)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3");
}

void YUY2ToI400MatrixRow_AVX2(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  if (width <= 0) {
    return;
  }
  const uint16_t scale = static_cast<uint16_t>(
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]));
  const uint16_t add_y = argbconstants->kAddY[0];
  asm volatile(
      "vpbroadcastw %[scale],%%ymm2                       \n"
      "vpbroadcastw %[add_y],%%ymm3                       \n"
      "vpcmpeqb     %%ymm4,%%ymm4,%%ymm4                  \n"
      "vpsrlw       $0x8,%%ymm4,%%ymm4                    \n"  // 0x00ff
      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vmovdqu     (%[src]),%%ymm0                        \n"
      "vmovdqu     0x20(%[src]),%%ymm1                    \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpand       %%ymm4,%%ymm0,%%ymm0                   \n"
      "vpand       %%ymm4,%%ymm1,%%ymm1                   \n"
      "vpmullw     %%ymm2,%%ymm0,%%ymm0                   \n"
      "vpmullw     %%ymm2,%%ymm1,%%ymm1                   \n"
      "vpaddw      %%ymm3,%%ymm0,%%ymm0                   \n"
      "vpaddw      %%ymm3,%%ymm1,%%ymm1                   \n"
      "vpsrlw      $0x8,%%ymm0,%%ymm0                     \n"
      "vpsrlw      $0x8,%%ymm1,%%ymm1                     \n"
      "vpackuswb   %%ymm1,%%ymm0,%%ymm0                   \n"
      "vpermq      $0xd8,%%ymm0,%%ymm0                    \n"
      "vmovdqu     %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "subl        $0x20,%[width]                         \n"
      "jg          1b                                     \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+rm"(width)
      : [scale] "m"(scale), [add_y] "m"(add_y)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4");
}

#if defined(LYE_ENABLE_AVX512)
alignas(64) static const uint64_t kPermqSplit64[8] = {0, 2, 4, 6, 1, 3, 5, 7};

#define LYE_PACKED422_ODD_BYTES_AVX512BW_BODY          \
  "vpsrlw      $0x8,%%zmm0,%%zmm0                  \n" \
  "vpsrlw      $0x8,%%zmm1,%%zmm1                  \n" \
  "vpackuswb   %%zmm1,%%zmm0,%%zmm0                \n" \
  "vpermq      %%zmm0,%%zmm4,%%zmm0                \n"

LYE_TARGET_AVX512BW
void UYVYToYRow_AVX512BW(const uint8_t* src_uyvy, uint8_t* dst_y, int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vmovdqu64   %[perm],%%zmm4                         \n"
      "cmp         $0x80,%[width]                         \n"
      "jl          10f                                    \n"
      "mov         %[dst],%[temp]                         \n"
      "and         $0x3f,%k[temp]                         \n"
      "jz          10f                                    \n"
      "neg         %k[temp]                               \n"
      "and         $0x3f,%k[temp]                         \n"
      "mov         $-1,%[mask]                            \n"
      "bzhi        %q[temp],%[mask],%[mask]               \n"
      "kmovq       %[mask],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu16   0x40(%[src]),%%zmm1%{%%k2%}%{z%}       "
      "\n" LYE_PACKED422_ODD_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k1%}                \n"
      "lea         (%[src],%[temp],2),%[src]              \n"
      "add         %[temp],%[dst]                         \n"
      "sub         %k[temp],%[width]                      \n"

      "10:                                                \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    0x40(%[src]),%%zmm1                    \n"
      "lea         0x80(%[src]),%[src]                    "
      "\n" LYE_PACKED422_ODD_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])                        \n"
      "lea         0x40(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu16   0x40(%[src]),%%zmm1%{%%k2%}%{z%}       "
      "\n" LYE_PACKED422_ODD_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [perm] "m"(kPermqSplit64)
      : "memory", "cc", "xmm0", "xmm1", "xmm4", "k1", "k2");
}

#define LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY         \
  "vpandd      %%zmm5,%%zmm0,%%zmm0                \n" \
  "vpandd      %%zmm5,%%zmm1,%%zmm1                \n" \
  "vpackuswb   %%zmm1,%%zmm0,%%zmm0                \n" \
  "vpermq      %%zmm0,%%zmm4,%%zmm0                \n"

LYE_TARGET_AVX512BW
void YUY2ToYRow_AVX512BW(const uint8_t* src_yuy2, uint8_t* dst_y, int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpternlogd  $0xff,%%zmm5,%%zmm5,%%zmm5             \n"
      "vpsrlw      $0x8,%%zmm5,%%zmm5                     \n"  // 0x00ff
      "vmovdqu64   %[perm],%%zmm4                         \n"
      "cmp         $0x80,%[width]                         \n"
      "jl          10f                                    \n"
      "mov         %[dst],%[temp]                         \n"
      "and         $0x3f,%k[temp]                         \n"
      "jz          10f                                    \n"
      "neg         %k[temp]                               \n"
      "and         $0x3f,%k[temp]                         \n"
      "mov         $-1,%[mask]                            \n"
      "bzhi        %q[temp],%[mask],%[mask]               \n"
      "kmovq       %[mask],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu16   0x40(%[src]),%%zmm1%{%%k2%}%{z%}       "
      "\n" LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k1%}                \n"
      "lea         (%[src],%[temp],2),%[src]              \n"
      "add         %[temp],%[dst]                         \n"
      "sub         %k[temp],%[width]                      \n"

      "10:                                                \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    0x40(%[src]),%%zmm1                    \n"
      "lea         0x80(%[src]),%[src]                    "
      "\n" LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])                        \n"
      "lea         0x40(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu16   0x40(%[src]),%%zmm1%{%%k2%}%{z%}       "
      "\n" LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [perm] "m"(kPermqSplit64)
      : "memory", "cc", "xmm0", "xmm1", "xmm4", "xmm5", "k1", "k2");
}

LYE_TARGET_AVX512BW
void UYVYToNVUVRow_AVX512BW(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_uv,
                            int width) {
  uintptr_t temp;
  asm volatile(
      "vpternlogd  $0xff,%%zmm5,%%zmm5,%%zmm5             \n"
      "vpsrlw      $0x8,%%zmm5,%%zmm5                     \n"  // 0x00ff
      "vmovdqu64   %[perm],%%zmm4                         \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    0x40(%[src]),%%zmm1                    \n"
      "vpavgb      0x00(%[src],%[stride],1),%%zmm0,%%zmm0 \n"
      "vpavgb      0x40(%[src],%[stride],1),%%zmm1,%%zmm1 \n"
      "lea         0x80(%[src]),%[src]                    "
      "\n" LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])                        \n"
      "lea         0x40(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu16   0x40(%[src]),%%zmm1%{%%k2%}%{z%}       \n"
      "vmovdqu16   0x00(%[src],%[stride],1),%%zmm2%{%%k1%}%{z%} \n"
      "vmovdqu16   0x40(%[src],%[stride],1),%%zmm3%{%%k2%}%{z%} \n"
      "vpavgb      %%zmm2,%%zmm0,%%zmm0                   \n"
      "vpavgb      %%zmm3,%%zmm1,%%zmm1                   "
      "\n" LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_uv), [width] "+r"(width),
        [temp] "=&r"(temp)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_uyvy)),
        [perm] "m"(kPermqSplit64)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "xmm5", "k1",
        "k2");
}

#define LYE_UYVY_TO_NV12_AVX512BW_BODY                 \
  "vpavgb      %%zmm2,%%zmm0,%%zmm6                \n" \
  "vpavgb      %%zmm3,%%zmm1,%%zmm7                \n" \
  "vpmovwb     %%zmm6,%%ymm6                       \n" \
  "vpmovwb     %%zmm7,%%ymm7                       \n" \
  "vpsrlw      $0x8,%%zmm0,%%zmm0                  \n" \
  "vpsrlw      $0x8,%%zmm1,%%zmm1                  \n" \
  "vpmovwb     %%zmm0,%%ymm0                       \n" \
  "vpmovwb     %%zmm1,%%ymm1                       \n" \
  "vpsrlw      $0x8,%%zmm2,%%zmm2                  \n" \
  "vpsrlw      $0x8,%%zmm3,%%zmm3                  \n" \
  "vpmovwb     %%zmm2,%%ymm2                       \n" \
  "vpmovwb     %%zmm3,%%ymm3                       \n"

// Single-pass 2-row fused UYVY -> NV12 (64 px x 2 rows per iteration):
// vpmovwb directly truncates low UV bytes (without vpandd) and shifted Y bytes
// into 32-byte YMM vectors (without vpermq), and 32-byte YMM stores avoid 64B
// cache-line splits on 32-mod-64 strides (such as 2592x1800). Dedicated
// src1/dst_y1 pointers avoid indexed-addressing unlamination.
LYE_TARGET_AVX512BW
void UYVYToNV12Row_AVX512BW(const uint8_t* src_uyvy,
                            int src_stride_uyvy,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width) {
  const uint8_t* src_next = src_uyvy + static_cast<ptrdiff_t>(src_stride_uyvy);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  uintptr_t temp;
  asm volatile(
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src0]),%%zmm0                       \n"
      "vmovdqu8    0x40(%[src0]),%%zmm1                   \n"
      "vmovdqu8    (%[src1]),%%zmm2                       \n"
      "vmovdqu8    0x40(%[src1]),%%zmm3                   \n"
      "lea         0x80(%[src0]),%[src0]                  \n"
      "lea         0x80(%[src1]),%[src1]                  "
      "\n" LYE_UYVY_TO_NV12_AVX512BW_BODY
      "vmovdqu     %%ymm6,(%[dst_uv])                     \n"
      "vmovdqu     %%ymm7,0x20(%[dst_uv])                 \n"
      "lea         0x40(%[dst_uv]),%[dst_uv]              \n"
      "vmovdqu     %%ymm0,(%[dst_y0])                     \n"
      "vmovdqu     %%ymm1,0x20(%[dst_y0])                 \n"
      "lea         0x40(%[dst_y0]),%[dst_y0]              \n"
      "vmovdqu     %%ymm2,(%[dst_y1])                     \n"
      "vmovdqu     %%ymm3,0x20(%[dst_y1])                 \n"
      "lea         0x40(%[dst_y1]),%[dst_y1]              \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k4                          \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k2                           \n"
      "kshiftrq    $32,%%k2,%%k3                          \n"
      "vmovdqu16   (%[src0]),%%zmm0%{%%k2%}%{z%}          \n"
      "vmovdqu16   0x40(%[src0]),%%zmm1%{%%k3%}%{z%}      \n"
      "vmovdqu16   (%[src1]),%%zmm2%{%%k2%}%{z%}          \n"
      "vmovdqu16   0x40(%[src1]),%%zmm3%{%%k3%}%{z%}      "
      "\n" LYE_UYVY_TO_NV12_AVX512BW_BODY
      "vmovdqu8    %%ymm6,(%[dst_uv])%{%%k2%}             \n"
      "vmovdqu8    %%ymm7,0x20(%[dst_uv])%{%%k3%}         \n"
      "vmovdqu8    %%ymm0,(%[dst_y0])%{%%k1%}             \n"
      "vmovdqu8    %%ymm1,0x20(%[dst_y0])%{%%k4%}         \n"
      "vmovdqu8    %%ymm2,(%[dst_y1])%{%%k1%}             \n"
      "vmovdqu8    %%ymm3,0x20(%[dst_y1])%{%%k4%}         \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_uyvy), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width),
        [temp] "=&r"(temp)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm6", "xmm7", "k1",
        "k2", "k3", "k4");
}

LYE_TARGET_AVX512BW
void YUY2ToNVUVRow_AVX512BW(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_uv,
                            int width) {
  uintptr_t temp;
  asm volatile(
      "vmovdqu64   %[perm],%%zmm4                         \n"
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "vmovdqu8    0x40(%[src]),%%zmm1                    \n"
      "vpavgb      0x00(%[src],%[stride],1),%%zmm0,%%zmm0 \n"
      "vpavgb      0x40(%[src],%[stride],1),%%zmm1,%%zmm1 \n"
      "lea         0x80(%[src]),%[src]                    "
      "\n" LYE_PACKED422_ODD_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])                        \n"
      "lea         0x40(%[dst]),%[dst]                    \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k1%}%{z%}           \n"
      "vmovdqu16   0x40(%[src]),%%zmm1%{%%k2%}%{z%}       \n"
      "vmovdqu16   0x00(%[src],%[stride],1),%%zmm2%{%%k1%}%{z%} \n"
      "vmovdqu16   0x40(%[src],%[stride],1),%%zmm3%{%%k2%}%{z%} \n"
      "vpavgb      %%zmm2,%%zmm0,%%zmm0                   \n"
      "vpavgb      %%zmm3,%%zmm1,%%zmm1                   "
      "\n" LYE_PACKED422_ODD_BYTES_AVX512BW_BODY
      "vmovdqu8    %%zmm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_uv), [width] "+r"(width),
        [temp] "=&r"(temp)
      : [stride] "r"(static_cast<ptrdiff_t>(src_stride_yuy2)),
        [perm] "m"(kPermqSplit64)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm4", "k1", "k2");
}

#define LYE_YUY2_TO_NV12_AVX512BW_BODY                 \
  "vpavgb      %%zmm2,%%zmm0,%%zmm6                \n" \
  "vpavgb      %%zmm3,%%zmm1,%%zmm7                \n" \
  "vpsrlw      $0x8,%%zmm6,%%zmm6                  \n" \
  "vpsrlw      $0x8,%%zmm7,%%zmm7                  \n" \
  "vpmovwb     %%zmm6,%%ymm6                       \n" \
  "vpmovwb     %%zmm7,%%ymm7                       \n" \
  "vpmovwb     %%zmm0,%%ymm0                       \n" \
  "vpmovwb     %%zmm1,%%ymm1                       \n" \
  "vpmovwb     %%zmm2,%%ymm2                       \n" \
  "vpmovwb     %%zmm3,%%ymm3                       \n"

// Single-pass 2-row fused YUY2 -> NV12 (64 px x 2 rows per iteration):
// vpmovwb directly truncates low Y0/Y1 bytes without shifts or masks, while
// averaged UV bytes shift right by 8 and truncate into 32-byte YMM stores.
LYE_TARGET_AVX512BW
void YUY2ToNV12Row_AVX512BW(const uint8_t* src_yuy2,
                            int src_stride_yuy2,
                            uint8_t* dst_y,
                            int dst_stride_y,
                            uint8_t* dst_uv,
                            int width) {
  const uint8_t* src_next = src_yuy2 + static_cast<ptrdiff_t>(src_stride_yuy2);
  uint8_t* dst_y_next = dst_y + static_cast<ptrdiff_t>(dst_stride_y);
  uintptr_t temp;
  asm volatile(
      "sub         $0x40,%[width]                         \n"
      "jl          2f                                     \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src0]),%%zmm0                       \n"
      "vmovdqu8    0x40(%[src0]),%%zmm1                   \n"
      "vmovdqu8    (%[src1]),%%zmm2                       \n"
      "vmovdqu8    0x40(%[src1]),%%zmm3                   \n"
      "lea         0x80(%[src0]),%[src0]                  \n"
      "lea         0x80(%[src1]),%[src1]                  "
      "\n" LYE_YUY2_TO_NV12_AVX512BW_BODY
      "vmovdqu     %%ymm6,(%[dst_uv])                     \n"
      "vmovdqu     %%ymm7,0x20(%[dst_uv])                 \n"
      "lea         0x40(%[dst_uv]),%[dst_uv]              \n"
      "vmovdqu     %%ymm0,(%[dst_y0])                     \n"
      "vmovdqu     %%ymm1,0x20(%[dst_y0])                 \n"
      "lea         0x40(%[dst_y0]),%[dst_y0]              \n"
      "vmovdqu     %%ymm2,(%[dst_y1])                     \n"
      "vmovdqu     %%ymm3,0x20(%[dst_y1])                 \n"
      "lea         0x40(%[dst_y1]),%[dst_y1]              \n"
      "sub         $0x40,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x40,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k1                           \n"
      "kshiftrq    $32,%%k1,%%k4                          \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[temp]              \n"
      "kmovq       %[temp],%%k2                           \n"
      "kshiftrq    $32,%%k2,%%k3                          \n"
      "vmovdqu16   (%[src0]),%%zmm0%{%%k2%}%{z%}          \n"
      "vmovdqu16   0x40(%[src0]),%%zmm1%{%%k3%}%{z%}      \n"
      "vmovdqu16   (%[src1]),%%zmm2%{%%k2%}%{z%}          \n"
      "vmovdqu16   0x40(%[src1]),%%zmm3%{%%k3%}%{z%}      "
      "\n" LYE_YUY2_TO_NV12_AVX512BW_BODY
      "vmovdqu8    %%ymm6,(%[dst_uv])%{%%k2%}             \n"
      "vmovdqu8    %%ymm7,0x20(%[dst_uv])%{%%k3%}         \n"
      "vmovdqu8    %%ymm0,(%[dst_y0])%{%%k1%}             \n"
      "vmovdqu8    %%ymm1,0x20(%[dst_y0])%{%%k4%}         \n"
      "vmovdqu8    %%ymm2,(%[dst_y1])%{%%k1%}             \n"
      "vmovdqu8    %%ymm3,0x20(%[dst_y1])%{%%k4%}         \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src0] "+r"(src_yuy2), [src1] "+r"(src_next), [dst_y0] "+r"(dst_y),
        [dst_y1] "+r"(dst_y_next), [dst_uv] "+r"(dst_uv), [width] "+r"(width),
        [temp] "=&r"(temp)
      :
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm6", "xmm7", "k1",
        "k2", "k3", "k4");
}

#undef LYE_YUY2_TO_NV12_AVX512BW_BODY
#undef LYE_UYVY_TO_NV12_AVX512BW_BODY
#undef LYE_PACKED422_EVEN_BYTES_AVX512BW_BODY
#undef LYE_PACKED422_ODD_BYTES_AVX512BW_BODY

// --- I400/J400/UYVY/YUY2 single-pass range-mapping kernels (AVX-512BW) ---

#define LYE_TOJ400_AVX512BW_BODY                       \
  "vpmulhuw    %%zmm2,%%zmm0,%%zmm0                \n" \
  "vpaddsw     %%zmm3,%%zmm0,%%zmm0                \n" \
  "vpsraw      $0x6,%%zmm0,%%zmm0                  \n" \
  "vpmaxsw     %%zmm5,%%zmm0,%%zmm0                \n" \
  "vpmovuswb   %%zmm0,%%ymm0                       \n"

#define LYE_TOI400_AVX512BW_BODY                       \
  "vpmullw     %%zmm2,%%zmm0,%%zmm0                \n" \
  "vpaddw      %%zmm3,%%zmm0,%%zmm0                \n" \
  "vpsrlw      $0x8,%%zmm0,%%zmm0                  \n" \
  "vpmovwb     %%zmm0,%%ymm0                       \n"

LYE_TARGET_AVX512BW
void I400ToJ400Row_AVX512BW(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastq 96(%[c]),%%zmm2                       \n"   // YG
      "vpbroadcastq 128(%[c]),%%zmm3                      \n"  // YB
      "vpxorq       %%zmm5,%%zmm5,%%zmm5                  \n"  // 0
      "sub          $0x20,%[width]                        \n"
      "jl           2f                                    \n"

      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vpmovzxbw   (%[src]),%%zmm0                        \n"
      "lea         0x20(%[src]),%[src]                    \n"
      "vpsllw      $0x8,%%zmm0,%%zmm1                     \n"
      "vporq       %%zmm1,%%zmm0,%%zmm0                   "
      "\n" LYE_TOJ400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "vmovdqu8    (%[src]),%%ymm0%{%%k1%}%{z%}           \n"
      "vpmovzxbw   %%ymm0,%%zmm0                          \n"
      "vpsllw      $0x8,%%zmm0,%%zmm1                     \n"
      "vporq       %%zmm1,%%zmm0,%%zmm0                   "
      "\n" LYE_TOJ400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants)
      : "memory", "cc", "xmm0", "xmm1", "xmm2", "xmm3", "xmm5", "k1");
}

LYE_TARGET_AVX512BW
void UYVYToJ400Row_AVX512BW(const uint8_t* src_uyvy,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastq    96(%[c]),%%zmm2                    \n"   // YG
      "vpbroadcastq    128(%[c]),%%zmm3                   \n"  // YB
      "vbroadcasti32x4 %[shuf_y],%%zmm4                   \n"
      "vpxorq          %%zmm5,%%zmm5,%%zmm5               \n"  // 0
      "sub             $0x20,%[width]                     \n"
      "jl              2f                                 \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpshufb     %%zmm4,%%zmm0,%%zmm0                   "
      "\n" LYE_TOJ400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k2%}%{z%}           \n"
      "vpshufb     %%zmm4,%%zmm0,%%zmm0                   "
      "\n" LYE_TOJ400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShuffleUYVYY)
      : "memory", "cc", "xmm0", "xmm2", "xmm3", "xmm4", "xmm5", "k1", "k2");
}

LYE_TARGET_AVX512BW
void YUY2ToJ400Row_AVX512BW(const uint8_t* src_yuy2,
                            uint8_t* dst_y,
                            const struct libyuv::YuvConstants* yuvconstants,
                            int width) {
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastq    96(%[c]),%%zmm2                    \n"   // YG
      "vpbroadcastq    128(%[c]),%%zmm3                   \n"  // YB
      "vbroadcasti32x4 %[shuf_y],%%zmm4                   \n"
      "vpxorq          %%zmm5,%%zmm5,%%zmm5               \n"  // 0
      "sub             $0x20,%[width]                     \n"
      "jl              2f                                 \n"

      ".p2align    4                                      \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpshufb     %%zmm4,%%zmm0,%%zmm0                   "
      "\n" LYE_TOJ400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k2%}%{z%}           \n"
      "vpshufb     %%zmm4,%%zmm0,%%zmm0                   "
      "\n" LYE_TOJ400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [c] "r"(yuvconstants), [shuf_y] "m"(kShuffleYUY2Y)
      : "memory", "cc", "xmm0", "xmm2", "xmm3", "xmm4", "xmm5", "k1", "k2");
}

LYE_TARGET_AVX512BW
void J400ToI400Row_AVX512BW(const uint8_t* src_y,
                            uint8_t* dst_y,
                            const struct libyuv::ArgbConstants* argbconstants,
                            int width) {
  const uint32_t scale32 =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y32 = static_cast<uint32_t>(argbconstants->kAddY[0]);
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastw %k[scale],%%zmm2                      \n"
      "vpbroadcastw %k[add_y],%%zmm3                      \n"
      "sub          $0x20,%[width]                        \n"
      "jl           2f                                    \n"

      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vpmovzxbw   (%[src]),%%zmm0                        \n"
      "lea         0x20(%[src]),%[src]                    "
      "\n" LYE_TOI400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "vmovdqu8    (%[src]),%%ymm0%{%%k1%}%{z%}           \n"
      "vpmovzxbw   %%ymm0,%%zmm0                          "
      "\n" LYE_TOI400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_y), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [scale] "r"(scale32), [add_y] "r"(add_y32)
      : "memory", "cc", "xmm0", "xmm2", "xmm3", "k1");
}

LYE_TARGET_AVX512BW
void UYVYToI400MatrixRow_AVX512BW(
    const uint8_t* src_uyvy,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const uint32_t scale32 =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y32 = static_cast<uint32_t>(argbconstants->kAddY[0]);
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastw %k[scale],%%zmm2                      \n"
      "vpbroadcastw %k[add_y],%%zmm3                      \n"
      "sub          $0x20,%[width]                        \n"
      "jl           2f                                    \n"

      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpsrlw      $0x8,%%zmm0,%%zmm0                     "
      "\n" LYE_TOI400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k2%}%{z%}           \n"
      "vpsrlw      $0x8,%%zmm0,%%zmm0                     "
      "\n" LYE_TOI400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_uyvy), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [scale] "r"(scale32), [add_y] "r"(add_y32)
      : "memory", "cc", "xmm0", "xmm2", "xmm3", "k1", "k2");
}

LYE_TARGET_AVX512BW
void YUY2ToI400MatrixRow_AVX512BW(
    const uint8_t* src_yuy2,
    uint8_t* dst_y,
    const struct libyuv::ArgbConstants* argbconstants,
    int width) {
  const uint32_t scale32 =
      static_cast<uint32_t>(argbconstants->kRGBToY[0]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[1]) +
      static_cast<uint32_t>(argbconstants->kRGBToY[2]);
  const uint32_t add_y32 = static_cast<uint32_t>(argbconstants->kAddY[0]);
  uintptr_t temp;
  uintptr_t mask;
  asm volatile(
      "vpbroadcastw %k[scale],%%zmm2                      \n"
      "vpbroadcastw %k[add_y],%%zmm3                      \n"
      "vpternlogd   $0xff,%%zmm4,%%zmm4,%%zmm4            \n"
      "vpsrlw       $0x8,%%zmm4,%%zmm4                    \n"  // 0x00ff
      "sub          $0x20,%[width]                        \n"
      "jl           2f                                    \n"

      ".p2align     4                                     \n"
      "1:                                                 \n"
      "vmovdqu8    (%[src]),%%zmm0                        \n"
      "lea         0x40(%[src]),%[src]                    \n"
      "vpandd      %%zmm4,%%zmm0,%%zmm0                   "
      "\n" LYE_TOI400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])                        \n"
      "lea         0x20(%[dst]),%[dst]                    \n"
      "sub         $0x20,%[width]                         \n"
      "jge         1b                                     \n"

      "2:                                                 \n"
      "add         $0x20,%[width]                         \n"
      "jle         99f                                    \n"
      "mov         $-1,%[temp]                            \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k1                          \n"
      "add         $0x1,%k[width]                         \n"
      "and         $-2,%k[width]                          \n"
      "bzhi        %q[width],%[temp],%[mask]              \n"
      "kmovd       %k[mask],%%k2                          \n"
      "vmovdqu16   (%[src]),%%zmm0%{%%k2%}%{z%}           \n"
      "vpandd      %%zmm4,%%zmm0,%%zmm0                   "
      "\n" LYE_TOI400_AVX512BW_BODY
      "vmovdqu8    %%ymm0,(%[dst])%{%%k1%}                \n"

      "99:                                                \n"
      "vzeroupper                                         \n"
      : [src] "+r"(src_yuy2), [dst] "+r"(dst_y), [width] "+r"(width),
        [temp] "=&r"(temp), [mask] "=&r"(mask)
      : [scale] "r"(scale32), [add_y] "r"(add_y32)
      : "memory", "cc", "xmm0", "xmm2", "xmm3", "xmm4", "k1", "k2");
}

#undef LYE_TOI400_AVX512BW_BODY
#undef LYE_TOJ400_AVX512BW_BODY
#endif  // defined(LYE_ENABLE_AVX512)

}  // namespace internal
}  // namespace libyuv_ext

#endif  // defined(LYE_ENABLE_X86)
