#include "kernels.h"

#include <limits.h>
#include <stddef.h>
#include <stdint.h>

#include <cstdlib>

#include "libyuv/convert.h"
#include "libyuv/convert_argb.h"
#include "libyuv/convert_from.h"
#include "libyuv/convert_from_argb.h"
#include "libyuv/planar_functions.h"

namespace libyuv_ext {
namespace internal {

namespace {

// 2-row L1-cache-resident strip buffer.
// Even strip height (2) maintains exact 4:2:0 vertical chroma pairing across
// strip boundaries, including images with odd height.
// Widths <= 2048 px fit completely on stack (<= 24 KB, zero heap allocation).
constexpr int kStripHeight = 2;
constexpr size_t kStackStripCapacityBytes = 24u * 1024u;

inline size_t AlignTo64(size_t size_bytes) {
  return (size_bytes + 63u) & ~static_cast<size_t>(63u);
}

// 64-byte aligned RAII scratch buffer backed by stack storage for typical
// <= 1080p/2K rows, falling back to a single aligned heap allocation for
// 4K/8K rows (still zero per-strip allocations inside the row loop).
class AlignedStripBuffer {
 public:
  explicit AlignedStripBuffer(size_t required_bytes)
      : heap_allocation_(nullptr), aligned_data_(nullptr) {
    if (required_bytes <= kStackStripCapacityBytes) {
      aligned_data_ = stack_storage_;
    } else if (required_bytes <= SIZE_MAX - 63u) {
      heap_allocation_ = std::malloc(required_bytes + 63u);
      if (heap_allocation_) {
        const uintptr_t raw_addr =
            reinterpret_cast<uintptr_t>(heap_allocation_);
        aligned_data_ = reinterpret_cast<uint8_t*>(
            (raw_addr + 63u) & ~static_cast<uintptr_t>(63u));
      }
    }
  }

  ~AlignedStripBuffer() {
    if (heap_allocation_) {
      std::free(heap_allocation_);
    }
  }

  AlignedStripBuffer(const AlignedStripBuffer&) = delete;
  AlignedStripBuffer& operator=(const AlignedStripBuffer&) = delete;

  uint8_t* data() const { return aligned_data_; }

 private:
  alignas(64) uint8_t stack_storage_[kStackStripCapacityBytes];
  void* heap_allocation_;
  uint8_t* aligned_data_;
};

}  // namespace

// ============================================================================
// Forward Tier 3 strip pipelines: compose strictly zero-malloc upstream
// LIBYUV_API functions so intermediate ARGB rows stay resident in L1/L2 cache.
// ============================================================================

int StripYUY2ToRGB24(const uint8_t* src_yuy2,
                     int src_stride_yuy2,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_yuy2 += static_cast<ptrdiff_t>(height - 1) * src_stride_yuy2;
    src_stride_yuy2 = -src_stride_yuy2;
  }
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  AlignedStripBuffer strip_buffer(strip_stride_argb_bytes * kStripHeight);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::YUY2ToARGBMatrix(src_yuy2, src_stride_yuy2, strip_argb,
                                          strip_stride_argb, yuvconstants,
                                          width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToRGB24(strip_argb, strip_stride_argb, dst_rgb24,
                                 dst_stride_rgb24, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_yuy2 += static_cast<ptrdiff_t>(strip_rows) * src_stride_yuy2;
    dst_rgb24 += static_cast<ptrdiff_t>(strip_rows) * dst_stride_rgb24;
  }
  return 0;
}

int StripUYVYToRGB24(const uint8_t* src_uyvy,
                     int src_stride_uyvy,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_uyvy += static_cast<ptrdiff_t>(height - 1) * src_stride_uyvy;
    src_stride_uyvy = -src_stride_uyvy;
  }
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  AlignedStripBuffer strip_buffer(strip_stride_argb_bytes * kStripHeight);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::UYVYToARGBMatrix(src_uyvy, src_stride_uyvy, strip_argb,
                                          strip_stride_argb, yuvconstants,
                                          width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToRGB24(strip_argb, strip_stride_argb, dst_rgb24,
                                 dst_stride_rgb24, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_uyvy += static_cast<ptrdiff_t>(strip_rows) * src_stride_uyvy;
    dst_rgb24 += static_cast<ptrdiff_t>(strip_rows) * dst_stride_rgb24;
  }
  return 0;
}

int StripI400ToRGB24(const uint8_t* src_y,
                     int src_stride_y,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     const struct libyuv::YuvConstants* yuvconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_y += static_cast<ptrdiff_t>(height - 1) * src_stride_y;
    src_stride_y = -src_stride_y;
  }
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  AlignedStripBuffer strip_buffer(strip_stride_argb_bytes * kStripHeight);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::I400ToARGBMatrix(src_y, src_stride_y, strip_argb,
                                          strip_stride_argb, yuvconstants,
                                          width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToRGB24(strip_argb, strip_stride_argb, dst_rgb24,
                                 dst_stride_rgb24, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_y += static_cast<ptrdiff_t>(strip_rows) * src_stride_y;
    dst_rgb24 += static_cast<ptrdiff_t>(strip_rows) * dst_stride_rgb24;
  }
  return 0;
}

int StripJ400ToRGB24(const uint8_t* src_y,
                     int src_stride_y,
                     uint8_t* dst_rgb24,
                     int dst_stride_rgb24,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_y += static_cast<ptrdiff_t>(height - 1) * src_stride_y;
    src_stride_y = -src_stride_y;
  }
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  AlignedStripBuffer strip_buffer(strip_stride_argb_bytes * kStripHeight);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::J400ToARGB(src_y, src_stride_y, strip_argb,
                                    strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToRGB24(strip_argb, strip_stride_argb, dst_rgb24,
                                 dst_stride_rgb24, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_y += static_cast<ptrdiff_t>(strip_rows) * src_stride_y;
    dst_rgb24 += static_cast<ptrdiff_t>(strip_rows) * dst_stride_rgb24;
  }
  return 0;
}

// ============================================================================
// Reverse Tier 3 strip pipelines: RGB24 -> YUV/I400 across all 6 color spaces.
// Exclusively composes zero-malloc upstream LIBYUV_API calls so every future
// upstream SIMD optimization (AVX-VNNI / AVX-512VNNI / NEON DotProd / I8MM /
// SVE2 / SME) is inherited automatically with zero per-strip heap traffic.
// ============================================================================

int StripRGB24ToI420(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     uint8_t* dst_u,
                     int dst_stride_u,
                     uint8_t* dst_v,
                     int dst_stride_v,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_rgb24 += static_cast<ptrdiff_t>(height - 1) * src_stride_rgb24;
    src_stride_rgb24 = -src_stride_rgb24;
  }
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  AlignedStripBuffer strip_buffer(strip_stride_argb_bytes * kStripHeight);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::RGB24ToARGB(src_rgb24, src_stride_rgb24, strip_argb,
                                     strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToI420Matrix(
        strip_argb, strip_stride_argb, dst_y, dst_stride_y, dst_u, dst_stride_u,
        dst_v, dst_stride_v, argbconstants, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_rgb24 += static_cast<ptrdiff_t>(strip_rows) * src_stride_rgb24;
    dst_y += static_cast<ptrdiff_t>(strip_rows) * dst_stride_y;
    dst_u += dst_stride_u;
    dst_v += dst_stride_v;
  }
  return 0;
}

int StripRGB24ToNV(const uint8_t* src_rgb24,
                   int src_stride_rgb24,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height,
                   bool is_nv21) {
  if (height < 0) {
    height = -height;
    src_rgb24 += static_cast<ptrdiff_t>(height - 1) * src_stride_rgb24;
    src_stride_rgb24 = -src_stride_rgb24;
  }
  const int half_width = (width + 1) >> 1;
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  const size_t strip_stride_uv_bytes =
      AlignTo64(static_cast<size_t>(half_width));
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  const size_t strip_argb_bytes = strip_stride_argb_bytes * kStripHeight;
  AlignedStripBuffer strip_buffer(strip_argb_bytes +
                                  strip_stride_uv_bytes * 2u);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  uint8_t* const strip_u = strip_argb + strip_argb_bytes;
  uint8_t* const strip_v = strip_u + strip_stride_uv_bytes;
  const uint8_t* const chroma_first = is_nv21 ? strip_v : strip_u;
  const uint8_t* const chroma_second = is_nv21 ? strip_u : strip_v;
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);
  const int strip_stride_uv = static_cast<int>(strip_stride_uv_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::RGB24ToARGB(src_rgb24, src_stride_rgb24, strip_argb,
                                     strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToI420Matrix(strip_argb, strip_stride_argb, dst_y,
                                      dst_stride_y, strip_u, strip_stride_uv,
                                      strip_v, strip_stride_uv, argbconstants,
                                      width, strip_rows);
    if (status != 0) {
      return status;
    }
    libyuv::MergeUVPlane(chroma_first, strip_stride_uv, chroma_second,
                         strip_stride_uv, dst_uv, dst_stride_uv, half_width, 1);
    src_rgb24 += static_cast<ptrdiff_t>(strip_rows) * src_stride_rgb24;
    dst_y += static_cast<ptrdiff_t>(strip_rows) * dst_stride_y;
    dst_uv += dst_stride_uv;
  }
  return 0;
}

int StripRAWToNV12(const uint8_t* src_raw,
                   int src_stride_raw,
                   uint8_t* dst_y,
                   int dst_stride_y,
                   uint8_t* dst_uv,
                   int dst_stride_uv,
                   const struct libyuv::ArgbConstants* argbconstants,
                   int width,
                   int height) {
  if (height < 0) {
    height = -height;
    src_raw += static_cast<ptrdiff_t>(height - 1) * src_stride_raw;
    src_stride_raw = -src_stride_raw;
  }
  const int half_width = (width + 1) >> 1;
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  const size_t strip_stride_uv_bytes =
      AlignTo64(static_cast<size_t>(half_width));
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  const size_t strip_argb_bytes = strip_stride_argb_bytes * kStripHeight;
  AlignedStripBuffer strip_buffer(strip_argb_bytes +
                                  strip_stride_uv_bytes * 2u);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  uint8_t* const strip_u = strip_argb + strip_argb_bytes;
  uint8_t* const strip_v = strip_u + strip_stride_uv_bytes;
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);
  const int strip_stride_uv = static_cast<int>(strip_stride_uv_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::RAWToARGB(src_raw, src_stride_raw, strip_argb,
                                   strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToI420Matrix(strip_argb, strip_stride_argb, dst_y,
                                      dst_stride_y, strip_u, strip_stride_uv,
                                      strip_v, strip_stride_uv, argbconstants,
                                      width, strip_rows);
    if (status != 0) {
      return status;
    }
    libyuv::MergeUVPlane(strip_u, strip_stride_uv, strip_v, strip_stride_uv,
                         dst_uv, dst_stride_uv, half_width, 1);
    src_raw += static_cast<ptrdiff_t>(strip_rows) * src_stride_raw;
    dst_y += static_cast<ptrdiff_t>(strip_rows) * dst_stride_y;
    dst_uv += dst_stride_uv;
  }
  return 0;
}

int StripRGB24ToYUY2(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_yuy2,
                     int dst_stride_yuy2,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_rgb24 += static_cast<ptrdiff_t>(height - 1) * src_stride_rgb24;
    src_stride_rgb24 = -src_stride_rgb24;
  }
  const int half_width = (width + 1) >> 1;
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  const size_t strip_stride_y_bytes = AlignTo64(static_cast<size_t>(width));
  const size_t strip_stride_uv_bytes =
      AlignTo64(static_cast<size_t>(half_width));
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  const size_t strip_argb_bytes = strip_stride_argb_bytes * kStripHeight;
  const size_t strip_y_bytes = strip_stride_y_bytes * kStripHeight;
  const size_t strip_uv_bytes = strip_stride_uv_bytes * kStripHeight;
  AlignedStripBuffer strip_buffer(strip_argb_bytes + strip_y_bytes +
                                  strip_uv_bytes * 2u);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  uint8_t* const strip_y = strip_argb + strip_argb_bytes;
  uint8_t* const strip_u = strip_y + strip_y_bytes;
  uint8_t* const strip_v = strip_u + strip_uv_bytes;
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);
  const int strip_stride_y = static_cast<int>(strip_stride_y_bytes);
  const int strip_stride_uv = static_cast<int>(strip_stride_uv_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::RGB24ToARGB(src_rgb24, src_stride_rgb24, strip_argb,
                                     strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToI422Matrix(strip_argb, strip_stride_argb, strip_y,
                                      strip_stride_y, strip_u, strip_stride_uv,
                                      strip_v, strip_stride_uv, argbconstants,
                                      width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::I422ToYUY2(strip_y, strip_stride_y, strip_u,
                                strip_stride_uv, strip_v, strip_stride_uv,
                                dst_yuy2, dst_stride_yuy2, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_rgb24 += static_cast<ptrdiff_t>(strip_rows) * src_stride_rgb24;
    dst_yuy2 += static_cast<ptrdiff_t>(strip_rows) * dst_stride_yuy2;
  }
  return 0;
}

int StripRGB24ToUYVY(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_uyvy,
                     int dst_stride_uyvy,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_rgb24 += static_cast<ptrdiff_t>(height - 1) * src_stride_rgb24;
    src_stride_rgb24 = -src_stride_rgb24;
  }
  const int half_width = (width + 1) >> 1;
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  const size_t strip_stride_y_bytes = AlignTo64(static_cast<size_t>(width));
  const size_t strip_stride_uv_bytes =
      AlignTo64(static_cast<size_t>(half_width));
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  const size_t strip_argb_bytes = strip_stride_argb_bytes * kStripHeight;
  const size_t strip_y_bytes = strip_stride_y_bytes * kStripHeight;
  const size_t strip_uv_bytes = strip_stride_uv_bytes * kStripHeight;
  AlignedStripBuffer strip_buffer(strip_argb_bytes + strip_y_bytes +
                                  strip_uv_bytes * 2u);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  uint8_t* const strip_y = strip_argb + strip_argb_bytes;
  uint8_t* const strip_u = strip_y + strip_y_bytes;
  uint8_t* const strip_v = strip_u + strip_uv_bytes;
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);
  const int strip_stride_y = static_cast<int>(strip_stride_y_bytes);
  const int strip_stride_uv = static_cast<int>(strip_stride_uv_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::RGB24ToARGB(src_rgb24, src_stride_rgb24, strip_argb,
                                     strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToI422Matrix(strip_argb, strip_stride_argb, strip_y,
                                      strip_stride_y, strip_u, strip_stride_uv,
                                      strip_v, strip_stride_uv, argbconstants,
                                      width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::I422ToUYVY(strip_y, strip_stride_y, strip_u,
                                strip_stride_uv, strip_v, strip_stride_uv,
                                dst_uyvy, dst_stride_uyvy, width, strip_rows);
    if (status != 0) {
      return status;
    }
    src_rgb24 += static_cast<ptrdiff_t>(strip_rows) * src_stride_rgb24;
    dst_uyvy += static_cast<ptrdiff_t>(strip_rows) * dst_stride_uyvy;
  }
  return 0;
}

int StripRGB24ToI400(const uint8_t* src_rgb24,
                     int src_stride_rgb24,
                     uint8_t* dst_y,
                     int dst_stride_y,
                     const struct libyuv::ArgbConstants* argbconstants,
                     int width,
                     int height) {
  if (height < 0) {
    height = -height;
    src_rgb24 += static_cast<ptrdiff_t>(height - 1) * src_stride_rgb24;
    src_stride_rgb24 = -src_stride_rgb24;
  }
  const int half_width = (width + 1) >> 1;
  const size_t strip_stride_argb_bytes =
      AlignTo64(static_cast<size_t>(width) * 4u);
  const size_t strip_stride_uv_bytes =
      AlignTo64(static_cast<size_t>(half_width));
  if (strip_stride_argb_bytes > static_cast<size_t>(INT_MAX)) {
    return -1;
  }
  const size_t strip_argb_bytes = strip_stride_argb_bytes * kStripHeight;
  AlignedStripBuffer strip_buffer(strip_argb_bytes +
                                  strip_stride_uv_bytes * 2u);
  if (!strip_buffer.data()) {
    return 1;
  }
  uint8_t* const strip_argb = strip_buffer.data();
  uint8_t* const strip_u_discard = strip_argb + strip_argb_bytes;
  uint8_t* const strip_v_discard = strip_u_discard + strip_stride_uv_bytes;
  const int strip_stride_argb = static_cast<int>(strip_stride_argb_bytes);
  const int strip_stride_uv = static_cast<int>(strip_stride_uv_bytes);

  for (int y = 0; y < height; y += kStripHeight) {
    const int strip_rows =
        (height - y >= kStripHeight) ? kStripHeight : (height - y);
    int status = libyuv::RGB24ToARGB(src_rgb24, src_stride_rgb24, strip_argb,
                                     strip_stride_argb, width, strip_rows);
    if (status != 0) {
      return status;
    }
    status = libyuv::ARGBToI420Matrix(
        strip_argb, strip_stride_argb, dst_y, dst_stride_y, strip_u_discard,
        strip_stride_uv, strip_v_discard, strip_stride_uv, argbconstants, width,
        strip_rows);
    if (status != 0) {
      return status;
    }
    src_rgb24 += static_cast<ptrdiff_t>(strip_rows) * src_stride_rgb24;
    dst_y += static_cast<ptrdiff_t>(strip_rows) * dst_stride_y;
  }
  return 0;
}

}  // namespace internal
}  // namespace libyuv_ext
