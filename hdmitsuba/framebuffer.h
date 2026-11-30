// Copyright 2026 Google LLC
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <optional>
#include <type_traits>
#include <utility>
#include <variant>
#include <vector>

#include <drjit-core/jit.h>
#include <drjit/array.h>
#include <drjit/array_router.h>
#include <drjit/array_traits.h>
#include <drjit/array_traverse.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>

#include "hdmitsuba/render_buffer.h"

PXR_NAMESPACE_OPEN_SCOPE

// Copies data from a host float buffer (backed by a Mitsuba Tensor) to a Hydra
// Render Buffer.
template <typename TensorT>
void CopyFromHostToRenderBuffer(
    HdMitsubaRenderBuffer* render_buffer, const float* src_data,
    const TensorT& tensor, int src_offset, int channels, bool is_int,
    const std::optional<GfRect2i>& crop_window = std::nullopt,
    const float* alpha_data = nullptr, size_t alpha_stride = 0) {
  if (!TF_VERIFY(render_buffer, "Render buffer is null.")) {
    return;
  }
  int dst_channels = HdGetComponentCount(render_buffer->GetFormat());
  const bool is_luminance_to_color = !is_int &&
                                     (channels == 1 || channels == 2) &&
                                     (dst_channels == 3 || dst_channels == 4);
  // Supports matching channel counts, RGB <-> RGBA (pad/drop alpha), and
  // luminance/luminance-alpha (Y/YA) broadcast into RGB/RGBA color buffers.
  if (!TF_VERIFY(
          dst_channels == channels || (dst_channels == 4 && channels == 3) ||
              (dst_channels == 3 && channels == 4) || is_luminance_to_color,
          "Destination and source channel counts do not match (%d vs %d)",
          dst_channels, channels)) {
    return;
  }

  size_t dst_width = render_buffer->GetWidth();
  size_t dst_height = render_buffer->GetHeight();
  size_t src_channels = tensor.shape()[2];

  size_t crop_x = 0;
  size_t crop_y = 0;
  size_t crop_w = dst_width;
  size_t crop_h = dst_height;
  if (crop_window.has_value()) {
    crop_x = crop_window->GetMinX();
    crop_y = crop_window->GetMinY();
    crop_w = crop_window->GetWidth();
    crop_h = crop_window->GetHeight();
  }

  if (crop_w != tensor.shape()[1] || crop_h != tensor.shape()[0]) {
    TF_FATAL_ERROR(
        "Tensor dimensions do not match crop window: %lu x %lu vs %lu x %lu",
        crop_w, crop_h, tensor.shape()[1], tensor.shape()[0]);
  }

  const bool is_cropped = (crop_x != 0 || crop_y != 0 || crop_w != dst_width ||
                           crop_h != dst_height);
  void* dst_ptr = render_buffer->PrepareHostBuffer(/*zero_fill=*/is_cropped);
  if (!dst_ptr) {
    render_buffer->SetConverged(true);
    return;
  }

  if (is_int) {
    int32_t* dst_int = static_cast<int32_t*>(dst_ptr);
    const int copy_channels = channels < dst_channels ? channels : dst_channels;
    for (size_t src_y = 0; src_y < crop_h; ++src_y) {
      size_t dst_y = (dst_height - 1) - (crop_y + src_y);
      const float* src_row =
          src_data + src_y * crop_w * src_channels + src_offset;
      int32_t* dst_row = dst_int + (dst_y * dst_width + crop_x) * dst_channels;
      if (copy_channels == 1 && dst_channels == 1) {
        for (size_t src_x = 0; src_x < crop_w; ++src_x) {
          dst_row[src_x] = static_cast<int32_t>(src_row[src_x * src_channels]);
        }
      } else {
        for (size_t src_x = 0; src_x < crop_w; ++src_x) {
          for (int c = 0; c < copy_channels; ++c) {
            dst_row[src_x * dst_channels + c] =
                static_cast<int32_t>(src_row[src_x * src_channels + c]);
          }
        }
      }
    }
  } else {
    float* dst_float = static_cast<float*>(dst_ptr);
    if (src_channels == static_cast<size_t>(dst_channels) &&
        dst_channels == channels && src_offset == 0) {
      const size_t row_bytes = crop_w * dst_channels * sizeof(float);
      for (size_t src_y = 0; src_y < crop_h; ++src_y) {
        size_t dst_y = (dst_height - 1) - (crop_y + src_y);
        std::memcpy(dst_float + (dst_y * dst_width + crop_x) * dst_channels,
                    src_data + src_y * crop_w * src_channels, row_bytes);
      }
    } else if (dst_channels == 4 && channels == 3) {
      for (size_t src_y = 0; src_y < crop_h; ++src_y) {
        size_t dst_y = (dst_height - 1) - (crop_y + src_y);
        const float* src_row =
            src_data + src_y * crop_w * src_channels + src_offset;
        const float* alpha_row =
            alpha_data ? alpha_data + src_y * crop_w * alpha_stride : nullptr;
        float* dst_row = dst_float + (dst_y * dst_width + crop_x) * 4;
        for (size_t src_x = 0; src_x < crop_w; ++src_x) {
          const float* sp = src_row + src_x * src_channels;
          float* dp = dst_row + src_x * 4;
          dp[0] = sp[0];
          dp[1] = sp[1];
          dp[2] = sp[2];
          dp[3] = alpha_row ? alpha_row[src_x * alpha_stride] : 1.0f;
        }
      }
    } else if (is_luminance_to_color) {
      for (size_t src_y = 0; src_y < crop_h; ++src_y) {
        size_t dst_y = (dst_height - 1) - (crop_y + src_y);
        const float* src_row =
            src_data + src_y * crop_w * src_channels + src_offset;
        float* dst_row =
            dst_float + (dst_y * dst_width + crop_x) * dst_channels;
        for (size_t src_x = 0; src_x < crop_w; ++src_x) {
          const float* sp = src_row + src_x * src_channels;
          float* dp = dst_row + src_x * dst_channels;
          dp[0] = sp[0];
          dp[1] = sp[0];
          dp[2] = sp[0];
          if (dst_channels == 4) {
            dp[3] = channels == 2 ? sp[1] : 1.0f;
          }
        }
      }
    } else {
      const int copy_channels =
          channels < dst_channels ? channels : dst_channels;
      for (size_t src_y = 0; src_y < crop_h; ++src_y) {
        size_t dst_y = (dst_height - 1) - (crop_y + src_y);
        const float* src_row =
            src_data + src_y * crop_w * src_channels + src_offset;
        float* dst_row =
            dst_float + (dst_y * dst_width + crop_x) * dst_channels;
        for (size_t src_x = 0; src_x < crop_w; ++src_x) {
          for (int c = 0; c < copy_channels; ++c) {
            dst_row[src_x * dst_channels + c] =
                src_row[src_x * src_channels + c];
          }
        }
      }
    }
  }
  render_buffer->SetConverged(true);
}

// Copies data from a Mitsuba Tensor to a Hydra Render Buffer (Scalar/CPU path).
template <typename TensorT>
void ScalarCopyToRenderBuffer(
    HdMitsubaRenderBuffer* render_buffer, const TensorT& tensor, int src_offset,
    int channels, bool is_int,
    const std::optional<GfRect2i>& crop_window = std::nullopt) {
  CopyFromHostToRenderBuffer(render_buffer, tensor.array().data(), tensor,
                             src_offset, channels, is_int, crop_window);
}

struct CopyDestination {
  HdMitsubaRenderBuffer* buffer;
  int src_offset;
  int channels;
  bool is_int;
  bool use_denoised_rgb = false;
};

// Batch-copies all output buffers / AOVs to Hydra's render buffers. When
// `denoised_rgb` is non-null, destinations with `use_denoised_rgb` read beauty
// color from it and any missing alpha channel from `tensor`.
template <typename Float, typename TensorT>
void PerformBatchedCopy(
    const TensorT& tensor, const std::vector<CopyDestination>& destinations,
    const std::optional<GfRect2i>& crop_window = std::nullopt,
    const TensorT* denoised_rgb = nullptr) {
  namespace dr = drjit;
  if (destinations.empty()) {
    return;
  }
  if constexpr (dr::is_cuda_v<Float> || dr::is_metal_v<Float>) {
    using Int32 = dr::int32_array_t<Float>;
    using UInt32 = dr::uint32_array_t<Float>;
    using Mask = dr::mask_t<Float>;

    const size_t dst_width = destinations[0].buffer->GetWidth();
    const size_t dst_height = destinations[0].buffer->GetHeight();
    const size_t dst_pixel_count = dst_width * dst_height;
    if (dst_pixel_count == 0) {
      return;
    }

    size_t crop_x = 0, crop_y = 0, crop_w = dst_width, crop_h = dst_height;
    if (crop_window.has_value()) {
      crop_x = crop_window->GetMinX();
      crop_y = crop_window->GetMinY();
      crop_w = crop_window->GetWidth();
      crop_h = crop_window->GetHeight();
    }

    const uint32_t src_channels = static_cast<uint32_t>(tensor.shape()[2]);
    auto op_u32 = [](size_t v) {
      return dr::opaque<UInt32>(static_cast<uint32_t>(v));
    };

    // Keep resolution and crop parameters as opaque 32-bit scalars to avoid
    // 64-bit GPU integer division/modulo and per-resize/crop shader recompiles.
    const UInt32 w_op = op_u32(dst_width);
    const UInt32 h_op = op_u32(dst_height);
    const UInt32 cx = op_u32(crop_x);
    const UInt32 cy = op_u32(crop_y);
    const UInt32 cw = op_u32(crop_w);
    const UInt32 ch = op_u32(crop_h);

    const UInt32 dst_pixel_idx = dr::arange<UInt32>(dst_pixel_count);
    const UInt32 dst_row = dst_pixel_idx / w_op;
    const UInt32 dst_x = dst_pixel_idx - dst_row * w_op;
    const UInt32 r_topdown = (h_op - 1u) - dst_row;
    const Mask in_crop = (dst_x >= cx) && (dst_x < cx + cw) &&
                         (r_topdown >= cy) && (r_topdown < cy + ch);
    const UInt32 src_pixel_idx =
        dr::select(in_crop, (r_topdown - cy) * cw + (dst_x - cx), 0u);
    const Float padded_alpha = dr::select(in_crop, Float(1.0f), Float(0.0f));
    const UInt32 src_base = src_pixel_idx * src_channels;

    auto read_src = [&](uint32_t offset) -> Float {
      return dr::gather<Float>(tensor.array(), src_base + offset, in_crop);
    };
    auto scatter_channels = [&](auto& dst, const auto(&vals)[4], int count) {
      using T = std::decay_t<decltype(dst)>;
      auto put = [&](const auto& v) { dr::scatter(dst, v, dst_pixel_idx); };
      if (count == 1) {
        put(vals[0]);
      } else if (count == 2) {
        put(dr::Array<T, 2>(vals[0], vals[1]));
      } else if (count == 3) {
        put(dr::Array<T, 3>(vals[0], vals[1], vals[2]));
      } else if (count == 4) {
        put(dr::Array<T, 4>(vals[0], vals[1], vals[2], vals[3]));
      }
    };

    // Fuse all destinations into a single per-pixel W*H kernel so multi-AOV
    // renders read `tensor` once and emit packetized writes.
    struct DeviceOutput {
      HdMitsubaRenderBuffer* buffer;
      std::variant<Float, Int32> array;
    };
    std::vector<DeviceOutput> device_outputs;
    device_outputs.reserve(destinations.size());
    for (const auto& dest : destinations) {
      const HdFormat format = dest.buffer->GetFormat();
      const int dst_channels = HdGetComponentCount(format);
      const size_t elem_size = dest.is_int ? sizeof(int32_t) : sizeof(float);
      const size_t out_elements = dst_pixel_count * dst_channels;
      if (!TF_VERIFY(dest.buffer->GetWidth() == dst_width &&
                         dest.buffer->GetHeight() == dst_height &&
                         out_elements > 0 &&
                         dest.buffer->GetByteSize() == out_elements * elem_size,
                     "Incompatible render buffer %s for GPU copy (%ux%u, "
                     "format %d).",
                     dest.buffer->GetId().GetText(), dest.buffer->GetWidth(),
                     dest.buffer->GetHeight(), static_cast<int>(format))) {
        continue;
      }
      const uint32_t src_off = static_cast<uint32_t>(dest.src_offset);

      if (dest.is_int) {
        Int32 out_int = dr::empty<Int32>(out_elements);
        Int32 vals[4] = {0, 0, 0, 0};
        for (int c = 0; c < std::min(dest.channels, dst_channels); ++c) {
          vals[c] = Int32(read_src(src_off + static_cast<uint32_t>(c)));
        }
        scatter_channels(out_int, vals, dst_channels);
        device_outputs.push_back({dest.buffer, std::move(out_int)});
        continue;
      }

      Float out_float = dr::empty<Float>(out_elements);
      Float vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (dest.use_denoised_rgb && denoised_rgb != nullptr) {
        const uint32_t denoised_channels =
            static_cast<uint32_t>(denoised_rgb->shape()[2]);
        const UInt32 denoised_base = src_pixel_idx * denoised_channels;
        for (int c = 0; c < std::min(3, dst_channels); ++c) {
          vals[c] = dr::gather<Float>(denoised_rgb->array(),
                                      denoised_base + static_cast<uint32_t>(c),
                                      in_crop);
        }
        if (dst_channels == 4) {
          vals[3] = denoised_channels >= 4
                        ? dr::gather<Float>(denoised_rgb->array(),
                                            denoised_base + 3u, in_crop)
                        : (dest.channels >= 4 ? read_src(src_off + 3u)
                                              : padded_alpha);
        }
      } else if ((dest.channels == 1 || dest.channels == 2) &&
                 (dst_channels == 3 || dst_channels == 4)) {
        vals[0] = vals[1] = vals[2] = read_src(src_off);
        if (dst_channels == 4) {
          vals[3] = dest.channels == 2 ? read_src(src_off + 1u) : padded_alpha;
        }
      } else {
        for (int c = 0; c < std::min(dest.channels, dst_channels); ++c) {
          vals[c] = read_src(src_off + static_cast<uint32_t>(c));
        }
        if (dst_channels == 4 && dest.channels == 3) {
          vals[3] = padded_alpha;
        }
      }
      scatter_channels(out_float, vals, dst_channels);
      device_outputs.push_back({dest.buffer, std::move(out_float)});
    }
    if (device_outputs.empty()) {
      return;
    }
    dr::eval();

    // Copy exact byte counts asynchronously directly into each render buffer's
    // CPU-readable shared allocation (avoiding power-of-2 over-copy in
    // dr::migrate and the extra CPU memcpy).
    constexpr JitBackend kBackend = dr::backend_v<Float>;
    for (const auto& output : device_outputs) {
      void* dst_ptr = output.buffer->PrepareSharedBuffer(kBackend);
      std::visit(
          [&](const auto& arr) {
            using Scalar = dr::scalar_t<std::decay_t<decltype(arr)>>;
            jit_memcpy_async(kBackend, dst_ptr, arr.data(),
                             arr.size() * sizeof(Scalar));
          },
          output.array);
    }
    dr::sync_thread();

    for (const auto& output : device_outputs) {
      output.buffer->SetConverged(true);
    }
  } else {
    if constexpr (dr::is_jit_v<Float>) {
      dr::schedule(tensor.array());
      if (denoised_rgb != nullptr) {
        dr::schedule(denoised_rgb->array());
      }
      dr::eval();
    }
    const float* src_data = tensor.array().data();
    const float* denoised_data =
        denoised_rgb != nullptr ? denoised_rgb->array().data() : nullptr;
    if constexpr (dr::is_jit_v<Float>) {
      dr::sync_thread();
    }
    for (const auto& dest : destinations) {
      if (dest.use_denoised_rgb && denoised_rgb != nullptr) {
        const int denoised_channels =
            static_cast<int>(denoised_rgb->shape()[2]);
        const bool copy_alpha =
            HdGetComponentCount(dest.buffer->GetFormat()) == 4 &&
            denoised_channels == 3 && dest.channels >= 4;
        CopyFromHostToRenderBuffer(
            dest.buffer, denoised_data, *denoised_rgb, /*src_offset=*/0,
            denoised_channels, /*is_int=*/false, crop_window,
            copy_alpha ? src_data + dest.src_offset + 3 : nullptr,
            copy_alpha ? tensor.shape()[2] : 0);
      } else {
        CopyFromHostToRenderBuffer(dest.buffer, src_data, tensor,
                                   dest.src_offset, dest.channels, dest.is_int,
                                   crop_window);
      }
    }
  }
}

PXR_NAMESPACE_CLOSE_SCOPE
