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

#include <absl/container/inlined_vector.h>
#include <drjit-core/jit.h>
#include <drjit/array.h>
#include <drjit/array_router.h>
#include <drjit/array_traits.h>
#include <drjit/array_traverse.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/rect2i.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>

#include "hdmitsuba/metal_interop.h"
#include "hdmitsuba/render_buffer.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace detail {

struct CropRect {
  size_t x;
  size_t y;
  size_t w;
  size_t h;
};

inline CropRect ResolveCropRect(const std::optional<GfRect2i>& crop_window,
                                size_t dst_width, size_t dst_height) {
  if (crop_window.has_value()) {
    const GfRect2i full_rect(GfVec2i(0, 0), static_cast<int>(dst_width),
                             static_cast<int>(dst_height));
    const GfRect2i clamped = crop_window->GetIntersection(full_rect);
    if (clamped.IsEmpty()) {
      return {0, 0, 0, 0};
    }
    return {static_cast<size_t>(clamped.GetMinX()),
            static_cast<size_t>(clamped.GetMinY()),
            static_cast<size_t>(clamped.GetWidth()),
            static_cast<size_t>(clamped.GetHeight())};
  }
  return {0, 0, dst_width, dst_height};
}

inline bool IsSupportedComponentFormat(HdFormat component_format) {
  return component_format == HdFormatFloat32 ||
         component_format == HdFormatFloat16 ||
         component_format == HdFormatInt32;
}

inline bool IsLuminanceToColor(int src_channels, int dst_channels,
                               bool is_int = false) {
  return !is_int && (src_channels == 1 || src_channels == 2) &&
         (dst_channels == 3 || dst_channels == 4);
}

inline bool IsCompatibleChannelCount(int src_channels, int dst_channels,
                                     bool is_int) {
  return dst_channels == src_channels ||
         (!is_int && ((dst_channels == 4 && src_channels == 3) ||
                      (dst_channels == 3 && src_channels == 4) ||
                      IsLuminanceToColor(src_channels, dst_channels)));
}

template <typename DstT>
void CopyRowsToHostBuffer(void* dst_ptr, size_t dst_width, size_t dst_height,
                          int dst_channels, const float* src_data,
                          size_t src_channels, int src_offset, int channels,
                          const CropRect& crop, const float* alpha_data,
                          size_t alpha_stride) {
  auto* dst = static_cast<DstT*>(dst_ptr);
  if constexpr (std::is_same_v<DstT, float>) {
    if (src_channels == static_cast<size_t>(dst_channels) &&
        dst_channels == channels && src_offset == 0) {
      const size_t row_bytes = crop.w * dst_channels * sizeof(float);
      for (size_t src_y = 0; src_y < crop.h; ++src_y) {
        const size_t dst_y = (dst_height - 1) - (crop.y + src_y);
        std::memcpy(dst + (dst_y * dst_width + crop.x) * dst_channels,
                    src_data + src_y * crop.w * src_channels, row_bytes);
      }
      return;
    }
  }

  const bool is_luminance_to_color =
      IsLuminanceToColor(channels, dst_channels, std::is_same_v<DstT, int32_t>);
  const bool pad_alpha = dst_channels == 4 && channels == 3;
  const int copy_channels = std::min(channels, dst_channels);
  const DstT one = static_cast<DstT>(1.0f);
  for (size_t src_y = 0; src_y < crop.h; ++src_y) {
    const size_t dst_y = (dst_height - 1) - (crop.y + src_y);
    const float* src_row =
        src_data + src_y * crop.w * src_channels + src_offset;
    const float* alpha_row =
        alpha_data ? alpha_data + src_y * crop.w * alpha_stride : nullptr;
    DstT* dst_row = dst + (dst_y * dst_width + crop.x) * dst_channels;
    for (size_t src_x = 0; src_x < crop.w; ++src_x) {
      const float* sp = src_row + src_x * src_channels;
      DstT* dp = dst_row + src_x * dst_channels;
      if (is_luminance_to_color) {
        const DstT y = static_cast<DstT>(sp[0]);
        dp[0] = dp[1] = dp[2] = y;
        if (dst_channels == 4) {
          dp[3] = channels == 2 ? static_cast<DstT>(sp[1]) : one;
        }
      } else {
        for (int c = 0; c < copy_channels; ++c) {
          dp[c] = static_cast<DstT>(sp[c]);
        }
        if (pad_alpha) {
          dp[3] = alpha_row ? static_cast<DstT>(alpha_row[src_x * alpha_stride])
                            : one;
        }
      }
    }
  }
}

inline std::vector<float> NearestUpscale(const float* src, size_t src_w,
                                         size_t src_h, size_t src_stride,
                                         size_t dst_w, size_t dst_h,
                                         size_t copy_count) {
  std::vector<float> out(dst_w * dst_h * copy_count);
  for (size_t y = 0; y < dst_h; ++y) {
    const float* src_row = src + ((y * src_h) / dst_h) * src_w * src_stride;
    float* dst_row = out.data() + y * dst_w * copy_count;
    for (size_t x = 0; x < dst_w; ++x) {
      std::memcpy(dst_row + x * copy_count,
                  src_row + ((x * src_w) / dst_w) * src_stride,
                  copy_count * sizeof(float));
    }
  }
  return out;
}

}  // namespace detail

// Copies data from a host float buffer (backed by a Mitsuba Tensor) to a Hydra
// Render Buffer.
template <typename TensorT>
void CopyFromHostToRenderBuffer(
    HdMitsubaRenderBuffer* render_buffer, const float* src_data,
    const TensorT& tensor, int src_offset, int channels,
    const std::optional<GfRect2i>& crop_window = std::nullopt,
    const float* alpha_data = nullptr, size_t alpha_stride = 0) {
  if (!TF_VERIFY(render_buffer, "Render buffer is null.")) {
    return;
  }
  const HdFormat format = render_buffer->GetFormat();
  const HdFormat component_format = HdGetComponentFormat(format);
  if (!detail::IsSupportedComponentFormat(component_format)) {
    TF_RUNTIME_ERROR("Unsupported render buffer format %d on %s.",
                     static_cast<int>(format),
                     render_buffer->GetId().GetText());
    return;
  }
  const int dst_channels = static_cast<int>(HdGetComponentCount(format));
  const bool is_int = component_format == HdFormatInt32;
  // Supports matching channel counts, RGB <-> RGBA (pad/drop alpha), and
  // luminance/luminance-alpha (Y/YA) broadcast into RGB/RGBA color buffers.
  if (!detail::IsCompatibleChannelCount(channels, dst_channels, is_int)) {
    TF_RUNTIME_ERROR(
        "Destination and source channel counts do not match (%d vs %d) on %s.",
        dst_channels, channels, render_buffer->GetId().GetText());
    return;
  }

  const size_t dst_width = render_buffer->GetWidth();
  const size_t dst_height = render_buffer->GetHeight();
  if (dst_width == 0 || dst_height == 0) {
    return;
  }

  const detail::CropRect crop =
      detail::ResolveCropRect(crop_window, dst_width, dst_height);
  if (crop.w == 0 || crop.h == 0) {
    render_buffer->PrepareHostBuffer(/*zero_fill=*/true);
    return;
  }

  size_t src_channels = tensor.shape()[2];
  const size_t src_h = tensor.shape()[0];
  const size_t src_w = tensor.shape()[1];
  if (src_w == 0 || src_h == 0 || src_w > crop.w || src_h > crop.h) {
    TF_RUNTIME_ERROR(
        "Tensor dimensions do not fit crop window on %s: %zu x %zu vs "
        "%zu x %zu.",
        render_buffer->GetId().GetText(), src_w, src_h, crop.w, crop.h);
    return;
  }

  std::vector<float> upscaled_src;
  std::vector<float> upscaled_alpha;
  if (src_w != crop.w || src_h != crop.h) {
    upscaled_src = detail::NearestUpscale(src_data + src_offset, src_w, src_h,
                                          src_channels, crop.w, crop.h,
                                          static_cast<size_t>(channels));
    src_data = upscaled_src.data();
    src_channels = static_cast<size_t>(channels);
    src_offset = 0;
    if (alpha_data != nullptr) {
      upscaled_alpha = detail::NearestUpscale(alpha_data, src_w, src_h,
                                              alpha_stride, crop.w, crop.h, 1);
      alpha_data = upscaled_alpha.data();
      alpha_stride = 1;
    }
  }

  const bool is_cropped = (crop.x != 0 || crop.y != 0 || crop.w != dst_width ||
                           crop.h != dst_height);
  void* dst_ptr = render_buffer->PrepareHostBuffer(/*zero_fill=*/is_cropped);
  auto copy_rows = [&](auto tag) {
    detail::CopyRowsToHostBuffer<decltype(tag)>(
        dst_ptr, dst_width, dst_height, dst_channels, src_data, src_channels,
        src_offset, channels, crop, alpha_data, alpha_stride);
  };
  if (component_format == HdFormatFloat32) {
    copy_rows(float{});
  } else if (component_format == HdFormatFloat16) {
    copy_rows(GfHalf{});
  } else {
    copy_rows(int32_t{});
  }
}

struct CopyDestination {
  HdMitsubaRenderBuffer* buffer;
  int src_offset;
  int channels;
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
  const size_t dst_width = destinations[0].buffer->GetWidth();
  const size_t dst_height = destinations[0].buffer->GetHeight();
  const size_t dst_pixel_count = dst_width * dst_height;
  if (dst_pixel_count == 0) {
    return;
  }

  const detail::CropRect crop =
      detail::ResolveCropRect(crop_window, dst_width, dst_height);
  if (crop.w == 0 || crop.h == 0) {
    for (const auto& dest : destinations) {
      if (dest.buffer->GetWidth() == dst_width &&
          dest.buffer->GetHeight() == dst_height) {
        dest.buffer->PrepareHostBuffer(/*zero_fill=*/true);
      }
    }
    return;
  }

  const size_t src_h = tensor.shape()[0];
  const size_t src_w = tensor.shape()[1];
  if (src_w == 0 || src_h == 0 || src_w > crop.w || src_h > crop.h) {
    TF_RUNTIME_ERROR(
        "Tensor dimensions do not fit crop window: %zu x %zu vs %zu x %zu.",
        src_w, src_h, crop.w, crop.h);
    return;
  }

  if constexpr (dr::is_cuda_v<Float> || dr::is_metal_v<Float>) {
    using PlainFloat = dr::detached_t<Float>;
    using Float16 = dr::float16_array_t<PlainFloat>;
    using Int32 = dr::int32_array_t<PlainFloat>;
    using UInt32 = dr::uint32_array_t<PlainFloat>;
    using Mask = dr::mask_t<PlainFloat>;

    const uint32_t src_channels = static_cast<uint32_t>(tensor.shape()[2]);
    const PlainFloat tensor_arr = dr::detach<false>(tensor.array());
    const PlainFloat denoised_arr =
        denoised_rgb != nullptr ? dr::detach<false>(denoised_rgb->array())
                                : PlainFloat();
    auto op_u32 = [](size_t v) {
      return dr::opaque<UInt32>(static_cast<uint32_t>(v));
    };

    // Keep resolution and crop parameters as opaque 32-bit scalars to avoid
    // 64-bit GPU integer division/modulo and per-resize/crop shader recompiles.
    const UInt32 h_op = op_u32(dst_height);

    // Lazily trace per-pixel crop/upscale indices only if a destination needs
    // the general scatter path instead of `flat_copy`.
    struct GeneralIndex {
      UInt32 dst_pixel_idx;
      Mask in_crop;
      UInt32 src_pixel_idx;
      PlainFloat padded_alpha;
      UInt32 src_base;
    };
    std::optional<GeneralIndex> general;
    auto get_general = [&]() -> const GeneralIndex& {
      if (!general.has_value()) {
        const UInt32 w_op = op_u32(dst_width);
        const UInt32 cx = op_u32(crop.x);
        const UInt32 cy = op_u32(crop.y);
        const UInt32 cw = op_u32(crop.w);
        const UInt32 ch = op_u32(crop.h);

        const UInt32 dst_pixel_idx = dr::arange<UInt32>(dst_pixel_count);
        const UInt32 dst_row = dst_pixel_idx / w_op;
        const UInt32 dst_x = dst_pixel_idx - dst_row * w_op;
        const UInt32 r_topdown = (h_op - 1u) - dst_row;
        const Mask in_crop = (dst_x >= cx) && (dst_x < cx + cw) &&
                             (r_topdown >= cy) && (r_topdown < cy + ch);
        UInt32 local_x = dst_x - cx;
        UInt32 local_y = r_topdown - cy;
        UInt32 src_stride_x = cw;
        if (src_w != crop.w || src_h != crop.h) {
          src_stride_x = op_u32(src_w);
          local_x = (local_x * src_stride_x) / cw;
          local_y = (local_y * op_u32(src_h)) / ch;
        }
        const UInt32 src_pixel_idx =
            dr::select(in_crop, local_y * src_stride_x + local_x, 0u);
        general.emplace(GeneralIndex{
            dst_pixel_idx,
            in_crop,
            src_pixel_idx,
            dr::select(in_crop, PlainFloat(1.0f), PlainFloat(0.0f)),
            src_pixel_idx * src_channels,
        });
      }
      return *general;
    };

    auto read_src = [&](uint32_t offset) -> PlainFloat {
      const GeneralIndex& g = get_general();
      return dr::gather<PlainFloat>(tensor_arr, g.src_base + offset, g.in_crop);
    };
    auto scatter_channels = [&](auto& dst, const auto(&vals)[4], int count) {
      using T = std::decay_t<decltype(dst)>;
      const GeneralIndex& g = get_general();
      auto put = [&](const auto& v) { dr::scatter(dst, v, g.dst_pixel_idx); };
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
      std::variant<PlainFloat, Float16, Int32> array;
    };
    std::vector<DeviceOutput> device_outputs;
    device_outputs.reserve(destinations.size());
    for (const auto& dest : destinations) {
      const HdFormat format = dest.buffer->GetFormat();
      const HdFormat component_format = HdGetComponentFormat(format);
      if (!detail::IsSupportedComponentFormat(component_format)) {
        TF_RUNTIME_ERROR("Unsupported render buffer format %d on %s.",
                         static_cast<int>(format),
                         dest.buffer->GetId().GetText());
        continue;
      }
      const int dst_channels = static_cast<int>(HdGetComponentCount(format));
      const bool is_int = component_format == HdFormatInt32;
      if (dest.buffer->GetWidth() != dst_width ||
          dest.buffer->GetHeight() != dst_height ||
          !detail::IsCompatibleChannelCount(dest.channels, dst_channels,
                                            is_int)) {
        TF_RUNTIME_ERROR(
            "Incompatible render buffer %s for GPU copy (%ux%u, format %d).",
            dest.buffer->GetId().GetText(), dest.buffer->GetWidth(),
            dest.buffer->GetHeight(), static_cast<int>(format));
        continue;
      }
      const uint32_t src_off = static_cast<uint32_t>(dest.src_offset);
      const bool use_denoised =
          !is_int && dest.use_denoised_rgb && denoised_rgb != nullptr;
      // Full-frame copies of all tensor channels are a row flip, done with a
      // single flat gather instead of per-channel gathers and scatters.
      const bool flat_copy =
          !use_denoised && src_w == dst_width && src_h == dst_height &&
          src_off == 0 && dest.channels == dst_channels &&
          src_channels == static_cast<uint32_t>(dst_channels);

      const size_t out_elements = dst_pixel_count * dst_channels;
      PlainFloat vals[4] = {0.0f, 0.0f, 0.0f, 0.0f};
      if (flat_copy) {
        const UInt32 row_stride = op_u32(dst_width * dst_channels);
        const UInt32 idx = dr::arange<UInt32>(out_elements);
        const UInt32 row = idx / row_stride;
        vals[0] = dr::gather<PlainFloat>(
            tensor_arr,
            ((h_op - 1u) - row) * row_stride + (idx - row * row_stride));
      } else if (use_denoised) {
        const GeneralIndex& g = get_general();
        const uint32_t denoised_channels =
            static_cast<uint32_t>(denoised_rgb->shape()[2]);
        const UInt32 denoised_base = g.src_pixel_idx * denoised_channels;
        for (int c = 0; c < std::min(3, dst_channels); ++c) {
          vals[c] = dr::gather<PlainFloat>(
              denoised_arr, denoised_base + static_cast<uint32_t>(c),
              g.in_crop);
        }
        if (dst_channels == 4) {
          vals[3] = denoised_channels >= 4
                        ? dr::gather<PlainFloat>(denoised_arr,
                                                 denoised_base + 3u, g.in_crop)
                        : (dest.channels >= 4 ? read_src(src_off + 3u)
                                              : g.padded_alpha);
        }
      } else if (detail::IsLuminanceToColor(dest.channels, dst_channels,
                                            is_int)) {
        vals[0] = vals[1] = vals[2] = read_src(src_off);
        if (dst_channels == 4) {
          vals[3] = dest.channels == 2 ? read_src(src_off + 1u)
                                       : get_general().padded_alpha;
        }
      } else {
        for (int c = 0; c < std::min(dest.channels, dst_channels); ++c) {
          vals[c] = read_src(src_off + static_cast<uint32_t>(c));
        }
        if (dst_channels == 4 && dest.channels == 3) {
          vals[3] = get_general().padded_alpha;
        }
      }

      auto emit = [&](auto tag) {
        using DstArray = decltype(tag);
        DstArray out;
        if (flat_copy) {
          out = DstArray(vals[0]);
          dr::schedule(out);
        } else {
          out = dr::empty<DstArray>(out_elements);
          DstArray converted[4];
          for (int c = 0; c < dst_channels; ++c) {
            converted[c] = DstArray(vals[c]);
          }
          scatter_channels(out, converted, dst_channels);
        }
        device_outputs.push_back({dest.buffer, std::move(out)});
      };
      if (component_format == HdFormatFloat32) {
        emit(PlainFloat{});
      } else if (component_format == HdFormatFloat16) {
        emit(Float16{});
      } else {
        emit(Int32{});
      }
    }
    if (device_outputs.empty()) {
      return;
    }
    dr::eval();

    // Copy exact byte counts asynchronously directly into each render buffer's
    // CPU-readable shared allocation (avoiding power-of-2 over-copy in
    // dr::migrate and the extra CPU memcpy). On Metal, after synchronizing
    // Dr.Jit, also blit them into any requested Hgi textures on HgiMetal's own
    // queue so hosts display them without a CPU upload.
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
    if constexpr (dr::is_metal_v<Float>) {
      absl::InlinedVector<HdMitsubaRenderBuffer*, 8> metal_buffers;
      for (const auto& output : device_outputs) {
        if (output.buffer->GetHgi() != nullptr) {
          metal_buffers.push_back(output.buffer);
        }
      }
      if (!metal_buffers.empty()) {
        SyncMetalHgiTextures(metal_buffers);
      }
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
      if (dest.buffer->GetWidth() != dst_width ||
          dest.buffer->GetHeight() != dst_height) {
        TF_RUNTIME_ERROR(
            "Incompatible render buffer %s for CPU copy (%ux%u vs %zux%zu).",
            dest.buffer->GetId().GetText(), dest.buffer->GetWidth(),
            dest.buffer->GetHeight(), dst_width, dst_height);
        continue;
      }
      const bool is_int =
          HdGetComponentFormat(dest.buffer->GetFormat()) == HdFormatInt32;
      if (!is_int && dest.use_denoised_rgb && denoised_rgb != nullptr) {
        const int denoised_channels =
            static_cast<int>(denoised_rgb->shape()[2]);
        const bool copy_alpha =
            HdGetComponentCount(dest.buffer->GetFormat()) == 4 &&
            denoised_channels == 3 && dest.channels >= 4;
        CopyFromHostToRenderBuffer(
            dest.buffer, denoised_data, *denoised_rgb, /*src_offset=*/0,
            denoised_channels, crop_window,
            copy_alpha ? src_data + dest.src_offset + 3 : nullptr,
            copy_alpha ? tensor.shape()[2] : 0);
      } else {
        CopyFromHostToRenderBuffer(dest.buffer, src_data, tensor,
                                   dest.src_offset, dest.channels, crop_window);
      }
    }
  }
}

PXR_NAMESPACE_CLOSE_SCOPE
