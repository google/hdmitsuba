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

#include "hdmitsuba/denoiser.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <initializer_list>
#include <memory>
#include <optional>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include <drjit-core/jit.h>
#include <drjit/array.h>
#include <drjit/array_router.h>
#include <drjit/tensor.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/transform.h>
#include <mitsuba/core/vector.h>
#include <mitsuba/render/sensor.h>
#include <pxr/base/tf/debug.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/pxr.h>

#include "hdmitsuba/debug_codes.h"

#if defined(HDMITSUBA_ENABLE_OIDN)
#include <OpenImageDenoise/oidn.hpp>
#endif

#if defined(MI_ENABLE_CUDA)
#include <mitsuba/render/optixdenoiser.h>
#endif

#if defined(MI_ENABLE_METAL)
#include <drjit-core/metal.h>
#endif

PXR_NAMESPACE_OPEN_SCOPE

namespace dr = drjit;

namespace {

std::optional<size_t> FindContiguousAovOffset(
    const std::vector<std::string>& aov_names,
    std::initializer_list<std::string_view> target_names, size_t base_channels,
    size_t total_channels) {
  auto end = aov_names.begin() +
             std::min(aov_names.size(), total_channels - base_channels);
  auto it = std::search(aov_names.begin(), end, target_names.begin(),
                        target_names.end());
  if (it == end) {
    return std::nullopt;
  }
  return base_channels + static_cast<size_t>(it - aov_names.begin());
}

#if defined(HDMITSUBA_ENABLE_OIDN)
#if defined(__APPLE__) && OIDN_VERSION >= 20200
#define HDMITSUBA_OIDN_METAL 1
#if defined(MI_ENABLE_METAL)
#define HDMITSUBA_OIDN_METAL_INTEROP 1
#endif
#endif

bool CheckOidnError(oidn::DeviceRef& device, const char* context) {
  const char* error_message = nullptr;
  if (device.getError(error_message) == oidn::Error::None) {
    return true;
  }
  TF_RUNTIME_ERROR("%s: %s", context,
                   error_message ? error_message : "unknown error");
  return false;
}

MI_VARIANT
struct OidnDenoiserBackend {
  MI_IMPORT_TYPES(Sensor);

  using ConfigKey = std::tuple<size_t, size_t, bool, bool, bool>;

  struct FilterSlot {
    oidn::FilterRef filter;
    ConfigKey config{0, 0, false, false, false};
  };

  bool EnsureDevice() {
#if defined(HDMITSUBA_OIDN_METAL_INTEROP)
    if constexpr (dr::is_metal_v<Float>) {
      if (device && metal_queue != nullptr &&
          jit_metal_command_queue() != metal_queue) {
        filter_slots = {};
        device.release();
        metal_queue = nullptr;
      }
    }
#endif
    if (device) {
      return true;
    }

#if defined(HDMITSUBA_OIDN_METAL)
    auto try_metal = [&](oidn::DeviceRef candidate) {
      if (candidate) {
        candidate.commit();
        if (candidate.getError() == oidn::Error::None) {
          device = std::move(candidate);
          return true;
        }
      }
      oidn::getError();
      return false;
    };
    if constexpr (dr::is_metal_v<Float>) {
#if defined(HDMITSUBA_OIDN_METAL_INTEROP)
      if (void* queue = jit_metal_command_queue();
          try_metal(oidn::newMetalDevice(queue))) {
        metal_queue = queue;
      }
#endif
    } else {
      try_metal(oidn::newDevice(oidn::DeviceType::Metal));
    }
#endif

    if (!device) {
      device = oidn::newDevice(oidn::DeviceType::CPU);
      if (device) {
        device.commit();
      }
      if (!CheckOidnError(device, "Failed to initialize OpenImageDenoise") ||
          !device) {
        device.release();
        return false;
      }
    }
    TF_DEBUG(HDMITSUBA_LIFECYCLE)
        .Msg("Initialized OpenImageDenoise %s device\n",
             device.get<oidn::DeviceType>("type") == oidn::DeviceType::CPU
                 ? "CPU"
                 : "Metal");
    return true;
  }

  // Keeps the two most recently used filter configurations warm so interactive
  // viewports alternating between coarse and full resolutions avoid filter
  // re-planning and scratch reallocations.
  oidn::FilterRef& GetOrCreateFilter(size_t width, size_t height,
                                     bool has_albedo, bool has_normals,
                                     bool interactive) {
    const ConfigKey key(width, height, has_albedo, has_normals, interactive);
    if (filter_slots[0].filter && filter_slots[0].config == key) {
      return filter_slots[0].filter;
    }
    if (filter_slots[1].filter && filter_slots[1].config == key) {
      std::swap(filter_slots[0], filter_slots[1]);
      return filter_slots[0].filter;
    }
    oidn::FilterRef new_filter = device.newFilter("RT");
    if (new_filter) {
      new_filter.set("hdr", true);
#if OIDN_VERSION >= 20300
      new_filter.set("quality",
                     interactive ? oidn::Quality::Fast : oidn::Quality::High);
#elif OIDN_VERSION >= 20200
      new_filter.set("quality", interactive ? oidn::Quality::Balanced
                                            : oidn::Quality::High);
#endif
    }
    filter_slots[1] = std::move(filter_slots[0]);
    filter_slots[0] = FilterSlot{std::move(new_filter), key};
    return filter_slots[0].filter;
  }

  bool RunFilter(const oidn::BufferRef& in_buf, size_t in_offset,
                 const oidn::BufferRef& out_buf, size_t out_offset,
                 const TensorXf& tensor,
                 const std::optional<size_t>& albedo_offset,
                 const std::optional<size_t>& normal_offset, bool interactive) {
    if (!in_buf || !out_buf) {
      CheckOidnError(device, "Failed to prepare OpenImageDenoise buffers");
      return false;
    }
    const size_t height = tensor.shape()[0];
    const size_t width = tensor.shape()[1];
    oidn::FilterRef& filter =
        GetOrCreateFilter(width, height, albedo_offset.has_value(),
                          normal_offset.has_value(), interactive);
    if (!filter) {
      CheckOidnError(device, "Failed to create OpenImageDenoise filter");
      return false;
    }
    const size_t pixel_stride = tensor.shape()[2] * sizeof(float);
    const size_t row_stride = width * pixel_stride;
    const size_t out_pixel_stride = 3 * sizeof(float);
    auto bind = [&](const char* name, std::optional<size_t> ch) {
      if (ch) {
        filter.setImage(name, in_buf, oidn::Format::Float3, width, height,
                        in_offset + *ch * sizeof(float), pixel_stride,
                        row_stride);
      } else {
        filter.unsetImage(name);
      }
    };
    bind("color", 0);
    bind("albedo", albedo_offset);
    bind("normal", normal_offset);
    filter.setImage("output", out_buf, oidn::Format::Float3, width, height,
                    out_offset, out_pixel_stride, width * out_pixel_stride);
    filter.commit();
    filter.execute();
    return CheckOidnError(device, "OpenImageDenoise filter execution failed");
  }

  void Reset() {}

  TensorXf Denoise(const TensorXf& display_result, const Sensor* /*sensor*/,
                   size_t /*base_channels*/,
                   const std::optional<size_t>& albedo_offset,
                   const std::optional<size_t>& normal_offset,
                   const std::optional<size_t>& /*flow_offset*/,
                   bool interactive) {
    if (!EnsureDevice()) {
      return {};
    }

    const size_t height = display_result.shape()[0];
    const size_t width = display_result.shape()[1];
    const size_t rgb_count = height * width * 3;
    const size_t rgb_bytes = rgb_count * sizeof(float);

#if defined(HDMITSUBA_OIDN_METAL_INTEROP)
    if constexpr (dr::is_metal_v<Float>) {
      if (metal_queue != nullptr) {
        const float* in_ptr = display_result.array().data();
        Float out_arr = dr::empty<Float>(rgb_count);
        float* out_ptr = out_arr.data();
        jit_flush_thread();

        auto wrap = [&](void* ptr, size_t& offset) -> oidn::BufferRef {
          void* mtl = jit_metal_lookup_buffer(ptr, &offset);
          return mtl ? oidnNewSharedBufferFromMetal(device.getHandle(), mtl)
                     : nullptr;
        };
        size_t in_offset = 0;
        size_t out_offset = 0;
        oidn::BufferRef in_buf = wrap(const_cast<float*>(in_ptr), in_offset);
        oidn::BufferRef out_buf = wrap(out_ptr, out_offset);
        if (RunFilter(in_buf, in_offset, out_buf, out_offset, display_result,
                      albedo_offset, normal_offset, interactive)) {
          return TensorXf(std::move(out_arr), {height, width, 3});
        }
        return {};
      }
    }
#endif

    using Array = typename TensorXf::Array;
    const size_t total_bytes = display_result.size() * sizeof(float);
    auto run_host_filter = [&](const float* host_in, float* host_out) {
      if (device.get<bool>("systemMemorySupported")) {
        oidn::BufferRef in_buf =
            device.newBuffer(const_cast<float*>(host_in), total_bytes);
        oidn::BufferRef out_buf = device.newBuffer(host_out, rgb_bytes);
        return RunFilter(in_buf, 0, out_buf, 0, display_result, albedo_offset,
                         normal_offset, interactive);
      }
      if (!staging_buffer || staging_buffer.getSize() < total_bytes) {
        staging_buffer = device.newBuffer(total_bytes);
      }
      if (!output_staging_buffer ||
          output_staging_buffer.getSize() < rgb_bytes) {
        output_staging_buffer = device.newBuffer(rgb_bytes);
      }
      if (staging_buffer) {
        staging_buffer.write(/*byteOffset=*/0, total_bytes, host_in);
      }
      if (!RunFilter(staging_buffer, 0, output_staging_buffer, 0,
                     display_result, albedo_offset, normal_offset,
                     interactive)) {
        return false;
      }
      output_staging_buffer.read(/*byteOffset=*/0, rgb_bytes, host_out);
      return CheckOidnError(device, "OpenImageDenoise buffer readback failed");
    };

    if constexpr (dr::is_metal_v<Float>) {
      auto host_in = dr::migrate(display_result.array(), JitBackend::None);
      dr::sync_thread();
      std::vector<float> host_out(rgb_count);
      if (!run_host_filter(host_in.data(), host_out.data())) {
        return {};
      }
      const size_t shape[3] = {height, width, 3};
      return TensorXf(host_out.data(), 3, shape);
    } else {
      const float* host_in = display_result.array().data();
      if constexpr (dr::is_jit_v<Float>) {
        dr::sync_thread();
      }
      Array out_arr = dr::empty<Array>(rgb_count);
      if (!run_host_filter(host_in, out_arr.data())) {
        return {};
      }
      return TensorXf(std::move(out_arr), {height, width, 3});
    }
  }

  // `filter_slots` and staging buffers must be destroyed before `device`.
  oidn::DeviceRef device;
  oidn::BufferRef staging_buffer;
  oidn::BufferRef output_staging_buffer;
  std::array<FilterSlot, 2> filter_slots;
#if defined(HDMITSUBA_OIDN_METAL_INTEROP)
  void* metal_queue = nullptr;
#endif
};

#undef HDMITSUBA_OIDN_METAL
#undef HDMITSUBA_OIDN_METAL_INTEROP

template <typename Float, typename Spectrum>
using NonCudaDenoiserBackend = OidnDenoiserBackend<Float, Spectrum>;
#else
MI_VARIANT
struct UnavailableOidnDenoiserBackend {
  MI_IMPORT_TYPES(Sensor);

  void Reset() {}

  TensorXf Denoise(const TensorXf& /*display_result*/, const Sensor* /*sensor*/,
                   size_t /*base_channels*/,
                   const std::optional<size_t>& /*albedo_offset*/,
                   const std::optional<size_t>& /*normal_offset*/,
                   const std::optional<size_t>& /*flow_offset*/,
                   bool /*interactive*/) {
    TF_RUNTIME_ERROR(
        "CPU/LLVM/Metal denoising requires hdMitsuba to be built with "
        "OpenImageDenoise support (HDMITSUBA_ENABLE_OIDN).");
    return {};
  }
};

template <typename Float, typename Spectrum>
using NonCudaDenoiserBackend = UnavailableOidnDenoiserBackend<Float, Spectrum>;
#endif

#if defined(MI_ENABLE_CUDA)
struct ScopedCudaContext {
  ScopedCudaContext() { jit_cuda_push_context(jit_cuda_context()); }
  ~ScopedCudaContext() {
    try {
      jit_cuda_pop_context();
    } catch (...) {
    }
  }
  ScopedCudaContext(const ScopedCudaContext&) = delete;
  ScopedCudaContext& operator=(const ScopedCudaContext&) = delete;
};

MI_VARIANT
struct OptixDenoiserBackend {
  MI_IMPORT_TYPES(Sensor);

  using ConfigKey = std::tuple<uint32_t, uint32_t, bool, bool, bool>;
  using OptixDenoiserType = mitsuba::OptixDenoiser<Float, Spectrum>;

  struct CacheSlot {
    mitsuba::ref<OptixDenoiserType> denoiser = nullptr;
    ConfigKey config{0, 0, false, false, false};
  };

  ~OptixDenoiserBackend() {
    if ((slots[0].denoiser || slots[1].denoiser) &&
        jit_has_backend(JitBackend::CUDA)) {
      try {
        ScopedCudaContext cuda_guard;
        slots[0].denoiser = nullptr;
        slots[1].denoiser = nullptr;
      } catch (...) {
      }
    }
  }

  void Reset() { prev_denoised = TensorXf(); }

  // Returns a cached OptiX denoiser matching the resolution, guide AOVs, and
  // temporal mode, keeping the two most recently used configurations warm.
  const OptixDenoiserType& GetOrCreateDenoiser(uint32_t width, uint32_t height,
                                               bool has_albedo,
                                               bool has_normals,
                                               bool has_temporal) {
    const ConfigKey config_key(width, height, has_albedo, has_normals,
                               has_temporal);
    if (slots[0].denoiser && slots[0].config == config_key) {
      return *slots[0].denoiser;
    }
    Reset();
    if (slots[1].denoiser && slots[1].config == config_key) {
      std::swap(slots[0], slots[1]);
      return *slots[0].denoiser;
    }
    // Mitsuba's ~OptixDenoiser calls optixDenoiserDestroy without pushing
    // Dr.Jit's CUDA context, so guard both construction and slot eviction.
    ScopedCudaContext cuda_guard;
    mitsuba::ref<OptixDenoiserType> new_denoiser = new OptixDenoiserType(
        ScalarVector2u(width, height), has_albedo, has_normals, has_temporal);
    slots[1] = std::move(slots[0]);
    slots[0] = CacheSlot{std::move(new_denoiser), config_key};
    return *slots[0].denoiser;
  }

  TensorXf Denoise(const TensorXf& display_result, const Sensor* sensor,
                   size_t base_channels,
                   const std::optional<size_t>& albedo_offset,
                   const std::optional<size_t>& normal_offset,
                   const std::optional<size_t>& flow_offset,
                   bool /*interactive*/) {
    const size_t height = display_result.shape()[0];
    const size_t width = display_result.shape()[1];
    const size_t total_channels = display_result.shape()[2];
    const bool has_albedo = albedo_offset.has_value();
    const bool has_normals = normal_offset.has_value();
    const bool has_temporal = flow_offset.has_value();

    const OptixDenoiserType& denoiser = GetOrCreateDenoiser(
        static_cast<uint32_t>(width), static_cast<uint32_t>(height), has_albedo,
        has_normals, has_temporal);

    if (total_channels == base_channels &&
        (base_channels == 3 || base_channels == 4)) {
      dr::eval(display_result);
      return denoiser(display_result);
    }

    using UInt32 = dr::uint32_array_t<Float>;
    size_t pixel_count = width * height;
    auto extract = [&](size_t offset, size_t n) -> TensorXf {
      UInt32 index = dr::arange<UInt32>(pixel_count * n);
      UInt32 src = (index / static_cast<uint32_t>(n)) *
                       static_cast<uint32_t>(total_channels) +
                   (index % static_cast<uint32_t>(n)) +
                   static_cast<uint32_t>(offset);
      return TensorXf(dr::gather<Float>(display_result.array(), src),
                      {height, width, n});
    };

    TensorXf noisy_rgb = extract(0, 3);
    TensorXf albedo = has_albedo ? extract(*albedo_offset, 3) : TensorXf();
    TensorXf normals = has_normals ? extract(*normal_offset, 3) : TensorXf();
    AffineTransform4f to_sensor;
    if (has_normals) {
      to_sensor = AffineTransform4f(
          sensor->world_transform_scalar(sensor->shutter_open()).inverse());
      dr::make_opaque(to_sensor);
    }

    if (!has_temporal) {
      dr::eval(noisy_rgb, albedo, normals);
      return denoiser(noisy_rgb, albedo, normals, to_sensor);
    }

    bool has_prev = prev_denoised.shape() == noisy_rgb.shape();
    TensorXf flow = has_prev ? extract(*flow_offset, 2)
                             : TensorXf(dr::zeros<Float>(pixel_count * 2),
                                        {height, width, 2});
    dr::eval(noisy_rgb, albedo, normals, flow);
    prev_denoised = denoiser(noisy_rgb, albedo, normals, to_sensor, flow,
                             has_prev ? prev_denoised : noisy_rgb);
    return prev_denoised;
  }

  // Two-slot MRU cache so interactive viewports alternating between a
  // downsampled drag resolution and full resolution keep both warm.
  std::array<CacheSlot, 2> slots;
  TensorXf prev_denoised;
};
#endif

}  // namespace

MI_VARIANT
struct Denoiser<Float, Spectrum>::Impl {
#if defined(MI_ENABLE_CUDA)
  using DenoiserBackend =
      std::conditional_t<dr::is_cuda_v<Float>,
                         OptixDenoiserBackend<Float, Spectrum>,
                         NonCudaDenoiserBackend<Float, Spectrum>>;
#else
  using DenoiserBackend = NonCudaDenoiserBackend<Float, Spectrum>;
#endif

  DenoiserBackend backend;
};

MI_VARIANT Denoiser<Float, Spectrum>::Denoiser() = default;
MI_VARIANT Denoiser<Float, Spectrum>::~Denoiser() = default;
MI_VARIANT Denoiser<Float, Spectrum>::Denoiser(Denoiser&&) noexcept = default;
MI_VARIANT Denoiser<Float, Spectrum>& Denoiser<Float, Spectrum>::operator=(
    Denoiser&&) noexcept = default;

MI_VARIANT typename Denoiser<Float, Spectrum>::TensorXf
Denoiser<Float, Spectrum>::Denoise(
    const TensorXf& display_result, const Sensor* sensor,
    const std::vector<AovRequest>& aov_requests, size_t base_channels,
    const std::vector<std::string>& integrator_aov_names,
    bool allow_temporal_flow, bool interactive) {
  const size_t height = display_result.shape()[0];
  const size_t width = display_result.shape()[1];
  const size_t total_channels = display_result.shape()[2];
  if (width == 0 || height == 0 || total_channels < base_channels) {
    return {};
  }

  std::optional<size_t> albedo_offset;
  std::optional<size_t> normal_offset;
  size_t current_offset = base_channels + integrator_aov_names.size();
  for (const AovRequest& aov_request : aov_requests) {
    if (current_offset + aov_request.channel_count > total_channels) {
      break;
    }
    if (aov_request.mitsuba_name == "albedo:albedo" &&
        !albedo_offset.has_value()) {
      albedo_offset = current_offset;
    } else if (aov_request.mitsuba_name == "sh_normal:sh_normal" &&
               !normal_offset.has_value()) {
      normal_offset = current_offset;
    }
    current_offset += aov_request.channel_count;
  }

  if (!albedo_offset.has_value()) {
    albedo_offset = FindContiguousAovOffset(
        integrator_aov_names, {"albedo.R", "albedo.G", "albedo.B"},
        base_channels, total_channels);
  }
  if (!normal_offset.has_value()) {
    normal_offset = FindContiguousAovOffset(
        integrator_aov_names, {"sh_normal.X", "sh_normal.Y", "sh_normal.Z"},
        base_channels, total_channels);
  }
  std::optional<size_t> flow_offset =
      allow_temporal_flow
          ? FindContiguousAovOffset(integrator_aov_names, {"flow.X", "flow.Y"},
                                    base_channels, total_channels)
          : std::nullopt;

  if (sensor == nullptr) {
    normal_offset.reset();
  }
  if (normal_offset.has_value() && !albedo_offset.has_value()) {
    TF_WARN(
        "Denoising with shading normals ('sh_normal' or 'normal' AOV) "
        "requires the 'albedo' AOV; denoising color without guide AOVs.");
    normal_offset.reset();
  }

  if (!impl_) {
    impl_ = std::make_unique<Impl>();
  }
  try {
    return impl_->backend.Denoise(display_result, sensor, base_channels,
                                  albedo_offset, normal_offset, flow_offset,
                                  interactive);
  } catch (const std::exception& error) {
    impl_->backend.Reset();
    TF_RUNTIME_ERROR("Denoising failed: %s", error.what());
    return {};
  }
}

MI_VARIANT void Denoiser<Float, Spectrum>::Reset() {
  if (impl_) {
    impl_->backend.Reset();
  }
}

using mitsuba::Color;
using mitsuba::MuellerMatrix;
using mitsuba::Spectrum;

MI_INSTANTIATE_CLASS(Denoiser)

PXR_NAMESPACE_CLOSE_SCOPE
