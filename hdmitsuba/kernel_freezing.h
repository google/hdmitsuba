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

#if defined(MI_ENABLE_JIT)

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <typeinfo>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <drjit-core/jit.h>
#include <drjit/array_router.h>
#include <drjit/array_traits.h>
#include <drjit/array_traverse.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/util.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/imageblock.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/sensor.h>
#include <mitsuba/render/shape.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/pxr.h>

#include "hdmitsuba/debug_codes.h"

PXR_NAMESPACE_OPEN_SCOPE

struct JitInputs {
  std::vector<uint32_t> flat_indices;
  std::vector<uint8_t> layout;

  void AppendBytes(const void* data, size_t size) {
    const auto* bytes = static_cast<const uint8_t*>(data);
    layout.insert(layout.end(), bytes, bytes + size);
  }

  template <typename T>
  void Append(const T& value) {
    static_assert(std::is_trivially_copyable_v<T>);
    AppendBytes(&value, sizeof(T));
  }
};

// Gathers all JIT variables from the scene, sensor, and integrator.
template <typename Float, typename Spectrum>
JitInputs GatherAllJitInputs(mitsuba::Scene<Float, Spectrum>* scene,
                             mitsuba::Sensor<Float, Spectrum>* sensor,
                             mitsuba::Integrator<Float, Spectrum>* integrator) {
  namespace dr = drjit;
  JitInputs inputs;

  if constexpr (dr::is_jit_v<Float>) {
    enum class Tag : uint8_t {
      kNullObject,
      kObjectRef,
      kObject,
      kState,
      kEmptyLeaf,
      kLiteralLeaf,
      kSlotLeaf,
    };

    struct VarMeta {
      VarType type;
      size_t size;
      bool unaligned;
    };

    struct CollectPayload {
      JitInputs* inputs;
      absl::flat_hash_map<uint32_t, uint32_t> slot_of_index;
      absl::flat_hash_map<dr::TraversableBase*, uint32_t> visited_objects;
      std::vector<VarMeta> var_metas;
      bool any_scheduled = false;
      const dr::TraverseVisitor* visitor;
    };

    auto collect_cb = [](void* p, uint64_t index_combined, const char*,
                         const char*, const char*) -> uint64_t {
      auto* state = static_cast<CollectPayload*>(p);
      uint32_t index = static_cast<uint32_t>(index_combined);
      if (index == 0) {
        state->inputs->Append(Tag::kEmptyLeaf);
        return index_combined;
      }
      VarInfo info = ::jit_var_info(index);
      if (info.state == VarState::Literal ||
          info.state == VarState::Undefined) {
        state->inputs->Append(Tag::kLiteralLeaf);
        state->inputs->Append(info.type);
        state->inputs->Append(info.state);
        state->inputs->Append(info.size);
        state->inputs->Append(info.state == VarState::Literal ? info.literal
                                                              : uint64_t{0});
        return index_combined;
      }
      if (info.state != VarState::Evaluated) {
        ::jit_var_schedule(index);
        state->any_scheduled = true;
      }
      auto [it, inserted] = state->slot_of_index.try_emplace(
          index, static_cast<uint32_t>(state->inputs->flat_indices.size()));
      if (inserted) {
        state->inputs->flat_indices.push_back(index);
        state->var_metas.push_back({info.type, info.size, info.unaligned});
      }
      state->inputs->Append(Tag::kSlotLeaf);
      state->inputs->Append(it->second);
      return index_combined;
    };

    auto child_cb = [](void* p, dr::TraversableBase* obj, const char*) {
      auto* state = static_cast<CollectPayload*>(p);
      if (!obj) {
        state->inputs->Append(Tag::kNullObject);
        return;
      }
      // Mitsuba unregisters Instance shapes from the JIT registry and packs
      // their transforms into Scene::m_instance_transforms /
      // m_instance_kf_data; shape groups are traversed via
      // Scene::m_shapegroups.
      if (const auto* shape =
              dynamic_cast<const mitsuba::Shape<Float, Spectrum>*>(obj);
          shape && shape->is_instance()) {
        state->inputs->Append(Tag::kNullObject);
        return;
      }
      // Film::m_storage is transient output scratch wiped inside
      // integrator->render() via film->prepare(); skip it so stale scratch
      // buffers do not cause layout mismatches or redundant jit_eval() calls.
      if (dynamic_cast<const mitsuba::ImageBlock<Float, Spectrum>*>(obj) !=
          nullptr) {
        state->inputs->Append(Tag::kNullObject);
        return;
      }
      auto [it, inserted] = state->visited_objects.try_emplace(
          obj, static_cast<uint32_t>(state->visited_objects.size()));
      if (!inserted) {
        state->inputs->Append(Tag::kObjectRef);
        state->inputs->Append(it->second);
        return;
      }
      state->inputs->Append(Tag::kObject);
      state->inputs->Append(&typeid(*obj));
      obj->traverse_cb(p, *state->visitor);
    };

    auto state_cb = [](void* p, const void* value, size_t size, const char*) {
      auto* state = static_cast<CollectPayload*>(p);
      state->inputs->Append(Tag::kState);
      state->inputs->Append(size);
      state->inputs->AppendBytes(value, size);
    };

    dr::TraverseVisitor visitor{dr::TraverseRole::Freeze, collect_cb, child_cb,
                                state_cb};
    CollectPayload payload{&inputs, {}, {}, {}, false, &visitor};

    dr::traverse_fn(scene, &payload, visitor);
    dr::traverse_fn(sensor, &payload, visitor);
    dr::traverse_fn(integrator, &payload, visitor);
    if constexpr (mitsuba::is_spectral_v<Spectrum>) {
      using Float32 = dr::float32_array_t<Float>;
      auto tables = mitsuba::detail::get_color_space_tables<Float32>();
      dr::traverse_fn(tables.xyz, &payload, visitor);
      dr::traverse_fn(tables.srgb, &payload, visitor);
      dr::traverse_fn(tables.d65, &payload, visitor);
    }

    const char* variant_name = mitsuba::detail::variant<Float, Spectrum>::name;
    constexpr const char* domains[] = {"Scene",     "ReconstructionFilter",
                                       "Sensor",    "Film",
                                       "Emitter",   "Sampler",
                                       "Shape",     "Texture",
                                       "Volume",    "Medium",
                                       "BSDF",      "PhaseFunction",
                                       "Integrator"};

    std::vector<void*> registry_pointers;
    for (const auto& domain : domains) {
      uint32_t registry_bound = ::jit_registry_id_bound(variant_name, domain);
      inputs.Append(registry_bound);
      if (registry_bound == 0) continue;
      registry_pointers.assign(registry_bound, nullptr);
      ::jit_registry_get_pointers(variant_name, domain,
                                  registry_pointers.data());
      for (void* ptr : registry_pointers) {
        child_cb(&payload, static_cast<mitsuba::Object*>(ptr), "");
      }
    }

    // Force evaluation of all input JIT variables before recording or replay.
    ::jit_eval();
    if (payload.any_scheduled) {
      for (uint32_t idx : inputs.flat_indices) {
        VarInfo info = ::jit_var_info(idx);
        inputs.Append(info.type);
        inputs.Append(info.size);
        inputs.Append(info.unaligned);
      }
    } else {
      for (const VarMeta& meta : payload.var_metas) {
        inputs.Append(meta.type);
        inputs.Append(meta.size);
        inputs.Append(meta.unaligned);
      }
    }
  }

  return inputs;
}

// State manager for cached Dr.Jit frozen kernel recordings.
template <typename Float, typename Spectrum>
class FrozenRender {
 public:
  using TensorXf = drjit::Tensor<mitsuba::DynamicBuffer<Float>>;

  explicit FrozenRender(JitBackend backend) : backend_(backend) {}

  void Clear() {
    TF_DEBUG(HDMITSUBA_LIFECYCLE)
        .Msg("Clear(): destroying %zu cached recordings\n", recordings_.size());
    recordings_.clear();
    warmed_up_ = false;
  }

  TensorXf Render(mitsuba::Scene<Float, Spectrum>* scene,
                  mitsuba::Sensor<Float, Spectrum>* sensor,
                  mitsuba::Integrator<Float, Spectrum>* integrator,
                  uint32_t sample_index, uint32_t samples_to_render) {
    namespace dr = drjit;
    if constexpr (!dr::is_jit_v<Float>) {
      return integrator->render(scene, sensor, sample_index, samples_to_render,
                                true, true);
    } else {
      if (!warmed_up_) {
        TF_DEBUG(HDMITSUBA_LIFECYCLE)
            .Msg("FrozenRender: Warm-up pass (Frame 1)\n");
        TensorXf result = integrator->render(scene, sensor, sample_index,
                                             samples_to_render, true, true);
        dr::eval(result.array());
        dr::sync_thread();
        warmed_up_ = true;
        return result;
      }

      const auto* film = sensor->film();
      CacheKey key = {film->size().x(),        film->size().y(),
                      film->crop_offset().x(), film->crop_offset().y(),
                      film->crop_size().x(),   film->crop_size().y(),
                      samples_to_render};

      using UInt32 = dr::uint32_array_t<Float>;
      UInt32 seed_var = dr::opaque<UInt32>(sample_index);
      auto inputs = GatherAllJitInputs(scene, sensor, integrator);
      inputs.flat_indices.push_back(seed_var.index());

      auto it = std::find_if(recordings_.begin(), recordings_.end(),
                             [&](const CachedRecording& slot) {
                               return slot.key == key &&
                                      slot.recorded_layout == inputs.layout;
                             });
      if (it != recordings_.end()) {
        if (jit_freeze_dry_run(it->recording.get(),
                               inputs.flat_indices.data()) != 0) {
          std::rotate(recordings_.begin(), it, it + 1);
          TF_DEBUG(HDMITSUBA_LIFECYCLE)
              .Msg("FrozenRender: Replaying frozen kernel\n");
          uint32_t new_output = 0;
          jit_freeze_replay(recordings_.front().recording.get(),
                            inputs.flat_indices.data(), &new_output);
          return TensorXf(Float::steal(new_output),
                          recordings_.front().output_shape);
        }
        recordings_.erase(it);
      }

      TF_DEBUG(HDMITSUBA_LIFECYCLE).Msg("FrozenRender: Recording kernel\n");
      jit_freeze_start(backend_, inputs.flat_indices.data(),
                       inputs.flat_indices.size());
      struct FreezeAbortGuard {
        JitBackend backend;
        bool active = true;
        ~FreezeAbortGuard() {
          if (active) jit_freeze_abort(backend);
        }
      } guard{backend_};

      TensorXf result = integrator->render(scene, sensor, seed_var,
                                           samples_to_render, true, true);
      dr::eval(result.array());
      dr::sync_thread();
      uint32_t output_index = result.array().index();
      std::unique_ptr<Recording, Deleter> recorded(
          jit_freeze_stop(backend_, &output_index, 1));
      guard.active = false;

      if (recordings_.size() >= kMaxCachedRecordings) {
        recordings_.pop_back();
      }
      recordings_.insert(recordings_.begin(),
                         CachedRecording{std::move(recorded), result.shape(),
                                         key, std::move(inputs.layout)});
      return result;
    }
  }

 private:
  // TODO: Revisit caching multiple recordings once Dr.Jit recordings support
  // symbolic launch/allocation sizes (avoiding baked W*H*spp and W*H*C sizes)
  // and Mitsuba avoids baking host scalar film weights (`m_pixel_weight`) and
  // `spp_per_pass >= 4` coalescing branches into separate graphs.
  static constexpr size_t kMaxCachedRecordings = 16;

  using CacheKey = std::array<uint32_t, 7>;

  struct Deleter {
    void operator()(Recording* handle) const { jit_freeze_destroy(handle); }
  };

  struct CachedRecording {
    std::unique_ptr<Recording, Deleter> recording;
    drjit::vector<size_t> output_shape;
    CacheKey key;
    std::vector<uint8_t> recorded_layout;
  };

  JitBackend backend_;
  std::vector<CachedRecording> recordings_;
  bool warmed_up_ = false;
};

PXR_NAMESPACE_CLOSE_SCOPE

#else  // MI_ENABLE_JIT

#include <drjit/tensor.h>
#include <mitsuba/render/fwd.h>

PXR_NAMESPACE_OPEN_SCOPE

template <typename Float, typename Spectrum>
class FrozenRender {
 public:
  using TensorXf = drjit::Tensor<mitsuba::DynamicBuffer<Float>>;

  template <typename T>
  FrozenRender(T&&) {}
  ~FrozenRender() {}

  void Clear() {}

  TensorXf Render(mitsuba::Scene<Float, Spectrum>* scene,
                  mitsuba::Sensor<Float, Spectrum>* sensor,
                  mitsuba::Integrator<Float, Spectrum>* integrator,
                  uint32_t sample_index, uint32_t samples_to_render) {
    return integrator->render(scene, sensor, sample_index, samples_to_render,
                              true, true);
  }
};

PXR_NAMESPACE_CLOSE_SCOPE

#endif  // MI_ENABLE_JIT
