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
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <tuple>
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
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/imageblock.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/sensor.h>
#include <mitsuba/render/shape.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/pxr.h>

#ifdef PXR_PYTHON_SUPPORT_ENABLED
#include <pxr/base/tf/pyExceptionState.h>
#include <pxr/base/tf/pyLock.h>
#include <pxr/base/tf/pySafePython.h>
#include <pxr/base/tf/pyUtils.h>
#endif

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

#ifdef PXR_PYTHON_SUPPORT_ENABLED
namespace detail {

inline constexpr uint32_t kSkippedPythonObjectId =
    std::numeric_limits<uint32_t>::max();

struct PyRef {
  PyObject* ptr = nullptr;
  PyRef() = default;
  explicit PyRef(PyObject* object) : ptr(object) {}
  ~PyRef() { Py_XDECREF(ptr); }
  PyRef(const PyRef&) = delete;
  PyRef& operator=(const PyRef&) = delete;
  PyRef& operator=(PyRef&& other) noexcept {
    Py_XDECREF(std::exchange(ptr, std::exchange(other.ptr, nullptr)));
    return *this;
  }
};

[[noreturn]] inline void ThrowPythonError() {
  throw std::runtime_error(TfPyExceptionState::Fetch().GetExceptionString());
}

inline PyRef CheckPy(PyObject* object) {
  if (!object) {
    ThrowPythonError();
  }
  return PyRef(object);
}

// Mirrors nanobind's `inst_dict()` gate so plain C++ `mitsuba::Object` wrappers
// (which lack an instance dict) skip GIL acquisition, attribute lookup, and
// layout bytes entirely.
inline bool HasInstanceDict(PyObject* python_object) {
  PyTypeObject* type = Py_TYPE(python_object);
  bool has_dict = type->tp_dictoffset != 0;
#if PY_VERSION_HEX >= 0x030B0000 && PY_VERSION_HEX < 0x030C0000
  has_dict |= (type->tp_flags & Py_TPFLAGS_MANAGED_DICT) != 0;
#endif
  return has_dict;
}

inline PyRef ImportPythonAttr(const char* module_name, const char* attr_name) {
  PyRef module = CheckPy(PyImport_ImportModule(module_name));
  return CheckPy(PyObject_GetAttrString(module.ptr, attr_name));
}

template <typename CollectFn>
void CollectPythonDicts(
    const std::vector<std::pair<uint32_t, PyObject*>>& python_objects,
    const absl::flat_hash_map<PyObject*, uint32_t>& visited_cpp_py,
    uint8_t outer_tag, JitInputs* inputs, CollectFn collect_fn) {
  enum class PyTag : uint8_t {
    kEmptyDict,
    kSkippedObject,
    kCppObjectRef,
    kContainerRef,
    kTuple,
    kList,
    kDict,
    kLeaf,
  };
  absl::flat_hash_map<PyObject*, uint32_t> visited_containers;
  PyRef collect_indices;
  PyRef freeze_role;

  auto enter_container = [&](PyObject* value) {
    auto [it, inserted] = visited_containers.try_emplace(
        value, static_cast<uint32_t>(visited_containers.size()));
    if (!inserted) {
      inputs->Append(PyTag::kContainerRef);
      inputs->Append(it->second);
      return false;
    }
    return true;
  };

  auto visit = [&](auto&& self, PyObject* value) -> void {
    if (auto it = visited_cpp_py.find(value); it != visited_cpp_py.end()) {
      if (it->second == kSkippedPythonObjectId) {
        inputs->Append(PyTag::kSkippedObject);
      } else {
        inputs->Append(PyTag::kCppObjectRef);
        inputs->Append(it->second);
      }
      return;
    }
    if (value == Py_None || PyBool_Check(value) || PyLong_CheckExact(value) ||
        PyFloat_CheckExact(value) || PyUnicode_CheckExact(value) ||
        PyType_Check(value)) {
      return;
    }
    if (PyTuple_CheckExact(value)) {
      const Py_ssize_t count = PyTuple_GET_SIZE(value);
      inputs->Append(PyTag::kTuple);
      inputs->Append(static_cast<int64_t>(count));
      for (Py_ssize_t i = 0; i < count; ++i) {
        self(self, PyTuple_GET_ITEM(value, i));
      }
      return;
    }
    if (PyList_CheckExact(value)) {
      if (!enter_container(value)) {
        return;
      }
      const Py_ssize_t count = PyList_GET_SIZE(value);
      inputs->Append(PyTag::kList);
      inputs->Append(static_cast<int64_t>(count));
      for (Py_ssize_t i = 0; i < count; ++i) {
        self(self, PyList_GET_ITEM(value, i));
      }
      return;
    }
    if (PyDict_CheckExact(value)) {
      if (!enter_container(value)) {
        return;
      }
      PyRef values = CheckPy(PyDict_Values(value));
      const Py_ssize_t count = PyList_GET_SIZE(values.ptr);
      inputs->Append(PyTag::kDict);
      inputs->Append(static_cast<int64_t>(count));
      for (Py_ssize_t i = 0; i < count; ++i) {
        self(self, PyList_GET_ITEM(values.ptr, i));
      }
      return;
    }
    if (!collect_indices.ptr) {
      collect_indices = ImportPythonAttr("drjit.detail", "collect_indices");
      PyRef traverse_role = ImportPythonAttr("drjit.detail", "TraverseRole");
      freeze_role =
          CheckPy(PyObject_GetAttrString(traverse_role.ptr, "Freeze"));
    }
    // Uses Dr.Jit's internal `collect_indices` helper, which returns flat JIT
    // indices only (no Python scalar values, dict keys, tensor shapes, or
    // `DR_TRAVERSE_STATE` on `TraversableBase` instances reachable solely from
    // Python `__dict__`, such as `drjit::Texture` filter/wrap flags); mutating
    // such state in place requires `FrozenRender::Clear()`.
    PyRef indices = CheckPy(PyObject_CallFunctionObjArgs(
        collect_indices.ptr, value, freeze_role.ptr, nullptr));
    if (!PyList_Check(indices.ptr)) {
      throw std::runtime_error(
          "drjit.detail.collect_indices() did not return a list");
    }
    const Py_ssize_t count = PyList_GET_SIZE(indices.ptr);
    if (count == 0) {
      return;
    }
    inputs->Append(PyTag::kLeaf);
    inputs->Append(static_cast<int64_t>(count));
    for (Py_ssize_t i = 0; i < count; ++i) {
      const unsigned long long index =
          PyLong_AsUnsignedLongLong(PyList_GET_ITEM(indices.ptr, i));
      if (index == std::numeric_limits<unsigned long long>::max() &&
          PyErr_Occurred()) {
        ThrowPythonError();
      }
      collect_fn(static_cast<uint64_t>(index));
    }
  };

  for (auto [object_id, python_object] : python_objects) {
    inputs->Append(outer_tag);
    inputs->Append(object_id);
    inputs->Append(Py_TYPE(python_object));
    PyRef python_dict =
        CheckPy(PyObject_GetAttrString(python_object, "__dict__"));
    if (PyDict_CheckExact(python_dict.ptr) &&
        PyDict_Size(python_dict.ptr) > 0) {
      visit(visit, python_dict.ptr);
    } else {
      inputs->Append(PyTag::kEmptyDict);
    }
  }
}

}  // namespace detail
#endif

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
      kPythonDict,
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
#ifdef PXR_PYTHON_SUPPORT_ENABLED
      absl::flat_hash_map<PyObject*, uint32_t> visited_cpp_py;
      std::vector<std::pair<uint32_t, PyObject*>> python_objects;
#endif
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
      auto skip_object = [&]() {
#ifdef PXR_PYTHON_SUPPORT_ENABLED
        if (PyObject* python_object = obj->self_py()) {
          state->visited_cpp_py.emplace(python_object,
                                        detail::kSkippedPythonObjectId);
        }
#endif
        state->inputs->Append(Tag::kNullObject);
      };
      // Mitsuba unregisters Instance shapes from the JIT registry and packs
      // their transforms into Scene::m_instance_transforms /
      // m_instance_kf_data; shape groups are traversed via
      // Scene::m_shapegroups.
      if (const auto* shape =
              dynamic_cast<const mitsuba::Shape<Float, Spectrum>*>(obj);
          shape && shape->is_instance()) {
        skip_object();
        return;
      }
      // Film::m_storage is transient output scratch wiped inside
      // integrator->render() via film->prepare(); skip it so stale scratch
      // buffers do not cause layout mismatches or redundant jit_eval() calls.
      if (dynamic_cast<const mitsuba::ImageBlock<Float, Spectrum>*>(obj) !=
          nullptr) {
        skip_object();
        return;
      }
      auto [it, inserted] = state->visited_objects.try_emplace(
          obj, static_cast<uint32_t>(state->visited_objects.size()));
      if (!inserted) {
        state->inputs->Append(Tag::kObjectRef);
        state->inputs->Append(it->second);
        return;
      }
#ifdef PXR_PYTHON_SUPPORT_ENABLED
      if (PyObject* python_object = obj->self_py()) {
        state->visited_cpp_py.emplace(python_object, it->second);
        if (detail::HasInstanceDict(python_object)) {
          state->python_objects.emplace_back(it->second, python_object);
        }
      }
#endif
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
    for (const auto& emitter : scene->emitters()) {
      // `Emitter::m_emitter_tree_code` is a host scalar outside
      // `MI_TRAVERSE_CB`, read via `DRJIT_CALL_GETTER` in `EmitterTree`, so
      // frozen kernels bake it as a constant.
      inputs.Append(emitter->emitter_tree_code());
    }
    dr::traverse_fn(sensor, &payload, visitor);
    if (const auto* proj =
            dynamic_cast<const mitsuba::ProjectiveCamera<Float, Spectrum>*>(
                sensor)) {
      // `ProjectiveCamera` stores `m_near_clip`/`m_far_clip` as host scalars
      // outside `MI_TRAVERSE_CB`, so frozen kernels bake them as constants.
      inputs.Append(proj->near_clip());
      inputs.Append(proj->far_clip());
    }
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

#ifdef PXR_PYTHON_SUPPORT_ENABLED
    if (!payload.python_objects.empty() && TfPyIsInitialized()) {
      TfPyLock python_lock;
      // Python plugin trampolines share one C++ typeid and omit `__dict__`
      // from C++ `traverse_cb()`.
      detail::CollectPythonDicts(
          payload.python_objects, payload.visited_cpp_py,
          static_cast<uint8_t>(Tag::kPythonDict), &inputs,
          [&](uint64_t index) { collect_cb(&payload, index, "", "", ""); });
    }
#endif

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

  // Returns the developed image or, if `develop` is false, the contents of the
  // film (see `Film::storage()`).
  TensorXf Render(mitsuba::Scene<Float, Spectrum>* scene,
                  mitsuba::Sensor<Float, Spectrum>* sensor,
                  mitsuba::Integrator<Float, Spectrum>* integrator,
                  uint32_t sample_index, uint32_t samples_to_render,
                  bool develop) {
    namespace dr = drjit;
    if constexpr (!dr::is_jit_v<Float>) {
      return integrator->render(scene, sensor, sample_index, samples_to_render,
                                develop, true);
    } else {
      if (!warmed_up_) {
        TF_DEBUG(HDMITSUBA_LIFECYCLE)
            .Msg("FrozenRender: Warm-up pass (Frame 1)\n");
        TensorXf result = integrator->render(scene, sensor, sample_index,
                                             samples_to_render, develop, true);
        if (result.empty()) result = sensor->film()->storage();
        dr::eval(result.array());
        dr::sync_thread();
        warmed_up_ = true;
        return result;
      }

      const auto* film = sensor->film();
      CacheKey key{sensor,
                   integrator,
                   film->size().x(),
                   film->size().y(),
                   film->crop_offset().x(),
                   film->crop_offset().y(),
                   film->crop_size().x(),
                   film->crop_size().y(),
                   samples_to_render,
                   develop};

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
                                           samples_to_render, develop, true);
      if (result.empty()) result = film->storage();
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

  using CacheKey =
      std::tuple<const void*, const void*, uint32_t, uint32_t, uint32_t,
                 uint32_t, uint32_t, uint32_t, uint32_t, bool>;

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
                  uint32_t sample_index, uint32_t samples_to_render,
                  bool develop) {
    return integrator->render(scene, sensor, sample_index, samples_to_render,
                              develop, true);
  }
};

PXR_NAMESPACE_CLOSE_SCOPE

#endif  // MI_ENABLE_JIT
