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

#include "hdmitsuba/scene_manager.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/base/no_destructor.h>
#include <absl/container/btree_map.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/match.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <absl/strings/string_view.h>
#include <absl/synchronization/mutex.h>
#include <absl/types/span.h>
#include <drjit-core/jit.h>
#include <drjit/array_router.h>
#include <drjit/array_traits.h>
#include <drjit/array_traverse.h>
#include <mitsuba/core/bitmap.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/fresolver.h>
#include <mitsuba/core/fwd.h>
#include <mitsuba/core/logger.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/random.h>
#include <mitsuba/core/rfilter.h>
#include <mitsuba/core/thread.h>
#include <mitsuba/core/util.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/imageblock.h>
#include <mitsuba/render/integrator.h>
#include <mitsuba/render/mesh.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/sensor.h>
#include <pxr/base/gf/half.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/tf/type.h>
#include <pxr/base/trace/trace.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/aov.h>
#include <pxr/imaging/hd/camera.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/renderIndex.h>
#include <pxr/imaging/hd/renderPass.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#ifdef PXR_PYTHON_SUPPORT_ENABLED
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/pyInterpreter.h>
#include <pxr/base/tf/pyInvoke.h>
#include <pxr/base/tf/pyLock.h>
#include <pxr/base/tf/pyUtils.h>
#endif

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/denoiser.h"
#include "hdmitsuba/framebuffer.h"
#include "hdmitsuba/ies_emitter.h"
#include "hdmitsuba/kernel_freezing.h"
#include "hdmitsuba/mesh/displacement.h"
#include "hdmitsuba/mesh/geometry_processor.h"
#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/prim_translator.h"
#include "hdmitsuba/render_buffer.h"
#include "hdmitsuba/render_delegate.h"
#include "hdmitsuba/spec_types.h"
#include "hdmitsuba/texture_cache.h"
#include "hdmitsuba/traversal.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

using mitsuba::Bitmap;
using mitsuba::ClassName;
using mitsuba::Color;
using mitsuba::Error;
using mitsuba::Mesh;
using mitsuba::MuellerMatrix;
using mitsuba::Object;
using mitsuba::PluginManager;
using mitsuba::Properties;
using mitsuba::ref;
using mitsuba::Scene;
using mitsuba::Spectrum;
using mitsuba::Thread;
namespace dr = drjit;

namespace {

// Serializes Mitsuba/Dr.Jit runtime access across distinct SceneModel
// instances (e.g. a host viewport and a background material-preview or final
// render delegate). Dr.Jit's pointer registry (`jit_registry_*`) is
// process-global per (variant, domain): symbolic virtual calls (`ad_call`) and
// kernel freezing (`GatherAllJitInputs`) iterate raw non-owning pointers to all
// registered objects in the process, while Mitsuba's `JitObject` registers in
// its base constructor (before derived fields are initialized) and unregisters
// in its base destructor (after derived fields are destroyed). Even though
// Dr.Jit locks individual C API calls, concurrent SceneModels would otherwise
// trace into another scene's half-constructed, mutated, or destroyed objects.
absl::Mutex& MitsubaRuntimeMutex() {
  static absl::NoDestructor<absl::Mutex> kMutex;
  return *kMutex;
}

// Flushes thread-local queued JIT work (side effects and uncommitted Metal
// command buffers) onto the device's shared queue/stream without blocking the
// CPU, so another thread acquiring MitsubaRuntimeMutex() sees consistent state.
template <typename Float>
void FlushJit() {
  if constexpr (dr::is_jit_v<Float>) {
    jit_eval();
    jit_flush_thread();
  }
}

template <typename T>
std::optional<T> GetSetting(const VtDictionary& settings, const TfToken& key) {
  auto it = settings.find(key.GetString());
  if (it == settings.end() || it->second.IsEmpty()) {
    return std::nullopt;
  }
  if (it->second.IsHolding<T>()) {
    return it->second.UncheckedGet<T>();
  }
  if constexpr (std::is_same_v<T, std::string>) {
    if (it->second.IsHolding<TfToken>()) {
      return it->second.UncheckedGet<TfToken>().GetString();
    }
  } else if constexpr (std::is_integral_v<T>) {
    // Hosts such as Houdini Solaris send toggle settings as integer 0/1.
    if (std::optional<int64_t> parsed = ExtractInt64Value(it->second)) {
      return static_cast<T>(*parsed);
    }
  }
  TF_WARN("Type mismatch for render setting '%s': expected %s, got %s",
          key.GetText(), TfType::Find<T>().GetTypeName().c_str(),
          it->second.GetTypeName().c_str());
  return std::nullopt;
}

bool StripDeprecatedHideEmitters(PluginSpecNode* spec) {
  bool removed = spec->params.erase("hide_emitters") > 0;
  for (auto& [_, child] : spec->children) {
    removed = StripDeprecatedHideEmitters(&child) || removed;
  }
  return removed;
}

bool IsDepthIntegrator(std::string_view plugin_type) {
  return plugin_type == "path" || plugin_type == "volpath" ||
         plugin_type == "volpathmis" || plugin_type == "ptracer" ||
         plugin_type == "prb" || plugin_type == "prb_basic" ||
         plugin_type == "prbvolpath" || plugin_type == "prb_projective";
}

void ApplyDefaultInteractiveMaxDepth(PluginSpecNode* spec) {
  if (IsDepthIntegrator(spec->plugin_type) && !spec->HasProperty("max_depth")) {
    spec->params["max_depth"] = VtValue(kDefaultInteractiveMaxDepth);
  }
  if (spec->plugin_type == "aov" || spec->plugin_type == "moment") {
    for (auto& [_, child] : spec->children) {
      ApplyDefaultInteractiveMaxDepth(&child);
    }
  }
}

// Sync the Python-side Mitsuba variant so Python-defined plugins
// (e.g. volprim_rf_basic) get registered for the delegate's variant.
void SyncMitsubaPythonVariant(const std::string& variant) {
#ifdef PXR_PYTHON_SUPPORT_ENABLED
  if (!TfPyIsInitialized()) {
    return;
  }
  // Let Python find the Mitsuba modules that belong to the loaded Mitsuba
  // library (they are in its build directory), unless Mitsuba is already
  // imported.
  {
    TfPyLock lock;
    TfPyRunSimpleString(
        "import sys\n"
        "if 'mitsuba' not in sys.modules: sys.path.insert(0, " +
        TfPyRepr(
            (mitsuba::util::library_path().parent_path() / "python").string()) +
        ")");
  }
  TfErrorMark mark;
  if (!TfPyInvoke("mitsuba", "set_variant", variant)) {
    mark.Clear();
    TF_WARN(
        "Failed to set Mitsuba Python variant '%s'; Python-defined plugins "
        "(e.g. volprim_rf_basic) will be unavailable.",
        variant.c_str());
  }
#endif
}

constexpr std::string_view kProtoPrefix = "proto_";
constexpr std::string_view kProtoGroupPrefix = "proto_group_";
constexpr std::string_view kInstancePrefix = "instance_";

template <typename Float, typename Spectrum>
void SetTransform(mitsuba::Shape<Float, Spectrum>* instance,
                  const MotionTransform& transform) {
  TraversalCallback cb(/*recurse_objects=*/transform.IsAnimated());
  instance->traverse(&cb);
  PrimTranslator<Float, Spectrum>::SetTransformParameter(cb, transform);
  instance->parameters_changed({"to_world"});
}

struct ImplicitSurfacePart {
  const char* plugin;
  std::string id;
  ScalarAffineTransform4f to_world;
  bool flip_normals = false;
};

std::vector<ImplicitSurfacePart> GetImplicitSurfaceParts(
    const SdfPath& id, const ImplicitSurface& surface,
    const ScalarAffineTransform4f& to_world) {
  using Transform = ScalarAffineTransform4f;
  using Vector3f = mitsuba::Vector<float, 3>;
  const std::string& id_str = id.GetString();
  const float r = surface.radius, h = surface.height;
  if (surface.type == HdPrimTypeTokens->sphere) {
    return {{"sphere", id_str, to_world * Transform::scale(Vector3f(r))}};
  }
  // Mitsuba's `cylinder` spans z in [0, 1] and has no caps, whereas USD's is
  // centered and closed. Mitsuba's `disk` faces +z.
  const Transform top =
      to_world * Transform::translate(Vector3f(0.f, 0.f, 0.5f * h));
  const Transform bottom =
      to_world * Transform::translate(Vector3f(0.f, 0.f, -0.5f * h));
  const Transform cap_scale = Transform::scale(Vector3f(r, r, 1.f));
  return {
      {"cylinder", absl::StrCat(id_str, "#body"),
       bottom * Transform::scale(Vector3f(r, r, h))},
      {"disk", absl::StrCat(id_str, "#cap_top"), top * cap_scale},
      {"disk", absl::StrCat(id_str, "#cap_bottom"), bottom * cap_scale,
       /*flip_normals=*/true},
  };
}

std::optional<GfRect2i> ResolveCropWindow(
    const std::optional<GfRect2i>& hydra_crop_window, const FilmCrop& film_crop,
    unsigned int buffer_width, unsigned int buffer_height) {
  GfRect2i full_rect(GfVec2i(0, 0), static_cast<int>(buffer_width),
                     static_cast<int>(buffer_height));
  if (hydra_crop_window.has_value()) {
    GfRect2i clamped = hydra_crop_window->GetIntersection(full_rect);
    if (clamped != full_rect) {
      return clamped;
    }
  }
  if (film_crop.Empty() || buffer_width == 0 || buffer_height == 0) {
    return std::nullopt;
  }
  int64_t width = buffer_width;
  int64_t height = buffer_height;
  int offset_x = static_cast<int>(
      std::clamp<int64_t>(film_crop.offset_x.value_or(0), 0, width - 1));
  int offset_y = static_cast<int>(
      std::clamp<int64_t>(film_crop.offset_y.value_or(0), 0, height - 1));
  int crop_width = static_cast<int>(std::clamp<int64_t>(
      film_crop.width.value_or(width - offset_x), 1, width - offset_x));
  int crop_height = static_cast<int>(std::clamp<int64_t>(
      film_crop.height.value_or(height - offset_y), 1, height - offset_y));
  GfRect2i rect(GfVec2i(offset_x, offset_y), crop_width, crop_height);
  return rect != full_rect ? std::optional<GfRect2i>(rect) : std::nullopt;
}

CameraSpec FallbackCameraSpec(const CameraSpec& spec) {
  CameraSpec fallback_spec = spec;
  fallback_spec.sensor_spec = PluginSpecNode("perspective");
  return fallback_spec;
}

void StripNestedIds(PluginSpecNode* spec) {
  spec->id.clear();
  for (auto& [_, child] : spec->children) {
    StripNestedIds(&child);
  }
}

struct SharedShapeChildren {
  mitsuba::ref<mitsuba::Object> bsdf;
  mitsuba::ref<mitsuba::Object> interior;
  mitsuba::ref<mitsuba::Object> exterior;
};

SharedShapeChildren ExtractSharedShapeChildren(PluginSpecNode* shape_spec,
                                               std::string_view variant) {
  auto extract =
      [&](const std::string& key,
          mitsuba::ObjectType expected_type) -> mitsuba::ref<mitsuba::Object> {
    auto it = shape_spec->children.find(key);
    if (it == shape_spec->children.end() || it->second.plugin_type.empty()) {
      return nullptr;
    }
    mitsuba::ref<mitsuba::Object> object =
        BuildPluginObject(it->second, variant, expected_type);
    shape_spec->children.erase(it);
    return object;
  };
  return {
      .bsdf = extract("bsdf", mitsuba::ObjectType::BSDF),
      .interior = extract("interior", mitsuba::ObjectType::Medium),
      .exterior = extract("exterior", mitsuba::ObjectType::Medium),
  };
}

bool HasFlipNormals(const PluginSpecNode& shape_spec) {
  auto it = shape_spec.params.find("flip_normals");
  return it != shape_spec.params.end() &&
         it->second.GetWithDefault<bool>(false);
}

double ComputeSubMeshesArea(const std::vector<SubMeshOutput>& sub_meshes) {
  double area = 0.0;
  for (const auto& sub_mesh : sub_meshes) {
    const auto& points =
        sub_mesh.primvars.at(HdTokens->points).UncheckedGet<VtVec3fArray>();
    const VtIntArray& triangles = sub_mesh.triangles;
    for (size_t i = 0; i < triangles.size(); i += 3) {
      GfVec3d p0(points[triangles[i]]);
      area += 0.5 * GfCross(GfVec3d(points[triangles[i + 1]]) - p0,
                            GfVec3d(points[triangles[i + 2]]) - p0)
                        .GetLength();
    }
  }
  return area;
}

LightSpec NormalizeEmitter(LightSpec spec, double area) {
  if (spec.normalize && area > 0.0) spec.emission /= static_cast<float>(area);
  return spec;
}

}  // namespace

template <typename Float, typename Spectrum>
class SceneModel final : public SceneManager {
 public:
  MI_IMPORT_TYPES(BSDF, Emitter, Film, ImageBlock, Integrator, Mesh, Scene,
                  Sensor, Shape, Texture);
  using PrimTranslator = PrimTranslator<Float, Spectrum>;

  struct CommittedMesh {
    std::vector<std::pair<std::string, mitsuba::ref<Shape>>> meshes;
    mitsuba::ref<Shape> shapegroup = nullptr;
    std::vector<mitsuba::ref<Shape>> instances;
  };

  struct MeshCommitWork {
    MeshSpec* spec;
    // Backing storage of `spec` for motion-wrapped meshes, see
    // `ResolveMotionWrapped`.
    std::optional<MeshSpec> resolved_spec;
    std::vector<MaterialDisplacement> displacements;
    // Primvars read by the materials of the mesh.
    absl::flat_hash_set<std::string> requested_attributes;
  };

  static std::vector<SubMeshOutput> ProcessGeometry(
      const MeshCommitWork& work) {
    const MeshSpec& spec = *work.spec;
    return RunGeometryPipeline<Float, Spectrum>(
        spec.id, spec.geometry, spec.transform, work.displacements,
        work.requested_attributes);
  }

  SceneModel() {
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    if constexpr (dr::is_jit_v<Float>) {
      jit_init(1u << static_cast<uint32_t>(dr::backend_v<Float>));
    }

    default_bsdf_ = mitsuba::PluginManager::instance()
                        ->create_object<mitsuba::BSDF<Float, Spectrum>>(
                            Properties("diffuse"));
    Properties emitter_bsdf_props("diffuse");
    emitter_bsdf_props.set("reflectance", 0.0f);
    emitter_default_bsdf_ =
        PluginManager::instance()->create_object<BSDF>(emitter_bsdf_props);
    null_bsdf_ =
        PluginManager::instance()->create_object<BSDF>(Properties("null"));
  }

  ~SceneModel() override {
    // Hold MitsubaRuntimeMutex() across automatic member destruction;
    // `runtime_destruction_lock_` is declared first so it unlocks last.
    runtime_destruction_lock_.emplace(MitsubaRuntimeMutex());
    if constexpr (dr::is_jit_v<Float>) {
      constexpr JitBackend kBackend = dr::backend_v<Float>;
      if (jit_has_backend(kBackend)) {
        try {
          // Ensure a Dr.Jit thread state exists before member destruction so
          // `jit_free` does not drop shared allocations (e.g. host-copied LLVM
          // buffers or `MetalScene::isect_table`) on cross-thread teardown. On
          // Metal, also commit an empty command buffer so
          // `destruction_flush_`'s `jit_sync_thread()` drains both `free_next`
          // and `free_later` synchronously.
          if constexpr (dr::is_metal_v<Float>) {
            jit_enqueue_host_func(JitBackend::Metal, [](void*) {}, nullptr);
            jit_flush_thread();
          } else {
            (void)jit_scope(kBackend);
          }
        } catch (...) {
        }
      }
    }
  }

  static const VtValue& PrimvarValue(const VtValue& v) { return v; }
  static const VtValue& PrimvarValue(const PrimvarState& s) { return s.value; }

  template <typename Map>
  ref<BSDF> ResolveBsdf(const SdfPath& material_id, const Map& primvars,
                        bool is_emitter = false, bool has_medium = false) {
    auto bsdf_it = bsdfs_.find(material_id);
    if (bsdf_it != bsdfs_.end()) {
      return bsdf_it->second;
    }
    // Fallback to the mesh's display color of specified.
    auto color_it = primvars.find(HdTokens->displayColor);
    if (color_it != primvars.end() &&
        !PrimvarValue(color_it->second).IsEmpty()) {
      const VtValue& val = PrimvarValue(color_it->second);
      GfVec3f color(0.5f, 0.5f, 0.5f);
      if (val.IsHolding<VtVec3fArray>()) {
        const auto& colors = val.UncheckedGet<VtVec3fArray>();
        if (!colors.empty()) {
          color = colors[0];
        }
      } else if (val.IsHolding<GfVec3f>()) {
        color = val.UncheckedGet<GfVec3f>();
      }
      auto color_key = std::make_tuple(color[0], color[1], color[2]);

      {
        absl::MutexLock lock(color_bsdfs_mutex_);
        auto cached_it = color_bsdfs_.find(color_key);
        if (cached_it != color_bsdfs_.end()) {
          return cached_it->second;
        }
      }
      Properties props("diffuse");
      props.set("reflectance",
                mitsuba::Color<float, 3>(color[0], color[1], color[2]));
      auto bsdf = mitsuba::PluginManager::instance()
                      ->create_object<mitsuba::BSDF<Float, Spectrum>>(props);
      {
        absl::MutexLock lock(color_bsdfs_mutex_);
        auto [inserted_it, inserted] =
            color_bsdfs_.try_emplace(color_key, bsdf);
        return inserted_it->second;
      }
    }
    if (has_medium || interior_media_.contains(material_id)) {
      return null_bsdf_;
    }
    return is_emitter ? emitter_default_bsdf_ : default_bsdf_;
  }

  struct ResolvedShapeAttachments {
    ref<BSDF> fallback_bsdf;
    ShapeAttachments value;
  };

  template <typename Map>
  ResolvedShapeAttachments ResolveShapeAttachments(
      SharedShapeChildren& shared, const SdfPath& material_id,
      const Map& primvars, Object* emitter, Object* sensor,
      std::string_view visibility, const PluginSpecNode& shape_spec) {
    Object* interior = shared.interior ? shared.interior.get()
                                       : ResolveInteriorMedium(material_id);
    Object* exterior = shared.exterior.get();
    ref<BSDF> fallback_bsdf;
    Object* bsdf = shared.bsdf.get();
    if (!bsdf) {
      fallback_bsdf = ResolveBsdf(material_id, primvars, emitter != nullptr,
                                  interior != nullptr || exterior != nullptr);
      bsdf = fallback_bsdf.get();
    }
    return {
        .fallback_bsdf = std::move(fallback_bsdf),
        .value =
            {
                .bsdf = bsdf,
                .emitter = emitter,
                .sensor = sensor,
                .interior = interior,
                .exterior = exterior,
                .visibility = visibility,
                .shape_spec = &shape_spec,
            },
    };
  }

  // Returns the primvars that `material_id` reads as mesh attributes.
  const MeshAttributeRequests& ResolveMeshAttributes(
      const SdfPath& material_id) const {
    static const absl::NoDestructor<MeshAttributeRequests> kNone;
    auto it = mesh_attributes_.find(material_id);
    return it != mesh_attributes_.end() ? it->second : *kNone;
  }

  template <typename MapType, typename SpecType>
  static auto& UpsertSpec(MapType& map, SpecType&& spec) {
    auto it = map.find(spec.id);
    if (it == map.end()) {
      spec.needs_rebuild = true;
    } else {
      spec.FoldPendingFrom(it->second);
    }
    return map[spec.id] = std::forward<SpecType>(spec);
  }

  void SyncCamera(CameraSpec spec) override {
    TF_DEBUG(HDMITSUBA_SYNC).Msg("SyncCamera: %s\n", spec.id.GetText());
    absl::MutexLock lock(state_mutex_);
    auto prev_it = camera_specs_.find(spec.id);
    std::optional<SdfPath> prev_target = prev_it == camera_specs_.end()
                                             ? std::nullopt
                                             : prev_it->second.target_shape_id;
    const CameraSpec& stored = UpsertSpec(camera_specs_, std::move(spec));
    // Rebuild affected shapes if the surface sensor or its target changed.
    const std::optional<SdfPath>& target = stored.target_shape_id;
    if (prev_target != target || (target.has_value() && stored.needs_rebuild)) {
      if (prev_target.has_value()) {
        sensor_binding_dirty_.insert(*prev_target);
      }
      if (target.has_value()) {
        sensor_binding_dirty_.insert(*target);
      }
      shape_sensors_dirty_ = true;
    }
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void SyncMesh(MeshSpec spec) override {
    TRACE_FUNCTION();
    TF_DEBUG(HDMITSUBA_SYNC)
        .Msg("SyncMesh: %s (%zu materials, first: %s)\n", spec.id.GetText(),
             spec.geometry.material_ids.size(),
             spec.geometry.material_ids.empty()
                 ? "none"
                 : spec.geometry.material_ids[0].GetText());
    absl::MutexLock lock(state_mutex_);
    UpsertSpec(mesh_specs_, std::move(spec));
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void SyncCurves(CurveSpec spec) override {
    TF_DEBUG(HDMITSUBA_SYNC).Msg("SyncCurves: %s\n", spec.id.GetText());
    absl::MutexLock lock(state_mutex_);
    UpsertSpec(curve_specs_, std::move(spec));
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void SyncParticleField(ParticleFieldSpec spec) override {
    TF_DEBUG(HDMITSUBA_SYNC).Msg("SyncParticleField: %s\n", spec.id.GetText());
    absl::MutexLock lock(state_mutex_);
    UpsertSpec(particle_field_specs_, std::move(spec));
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void SyncLight(LightSpec spec) override {
    TF_DEBUG(HDMITSUBA_SYNC).Msg("SyncLight: %s\n", spec.id.GetText());
    absl::MutexLock lock(state_mutex_);
    UpsertSpec(light_specs_, std::move(spec));
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void SyncMaterial(MaterialSpec spec) override {
    TRACE_FUNCTION();
    TF_DEBUG(HDMITSUBA_SYNC).Msg("SyncMaterial: %s\n", spec.id.GetText());
    absl::MutexLock lock(state_mutex_);
    material_specs_[spec.id] = std::move(spec);
    texture_cache_.MarkDirty();
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void RemoveShape(const SdfPath& id) override {
    TF_DEBUG(HDMITSUBA_LIFECYCLE).Msg("RemoveShape: %s\n", id.GetText());
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock lock(state_mutex_);
    bool erased = mesh_specs_.erase(id) > 0 || curve_specs_.erase(id) > 0 ||
                  particle_field_specs_.erase(id) > 0;
    const bool was_excluded = excluded_rprims_.erase(id) > 0;
    if (EraseShapeObjects(id)) {
      erased = true;
    }
    if (!erased) {
      TF_RUNTIME_ERROR("Could not remove shape: %s", id.GetText());
    }
    if (!was_excluded) {
      scene_dirty_ = true;
      has_pending_commits_ = true;
      ResetAllPasses();
    }
  }

  void RemoveLight(const SdfPath& id) override {
    TF_DEBUG(HDMITSUBA_LIFECYCLE).Msg("RemoveLight: %s\n", id.GetText());
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock lock(state_mutex_);
    light_specs_.erase(id);
    shapes_.erase(id.GetAsString());
    emitters_.erase(id);
    scene_dirty_ = true;
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void RemoveMaterial(const SdfPath& id) override {
    TF_DEBUG(HDMITSUBA_LIFECYCLE).Msg("RemoveMaterial: %s\n", id.GetText());
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock lock(state_mutex_);
    material_specs_.erase(id);
    bsdfs_.erase(id);
    uint32_t dirty_flags = DirtyFlags::kMaterialUpdated;
    if (displacements_.erase(id) > 0) {
      dirty_flags |= DirtyFlags::kNeedsStructureRebuild;
    }
    if (material_emitters_.erase(id) > 0) {
      dirty_flags |= DirtyFlags::kNeedsStructureRebuild;
    }
    if (mesh_attributes_.erase(id) > 0) {
      dirty_flags |= DirtyFlags::kNeedsStructureRebuild;
    }
    if (interior_media_.erase(id) > 0) {
      dirty_flags |= DirtyFlags::kNeedsStructureRebuild;
    }
    material_dirty_flags_[id] |= dirty_flags;
    texture_cache_.MarkDirty();
    scene_dirty_ = true;
    has_pending_commits_ = true;
    ResetAllPasses();
  }

  void SetAovBindings(
      const HdRenderPass* render_pass,
      const HdRenderPassAovBindingVector& aov_bindings) override {
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    RenderPassState pass_state;
    pass_state.aov_requests.reserve(aov_bindings.size());
    std::vector<std::string_view> aov_strings;
    aov_strings.reserve(aov_bindings.size());
    absl::flat_hash_map<std::string_view, size_t> aov_indices;
    for (const auto& binding : aov_bindings) {
      auto* buf = static_cast<HdMitsubaRenderBuffer*>(binding.renderBuffer);
      if (buf == nullptr) {
        TF_WARN("AOV '%s' has no valid render buffer; ignoring.",
                binding.aovName.GetText());
        continue;
      }
      const MitsubaAovSpec* spec = FindMitsubaAovSpec(binding.aovName);
      if (spec == nullptr) {
        TF_WARN("Unsupported AOV '%s'; ignoring.", binding.aovName.GetText());
        buf->PrepareHostBuffer(/*zero_fill=*/true);
        buf->SetConverged(true);
        pass_state.unsupported_buffers.push_back(buf);
        continue;
      }
      if (spec->mitsuba_aov.empty()) {
        pass_state.color_buffers.push_back(buf);
      } else if (auto [it, inserted] = aov_indices.emplace(
                     spec->mitsuba_aov, pass_state.aov_requests.size());
                 inserted) {
        pass_state.aov_requests.push_back(
            {spec->mitsuba_aov,
             {buf},
             static_cast<int>(HdGetComponentCount(spec->format)),
             spec->channel_names});
        aov_strings.push_back(spec->mitsuba_aov);
      } else {
        pass_state.aov_requests[it->second].buffers.push_back(buf);
      }
    }
    pass_state.aov_integrator_keys = absl::StrJoin(aov_strings, ",");
    absl::MutexLock state_lock(state_mutex_);
    RenderPassState& existing = pass_aov_states_[render_pass];
    const bool reuse_aov_integrator =
        existing.aov_integrator_keys == pass_state.aov_integrator_keys &&
        existing.color_buffers.empty() == pass_state.color_buffers.empty();
    if (reuse_aov_integrator) {
      pass_state.aov_integrator = std::move(existing.aov_integrator);
      pass_state.warned_unsupported_aovs = existing.warned_unsupported_aovs;
    } else {
      denoiser_.Reset();
      if (existing.aov_integrator != nullptr && frozen_render_) {
        frozen_render_->Clear();
      }
    }
    existing = std::move(pass_state);
  }

  void RemoveRenderPass(const HdRenderPass* render_pass) override {
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock state_lock(state_mutex_);
    if (auto it = pass_aov_states_.find(render_pass);
        it != pass_aov_states_.end()) {
      const bool had_aov_integrator = it->second.aov_integrator != nullptr;
      pass_aov_states_.erase(it);
      if (had_aov_integrator && frozen_render_) {
        frozen_render_->Clear();
      }
      if (last_render_pass_ == render_pass) {
        last_render_pass_ = nullptr;
      }
    }
  }

  void Render(const HdRenderPass* render_pass, const HdCamera* camera,
              const std::optional<GfRect2i>& crop_window,
              const TfTokenVector& render_tags) override {
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock state_lock(state_mutex_);
    NewJitScope<Float>();
    auto pass_it = pass_aov_states_.find(render_pass);
    if (pass_it == pass_aov_states_.end() ||
        (pass_it->second.color_buffers.empty() &&
         pass_it->second.aov_requests.empty())) {
      TF_WARN("No color buffer or AOV requests for render pass.");
      return;
    }
    RenderPassState& pass_state = pass_it->second;
    const bool has_color = !pass_state.color_buffers.empty();

    // Get dimensions from the first buffer (assuming all match).
    HdMitsubaRenderBuffer* primary_buffer =
        has_color ? pass_state.color_buffers[0]
                  : pass_state.aov_requests[0].buffers[0];
    UpdateExcludedRprims(*render_pass->GetRenderIndex(), render_tags);
    if (scene_dirty_ || !scene_) {
      RebuildScene();
    }
    const unsigned int buffer_width = primary_buffer->GetWidth();
    const unsigned int buffer_height = primary_buffer->GetHeight();
    if (buffer_width == 0 || buffer_height == 0) {
      return;
    }

    if (scene_->sensors().empty()) {
      TF_RUNTIME_ERROR("No sensor specified for Mitsuba scene.");
      return;
    }

    // 2. Setup Scene and Integrator.
    Sensor* sensor = nullptr;
    if (camera == nullptr) {
      // If no camera is specified, use the first sensor in the scene.
      sensor = scene_->sensors()[0];
    } else {
      // Otherwise, find the sensor with id matching the camera id.
      std::string camera_id = camera->GetId().GetAsString();
      for (auto& s : scene_->sensors()) {
        if (s->id() == camera_id) {
          sensor = s.get();
          break;
        }
      }
      if (!sensor) {
        TF_RUNTIME_ERROR("Camera not found in scene: %s", camera_id.c_str());
        return;
      }
    }

    if (render_pass != last_render_pass_) {
      denoiser_.Reset();
      last_render_pass_ = render_pass;
    }
    const bool denoise_dirty = std::exchange(pass_state.denoise_dirty, false);

    if (sensor != pass_state.last_sensor) {
      pass_state.last_sensor = sensor;
      pass_state.last_full_size = ScalarPoint2u(0, 0);
      pass_state.reset_progressive = true;
      denoiser_.Reset();
    }

    SdfPath sensor_id = camera != nullptr ? camera->GetId()
                                          : SdfPath(std::string(sensor->id()));
    const CameraSpec* active_camera = fallback_sensors_.contains(sensor_id)
                                          ? nullptr
                                          : &camera_specs_.at(sensor_id);
    size_t previous_sample_count = EffectiveSampleCount(pass_state);
    auto sample_count_it = camera_sample_counts_.find(sensor_id);
    pass_state.active_camera_sample_count =
        sample_count_it != camera_sample_counts_.end()
            ? std::optional<size_t>(sample_count_it->second)
            : std::nullopt;
    if (EffectiveSampleCount(pass_state) != previous_sample_count) {
      pass_state.reset_progressive = true;
    }

    bool is_single_pixel_sensor = IsSinglePixelSensor(*sensor);
    const PluginSpecNode* film_spec = nullptr;
    if (active_camera != nullptr) {
      if (auto film_it = active_camera->sensor_spec.children.find("film");
          film_it != active_camera->sensor_spec.children.end()) {
        film_spec = &film_it->second;
      }
    }
    Film* film = sensor->film();
    ScalarPoint2u previous_size = film->size();
    // Single-pixel sensors (`radiancemeter`, `distant`) only support 1x1 films;
    // keep their native 1x1 size and tile the output pixel across larger
    // buffers.
    ScalarPoint2u target_size =
        is_single_pixel_sensor ? previous_size
                               : ScalarPoint2u(buffer_width, buffer_height);
    const bool full_size_changed =
        !is_single_pixel_sensor &&
        dr::any(pass_state.last_full_size != target_size);
    if (full_size_changed && film_spec != nullptr) {
      std::optional<int64_t> authored_width =
          film_spec->params.contains("width")
              ? ExtractInt64Value(film_spec->params.at("width"))
              : std::nullopt;
      std::optional<int64_t> authored_height =
          film_spec->params.contains("height")
              ? ExtractInt64Value(film_spec->params.at("height"))
              : std::nullopt;
      if ((authored_width.has_value() && *authored_width != buffer_width) ||
          (authored_height.has_value() && *authored_height != buffer_height)) {
        TF_WARN(
            "Camera '%s' authored mitsuba:sensor:film:width/height, which "
            "hdMitsuba overrides with the Hydra render buffer size (%ux%u).",
            sensor_id.GetText(), buffer_width, buffer_height);
      }
    }

    std::optional<GfRect2i> effective_crop_window =
        is_single_pixel_sensor
            ? std::nullopt
            : ResolveCropWindow(crop_window,
                                active_camera != nullptr
                                    ? active_camera->film_crop
                                    : FilmCrop{},
                                buffer_width, buffer_height);
    if (effective_crop_window.has_value() && effective_crop_window->IsEmpty()) {
      pass_state.last_full_size = target_size;
      pass_state.last_full_crop_offset = ScalarPoint2u(0, 0);
      pass_state.last_full_crop_size = ScalarVector2u(0, 0);
      pass_state.accum_buffer = TensorXf();
      pass_state.current_progressive_sample =
          static_cast<int>(EffectiveSampleCount(pass_state));
      pass_state.reset_progressive = false;
      denoiser_.Reset();
      for (HdMitsubaRenderBuffer* buf : pass_state.color_buffers) {
        buf->PrepareHostBuffer(/*zero_fill=*/true);
        buf->SetConverged(true);
      }
      for (const auto& req : pass_state.aov_requests) {
        for (HdMitsubaRenderBuffer* buf : req.buffers) {
          buf->PrepareHostBuffer(/*zero_fill=*/true);
          buf->SetConverged(true);
        }
      }
      for (HdMitsubaRenderBuffer* buf : pass_state.unsupported_buffers) {
        buf->SetConverged(true);
      }
      return;
    }

    ScalarPoint2u new_crop_offset(0, 0);
    ScalarVector2u new_crop_size = target_size;
    if (effective_crop_window.has_value()) {
      new_crop_offset = ScalarPoint2u(effective_crop_window->GetMinX(),
                                      effective_crop_window->GetMinY());
      new_crop_size = ScalarVector2u(effective_crop_window->GetWidth(),
                                     effective_crop_window->GetHeight());
    }
    if (full_size_changed ||
        dr::any(pass_state.last_full_crop_offset != new_crop_offset) ||
        dr::any(pass_state.last_full_crop_size != new_crop_size)) {
      pass_state.last_full_size = target_size;
      pass_state.last_full_crop_offset = new_crop_offset;
      pass_state.last_full_crop_size = new_crop_size;
      pass_state.reset_progressive = true;
      denoiser_.Reset();
    }

    const size_t target_sample_count = EffectiveSampleCount(pass_state);
    bool render_coarse = pass_state.reset_progressive &&
                         progressive_rendering_ &&
                         interactive_downsample_ > 1 &&
                         !is_single_pixel_sensor && target_sample_count > 0;
    if (render_coarse) {
      const uint32_t f = static_cast<uint32_t>(interactive_downsample_);
      auto scale = [f](uint32_t v) { return std::max<uint32_t>(1, v / f); };
      ScalarPoint2u c_size(scale(target_size.x()), scale(target_size.y()));
      ScalarPoint2u c_off(std::min(new_crop_offset.x() / f, c_size.x() - 1),
                          std::min(new_crop_offset.y() / f, c_size.y() - 1));
      ScalarVector2u c_crop(
          std::min(scale(new_crop_size.x()), c_size.x() - c_off.x()),
          std::min(scale(new_crop_size.y()), c_size.y() - c_off.y()));
      if (dr::any(c_crop < new_crop_size)) {
        target_size = c_size;
        new_crop_offset = c_off;
        new_crop_size = c_crop;
      } else {
        render_coarse = false;
      }
    }

    bool film_changed = false;
    // Only output alpha if a 4-channel color buffer requests it, since the
    // extra film channel can make accumulation significantly more expensive.
    // Skip on AOV-only passes and keep alpha enabled while any pass sharing
    // this sensor requests it so interleaved passes do not thrash the HDRFilm.
    if constexpr (!mitsuba::is_monochromatic_v<Spectrum>) {
      if (has_color) {
        auto has_4ch_color = [](const RenderPassState& s) {
          return std::any_of(s.color_buffers.begin(), s.color_buffers.end(),
                             [](const HdMitsubaRenderBuffer* buf) {
                               return HdGetComponentCount(buf->GetFormat()) ==
                                      4;
                             });
        };
        bool want_alpha =
            std::any_of(pass_aov_states_.begin(), pass_aov_states_.end(),
                        [&](const auto& entry) {
                          return entry.second.last_sensor == sensor &&
                                 has_4ch_color(entry.second);
                        });
        if (ref<Film> rebuilt_film = PrimTranslator::RebuildHdrFilmWithAlpha(
                *film, film_spec, want_alpha, target_size)) {
          sensor->set_film(rebuilt_film.get());
          film = sensor->film();
          for (auto& [_, state] : pass_aov_states_) {
            if (state.last_sensor == sensor) {
              state.reset_progressive = true;
            }
          }
          if (frozen_render_) frozen_render_->Clear();
          film_changed = true;
        }
      }
    }
    if (!is_single_pixel_sensor && dr::any(film->size() != target_size)) {
      film->set_size(target_size);
      film_changed = true;
    }
    bool x_fov_changed = false;
    if (!is_single_pixel_sensor && dr::any(previous_size != target_size) &&
        active_camera != nullptr) {
      x_fov_changed =
          PrimTranslator::UpdateSensorAspectRatio(sensor, *active_camera);
    }

    if (dr::any(film->crop_offset() != new_crop_offset) ||
        dr::any(film->crop_size() != new_crop_size)) {
      film->set_crop_window(new_crop_offset, new_crop_size);
      film_changed = true;
    }

    if (film_changed) {
      if (x_fov_changed) {
        sensor->parameters_changed({"film", "x_fov"});
      } else {
        sensor->parameters_changed({"film"});
      }
      denoiser_.Reset();
    }

    if (has_color && !integrator_) {
      TF_DEBUG(HDMITSUBA_LIFECYCLE)
          .Msg("Creating integrator, type: %s\n",
               integrator_spec_.plugin_type.c_str());
      integrator_ = BuildPluginObject<Integrator>(integrator_spec_);
      if (!integrator_) {
        TF_WARN(
            "Falling back to the default 'path' integrator after failing to "
            "create '%s'.",
            integrator_spec_.plugin_type.c_str());
        Properties fallback_props("path");
        if (progressive_rendering_) {
          fallback_props.set("max_depth", kDefaultInteractiveMaxDepth);
        }
        integrator_ = PluginManager::instance()->create_object<Integrator>(
            fallback_props);
      }
    }

    const bool use_aov_integrator =
        !pass_state.aov_requests.empty() &&
        (!has_color ||
         dynamic_cast<mitsuba::SamplingIntegrator<Float, Spectrum>*>(
             integrator_.get()) != nullptr);
    Integrator* render_integrator = integrator_.get();
    if (use_aov_integrator) {
      if (!pass_state.aov_integrator) {
        Properties aov_props("aov");
        aov_props.set("aovs", pass_state.aov_integrator_keys);
        if (has_color) {
          aov_props.set("integrator", integrator_.get());
        }
        pass_state.aov_integrator =
            PluginManager::instance()->create_object<Integrator>(aov_props);
      }
      render_integrator = pass_state.aov_integrator.get();
    }

    if (pass_state.reset_progressive || !progressive_rendering_) {
      pass_state.accum_buffer = TensorXf();
      pass_state.current_progressive_sample = 0;
      pass_state.reset_progressive = false;
    }

    int samples_to_render = static_cast<int>(target_sample_count);
    if (render_coarse) {
      samples_to_render = 1;
    } else if (progressive_rendering_) {
      int remaining = static_cast<int>(target_sample_count) -
                      pass_state.current_progressive_sample;
      samples_to_render =
          std::max(0, std::min(interactive_samples_per_pass_, remaining));
    }
    // Batch renders above `batch_samples_per_pass` accumulate multiple passes
    // like interactive ones, but render all of them within this call.
    const int pass_count = PassCount(target_sample_count);
    const bool split_batch = pass_count > 1;
    const bool multi_pass = progressive_rendering_ || split_batch;
    // Averaging passes that are normalized by their own filter weights is
    // biased for pixel filters other than `box`. Split renders instead sum up
    // the film contents, i.e., weighted samples followed by their weight, and
    // normalize them once like a single pass. Images of adjoint integrators are
    // linear in the samples and can be averaged.
    const bool develop =
        !split_batch ||
        dynamic_cast<mitsuba::AdjointIntegrator<Float, Spectrum>*>(
            render_integrator) != nullptr;
    // Custom integrators may return an image even if `develop` is false.
    auto is_film_contents = [&](const TensorXf& tensor) {
      return !develop &&
             tensor.shape()[2] > film->base_channels().size() +
                                     render_integrator->aov_names(film).size();
    };
    auto average_accum = [&]() {
      if (is_film_contents(pass_state.accum_buffer)) {
        film->prepare(render_integrator->aov_names(film));
        ref<ImageBlock> block =
            new ImageBlock(pass_state.accum_buffer, film->crop_offset());
        film->put_block(block.get());
        return film->develop();
      }
      return TensorXf(
          pass_state.accum_buffer.array() *
              dr::opaque<Float>(
                  1.0f /
                  static_cast<float>(pass_state.current_progressive_sample)),
          pass_state.accum_buffer.shape());
    };
    auto set_converged = [&](bool converged) {
      for (HdMitsubaRenderBuffer* buf : pass_state.color_buffers) {
        buf->SetConverged(converged);
      }
      for (const auto& req : pass_state.aov_requests) {
        for (HdMitsubaRenderBuffer* buf : req.buffers) {
          buf->SetConverged(converged);
        }
      }
      for (HdMitsubaRenderBuffer* buf : pass_state.unsupported_buffers) {
        buf->SetConverged(converged);
      }
    };
    TensorXf display_result;
    for (int pass = 0; pass < pass_count && samples_to_render > 0; ++pass) {
      if (split_batch) {
        // Split the samples evenly into passes that differ by at most one.
        samples_to_render =
            static_cast<int>((target_sample_count + pass) / pass_count);
      }
      // 3. Render a chunk of samples
      TensorXf result;
      uint32_t pass_seed =
          multi_pass ? mitsuba::sample_tea_32(
                           seed_, static_cast<uint32_t>(
                                      pass_state.current_progressive_sample))
                           .first
                     : seed_;
      if (frozen_render_) {
        result = frozen_render_->Render(
            scene_.get(), sensor, render_integrator, pass_seed,
            static_cast<uint32_t>(samples_to_render), develop);
      } else {
        result = render_integrator->render(
            scene_.get(), sensor, pass_seed,
            static_cast<uint32_t>(samples_to_render), develop, true);
        if (result.empty()) result = film->storage();
      }
      if (new_crop_size.x() != result.shape()[1] ||
          new_crop_size.y() != result.shape()[0]) {
        TF_RUNTIME_ERROR("Buffer size mismatch: %u x %u vs %zu x %zu",
                         new_crop_size.x(), new_crop_size.y(),
                         result.shape()[1], result.shape()[0]);
        return;
      }

      // 4. Accumulate and average
      if (multi_pass && !render_coarse) {
        pass_state.current_progressive_sample += samples_to_render;
        // integrator->render() returns the per-pass mean over samples_to_render
        // samples; weight by samples_to_render so passes of different sizes
        // (e.g. 7 spp at 2 spp/pass -> 2, 2, 2, 1) contribute equally per
        // sample. Film contents are already sums over the samples.
        auto weighted = [&]() {
          return result.array() *
                 dr::opaque<Float>(is_film_contents(result)
                                       ? 1.0f
                                       : static_cast<float>(samples_to_render));
        };
        if (pass_state.current_progressive_sample == samples_to_render ||
            pass_state.accum_buffer.empty()) {
          pass_state.accum_buffer = samples_to_render == 1
                                        ? result
                                        : TensorXf(weighted(), result.shape());
          display_result = std::move(result);
        } else {
          pass_state.accum_buffer.array() += weighted();
          display_result = average_accum();
        }
        if constexpr (dr::is_jit_v<Float>) {
          dr::schedule(pass_state.accum_buffer, display_result);
          dr::eval();
        }
      } else {
        display_result = std::move(result);
      }
    }
    if (display_result.empty()) {
      if (denoise_dirty && !pass_state.accum_buffer.empty() &&
          pass_state.current_progressive_sample > 0) {
        display_result = average_accum();
      } else {
        // Already converged, ensure buffers are marked as converged.
        set_converged(true);
        return;
      }
    }

    // 5. Copy the data to the output render buffers.
    size_t base_channels = sensor->film()->base_channels().size();
    std::vector<std::string> integrator_aov_names =
        has_color ? integrator_->aov_names(sensor->film())
                  : std::vector<std::string>{};
    size_t aov_start_channel = base_channels + integrator_aov_names.size();
    TensorXf denoised_rgb_tensor;
    if (!is_single_pixel_sensor && denoise_ && has_color &&
        base_channels >= 3) {
      const bool allow_temporal_flow =
          !progressive_rendering_ ||
          (target_sample_count <=
               static_cast<size_t>(interactive_samples_per_pass_) &&
           pass_state.current_progressive_sample <= samples_to_render);
      denoised_rgb_tensor = denoiser_.Denoise(
          display_result, sensor,
          use_aov_integrator ? absl::MakeConstSpan(pass_state.aov_requests)
                             : absl::Span<const AovRequest>{},
          base_channels, integrator_aov_names, allow_temporal_flow,
          /*interactive=*/progressive_rendering_);
    }
    const TensorXf* denoised_rgb =
        denoised_rgb_tensor.empty() ? nullptr : &denoised_rgb_tensor;
    size_t total_channels = display_result.shape()[2];
    if (is_single_pixel_sensor && (buffer_width != 1 || buffer_height != 1)) {
      display_result =
          TensorXf(dr::tile(display_result.array(),
                            static_cast<size_t>(buffer_width) * buffer_height),
                   {buffer_height, buffer_width, total_channels});
    }
    destinations_.clear();
    destinations_.reserve(pass_state.color_buffers.size() +
                          pass_state.aov_requests.size());

    for (HdMitsubaRenderBuffer* buf : pass_state.color_buffers) {
      destinations_.push_back({buf, 0, static_cast<int>(base_channels),
                               /*use_denoised_rgb=*/denoised_rgb != nullptr});
    }

    size_t current_offset = aov_start_channel;
    std::vector<std::string_view> unsupported_aovs;
    for (const auto& req : pass_state.aov_requests) {
      std::optional<size_t> offset;
      if (use_aov_integrator) {
        if (!TF_VERIFY(current_offset + req.channel_count <= total_channels,
                       "AOV %s - out of bounds (offset %zu + %zu > %zu)",
                       req.mitsuba_name.c_str(), current_offset,
                       static_cast<size_t>(req.channel_count),
                       total_channels)) {
          return;
        }
        offset = current_offset;
        current_offset += req.channel_count;
      } else {
        offset =
            FindContiguousAovOffset(integrator_aov_names, req.channel_names,
                                    base_channels, total_channels);
      }
      if (offset.has_value()) {
        for (HdMitsubaRenderBuffer* buf : req.buffers) {
          destinations_.push_back(
              {buf, static_cast<int>(*offset), req.channel_count});
        }
      } else {
        for (HdMitsubaRenderBuffer* buf : req.buffers) {
          buf->PrepareHostBuffer(/*zero_fill=*/true);
        }
        if (!pass_state.warned_unsupported_aovs) {
          unsupported_aovs.push_back(req.mitsuba_name);
        }
      }
    }
    if (!unsupported_aovs.empty()) {
      TF_WARN(
          "Integrator '%s' does not support Mitsuba's AOV wrapper; zeroing "
          "unsupported AOV(s): %s.",
          integrator_spec_.plugin_type.c_str(),
          absl::StrJoin(unsupported_aovs, ", ").c_str());
      pass_state.warned_unsupported_aovs = true;
    }
    PerformBatchedCopy<Float>(display_result, destinations_,
                              effective_crop_window, denoised_rgb);

    // 6. Set convergence status
    set_converged(!progressive_rendering_ ||
                  pass_state.current_progressive_sample >=
                      static_cast<int>(target_sample_count));
  }

  bool IsConverged(const HdRenderPass* render_pass) const override {
    if (!progressive_rendering_) {
      return true;
    }
    const RenderPassState* pass_state = FindPassState(render_pass);
    return pass_state != nullptr && !pass_state->denoise_dirty &&
           !pass_state->reset_progressive &&
           pass_state->current_progressive_sample >=
               static_cast<int>(EffectiveSampleCount(*pass_state));
  }

  int GetCurrentSampleCount() const override {
    if (!progressive_rendering_) {
      return GetTargetSampleCount();
    }
    const RenderPassState* pass_state = FindPassState(last_render_pass_);
    return pass_state ? pass_state->current_progressive_sample : 0;
  }

  int GetTargetSampleCount() const override {
    const RenderPassState* pass_state = FindPassState(last_render_pass_);
    return static_cast<int>(pass_state ? EffectiveSampleCount(*pass_state)
                                       : sample_count_);
  }

  void UpdateNamespacedSettings(
      const VtDictionary& namespaced_settings) override {
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock state_lock(state_mutex_);
    auto progressive = GetSetting<bool>(
        namespaced_settings, HdRenderSettingsTokens->enableInteractive);
    if (progressive.has_value()) {
      if (*progressive != progressive_rendering_) {
        progressive_rendering_ = *progressive;
        // A change in render mode requires rebuilding the sensors, since
        // this affects the used pixel filter type.
        MarkSensorsForRebuild();
        ResetAllPasses();
      }
    }
    interactive_samples_per_pass_ = std::max(
        1, GetSetting<int>(
               namespaced_settings,
               HdMitsubaRenderSettingsTokens->interactive_samples_per_pass)
               .value_or(1));
    interactive_downsample_ = std::max(
        1,
        GetSetting<int>(namespaced_settings,
                        HdMitsubaRenderSettingsTokens->interactive_downsample)
            .value_or(kDefaultInteractiveDownsample));
    const int new_batch_samples_per_pass = std::max(
        0,
        GetSetting<int>(namespaced_settings,
                        HdMitsubaRenderSettingsTokens->batch_samples_per_pass)
            .value_or(0));
    if (new_batch_samples_per_pass != batch_samples_per_pass_) {
      batch_samples_per_pass_ = new_batch_samples_per_pass;
      // The ray cones of multi-pass renders depend on the sample counts.
      if (!progressive_rendering_) MarkSensorsForRebuild();
    }
    PluginSpecNode integrator_spec = ParsePluginSpec(
        namespaced_settings, "mitsuba:integrator:", /*default_type=*/"path");
    const bool has_hide_emitters =
        StripDeprecatedHideEmitters(&integrator_spec);
    if (has_hide_emitters && !warned_hide_emitters_) {
      TF_WARN(
          "The 'mitsuba:integrator:hide_emitters' render setting is deprecated "
          "and ignored; set 'mitsuba:visibility' to \"secondary\" on the "
          "desired lights or shapes instead.");
    }
    warned_hide_emitters_ = has_hide_emitters;
    if (progressive_rendering_) {
      ApplyDefaultInteractiveMaxDepth(&integrator_spec);
    }
    if (integrator_spec != integrator_spec_) {
      integrator_spec_ = std::move(integrator_spec);
      integrator_ = nullptr;
      for (auto& [_, pass_state] : pass_aov_states_) {
        pass_state.aov_integrator = nullptr;
        pass_state.warned_unsupported_aovs = false;
        pass_state.reset_progressive = true;
      }
      if (frozen_render_) frozen_render_->Clear();
      denoiser_.Reset();
    }
    PluginSpecNode sampler_spec =
        ParsePluginSpec(namespaced_settings, "mitsuba:sampler:",
                        /*default_type=*/"independent");
    // sample_count is managed via sample_count_ and passed per-render pass,
    // so omit it from sampler_spec_ to avoid rebuilding sensors when only
    // the target sample count changes.
    sampler_spec.params.erase("sample_count");
    if (sampler_spec != sampler_spec_) {
      TF_DEBUG(HDMITSUBA_LIFECYCLE)
          .Msg("Updating sampler spec, type: %s (was: %s)\n",
               sampler_spec.plugin_type.c_str(),
               sampler_spec_.plugin_type.c_str());
      sampler_spec_ = std::move(sampler_spec);
      MarkSensorsForRebuild();
      ResetAllPasses();
    }
    const size_t clamped_samples = static_cast<size_t>(std::max<int64_t>(
        0,
        GetSetting<int64_t>(namespaced_settings,
                            HdMitsubaRenderSettingsTokens->sampler_sample_count)
            .value_or(static_cast<int64_t>(kDefaultSampleCount))));
    if (clamped_samples != sample_count_) {
      sample_count_ = clamped_samples;
      if (progressive_rendering_ || batch_samples_per_pass_ > 0) {
        MarkSensorsForRebuild();
      }
      ResetAllPasses();
    }
    const uint32_t new_seed = static_cast<uint32_t>(
        GetSetting<int64_t>(namespaced_settings,
                            HdMitsubaRenderSettingsTokens->seed)
            .value_or(0));
    if (new_seed != seed_) {
      seed_ = new_seed;
      ResetAllPasses();
    }
    auto enabled =
        GetSetting<bool>(namespaced_settings,
                         HdMitsubaRenderSettingsTokens->use_kernel_freezing);
    if (enabled.has_value()) {
      TF_DEBUG(HDMITSUBA_LIFECYCLE)
          .Msg("Kernel freezing setting: %d\n", *enabled);
      if constexpr (dr::is_jit_v<Float>) {
        if (*enabled) {
          if (!frozen_render_) {
            frozen_render_ = std::make_unique<FrozenRender<Float, Spectrum>>(
                dr::backend_v<Float>);
          }
        } else {
          frozen_render_.reset();  // Immediately destroys it and frees all JIT
                                   // GPU memory!
        }
      }
    }
    const bool new_denoise =
        GetSetting<bool>(namespaced_settings,
                         HdMitsubaRenderSettingsTokens->denoise)
            .value_or(false);
    if (new_denoise != denoise_) {
      denoise_ = new_denoise;
      for (auto& [_, pass_state] : pass_aov_states_) {
        pass_state.denoise_dirty = true;
      }
      denoiser_.Reset();
      // Batch sensors switch to the box filter while denoising.
      if (!progressive_rendering_) {
        MarkSensorsForRebuild();
      }
    }
  }

  enum DirtyFlags : uint32_t {
    kClean = 0,
    kNeedsStructureRebuild = 1 << 0,
    kMaterialUpdated = 1 << 1
  };

  uint32_t UpdateMaterialStructure(const SdfPath& id,
                                   TranslatedMaterial& trans) {
    uint32_t dirty_flags = 0;
    auto update = [&](auto& map, auto* val) {
      if (val) {
        auto it = map.find(id);
        if (it == map.end() || it->second != *val) {
          map[id] = std::move(*val);
          dirty_flags |= DirtyFlags::kNeedsStructureRebuild;
        }
      } else if (map.erase(id) > 0) {
        dirty_flags |= DirtyFlags::kNeedsStructureRebuild;
      }
    };
    update(displacements_,
           trans.displacement.texture ? &trans.displacement : nullptr);
    update(material_emitters_,
           trans.shape_emitter_props ? &*trans.shape_emitter_props : nullptr);
    update(mesh_attributes_,
           !trans.mesh_attributes.empty() ? &trans.mesh_attributes : nullptr);
    update(interior_media_,
           trans.interior_medium ? &trans.interior_medium : nullptr);
    return dirty_flags;
  }

  template <typename MapType>
  auto GetPendingSpecs(MapType& specs_map) {
    using SpecType = typename MapType::mapped_type;
    std::vector<SpecType*> pending_specs;
    pending_specs.reserve(specs_map.size());
    auto apply_material_dirty = [&](const SdfPath& mat_id, BaseSpec& s,
                                    bool& bsdf_updated) {
      if (auto it = material_dirty_flags_.find(mat_id);
          it != material_dirty_flags_.end()) {
        if (it->second & DirtyFlags::kNeedsStructureRebuild) {
          s.needs_rebuild = true;
        }
        if (it->second & DirtyFlags::kMaterialUpdated) {
          bsdf_updated = true;
        }
      }
    };
    for (auto& [id, spec] : specs_map) {
      if constexpr (std::is_same_v<SpecType, MeshSpec> ||
                    std::is_same_v<SpecType, CurveSpec> ||
                    std::is_same_v<SpecType, ParticleFieldSpec>) {
        if (excluded_rprims_.contains(id)) continue;
      }
      bool needs_bsdf_update = false;
      if constexpr (std::is_same_v<SpecType, MeshSpec>) {
        for (const auto& mat_id : spec.geometry.material_ids) {
          apply_material_dirty(mat_id, spec, needs_bsdf_update);
        }
      } else if constexpr (std::is_same_v<SpecType, CurveSpec>) {
        apply_material_dirty(spec.material_id, spec, needs_bsdf_update);
      }
      if constexpr (std::is_same_v<SpecType, MeshSpec> ||
                    std::is_same_v<SpecType, CurveSpec>) {
        if (sensor_binding_dirty_.contains(spec.id)) {
          spec.needs_rebuild = true;
        }
      }
      bool has_in_place_update = false;
      if constexpr (std::is_same_v<SpecType, ParticleFieldSpec>) {
        has_in_place_update = spec.geometry_dirty || spec.AttributesDirty();
      }
      if (spec.needs_rebuild || spec.dirty_bits != 0 || needs_bsdf_update ||
          has_in_place_update) {
        pending_specs.push_back(&spec);
      }
    }
    return pending_specs;
  }

  struct CommitStatus {
    bool rebuild = false;
    bool updated = false;

    CommitStatus& operator|=(const CommitStatus& other) {
      rebuild |= other.rebuild;
      updated |= other.updated;
      return *this;
    }
  };

  template <typename MapType, typename ValueType, typename WorkFn,
            typename MergeFn>
  CommitStatus ParallelCommit(MapType& specs_map, WorkFn&& work_fn,
                              MergeFn&& merge_fn) {
    auto pending_specs = GetPendingSpecs(specs_map);
    if (pending_specs.empty()) return {};

    std::vector<ValueType> results(pending_specs.size());
    JitParallelFor<Float>(pending_specs.size(), [&](size_t i) {
      work_fn(pending_specs[i], results[i]);
    });

    bool rebuild = false;
    for (size_t i = 0; i < pending_specs.size(); ++i) {
      if (pending_specs[i]->needs_rebuild) {
        rebuild |= merge_fn(pending_specs[i], results[i]);
      }
      pending_specs[i]->MarkClean();
    }
    return {rebuild, /*updated=*/true};
  }

  void CommitMaterials() {
    auto pending_specs = GetPendingSpecs(material_specs_);
    if (pending_specs.empty()) return;

    // Discover and pre-load all textures in parallel for reuse, keeping any
    // lowered MaterialX networks for the build pass below.
    absl::flat_hash_map<SdfPath, LoweredMaterialX, SdfPath::Hash> lowered_mtlx;
    absl::flat_hash_set<TextureKey> keys;
    for (const MaterialSpec* spec : pending_specs) {
      if (auto lowered = DiscoverTextures(spec->id, spec->network2, keys)) {
        lowered_mtlx.emplace(spec->id, std::move(*lowered));
      }
    }
    texture_cache_.Preload(keys);

    ParallelCommit<decltype(material_specs_), TranslatedMaterial>(
        material_specs_,
        [&](MaterialSpec* spec, TranslatedMaterial& res) {
          auto it = lowered_mtlx.find(spec->id);
          res = PrimTranslator::BuildMaterial(
              *spec, texture_cache_,
              it != lowered_mtlx.end() ? &it->second : nullptr);
        },
        [&](MaterialSpec* spec, TranslatedMaterial& trans) {
          if (auto* bsdf = dynamic_cast<BSDF*>(trans.bsdf.get())) {
            bsdfs_[spec->id] = bsdf;
          } else {
            bsdfs_.erase(spec->id);
          }
          material_dirty_flags_[spec->id] |=
              UpdateMaterialStructure(spec->id, trans) |
              DirtyFlags::kMaterialUpdated;
          return false;
        });
  }

  void RebuildShapeSensorMap() {
    shape_sensors_.clear();
    for (const auto& [camera_id, spec] : camera_specs_) {
      if (!spec.target_shape_id.has_value()) {
        continue;
      }
      if (!shape_sensors_.try_emplace(*spec.target_shape_id, camera_id)
               .second) {
        TF_WARN(
            "Shape %s is already measured by another sensor; ignoring sensor "
            "%s.",
            spec.target_shape_id->GetText(), camera_id.GetText());
      }
    }
  }

  typename PrimTranslator::TranslatedSensor BuildSensor(
      const CameraSpec& spec) const {
    // Denoisers require the uncorrelated pixel noise of the box filter, and
    // progressive multi-pass accumulation requires `independent` so structured
    // samplers (`stratified`, `multijitter`, `orthogonal`) do not collapse
    // per-pass small sample counts into biased grids.
    static const absl::NoDestructor<PluginSpecNode> kIndependentSampler(
        "independent");
    auto build = [&](const CameraSpec& camera_spec) {
      return PrimTranslator::BuildSensor(
          camera_spec, /*use_box_filter=*/progressive_rendering_ || denoise_,
          progressive_rendering_ ? *kIndependentSampler : sampler_spec_,
          /*force_independent_sampler=*/progressive_rendering_);
    };
    auto result = build(spec);
    if (!result.sensor || !result.sensor->jitter()) return result;
    const size_t sample_count = result.has_camera_sampler
                                    ? result.sensor->sampler()->sample_count()
                                    : sample_count_;
    // With N jittered samples per pixel, Mitsuba filters textures for 1/sqrt(N)
    // of the extent of a pixel, where N only counts the samples of one pass.
    // Shrink the ray cones to account for all passes. Interactive passes can
    // change their size without rebuilding the sensor, so assume one sample.
    const int pass_count = progressive_rendering_
                               ? static_cast<int>(sample_count)
                               : PassCount(sample_count);
    if (pass_count <= 1) return result;
    CameraSpec split_spec = spec;
    split_spec.sensor_spec.params["cone_scale"] =
        VtValue(result.sensor->cone_scale() / std::sqrt(pass_count));
    return build(split_spec);
  }

  struct BuiltCamera {
    typename PrimTranslator::TranslatedSensor translated;
    bool is_fallback = false;
  };

  BuiltCamera CommitCameraWork(CameraSpec* spec) {
    // Surface sensors are built together with their target shape.
    if (spec->target_shape_id.has_value()) {
      return {};
    }
    if (spec->sensor_spec.plugin_type == "irradiancemeter") {
      if (spec->needs_rebuild) {
        TF_WARN(
            "Camera %s has mitsuba:sensor:type = 'irradiancemeter' "
            "without mitsuba:sensor:shape; skipping.",
            spec->id.GetText());
      }
      return {};
    }
    if (!spec->needs_rebuild) {
      if (auto it = sensors_.find(spec->id); it != sensors_.end()) {
        bool updated =
            fallback_sensors_.contains(spec->id)
                ? PrimTranslator::UpdateSensorInPlace(it->second.get(),
                                                      FallbackCameraSpec(*spec))
                : PrimTranslator::UpdateSensorInPlace(it->second.get(), *spec);
        if (updated) {
          return {};
        }
      }
      spec->needs_rebuild = true;
    }
    BuiltCamera result;
    result.translated = BuildSensor(*spec);
    if (!result.translated.sensor &&
        spec->sensor_spec != PluginSpecNode("perspective")) {
      TF_WARN(
          "Falling back to the default 'perspective' sensor for camera '%s'.",
          spec->id.GetText());
      result.translated = BuildSensor(FallbackCameraSpec(*spec));
      result.is_fallback = result.translated.sensor != nullptr;
    }
    return result;
  }

  void RecordCameraSampleCount(
      const SdfPath& camera_id,
      const typename PrimTranslator::TranslatedSensor& translated) {
    if (translated.sensor && translated.has_camera_sampler) {
      camera_sample_counts_[camera_id] =
          translated.sensor->sampler()->sample_count();
    } else {
      camera_sample_counts_.erase(camera_id);
    }
  }

  bool CommitCameras() {
    bool rebuild = ParallelCommit<decltype(camera_specs_), BuiltCamera>(
                       camera_specs_,
                       [&](CameraSpec* spec, BuiltCamera& res) {
                         res = CommitCameraWork(spec);
                       },
                       [&](CameraSpec* spec, BuiltCamera& res) {
                         RecordCameraSampleCount(spec->id, res.translated);
                         if (!res.translated.sensor) {
                           fallback_sensors_.erase(spec->id);
                           return sensors_.erase(spec->id) > 0;
                         }
                         sensors_[spec->id] = std::move(res.translated.sensor);
                         if (res.is_fallback) {
                           fallback_sensors_.insert(spec->id);
                         } else {
                           fallback_sensors_.erase(spec->id);
                         }
                         return true;
                       })
                       .rebuild;
    if (shape_sensors_dirty_) {
      RebuildShapeSensorMap();
      shape_sensors_dirty_ = false;
    }
    return rebuild;
  }

  mitsuba::ref<Sensor> ResolveShapeSensor(const SdfPath& shape_id) {
    auto sens_it = shape_sensors_.find(shape_id);
    if (sens_it == shape_sensors_.end()) {
      return nullptr;
    }
    const SdfPath& camera_id = sens_it->second;
    auto built = BuildSensor(camera_specs_.at(camera_id));
    {
      absl::MutexLock lock(camera_sampler_mutex_);
      RecordCameraSampleCount(camera_id, built);
    }
    return std::move(built.sensor);
  }

  struct EmitterSensorPair {
    mitsuba::ref<Object> mesh_emitter = nullptr;
    mitsuba::ref<Sensor> mesh_sensor = nullptr;
  };

  // `surface_area` is the world-space area of a mesh light, which its
  // `inputs:normalize` divides the emission by.
  template <typename SpecType>
  EmitterSensorPair ResolveEmitterAndSensor(const SpecType& spec,
                                            const SdfPath& material_id,
                                            bool attach_sensor = true,
                                            bool strip_emitter_ids = false,
                                            double surface_area = 0.0) {
    PluginSpecNode stripped_emitter;
    const PluginSpecNode* emitter_override = &spec.mitsuba_emitter_spec;
    if (strip_emitter_ids && !spec.mitsuba_emitter_spec.Empty()) {
      stripped_emitter = spec.mitsuba_emitter_spec;
      StripNestedIds(&stripped_emitter);
      emitter_override = &stripped_emitter;
    }
    EmitterSensorPair pair;
    try {
      if constexpr (std::is_same_v<SpecType, MeshSpec>) {
        if (spec.emitter_spec.has_value()) {
          pair.mesh_emitter = PrimTranslator::CreateAreaEmitter(
              NormalizeEmitter(*spec.emitter_spec, surface_area),
              *emitter_override);
        }
      }
      if (!pair.mesh_emitter) {
        if (auto emitter_it = material_emitters_.find(material_id);
            emitter_it != material_emitters_.end()) {
          bool double_sided = false;
          if constexpr (std::is_same_v<SpecType, MeshSpec>) {
            double_sided = spec.double_sided;
          }
          pair.mesh_emitter = CreateMaterialEmitter(
              emitter_it->second, double_sided, Emitter::Variant,
              *emitter_override, spec.id);
        } else if (!emitter_override->plugin_type.empty()) {
          pair.mesh_emitter = BuildPluginObject(
              *emitter_override, Emitter::Variant, Emitter::Type);
        }
      }
    } catch (const std::exception& e) {
      TF_WARN("Failed to create emitter for '%s': %s", spec.id.GetText(),
              e.what());
    }
    // A Mitsuba sensor can only be attached to one shape, so like the area
    // emitter above, every (re)built mesh gets a fresh one.
    if (attach_sensor) {
      pair.mesh_sensor = ResolveShapeSensor(spec.id);
    }
    return pair;
  }

  static constexpr HdDirtyBits kMeshGeometryDirty =
      HdChangeTracker::DirtyPoints | HdChangeTracker::DirtyTransform |
      HdChangeTracker::DirtyNormals | HdChangeTracker::DirtyPrimvar |
      HdChangeTracker::DirtyTopology;

  template <typename Map>
  void UpdateShapeEmitterAndBsdfInPlace(Shape* shape, const MeshSpec& spec,
                                        const SdfPath& material_id,
                                        const Map& primvars, bool is_prototype,
                                        double surface_area = 0.0) {
    if (!is_prototype && spec.dirty_bits != 0 && shape->is_emitter() &&
        spec.emitter_spec.has_value()) {
      if (spec.mitsuba_emitter_spec.Empty()) {
        // Update emissive mesh radiance (and IES light frame) in-place.
        PrimTranslator::UpdateAreaEmitterInPlace(
            shape->emitter(),
            NormalizeEmitter(*spec.emitter_spec, surface_area));
      } else if (spec.emitter_spec->shaping.IsActive()) {
        LightSpec frame_only = *spec.emitter_spec;
        frame_only.emission_dirty = false;
        PrimTranslator::UpdateAreaEmitterInPlace(shape->emitter(), frame_only);
      }
    }
    if (!spec.shape_spec.HasChildPlugin("bsdf")) {
      shape->set_bsdf(ResolveBsdf(material_id, primvars, shape->is_emitter(),
                                  shape->is_medium_transition())
                          .get());
    }
  }

  void UpdateSubMeshesInPlace(const MeshSpec& spec,
                              const std::vector<SubMeshOutput>& sub_meshes,
                              std::string_view key_prefix) {
    const double surface_area = key_prefix.empty() && spec.emitter_spec
                                    ? ComputeSubMeshesArea(sub_meshes)
                                    : 0.0;
    for (const auto& sub_mesh : sub_meshes) {
      std::string key = absl::StrCat(key_prefix, sub_mesh.id);
      auto it = shapes_.find(key);
      if (!TF_VERIFY(it != shapes_.end(), "Sub-mesh not found: %s",
                     key.c_str())) {
        continue;
      }
      UpdateShapeEmitterAndBsdfInPlace(it->second.get(), spec,
                                       sub_mesh.material_id, sub_mesh.primvars,
                                       !key_prefix.empty(), surface_area);
      PrimTranslator::UpdateMeshInPlace(
          it->second.get(), sub_mesh.triangles, sub_mesh.primvars,
          ResolveMeshAttributes(sub_mesh.material_id), spec.dirty_bits);
    }
  }

  void UpdateSubMeshesMetadataOnly(const MeshSpec& spec,
                                   std::string_view key_prefix) {
    // Empty meshes (e.g. all faces marked as holes) and empty material subsets
    // were not emitted by SplitAndCompactMeshes, so their keys are missing.
    const std::vector<SdfPath>& material_ids = spec.geometry.material_ids;
    std::vector<std::pair<Shape*, SdfPath>> sub_meshes;
    auto add_sub_mesh = [&](const std::string& key,
                            const SdfPath& material_id) {
      if (auto it = shapes_.find(key); it != shapes_.end()) {
        sub_meshes.emplace_back(it->second.get(), material_id);
      }
    };
    if (material_ids.size() <= 1) {
      add_sub_mesh(absl::StrCat(key_prefix, spec.id.GetAsString()),
                   material_ids.empty() ? SdfPath() : material_ids[0]);
    } else {
      for (size_t i = 0; i < material_ids.size(); ++i) {
        add_sub_mesh(absl::StrCat(key_prefix, GeometryProcessor::MakeSubMeshId(
                                                  spec.id, material_ids[i], i)),
                     material_ids[i]);
      }
    }

    // The geometry is unchanged, so take the world-space area from the shapes,
    // which Mitsuba caches for emitter sampling.
    double surface_area = 0.0;
    if (key_prefix.empty() && spec.emitter_spec &&
        spec.emitter_spec->normalize) {
      for (const auto& [shape, material_id] : sub_meshes) {
        surface_area += dr::slice(shape->surface_area());
      }
    }
    for (const auto& [shape, material_id] : sub_meshes) {
      UpdateShapeEmitterAndBsdfInPlace(shape, spec, material_id,
                                       spec.geometry.primvars,
                                       !key_prefix.empty(), surface_area);
    }
  }

  Object* ResolveInteriorMedium(const SdfPath& material_id) {
    auto it = interior_media_.find(material_id);
    return it != interior_media_.end() ? it->second.get() : nullptr;
  }

  // Builds the native shapes of the implicit surface of `spec` into
  // `res.meshes`, or updates the existing ones in place. Instance prototypes
  // are identified by a non-empty `key_prefix` and carry no emitter or sensor.
  void CommitImplicitSurfaceWork(MeshSpec& spec, std::string_view key_prefix,
                                 CommittedMesh& res) {
    const ImplicitSurface& surface = *spec.implicit_surface;
    const ScalarAffineTransform4f to_world =
        UsdToMitsubaTransform(spec.transform);
    const SdfPath& material_id = spec.geometry.material_ids[0];
    const bool is_prototype = !key_prefix.empty();
    const bool geometry_dirty = (spec.dirty_bits & kMeshGeometryDirty) != 0;
    const std::vector<ImplicitSurfacePart> parts =
        GetImplicitSurfaceParts(spec.id, surface, to_world);
    if (geometry_dirty && !is_prototype &&
        HasDirectionalAreaEmitterSpec(spec.mitsuba_emitter_spec)) {
      spec.needs_rebuild = true;
    }
    if (!spec.needs_rebuild) {
      for (const ImplicitSurfacePart& part : parts) {
        std::string key = absl::StrCat(key_prefix, part.id);
        auto it = shapes_.find(key);
        if (!TF_VERIFY(it != shapes_.end(), "Implicit surface not found: %s",
                       key.c_str())) {
          continue;
        }
        UpdateShapeEmitterAndBsdfInPlace(it->second.get(), spec, material_id,
                                         spec.geometry.primvars, is_prototype);
        if (geometry_dirty) {
          SetTransform(it->second.get(),
                       MotionTransform::Static(part.to_world));
        }
      }
      return;
    }

    if (displacements_.contains(material_id)) {
      TF_WARN(
          "Displacement on %s is not supported. Set "
          "HDMITSUBA_TESSELLATE_IMPLICIT_SURFACES=1 to tessellate it instead.",
          spec.id.GetText());
    }
    if (!is_prototype && !surface.SupportsTransform(to_world)) {
      TF_WARN(
          "%s has a transform with non-uniform scaling or shearing, which "
          "requires a Mitsuba instance, but also an emitter or surface sensor, "
          "which Mitsuba does not support on instances. It renders distorted.",
          spec.id.GetText());
    }
    if (!is_prototype && parts.size() > 1 && shape_sensors_.contains(spec.id)) {
      TF_WARN("The surface sensor of %s only measures its side, not its caps.",
              spec.id.GetText());
    }
    PluginSpecNode part_shape_spec = spec.shape_spec;
    if (is_prototype || parts.size() > 1) {
      part_shape_spec.id.clear();
    }
    SharedShapeChildren shared =
        ExtractSharedShapeChildren(&part_shape_spec, Shape::Variant);
    const bool extra_flip_normals = HasFlipNormals(part_shape_spec);
    part_shape_spec.params.erase("flip_normals");
    for (size_t i = 0; i < parts.size(); ++i) {
      if (i == 1) {
        StripNestedIds(&part_shape_spec);
      }
      Properties props(parts[i].plugin);
      props.set_id(parts[i].id);
      props.set("to_world", parts[i].to_world);
      props.set("flip_normals", parts[i].flip_normals != extra_flip_normals);
      // Every part needs an emitter of its own, whereas the sensor can only be
      // attached to the first one.
      EmitterSensorPair env;
      if (!is_prototype) {
        env = ResolveEmitterAndSensor(spec, material_id,
                                      /*attach_sensor=*/i == 0,
                                      /*strip_emitter_ids=*/i > 0);
      }
      ResolvedShapeAttachments attachments = ResolveShapeAttachments(
          shared, material_id, spec.geometry.primvars, env.mesh_emitter.get(),
          env.mesh_sensor.get(), spec.visibility, part_shape_spec);
      try {
        ApplyShapeAttachments(props, attachments.value, Shape::Variant);
        auto shape = PluginManager::instance()->create_object<Shape>(props);
        WarnUnqueriedProperties(props, "shape", parts[i].id);
        res.meshes.emplace_back(parts[i].id, std::move(shape));
      } catch (const std::exception& e) {
        TF_WARN("Failed to create shape '%s': %s", parts[i].id.c_str(),
                e.what());
      }
    }
  }

  // Builds the `ellipsoids` shape of the points of `spec` into `res.meshes`,
  // or updates its BSDF in place. Instance prototypes are identified by a
  // non-empty `key_prefix`.
  void CommitPointsWork(MeshSpec& spec, std::string_view key_prefix,
                        CommittedMesh& res) {
    const ImplicitSurface& points = *spec.implicit_surface;
    const SdfPath& material_id = spec.geometry.material_ids[0];
    // Like the constant displayColor, per-point colors are a fallback for
    // geometry without a material, which `BuildPoints` handles.
    ref<BSDF> bsdf = points.colors.empty() || bsdfs_.contains(material_id)
                         ? ResolveBsdf(material_id, spec.geometry.primvars)
                         : nullptr;
    const std::string id_str = spec.id.GetAsString();
    // Per-point colors are baked into the shape, so losing the BSDF (e.g. by
    // removing the bound material) requires a rebuild.
    spec.needs_rebuild |= !bsdf;
    if (!spec.needs_rebuild) {
      // Geometry changes rebuild the shape (see HdMitsubaImplicitSurface).
      auto it = shapes_.find(absl::StrCat(key_prefix, id_str));
      if (TF_VERIFY(it != shapes_.end(), "Points not found: %s",
                    id_str.c_str())) {
        it->second->set_bsdf(bsdf.get());
      }
      return;
    }
    if (displacements_.contains(material_id)) {
      TF_WARN("Displacement on %s is not supported.", id_str.c_str());
    }
    if (key_prefix.empty() &&
        (HasEmitter(spec) || shape_sensors_.contains(spec.id))) {
      TF_WARN("Emitters and surface sensors on points %s are not supported.",
              id_str.c_str());
    }
    res.meshes.emplace_back(
        id_str, PrimTranslator::BuildPoints(
                    id_str, points, UsdToMitsubaTransform(spec.transform),
                    bsdf.get(), spec.visibility));
  }

  void CommitNonInstancedMeshWork(MeshCommitWork* work, CommittedMesh& res,
                                  std::string_view key_prefix = "") {
    MeshSpec& spec = *(work->spec);
    if (spec.implicit_surface.has_value()) {
      if (spec.implicit_surface->type == HdPrimTypeTokens->points) {
        CommitPointsWork(spec, key_prefix, res);
      } else {
        CommitImplicitSurfaceWork(spec, key_prefix, res);
      }
      return;
    }
    const bool is_prototype = !key_prefix.empty();
    if (!spec.needs_rebuild && (spec.dirty_bits & kMeshGeometryDirty) == 0) {
      UpdateSubMeshesMetadataOnly(spec, key_prefix);
      return;
    }
    // Emitters with `mitsuba:emitter:*` overrides cannot update their radiance
    // in place, which normalized ones scale by the (changed) surface area.
    if ((!is_prototype &&
         (HasDirectionalAreaEmitterSpec(spec.mitsuba_emitter_spec) ||
          (spec.emitter_spec && spec.emitter_spec->normalize &&
           !spec.mitsuba_emitter_spec.Empty()))) ||
        HasFlipNormals(spec.shape_spec)) {
      spec.needs_rebuild = true;
    }
    std::vector<SubMeshOutput> sub_meshes = ProcessGeometry(*work);
    if (!spec.needs_rebuild) {
      UpdateSubMeshesInPlace(spec, sub_meshes, key_prefix);
      return;
    }
    if (!is_prototype && sub_meshes.size() > 1 &&
        shape_sensors_.contains(spec.id)) {
      TF_WARN(
          "The surface sensor of %s only measures its first material subset.",
          spec.id.GetText());
    }
    PluginSpecNode sub_shape_spec = spec.shape_spec;
    if (is_prototype || sub_meshes.size() > 1) {
      sub_shape_spec.id.clear();
    }
    SharedShapeChildren shared =
        ExtractSharedShapeChildren(&sub_shape_spec, Shape::Variant);
    const double surface_area = !is_prototype && spec.emitter_spec
                                    ? ComputeSubMeshesArea(sub_meshes)
                                    : 0.0;
    res.meshes.reserve(sub_meshes.size());
    for (size_t i = 0; i < sub_meshes.size(); ++i) {
      if (i == 1) {
        StripNestedIds(&sub_shape_spec);
      }
      const auto& sub_mesh = sub_meshes[i];
      EmitterSensorPair env;
      if (!is_prototype) {
        env =
            ResolveEmitterAndSensor(spec, sub_mesh.material_id,
                                    /*attach_sensor=*/i == 0,
                                    /*strip_emitter_ids=*/i > 0, surface_area);
      }
      ResolvedShapeAttachments attachments = ResolveShapeAttachments(
          shared, sub_mesh.material_id, sub_mesh.primvars,
          env.mesh_emitter.get(), env.mesh_sensor.get(), spec.visibility,
          sub_shape_spec);
      auto mesh = PrimTranslator::BuildMesh(
          sub_mesh.id, sub_mesh.triangles, sub_mesh.primvars,
          ResolveMeshAttributes(sub_mesh.material_id), attachments.value);
      if (mesh) {
        res.meshes.emplace_back(sub_mesh.id, std::move(mesh));
      }
    }
  }

  void CommitInstancedMeshWork(MeshCommitWork* work, CommittedMesh& res) {
    const auto& spec = *(work->spec);
    CommitNonInstancedMeshWork(work, res, kProtoPrefix);
    if (spec.needs_rebuild) {
      if (HasEmitter(spec)) {
        TF_WARN(
            "Mesh %s is instanced but has an emitter attached. Mitsuba "
            "does not support emitters on instances. Ignoring emitter.",
            spec.id.GetText());
      }
      if (shape_sensors_.contains(spec.id)) {
        TF_WARN(
            "Mesh %s is instanced but has a sensor attached. Mitsuba does "
            "not support sensors on instances. Ignoring sensor.",
            spec.id.GetText());
      }
      if (res.meshes.empty()) return;

      // Create ShapeGroup wrapping all prototype shapes.
      mitsuba::Properties group_props("shapegroup");
      for (size_t i = 0; i < res.meshes.size(); ++i) {
        group_props.set("shape_" + std::to_string(i),
                        res.meshes[i].second.get());
      }
      res.shapegroup =
          mitsuba::PluginManager::instance()->create_object<Shape>(group_props);
      // ShapeGroup's constructor leaves m_to_world literal until the first
      // parameters_changed() call makes it opaque.
      res.shapegroup->parameters_changed();

      // Create Instances.
      const bool apply_custom_id = spec.motion_wrapped &&
                                   res.meshes.size() == 1 &&
                                   !spec.shape_spec.id.empty();
      res.instances.reserve(spec.instance_transforms.size());
      for (const MotionTransform& xform : spec.instance_transforms) {
        mitsuba::Properties inst_props("instance");
        if (apply_custom_id) {
          inst_props.set_id(spec.shape_spec.id);
        }
        inst_props.set("shapegroup", res.shapegroup.get());
        PrimTranslator::SetTransformProperty(inst_props, xform);
        res.instances.push_back(
            mitsuba::PluginManager::instance()->create_object<Shape>(
                inst_props));
      }
    } else {
      if ((spec.dirty_bits & kMeshGeometryDirty) != 0) {
        auto group_it = shapes_.find(
            absl::StrCat(kProtoGroupPrefix, spec.id.GetAsString()));
        if (group_it != shapes_.end()) {
          group_it->second->parameters_changed();
        }
      }
      if (spec.dirty_bits & (HdChangeTracker::DirtyInstancer |
                             HdChangeTracker::DirtyInstanceIndex)) {
        std::string id_str = spec.id.GetAsString();
        for (size_t i = 0; i < spec.instance_transforms.size(); ++i) {
          auto inst_it =
              shapes_.find(absl::StrCat(kInstancePrefix, id_str, "_", i));
          if (inst_it != shapes_.end()) {
            SetTransform(inst_it->second.get(), spec.instance_transforms[i]);
          }
        }
      }
    }
  }

  void MergeNonInstancedMesh(CommittedMesh& res) {
    for (auto& [key, mesh] : res.meshes) {
      shapes_[key] = mesh;
    }
  }

  void MergeInstancedMesh(CommittedMesh& res, const std::string& id_str) {
    if (res.meshes.empty()) return;
    for (auto& [key, mesh] : res.meshes) {
      shapes_[absl::StrCat(kProtoPrefix, key)] = mesh;
    }
    shapes_[absl::StrCat(kProtoGroupPrefix, id_str)] = res.shapegroup;
    for (size_t i = 0; i < res.instances.size(); ++i) {
      shapes_[absl::StrCat(kInstancePrefix, id_str, "_", i)] = res.instances[i];
    }
  }

  bool HasEmitter(const MeshSpec& spec) const {
    return spec.emitter_spec.has_value() ||
           !spec.mitsuba_emitter_spec.plugin_type.empty() ||
           std::any_of(spec.geometry.material_ids.begin(),
                       spec.geometry.material_ids.end(),
                       [&](const SdfPath& material_id) {
                         return material_emitters_.contains(material_id);
                       });
  }

  // Whether `spec` is rendered through Mitsuba instances. A mesh wrapped in an
  // instance only for transform motion blur (`motion_wrapped`) is rendered as
  // a regular shape with its static transform at frame time if it carries an
  // emitter or a surface sensor, which Mitsuba does not support on instances
  // (the same policy as for area lights).
  bool IsInstanced(const MeshSpec& spec) const {
    return !spec.instance_transforms.empty() &&
           !(spec.motion_wrapped &&
             (HasEmitter(spec) || shape_sensors_.contains(spec.id)));
  }

  // Returns the spec to commit for `spec`: `motion_wrapped` meshes are resolved
  // into either an instanced prototype in object space (transform updates then
  // apply to the wrapping instance) or a plain static mesh.
  MeshSpec& ResolveMotionWrapped(MeshSpec& spec,
                                 std::optional<MeshSpec>& storage) const {
    if (!spec.motion_wrapped) return spec;
    MeshSpec& resolved = storage.emplace(spec);
    if (IsInstanced(spec)) {
      resolved.transform = GfMatrix4d(1.0);
      if (resolved.dirty_bits & HdChangeTracker::DirtyTransform) {
        resolved.dirty_bits =
            (resolved.dirty_bits & ~HdChangeTracker::DirtyTransform) |
            HdChangeTracker::DirtyInstancer;
      }
    } else {
      resolved.instance_transforms.clear();
    }
    return resolved;
  }

  CommitStatus CommitMeshes() {
    // 1. Get pending specs.
    auto pending_specs = GetPendingSpecs(mesh_specs_);
    if (pending_specs.empty()) return {};

    // 2. Prepare work on the main thread (resolve motion-wrapped specs and
    // displacement textures lock-free).
    std::vector<MeshCommitWork> work_items(pending_specs.size());
    for (size_t i = 0; i < pending_specs.size(); ++i) {
      MeshSpec* spec =
          &ResolveMotionWrapped(*pending_specs[i], work_items[i].resolved_spec);
      work_items[i].spec = spec;
      work_items[i].displacements.reserve(spec->geometry.material_ids.size());
      for (const auto& material_id : spec->geometry.material_ids) {
        auto disp_it = displacements_.find(material_id);
        if (disp_it != displacements_.end()) {
          work_items[i].displacements.push_back(disp_it->second);
        } else {
          work_items[i].displacements.emplace_back();
        }
        for (const auto& [name, channels] :
             ResolveMeshAttributes(material_id)) {
          work_items[i].requested_attributes.insert(name);
        }
      }
    }

    // 3. Run parallel commit on work items.
    std::vector<CommittedMesh> results(work_items.size());
    JitParallelFor<Float>(work_items.size(), [&](size_t i) {
      if (work_items[i].spec->instance_transforms.empty()) {
        CommitNonInstancedMeshWork(&work_items[i], results[i]);
      } else {
        CommitInstancedMeshWork(&work_items[i], results[i]);
      }
    });

    bool rebuild = false;
    // 4. Merge results on the main thread.
    for (size_t i = 0; i < pending_specs.size(); ++i) {
      const MeshSpec* spec = work_items[i].spec;

      if (spec->needs_rebuild) {
        // Clean up old shapes
        EraseShapeObjects(spec->id);
        if (!spec->instance_transforms.empty()) {
          MergeInstancedMesh(results[i], spec->id.GetAsString());
        } else {
          MergeNonInstancedMesh(results[i]);
        }
        rebuild = true;
      }
      pending_specs[i]->MarkClean();
    }
    return {rebuild, /*updated=*/true};
  }

  CommitStatus CommitCurves() {
    return ParallelCommit<decltype(curve_specs_), mitsuba::ref<Shape>>(
        curve_specs_,
        [&](CurveSpec* spec, mitsuba::ref<Shape>& res) {
          if (!spec->needs_rebuild) {
            auto it = shapes_.find(spec->id.GetAsString());
            if (it == shapes_.end()) {
              return;
            }
            if (!spec->shape_spec.HasChildPlugin("bsdf")) {
              it->second->set_bsdf(
                  ResolveBsdf(spec->material_id, PrimvarMap{},
                              it->second->is_emitter(),
                              it->second->is_medium_transition())
                      .get());
            }
            return;
          }
          PluginSpecNode shape_spec = spec->shape_spec;
          SharedShapeChildren shared =
              ExtractSharedShapeChildren(&shape_spec, Shape::Variant);
          auto env = ResolveEmitterAndSensor(*spec, spec->material_id);
          ResolvedShapeAttachments attachments = ResolveShapeAttachments(
              shared, spec->material_id, PrimvarMap{}, env.mesh_emitter.get(),
              env.mesh_sensor.get(), spec->visibility, shape_spec);
          res = PrimTranslator::BuildCurves(*spec, attachments.value);
        },
        [&](CurveSpec* spec, mitsuba::ref<Shape>& res) {
          if (res) {
            shapes_[spec->id.GetAsString()] = std::move(res);
            return true;
          }
          return shapes_.erase(spec->id.GetAsString()) > 0;
        });
  }

  static std::string ResolveLeafIntegratorType(const PluginSpecNode& spec) {
    if (spec.plugin_type == "aov" || spec.plugin_type == "moment") {
      for (const auto& [_, child] : spec.children) {
        if (!child.plugin_type.empty() && child.plugin_type != "rgb" &&
            child.plugin_type != "spectrum" && child.plugin_type != "vector") {
          return ResolveLeafIntegratorType(child);
        }
      }
    }
    return spec.plugin_type;
  }

  CommitStatus CommitParticleFields() {
    const std::string leaf_integrator =
        ResolveLeafIntegratorType(integrator_spec_);
    if (!particle_field_specs_.empty() &&
        leaf_integrator != "volprim_rf_basic") {
      TF_WARN(
          "Scene contains Gaussian splats (%zu), which require the "
          "'volprim_rf_basic' integrator for radiance field evaluation. "
          "Current integrator: '%s'.",
          particle_field_specs_.size(), leaf_integrator.c_str());
    }
    return ParallelCommit<decltype(particle_field_specs_), mitsuba::ref<Shape>>(
        particle_field_specs_,
        [&](ParticleFieldSpec* spec, mitsuba::ref<Shape>& res) {
          // A failed rebuild (e.g. on mismatched primvar sizes) left no shape.
          auto it = shapes_.find(spec->id.GetAsString());
          spec->needs_rebuild |= it == shapes_.end();
          if (spec->needs_rebuild) {
            res = PrimTranslator::BuildParticleField(*spec);
            return;
          }
          // Particle count and SH layout are unchanged, so the existing shape
          // can absorb the new values without being rebuilt (and without
          // forcing a scene rebuild - ParallelCommit only merges rebuilds).
          TF_DEBUG(HDMITSUBA_SYNC)
              .Msg(
                  "UpdateParticleFieldInPlace: %s (geometry: %d, "
                  "attributes: %d)\n",
                  spec->id.GetText(), spec->geometry_dirty,
                  spec->AttributesDirty());
          PrimTranslator::UpdateParticleFieldInPlace(it->second.get(), *spec);
        },
        [&](ParticleFieldSpec* spec, mitsuba::ref<Shape>& res) {
          if (res) {
            shapes_[spec->id.GetAsString()] = std::move(res);
            return true;
          }
          return shapes_.erase(spec->id.GetAsString()) > 0;
        });
  }

  CommitStatus CommitLights() {
    return ParallelCommit<decltype(light_specs_),
                          typename PrimTranslator::TranslatedLight>(
        light_specs_,
        [&](LightSpec* spec, typename PrimTranslator::TranslatedLight& res) {
          if (!spec->needs_rebuild) {
            Object* light_obj = nullptr;
            if (spec->IsAreaLight()) {
              if (auto it = shapes_.find(spec->id.GetAsString());
                  it != shapes_.end()) {
                light_obj = it->second.get();
              }
            } else if (auto it = emitters_.find(spec->id);
                       it != emitters_.end()) {
              light_obj = it->second.get();
            }
            if (light_obj != nullptr &&
                PrimTranslator::UpdateLightInPlace(light_obj, *spec)) {
              return;
            }
            spec->needs_rebuild = true;
          }
          try {
            res = PrimTranslator::BuildLight(*spec);
          } catch (const std::exception& e) {
            TF_WARN("Failed to create light '%s': %s", spec->id.GetText(),
                    e.what());
          }
        },
        [&](LightSpec* spec, typename PrimTranslator::TranslatedLight& trans) {
          std::string id_str = spec->id.GetAsString();
          if (trans.shape) {
            shapes_[id_str] = trans.shape;
            emitters_.erase(spec->id);
          } else if (trans.emitter) {
            emitters_[spec->id] = trans.emitter;
            shapes_.erase(id_str);
          } else {
            return shapes_.erase(id_str) > 0 || emitters_.erase(spec->id) > 0;
          }
          return true;
        });
  }

  void CommitResources() override {
    if (!python_variant_synced_) {
      SyncMitsubaPythonVariant(Scene::Variant);
      python_variant_synced_ = true;
    }
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock lock(state_mutex_);
    if (!has_pending_commits_) {
      return;
    }
    NewJitScope<Float>();

    CommitMaterials();
    bool rebuild_scene = scene_dirty_;
    rebuild_scene |= CommitCameras();
    CommitStatus scene_objects;
    scene_objects |= CommitMeshes();
    scene_objects |= CommitCurves();
    scene_objects |= CommitParticleFields();
    scene_objects |= CommitLights();

    const bool materials_changed = !material_dirty_flags_.empty();
    rebuild_scene |= scene_objects.rebuild;
    if (!rebuild_scene && materials_changed &&
        NeedsRebuildForFilteredTextures()) {
      rebuild_scene = true;
    }

    if (materials_changed && !rebuild_scene) {
      // In-place material updates swap BSDF/Texture objects whose JIT class
      // pointers may be baked into a frozen kernel, so it must be invalidated
      // even when the Scene itself is not rebuilt.
      if (frozen_render_) frozen_render_->Clear();
      ResetAllPasses();
    }

    if (rebuild_scene) {
      // Release the old scene before texture garbage collection and defer
      // instantiating the new one until Render() (when the pass's renderTags
      // are known) or GetScene().
      scene_ = nullptr;
      scene_dirty_ = true;
      excluded_rprims_dirty_ = true;
    } else if (scene_ && (materials_changed || scene_objects.updated)) {
      denoiser_.Reset();
      bool needs_bbox_refresh =
          scene_objects.updated &&
          (std::any_of(scene_->sensors().begin(), scene_->sensors().end(),
                       [](const auto& sensor) {
                         return absl::StartsWith(sensor->class_name(),
                                                 "DistantSensor");
                       }) ||
           std::any_of(scene_->emitters().begin(), scene_->emitters().end(),
                       [](const auto& emitter) {
                         return emitter->class_name() == "DirectionalEmitter";
                       }));
      auto previous_bbox =
          needs_bbox_refresh ? std::optional(scene_->bbox()) : std::nullopt;
      scene_->parameters_changed();
      if (needs_bbox_refresh && scene_->bbox() != *previous_bbox) {
        for (auto& sensor : scene_->sensors()) {
          sensor->set_scene(scene_.get());
        }
        for (auto& emitter : scene_->emitters()) {
          if (!emitter->is_environment()) {
            emitter->set_scene(scene_.get());
          }
        }
        if (frozen_render_) frozen_render_->Clear();
      }
    }

    // Run Garbage Collection after all resources are committed, ensuring
    // that all active shapes, mesh emitters, and sensors are instantiated.
    texture_cache_.GarbageCollect();

    material_dirty_flags_.clear();
    sensor_binding_dirty_.clear();
    has_pending_commits_ = false;
    FlushJit<Float>();
  }

  mitsuba::Object* GetScene() override {
    absl::MutexLock runtime_lock(MitsubaRuntimeMutex());
    absl::MutexLock lock(state_mutex_);
    if (scene_dirty_ || !scene_) {
      NewJitScope<Float>();
      RebuildScene();
      FlushJit<Float>();
    }
    return scene_.get();
  }

 private:
  // Declared first so it is destroyed last (after all Mitsuba/Dr.Jit members).
  std::optional<absl::MutexLock> runtime_destruction_lock_;
  // Drains deferred Dr.Jit frees (`free_later`, plus Metal's `free_next`)
  // parked during member destruction before releasing `MitsubaRuntimeMutex()`,
  // so cross-thread teardown does not leave buffers stranded on an exiting
  // thread.
  struct DestructionFlush {
    ~DestructionFlush() {
      if constexpr (dr::is_jit_v<Float>) {
        if (jit_has_backend(dr::backend_v<Float>)) {
          try {
            jit_sync_thread();
          } catch (...) {
          }
        }
      }
    }
  };
  DestructionFlush destruction_flush_;

  struct RenderPassState {
    ref<Integrator> aov_integrator = nullptr;
    std::string aov_integrator_keys;
    std::vector<AovRequest> aov_requests;
    std::vector<HdMitsubaRenderBuffer*> color_buffers;
    std::vector<HdMitsubaRenderBuffer*> unsupported_buffers;
    bool warned_unsupported_aovs = false;
    int current_progressive_sample = 0;
    TensorXf accum_buffer;
    bool reset_progressive = true;
    bool denoise_dirty = false;
    ScalarPoint2u last_full_size{0, 0};
    ScalarPoint2u last_full_crop_offset{0, 0};
    ScalarVector2u last_full_crop_size{0, 0};
    const Sensor* last_sensor = nullptr;  // identity-only comparison
    std::optional<size_t> active_camera_sample_count;
  };

  size_t EffectiveSampleCount(const RenderPassState& pass_state) const {
    return pass_state.active_camera_sample_count.value_or(sample_count_);
  }

  // Returns the number of passes that a single `Render()` call splits
  // `sample_count` samples per pixel into.
  int PassCount(size_t sample_count) const {
    if (progressive_rendering_ || batch_samples_per_pass_ == 0) return 1;
    return static_cast<int>((sample_count + batch_samples_per_pass_ - 1) /
                            batch_samples_per_pass_);
  }

  const RenderPassState* FindPassState(const HdRenderPass* render_pass) const {
    auto it = pass_aov_states_.find(render_pass);
    return it != pass_aov_states_.end() ? &it->second : nullptr;
  }

  void ResetAllPasses() {
    for (auto& [_, pass_state] : pass_aov_states_) {
      pass_state.reset_progressive = true;
    }
  }

  bool scene_dirty_ = true;
  bool python_variant_synced_ = false;
  ref<Scene> scene_;
  ref<Integrator> integrator_ = nullptr;
  PluginSpecNode integrator_spec_;
  bool warned_hide_emitters_ = false;
  PluginSpecNode sampler_spec_;
  absl::flat_hash_map<const HdRenderPass*, RenderPassState> pass_aov_states_;
  const HdRenderPass* last_render_pass_ = nullptr;
  size_t sample_count_ = 0;
  uint32_t seed_ = 0;
  int interactive_samples_per_pass_ = 0;
  int interactive_downsample_ = kDefaultInteractiveDownsample;
  int batch_samples_per_pass_ = 0;

  // Progressive rendering state
  bool progressive_rendering_ = false;
  TfTokenVector last_render_tags_;
  unsigned last_render_tag_version_ = 0;
  bool excluded_rprims_dirty_ = true;
  absl::flat_hash_set<SdfPath, SdfPath::Hash> excluded_rprims_;

  absl::Mutex state_mutex_;

  absl::flat_hash_map<SdfPath, uint32_t, SdfPath::Hash> material_dirty_flags_;
  absl::flat_hash_set<SdfPath, SdfPath::Hash> sensor_binding_dirty_;

  // Sensors, shapes and emitters are ordered, so that the scene is assembled
  // deterministically. With hash maps, whose iteration order varies between
  // processes, e.g. the emitter order and thus the light sampling noise would
  // differ between runs.
  absl::btree_map<SdfPath, ref<Sensor>> sensors_;
  absl::flat_hash_set<SdfPath, SdfPath::Hash> fallback_sensors_;
  absl::flat_hash_map<SdfPath, size_t, SdfPath::Hash> camera_sample_counts_;
  absl::Mutex camera_sampler_mutex_;
  absl::flat_hash_map<SdfPath, SdfPath, SdfPath::Hash>
      shape_sensors_;  // Shape -> camera
  absl::btree_map<std::string, ref<Shape>> shapes_;
  absl::btree_map<SdfPath, ref<Emitter>> emitters_;
  absl::flat_hash_map<SdfPath, ref<BSDF>, SdfPath::Hash> bsdfs_;
  absl::flat_hash_map<SdfPath, MaterialDisplacement, SdfPath::Hash>
      displacements_;
  absl::flat_hash_map<SdfPath, mitsuba::Properties, SdfPath::Hash>
      material_emitters_;
  absl::flat_hash_map<SdfPath, MeshAttributeRequests, SdfPath::Hash>
      mesh_attributes_;
  absl::flat_hash_map<SdfPath, ref<Object>, SdfPath::Hash> interior_media_;
  ref<BSDF> default_bsdf_ = nullptr;
  ref<BSDF> emitter_default_bsdf_ = nullptr;
  ref<BSDF> null_bsdf_ = nullptr;
  absl::flat_hash_map<std::tuple<float, float, float>, ref<BSDF>> color_bsdfs_;
  absl::Mutex color_bsdfs_mutex_;

  TextureCache<Float, Spectrum> texture_cache_;
  std::unique_ptr<FrozenRender<Float, Spectrum>> frozen_render_ = nullptr;
  bool denoise_ = false;
  Denoiser<Float, Spectrum> denoiser_;

  void UpdateExcludedRprims(const HdRenderIndex& render_index,
                            const TfTokenVector& render_tags) {
    const unsigned tag_version =
        render_index.GetChangeTracker().GetRenderTagVersion();
    if (!excluded_rprims_dirty_ && render_tags == last_render_tags_ &&
        tag_version == last_render_tag_version_) {
      return;
    }
    excluded_rprims_dirty_ = false;
    last_render_tags_ = render_tags;
    last_render_tag_version_ = tag_version;

    absl::flat_hash_set<SdfPath, SdfPath::Hash> new_excluded;
    if (!render_tags.empty()) {
      auto collect = [&](const auto& specs_map) {
        for (const auto& [id, _] : specs_map) {
          if (std::find(render_tags.begin(), render_tags.end(),
                        render_index.GetRenderTag(id)) == render_tags.end()) {
            new_excluded.insert(id);
          }
        }
      };
      collect(mesh_specs_);
      collect(curve_specs_);
      collect(particle_field_specs_);
    }
    if (new_excluded == excluded_rprims_) {
      return;
    }

    // Release the old scene first so erasing excluded shapes drops their last
    // references and frees their buffers immediately.
    scene_ = nullptr;
    for (const SdfPath& id : new_excluded) {
      if (!excluded_rprims_.contains(id)) {
        EraseShapeObjects(id);
      }
    }
    auto old_excluded =
        std::exchange(excluded_rprims_, std::move(new_excluded));
    auto reenable = [&](auto& specs_map, auto commit) {
      bool any = false;
      for (const SdfPath& id : old_excluded) {
        if (!excluded_rprims_.contains(id)) {
          if (auto it = specs_map.find(id); it != specs_map.end()) {
            it->second.needs_rebuild = true;
            any = true;
          }
        }
      }
      if (any) commit();
    };
    reenable(mesh_specs_, [&] { CommitMeshes(); });
    reenable(curve_specs_, [&] { CommitCurves(); });
    reenable(particle_field_specs_, [&] { CommitParticleFields(); });
    scene_dirty_ = true;
  }

  void RebuildScene() {
    TF_DEBUG(HDMITSUBA_LIFECYCLE).Msg("Instantiating new scene\n");
    scene_ = nullptr;
    if (frozen_render_) frozen_render_->Clear();
    for (auto& [_, pass_state] : pass_aov_states_) {
      pass_state.last_sensor = nullptr;
      pass_state.reset_progressive = true;
    }
    denoiser_.Reset();
    Properties props;
    for (auto& [id, shape] : shapes_) {
      bool is_proto_mesh = absl::StartsWith(id, kProtoPrefix) &&
                           !absl::StartsWith(id, kProtoGroupPrefix);
      if (is_proto_mesh) {
        continue;
      }
      if (shape->is_shape_group()) {
        // The ray tracing backends only (re)build the acceleration structure
        // of a shape group while it is dirty. A group carried over from the
        // previous scene has its flag cleared, so re-mark it for the new one.
        shape->mark_dirty();
      }
      props.set(id, shape.get());
    }
    for (auto& [id, sensor] : sensors_) {
      props.set(id.GetAsString(), sensor.get());
    }
    // Mitsuba supports at most one environment emitter per scene. Of multiple
    // DomeLights (e.g., an illumination dome and a camera background dome
    // whose `lightLink` excludes the scene geometry), select the first one in
    // SdfPath order whose `lightLink` is unrestricted, or else the first one.
    const LightSpec* dome = nullptr;
    for (auto& [id, emitter] : emitters_) {
      const LightSpec& spec = light_specs_.at(id);
      if (!emitter->is_environment()) {
        props.set(id.GetAsString(), emitter.get());
      } else if (!dome ||
                 (spec.light_link_everything && !dome->light_link_everything)) {
        dome = &spec;
      }
    }
    if (dome) {
      props.set(dome->id.GetAsString(), emitters_.at(dome->id).get());
    }
    scene_ = new Scene(props);
    scene_dirty_ = false;
  }

  void MarkSensorsForRebuild() {
    for (auto& [_, camera_spec] : camera_specs_) {
      camera_spec.needs_rebuild = true;
      if (camera_spec.target_shape_id.has_value()) {
        sensor_binding_dirty_.insert(*camera_spec.target_shape_id);
        shape_sensors_dirty_ = true;
      }
    }
    has_pending_commits_ = true;
  }

  // Mitsuba's Scene only scans for filtered (trilinear/anisotropic) textures
  // in its constructor, not in parameters_changed(). If an in-place material
  // update introduces the first such texture, the scene would keep stripping
  // ray footprints, so force a rebuild. The scan deliberately mirrors
  // Scene::update_filtered_textures() (textures reachable from shapes) so
  // that a rebuild always satisfies the condition; scanning the texture cache
  // instead would re-trigger a rebuild on every material change if a filtered
  // texture is cached but not reachable from any shape (e.g. displacement).
  bool NeedsRebuildForFilteredTextures() const {
    if (!scene_ || scene_->has_filtered_textures()) return false;
    struct Scan : public mitsuba::TraversalCallback {
      bool found = false;
      void put_object(std::string_view, mitsuba::Object* obj,
                      uint32_t) override {
        if (found || !obj) return;
        if (auto* texture = dynamic_cast<Texture*>(obj)) {
          found = texture->filtered();
        }
        if (!found) obj->traverse(this);
      }
      void put_value(std::string_view, void*, uint32_t,
                     const std::type_info&) override {}
    } scan;
    for (const auto& [id, shape] : shapes_) {
      // Shape groups and instances wrap underlying prototype meshes that are
      // already present in shapes_. Skipping them avoids duplicate traversals,
      // and calling Shape::traverse directly avoids Mesh::ensure_views
      // instantiating unused JIT mesh view buffers.
      if (shape->is_shape_group() || shape->is_instance()) {
        continue;
      }
      const_cast<Shape*>(shape.get())->Shape::traverse(&scan);
      if (scan.found) return true;
    }
    return false;
  }

  bool EraseShapesWithPrefix(const std::string& prefix) {
    bool erased = false;
    for (auto it = shapes_.lower_bound(prefix);
         it != shapes_.end() && absl::StartsWith(it->first, prefix);) {
      it = shapes_.erase(it);
      erased = true;
    }
    return erased;
  }

  bool EraseShapeObjects(const SdfPath& id) {
    const std::string& id_str = id.GetString();
    bool erased = shapes_.erase(id_str) > 0;
    erased |= EraseShapesWithPrefix(absl::StrCat(id_str, "#"));
    erased |= shapes_.erase(absl::StrCat(kProtoPrefix, id_str)) > 0;
    erased |= EraseShapesWithPrefix(absl::StrCat(kProtoPrefix, id_str, "#"));
    erased |= shapes_.erase(absl::StrCat(kProtoGroupPrefix, id_str)) > 0;
    for (size_t i = 0;; ++i) {
      if (shapes_.erase(absl::StrCat(kInstancePrefix, id_str, "_", i)) == 0) {
        break;
      }
      erased = true;
    }
    return erased;
  }

  std::vector<CopyDestination> destinations_;
};

template <typename Float, typename Spectrum>
std::unique_ptr<SceneManager> CreateSceneManagerImpl() {
  return std::make_unique<SceneModel<Float, Spectrum>>();
}

std::unique_ptr<SceneManager> SceneManager::CreateSceneManager(
    const std::string& variant) {
  return MI_INVOKE_VARIANT(variant, CreateSceneManagerImpl);
}

SceneManager::SceneManager() {
  RegisterIesEmitter();
  absl::MutexLock lock(lifecycle_mutex_);

  // Try to determine if static initialization is already done or not.
  if (active_instances_ == 0 && mitsuba::logger() == nullptr &&
      mitsuba::Thread::thread() == nullptr) {
    owns_static_initialization_ = true;
    mitsuba::Thread::static_initialization();
    mitsuba::Logger::static_initialization();
    mitsuba::Bitmap::static_initialization();

    // Append the mitsuba directory to the FileResolver search path list
    mitsuba::ref<mitsuba::FileResolver> fr = mitsuba::file_resolver();
    mitsuba::fs::path base_path = mitsuba::util::library_path().parent_path();
    if (fr && !fr->contains(base_path)) {
      fr->append(base_path);
    }
#if defined(NDEBUG)
    mitsuba::logger()->set_log_level(mitsuba::LogLevel::Warn);
    jit_set_log_level_stderr(LogLevel::Disable);
#endif
  }
  active_instances_++;
}

SceneManager::~SceneManager() {
  absl::MutexLock lock(lifecycle_mutex_);
  active_instances_--;
  if (active_instances_ == 0 && owns_static_initialization_) {
    mitsuba::Bitmap::static_shutdown();
    mitsuba::Logger::static_shutdown();
    mitsuba::Thread::static_shutdown();
    owns_static_initialization_ = false;
  }
}

PXR_NAMESPACE_CLOSE_SCOPE
