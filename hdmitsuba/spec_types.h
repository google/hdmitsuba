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
#include <cmath>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/mesh/geometry_processor.h"
#include "hdmitsuba/motion.h"
#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

struct BaseSpec {
  SdfPath id;
  bool needs_rebuild = false;
  HdDirtyBits dirty_bits = 0;

  void FoldPendingFrom(const BaseSpec& prev) {
    needs_rebuild |= prev.needs_rebuild;
    if (!needs_rebuild) {
      dirty_bits |= prev.dirty_bits;
    }
  }

  void MarkClean() {
    needs_rebuild = false;
    dirty_bits = 0;
  }
};

struct MaterialSpec : public BaseSpec {
  HdMaterialNetwork2 network2;
};

// UsdLuxShapingAPI parameters of a light (`inputs:shaping:*`).
struct ShapingSpec {
  std::string ies_file_path;
  float ies_angle_scale = 0.0f;
  bool ies_normalize = false;
  // In degrees. 180 disables the cone, unless `cone_softness` is positive.
  float cone_angle = 180.0f;
  float cone_softness = 0.0f;
  // 0 disables the focus.
  float focus = 0.0f;
  GfVec3f focus_tint{0.0f};

  bool IsActive() const {
    return !ies_file_path.empty() || cone_angle < 180.0f ||
           cone_softness > 0.0f || focus > 0.0f;
  }

  bool operator==(const ShapingSpec& o) const {
    return std::tie(ies_file_path, ies_angle_scale, ies_normalize, cone_angle,
                    cone_softness, focus, focus_tint) ==
           std::tie(o.ies_file_path, o.ies_angle_scale, o.ies_normalize,
                    o.cone_angle, o.cone_softness, o.focus, o.focus_tint);
  }
  bool operator!=(const ShapingSpec& o) const { return !(*this == o); }
};

struct LightSpec : public BaseSpec {
  TfToken prim_type;
  // For mesh lights, which bake their transform into the vertices, this is the
  // light frame of the `ies` emitter (see `GetMeshEmitterSpec` in mesh.cc).
  MotionTransform transform;
  GfVec3f emission;
  float angle = 0.0f;
  float shaping_cone_angle = 0.0f;
  float shaping_cone_beam_width = 0.0f;
  // Mesh lights only: whether the SceneManager divides `emission` by the
  // world-space mesh area (other lights fold `normalize` into `emission`).
  bool normalize = false;
  bool treat_as_point = false;
  bool is_portal = false;
  std::string texture_file_path;
  std::string visibility;
  // Whether the `lightLink` collection includes everything (the default).
  bool light_link_everything = true;
  ShapingSpec shaping;
  bool transform_dirty = true;
  bool emission_dirty = true;
  PluginSpecNode emitter_spec;
  PluginSpecNode shape_spec;

  void FoldPendingFrom(const LightSpec& prev) {
    transform_dirty = (transform != prev.transform) || prev.transform_dirty;
    emission_dirty = (emission != prev.emission) || prev.emission_dirty;
    if (emitter_spec != prev.emitter_spec || shape_spec != prev.shape_spec) {
      needs_rebuild = true;
    }
    BaseSpec::FoldPendingFrom(prev);
  }

  void MarkClean() {
    BaseSpec::MarkClean();
    transform_dirty = false;
    emission_dirty = false;
  }

  // Area lights are represented as Mitsuba shapes with an attached area
  // emitter, rather than standalone emitter objects.
  bool IsAreaLight() const {
    return prim_type == HdPrimTypeTokens->rectLight ||
           prim_type == HdPrimTypeTokens->diskLight ||
           prim_type == HdPrimTypeTokens->cylinderLight ||
           (prim_type == HdPrimTypeTokens->sphereLight && !treat_as_point);
  }

  // Per-channel tint of the texture of a textured dome light, i.e. `emission`
  // normalized to a mean of 1, or 1 otherwise. Mitsuba's `envmap` only has a
  // scalar `scale` (the mean), so the tint is baked into its texture.
  GfVec3f TexturedDomeTint() const {
    const float mean = (emission[0] + emission[1] + emission[2]) / 3.0f;
    if (prim_type != HdPrimTypeTokens->domeLight || texture_file_path.empty() ||
        mean <= 0.0f ||
        (!emitter_spec.plugin_type.empty() &&
         emitter_spec.plugin_type != "envmap") ||
        emitter_spec.HasProperty("filename") ||
        emitter_spec.HasProperty("bitmap")) {
      return GfVec3f(1.0f);
    }
    return emission / mean;
  }
};

// An implicit surface rendered as a native Mitsuba shape (see
// HdMitsubaImplicitSurface).
struct ImplicitSurface {
  // HdPrimTypeTokens->sphere, HdPrimTypeTokens->cylinder or
  // HdPrimTypeTokens->points, which are rendered as a Mitsuba `ellipsoids`
  // shape holding a sphere per point.
  TfToken type;
  float radius = 1.0f;
  float height =
      2.0f;  // Cylinders only, which are centered and aligned with Z.
  // Points only: the sphere centers, their per-point radii (if empty, all
  // spheres have `radius`), and optional per-point colors (the displayColor
  // primvar).
  VtVec3fArray points;
  VtFloatArray radii;
  VtVec3fArray colors;

  // Returns whether the native Mitsuba shape can be placed by `transform`
  // without distortion. Spheres and points require a similarity transform, and
  // cylinders an orthogonal one with uniform scaling in X and Y.
  bool SupportsTransform(const ScalarAffineTransform4f& transform) const {
    using Vector3f = mitsuba::Vector<float, 3>;
    const Vector3f x = transform * Vector3f(1.f, 0.f, 0.f),
                   y = transform * Vector3f(0.f, 1.f, 0.f),
                   z = transform * Vector3f(0.f, 0.f, 1.f);
    const float lx = drjit::norm(x), ly = drjit::norm(y), lz = drjit::norm(z);
    // Same tolerance as Mitsuba's checks in the `sphere` and `cylinder`
    // plugins.
    constexpr float kEpsilon = 1e-4f;
    return std::abs(drjit::dot(x, y)) <= kEpsilon * lx * ly &&
           std::abs(drjit::dot(x, z)) <= kEpsilon * lx * lz &&
           std::abs(drjit::dot(y, z)) <= kEpsilon * ly * lz &&
           std::abs(lx - ly) <= kEpsilon * lx &&
           (type == HdPrimTypeTokens->cylinder ||
            std::abs(lx - lz) <= kEpsilon * lx);
  }
};

struct MeshSpec : public BaseSpec {
  MeshGeometry geometry;
  GfMatrix4d transform;
  // USD `UsdLux.MeshLightAPI` emitter, if applied to this mesh.
  std::optional<LightSpec> emitter_spec = std::nullopt;
  // If set, the shape is rendered as this native Mitsuba shape with a single
  // material, and the topology is unused.
  std::optional<ImplicitSurface> implicit_surface = std::nullopt;
  // Authored `mitsuba:emitter:*` overrides or standalone native emitter spec
  // (independent of `MeshLightAPI`, also applies to emissive materials).
  PluginSpecNode mitsuba_emitter_spec;
  PluginSpecNode shape_spec;
  // Instance-to-world transforms when rendered through Mitsuba instances. For a
  // non-instanced mesh with an animated transform (or an implicit surface whose
  // transform is not supported by its native shape) this holds a single entry
  // and `motion_wrapped` is set; `transform` then still holds the static
  // transform at frame time so the SceneManager can fall back to it.
  std::vector<MotionTransform> instance_transforms;
  bool motion_wrapped = false;
  bool double_sided = false;
  // Mitsuba ray visibility of the shape (`mitsuba:visibility` primvar).
  std::string visibility = "all";

  void FoldPendingFrom(const MeshSpec& prev) {
    if (emitter_spec.has_value() != prev.emitter_spec.has_value() ||
        (emitter_spec && emitter_spec->shaping != prev.emitter_spec->shaping) ||
        (emitter_spec && !mitsuba_emitter_spec.Empty() &&
         (emitter_spec->emission != prev.emitter_spec->emission ||
          emitter_spec->normalize != prev.emitter_spec->normalize)) ||
        geometry.material_ids != prev.geometry.material_ids ||
        double_sided != prev.double_sided || visibility != prev.visibility ||
        geometry.left_handed != prev.geometry.left_handed ||
        // A mirroring transform flips the triangle winding.
        (transform.GetDeterminant() < 0.0) !=
            (prev.transform.GetDeterminant() < 0.0) ||
        motion_wrapped != prev.motion_wrapped ||
        mitsuba_emitter_spec != prev.mitsuba_emitter_spec ||
        shape_spec != prev.shape_spec ||
        !std::equal(instance_transforms.begin(), instance_transforms.end(),
                    prev.instance_transforms.begin(),
                    prev.instance_transforms.end(),
                    [](const MotionTransform& a, const MotionTransform& b) {
                      return a.IsAnimated() == b.IsAnimated();
                    })) {
      needs_rebuild = true;
    }
    BaseSpec::FoldPendingFrom(prev);
  }
};

inline void RejectUnsupportedSpecKey(PluginSpecNode& spec,
                                     std::string_view namespace_prefix,
                                     std::string_view key,
                                     std::string_view alternative,
                                     const SdfPath& prim_id) {
  if (spec.HasProperty(key) || (key == "type" && !spec.plugin_type.empty())) {
    TF_WARN("Ignoring unsupported %.*s%.*s on '%s'; use %.*s instead.",
            static_cast<int>(namespace_prefix.size()), namespace_prefix.data(),
            static_cast<int>(key.size()), key.data(), prim_id.GetText(),
            static_cast<int>(alternative.size()), alternative.data());
  }
  spec.params.erase(key);
  spec.children.erase(std::string(key));
  if (key == "type") {
    spec.plugin_type.clear();
  }
}

// Strips explicit transform overrides (`to_world`, `direction`, `origin`,
// `position`) from `mitsuba:emitter:*` (and `nested_emitter` of `ies`) with a
// warning so USD `xformOp`s remain the single source of truth.
inline PluginSpecNode SanitizeEmitterSpec(
    PluginSpecNode spec, const SdfPath& prim_id,
    std::string_view namespace_prefix = "mitsuba:emitter:") {
  for (std::string_view key : {"to_world", "direction", "origin", "position"}) {
    RejectUnsupportedSpecKey(spec, namespace_prefix, key, "USD xformOps",
                             prim_id);
  }
  if (spec.plugin_type == "ies") {
    if (auto it = spec.children.find("nested_emitter");
        it != spec.children.end()) {
      std::string nested_prefix(namespace_prefix);
      nested_prefix.append("nested_emitter:");
      it->second =
          SanitizeEmitterSpec(std::move(it->second), prim_id, nested_prefix);
    }
  }
  return spec;
}

// Strips unsupported or overlapping `mitsuba:shape:*` keys (`type`,
// `to_world`, `emitter`, `sensor`, and implicit-surface geometry overrides)
// with a warning.
inline PluginSpecNode SanitizeShapeSpec(PluginSpecNode spec,
                                        const SdfPath& prim_id,
                                        bool is_implicit_surface = false) {
  if (spec.Empty()) {
    return spec;
  }
  auto reject = [&](std::string_view key, std::string_view alternative) {
    RejectUnsupportedSpecKey(spec, kMitsubaShapeNamespace, key, alternative,
                             prim_id);
  };
  reject("type", "native UsdGeom schemas");
  reject("to_world", "USD xformOps");
  reject("emitter", "mitsuba:emitter:*");
  reject("sensor", "UsdGeomCamera with mitsuba:sensor:shape");
  if (is_implicit_surface) {
    for (std::string_view key : {"radius", "center", "p0", "p1"}) {
      reject(key, "native UsdGeomSphere/UsdGeomCylinder attributes");
    }
  }
  return spec;
}

// Returns true if `emitter_spec` selects `directionalarea` (directly or nested
// inside `ies`), which caches surface area at construction.
inline bool HasDirectionalAreaEmitterSpec(const PluginSpecNode& emitter_spec) {
  return emitter_spec.plugin_type == "directionalarea" ||
         (emitter_spec.plugin_type == "ies" &&
          std::any_of(emitter_spec.children.begin(),
                      emitter_spec.children.end(), [](const auto& entry) {
                        return HasDirectionalAreaEmitterSpec(entry.second);
                      }));
}

struct CurveSpec : public BaseSpec {
  SdfPath material_id;
  ScalarAffineTransform4f transform;
  std::string plugin_name;
  std::vector<float> control_points;  // Flat packed [x, y, z, r] control points
  std::vector<uint32_t> segment_indices;  // Precomputed segment indices
  // Mitsuba ray visibility of the shape (`mitsuba:visibility` primvar).
  std::string visibility = "all";
  PluginSpecNode mitsuba_emitter_spec;
  PluginSpecNode shape_spec;
};

struct ParticleFieldSpec : public BaseSpec {
  GfMatrix4d transform;
  VtVec3fArray points;
  VtVec3fArray scales;
  VtQuatfArray orientations;
  VtFloatArray opacities;
  VtVec3fArray sh_coeffs;
  int sh_degree = 0;
  // Which parts of the plugin's parameters changed since the last sync. Only
  // consulted when `needs_rebuild` is false, i.e. when the particle count, SH
  // layout, and adaptive clamping setting are unchanged and the shape can be
  // updated in place.
  bool geometry_dirty = true;
  bool opacities_dirty = true;
  bool sh_dirty = true;

  bool AttributesDirty() const { return opacities_dirty || sh_dirty; }

  void FoldPendingFrom(const ParticleFieldSpec& prev) {
    geometry_dirty |= prev.geometry_dirty;
    opacities_dirty |= prev.opacities_dirty;
    sh_dirty |= prev.sh_dirty;
    BaseSpec::FoldPendingFrom(prev);
  }

  void MarkClean() {
    BaseSpec::MarkClean();
    geometry_dirty = false;
    opacities_dirty = false;
    sh_dirty = false;
  }
};

struct FilmCrop {
  std::optional<int64_t> offset_x;
  std::optional<int64_t> offset_y;
  std::optional<int64_t> width;
  std::optional<int64_t> height;

  bool Empty() const { return !offset_x && !offset_y && !width && !height; }
};

struct CameraSpec : public BaseSpec {
  MotionTransform transform;
  GfVec2f shutter{0.0f};
  float fov = 90.0f;
  float horizontal_aperture_offset = 0.0f;
  float vertical_aperture_offset = 0.0f;
  float aperture_radius = 0.0f;
  float focus_distance = 0.0f;
  float near_clip = 0.01f;
  float far_clip = 1000.0f;
  std::optional<SdfPath> target_shape_id = std::nullopt;
  FilmCrop film_crop;
  PluginSpecNode sensor_spec{"perspective"};
  bool transform_dirty = true;
  bool params_dirty = true;

  void FoldPendingFrom(const CameraSpec& prev) {
    transform_dirty = (transform != prev.transform) || prev.transform_dirty;
    params_dirty =
        std::tie(fov, horizontal_aperture_offset, vertical_aperture_offset,
                 aperture_radius, focus_distance, near_clip, far_clip) !=
            std::tie(prev.fov, prev.horizontal_aperture_offset,
                     prev.vertical_aperture_offset, prev.aperture_radius,
                     prev.focus_distance, prev.near_clip, prev.far_clip) ||
        prev.params_dirty;
    BaseSpec::FoldPendingFrom(prev);
  }

  void MarkClean() {
    BaseSpec::MarkClean();
    transform_dirty = false;
    params_dirty = false;
  }
};

PXR_NAMESPACE_CLOSE_SCOPE
