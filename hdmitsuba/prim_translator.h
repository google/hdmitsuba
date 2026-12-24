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

#include <optional>
#include <string>
#include <string_view>
#include <utility>

#include <absl/container/flat_hash_set.h>
#include <mitsuba/core/fwd.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/render/fwd.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/pxr.h>

#include "hdmitsuba/material.h"
#include "hdmitsuba/materialx/compiler.h"
#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/spec_types.h"
#include "hdmitsuba/texture_cache.h"
#include "hdmitsuba/traversal.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

// Inserts the `TextureKey` of every texture the material parsers will look up
// for `network` into `texture_keys`, so the TextureCache can be preloaded
// beforehand. If `network` has an active MaterialX surface or displacement
// shader, returns its lowered network, which must be passed to `BuildMaterial`.
std::optional<LoweredMaterialX> DiscoverTextures(
    const SdfPath& id, const HdMaterialNetwork2& network,
    absl::flat_hash_set<TextureKey>& texture_keys);

// Instantiates a shape emitter from `props`
// (`TranslatedMaterial::shape_emitter_props`) with optional `emitter_override`.
mitsuba::ref<mitsuba::Object> CreateMaterialEmitter(
    mitsuba::Properties props, bool double_sided, std::string_view variant,
    const PluginSpecNode& emitter_override = {}, const SdfPath& id = {});

// Returns whether a Mitsuba sensor object requires a 1x1 film
// (`radiancemeter` or `distant`).
bool IsSinglePixelSensor(const mitsuba::Object& sensor);

// Warns about any properties in `props` left unqueried after plugin creation.
void WarnUnqueriedProperties(const mitsuba::Properties& props,
                             std::string_view kind, std::string_view id);

// Non-owning attachments and `mitsuba:shape:*` overrides for a Mitsuba shape.
struct ShapeAttachments {
  mitsuba::Object* bsdf = nullptr;
  mitsuba::Object* emitter = nullptr;
  mitsuba::Object* sensor = nullptr;
  mitsuba::Object* interior = nullptr;
  mitsuba::Object* exterior = nullptr;
  std::string_view visibility = "all";
  const PluginSpecNode* shape_spec = nullptr;
};

// Sets `attachments` fields and merges `attachments.shape_spec` into `props`.
void ApplyShapeAttachments(mitsuba::Properties& props,
                           const ShapeAttachments& attachments,
                           std::string_view variant);

MI_VARIANT
class PrimTranslator {
 public:
  // Sets the "to_world" property to a static or animated transform.
  static void SetTransformProperty(mitsuba::Properties& props,
                                   const MotionTransform& transform);

  // Updates the "to_world" parameter of the object traversed by `cb`, which
  // must already hold a transform of the same kind (static or animated). The
  // caller is responsible for notifying the object of the change.
  static void SetTransformParameter(TraversalCallback& cb,
                                    const MotionTransform& transform);

  static TranslatedMaterial BuildMaterial(
      const MaterialSpec& spec,
      const TextureCache<Float, Spectrum>& texture_cache,
      const LoweredMaterialX* lowered_mtlx);

  struct TranslatedLight {
    mitsuba::ref<mitsuba::Shape<Float, Spectrum>> shape = nullptr;
    mitsuba::ref<mitsuba::Emitter<Float, Spectrum>> emitter = nullptr;
  };

  static TranslatedLight BuildLight(const LightSpec& spec);

  // Creates the `area` emitter of `spec` with `emitter_spec` overrides,
  // wrapped in an `ies` emitter if `spec` has active shaping.
  static mitsuba::ref<mitsuba::Object> CreateAreaEmitter(
      const LightSpec& spec, const PluginSpecNode& emitter_spec);

  // Updates the radiance and IES light frame of a standard USD area emitter.
  static void UpdateAreaEmitterInPlace(
      mitsuba::Emitter<Float, Spectrum>* emitter, const LightSpec& spec);

  // Updates `light_obj` in place. Pure USD lights update both transform and
  // emission parameters (except `portal`, whose cached packed scene portal data
  // requires a rebuild on transform or size changes); lights with
  // `mitsuba:emitter:*` overrides only update transforms in place (except
  // `directionalarea` and `portal`) and return false on parameter changes to
  // trigger a rebuild.
  static bool UpdateLightInPlace(mitsuba::Object* light_obj,
                                 const LightSpec& spec);

  struct TranslatedSensor {
    mitsuba::ref<mitsuba::Sensor<Float, Spectrum>> sensor = nullptr;
    bool has_camera_sampler = false;
  };

  static TranslatedSensor BuildSensor(const CameraSpec& spec,
                                      bool use_box_filter,
                                      const PluginSpecNode& sampler_spec,
                                      bool force_independent_sampler);

  // Rebuilds an `HDRFilm` to toggle RGB vs. RGBA when `film_spec` does not pin
  // an explicit format, preserving authored properties and `film.rfilter()`.
  // Returns nullptr when no rebuild is needed.
  static mitsuba::ref<mitsuba::Film<Float, Spectrum>> RebuildHdrFilmWithAlpha(
      const mitsuba::Film<Float, Spectrum>& film,
      const PluginSpecNode* film_spec, bool want_alpha,
      mitsuba::Point<uint32_t, 2> target_size);

  // Recomputes `x_fov` from `sensor->film()->size()` when `focal_length` or
  // `fov_axis` is authored in `spec.sensor_spec`. Returns true if `x_fov` was
  // written; the caller is responsible for calling `parameters_changed()`.
  static bool UpdateSensorAspectRatio(mitsuba::Sensor<Float, Spectrum>* sensor,
                                      const CameraSpec& spec);

  // Updates `sensor` in place for standard USD camera transform and intrinsic
  // parameter changes, skipping properties explicitly authored in
  // `spec.sensor_spec`. Returns false if `sensor` must be rebuilt instead.
  static bool UpdateSensorInPlace(mitsuba::Sensor<Float, Spectrum>* sensor,
                                  const CameraSpec& spec);

  // Builds a mesh from expanded per-vertex `primvars`. The primvars listed in
  // `mesh_attributes` are uploaded as vertex attributes named by
  // `MeshAttributeName`.
  static mitsuba::ref<mitsuba::Shape<Float, Spectrum>> BuildMesh(
      const std::string& id, const VtIntArray& face_indices,
      const VertexPrimvarMap& primvars,
      const MeshAttributeRequests& mesh_attributes,
      const ShapeAttachments& attachments);

  static void UpdateMeshInPlace(mitsuba::Object* mesh_obj,
                                const VtIntArray& face_indices,
                                const VertexPrimvarMap& primvars,
                                const MeshAttributeRequests& mesh_attributes,
                                HdDirtyBits dirty_bits);

  // Adds the primvars in `mesh_attributes` that exist in the expanded
  // per-vertex `primvars` to the Mitsuba mesh `mesh_obj` as vertex attributes,
  // like `BuildMesh`.
  static void AttachMeshAttributes(
      mitsuba::Object* mesh_obj, const VertexPrimvarMap& primvars,
      const MeshAttributeRequests& mesh_attributes);

  static mitsuba::ref<mitsuba::Shape<Float, Spectrum>> BuildCurves(
      const CurveSpec& spec, const ShapeAttachments& attachments);

  static mitsuba::ref<mitsuba::Shape<Float, Spectrum>> BuildParticleField(
      const ParticleFieldSpec& spec);

  static void UpdateParticleFieldInPlace(mitsuba::Shape<Float, Spectrum>* shape,
                                         const ParticleFieldSpec& spec);

  // Builds an `ellipsoids` shape holding a sphere per point of `points`, whose
  // positions and radii are transformed by the similarity transform `to_world`.
  // Without a `bsdf`, the spheres are diffuse with the per-point colors of
  // `points` (or Mitsuba's default diffuse BSDF if there are none).
  // `visibility` is the Mitsuba ray visibility.
  static mitsuba::ref<mitsuba::Shape<Float, Spectrum>> BuildPoints(
      const std::string& id, const ImplicitSurface& points,
      const ScalarAffineTransform4f& to_world, mitsuba::Object* bsdf,
      const std::string& visibility);

 private:
  // Updates a child spectrum plugin's "<name>.value" parameter (e.g.
  // "radiance", "intensity", or "irradiance") and notifies that child spectrum
  // object via `parameters_changed()` so its internal state stays opaque for
  // Dr.Jit kernel freezing and spectral upsampling coefficients are refreshed.
  // The caller remains responsible for notifying the parent emitter.
  static void SetSpectrumParameter(TraversalCallback& cb, std::string_view name,
                                   const GfVec3f& rgb);

  static mitsuba::Properties BuildLightProperties(const LightSpec& spec);

  static mitsuba::ref<mitsuba::Object> NullBsdf(std::string_view id_str = "");

  static TranslatedMaterial ParsePreviewSurface(
      const HdMaterialNetwork2& network2,
      const HdMaterialNode2& preview_surface_node,
      const TextureCache<Float, Spectrum>& texture_cache);
};

PXR_NAMESPACE_CLOSE_SCOPE
