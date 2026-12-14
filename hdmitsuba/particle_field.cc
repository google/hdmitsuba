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

#include "hdmitsuba/particle_field.h"

#include <utility>

#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quath.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/primvarSchema.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usdVol/tokens.h>

#include "hdmitsuba/render_param.h"
#include "hdmitsuba/scene_manager.h"
#include "hdmitsuba/spec_types.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

HdMitsubaParticleField::HdMitsubaParticleField(const SdfPath& id)
    : HdRprim(id) {}

HdDirtyBits HdMitsubaParticleField::GetInitialDirtyBitsMask() const {
  return HdChangeTracker::DirtyPrimvar | HdChangeTracker::DirtyTransform |
         HdChangeTracker::DirtyVisibility;
}

const TfTokenVector& HdMitsubaParticleField::GetBuiltinPrimvarNames() const {
  static const TfTokenVector primvar_names = {
      UsdVolTokens->positions,
      UsdVolTokens->scales,
      UsdVolTokens->orientations,
      UsdVolTokens->opacities,
      UsdVolTokens->radianceSphericalHarmonicsCoefficients,
      UsdVolTokens->radianceSphericalHarmonicsDegree};
  return primvar_names;
}

void HdMitsubaParticleField::Sync(HdSceneDelegate* sceneDelegate,
                                  HdRenderParam* renderParam,
                                  HdDirtyBits* dirtyBits,
                                  const TfToken& /*reprToken*/) {
  if (*dirtyBits == HdChangeTracker::Clean) return;

  const SdfPath& id = GetId();
  HdContainerDataSourceHandle prim_source =
      GetPrimDataSource(sceneDelegate, id);

  // 1. Visibility & Transform
  const bool visible = GetPrimVisible(prim_source);
  if ((*dirtyBits & HdChangeTracker::DirtyVisibility) && visible) {
    *dirtyBits |= HdChangeTracker::AllDirty;
  }
  if (!visible) {
    auto* mitsuba_render_param =
        static_cast<HdMitsubaRenderParam*>(renderParam);
    RemoveFromScene(mitsuba_render_param->GetScene());
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }

  const size_t previous_count = points_.size();
  const size_t previous_sh_size = sh_coeffs_.size();

  // "geometry" is what the plugin packs into its "data" parameter; SH coeffs
  // can be swapped without re-deriving the proxy mesh, while opacities trigger
  // proxy mesh recomputation when adaptive extent clamping is active.
  bool geometry_dirty = false;
  bool opacities_dirty = false;
  bool sh_dirty = false;

  if (HdChangeTracker::IsTransformDirty(*dirtyBits, id)) {
    transform_ = GetPrimTransform(prim_source);
    geometry_dirty = sh_dirty = true;  // SH is baked in world space.
  }

  // 2. Primvars — Open the /primvars container ONCE
  if (auto primvars_schema = HdPrimvarsSchema::GetFromParent(prim_source)) {
    // Hydra raises the coarse DirtyPrimvar bit, so every primvar reads as
    // dirty whenever any single one of them changes. Comparing against the
    // cached copy is what actually tells geometry edits apart from attribute
    // edits - and that distinction is worth an array compare here, because it
    // decides whether the plugin has to re-derive its proxy mesh.
    auto fetch_primvar = [&](const TfToken& name, auto& target,
                             bool& dirty_flag) {
      using T = std::decay_t<decltype(target)>;
      if (!HdChangeTracker::IsPrimvarDirty(*dirtyBits, id, name)) {
        return;
      }
      // Blocked or removed primvars reset the cached value.
      T typed{};
      if (auto value_ds = primvars_schema.GetPrimvar(name).GetPrimvarValue()) {
        // UsdImaging serves the half `*h` attributes under the float primvar
        // names. Vt casts half arrays to float, except for quaternions.
        VtValue value = value_ds->GetValue(0.0f);
        if (value.IsHolding<VtQuathArray>()) {
          const auto& quats = value.UncheckedGet<VtQuathArray>();
          value = VtQuatfArray(quats.cbegin(), quats.cend());
        }
        value.Cast<T>();
        typed = value.GetWithDefault<T>();
      }
      if (typed == target) {
        return;
      }
      target = std::move(typed);
      dirty_flag = true;
    };

    fetch_primvar(UsdVolTokens->positions, points_, geometry_dirty);
    fetch_primvar(UsdVolTokens->scales, scales_, geometry_dirty);
    fetch_primvar(UsdVolTokens->orientations, orientations_, geometry_dirty);
    fetch_primvar(UsdVolTokens->opacities, opacities_, opacities_dirty);
    fetch_primvar(UsdVolTokens->radianceSphericalHarmonicsCoefficients,
                  sh_coeffs_, sh_dirty);
    fetch_primvar(UsdVolTokens->radianceSphericalHarmonicsDegree, sh_degree_,
                  sh_dirty);
  }

  if (in_scene_ && !geometry_dirty && !opacities_dirty && !sh_dirty) {
    *dirtyBits = HdChangeTracker::Clean;
    return;
  }

  // The proxy mesh and the attribute buffers are sized from the particle count
  // and the SH layout, so a change to either (or invalid primvar sizes) has to
  // go through a full rebuild. Anything else can be pushed into the existing
  // shape.
  const bool needs_rebuild = !in_scene_ || points_.size() != previous_count ||
                             sh_coeffs_.size() != previous_sh_size ||
                             scales_.size() != points_.size() ||
                             orientations_.size() != points_.size() ||
                             opacities_.size() != points_.size();

  // 3. Scene Sync
  auto* mitsuba_render_param = static_cast<HdMitsubaRenderParam*>(renderParam);
  SceneManager* scene_manager = mitsuba_render_param->GetScene();

  ParticleFieldSpec spec;
  spec.id = id;
  spec.transform = transform_;
  spec.points = points_;
  spec.scales = scales_;
  spec.orientations = orientations_;
  spec.opacities = opacities_;
  spec.sh_coeffs = sh_coeffs_;
  spec.sh_degree = sh_degree_;
  spec.needs_rebuild = needs_rebuild;
  spec.geometry_dirty = geometry_dirty;
  spec.opacities_dirty = opacities_dirty;
  spec.sh_dirty = sh_dirty;
  scene_manager->SyncParticleField(std::move(spec));
  in_scene_ = true;

  *dirtyBits = HdChangeTracker::Clean;
}

void HdMitsubaParticleField::Finalize(HdRenderParam* renderParam) {
  RemoveFromScene(static_cast<HdMitsubaRenderParam*>(renderParam)->GetScene());
}

void HdMitsubaParticleField::RemoveFromScene(SceneManager* scene) {
  if (std::exchange(in_scene_, false)) {
    scene->RemoveShape(GetId());
  }
}

HdDirtyBits HdMitsubaParticleField::_PropagateDirtyBits(
    HdDirtyBits bits) const {
  return bits;
}

void HdMitsubaParticleField::_InitRepr(const TfToken& /*reprToken*/,
                                       HdDirtyBits* /*dirtyBits*/) {}

PXR_NAMESPACE_CLOSE_SCOPE
