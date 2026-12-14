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

#include "hdmitsuba/render_delegate.h"

#include <memory>
#include <string>
#include <utility>

#include <absl/base/no_destructor.h>
#include <absl/container/flat_hash_map.h>
#include <absl/strings/match.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/dictionary.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/aov.h>
#include <pxr/imaging/hd/bprim.h>
#include <pxr/imaging/hd/driver.h>
#include <pxr/imaging/hd/extComputation.h>
#include <pxr/imaging/hd/instancer.h>
#include <pxr/imaging/hd/perfLog.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/resourceRegistry.h>
#include <pxr/imaging/hd/rprim.h>
#include <pxr/imaging/hd/rprimCollection.h>
#include <pxr/imaging/hd/sprim.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/imaging/hgi/hgi.h>
#include <pxr/imaging/hgi/tokens.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/camera.h"
#include "hdmitsuba/config.h"
#include "hdmitsuba/curves.h"
#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/implicit_surface.h"
#include "hdmitsuba/instancer.h"
#include "hdmitsuba/light.h"
#include "hdmitsuba/material.h"
#include "hdmitsuba/mesh.h"
#include "hdmitsuba/particle_field.h"
#include "hdmitsuba/render_buffer.h"
#include "hdmitsuba/render_param.h"
#include "hdmitsuba/render_pass.h"
#include "hdmitsuba/render_settings.h"
#include "hdmitsuba/scene_manager.h"

PXR_NAMESPACE_OPEN_SCOPE

TF_DEFINE_PUBLIC_TOKENS(HdMitsubaRenderSettingsTokens,
                        HDMITSUBA_RENDER_SETTINGS_TOKENS);

const TfTokenVector& HdMitsubaRenderDelegate::GetSupportedRprimTypes() const {
  static const absl::NoDestructor<TfTokenVector> kSupportedRprimTypes(
      HdMitsubaConfig::GetInstance().tessellate_implicit_surfaces
          ? TfTokenVector{HdPrimTypeTokens->mesh, HdPrimTypeTokens->basisCurves,
                          HdPrimTypeTokens->particleField,
                          HdPrimTypeTokens->points}
          : TfTokenVector{HdPrimTypeTokens->mesh, HdPrimTypeTokens->basisCurves,
                          HdPrimTypeTokens->particleField,
                          HdPrimTypeTokens->sphere, HdPrimTypeTokens->cylinder,
                          HdPrimTypeTokens->points});
  return *kSupportedRprimTypes;
}

const TfTokenVector& HdMitsubaRenderDelegate::GetSupportedSprimTypes() const {
  static const absl::NoDestructor<TfTokenVector> kSupportedSprimTypes({
      HdPrimTypeTokens->camera,
      HdPrimTypeTokens->sphereLight,
      HdPrimTypeTokens->domeLight,
      HdPrimTypeTokens->distantLight,
      HdPrimTypeTokens->rectLight,
      HdPrimTypeTokens->diskLight,
      HdPrimTypeTokens->cylinderLight,
      HdPrimTypeTokens->material,
      HdPrimTypeTokens->extComputation,
  });
  return *kSupportedSprimTypes;
}

const TfTokenVector& HdMitsubaRenderDelegate::GetSupportedBprimTypes() const {
  static const absl::NoDestructor<TfTokenVector> kSupportedBprimTypes({
      HdPrimTypeTokens->renderBuffer,
      HdPrimTypeTokens->renderSettings,
  });
  return *kSupportedBprimTypes;
}

HdMitsubaRenderDelegate::HdMitsubaRenderDelegate()
    : HdMitsubaRenderDelegate(HdRenderSettingsMap()) {}

HdMitsubaRenderDelegate::HdMitsubaRenderDelegate(
    const HdRenderSettingsMap& settingsMap)
    : HdRenderDelegate(settingsMap) {
  // Initialize the settings and settings descriptors.
  const HdMitsubaConfig& config = HdMitsubaConfig::GetInstance();
  setting_descriptors_ = {
      {"Variant", HdMitsubaRenderSettingsTokens->variant,
       VtValue(config.variant)},
      {"Samples Per Pixel", HdMitsubaRenderSettingsTokens->sampler_sample_count,
       VtValue(kDefaultSampleCount)},
      {"Seed", HdMitsubaRenderSettingsTokens->seed, VtValue(0)},
      {"Interactive Samples Per Pass",
       HdMitsubaRenderSettingsTokens->interactive_samples_per_pass, VtValue(1)},
      {"Interactive Downsample Factor",
       HdMitsubaRenderSettingsTokens->interactive_downsample,
       VtValue(kDefaultInteractiveDownsample)},
      {"Integrator Type", HdMitsubaRenderSettingsTokens->integrator_type,
       VtValue(std::string("path"))},
      {"Max Path Depth", HdMitsubaRenderSettingsTokens->integrator_max_depth,
       VtValue(kDefaultInteractiveMaxDepth)},
      {"Russian Roulette Depth",
       HdMitsubaRenderSettingsTokens->integrator_rr_depth, VtValue(5)},
      {"Sampler Type", HdMitsubaRenderSettingsTokens->sampler_type,
       VtValue(std::string("independent"))},
      {"Enable Interactive Mode", HdRenderSettingsTokens->enableInteractive,
       VtValue(true)},
      {"Enable Kernel Freezing",
       HdMitsubaRenderSettingsTokens->use_kernel_freezing,
       VtValue(config.use_kernel_freezing)},
      {"Enable Denoising (OptiX on CUDA, OIDN on Metal/CPU)",
       HdMitsubaRenderSettingsTokens->denoise, VtValue(false)},
  };
  _PopulateDefaultSettings(setting_descriptors_);

  current_variant_ = GetRenderSetting(HdMitsubaRenderSettingsTokens->variant)
                         .Cast<std::string>()
                         .GetWithDefault<std::string>(config.variant);
  scene_impl_ = SceneManager::CreateSceneManager(current_variant_);
  render_param_ = std::make_unique<HdMitsubaRenderParam>(scene_impl_);
  settings_dirty_ = true;
  for (const auto& [key, _] : settingsMap) {
    delegate_settings_.insert(key);
  }
}

HdMitsubaRenderDelegate::~HdMitsubaRenderDelegate() = default;

HdRprim* HdMitsubaRenderDelegate::CreateRprim(const TfToken& typeId,
                                              const SdfPath& rprimId) {
  TF_DEBUG(HDMITSUBA_LIFECYCLE)
      .Msg("CreateRprim: %s %s\n", rprimId.GetText(), typeId.GetText());
  if (typeId == HdPrimTypeTokens->mesh) {
    return new HdMitsubaMesh(rprimId);
  } else if (typeId == HdPrimTypeTokens->basisCurves) {
    return new HdMitsubaCurves(rprimId);
  } else if (typeId == HdPrimTypeTokens->particleField) {
    return new HdMitsubaParticleField(rprimId);
  } else if (typeId == HdPrimTypeTokens->sphere ||
             typeId == HdPrimTypeTokens->cylinder ||
             typeId == HdPrimTypeTokens->points) {
    return new HdMitsubaImplicitSurface(rprimId, typeId);
  }
  return nullptr;
}

void HdMitsubaRenderDelegate::DestroyRprim(HdRprim* rPrim) { delete rPrim; }

HdSprim* HdMitsubaRenderDelegate::CreateSprim(const TfToken& typeId,
                                              const SdfPath& sprimId) {
  TF_DEBUG(HDMITSUBA_LIFECYCLE)
      .Msg("CreateSprim: %s %s\n", sprimId.GetText(), typeId.GetText());
  if (typeId == HdPrimTypeTokens->camera) {
    return new HdMitsubaCamera(sprimId);
  } else if (typeId == HdPrimTypeTokens->sphereLight ||
             typeId == HdPrimTypeTokens->domeLight ||
             typeId == HdPrimTypeTokens->distantLight ||
             typeId == HdPrimTypeTokens->rectLight ||
             typeId == HdPrimTypeTokens->diskLight ||
             typeId == HdPrimTypeTokens->cylinderLight) {
    return new HdMitsubaLight(sprimId, typeId);
  } else if (typeId == HdPrimTypeTokens->material) {
    return new HdMitsubaMaterial(sprimId);
  } else if (typeId == HdPrimTypeTokens->extComputation) {
    return new HdExtComputation(sprimId);
  }
  return nullptr;
}

void HdMitsubaRenderDelegate::DestroySprim(HdSprim* sPrim) { delete sPrim; }

HdBprim* HdMitsubaRenderDelegate::CreateBprim(const TfToken& typeId,
                                              const SdfPath& bprimId) {
  TF_DEBUG(HDMITSUBA_LIFECYCLE)
      .Msg("CreateBprim: %s %s\n", bprimId.GetText(), typeId.GetText());
  if (typeId == HdPrimTypeTokens->renderBuffer) {
    return new HdMitsubaRenderBuffer(bprimId, hgi_);
  } else if (typeId == HdPrimTypeTokens->renderSettings) {
    return new HdMitsubaRenderSettings(bprimId, this);
  }
  return nullptr;
}

void HdMitsubaRenderDelegate::DestroyBprim(HdBprim* bPrim) { delete bPrim; }

void HdMitsubaRenderDelegate::SetDrivers(const HdDriverVector& drivers) {
  hgi_ = nullptr;
  for (const HdDriver* driver : drivers) {
    if (driver->name == HgiTokens->renderDriver &&
        driver->driver.IsHolding<Hgi*>()) {
      hgi_ = driver->driver.UncheckedGet<Hgi*>();
    }
  }
}

HdRenderPassSharedPtr HdMitsubaRenderDelegate::CreateRenderPass(
    HdRenderIndex* index, const HdRprimCollection& collection) {
  return std::make_shared<HdMitsubaRenderPass>(index, collection);
}

HdInstancer* HdMitsubaRenderDelegate::CreateInstancer(HdSceneDelegate* delegate,
                                                      const SdfPath& id) {
  return new HdMitsubaInstancer(delegate, id);
}

void HdMitsubaRenderDelegate::DestroyInstancer(HdInstancer* instancer) {
  delete instancer;
}

HdRenderParam* HdMitsubaRenderDelegate::GetRenderParam() const {
  return render_param_.get();
}

HdResourceRegistrySharedPtr HdMitsubaRenderDelegate::GetResourceRegistry()
    const {
  return nullptr;
}

HdSprim* HdMitsubaRenderDelegate::CreateFallbackSprim(const TfToken& typeId) {
  return CreateSprim(typeId, SdfPath(typeId.GetString() + "_fallback"));
}

HdBprim* HdMitsubaRenderDelegate::CreateFallbackBprim(const TfToken& typeId) {
  TF_DEBUG(HDMITSUBA_LIFECYCLE)
      .Msg("CreateFallbackBprim: %s\n", typeId.GetText());
  if (typeId == HdPrimTypeTokens->renderBuffer) {
    return new HdMitsubaRenderBuffer(SdfPath(), hgi_);
  }
  return nullptr;
}

void HdMitsubaRenderDelegate::Update() {
  HdRenderDelegate::Update();
  render_param_->ResetResolverCache();
}

void HdMitsubaRenderDelegate::CommitResources(HdChangeTracker* /*tracker*/) {
  ScopedResolverCache resolver_cache(render_param_->TakeResolverCache());

  recent_delegate_settings_.clear();
  if (!HasPendingSettings()) {
    scene_impl_->CommitResources();
    return;
  }

  std::string target_variant =
      ResolveSetting(HdMitsubaRenderSettingsTokens->variant)
          .Cast<std::string>()
          .GetWithDefault<std::string>(HdMitsubaConfig::GetInstance().variant);
  if (!target_variant.empty() && current_variant_ != target_variant) {
    TF_DEBUG(HDMITSUBA_LIFECYCLE)
        .Msg(
            "Mitsuba variant changed from '%s' to '%s'. Recreating "
            "SceneManager.\n",
            current_variant_.c_str(), target_variant.c_str());
    auto new_scene = SceneManager::CreateSceneManager(target_variant);
    new_scene->TransferSpecsFrom(*scene_impl_);
    scene_impl_ = std::move(new_scene);
    render_param_->SetScene(scene_impl_);
    current_variant_ = target_variant;
  }

  VtDictionary namespaced_settings;
  auto add_setting = [&](const TfToken& key) {
    // Only forward integrator depth descriptors when explicitly authored so
    // non-depth integrators (e.g. `direct`, `aov`) do not warn on unused keys
    // and batch renders keep Mitsuba's native unlimited depth; `SceneManager`
    // applies `kDefaultInteractiveMaxDepth` to depth integrators in interactive
    // mode.
    if ((key == HdMitsubaRenderSettingsTokens->integrator_max_depth ||
         key == HdMitsubaRenderSettingsTokens->integrator_rr_depth) &&
        delegate_settings_.count(key) == 0 &&
        prim_settings_.find(key.GetString()) == prim_settings_.end()) {
      return;
    }
    if (VtValue value = ResolveSetting(key); !value.IsEmpty()) {
      namespaced_settings[key.GetString()] = std::move(value);
    }
  };
  for (const auto& [key, _] : prim_settings_) {
    add_setting(TfToken(key));
  }
  for (const auto& desc : setting_descriptors_) {
    add_setting(desc.key);
  }
  for (const auto& [key, _] : _settingsMap) {
    if (absl::StartsWith(key.GetString(), "mitsuba:")) {
      add_setting(key);
    }
  }

  scene_impl_->UpdateNamespacedSettings(namespaced_settings);
  last_settings_version_ = GetRenderSettingsVersion();
  settings_dirty_ = false;

  scene_impl_->CommitResources();
}

void HdMitsubaRenderDelegate::SetRenderSetting(const TfToken& key,
                                               const VtValue& value) {
  HdRenderDelegate::SetRenderSetting(key, value);
  // An empty value unsets the setting.
  settings_dirty_ |= value.IsEmpty() ? delegate_settings_.erase(key) > 0
                                     : delegate_settings_.insert(key).second;
  if (!value.IsEmpty()) recent_delegate_settings_.insert(key);
}

void HdMitsubaRenderDelegate::SyncPrimSettings(
    const SdfPath& prim_id, const VtDictionary& namespaced_settings) {
  for (const auto& [key, value] : prim_settings_) {
    auto it = namespaced_settings.find(key);
    if ((it == namespaced_settings.end() || it->second != value) &&
        recent_delegate_settings_.count(TfToken(key)) == 0) {
      delegate_settings_.erase(TfToken(key));
    }
  }
  active_settings_prim_ = prim_id;
  prim_settings_ = namespaced_settings;
  settings_dirty_ = true;
}

void HdMitsubaRenderDelegate::ClearPrimSettings(const SdfPath& prim_id) {
  if (active_settings_prim_ != prim_id) {
    return;
  }
  active_settings_prim_ = SdfPath();
  prim_settings_.clear();
  settings_dirty_ = true;
}

VtValue HdMitsubaRenderDelegate::ResolveSetting(const TfToken& key) const {
  if (delegate_settings_.count(key) > 0) {
    return GetRenderSetting(key);
  }
  if (auto it = prim_settings_.find(key.GetString());
      it != prim_settings_.end()) {
    return it->second;
  }
  for (const auto& desc : setting_descriptors_) {
    if (desc.key == key) return desc.defaultValue;
  }
  return VtValue();
}

VtDictionary HdMitsubaRenderDelegate::GetRenderStats() const {
  VtDictionary stats;
  stats[HdPerfTokens->numCompletedSamples.GetString()] =
      scene_impl_->GetCurrentSampleCount();
  stats["totalSamples"] = scene_impl_->GetTargetSampleCount();
  return stats;
}

TfTokenVector HdMitsubaRenderDelegate::GetMaterialRenderContexts() const {
  return PXR_NS::GetMaterialRenderContexts();
}

TfToken HdMitsubaRenderDelegate::GetMaterialBindingPurpose() const {
  return HdTokens->full;
}

TfTokenVector HdMitsubaRenderDelegate::GetRenderSettingsNamespaces() const {
  return {TfToken("mitsuba")};
}

bool HdMitsubaRenderDelegate::IsParallelSyncEnabled(
    const TfToken& primType) const {
  return primType == HdPrimTypeTokens->material ||
         primType == HdPrimTypeTokens->camera ||
         primType == HdPrimTypeTokens->renderBuffer ||
         HdPrimTypeIsLight(primType) ||
         HdRenderDelegate::IsParallelSyncEnabled(primType);
}

const MitsubaAovSpec* FindMitsubaAovSpec(const TfToken& name) {
  static const absl::NoDestructor<
      absl::flat_hash_map<TfToken, MitsubaAovSpec, TfToken::HashFunctor>>
      kAovSpecs({
          {HdAovTokens->color,
           {"", HdFormatFloat32Vec4, VtValue(GfVec4f(0.0f)), {}}},
          {TfToken("raw"),
           {"", HdFormatFloat32Vec3, VtValue(GfVec3f(0.0f)), {}}},
          {HdAovTokens->depth,
           {"depth:depth", HdFormatFloat32, VtValue(1.0f), {"depth.T"}}},
          {HdAovTokens->primId,
           {"shape_index:shape_index",
            HdFormatInt32,
            VtValue(-1),
            {"shape_index.I"}}},
          {TfToken("shape_index"),
           {"shape_index:shape_index",
            HdFormatInt32,
            VtValue(-1),
            {"shape_index.I"}}},
          {HdAovTokens->elementId,
           {"prim_index:prim_index",
            HdFormatInt32,
            VtValue(-1),
            {"prim_index.I"}}},
          {TfToken("prim_index"),
           {"prim_index:prim_index",
            HdFormatInt32,
            VtValue(-1),
            {"prim_index.I"}}},
          {HdAovTokens->instanceId,
           {"shape_index:shape_index",
            HdFormatInt32,
            VtValue(-1),
            {"shape_index.I"}}},
          {HdAovTokens->normal,
           {"sh_normal:sh_normal",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"sh_normal.X", "sh_normal.Y", "sh_normal.Z"}}},
          {TfToken("sh_normal"),
           {"sh_normal:sh_normal",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"sh_normal.X", "sh_normal.Y", "sh_normal.Z"}}},
          {TfToken("geo_normal"),
           {"geo_normal:geo_normal",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"geo_normal.X", "geo_normal.Y", "geo_normal.Z"}}},
          {TfToken("position"),
           {"position:position",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"position.X", "position.Y", "position.Z"}}},
          {TfToken("albedo"),
           {"albedo:albedo",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"albedo.R", "albedo.G", "albedo.B"}}},
          {TfToken("diffuse_albedo"),
           {"diffuse_albedo:diffuse_albedo",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"diffuse_albedo.R", "diffuse_albedo.G", "diffuse_albedo.B"}}},
          {TfToken("specular_reflectance"),
           {"specular_reflectance:specular_reflectance",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"specular_reflectance.R", "specular_reflectance.G",
             "specular_reflectance.B"}}},
          {TfToken("specular_transmittance"),
           {"specular_transmittance:specular_transmittance",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"specular_transmittance.R", "specular_transmittance.G",
             "specular_transmittance.B"}}},
          {TfToken("roughness"),
           {"roughness:roughness",
            HdFormatFloat32,
            VtValue(0.0f),
            {"roughness.Y"}}},
          {TfToken("dp_du"),
           {"dp_du:dp_du",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"dp_du.X", "dp_du.Y", "dp_du.Z"}}},
          {TfToken("dp_dv"),
           {"dp_dv:dp_dv",
            HdFormatFloat32Vec3,
            VtValue(GfVec3f(0.0f, 0.0f, 0.0f)),
            {"dp_dv.X", "dp_dv.Y", "dp_dv.Z"}}},
          {TfToken("uv"),
           {"uv:uv",
            HdFormatFloat32Vec2,
            VtValue(GfVec2f(0.0f, 0.0f)),
            {"uv.U", "uv.V"}}},
      });
  auto it = kAovSpecs->find(name);
  return it != kAovSpecs->end() ? &it->second : nullptr;
}

HdAovDescriptor HdMitsubaRenderDelegate::GetDefaultAovDescriptor(
    const TfToken& name) const {
  if (const MitsubaAovSpec* spec = FindMitsubaAovSpec(name)) {
    return HdAovDescriptor(spec->format, false, spec->clear_value);
  }
  return HdAovDescriptor();
}

HdRenderSettingDescriptorList
HdMitsubaRenderDelegate::GetRenderSettingDescriptors() const {
  return setting_descriptors_;
}

PXR_NAMESPACE_CLOSE_SCOPE
