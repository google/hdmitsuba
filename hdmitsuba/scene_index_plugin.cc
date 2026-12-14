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

// Scene-index plugins for HdMitsuba.
//
// Contents:
// - A scene index converting implicit surfaces without a native Mitsuba
//   equivalent to meshes. Spheres and cylinders are kept as implicit surfaces
//   (see implicit_surface.h).
// - A scene index publishing the motion interval (the union of all camera
//   shutter intervals) on the absolute root prim, and invalidating light
//   transforms when it changes. It also resyncs the render settings prims when
//   the active one changes.
// - A keyless API-schema adapter contributing a lazy "mitsuba" container data
//   source for authored `mitsuba:*` USD attributes on cameras, gprims, and
//   lights, and fixing *invalidation*: UsdImagingStageSceneIndex drops a
//   property change unless some adapter claims it (_ComputeDirtiedEntries has
//   no resync fallback), and a few properties hdMitsuba cares about are
//   claimed by nobody.
//
// TODO: keyless adapters cannot be scoped to a renderer. Constructing them
// loads this library -- and with it Mitsuba and Dr.Jit -- into every
// UsdImaging session, and pushes every prim onto the multi-adapter path in
// UsdImagingStageSceneIndex. A separate plugin library without the Mitsuba
// dependency would avoid both.

#include <algorithm>

#include <absl/container/flat_hash_map.h>
#include <absl/strings/match.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/strip.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/tf/registryManager.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/type.h>
#include <pxr/imaging/hd/cameraSchema.h>
#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/dataSourceLocator.h>
#include <pxr/imaging/hd/dependencyForwardingSceneIndex.h>
#include <pxr/imaging/hd/dirtyBitsTranslator.h>
#include <pxr/imaging/hd/filteringSceneIndex.h>
#include <pxr/imaging/hd/lightSchema.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/overlayContainerDataSource.h>
#include <pxr/imaging/hd/primvarsSchema.h>
#include <pxr/imaging/hd/renderSettingsSchema.h>
#include <pxr/imaging/hd/retainedDataSource.h>
#include <pxr/imaging/hd/sceneGlobalsSchema.h>
#include <pxr/imaging/hd/sceneIndexPlugin.h>
#include <pxr/imaging/hd/sceneIndexPluginRegistry.h>
#include <pxr/imaging/hd/sceneIndexPrimView.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/xformSchema.h>
#include <pxr/imaging/hdsi/implicitSurfaceSceneIndex.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/types.h>
#include <pxr/usd/usd/attribute.h>
#include <pxr/usd/usd/property.h>
#include <pxr/usd/usdGeom/camera.h>
#include <pxr/usd/usdGeom/gprim.h>
#include <pxr/usd/usdLux/lightAPI.h>
#include <pxr/usd/usdLux/tokens.h>
#include <pxr/usd/usdShade/material.h>
#include <pxr/usd/usdShade/tokens.h>
#include <pxr/usdImaging/usdImaging/apiSchemaAdapter.h>
#include <pxr/usdImaging/usdImaging/dataSourceAttribute.h>
#include <pxr/usdImaging/usdImaging/dataSourceStageGlobals.h>
#include <pxr/usdImaging/usdImaging/types.h>

#include "hdmitsuba/config.h"
#include "hdmitsuba/mesh.h"
#include "hdmitsuba/motion.h"
#include "hdmitsuba/utils.h"

#if PXR_VERSION < 2605
#error "hdmitsuba requires OpenUSD 26.05 or newer."
#endif

PXR_NAMESPACE_OPEN_SCOPE

// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    HdMitsubaPluginTokens,
    ((mitsubaNamespacePrefix, "mitsuba:"))
    (vector));
// clang-format on

// Publishes the motion interval, i.e., the union of the shutter intervals of
// all cameras, on the absolute root prim (see motion.h), and dirties shape,
// instancer, and light transforms whenever it changes. This never happens for
// scenes without motion blur, where all shutter intervals are empty.
//
// Also resyncs the render settings prims when the active one changes, since
// only that one applies (see HdMitsubaRenderSettings).
class HdMitsuba_MotionIntervalSceneIndex final
    : public HdSingleInputFilteringSceneIndexBase {
 public:
  static HdSceneIndexBaseRefPtr New(const HdSceneIndexBaseRefPtr& input_scene) {
    return TfCreateRefPtr(new HdMitsuba_MotionIntervalSceneIndex(input_scene));
  }

  HdSceneIndexPrim GetPrim(const SdfPath& prim_path) const override {
    HdSceneIndexPrim prim = _GetInputSceneIndex()->GetPrim(prim_path);
    if (prim_path.IsAbsoluteRootPath()) {
      prim.dataSource =
          HdOverlayContainerDataSource::OverlayedContainerDataSources(
              HdRetainedContainerDataSource::New(
                  HdMitsubaMotionTokens->motion_interval,
                  HdRetainedTypedSampledDataSource<GfVec2f>::New(
                      motion_interval_)),
              prim.dataSource);
    }
    return prim;
  }

  SdfPathVector GetChildPrimPaths(const SdfPath& prim_path) const override {
    return _GetInputSceneIndex()->GetChildPrimPaths(prim_path);
  }

 protected:
  explicit HdMitsuba_MotionIntervalSceneIndex(
      const HdSceneIndexBaseRefPtr& input_scene)
      : HdSingleInputFilteringSceneIndexBase(input_scene) {
    for (const SdfPath& path : HdSceneIndexPrimView(input_scene)) {
      TrackPrim(path, input_scene->GetPrim(path).primType);
    }
    UpdateMotionInterval(/*notify=*/false);
  }

  void _PrimsAdded(
      const HdSceneIndexBase& /*sender*/,
      const HdSceneIndexObserver::AddedPrimEntries& entries) override {
    for (const auto& entry : entries) {
      TrackPrim(entry.primPath, entry.primType);
    }
    _SendPrimsAdded(entries);
    UpdateMotionInterval();
  }

  void _PrimsRemoved(
      const HdSceneIndexBase& /*sender*/,
      const HdSceneIndexObserver::RemovedPrimEntries& entries) override {
    for (const auto& entry : entries) {
      absl::erase_if(shutters_, [&](const auto& kv) {
        return kv.first.HasPrefix(entry.primPath);
      });
    }
    _SendPrimsRemoved(entries);
    UpdateMotionInterval();
  }

  void _PrimsDirtied(
      const HdSceneIndexBase& /*sender*/,
      const HdSceneIndexObserver::DirtiedPrimEntries& entries) override {
    static const HdDataSourceLocatorSet shutter_locators{
        HdCameraSchema::GetShutterOpenLocator(),
        HdCameraSchema::GetShutterCloseLocator()};
    static const HdDataSourceLocator motion_samples_locator =
        HdPrimvarsSchema::GetDefaultLocator().Append(
            HdMitsubaMotionTokens->motion_samples);
    HdSceneIndexObserver::DirtiedPrimEntries extra;
    for (const auto& entry : entries) {
      if (auto it = shutters_.find(entry.primPath);
          it != shutters_.end() &&
          entry.dirtyLocators.Intersects(shutter_locators)) {
        it->second = GetShutter(entry.primPath);
      }
      if (entry.dirtyLocators.Intersects(motion_samples_locator)) {
        extra.emplace_back(entry.primPath, HdXformSchema::GetDefaultLocator());
      }
      if (entry.primPath.IsAbsoluteRootPath() &&
          entry.dirtyLocators.Intersects(
              HdSceneGlobalsSchema::GetActiveRenderSettingsPrimLocator())) {
        const HdSceneIndexBaseRefPtr& input = _GetInputSceneIndex();
        for (const SdfPath& path : HdSceneIndexPrimView(input)) {
          if (input->GetPrim(path).primType ==
              HdPrimTypeTokens->renderSettings) {
            extra.emplace_back(
                path, HdRenderSettingsSchema::GetNamespacedSettingsLocator());
          }
        }
      }
    }
    _SendPrimsDirtied(entries);
    if (!extra.empty()) _SendPrimsDirtied(extra);
    UpdateMotionInterval();
  }

 private:
  void TrackPrim(const SdfPath& path, const TfToken& prim_type) {
    if (prim_type == HdPrimTypeTokens->camera) {
      shutters_[path] = GetShutter(path);
    } else {
      shutters_.erase(path);
    }
  }

  GfVec2f GetShutter(const SdfPath& camera_path) const {
    HdCameraSchema camera = HdCameraSchema::GetFromParent(
        _GetInputSceneIndex()->GetPrim(camera_path).dataSource);
    HdDoubleDataSourceHandle open = camera.GetShutterOpen();
    HdDoubleDataSourceHandle close = camera.GetShutterClose();
    return GfVec2f(open ? open->GetTypedValue(0.0f) : 0.0,
                   close ? close->GetTypedValue(0.0f) : 0.0);
  }

  void UpdateMotionInterval(bool notify = true) {
    GfVec2f interval(0.0f);
    for (const auto& [_, s] : shutters_) {
      if (s[1] > s[0]) {
        interval = interval[1] > interval[0]
                       ? GfVec2f(std::min(interval[0], s[0]),
                                 std::max(interval[1], s[1]))
                       : s;
      }
    }
    if (interval == motion_interval_) return;
    motion_interval_ = interval;
    if (!notify) return;

    HdSceneIndexObserver::DirtiedPrimEntries dirtied = {
        {SdfPath::AbsoluteRootPath(),
         HdDataSourceLocator(HdMitsubaMotionTokens->motion_interval)}};
    const HdSceneIndexBaseRefPtr& input = _GetInputSceneIndex();
    for (const SdfPath& path : HdSceneIndexPrimView(input)) {
      const TfToken& type = input->GetPrim(path).primType;
      if (HdPrimTypeIsLight(type) || type == HdPrimTypeTokens->mesh ||
          type == HdPrimTypeTokens->sphere ||
          type == HdPrimTypeTokens->cylinder ||
          type == HdPrimTypeTokens->points ||
          type == HdPrimTypeTokens->instancer) {
        dirtied.emplace_back(path, HdXformSchema::GetDefaultLocator());
      }
    }
    _SendPrimsDirtied(dirtied);
  }

  absl::flat_hash_map<SdfPath, GfVec2f, SdfPath::Hash> shutters_;
  GfVec2f motion_interval_{0.0f};
};

// Converts implicit surfaces to meshes and publishes the motion interval.
//
// Spheres pass through as native implicit surfaces, and cylinders get their
// spine axis folded into the transform (so that they are always aligned with
// Z). All other implicit surfaces have no native Mitsuba equivalent and are
// tessellated, as is everything if HDMITSUBA_TESSELLATE_IMPLICIT_SURFACES is
// set.
class HdMitsuba_SceneIndexPlugin : public HdSceneIndexPlugin {
 protected:
  HdSceneIndexBaseRefPtr _AppendSceneIndex(
      const HdSceneIndexBaseRefPtr& input_scene,
      const HdContainerDataSourceHandle& /*input_args*/) override {
    const HdDataSourceBaseHandle to_mesh =
        HdRetainedTypedSampledDataSource<TfToken>::New(
            HdsiImplicitSurfaceSceneIndexTokens->toMesh);
    const bool tessellate_all =
        HdMitsubaConfig::GetInstance().tessellate_implicit_surfaces;
    return HdMitsuba_MotionIntervalSceneIndex::New(
        // Forwards dirtiness along declared dependencies—both from USD
        // RenderSettings attributes to the flattened `renderSettings` prim and
        // from `HdsiImplicitSurfaceSceneIndex` parameters (e.g., cube size,
        // plane dimensions, cylinder axis) to their generated mesh/xform data.
        HdDependencyForwardingSceneIndex::New(
            HdsiImplicitSurfaceSceneIndex::New(
                input_scene,
                HdRetainedContainerDataSource::New(
                    HdPrimTypeTokens->sphere,
                    tessellate_all ? to_mesh : HdDataSourceBaseHandle(),
                    HdPrimTypeTokens->cube, to_mesh, HdPrimTypeTokens->cone,
                    to_mesh, HdPrimTypeTokens->cylinder,
                    tessellate_all
                        ? to_mesh
                        : HdRetainedTypedSampledDataSource<TfToken>::New(
                              HdsiImplicitSurfaceSceneIndexTokens
                                  ->axisToTransform),
                    HdPrimTypeTokens->capsule, to_mesh, HdPrimTypeTokens->plane,
                    to_mesh))));
  }
};

// Helpers only: the registered classes must stay at namespace scope so their
// demangled type names match the plugInfo.json keys.
namespace {

class HdMitsubaAttributesDataSource final : public HdContainerDataSource {
 public:
  HD_DECLARE_DATASOURCE(HdMitsubaAttributesDataSource);

  TfTokenVector GetNames() override {
    TfTokenVector names;
    for (const UsdProperty& prop : prim_.GetAuthoredPropertiesInNamespace(
             HdMitsubaPluginTokens->mitsubaNamespacePrefix.GetString())) {
      if (UsdAttribute attr = prop.As<UsdAttribute>();
          attr && attr.HasAuthoredValue()) {
        names.push_back(prop.GetName());
      }
    }
    return names;
  }

  HdDataSourceBaseHandle Get(const TfToken& name) override {
    if (!absl::StartsWith(
            name.GetString(),
            HdMitsubaPluginTokens->mitsubaNamespacePrefix.GetString())) {
      return nullptr;
    }
    UsdAttribute attr = prim_.GetAttribute(name);
    if (!attr || !attr.HasAuthoredValue()) {
      return nullptr;
    }
    HdDataSourceBaseHandle attribute_source = UsdImagingDataSourceAttributeNew(
        attr, stage_globals_, prim_.GetPath(), time_varying_locator_);
    if (!attribute_source) {
      return nullptr;
    }
    TfToken role = attr.GetRoleName();
    if (!attr.GetTypeName().IsArray() && (role == SdfValueRoleNames->Point ||
                                          role == SdfValueRoleNames->Vector ||
                                          role == SdfValueRoleNames->Normal)) {
      bool is_typed_value = false;
      std::string_view stem = name.GetString();
      if (absl::ConsumeSuffix(&stem, ":value")) {
        VtValue sibling_type;
        if (UsdAttribute type_attr =
                prim_.GetAttribute(TfToken(absl::StrCat(stem, ":type")));
            type_attr && type_attr.Get(&sibling_type)) {
          std::string type_name = ExtractStringOrToken(sibling_type);
          is_typed_value = (type_name == "vector" || type_name == "rgb");
        }
      }
      if (!is_typed_value) {
        return HdRetainedContainerDataSource::New(
            HdMitsubaUtilsTokens->type,
            HdRetainedTypedSampledDataSource<TfToken>::New(
                HdMitsubaPluginTokens->vector),
            HdMitsubaUtilsTokens->value, attribute_source);
      }
    }
    return attribute_source;
  }

 private:
  HdMitsubaAttributesDataSource(
      const UsdPrim& prim,
      const UsdImagingDataSourceStageGlobals& stage_globals,
      const HdDataSourceLocator& time_varying_locator)
      : prim_(prim),
        stage_globals_(stage_globals),
        time_varying_locator_(time_varying_locator) {}

  UsdPrim prim_;
  const UsdImagingDataSourceStageGlobals& stage_globals_;
  HdDataSourceLocator time_varying_locator_;
};

HdDataSourceLocator MitsubaTargetLocator(const UsdPrim& prim) {
  if (prim.IsA<UsdGeomCamera>()) {
    return HdCameraSchema::GetDefaultLocator();
  }
  if (prim.IsA<UsdGeomGprim>()) {
    return HdDataSourceLocator(HdMitsubaUtilsTokens->mitsuba);
  }
  if (prim.HasAPI<UsdLuxLightAPI>()) {
    return HdLightSchema::GetDefaultLocator();
  }
  return HdDataSourceLocator();
}

}  // namespace

// Contributes the lazy "mitsuba" container data source and covers invalidation
// gaps for `mitsuba:*`, treatAsPoint/treatAsLine, and material outputs.
// Being keyless, this runs for every prim of every stage in the process -- see
// the TODO at the top of the file.
class HdMitsuba_APISchemaAdapter : public UsdImagingAPISchemaAdapter {
 public:
  HdContainerDataSourceHandle GetImagingSubprimData(
      const UsdPrim& prim, const TfToken& subprim,
      const TfToken& applied_instance_name,
      const UsdImagingDataSourceStageGlobals& stage_globals) override {
    if (!subprim.IsEmpty() || !applied_instance_name.IsEmpty()) {
      return nullptr;
    }
    HdDataSourceLocator locator = MitsubaTargetLocator(prim);
    if (locator.IsEmpty()) {
      return nullptr;
    }
    return HdRetainedContainerDataSource::New(
        HdMitsubaUtilsTokens->mitsuba,
        HdMitsubaAttributesDataSource::New(prim, stage_globals, locator));
  }

  HdDataSourceLocatorSet InvalidateImagingSubprim(
      const UsdPrim& prim, const TfToken& subprim,
      const TfToken& applied_instance_name, const TfTokenVector& properties,
      const UsdImagingPropertyInvalidationType /*invalidation_type*/) override {
    if (!subprim.IsEmpty() || !applied_instance_name.IsEmpty()) {
      return {};
    }

    HdDataSourceLocatorSet result;
    for (const TfToken& prop : properties) {
      // Name test first: cheap, and keeps the schema lookups off the path
      // taken by the vast majority of prims, which match nothing here.
      if (prop == UsdLuxTokens->treatAsPoint ||
          prop == UsdLuxTokens->treatAsLine ||
          prop == HdMitsubaUtilsTokens->visibility) {
        if (prim.HasAPI<UsdLuxLightAPI>()) {
          // The LightAPI adapter only claims `inputs:*` and `light:*`.
          result.insert(HdLightSchema::GetDefaultLocator());
        }
      } else if (absl::StartsWith(prop.GetString(),
                                  HdMitsubaPluginTokens->mitsubaNamespacePrefix
                                      .GetString())) {
        if (HdDataSourceLocator locator = MitsubaTargetLocator(prim);
            !locator.IsEmpty()) {
          if (locator != HdDataSourceLocator(HdMitsubaUtilsTokens->mitsuba)) {
            result.insert(locator);
          }
          result.insert(
              HdDataSourceLocator(HdMitsubaUtilsTokens->mitsuba, prop));
        }
      } else if (absl::StartsWith(prop.GetString(),
                                  UsdShadeTokens->outputs.GetString()) &&
                 prim.IsA<UsdShadeMaterial>()) {
        // The material adapter claims any output it can still see via
        // GetOutputs(); this only adds the case of one being *removed*.
        result.insert(HdMaterialSchema::GetDefaultLocator());
      }
    }
    return result;
  }
};

TF_REGISTRY_FUNCTION(TfType) {
  HdSceneIndexPluginRegistry::Define<HdMitsuba_SceneIndexPlugin>();
  TfType::Define<HdMitsuba_APISchemaAdapter,
                 TfType::Bases<UsdImagingAPISchemaAdapter>>()
      .SetFactory<
          UsdImagingAPISchemaAdapterFactory<HdMitsuba_APISchemaAdapter>>();

  // Mesh lights and custom `mitsuba:*` attributes are carried on shape rprims
  // via data sources that the built-in rprim translator has no mapping for.
  // Custom translators run in addition to the built-ins, so only the forward
  // direction needs filling in.
  auto noop_reverse = [](const HdDirtyBits, HdDataSourceLocatorSet*) {};
  auto translate_mitsuba_params = [](const HdDataSourceLocatorSet& set,
                                     HdDirtyBits* bits) {
    if (set.Intersects(HdDataSourceLocator(HdMitsubaUtilsTokens->mitsuba))) {
      *bits |= kDirtyMitsubaParams;
    }
  };
  HdDirtyBitsTranslator::RegisterTranslatorsForCustomRprimType(
      HdPrimTypeTokens->mesh,
      [translate_mitsuba_params](const HdDataSourceLocatorSet& set,
                                 HdDirtyBits* bits) {
        if (set.Intersects(HdLightSchema::GetDefaultLocator())) {
          *bits |= HdMitsubaMesh::DirtyLight;
        }
        translate_mitsuba_params(set, bits);
      },
      noop_reverse);
  for (const TfToken& rprim_type :
       {HdPrimTypeTokens->sphere, HdPrimTypeTokens->cylinder,
        HdPrimTypeTokens->basisCurves}) {
    HdDirtyBitsTranslator::RegisterTranslatorsForCustomRprimType(
        rprim_type, translate_mitsuba_params, noop_reverse);
  }
}

TF_REGISTRY_FUNCTION(HdSceneIndexPlugin) {
  HdSceneIndexPluginRegistry::GetInstance().RegisterSceneIndexForRenderer(
      "Mitsuba", TfToken("HdMitsuba_SceneIndexPlugin"),
      /* inputArgs = */ nullptr, /* insertionPhase = */ 0,
      HdSceneIndexPluginRegistry::InsertionOrderAtStart);
}

PXR_NAMESPACE_CLOSE_SCOPE
