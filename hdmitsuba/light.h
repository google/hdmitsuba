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
#include <tuple>

#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/imaging/hd/dataSource.h>
#include <pxr/imaging/hd/light.h>
#include <pxr/imaging/hd/renderDelegate.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/spec_types.h"

PXR_NAMESPACE_OPEN_SCOPE

class SceneManager;

// Returns the unnormalized emission (`color`, tinted by `colorTemperature` if
// enabled, times `diffuse * intensity * 2^exposure`) in the `HdLightSchema`
// container of a light.
GfVec3f GetLightBaseEmission(
    const HdContainerDataSourceHandle& light_container);

// Returns the UsdLuxShapingAPI parameters (`inputs:shaping:*`) in the
// `HdLightSchema` container of light `id`, with an empty `ies_file_path` if the
// IES profile is unset or cannot be resolved (with a warning in the latter
// case).
ShapingSpec GetShapingSpec(const HdContainerDataSourceHandle& light_container,
                           const SdfPath& id);

class HdMitsubaLight final : public HdLight {
 public:
  HdMitsubaLight(const SdfPath& id, const TfToken& typeId);
  ~HdMitsubaLight() override = default;

  void Sync(HdSceneDelegate* sceneDelegate, HdRenderParam* renderParam,
            HdDirtyBits* dirtyBits) override;

  HdDirtyBits GetInitialDirtyBitsMask() const override;

  void Finalize(HdRenderParam* renderParam) override;

 private:
  void RemoveFromScene(SceneManager* scene);

  // Properties that determine the Mitsuba plugin type, whose changes require
  // rebuilding the light object rather than updating it in place. `lightLink`
  // changes require rebuilding the scene, as they may change the active dome.
  struct RebuildKey {
    bool treat_as_point = false;
    bool has_angle = false;
    bool has_shaping_cone = false;
    std::string texture_file_path;
    ShapingSpec shaping;
    bool is_animated = false;
    std::string visibility;
    bool light_link_everything = true;
    GfVec3f textured_dome_tint{1.0f};

    bool operator==(const RebuildKey& o) const {
      return std::tie(treat_as_point, has_angle, has_shaping_cone,
                      texture_file_path, shaping, is_animated, visibility,
                      light_link_everything, textured_dome_tint) ==
             std::tie(o.treat_as_point, o.has_angle, o.has_shaping_cone,
                      o.texture_file_path, o.shaping, o.is_animated,
                      o.visibility, o.light_link_everything,
                      o.textured_dome_tint);
    }
    bool operator!=(const RebuildKey& o) const { return !(*this == o); }
  };

  TfToken type_id_;
  std::optional<RebuildKey> rebuild_key_;
  PluginSpecNode emitter_spec_;
  PluginSpecNode shape_spec_;
  bool warned_unsupported_motion_ = false;
};

PXR_NAMESPACE_CLOSE_SCOPE
