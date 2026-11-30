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

#include <memory>
#include <optional>
#include <utility>

#include <mitsuba/core/object.h>
#include <mitsuba/core/properties.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/sprim.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

// Displacement texture of a material.
struct MaterialDisplacement {
  mitsuba::ref<mitsuba::Object> texture = nullptr;
  // Whether evaluating `texture` requires UV coordinates ("st") on the mesh.
  bool requires_uv = true;
  // Whether `texture` returns a 3D vector displacement in
  // (dPdu, dPdv, N) tangent space, instead of a scalar along the normal.
  bool is_vector = false;
  // Mesh attributes read by `texture`.
  MeshAttributeRequests attributes;

  bool operator==(const MaterialDisplacement& other) const {
    return texture == other.texture && requires_uv == other.requires_uv &&
           is_vector == other.is_vector && attributes == other.attributes;
  }
  bool operator!=(const MaterialDisplacement& other) const {
    return !(*this == other);
  }
};

struct MaterialXParamState;

struct TranslatedMaterial {
  mitsuba::ref<mitsuba::Object> bsdf = nullptr;
  std::optional<mitsuba::Properties> shape_emitter_props = std::nullopt;
  // Unwrapped MaterialX EDF expression texture (even when wrapped in `d65` on
  // spectral variants), for in-place emissive parameter updates.
  mitsuba::ref<mitsuba::Object> edf_texture = nullptr;
  MaterialDisplacement displacement;
  mitsuba::ref<mitsuba::Object> interior_medium = nullptr;
  // Primvars that the BSDF and shape emitter read as mesh attributes.
  MeshAttributeRequests mesh_attributes;
  // Immutable parameter binding metadata for incremental MaterialX updates.
  std::shared_ptr<const MaterialXParamState> mtlx_param_state = nullptr;
};

TfTokenVector GetMaterialRenderContexts();
HdMaterialNetwork2 ConvertMaterialSchema(const HdMaterialSchema& schema);

// Returns `{connection, priority}` (higher = higher priority across
// `GetMaterialRenderContexts()`) of the highest-priority connected terminal,
// or `{nullptr, 0}` if none is connected. A displacement terminal driven by a
// `UsdPreviewSurface` resolves to that shader's `inputs:displacement`
// connection (`{nullptr, 0}` if unconnected).
std::pair<const HdMaterialConnection2*, int> FindTerminalConnection(
    const HdMaterialNetwork2& network, const TfToken& terminal);

class HdMitsubaMaterial final : public HdMaterial {
 public:
  explicit HdMitsubaMaterial(const SdfPath& id);
  ~HdMitsubaMaterial() override = default;

  void Sync(HdSceneDelegate* scene_delegate, HdRenderParam* render_param,
            HdDirtyBits* dirty_bits) override;

  HdDirtyBits GetInitialDirtyBitsMask() const override;

  void Finalize(HdRenderParam* renderParam) override;
};

PXR_NAMESPACE_CLOSE_SCOPE
