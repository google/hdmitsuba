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

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string_view>
#include <utility>
#include <vector>

#include <pxr/imaging/hd/material.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/usd/prim.h>
#include <pxr/usd/usd/timeCode.h>

#include "hdmitsuba/material.h"
#include "hdmitsuba/texture_cache.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace mtlx_detail {
struct LoweredDocument;
}  // namespace mtlx_detail

// Variant-independent lowered MaterialX shading network passed between texture
// preloading (`LowerMaterialXNetwork`) and variant compilation
// (`CompileMaterialXNetwork`).
struct LoweredMaterialX {
  bool has_surface = false;
  // True when MaterialX owns the displacement terminal (even if a zero-scale
  // displacement folds away), suppressing fallback to non-MaterialX USD
  // displacement parsers.
  bool has_displacement = false;
  std::vector<TextureKey> texture_keys;
  std::unique_ptr<mtlx_detail::LoweredDocument> doc;

  LoweredMaterialX();
  ~LoweredMaterialX();
  LoweredMaterialX(LoweredMaterialX&&) noexcept;
  LoweredMaterialX& operator=(LoweredMaterialX&&) noexcept;
};

// Builds and lowers a Hydra MaterialX shading network once into
// variant-independent symbolic SSA programs, recording the `TextureKey` of
// every live bitmap texture it consumes in `LoweredMaterialX::texture_keys` for
// parallel preloading. Returns `std::nullopt` if `network` has no valid
// MaterialX surface or displacement shader.
std::optional<LoweredMaterialX> LowerMaterialXNetwork(
    const SdfPath& id, const HdMaterialNetwork2& network);

// Resolves symbolic texture samples against `lookup_texture`, optimizes, and
// instantiates the Mitsuba BSDF, optional emitter, and optional displacement
// texture for `variant`.
TranslatedMaterial CompileMaterialXNetwork(
    const SdfPath& id, const LoweredMaterialX& lowered,
    const std::function<const CachedTexture*(const TextureKey&)>&
        lookup_texture,
    std::string_view variant);

// Compact list of `(param_slot, float_value)` updates for an incremental
// (non-structural) MaterialX parameter edit.
struct MaterialXParamPatch {
  std::vector<std::pair<uint16_t, float>> bsdf_updates;
  std::vector<std::pair<uint16_t, float>> edf_updates;

  bool Empty() const { return bsdf_updates.empty() && edf_updates.empty(); }
};

// Returns a parameter patch if `prev_network -> new_network` is a valid
// non-structural MaterialX parameter update against `state`, or `std::nullopt`
// if a structural rebuild is required.
std::optional<MaterialXParamPatch> DiffMaterialXParams(
    const MaterialXParamState& state, const HdMaterialNetwork2& prev_network,
    const HdMaterialNetwork2& new_network);

// --- Offline translation (usd_mitsuba, via hdmitsuba_ext) ---

// Translates a `UsdShadeMaterial` prim for `variant`, returning
// `{material, has_displacement}`, or `std::nullopt` if `prim` has no valid
// MaterialX surface or displacement shader.
std::optional<std::pair<TranslatedMaterial, bool>> TranslateUsdMaterialX(
    const UsdPrim& prim, UsdTimeCode time, std::string_view variant);

PXR_NAMESPACE_CLOSE_SCOPE
