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

#include <array>
#include <cstddef>
#include <utility>

#include <MaterialXCore/Document.h>
#include <MaterialXCore/Element.h>
#include <absl/container/flat_hash_map.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {

// Identifies an authored parameter on a Hydra material node.
struct ParamKey {
  SdfPath node_path;
  TfToken param_name;

  bool operator==(const ParamKey& o) const {
    return node_path == o.node_path && param_name == o.param_name;
  }

  template <typename H>
  friend H AbslHashValue(H h, const ParamKey& k) {
    return H::combine(std::move(h), k.node_path.GetHash(), k.param_name.Hash());
  }
};

using ParamSourceMap =
    absl::flat_hash_map<const MaterialX::ValueElement*, ParamKey>;

struct BuiltDocument {
  MaterialX::DocumentPtr doc;
  bool check_surface_displacement = false;
  // Maps surviving authored document-level `mx::Input*` elements (unmodified by
  // `UpgradeMaterialXDocument`) to their originating `HdMaterialNetwork2`
  // `(node_path, param_name)`.
  ParamSourceMap param_sources;
};

// Unpacks a supported numeric `VtValue` (float/double scalar, 2..4D vector, or
// 3x3/4x4 matrix) into `out`, returning the component count (0 if unsupported).
size_t UnpackNumericVtValue(const VtValue& val, std::array<double, 16>& out);

// Stage 1 (Frontend): populates a standalone, upgraded `MaterialX::Document`
// with the MaterialX subgraphs rooted at `network`'s surface and displacement
// terminals, attached to the standard libraries. Returns an empty
// `BuiltDocument` (`doc == nullptr`) if `network` has no MaterialX terminals.
BuiltDocument BuildMaterialXDocument(const HdMaterialNetwork2& network);

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
