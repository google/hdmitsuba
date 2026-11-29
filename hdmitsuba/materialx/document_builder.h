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

#include <utility>

#include <MaterialXCore/Document.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {

// Stage 1 (Frontend): populates a standalone, upgraded `MaterialX::Document`
// with the MaterialX subgraphs rooted at `network`'s surface and displacement
// terminals, attached to the standard libraries. Returns
// `{doc, check_surface_displacement}`, or `{nullptr, false}` if `network` has
// no MaterialX terminals.
std::pair<MaterialX::DocumentPtr, bool> BuildMaterialXDocument(
    const HdMaterialNetwork2& network);

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
