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
#include <utility>
#include <vector>

#include <pxr/pxr.h>

#include "hdmitsuba/materialx/document_builder.h"
#include "hdmitsuba/materialx/expr_lower.h"
#include "hdmitsuba/materialx/program.h"

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {

// Variant-independent lowered MaterialX program at `ProgramStage::Unresolved`
// (one per BSDF, EDF, or Displacement plugin).
struct LoweredProgram {
  mitsuba::mtlx::Program prog;
  std::vector<SymbolicImage> images;
  std::vector<std::pair<std::string, int>> attr_requests;
};

// Internal payload owned by `LoweredMaterialX::doc` between Stage 2 lowering
// (`LowerMaterialXDocument`) and Stage 4 compilation
// (`CompileMaterialXNetwork`).
struct LoweredDocument {
  // True when MaterialX owns the displacement terminal (even if a zero-scale
  // displacement folds away and `displacement` is empty), suppressing fallback
  // to non-MaterialX USD displacement parsers.
  bool has_displacement = false;
  bool displacement_is_vector = false;
  std::optional<LoweredProgram> bsdf;
  std::optional<LoweredProgram> edf;
  std::optional<LoweredProgram> displacement;
  LoweredParamBindingMap param_bindings;
};

// Stage 2 (Lowering — shader entry point): lowers a MaterialX document's
// surface, EDF, and displacement shaders into variant-independent
// `ProgramStage::Unresolved` SSA programs (calling into `expr_lower` for value
// inputs).
std::optional<LoweredDocument> LowerMaterialXDocument(
    const BuiltDocument& built);

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
