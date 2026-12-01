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

// Stage 2 (Lowering — value expressions): lowers MaterialX value/dataflow
// nodes (`mx::Node` -> `ProgramStage::Unresolved` SSA value `NodeId`s), called
// lazily from `shader_lower.cc`.

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <MaterialXCore/Document.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/pxr.h>

#include "hdmitsuba/materialx/graph_resolver.h"
#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/program.h"
#include "hdmitsuba/texture_cache.h"

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {

namespace mtlx = mitsuba::mtlx;
using mtlx::kInvalidNode;
using mtlx::NodeId;

// Variant-independent `<image>` sample descriptor referenced by `Op::Image`
// nodes (`imm` = index into `LoweredProgram::images`). UV axis wrapping and
// V-flip are already lowered into the operands: `{def_val}` when `arity == 1`
// (default UV), or `{u, v, def_val}` when `arity == 3`.
struct SymbolicImage {
  enum class OobMode : uint8_t {
    None,
    Constant,
    Black,
  };

  TextureKey color_key;
  bool has_alpha = false;
  bool is_vector2 = false;
  OobMode u_oob = OobMode::None;
  OobMode v_oob = OobMode::None;

  bool operator==(const SymbolicImage& o) const {
    return color_key == o.color_key && has_alpha == o.has_alpha &&
           is_vector2 == o.is_vector2 && u_oob == o.u_oob && v_oob == o.v_oob;
  }
};

// A 3x3 or 4x4 matrix as the `NodeId`s of its `n` rows.
struct MatVal {
  NodeId rows[4] = {kInvalidNode, kInvalidNode, kInvalidNode, kInvalidNode};
  int n = 3;
};

// Scope-independent runtime parameter handles for an authored input tuple.
struct AuthoredParam {
  uint8_t n = 0;
  bool all_zero = false;
  bool all_one = false;
  uint16_t idx[4] = {};
};

// Program-wide lowering state shared across the main SSA scope and any nested
// `HeightToNormal` region scopes.
struct ProgramLowerState {
  const mx::DocumentPtr& doc;
  GraphResolver& resolver;
  absl::flat_hash_set<std::string>& warned;

  mtlx::Program prog = {};
  std::vector<SymbolicImage> images = {};
  std::vector<std::pair<std::string, int>> attr_requests = {};

  absl::flat_hash_map<const mx::ValueElement*, AuthoredParam>
      authored_param_val = {};
  absl::flat_hash_map<const mx::ValueElement*, std::array<AuthoredParam, 4>>
      authored_param_matrix = {};
};

// Per-SSA-scope lowering state (main program or one `HeightToNormal` region).
struct ScopeLowerState {
  ProgramLowerState& prog_state;
  mtlx::IrBuilder b;
  absl::flat_hash_map<NodeOutKey, NodeId> node_output_val;
  absl::flat_hash_map<NodeOutKey, MatVal> node_matrix_val;

  explicit ScopeLowerState(ProgramLowerState& ps)
      : prog_state(ps), b(ps.prog) {}

  ScopeLowerState(ProgramLowerState& ps, mtlx::Region& reg)
      : prog_state(ps), b(reg, ps.prog) {}
};

NodeId LowerInputExpr(ScopeLowerState& scope, const ScopedNode& node,
                      const std::string& input_name,
                      NodeId default_val = kInvalidNode);

inline auto BindInputs(ScopeLowerState& scope, const ScopedNode& node) {
  return [&scope, &node](const std::string& name, NodeId def = kInvalidNode) {
    return LowerInputExpr(scope, node, name, def);
  };
}

template <typename FgFn, typename BgFn>
NodeId LowerMixVal(mtlx::IrBuilder& b, NodeId m, FgFn&& fg_fn, BgFn&& bg_fn) {
  if (b.IsZero(m)) return bg_fn();
  if (b.IsOne(m)) return fg_fn();
  NodeId fg = fg_fn(), bg = bg_fn();
  return b.Mix(fg, bg, m);
}

inline void WarnUnsupported(ProgramLowerState& ps, const std::string& msg) {
  if (ps.warned.insert(msg).second) TF_WARN("%s", msg.c_str());
}

template <typename T, typename U>
uint16_t InternIndex(std::vector<T>& vec, U&& val, const char* what) {
  auto it = std::find(vec.begin(), vec.end(), val);
  if (it != vec.end()) return static_cast<uint16_t>(it - vec.begin());
  if (vec.size() >= mtlx::kMaxImm) {
    throw std::runtime_error(std::string("materialx: too many ") + what);
  }
  vec.push_back(std::forward<U>(val));
  return static_cast<uint16_t>(vec.size() - 1);
}

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
