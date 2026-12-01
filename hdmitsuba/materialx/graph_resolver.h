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

// Lazy MaterialX `NodeGraph` call-frame and port resolution (pure MaterialX
// AST traversal; zero IR dependencies). Shared by `shader_lower.cc` and
// `expr_lower.cc`.

#include <deque>
#include <optional>
#include <string>
#include <string_view>
#include <tuple>
#include <utility>

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Node.h>
#include <absl/container/flat_hash_map.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {

namespace mx = MaterialX;

struct ScopedNode {
  mx::NodePtr node;
  // Enclosing `NodeGraph` implementation call site (`nullptr` at document
  // scope).
  const ScopedNode* frame = nullptr;

  explicit operator bool() const { return node != nullptr; }
};

using NodeKey = std::pair<const ScopedNode*, const mx::Node*>;
using NodeOutKey = std::tuple<const ScopedNode*, const mx::Node*, std::string>;

struct NodeInfo {
  mx::NodeDefPtr nodedef;
  mx::NodeGraphPtr graph_impl;
};

struct ResolvedInput {
  enum Kind { None, Connected, Value, GeomProp } kind = None;
  ScopedNode upstream;
  std::string output_name;
  mx::ValueElementPtr elem;
};

// Caches MaterialX `NodeDef` / `NodeGraph` lookups and lazy call frames across
// all shader lowers (Surface, Displacement) for one document.
struct GraphResolver {
  std::deque<ScopedNode> frames;
  absl::flat_hash_map<NodeKey, const ScopedNode*> child_frames;
  absl::flat_hash_map<const mx::Node*, NodeInfo> node_info;
};

const NodeInfo& GetNodeInfo(GraphResolver& r, const mx::NodePtr& node);
const std::string& NodeCategory(GraphResolver& r, const mx::NodePtr& node);
std::string_view InputType(GraphResolver& r, const mx::NodePtr& node,
                           const std::string& name);
ResolvedInput ResolveInput(GraphResolver& r, const ScopedNode& s,
                           const std::string& name);
std::optional<ResolvedInput> ResolveGraphImpl(GraphResolver& r,
                                              const ScopedNode& call,
                                              const std::string& output_name);
// Follows forwarding nodes (`NodeGraph` implementations, `dot`, `constant`, and
// optionally `surfacematerial`) until reaching a terminal value or non-trivial
// node.
ResolvedInput ForwardResolved(GraphResolver& r, ResolvedInput res,
                              const char* mat_input = nullptr);
mx::ValueElementPtr GetValueInput(GraphResolver& r, const ScopedNode& s,
                                  const std::string& name);
std::string GetStringInput(GraphResolver& r, const ScopedNode& s,
                           const std::string& name, std::string_view def = {});
ScopedNode ResolveConnected(GraphResolver& r, const ScopedNode& s,
                            const std::string& name,
                            const char* mat_input = "surfaceshader");
ScopedNode ResolveConnected(GraphResolver& r, const mx::PortElementPtr& port,
                            const char* mat_input = "surfaceshader");

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
