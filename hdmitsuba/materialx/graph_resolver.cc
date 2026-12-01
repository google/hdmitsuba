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

#include "hdmitsuba/materialx/graph_resolver.h"

#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXCore/Node.h>
#include <pxr/pxr.h>

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {
namespace {

ResolvedInput ResolvePort(GraphResolver& r, mx::PortElementPtr port,
                          const ScopedNode* frame) {
  while (port && (port->hasNodeGraphString() ||
                  (port->hasOutputString() && !port->hasNodeName() &&
                   !port->hasInterfaceName()))) {
    port = port->getConnectedOutput();
    frame = nullptr;
  }
  if (!port) return {};
  if (port->hasInterfaceName()) {
    const std::string& iface = port->getInterfaceName();
    ResolvedInput res;
    if (frame) {
      res = ResolveInput(r, *frame, iface);
    } else if (mx::GraphElementPtr g =
                   port->getAncestorOfType<mx::GraphElement>()) {
      if (mx::InputPtr iface_in = g->getActiveInput(iface)) {
        res = ResolvePort(r, std::move(iface_in), nullptr);
      }
    }
    if (res.kind != ResolvedInput::None) return res;
  }
  if (port->hasNodeName()) {
    bool ng_in =
        port->isA<mx::Input>() && port->getParent()->isA<mx::NodeGraph>();
    if (mx::NodePtr upstream =
            ng_in ? port->getDocument()->getNode(port->getNodeName())
                  : port->mx::PortElement::getConnectedNode()) {
      return {ResolvedInput::Connected,
              {std::move(upstream), ng_in ? nullptr : frame},
              port->getOutputString(),
              nullptr};
    }
  }
  if (auto in = port->asA<mx::Input>(); in && in->hasDefaultGeomPropString()) {
    return {ResolvedInput::GeomProp, {}, {}, std::move(in)};
  }
  if (port->hasValueString()) {
    return {ResolvedInput::Value, {}, {}, std::move(port)};
  }
  return {};
}

mx::OutputPtr ResolveNodeGraphOutput(const mx::NodeGraphPtr& ng,
                                     const std::string& output_name) {
  if (!output_name.empty()) {
    if (mx::OutputPtr out = ng->getActiveOutput(output_name)) return out;
  }
  std::vector<mx::OutputPtr> outs = ng->getActiveOutputs();
  return outs.empty() ? nullptr : outs[0];
}

}  // namespace

const NodeInfo& GetNodeInfo(GraphResolver& r, const mx::NodePtr& node) {
  auto [it, inserted] = r.node_info.try_emplace(node.get());
  if (inserted) {
    it->second.nodedef = node->getNodeDef();
    if (it->second.nodedef) {
      if (mx::InterfaceElementPtr impl =
              it->second.nodedef->getImplementation()) {
        it->second.graph_impl = impl->asA<mx::NodeGraph>();
      }
    }
  }
  return it->second;
}

const std::string& NodeCategory(GraphResolver& r, const mx::NodePtr& node) {
  if (node->hasNodeDefString()) {
    if (const mx::NodeDefPtr& nd = GetNodeInfo(r, node).nodedef) {
      return nd->getNodeString();
    }
  }
  return node->getCategory();
}

std::string_view InputType(GraphResolver& r, const mx::NodePtr& node,
                           const std::string& name) {
  if (mx::InputPtr in = node->getInput(name)) return in->getType();
  if (const mx::NodeDefPtr& nd = GetNodeInfo(r, node).nodedef) {
    if (mx::InputPtr in = nd->getActiveInput(name)) return in->getType();
  }
  return {};
}

ResolvedInput ResolveInput(GraphResolver& r, const ScopedNode& s,
                           const std::string& name) {
  if (mx::InputPtr input = s.node->getInput(name)) {
    if (ResolvedInput res = ResolvePort(r, std::move(input), s.frame);
        res.kind != ResolvedInput::None) {
      return res;
    }
  }
  const mx::NodeDefPtr& nd = GetNodeInfo(r, s.node).nodedef;
  mx::InputPtr def = nd ? nd->getActiveInput(name) : nullptr;
  return def ? ResolvePort(r, std::move(def), nullptr) : ResolvedInput{};
}

std::optional<ResolvedInput> ResolveGraphImpl(GraphResolver& r,
                                              const ScopedNode& call,
                                              const std::string& output_name) {
  mx::NodeGraphPtr ng = GetNodeInfo(r, call.node).graph_impl;
  if (!ng) return std::nullopt;
  mx::OutputPtr out = ResolveNodeGraphOutput(ng, output_name);
  if (!out) return ResolvedInput{};
  const ScopedNode*& slot = r.child_frames[{call.frame, call.node.get()}];
  if (!slot) {
    r.frames.push_back(call);
    slot = &r.frames.back();
  }
  return ResolvePort(r, std::move(out), slot);
}

ResolvedInput ForwardResolved(GraphResolver& r, ResolvedInput res,
                              const char* mat_input) {
  while (res.kind == ResolvedInput::Connected) {
    const std::string& cat = NodeCategory(r, res.upstream.node);
    if (mat_input && cat == "surfacematerial") {
      res = ResolveInput(r, res.upstream, mat_input);
    } else if (cat == "dot" || cat == "constant") {
      res = ResolveInput(r, res.upstream, cat == "constant" ? "value" : "in");
    } else if (auto impl = ResolveGraphImpl(r, res.upstream, res.output_name)) {
      res = std::move(*impl);
    } else {
      break;
    }
  }
  return res;
}

mx::ValueElementPtr GetValueInput(GraphResolver& r, const ScopedNode& s,
                                  const std::string& name) {
  ResolvedInput res = ForwardResolved(r, ResolveInput(r, s, name));
  return res.kind == ResolvedInput::Value ? res.elem : nullptr;
}

std::string GetStringInput(GraphResolver& r, const ScopedNode& s,
                           const std::string& name, std::string_view def) {
  mx::ValueElementPtr in = GetValueInput(r, s, name);
  return in ? in->getValueString() : std::string(def);
}

ScopedNode ResolveConnected(GraphResolver& r, const ScopedNode& s,
                            const std::string& name, const char* mat_input) {
  ResolvedInput res = ForwardResolved(r, ResolveInput(r, s, name), mat_input);
  return res.kind == ResolvedInput::Connected ? std::move(res.upstream)
                                              : ScopedNode{};
}

ScopedNode ResolveConnected(GraphResolver& r, const mx::PortElementPtr& port,
                            const char* mat_input) {
  ResolvedInput res =
      ForwardResolved(r, ResolvePort(r, port, nullptr), mat_input);
  return res.kind == ResolvedInput::Connected ? std::move(res.upstream)
                                              : ScopedNode{};
}

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
