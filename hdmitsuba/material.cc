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

#include "hdmitsuba/material.h"

#include <utility>

#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/changeTracker.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/materialConnectionSchema.h>
#include <pxr/imaging/hd/materialNetworkSchema.h>
#include <pxr/imaging/hd/materialNodeParameterSchema.h>
#include <pxr/imaging/hd/materialNodeSchema.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/imaging/hd/sceneDelegate.h>
#include <pxr/imaging/hd/sceneIndex.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/imaging/hd/types.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/render_param.h"
#include "hdmitsuba/scene_manager.h"
#include "hdmitsuba/spec_types.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace {

// Temporarily convert from material network schema to material network2.
// In a later step, we will modify the prim_translator to directly work
// using the schema.
void ConvertMaterialNetwork(const HdMaterialNetworkSchema& network_schema,
                            const TfToken& context,
                            HdMaterialNetwork2& network) {
  if (auto config_schema = network_schema.GetConfig()) {
    for (const TfToken& key : config_schema.GetNames()) {
      if (auto ds = config_schema.Get(key)) {
        network.config[key] = ds->GetValue(0.0f);
      }
    }
  }

  HdMaterialNodeContainerSchema nodes_schema = network_schema.GetNodes();
  if (!nodes_schema.IsDefined()) {
    return;
  }

  for (const TfToken& node_name : nodes_schema.GetNames()) {
    HdMaterialNodeSchema node_schema = nodes_schema.Get(node_name);
    if (!node_schema.IsDefined()) continue;
    HdMaterialNode2 node;
    node.nodeTypeId = GetParam<TfToken>(
        node_schema.GetContainer(), HdMaterialNodeSchemaTokens->nodeIdentifier);

    // Parameters
    if (auto params_schema = node_schema.GetParameters()) {
      for (const TfToken& param_name : params_schema.GetNames()) {
        if (auto param_schema = params_schema.Get(param_name)) {
          if (auto val_ds = param_schema.GetValue()) {
            node.parameters[param_name] = val_ds->GetValue(0.0f);
          }
          if (auto cs_ds = param_schema.GetColorSpace()) {
            node.parameters[TfToken(SdfPath::JoinIdentifier(
                HdMaterialNodeParameterSchemaTokens->colorSpace, param_name))] =
                cs_ds->GetValue(0.0f);
          }
          if (auto tn_ds = param_schema.GetTypeName()) {
            if (const TfToken tn = tn_ds->GetTypedValue(0.0f); !tn.IsEmpty()) {
              node.parameters[TfToken(SdfPath::JoinIdentifier(
                  HdMaterialNodeParameterSchemaTokens->typeName, param_name))] =
                  VtValue(tn);
            }
          }
        }
      }
    }

    // Input Connections
    if (auto connections_schema = node_schema.GetInputConnections()) {
      for (const TfToken& input_name : connections_schema.GetNames()) {
        if (auto vector_schema = connections_schema.Get(input_name)) {
          const size_t num_elements = vector_schema.GetNumElements();
          std::vector<HdMaterialConnection2> connections;
          connections.reserve(num_elements);
          for (size_t i = 0; i < num_elements; ++i) {
            HdMaterialConnectionSchema conn_schema =
                vector_schema.GetElement(i);
            if (conn_schema.IsDefined()) {
              HdMaterialConnection2 conn;
              conn.upstreamNode = SdfPath(GetParam<TfToken>(
                  conn_schema.GetContainer(),
                  HdMaterialConnectionSchemaTokens->upstreamNodePath));
              conn.upstreamOutputName = GetParam<TfToken>(
                  conn_schema.GetContainer(),
                  HdMaterialConnectionSchemaTokens->upstreamNodeOutputName);
              connections.push_back(std::move(conn));
            }
          }
          node.inputConnections[input_name] = std::move(connections);
        }
      }
    }
    network.nodes[SdfPath(node_name)] = std::move(node);
  }

  auto terminals_schema = network_schema.GetTerminals();
  if (!terminals_schema) {
    return;
  }

  for (const TfToken& terminal_name : terminals_schema.GetNames()) {
    if (auto conn_schema = terminals_schema.Get(terminal_name)) {
      HdMaterialConnection2 conn;
      conn.upstreamNode = SdfPath(GetParam<TfToken>(
          conn_schema.GetContainer(),
          HdMaterialConnectionSchemaTokens->upstreamNodePath));
      conn.upstreamOutputName = GetParam<TfToken>(
          conn_schema.GetContainer(),
          HdMaterialConnectionSchemaTokens->upstreamNodeOutputName);
      network
          .terminals[TfToken(SdfPath::JoinIdentifier(context, terminal_name))] =
          std::move(conn);
    }
  }
}

}  // namespace

TfTokenVector GetMaterialRenderContexts() {
  return {TfToken("mitsuba"), TfToken("mtlx"),
          HdMaterialSchemaTokens->universalRenderContext, TfToken("glslfx")};
}

HdMaterialNetwork2 ConvertMaterialSchema(const HdMaterialSchema& schema) {
  HdMaterialNetwork2 network2;
  if (schema.IsDefined()) {
    // Merge the universal network with renderer-specific contexts in reverse
    // priority order so partial context overrides retain base terminals.
    const TfTokenVector contexts = GetMaterialRenderContexts();
    for (auto it = contexts.rbegin(); it != contexts.rend(); ++it) {
      ConvertMaterialNetwork(schema.GetMaterialNetwork(*it), *it, network2);
    }
  }
  return network2;
}

std::pair<const HdMaterialConnection2*, int> FindTerminalConnection(
    const HdMaterialNetwork2& network, const TfToken& terminal) {
  const TfTokenVector contexts = GetMaterialRenderContexts();
  for (size_t i = 0; i < contexts.size(); ++i) {
    TfToken key = contexts[i].IsEmpty()
                      ? terminal
                      : TfToken(SdfPath::JoinIdentifier(contexts[i], terminal));
    auto it = network.terminals.find(key);
    if (it == network.terminals.end() || it->second.upstreamNode.IsEmpty()) {
      continue;
    }
    const HdMaterialConnection2* conn = &it->second;
    if (terminal == HdMaterialTerminalTokens->displacement) {
      auto node_it = network.nodes.find(conn->upstreamNode);
      if (node_it != network.nodes.end() &&
          node_it->second.nodeTypeId == TfToken("UsdPreviewSurface")) {
        auto conn_it =
            node_it->second.inputConnections.find(TfToken("displacement"));
        if (conn_it == node_it->second.inputConnections.end() ||
            conn_it->second.empty()) {
          return {nullptr, 0};
        }
        conn = &conn_it->second[0];
      }
    }
    return {conn, static_cast<int>(contexts.size() - i)};
  }
  return {nullptr, 0};
}

HdMitsubaMaterial::HdMitsubaMaterial(const SdfPath& id) : HdMaterial(id) {}

void HdMitsubaMaterial::Sync(HdSceneDelegate* scene_delegate,
                             HdRenderParam* render_param,
                             HdDirtyBits* dirty_bits) {
  const SdfPath& id = GetId();
  TF_DEBUG(HDMITSUBA_SYNC).Msg("HdMitsubaMaterial::Sync: %s\n", id.GetText());

  if (!(*dirty_bits & DirtyBits::DirtyParams) &&
      !(*dirty_bits & DirtyBits::DirtyResource)) {
    *dirty_bits = HdChangeTracker::Clean;
    return;
  }

  HdSceneIndexBaseRefPtr scene_index =
      scene_delegate->GetRenderIndex().GetTerminalSceneIndex();
  if (!TF_VERIFY(scene_index)) {
    return;
  }
  ScopedResolverCache resolver_cache(
      static_cast<HdMitsubaRenderParam*>(render_param)->ResolverCacheData());

  HdMaterialNetwork2 network2 = ConvertMaterialSchema(
      HdMaterialSchema::GetFromParent(scene_index->GetPrim(id).dataSource));

  SceneManager* scene_manager =
      static_cast<HdMitsubaRenderParam*>(render_param)->GetScene();
  MaterialSpec spec;
  spec.id = id;
  spec.network2 = std::move(network2);
  spec.dirty_bits = *dirty_bits;
  scene_manager->SyncMaterial(std::move(spec));
  *dirty_bits = HdChangeTracker::Clean;
}

HdDirtyBits HdMitsubaMaterial::GetInitialDirtyBitsMask() const {
  return DirtyBits::DirtyResource | DirtyBits::DirtyParams;
}

void HdMitsubaMaterial::Finalize(HdRenderParam* renderParam) {
  auto* mitsuba_render_param = static_cast<HdMitsubaRenderParam*>(renderParam);
  mitsuba_render_param->GetScene()->RemoveMaterial(GetId());
  HdMaterial::Finalize(renderParam);
}

PXR_NAMESPACE_CLOSE_SCOPE
