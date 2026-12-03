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

#include "hdmitsuba/prim_translator.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/base/no_destructor.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/match.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_join.h>
#include <absl/strings/strip.h>
#include <drjit/matrix.h>
#include <drjit/tensor.h>
#include <drjit/transform.h>
#include <mitsuba/core/animated_transform.h>
#include <mitsuba/core/bitmap.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/fwd.h>
#include <mitsuba/core/mstream.h>
#include <mitsuba/core/object.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <mitsuba/core/transform.h>
#include <mitsuba/core/vector.h>
#include <mitsuba/render/bsdf.h>
#include <mitsuba/render/emitter.h>
#include <mitsuba/render/film.h>
#include <mitsuba/render/fwd.h>
#include <mitsuba/render/mesh.h>
#include <mitsuba/render/scene.h>
#include <mitsuba/render/sensor.h>
#include <mitsuba/render/shape.h>
#include <mitsuba/render/texture.h>
#include <mitsuba/render/volumegrid.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/quatf.h>
#include <pxr/base/gf/rotation.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/plug/plugin.h>
#include <pxr/base/plug/registry.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/types.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/pxr.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/resolvedPath.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/material.h"
#include "hdmitsuba/materialx/compiler.h"
#include "hdmitsuba/motion.h"
#include "hdmitsuba/plugin_builder.h"
#include "hdmitsuba/spec_types.h"
#include "hdmitsuba/traversal.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace dr = drjit;

// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    _tokens,
    (UsdPreviewSurface)
    (UsdUVTexture)
    (bump)
    (bumpmap)
    (diffuseColor)
    (emissiveColor)
    (fallback)
    (mitsuba_bitmap)
    (mitsuba_principled)
    (normal)
    (normalmap)
    (opacity)
    (opacityMode)
    (opacityThreshold)
    (st)
    (varname)
);
// clang-format on

namespace {

using ScalarVector3f = mitsuba::Vector<float, 3>;

// The helpers below encode material-graph rules that are shared between the
// texture pre-pass (DiscoverTextures) and the actual material parsers. Keep
// both sides going through these so that they cannot drift apart: a texture
// that is parsed but not discovered silently falls back to a constant color.

bool IsTextureNode(const HdMaterialNode2& node) {
  return node.nodeTypeId == _tokens->UsdUVTexture ||
         node.nodeTypeId == _tokens->mitsuba_bitmap;
}

// Returns the number of channels of the mesh attribute read by a
// `UsdPrimvarReader_*` node (1 for scalars and 3 for vectors, which Mitsuba
// evaluates as colors), or 0 if `node` is not a supported primvar reader.
int PrimvarReaderChannels(const HdMaterialNode2& node) {
  std::string_view type = node.nodeTypeId.GetString();
  if (!absl::ConsumePrefix(&type, "UsdPrimvarReader_")) return 0;
  if (type == "float" || type == "int") return 1;
  if (type == "float2" || type == "float3" || type == "float4" ||
      type == "normal" || type == "point" || type == "vector") {
    return 3;
  }
  return 0;
}

bool IsPrincipledNode(const HdMaterialNode2& node) {
  return node.nodeTypeId == _tokens->UsdPreviewSurface ||
         node.nodeTypeId == _tokens->mitsuba_principled;
}

// Maps a UsdPreviewSurface input onto a parameter of Mitsuba's principled BSDF.
struct PreviewSurfaceParam {
  TfToken usd_name;
  std::string_view mitsuba_name;
  // Mitsuba's principled BSDF only accepts a constant for this parameter.
  bool scalar_only = false;
};

const std::vector<PreviewSurfaceParam>& PreviewSurfaceParams() {
  static const absl::NoDestructor<std::vector<PreviewSurfaceParam>> params({
      {_tokens->diffuseColor, "base_color"},
      {TfToken("roughness"), "roughness"},
      {TfToken("metallic"), "metallic"},
      {TfToken("clearcoat"), "clearcoat"},
      {TfToken("clearcoatRoughness"), "clearcoat_gloss"},
      {TfToken("ior"), "eta", true},
      {TfToken("specular"), "specular", true},
      {_tokens->opacity, "spec_trans"},
  });
  return *params;
}

// Returns whether the principled BSDF input `input_name`, named either after
// the UsdPreviewSurface or the Mitsuba parameter, only accepts constants.
bool IsScalarOnlyPrincipledInput(const TfToken& input_name) {
  return std::any_of(PreviewSurfaceParams().begin(),
                     PreviewSurfaceParams().end(), [&](const auto& param) {
                       return param.scalar_only &&
                              (param.usd_name == input_name ||
                               param.mitsuba_name == input_name.GetString());
                     });
}

// Returns the parameter `name` of `node`, or an empty value if it is not set.
VtValue GetNodeParameter(const HdMaterialNode2& node, const TfToken& name) {
  auto it = node.parameters.find(name);
  return it != node.parameters.end() ? it->second : VtValue();
}

// Returns whether ParsePreviewSurface reads textures from the UsdPreviewSurface
// input `input_name`. All other inputs (e.g. occlusion) are ignored, and so is
// displacement, which is only consumed through the displacement terminal.
bool IsTexturedPreviewSurfaceInput(const TfToken& input_name) {
  if (input_name == _tokens->emissiveColor || input_name == _tokens->normal) {
    return true;
  }
  return std::any_of(PreviewSurfaceParams().begin(),
                     PreviewSurfaceParams().end(), [&](const auto& param) {
                       return !param.scalar_only &&
                              param.usd_name == input_name;
                     });
}

}  // namespace

std::optional<LoweredMaterialX> DiscoverTextures(
    const SdfPath& id, const HdMaterialNetwork2& network,
    absl::flat_hash_set<TextureKey>& texture_keys) {
  absl::flat_hash_set<SdfPath, SdfPath::Hash> visited_nodes;
  std::function<void(const HdMaterialConnection2&, const TfToken&)> visit =
      [&](const HdMaterialConnection2& conn, const TfToken& input_name) {
        auto it = network.nodes.find(conn.upstreamNode);
        if (it == network.nodes.end()) {
          return;
        }
        const auto& node = it->second;
        if (IsTextureNode(node)) {
          // Texture nodes are keyed by input_name as well, so they are
          // intentionally not deduplicated via visited_nodes.
          if (auto key_opt = ExtractTextureKey(network, node, input_name,
                                               conn.upstreamOutputName)) {
            texture_keys.insert(*key_opt);
          }
          return;
        }
        if (!visited_nodes.insert(conn.upstreamNode).second) {
          return;
        }
        const bool is_preview_surface =
            node.nodeTypeId == _tokens->UsdPreviewSurface;
        const bool is_principled = IsPrincipledNode(node);
        for (const auto& [conn_input, connections] : node.inputConnections) {
          if (connections.empty()) {
            continue;
          }
          // Skip inputs whose textures the material parsers never consume.
          if (is_preview_surface
                  ? !IsTexturedPreviewSurfaceInput(conn_input)
                  : is_principled && IsScalarOnlyPrincipledInput(conn_input)) {
            continue;
          }
          visit(connections[0], conn_input);
        }
      };

  std::optional<LoweredMaterialX> lowered = LowerMaterialXNetwork(id, network);
  if (lowered) {
    texture_keys.insert(lowered->texture_keys.begin(),
                        lowered->texture_keys.end());
  }
  auto visit_terminal = [&](const TfToken& terminal) {
    if (const auto* conn = FindTerminalConnection(network, terminal).first) {
      visit(*conn, terminal);
    }
  };
  if (!lowered || !lowered->has_surface) {
    visit_terminal(HdMaterialTerminalTokens->surface);
  }
  if (!lowered || !lowered->has_displacement) {
    visit_terminal(HdMaterialTerminalTokens->displacement);
  }
  visit_terminal(HdMaterialTerminalTokens->volume);
  return lowered;
}

namespace {

template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::VolumeGrid<Float, Spectrum>> LoadVolumeGrid(
    const std::string& path) {
  if (std::shared_ptr<ArAsset> asset =
          ArGetResolver().OpenAsset(ArResolvedPath(path))) {
    if (std::shared_ptr<const char> buffer = asset->GetBuffer()) {
      mitsuba::ref<mitsuba::MemoryStream> stream = new mitsuba::MemoryStream(
          const_cast<char*>(buffer.get()), asset->GetSize());
      return new mitsuba::VolumeGrid<Float, Spectrum>(stream.get());
    }
  }
  return new mitsuba::VolumeGrid<Float, Spectrum>(path);
}

// Returns a texture node's RGBA `fallback` parameter. If unset, returns the
// UsdUVTexture default (0, 0, 0, 1). Alpha defaults to 1 for RGB fallbacks.
GfVec4f ExtractFallbackColor(const std::map<TfToken, VtValue>& parameters) {
  auto it = parameters.find(_tokens->fallback);
  if (it == parameters.end()) return GfVec4f(0.0f, 0.0f, 0.0f, 1.0f);
  const VtValue& val = it->second;
  if (val.IsHolding<GfVec4f>()) return val.UncheckedGet<GfVec4f>();
  if (val.IsHolding<GfVec3d>()) {
    const GfVec3f c(val.UncheckedGet<GfVec3d>());
    return GfVec4f(c[0], c[1], c[2], 1.0f);
  }
  const GfVec3f c = val.GetWithDefault(GfVec3f(0.0f));
  return GfVec4f(c[0], c[1], c[2], 1.0f);
}

template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::Object> GetTexture(
    const HdMaterialNetwork2& network, const HdMaterialNode2& node,
    const TfToken& input_name, const TfToken& output_name,
    const TextureCache<Float, Spectrum>& texture_cache) {
  const bool is_normal =
      (input_name == _tokens->normal || input_name == _tokens->normalmap);
  // Attempt to find the texture from the texture cache. This
  // assumes the texture cache was pre-populated by DiscoverTextures.
  if (auto key_opt =
          ExtractTextureKey(network, node, input_name, output_name)) {
    const CachedTexture* cached = texture_cache.Find(*key_opt);
    if (!cached) {
      // The texture discovery pass disagrees with the parser about which
      // inputs are textured. That is a bug; make it visible rather than
      // silently rendering a fallback color. (A file that failed to load is
      // cached as an empty entry and was already warned about.)
      TF_WARN("Texture '%s' (input '%s') was not preloaded; using fallback.",
              key_opt->filename.c_str(), input_name.GetText());
    } else if (cached->texture) {
      if (is_normal && cached->channel_count < 3) {
        TF_WARN(
            "Normal map texture '%s' has only %d channels! Normal maps require "
            "at least 3 channels.",
            key_opt->filename.c_str(), static_cast<int>(cached->channel_count));
      } else {
        return cached->texture;
      }
    }
  }
  // Instantiate a fallback texture.
  if (input_name == _tokens->normal || input_name == _tokens->bump) {
    return nullptr;
  }
  const GfVec4f fb = ExtractFallbackColor(node.parameters);
  const int ch = (node.nodeTypeId == _tokens->UsdUVTexture)
                     ? UsdUVTextureChannel(output_name)
                     : -1;
  // A UsdUVTexture applies its `scale` and `bias` to the fallback, too.
  TextureKey::Rgb scale = {1, 1, 1};
  TextureKey::Rgb bias = {0, 0, 0};
  if (node.nodeTypeId == _tokens->UsdUVTexture) {
    std::tie(scale, bias) = UsdUVTextureScaleBias(node, input_name, ch);
  }
  mitsuba::Properties fallback_props("srgb");
  if (input_name == _tokens->normalmap) {
    fallback_props.set("color", mitsuba::Color<float, 3>(0.5f, 0.5f, 1.0f));
  } else if (input_name == _tokens->bumpmap) {
    fallback_props = mitsuba::Properties("uniform");
    fallback_props.set("value", 0.0f);
  } else if (ch >= 0) {
    fallback_props = mitsuba::Properties("uniform");
    fallback_props.set("value", fb[ch] * scale[0] + bias[0]);
  } else {
    fallback_props.set("color",
                       mitsuba::Color<float, 3>(fb[0] * scale[0] + bias[0],
                                                fb[1] * scale[1] + bias[1],
                                                fb[2] * scale[2] + bias[2]));
    fallback_props.set("unbounded", true);
  }
  return mitsuba::PluginManager::instance()->create_object(
      fallback_props, mitsuba::Texture<Float, Spectrum>::Variant,
      mitsuba::Texture<Float, Spectrum>::Type);
}

// Translates the primvar reader `node`, which reads `channels` channels (see
// `PrimvarReaderChannels`), into a Mitsuba `mesh_attribute` texture and adds
// the primvar to `mesh_attributes`. Primvars are only available on surfaces, so
// a null `mesh_attributes` rejects the reader. The `fallback` input is not
// supported: missing primvars read as zero.
template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::Object> CreatePrimvarReaderTexture(
    const HdMaterialNode2& node, const TfToken& input_name, int channels,
    MeshAttributeRequests* mesh_attributes) {
  if (!mesh_attributes) {
    TF_WARN("Primvar readers are only supported in surface shaders.");
    return nullptr;
  }
  if ((input_name == _tokens->normal || input_name == _tokens->normalmap) &&
      channels < 3) {
    TF_WARN("Normal map input '%s' requires at least 3 channels; ignoring %s.",
            input_name.GetText(), node.nodeTypeId.GetText());
    return nullptr;
  }
  std::string varname;
  if (auto it = node.parameters.find(_tokens->varname);
      it != node.parameters.end()) {
    varname = it->second.IsHolding<TfToken>()
                  ? it->second.UncheckedGet<TfToken>().GetString()
                  : it->second.GetWithDefault<std::string>();
  }
  if (varname.empty()) {
    TF_WARN("Ignoring %s without a varname.", node.nodeTypeId.GetText());
    return nullptr;
  }
  mesh_attributes->emplace(varname, channels);
  mitsuba::Properties props("mesh_attribute");
  props.set("name", MeshAttributeName(varname, channels));
  auto tex = mitsuba::PluginManager::instance()->create_object(
      props, mitsuba::Texture<Float, Spectrum>::Variant,
      mitsuba::Texture<Float, Spectrum>::Type);
  if (input_name == _tokens->normal) {
    mitsuba::Properties math_props("math");
    math_props.set("expr", "fma(in[0], 0.5, 0.5)");
    math_props.set("in0", tex);
    return mitsuba::PluginManager::instance()->create_object(
        math_props, mitsuba::Texture<Float, Spectrum>::Variant,
        mitsuba::Texture<Float, Spectrum>::Type);
  }
  return tex;
}

template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::Object> ResolveConnectedTexture(
    const HdMaterialNetwork2& network2, const HdMaterialNode2& downstream_node,
    const TfToken& input_name,
    const TextureCache<Float, Spectrum>& texture_cache,
    MeshAttributeRequests* mesh_attributes) {
  auto conn_it = downstream_node.inputConnections.find(input_name);
  if (conn_it == downstream_node.inputConnections.end() ||
      conn_it->second.empty()) {
    return nullptr;
  }
  const HdMaterialConnection2& conn = conn_it->second[0];
  auto node_it = network2.nodes.find(conn.upstreamNode);
  if (node_it == network2.nodes.end()) {
    return nullptr;
  }
  const HdMaterialNode2& upstream_node = node_it->second;
  if (IsTextureNode(upstream_node)) {
    return GetTexture<Float, Spectrum>(network2, upstream_node, input_name,
                                       conn.upstreamOutputName, texture_cache);
  }
  if (const int channels = PrimvarReaderChannels(upstream_node)) {
    return CreatePrimvarReaderTexture<Float, Spectrum>(
        upstream_node, input_name, channels, mesh_attributes);
  }
  return nullptr;
}

template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::Object> ParseNodeRecursive(
    const HdMaterialConnection2& conn, const HdMaterialNetwork2& network,
    absl::flat_hash_map<SdfPath, mitsuba::ref<mitsuba::Object>, SdfPath::Hash>&
        cache,
    const TfToken& input_name,
    const TextureCache<Float, Spectrum>& texture_cache,
    MeshAttributeRequests* mesh_attributes) {
  const SdfPath& node_path = conn.upstreamNode;
  auto it = network.nodes.find(node_path);
  if (it == network.nodes.end()) {
    TF_RUNTIME_ERROR("Node %s not found in material network.",
                     node_path.GetText());
    return nullptr;
  }

  // Specifically handle textures via TextureCache so that a shared texture node
  // connected to multiple inputs with different color-space requirements
  // resolves the appropriate texture variant per input_name.
  const auto& node = it->second;
  if (IsTextureNode(node)) {
    return GetTexture<Float, Spectrum>(network, node, input_name,
                                       conn.upstreamOutputName, texture_cache);
  }
  if (const int channels = PrimvarReaderChannels(node)) {
    return CreatePrimvarReaderTexture<Float, Spectrum>(
        node, input_name, channels, mesh_attributes);
  }

  if (auto cache_it = cache.find(node_path); cache_it != cache.end()) {
    return cache_it->second;
  }

  // Handle other nodes (native mitsuba plugins, etc.)
  std::string_view id_str = node.nodeTypeId.GetString();
  if (!absl::ConsumePrefix(&id_str, "mitsuba_")) {
    return nullptr;
  }
  std::string mitsuba_plugin_name(id_str);

  mitsuba::Properties props(mitsuba_plugin_name);
  for (const auto& [param_token, param_value] : node.parameters) {
    SetMitsubaPropertyFromValue(props, param_token.GetString(), param_value);
  }
  if (mitsuba_plugin_name == "gridvolume" && props.has_property("filename") &&
      !props.has_property("grid")) {
    const std::string path = props.get<std::string>("filename");
    props.remove_property("filename");
    props.set("grid", mitsuba::ref<mitsuba::Object>(
                          LoadVolumeGrid<Float, Spectrum>(path)));
  }

  for (const auto& [input_token, connections] : node.inputConnections) {
    if (connections.empty()) continue;
    if (IsPrincipledNode(node) && IsScalarOnlyPrincipledInput(input_token)) {
      TF_DEBUG(HDMITSUBA_MATERIAL)
          .Msg(
              "Mitsuba's principled BSDF does not support texture connection "
              "for '%s'. Ignoring connection.\n",
              input_token.GetText());
      continue;
    }
    mitsuba::ref<mitsuba::Object> upstream_object =
        ParseNodeRecursive<Float, Spectrum>(connections[0], network, cache,
                                            input_token, texture_cache,
                                            mesh_attributes);
    if (upstream_object) {
      props.set(input_token.GetString(), upstream_object);
    }
  }

  mitsuba::ObjectType object_type =
      mitsuba::PluginManager::instance()->plugin_type(mitsuba_plugin_name);
  mitsuba::ref<mitsuba::Object> result = CreateExpandedObject(
      props, mitsuba::Scene<Float, Spectrum>::Variant, object_type);
  cache[node_path] = result;
  return result;
}

}  // namespace

MI_VARIANT mitsuba::ref<mitsuba::Object>
PrimTranslator<Float, Spectrum>::NullBsdf(std::string_view id_str) {
  mitsuba::Properties props("null");
  auto bsdf = mitsuba::PluginManager::instance()->create_object(
      props, mitsuba::BSDF<Float, Spectrum>::Variant,
      mitsuba::BSDF<Float, Spectrum>::Type);
  if (!id_str.empty()) bsdf->set_id(id_str);
  return bsdf;
}

MI_VARIANT TranslatedMaterial
PrimTranslator<Float, Spectrum>::ParsePreviewSurface(
    const HdMaterialNetwork2& network2,
    const HdMaterialNode2& preview_surface_node,
    const TextureCache<Float, Spectrum>& texture_cache) {
  TranslatedMaterial res;
  // Leave the BSDF null for unsupported diffuse inputs (e.g. Ptex) so that the
  // geometry falls back to its displayColor.
  if (auto it =
          preview_surface_node.inputConnections.find(_tokens->diffuseColor);
      it != preview_surface_node.inputConnections.end() &&
      !it->second.empty()) {
    auto node_it = network2.nodes.find(it->second[0].upstreamNode);
    if (node_it == network2.nodes.end() ||
        !(IsTextureNode(node_it->second) ||
          PrimvarReaderChannels(node_it->second))) {
      return res;
    }
  }
  mitsuba::Properties props("principled");
  // The opacity is either a texture or a constant, and is applied below.
  mitsuba::ref<mitsuba::Object> opacity_texture;
  float opacity = 1.0f;
  auto math_texture = [](const std::string& expr,
                         const mitsuba::ref<mitsuba::Object>& input) {
    mitsuba::Properties math_props("math");
    math_props.set("expr", expr);
    math_props.set("in0", input);
    return mitsuba::PluginManager::instance()->create_object(
        math_props, mitsuba::Texture<Float, Spectrum>::Variant,
        mitsuba::Texture<Float, Spectrum>::Type);
  };
  for (const auto& mapping : PreviewSurfaceParams()) {
    mitsuba::ref<mitsuba::Object> texture = nullptr;
    if (!mapping.scalar_only) {
      texture = ResolveConnectedTexture<Float, Spectrum>(
          network2, preview_surface_node, mapping.usd_name, texture_cache,
          &res.mesh_attributes);
    } else {
      if (preview_surface_node.inputConnections.count(mapping.usd_name) > 0) {
        TF_DEBUG(HDMITSUBA_MATERIAL)
            .Msg(
                "Mitsuba's principled BSDF does not support texture for '%s'. "
                "Using constant value instead.\n",
                std::string(mapping.mitsuba_name).c_str());
      }
    }
    auto* constant_tex =
        static_cast<mitsuba::Texture<Float, Spectrum>*>(texture.get());
    // The clearcoat gloss is the inverse of the clearcoat roughness.
    const bool invert = mapping.mitsuba_name == "clearcoat_gloss";
    if (mapping.mitsuba_name == "spec_trans") {
      if (constant_tex && !constant_tex->is_spatially_varying()) {
        // E.g., the alpha of an image without an alpha channel.
        opacity = constant_tex->max();
      } else if (texture) {
        opacity_texture = texture;
      } else {
        opacity = VtValue::Cast<float>(
                      GetNodeParameter(preview_surface_node, _tokens->opacity))
                      .GetWithDefault<float>(1.0f);
      }
    } else if (invert && constant_tex &&
               !constant_tex->is_spatially_varying()) {
      props.set(mapping.mitsuba_name, 1.0f - constant_tex->max());
    } else if (invert && texture) {
      props.set(mapping.mitsuba_name, math_texture("1 - in[0]", texture));
    } else if (texture) {
      props.set(mapping.mitsuba_name, texture);
    } else {
      auto param_it = preview_surface_node.parameters.find(mapping.usd_name);
      if (param_it != preview_surface_node.parameters.end()) {
        SetMitsubaPropertyFromValue(props, mapping.mitsuba_name,
                                    param_it->second, invert);
      }
    }
  }

  // As per the UsdPreviewSurface specification, an `opacityThreshold` > 0 cuts
  // out the surface where the opacity is below the threshold and renders it
  // fully visible elsewhere. Otherwise, the opacity fades the entire surface
  // in the `presence` opacity mode (both use a `mask` BSDF, see below), and
  // only its diffuse component in favor of transmission in the default
  // `transparent` mode, which keeps the specular response.
  const float opacity_threshold =
      VtValue::Cast<float>(
          GetNodeParameter(preview_surface_node, _tokens->opacityThreshold))
          .GetWithDefault<float>(0.0f);
  const bool presence =
      opacity_threshold > 0.0f ||
      VtValue::Cast<std::string>(
          GetNodeParameter(preview_surface_node, _tokens->opacityMode))
              .GetWithDefault<std::string>() == "presence";
  if (opacity_threshold > 0.0f) {
    if (opacity_texture) {
      opacity_texture = math_texture(
          absl::StrCat("in[0] >= ", opacity_threshold), opacity_texture);
    } else {
      opacity = opacity >= opacity_threshold ? 1.0f : 0.0f;
    }
  }
  if (!presence) {
    if (opacity_texture) {
      props.set("spec_trans", math_texture("1 - in[0]", opacity_texture));
    } else {
      props.set("spec_trans", 1.0f - opacity);
    }
  }

  if (props.has_property("eta") && props.has_property("specular")) {
    if ((!presence && opacity_texture) ||
        props.get<float>("spec_trans", 0.0f) > 0.0f) {
      props.remove_property("specular");
    } else {
      props.remove_property("eta");
    }
  }

  // A non-zero emissive color is used to create a shape emitter.
  mitsuba::ref<mitsuba::Object> emissive_texture =
      ResolveConnectedTexture<Float, Spectrum>(
          network2, preview_surface_node, _tokens->emissiveColor, texture_cache,
          &res.mesh_attributes);
  if (emissive_texture) {
    mitsuba::Properties emitter_props("area");
    emitter_props.set("radiance", emissive_texture);
    res.shape_emitter_props = emitter_props;
  } else {
    auto it = preview_surface_node.parameters.find(_tokens->emissiveColor);
    if (it != preview_surface_node.parameters.end() &&
        it->second.IsHolding<GfVec3f>()) {
      auto color = it->second.Get<GfVec3f>();
      if (color.GetLengthSq() > 0.0f) {
        mitsuba::Properties emitter_props("area");
        emitter_props.set(
            "radiance", mitsuba::Color<float, 3>(color[0], color[1], color[2]));
        res.shape_emitter_props = emitter_props;
      }
    }
  }

  res.bsdf = mitsuba::PluginManager::instance()->create_object(
      props, mitsuba::BSDF<Float, Spectrum>::Variant,
      mitsuba::BSDF<Float, Spectrum>::Type);

  mitsuba::ref<mitsuba::Object> texture =
      ResolveConnectedTexture<Float, Spectrum>(network2, preview_surface_node,
                                               _tokens->normal, texture_cache,
                                               &res.mesh_attributes);
  if (texture) {
    mitsuba::Properties normal_props("normalmap");
    normal_props.set("normalmap", texture);
    normal_props.set("nested_bsdf", res.bsdf);
    res.bsdf = mitsuba::PluginManager::instance()->create_object(
        normal_props, mitsuba::BSDF<Float, Spectrum>::Variant,
        mitsuba::BSDF<Float, Spectrum>::Type);
  }

  if (presence && (opacity_texture || opacity < 1.0f)) {
    mitsuba::Properties mask_props("mask");
    if (opacity_texture) {
      mask_props.set("opacity", opacity_texture);
    } else {
      mask_props.set("opacity", opacity);
    }
    mask_props.set("nested_bsdf", res.bsdf);
    res.bsdf = mitsuba::PluginManager::instance()->create_object(
        mask_props, mitsuba::BSDF<Float, Spectrum>::Variant,
        mitsuba::BSDF<Float, Spectrum>::Type);
  }
  return res;
}

namespace {

void WarnUnqueriedProperties(const mitsuba::Properties& props,
                             std::string_view kind, std::string_view id) {
  if (const std::vector<std::string> unqueried = props.unqueried();
      !unqueried.empty()) {
    TF_WARN("Unreferenced Mitsuba %.*s properties on '%.*s': %s",
            static_cast<int>(kind.size()), kind.data(),
            static_cast<int>(id.size()), id.data(),
            absl::StrJoin(unqueried, ", ").c_str());
  }
}

}  // namespace

mitsuba::ref<mitsuba::Object> CreateMaterialEmitter(
    mitsuba::Properties props, bool double_sided, std::string_view variant,
    const PluginSpecNode& emitter_override, const SdfPath& id) {
  if (!emitter_override.plugin_type.empty() &&
      emitter_override.plugin_type != props.plugin_name()) {
    props = mitsuba::Properties(emitter_override.plugin_type);
  } else if (double_sided) {
    props.set("twosided", true, false);
  }
  MergePluginProperties(props, emitter_override, variant);
  mitsuba::ref<mitsuba::Object> emitter =
      mitsuba::PluginManager::instance()->create_object(
          props, variant, mitsuba::ObjectType::Emitter);
  WarnUnqueriedProperties(props, "emitter", id.GetText());
  return emitter;
}

MI_VARIANT TranslatedMaterial PrimTranslator<Float, Spectrum>::BuildMaterial(
    const MaterialSpec& spec,
    const TextureCache<Float, Spectrum>& texture_cache,
    const LoweredMaterialX* lowered_mtlx) {
  TranslatedMaterial res;
  const HdMaterialNetwork2& network2 = spec.network2;
  const std::string id_str = spec.id.GetAsString();
  absl::flat_hash_map<SdfPath, mitsuba::ref<mitsuba::Object>, SdfPath::Hash>
      cache;

  bool mtlx_surf = lowered_mtlx && lowered_mtlx->has_surface;
  bool mtlx_disp = lowered_mtlx && lowered_mtlx->has_displacement;
  if (!mtlx_surf) {
    if (const auto* surf_conn =
            FindTerminalConnection(network2, HdMaterialTerminalTokens->surface)
                .first) {
      if (auto node_it = network2.nodes.find(surf_conn->upstreamNode);
          node_it != network2.nodes.end()) {
        const HdMaterialNode2& surface_node = node_it->second;
        if (surface_node.nodeTypeId == _tokens->UsdPreviewSurface) {
          res = ParsePreviewSurface(network2, surface_node, texture_cache);
        } else {
          res.bsdf = ParseNodeRecursive<Float, Spectrum>(
              *surf_conn, network2, cache, HdMaterialTerminalTokens->surface,
              texture_cache, &res.mesh_attributes);
        }
      }
    }
  }
  if (lowered_mtlx) {
    TranslatedMaterial mtlx = CompileMaterialXNetwork(
        spec.id, *lowered_mtlx,
        [&](const TextureKey& key) { return texture_cache.Find(key); },
        mitsuba::BSDF<Float, Spectrum>::Variant);
    if (mtlx_surf) {
      res = std::move(mtlx);
    } else if (mtlx_disp) {
      res.displacement = std::move(mtlx.displacement);
    }
  }
  if (res.bsdf) res.bsdf->set_id(id_str);

  if (!mtlx_disp) {
    if (const auto* disp_conn =
            FindTerminalConnection(network2,
                                   HdMaterialTerminalTokens->displacement)
                .first) {
      cache.clear();
      res.displacement.texture = ParseNodeRecursive<Float, Spectrum>(
          *disp_conn, network2, cache, HdMaterialTerminalTokens->displacement,
          texture_cache, /*mesh_attributes=*/nullptr);
      if (res.displacement.texture &&
          res.displacement.texture->type() != mitsuba::ObjectType::Texture) {
        TF_WARN(
            "Displacement shader on material '%s' is not a Mitsuba texture.",
            id_str.c_str());
        res.displacement.texture = nullptr;
      }
    }
  }
  if (const auto* vol_conn =
          FindTerminalConnection(network2, HdMaterialTerminalTokens->volume)
              .first) {
    cache.clear();
    res.interior_medium = ParseNodeRecursive<Float, Spectrum>(
        *vol_conn, network2, cache, HdMaterialTerminalTokens->volume,
        texture_cache, /*mesh_attributes=*/nullptr);
    if (res.interior_medium) {
      if (res.interior_medium->type() != mitsuba::ObjectType::Medium) {
        TF_WARN("Volume shader on material '%s' is not a Mitsuba medium.",
                id_str.c_str());
        res.interior_medium = nullptr;
      } else {
        res.interior_medium->set_id(id_str);
      }
    }
  }
  if (!res.bsdf && res.interior_medium) {
    res.bsdf = NullBsdf(id_str);
  }
  return res;
}

MI_VARIANT void PrimTranslator<Float, Spectrum>::SetTransformProperty(
    mitsuba::Properties& props, const MotionTransform& transform) {
  if (transform.IsAnimated()) {
    props.set("to_world", new mitsuba::AnimatedTransform<Float, Spectrum>(
                              transform.samples));
  } else {
    props.set("to_world", transform.First());
  }
}

MI_VARIANT void PrimTranslator<Float, Spectrum>::SetTransformParameter(
    TraversalCallback& cb, const MotionTransform& transform) {
  using AffineTransform4f = mitsuba::Transform<mitsuba::Point<Float, 4>, true>;
  using AnimatedTransform = mitsuba::AnimatedTransform<Float, Spectrum>;
  using TensorXf = typename AnimatedTransform::TensorXf;
  if (!transform.IsAnimated()) {
    AffineTransform4f t(transform.First());
    dr::make_opaque(t);
    cb.set<AffineTransform4f>("to_world", t);
    return;
  }
  // Copy the keyframe tensors of a new animation into the existing one.
  AnimatedTransform animation(transform.samples);
  TraversalCallback animation_cb;
  animation.traverse(&animation_cb);
  for (std::string_view key : {"times", "scale", "rotation", "translation"}) {
    cb.set<TensorXf>(absl::StrCat("to_world.", key),
                     *animation_cb.get<TensorXf>(key));
  }
  // AnimatedTransform::parameters_changed() copies the updated device tensors
  // back into m_keyframes on the host and refreshes m_keyframe_count.
  auto it = cb.objects.find("to_world");
  if (TF_VERIFY(it != cb.objects.end(),
                "No animated transform object found for to_world")) {
    it->second->parameters_changed();
  }
}

MI_VARIANT void PrimTranslator<Float, Spectrum>::SetSpectrumParameter(
    TraversalCallback& cb, std::string_view name, const GfVec3f& rgb) {
  using Color3f = mitsuba::Color<Float, 3>;
  cb.set<Color3f>(absl::StrCat(name, ".value"),
                  Color3f(rgb[0], rgb[1], rgb[2]));
  auto it = cb.objects.find(name);
  if (TF_VERIFY(it != cb.objects.end(), "No spectrum object found for %.*s",
                static_cast<int>(name.size()), name.data())) {
    it->second->parameters_changed();
  }
}

namespace {

bool HasExplicitEmitterFrame(const PluginSpecNode& spec) {
  return spec.HasProperty("to_world") || spec.HasProperty("direction") ||
         spec.HasProperty("origin") || spec.HasProperty("position");
}

const PluginSpecNode& ResolveNestedEmitterSpec(const PluginSpecNode& spec,
                                               bool shaping_active) {
  static const absl::NoDestructor<PluginSpecNode> kEmptySpec;
  if (shaping_active && spec.plugin_type == "ies") {
    if (auto it = spec.children.find("nested_emitter");
        it != spec.children.end()) {
      return it->second;
    }
    return *kEmptySpec;
  }
  return spec;
}

// Returns `nested_props` if `spec` has no active shaping, and otherwise the
// properties of an `ies` emitter wrapping the emitter they describe. Its light
// frame is `spec.transform` without scale.
template <typename Float, typename Spectrum>
mitsuba::Properties MaybeWrapIesProps(mitsuba::Properties nested_props,
                                      const LightSpec& spec,
                                      const PluginSpecNode& emitter_spec) {
  const ShapingSpec& shaping = spec.shaping;
  if (!shaping.IsActive()) {
    return nested_props;
  }
  using Emitter = mitsuba::Emitter<Float, Spectrum>;
  mitsuba::Properties props("ies");
  props.set("nested_emitter",
            mitsuba::PluginManager::instance()->create_object(
                nested_props, Emitter::Variant, Emitter::Type));
  WarnUnqueriedProperties(nested_props, "emitter", spec.id.GetText());
  if (!shaping.ies_file_path.empty()) {
    props.set("filename", shaping.ies_file_path);
    props.set("angle_scale", shaping.ies_angle_scale);
    props.set("normalize", shaping.ies_normalize);
  }
  props.set("cone_angle", shaping.cone_angle);
  props.set("cone_softness", shaping.cone_softness);
  props.set("focus", shaping.focus);
  props.set("focus_tint", mitsuba::Color<float, 3>(shaping.focus_tint[0],
                                                   shaping.focus_tint[1],
                                                   shaping.focus_tint[2]));
  const bool override_outer = emitter_spec.plugin_type == "ies";
  if (!override_outer || !HasExplicitEmitterFrame(emitter_spec)) {
    PrimTranslator<Float, Spectrum>::SetTransformProperty(
        props, spec.transform.Map(RemoveScaleFromTransform));
  }
  if (override_outer) {
    PluginSpecNode outer_spec = emitter_spec;
    outer_spec.children.erase("nested_emitter");
    MergePluginProperties(props, outer_spec, Emitter::Variant);
  }
  return props;
}

template <typename Float, typename Spectrum>
mitsuba::Properties MergeEmitterProperties(mitsuba::Properties props,
                                           const MotionTransform& transform,
                                           const PluginSpecNode& emitter_spec) {
  if (!emitter_spec.plugin_type.empty() &&
      emitter_spec.plugin_type != props.plugin_name()) {
    props = mitsuba::Properties(emitter_spec.plugin_type);
  }
  if (props.plugin_name() != "constant" &&
      !HasExplicitEmitterFrame(emitter_spec)) {
    PrimTranslator<Float, Spectrum>::SetTransformProperty(props, transform);
  }
  MergePluginProperties(props, emitter_spec,
                        mitsuba::Emitter<Float, Spectrum>::Variant);
  return props;
}

// Updates the light frame of the `ies` emitter `emitter` if `spec` has an
// active shaping, and returns the emitter it wraps (or `emitter` otherwise).
// The caller must still call `emitter->parameters_changed()`.
template <typename Float, typename Spectrum>
mitsuba::Emitter<Float, Spectrum>* UpdateIesFrameInPlace(
    mitsuba::Emitter<Float, Spectrum>* emitter, const LightSpec& spec,
    const PluginSpecNode& emitter_spec) {
  if (!spec.shaping.IsActive()) {
    return emitter;
  }
  TraversalCallback cb;
  emitter->traverse(&cb);
  if (!(emitter_spec.plugin_type == "ies" &&
        HasExplicitEmitterFrame(emitter_spec))) {
    PrimTranslator<Float, Spectrum>::SetTransformParameter(
        cb, spec.transform.Map(RemoveScaleFromTransform));
  }
  return static_cast<mitsuba::Emitter<Float, Spectrum>*>(
      cb.objects.at("nested_emitter"));
}

// Returns the transform of the shape of the area light `spec`. Mitsuba's
// `cylinder` spans z in [0, 1], while USD's CylinderLight is centered on the X
// axis of its light frame.
MotionTransform AreaShapeTransform(const LightSpec& spec) {
  if (spec.prim_type != HdPrimTypeTokens->cylinderLight) {
    return spec.transform;
  }
  return spec.transform.Map([](const ScalarAffineTransform4f& m) {
    return m * ScalarAffineTransform4f::rotate(ScalarVector3f(0, 1, 0), 90) *
           ScalarAffineTransform4f::translate(ScalarVector3f(0, 0, -0.5));
  });
}

// Textured RectLights hold their emission in this input of their `math`
// radiance texture (see `CreateTexturedRadiance`).
constexpr std::string_view kTexturedEmissionKey = "radiance.in1";

// Returns a radiance texture modulating `emission` by the texture of a
// RectLight (`inputs:texture:file`), or by 1 if the texture fails to load.
template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::Object> CreateTexturedRadiance(
    const std::string& texture_file_path,
    const mitsuba::Color<float, 3>& emission) {
  using Texture = mitsuba::Texture<Float, Spectrum>;
  auto create = [](const mitsuba::Properties& props) {
    return CreateExpandedObject(props, Texture::Variant, Texture::Type);
  };
  mitsuba::Properties texture_props("bitmap");
  try {
    texture_props.set("bitmap", ReadBitmap(texture_file_path).get());
  } catch (const std::exception& e) {
    TF_WARN("Failed to load light texture '%s': %s", texture_file_path.c_str(),
            e.what());
    texture_props = mitsuba::Properties("uniform");
    texture_props.set("value", 1.f);
  }
  mitsuba::Properties emission_props("srgb");
  emission_props.set("color", emission);
  emission_props.set("unbounded", true);
  mitsuba::Properties props("math");
  props.set("expr", "in[0] * in[1]");
  props.set("in0", create(texture_props));
  props.set("in1", create(emission_props));
  return create(props);
}

// Returns `bitmap` in linear RGB, with each channel scaled by `tint`.
mitsuba::ref<mitsuba::Bitmap> TintBitmap(const mitsuba::Bitmap& bitmap,
                                         const GfVec3f& tint) {
  mitsuba::ref<mitsuba::Bitmap> result =
      bitmap.convert(mitsuba::Bitmap::PixelFormat::RGB,
                     struct_jit::Type::Float32, /*srgb_gamma=*/false);
  float* data = static_cast<float*>(result->data());
  for (size_t i = 0; i < 3 * result->pixel_count(); ++i) {
    data[i] *= tint[i % 3];
  }
  return result;
}

}  // namespace

MI_VARIANT typename PrimTranslator<Float, Spectrum>::TranslatedLight
PrimTranslator<Float, Spectrum>::BuildLight(const LightSpec& spec) {
  mitsuba::Properties props = BuildLightProperties(spec);
  TranslatedLight res;
  if (spec.IsAreaLight()) {
    res.shape = mitsuba::PluginManager::instance()
                    ->create_object<mitsuba::Shape<Float, Spectrum>>(props);
    WarnUnqueriedProperties(props, "shape", spec.id.GetText());
    res.shape->set_id(props.id().empty() ? spec.id.GetAsString() : props.id());
    if constexpr (dr::is_jit_v<Float>) {
      // Mitsuba's rectangle/disk constructors leave transforms or tangent
      // vectors as JIT literals; make them opaque from Frame 1 to avoid
      // recompilation and frozen-kernel re-recording on moves/resizes.
      if ((spec.prim_type == HdPrimTypeTokens->rectLight ||
           spec.prim_type == HdPrimTypeTokens->diskLight) &&
          !spec.transform.IsAnimated()) {
        TraversalCallback cb(/*recurse_objects=*/false);
        res.shape->traverse(&cb);
        SetTransformParameter(cb, spec.transform);
        res.shape->parameters_changed({"to_world"});
      }
    }
  } else {
    res.emitter = mitsuba::PluginManager::instance()
                      ->create_object<mitsuba::Emitter<Float, Spectrum>>(props);
    WarnUnqueriedProperties(props, "emitter", spec.id.GetText());
    if (props.id().empty()) {
      res.emitter->set_id(spec.id.GetString());
    }
  }
  return res;
}

MI_VARIANT mitsuba::ref<mitsuba::Object>
PrimTranslator<Float, Spectrum>::CreateAreaEmitter(
    const LightSpec& spec, const PluginSpecNode& emitter_spec) {
  const PluginSpecNode& base_spec =
      ResolveNestedEmitterSpec(emitter_spec, spec.shaping.IsActive());
  const std::string_view emitter_type = base_spec.plugin_type.empty()
                                            ? std::string_view("area")
                                            : base_spec.plugin_type;
  mitsuba::Properties emitter_props(emitter_type);
  if (emitter_type == "area" && !base_spec.HasProperty("radiance")) {
    const mitsuba::Color<float, 3> emission(spec.emission[0], spec.emission[1],
                                            spec.emission[2]);
    if (spec.texture_file_path.empty()) {
      emitter_props.set("radiance", emission);
    } else {
      emitter_props.set("radiance", CreateTexturedRadiance<Float, Spectrum>(
                                        spec.texture_file_path, emission));
    }
  }
  MergePluginProperties(emitter_props, base_spec,
                        mitsuba::Emitter<Float, Spectrum>::Variant);
  emitter_props = MaybeWrapIesProps<Float, Spectrum>(std::move(emitter_props),
                                                     spec, emitter_spec);
  mitsuba::ref<mitsuba::Object> emitter =
      mitsuba::PluginManager::instance()->create_object(
          emitter_props, mitsuba::Emitter<Float, Spectrum>::Variant,
          mitsuba::Emitter<Float, Spectrum>::Type);
  WarnUnqueriedProperties(emitter_props, "emitter", spec.id.GetText());
  return emitter;
}

MI_VARIANT void PrimTranslator<Float, Spectrum>::UpdateAreaEmitterInPlace(
    mitsuba::Emitter<Float, Spectrum>* emitter, const LightSpec& spec,
    const PluginSpecNode& emitter_spec) {
  mitsuba::Emitter<Float, Spectrum>* nested =
      UpdateIesFrameInPlace<Float, Spectrum>(emitter, spec, emitter_spec);
  const PluginSpecNode& nested_spec =
      ResolveNestedEmitterSpec(emitter_spec, spec.shaping.IsActive());
  const bool is_default_area =
      nested_spec.plugin_type.empty() || nested_spec.plugin_type == "area";
  if (spec.emission_dirty && is_default_area &&
      !nested_spec.HasProperty("radiance")) {
    TraversalCallback cb;
    nested->traverse(&cb);
    SetSpectrumParameter(
        cb, spec.texture_file_path.empty() ? "radiance" : kTexturedEmissionKey,
        spec.emission);
  }
  emitter->parameters_changed();
}

MI_VARIANT mitsuba::Properties
PrimTranslator<Float, Spectrum>::BuildLightProperties(const LightSpec& spec) {
  mitsuba::Color<float, 3> color(spec.emission[0], spec.emission[1],
                                 spec.emission[2]);
  auto make_area_shape_props = [&](std::string_view shape_plugin) {
    mitsuba::Properties props(shape_plugin);
    SetTransformProperty(props, AreaShapeTransform(spec));
    props.set("visibility", spec.visibility);
    props.set("emitter", CreateAreaEmitter(spec, spec.emitter_spec));
    const PluginSpecNode shape_spec =
        SanitizeShapeSpec(spec.shape_spec, spec.id, /*is_prototype=*/false,
                          /*is_multipart=*/false, /*is_implicit_surface=*/true);
    MergePluginProperties(props, shape_spec,
                          mitsuba::Shape<Float, Spectrum>::Variant);
    if (!props.has_property("bsdf")) {
      props.set("bsdf", NullBsdf());
    }
    return props;
  };

  if (spec.prim_type == HdPrimTypeTokens->sphereLight) {
    if (!spec.treat_as_point) return make_area_shape_props("sphere");
    const bool is_spot = spec.shaping_cone_angle != 0.0f;
    mitsuba::Properties props(is_spot ? "spot" : "point");
    props.set("intensity", color);
    if (is_spot) {
      props.set("beam_width", spec.shaping_cone_beam_width);
      props.set("cutoff_angle", spec.shaping_cone_angle);
    }
    const PluginSpecNode& nested_spec =
        ResolveNestedEmitterSpec(spec.emitter_spec, spec.shaping.IsActive());
    props = MergeEmitterProperties<Float, Spectrum>(
        std::move(props), spec.transform, nested_spec);
    return MaybeWrapIesProps<Float, Spectrum>(std::move(props), spec,
                                              spec.emitter_spec);
  }

  if (spec.prim_type == HdPrimTypeTokens->domeLight) {
    const bool has_custom_envmap_source =
        spec.emitter_spec.HasProperty("filename") ||
        spec.emitter_spec.HasProperty("bitmap");
    if ((!spec.texture_file_path.empty() || has_custom_envmap_source) &&
        (spec.emitter_spec.plugin_type.empty() ||
         spec.emitter_spec.plugin_type == "envmap")) {
      mitsuba::ref<mitsuba::Bitmap> bitmap;
      if (!has_custom_envmap_source) {
        try {
          bitmap = ReadBitmap(spec.texture_file_path);
          if (const GfVec3f tint = spec.TexturedDomeTint();
              !GfIsClose(tint, GfVec3f(1.0f), 1e-6)) {
            bitmap = TintBitmap(*bitmap, tint);
          }
        } catch (const std::exception& e) {
          bitmap = nullptr;
          TF_WARN("Failed to load environment texture '%s': %s",
                  spec.texture_file_path.c_str(), e.what());
        }
      }
      if (has_custom_envmap_source || bitmap) {
        mitsuba::Properties props("envmap");
        props.set("scale", (color[0] + color[1] + color[2]) / 3.f);
        if (bitmap) {
          props.set("bitmap", bitmap.get());
        }
        props.set("visibility", spec.visibility);
        return MergeEmitterProperties<Float, Spectrum>(
            std::move(props), spec.transform, spec.emitter_spec);
      }
    }
    mitsuba::Properties props("constant");
    props.set("radiance", color);
    props.set("visibility", spec.visibility);
    return MergeEmitterProperties<Float, Spectrum>(
        std::move(props), spec.transform, spec.emitter_spec);
  }

  if (spec.prim_type == HdPrimTypeTokens->distantLight) {
    mitsuba::Properties props("directional");
    props.set("irradiance", color);
    props.set("angle", spec.angle);
    return MergeEmitterProperties<Float, Spectrum>(
        std::move(props), spec.transform, spec.emitter_spec);
  }

  if (spec.prim_type == HdPrimTypeTokens->rectLight) {
    return make_area_shape_props("rectangle");
  }

  if (spec.prim_type == HdPrimTypeTokens->diskLight) {
    return make_area_shape_props("disk");
  }

  if (spec.prim_type == HdPrimTypeTokens->cylinderLight) {
    return make_area_shape_props("cylinder");
  }

  return MergeEmitterProperties<Float, Spectrum>(
      mitsuba::Properties("constant"), spec.transform, spec.emitter_spec);
}

MI_VARIANT bool PrimTranslator<Float, Spectrum>::UpdateLightInPlace(
    mitsuba::Object* light_obj, const LightSpec& spec) {
  if (auto* shape = dynamic_cast<mitsuba::Shape<Float, Spectrum>*>(light_obj)) {
    if (spec.transform_dirty) {
      if (HasDirectionalAreaEmitterSpec(spec.emitter_spec)) {
        return false;
      }
      TraversalCallback shape_callback(
          /*recurse_objects=*/spec.transform.IsAnimated());
      shape->traverse(&shape_callback);
      SetTransformParameter(shape_callback, AreaShapeTransform(spec));
      shape->parameters_changed({"to_world"});
    }
    if (shape->is_emitter() &&
        (spec.emission_dirty ||
         (spec.transform_dirty && spec.shaping.IsActive()))) {
      UpdateAreaEmitterInPlace(shape->emitter(), spec, spec.emitter_spec);
    }
    return true;
  }

  auto* emitter = dynamic_cast<mitsuba::Emitter<Float, Spectrum>*>(light_obj);
  if (emitter == nullptr) {
    return false;
  }
  TraversalCallback cb;
  UpdateIesFrameInPlace<Float, Spectrum>(emitter, spec, spec.emitter_spec)
      ->traverse(&cb);
  const PluginSpecNode& nested_spec =
      ResolveNestedEmitterSpec(spec.emitter_spec, spec.shaping.IsActive());
  if (!HasExplicitEmitterFrame(nested_spec) &&
      (cb.data.contains("to_world") || cb.objects.contains("to_world"))) {
    SetTransformParameter(cb, spec.transform);
  }
  const std::string_view nested_type = nested_spec.plugin_type;
  if (spec.prim_type == HdPrimTypeTokens->sphereLight && spec.treat_as_point) {
    if (nested_type.empty() ||
        nested_type == (spec.shaping_cone_angle != 0.0f ? "spot" : "point")) {
      if (!nested_spec.HasProperty("intensity")) {
        SetSpectrumParameter(cb, "intensity", spec.emission);
      }
      if (spec.shaping_cone_angle != 0.0f) {
        if (!nested_spec.HasProperty("beam_width")) {
          cb.set<Float>("beam_width",
                        dr::opaque<Float>(spec.shaping_cone_beam_width));
        }
        if (!nested_spec.HasProperty("cutoff_angle")) {
          cb.set<Float>("cutoff_angle",
                        dr::opaque<Float>(spec.shaping_cone_angle));
        }
      }
    }
  } else if (spec.prim_type == HdPrimTypeTokens->domeLight) {
    // A domeLight with a missing/corrupt texture falls back to a "constant"
    // emitter in BuildLightProperties, which has "radiance.value" rather than
    // "scale".
    if ((nested_type.empty() || nested_type == "envmap") &&
        cb.data.contains("scale")) {
      if (!nested_spec.HasProperty("scale")) {
        cb.set<Float>("scale",
                      dr::opaque<Float>((spec.emission[0] + spec.emission[1] +
                                         spec.emission[2]) /
                                        3.f));
      }
      emitter->parameters_changed({"scale", "to_world"});
      return true;
    }
    if ((nested_type.empty() || nested_type == "constant") &&
        !nested_spec.HasProperty("radiance")) {
      SetSpectrumParameter(cb, "radiance", spec.emission);
    }
  } else if (spec.prim_type == HdPrimTypeTokens->distantLight) {
    if (nested_type.empty() || nested_type == "directional") {
      if (!nested_spec.HasProperty("irradiance")) {
        SetSpectrumParameter(cb, "irradiance", spec.emission);
      }
      if (!nested_spec.HasProperty("angle")) {
        cb.set<Float>("angle", dr::opaque<Float>(spec.angle));
      }
    }
  }
  emitter->parameters_changed();
  return true;
}

namespace {

bool UsesUsdCameraTransform(const CameraSpec& spec) {
  return !spec.target_shape_id.has_value() &&
         !spec.sensor_spec.HasProperty("to_world") &&
         !spec.sensor_spec.HasProperty("direction") &&
         !spec.sensor_spec.HasProperty("origin");
}

bool IsSinglePixelSensorType(std::string_view sensor_type) {
  return sensor_type == "radiancemeter" || sensor_type == "distant";
}

void StripReconstructionFilters(PluginSpecNode* film_spec) {
  auto* plugin_manager = mitsuba::PluginManager::instance();
  for (auto it = film_spec->children.begin();
       it != film_spec->children.end();) {
    if (plugin_manager->plugin_type(it->second.plugin_type) ==
        mitsuba::ObjectType::ReconstructionFilter) {
      it = film_spec->children.erase(it);
    } else {
      ++it;
    }
  }
}

bool HasExplicitFilmFormat(const PluginSpecNode& film_spec) {
  if (film_spec.HasProperty("pixel_format")) {
    return true;
  }
  auto format_it = film_spec.params.find("file_format");
  if (format_it == film_spec.params.end()) {
    return false;
  }
  std::string file_format = ExtractStringOrToken(format_it->second);
  return !file_format.empty() &&
         !absl::EqualsIgnoreCase(file_format, "openexr") &&
         !absl::EqualsIgnoreCase(file_format, "exr");
}

std::optional<double> ComputePerspectiveXFov(const CameraSpec& spec,
                                             double aspect) {
  mitsuba::Properties fov_props;
  if (!spec.sensor_spec.HasProperty("focal_length")) {
    fov_props.set("fov", spec.fov);
  }
  for (const char* key : {"fov", "focal_length", "fov_axis"}) {
    if (auto it = spec.sensor_spec.params.find(key);
        it != spec.sensor_spec.params.end()) {
      SetMitsubaPropertyFromValue(fov_props, key, it->second,
                                  /*invert_float=*/false,
                                  /*raise_if_exists=*/false);
    }
  }
  if (auto it = spec.sensor_spec.params.find("pixel_aspect_ratio");
      it != spec.sensor_spec.params.end()) {
    if (std::optional<double> pixel_aspect_ratio =
            ExtractDoubleValue(it->second);
        pixel_aspect_ratio.has_value() && *pixel_aspect_ratio > 0.0) {
      aspect *= *pixel_aspect_ratio;
    }
  }
  try {
    return mitsuba::parse_fov(fov_props, aspect);
  } catch (const std::exception& e) {
    TF_WARN("Failed to parse FOV for sensor '%s': %s", spec.id.GetText(),
            e.what());
    return std::nullopt;
  }
}

}  // namespace

bool IsSinglePixelSensor(const mitsuba::Object& sensor) {
  std::string_view class_name = sensor.class_name();
  return class_name == "RadianceMeter" ||
         absl::StartsWith(class_name, "DistantSensor");
}

MI_VARIANT typename PrimTranslator<Float, Spectrum>::TranslatedSensor
PrimTranslator<Float, Spectrum>::BuildSensor(const CameraSpec& spec,
                                             bool use_box_filter,
                                             const PluginSpecNode& sampler_spec,
                                             bool force_independent_sampler) {
  const std::string& sensor_type = spec.sensor_spec.plugin_type;
  mitsuba::Properties props(sensor_type);
  if (UsesUsdCameraTransform(spec)) {
    SetTransformProperty(props, spec.transform);
  }
  bool is_perspective =
      sensor_type == "perspective" || sensor_type == "thinlens";
  if (is_perspective) {
    if (!spec.sensor_spec.HasProperty("focal_length")) {
      props.set("fov", spec.fov);
    }
    props.set("principal_point_offset_x", spec.horizontal_aperture_offset);
    props.set("principal_point_offset_y", spec.vertical_aperture_offset);
    if (sensor_type == "thinlens") {
      props.set("aperture_radius", spec.aperture_radius);
      if (spec.aperture_radius > 0.0f && spec.focus_distance > 0.0f) {
        props.set("focus_distance", spec.focus_distance);
      }
    }
  }
  if (is_perspective || sensor_type == "orthographic") {
    props.set("near_clip", spec.near_clip);
    props.set("far_clip", spec.far_clip);
  }
  props.set("shutter_open", spec.shutter[0]);
  props.set("shutter_close", spec.shutter[1]);

  PluginSpecNode effective_spec = spec.sensor_spec;

  bool is_single_pixel_sensor = IsSinglePixelSensorType(sensor_type);
  if (effective_spec.children.count("film") > 0 || use_box_filter ||
      is_single_pixel_sensor) {
    PluginSpecNode& film_spec = effective_spec.children["film"];
    if (film_spec.plugin_type.empty()) {
      film_spec.plugin_type = "hdrfilm";
    }
    if (is_single_pixel_sensor) {
      film_spec.params["width"] = VtValue(1);
      film_spec.params["height"] = VtValue(1);
    }
    if (use_box_filter) {
      StripReconstructionFilters(&film_spec);
      film_spec.children["rfilter"] = PluginSpecNode("box");
    }
  }

  if (auto sampler_it = effective_spec.children.find("sampler");
      sampler_it != effective_spec.children.end()) {
    if (force_independent_sampler) {
      sampler_it->second.plugin_type = "independent";
      absl::erase_if(sampler_it->second.params, [](const auto& entry) {
        return entry.first != "sample_count" && entry.first != "seed";
      });
      sampler_it->second.children.clear();
    } else if (sampler_it->second.plugin_type.empty()) {
      sampler_it->second.plugin_type = "independent";
    }
  }

  MergePluginProperties(props, effective_spec,
                        mitsuba::Sensor<Float, Spectrum>::Variant);
  const bool has_camera_sampler = props.has_property("sampler");

  if (!sampler_spec.Empty() && !has_camera_sampler) {
    using Sampler = mitsuba::Sampler<Float, Spectrum>;
    if (mitsuba::ref<mitsuba::Object> sampler =
            BuildPluginObject(sampler_spec, Sampler::Variant, Sampler::Type)) {
      props.set("sampler", sampler);
    }
  }
  mitsuba::ref<mitsuba::Object> expanded;
  try {
    expanded =
        CreateExpandedObject(props, mitsuba::Sensor<Float, Spectrum>::Variant,
                             mitsuba::ObjectType::Sensor);
  } catch (const std::exception& e) {
    TF_WARN("Failed to create sensor '%s' (type '%s'): %s", spec.id.GetText(),
            sensor_type.c_str(), e.what());
    return {};
  }
  if (auto unqueried = props.unqueried(); !unqueried.empty()) {
    TF_WARN(
        "Mitsuba sensor '%s' (type '%s') ignores unsupported properties: %s",
        spec.id.GetText(), sensor_type.c_str(),
        absl::StrJoin(unqueried, ", ").c_str());
  }
  mitsuba::ref<mitsuba::Sensor<Float, Spectrum>> sensor(
      dynamic_cast<mitsuba::Sensor<Float, Spectrum>*>(expanded.get()));
  if (!sensor) {
    TF_WARN("Mitsuba plugin '%s' for camera '%s' is not a valid Sensor.",
            sensor_type.c_str(), spec.id.GetText());
    return {};
  }
  sensor->set_id(spec.id.GetAsString());
  return {std::move(sensor), has_camera_sampler};
}

MI_VARIANT mitsuba::ref<mitsuba::Film<Float, Spectrum>>
PrimTranslator<Float, Spectrum>::RebuildHdrFilmWithAlpha(
    const mitsuba::Film<Float, Spectrum>& film, const PluginSpecNode* film_spec,
    bool want_alpha, mitsuba::Point<uint32_t, 2> target_size) {
  using Film = mitsuba::Film<Float, Spectrum>;
  const auto& channels = film.base_channels();
  if (want_alpha == (channels.size() == 4) || film.class_name() != "HDRFilm" ||
      channels[0] != "R") {
    return nullptr;
  }
  if (film_spec != nullptr && HasExplicitFilmFormat(*film_spec)) {
    return nullptr;
  }
  mitsuba::Properties film_props("hdrfilm");
  if (film_spec != nullptr) {
    PluginSpecNode effective_film = *film_spec;
    StripReconstructionFilters(&effective_film);
    MergePluginProperties(film_props, effective_film, Film::Variant);
  }
  film_props.set("width", static_cast<int64_t>(target_size.x()),
                 /*raise_if_exists=*/false);
  film_props.set("height", static_cast<int64_t>(target_size.y()),
                 /*raise_if_exists=*/false);
  film_props.set("pixel_format", want_alpha ? "rgba" : "rgb",
                 /*raise_if_exists=*/false);
  film_props.set(
      "rfilter",
      static_cast<mitsuba::Object*>(
          const_cast<mitsuba::ReconstructionFilter<Float, Spectrum>*>(
              film.rfilter())),
      /*raise_if_exists=*/false);
  return mitsuba::PluginManager::instance()->create_object<Film>(film_props);
}

MI_VARIANT bool PrimTranslator<Float, Spectrum>::UpdateSensorAspectRatio(
    mitsuba::Sensor<Float, Spectrum>* sensor, const CameraSpec& spec) {
  const std::string& sensor_type = spec.sensor_spec.plugin_type;
  if (sensor_type != "perspective" && sensor_type != "thinlens") {
    return false;
  }
  if (!spec.sensor_spec.HasProperty("focal_length") &&
      !spec.sensor_spec.HasProperty("fov_axis")) {
    return false;
  }
  mitsuba::Point<uint32_t, 2> size = sensor->film()->size();
  if (!dr::all(size > 0)) {
    return false;
  }
  std::optional<double> x_fov = ComputePerspectiveXFov(
      spec, static_cast<double>(size.x()) / static_cast<double>(size.y()));
  if (!x_fov.has_value()) {
    return false;
  }
  TraversalCallback cb(/*recurse_objects=*/false);
  sensor->traverse(&cb);
  cb.set<Float>("x_fov", dr::opaque<Float>(*x_fov));
  return true;
}

MI_VARIANT bool PrimTranslator<Float, Spectrum>::UpdateSensorInPlace(
    mitsuba::Sensor<Float, Spectrum>* sensor, const CameraSpec& spec) {
  using ScalarFloat = dr::scalar_t<Float>;
  const std::string& sensor_type = spec.sensor_spec.plugin_type;
  const bool update_transform =
      spec.transform_dirty && UsesUsdCameraTransform(spec);
  const bool is_perspective =
      sensor_type == "perspective" || sensor_type == "thinlens";
  const bool is_projective = is_perspective || sensor_type == "orthographic";
  const bool fast_scalar_transform =
      update_transform && !spec.transform.IsAnimated() && is_projective;
  if (fast_scalar_transform) {
    // Update the camera transform directly from the host scalar matrix,
    // avoiding `Endpoint::parameters_changed()`'s device->host readback and
    // redundant `update_camera_transforms()` work.
    // `UsdToMitsubaSensorTransform` already strips scale from `spec.transform`.
    sensor->set_world_transform_scalar(spec.transform.First());
  }

  const bool traverse_transform = update_transform && !fast_scalar_transform;
  const bool update_params = spec.params_dirty && is_projective;
  if (!traverse_transform && !update_params) {
    return true;
  }

  TraversalCallback cb(
      /*recurse_objects=*/traverse_transform && spec.transform.IsAnimated());
  sensor->traverse(&cb);
  std::vector<std::string> changed_keys;

  if (traverse_transform) {
    if (!cb.data.contains("to_world") && !cb.objects.contains("to_world")) {
      return false;
    }
    SetTransformParameter(cb, spec.transform);
    changed_keys.push_back("to_world");
  }

  if (update_params) {
    auto update_clip = [&](const char* key, ScalarFloat value) {
      if (!spec.sensor_spec.HasProperty(key)) {
        cb.set<ScalarFloat>(key, value);
        changed_keys.push_back(key);
      }
    };
    update_clip("near_clip", spec.near_clip);
    update_clip("far_clip", spec.far_clip);

    if (is_perspective) {
      // Make scalar sensor parameters opaque to avoid JIT recompilation.
      auto update_float = [&](const char* key, float value) {
        if (!spec.sensor_spec.HasProperty(key)) {
          cb.set<Float>(key, dr::opaque<Float>(value));
          changed_keys.push_back(key);
        }
      };
      if (!spec.sensor_spec.HasProperty("fov") &&
          !spec.sensor_spec.HasProperty("focal_length")) {
        std::optional<double> x_fov = spec.fov;
        if (spec.sensor_spec.HasProperty("fov_axis")) {
          mitsuba::Point<uint32_t, 2> size = sensor->film()->size();
          double aspect = dr::all(size > 0) ? static_cast<double>(size.x()) /
                                                  static_cast<double>(size.y())
                                            : 1.0;
          x_fov = ComputePerspectiveXFov(spec, aspect);
        }
        if (x_fov.has_value()) {
          cb.set<Float>("x_fov", dr::opaque<Float>(*x_fov));
          changed_keys.push_back("x_fov");
        }
      }
      update_float("principal_point_offset_x", spec.horizontal_aperture_offset);
      update_float("principal_point_offset_y", spec.vertical_aperture_offset);
      if (sensor_type == "thinlens") {
        update_float("aperture_radius", spec.aperture_radius);
        if (spec.aperture_radius > 0.0f && spec.focus_distance > 0.0f) {
          update_float("focus_distance", spec.focus_distance);
        }
      }
    }
  }
  if (!changed_keys.empty()) {
    sensor->parameters_changed(changed_keys);
  }
  return true;
}

namespace {

// Wrap host-side data as a row-major ``(rows, cols)`` tensor of floats.
template <typename Mesh>
typename Mesh::TensorXf32 LoadFloatTensor(const void* data, size_t rows,
                                          size_t cols) {
  using FloatBuffer = typename Mesh::FloatBuffer;
  return typename Mesh::TensorXf32(dr::load<FloatBuffer>(data, rows * cols),
                                   {rows, cols});
}

// Wrap host-side data as a row-major ``(rows, 3)`` tensor of vertex indices.
template <typename Mesh>
typename Mesh::TensorXu32 LoadFaceTensor(const void* data, size_t rows) {
  using IndexBuffer = typename Mesh::IndexBuffer;
  return typename Mesh::TensorXu32(dr::load<IndexBuffer>(data, rows * 3),
                                   {rows, size_t(3)});
}

// Returns a contiguous `vertex_count * channels` float buffer for `value`,
// pointing directly into `value` when its layout already matches `channels` or
// into `dst` otherwise, or `nullptr` if `value` does not hold a supported array
// type of size `vertex_count`.
const float* ExtractAttributeBuffer(const std::string& name, size_t channels,
                                    size_t vertex_count, const VtValue& value,
                                    std::vector<float>* dst) {
  if (value.GetArraySize() != vertex_count) {
    TF_WARN("Primvar '%s' has %zu values, but the mesh has %zu vertices.",
            name.c_str(), value.GetArraySize(), vertex_count);
    return nullptr;
  }
  // Broadcasts scalar values to all channels.
  auto fill_scalar = [&](const auto* src) -> const float* {
    dst->assign(vertex_count * channels, 0.f);
    float* out = dst->data();
    for (size_t i = 0; i < vertex_count; ++i) {
      std::fill_n(out + i * channels, channels, static_cast<float>(src[i]));
    }
    return out;
  };
  // Copies vector values, truncating or zero-padding them to `channels`.
  auto copy_vec = [&](const auto* src) -> const float* {
    constexpr size_t dim = std::decay_t<decltype(*src)>::dimension;
    if (channels == dim) {
      return src[0].data();
    }
    dst->assign(vertex_count * channels, 0.f);
    float* out = dst->data();
    const size_t copy_ch = std::min(channels, dim);
    for (size_t i = 0; i < vertex_count; ++i) {
      std::copy_n(src[i].data(), copy_ch, out + i * channels);
    }
    return out;
  };
  if (value.IsHolding<VtFloatArray>()) {
    const float* src = value.UncheckedGet<VtFloatArray>().cdata();
    return channels == 1 ? src : fill_scalar(src);
  }
  if (value.IsHolding<VtBoolArray>()) {
    return fill_scalar(value.UncheckedGet<VtBoolArray>().cdata());
  }
  if (value.IsHolding<VtIntArray>()) {
    return fill_scalar(value.UncheckedGet<VtIntArray>().cdata());
  }
  if (value.IsHolding<VtVec2fArray>()) {
    return copy_vec(value.UncheckedGet<VtVec2fArray>().cdata());
  }
  if (value.IsHolding<VtVec3fArray>()) {
    return copy_vec(value.UncheckedGet<VtVec3fArray>().cdata());
  }
  if (value.IsHolding<VtVec4fArray>()) {
    return copy_vec(value.UncheckedGet<VtVec4fArray>().cdata());
  }
  return nullptr;
}

template <typename EmitFn>
void ForEachMeshAttribute(size_t vertex_count, const VertexPrimvarMap& primvars,
                          const MeshAttributeRequests& mesh_attributes,
                          EmitFn&& emit_fn) {
  if (mesh_attributes.empty()) return;
  std::vector<float> scratch;
  for (const auto& [name, channels] : mesh_attributes) {
    auto it = primvars.find(TfToken(name));
    if (it == primvars.end()) continue;
    const float* src = ExtractAttributeBuffer(name, channels, vertex_count,
                                              it->second, &scratch);
    if (!src) continue;
    emit_fn(MeshAttributeName(name, channels), channels, src);
  }
}

// Adds the primvars in `mesh_attributes` that exist in `primvars` to `packed`
// as vertex attributes with the requested channel count.
void AddPackedMeshAttributes(mitsuba::PackedMesh& packed, size_t vertex_count,
                             const VertexPrimvarMap& primvars,
                             const MeshAttributeRequests& mesh_attributes) {
  ForEachMeshAttribute(
      vertex_count, primvars, mesh_attributes,
      [&](const std::string& attr_name, int channels, const float* src) {
        float* dst = packed.add_attribute(attr_name, channels);
        std::memcpy(dst, src, vertex_count * channels * sizeof(float));
      });
}

// Adds the primvars in `mesh_attributes` that exist in `primvars` to `mesh` as
// vertex attributes with the requested channel count. Float primvars are
// broadcast, and vec2 primvars are padded with zeros.
template <typename Mesh>
void AddMeshAttributes(Mesh* mesh, const VertexPrimvarMap& primvars,
                       const MeshAttributeRequests& mesh_attributes) {
  if (mesh_attributes.empty()) return;
  const size_t vertex_count = mesh->vertex_count();
  ForEachMeshAttribute(
      vertex_count, primvars, mesh_attributes,
      [&](const std::string& attr_name, int channels, const float* src) {
        mesh->add_attribute(attr_name,
                            LoadFloatTensor<Mesh>(src, vertex_count, channels));
      });
}

template <typename ArrayT>
const typename ArrayT::value_type* FindVertexPrimvar(
    const VertexPrimvarMap& primvars, const TfToken& name,
    size_t vertex_count) {
  auto it = primvars.find(name);
  if (it == primvars.end() || !it->second.IsHolding<ArrayT>()) return nullptr;
  const auto& arr = it->second.UncheckedGet<ArrayT>();
  return arr.size() == vertex_count ? arr.cdata() : nullptr;
}

}  // namespace

MI_VARIANT mitsuba::ref<mitsuba::Shape<Float, Spectrum>>
PrimTranslator<Float, Spectrum>::BuildMesh(
    const std::string& id, const VtIntArray& face_indices,
    const VertexPrimvarMap& primvars,
    const MeshAttributeRequests& mesh_attributes, mitsuba::Object* bsdf,
    mitsuba::Object* emitter_ptr, mitsuba::Object* sensor_ptr,
    const std::string& visibility, mitsuba::Object* interior_medium,
    mitsuba::Object* exterior_medium, const PluginSpecNode* shape_spec) {
  using Mesh = mitsuba::Mesh<Float, Spectrum>;

  auto points_it = primvars.find(HdTokens->points);
  if (points_it == primvars.end()) {
    TF_RUNTIME_ERROR("Mesh %s has no points.", id.c_str());
    return nullptr;
  }

  const auto& points_array = points_it->second.UncheckedGet<VtVec3fArray>();
  size_t vertex_count = points_array.size();
  if (vertex_count == 0) return nullptr;

  size_t face_count = face_indices.size() / 3;
  if (face_count == 0) return nullptr;

  const GfVec3f* normals_ptr = FindVertexPrimvar<VtVec3fArray>(
      primvars, HdTokens->normals, vertex_count);
  const bool has_normals = normals_ptr != nullptr;

  const GfVec2f* texcoords_ptr =
      FindVertexPrimvar<VtVec2fArray>(primvars, _tokens->st, vertex_count);

  mitsuba::Properties props;
  props.set_id(id);
  // Without authored normals the mesh is flat shaded. Requesting face normals
  // keeps Mitsuba from deriving smooth shading normals of its own: normal
  // computation is handled explicitly by the hydra delegate.
  props.set("face_normals", !has_normals);
  props.set("visibility", visibility);
  if (emitter_ptr != nullptr) {
    props.set("emitter", emitter_ptr);
  }
  if (sensor_ptr != nullptr) {
    props.set("sensor", sensor_ptr);
  }
  if (interior_medium != nullptr) {
    props.set("interior", interior_medium);
  }
  if (exterior_medium != nullptr) {
    props.set("exterior", exterior_medium);
  }
  if (bsdf != nullptr) {
    props.set("bsdf", bsdf);
  }
  if (shape_spec != nullptr && !shape_spec->Empty()) {
    MergePluginProperties(props, *shape_spec,
                          mitsuba::Shape<Float, Spectrum>::Variant);
  }
  bool flip_normals = false;
  mitsuba::ref<Mesh> mesh;
  try {
    flip_normals = props.get<bool>("flip_normals", false);
    props.remove_property("flip_normals");
    mesh = new Mesh(props);
    WarnUnqueriedProperties(props, "shape", id);
  } catch (const std::exception& e) {
    TF_WARN("Failed to create mesh '%s': %s", id.c_str(), e.what());
    return nullptr;
  }
  if (mesh->id().empty()) {
    mesh->set_id(id);
  }

  const bool use_vertex_normals = has_normals && !mesh->has_face_normals();
  mitsuba::PackedMesh packed(
      dr::backend_v<Float>, vertex_count, face_count,
      mitsuba::make_layout(use_vertex_normals, texcoords_ptr != nullptr));

  const GfVec3f* points_ptr = points_array.cdata();
  float* vrec = packed.vertices.data();
  for (size_t i = 0; i < vertex_count; ++i, vrec += mitsuba::MeshVertexStride) {
    const GfVec3f& p = points_ptr[i];
    vrec[mitsuba::PackedPositionOffset + 0] = p[0];
    vrec[mitsuba::PackedPositionOffset + 1] = p[1];
    vrec[mitsuba::PackedPositionOffset + 2] = p[2];
    packed.bbox.expand(mitsuba::PackedMesh::ScalarPoint3f(p[0], p[1], p[2]));
    if (use_vertex_normals) {
      const GfVec3f& n = normals_ptr[i];
      vrec[mitsuba::PackedFrameOffset + 0] = n[0];
      vrec[mitsuba::PackedFrameOffset + 1] = n[1];
      vrec[mitsuba::PackedFrameOffset + 2] = n[2];
    } else {
      vrec[mitsuba::PackedFrameOffset + 0] = 0.f;
      vrec[mitsuba::PackedFrameOffset + 1] = 0.f;
      vrec[mitsuba::PackedFrameOffset + 2] = 0.f;
    }
    if (texcoords_ptr) {
      // Mitsuba's v axis points down.
      const GfVec2f& uv = texcoords_ptr[i];
      vrec[mitsuba::PackedTexcoordOffset + 0] = uv[0];
      vrec[mitsuba::PackedTexcoordOffset + 1] = 1.f - uv[1];
    } else {
      vrec[mitsuba::PackedTexcoordOffset + 0] = 0.f;
      vrec[mitsuba::PackedTexcoordOffset + 1] = 0.f;
    }
  }

  const int* faces_in = face_indices.cdata();
  uint32_t* frec = packed.faces.data();
  for (size_t i = 0; i < face_count; ++i, frec += mitsuba::MeshFaceStride) {
    frec[0] = static_cast<uint32_t>(faces_in[i * 3 + 0]);
    frec[1] = static_cast<uint32_t>(faces_in[i * 3 + 1]);
    frec[2] = static_cast<uint32_t>(faces_in[i * 3 + 2]);
    frec[3] = 0u;
  }

  if (flip_normals) {
    packed.set_transform(ScalarAffineTransform4f(), /*flip_normals=*/true);
    packed.transform_records();
  }

  AddPackedMeshAttributes(packed, vertex_count, primvars, mesh_attributes);
  mesh->from_packed(std::move(packed));
  return mitsuba::ref<mitsuba::Shape<Float, Spectrum>>(mesh.get());
}

MI_VARIANT void PrimTranslator<Float, Spectrum>::UpdateMeshInPlace(
    mitsuba::Object* mesh_obj, const VtIntArray& face_indices,
    const VertexPrimvarMap& primvars,
    const MeshAttributeRequests& mesh_attributes, HdDirtyBits dirty_bits,
    bool flip_normals) {
  using Mesh = mitsuba::Mesh<Float, Spectrum>;
  using TensorXf32 = typename Mesh::TensorXf32;
  using TensorXu32 = typename Mesh::TensorXu32;
  auto* mesh = dynamic_cast<Mesh*>(mesh_obj);
  if (!mesh) return;

  auto points_it = primvars.find(HdTokens->points);
  if (points_it == primvars.end()) return;
  const auto& points_array = points_it->second.UncheckedGet<VtVec3fArray>();
  size_t vertex_count = points_array.size();
  size_t face_count = face_indices.size() / 3;
  if (vertex_count == 0 || face_count == 0) return;

  TraversalCallback cb(/*recurse_objects=*/false);
  mesh->traverse(&cb);

  const bool update_topology_and_uvs =
      (dirty_bits &
       (HdChangeTracker::DirtyTopology | HdChangeTracker::DirtyPrimvar |
        HdChangeTracker::DirtyNormals)) != 0 ||
      vertex_count != mesh->vertex_count() || face_count != mesh->face_count();

  std::vector<std::string> keys = {"positions"};
  cb.set<TensorXf32>("positions", LoadFloatTensor<Mesh>(points_array.cdata(),
                                                        vertex_count, 3));
  if (update_topology_and_uvs) {
    if (flip_normals) {
      std::vector<uint32_t> flipped_faces(face_count * 3);
      const int* faces_in = face_indices.cdata();
      for (size_t i = 0; i < face_count; ++i) {
        flipped_faces[i * 3 + 0] = static_cast<uint32_t>(faces_in[i * 3 + 2]);
        flipped_faces[i * 3 + 1] = static_cast<uint32_t>(faces_in[i * 3 + 1]);
        flipped_faces[i * 3 + 2] = static_cast<uint32_t>(faces_in[i * 3 + 0]);
      }
      cb.set<TensorXu32>(
          "faces", LoadFaceTensor<Mesh>(flipped_faces.data(), face_count));
    } else {
      cb.set<TensorXu32>(
          "faces", LoadFaceTensor<Mesh>(face_indices.cdata(), face_count));
    }
    keys.push_back("faces");
  }

  auto normals_it = primvars.find(HdTokens->normals);
  if (normals_it != primvars.end() && mesh->has_normals()) {
    const auto& normals_array = normals_it->second.UncheckedGet<VtVec3fArray>();
    if (flip_normals) {
      VtVec3fArray flipped_normals(normals_array.size());
      for (size_t i = 0; i < normals_array.size(); ++i) {
        flipped_normals[i] = -normals_array[i];
      }
      cb.set<TensorXf32>("normals",
                         LoadFloatTensor<Mesh>(flipped_normals.cdata(),
                                               flipped_normals.size(), 3));
    } else {
      cb.set<TensorXf32>("normals",
                         LoadFloatTensor<Mesh>(normals_array.cdata(),
                                               normals_array.size(), 3));
    }
    keys.push_back("normals");
  } else if (mesh->has_face_normals()) {
    // Keep Mitsuba from recomputing vertex normals for flat-shaded meshes;
    // meshes with `mitsuba:shape:face_normals = false` and no authored USD
    // normals omit "normals" so Mitsuba recomputes smooth normals on update.
    keys.push_back("normals");
  }

  if (update_topology_and_uvs) {
    auto texcoords_it = primvars.find(_tokens->st);
    if (texcoords_it != primvars.end() && mesh->has_texcoords()) {
      // Mitsuba's v axis points down.
      VtVec2fArray texcoords =
          texcoords_it->second.UncheckedGet<VtVec2fArray>();
      for (GfVec2f& uv : texcoords) uv[1] = 1.f - uv[1];
      cb.set<TensorXf32>(
          "texcoords",
          LoadFloatTensor<Mesh>(texcoords.cdata(), texcoords.size(), 2));
      keys.push_back("texcoords");
    }
  }
  // The vertex count, user primvars or requested attributes may have changed,
  // so remove and re-add custom attributes.
  const bool update_attributes =
      update_topology_and_uvs || !mesh_attributes.empty();
  if (update_attributes) {
    for (const auto& [key, value] : cb.data) {
      if (absl::StartsWith(key, kVertexAttributePrefix)) {
        mesh->remove_attribute(key);
      }
    }
  }

  mesh->parameters_changed(keys);
  if (update_attributes) {
    AddMeshAttributes(mesh, primvars, mesh_attributes);
  }
}

MI_VARIANT void PrimTranslator<Float, Spectrum>::AttachMeshAttributes(
    mitsuba::Object* mesh_obj, const VertexPrimvarMap& primvars,
    const MeshAttributeRequests& mesh_attributes) {
  AddMeshAttributes(dynamic_cast<mitsuba::Mesh<Float, Spectrum>*>(mesh_obj),
                    primvars, mesh_attributes);
}

MI_VARIANT mitsuba::ref<mitsuba::Shape<Float, Spectrum>>
PrimTranslator<Float, Spectrum>::BuildCurves(
    const CurveSpec& spec, mitsuba::Object* bsdf, mitsuba::Object* emitter_ptr,
    mitsuba::Object* sensor_ptr, mitsuba::Object* interior_medium,
    mitsuba::Object* exterior_medium, const PluginSpecNode* shape_spec) {
  static const absl::NoDestructor<std::string> kCurveResourcePath([]() {
    if (auto plugin =
            PlugRegistry::GetInstance().GetPluginWithName("hdMitsuba")) {
      return plugin->GetResourcePath() + "/curve.txt";
    }
    return std::string();
  }());

  const std::string id_str = spec.id.GetAsString();
  mitsuba::Properties props(spec.plugin_name);
  props.set_id(id_str);
  props.set("visibility", spec.visibility);
  if (!kCurveResourcePath->empty()) {
    props.set("filename", *kCurveResourcePath);
  } else {
    TF_RUNTIME_ERROR("Failed to find plugin 'hdMitsuba' to locate resources.");
  }
  if (bsdf != nullptr) {
    props.set("bsdf", bsdf);
  }
  if (emitter_ptr != nullptr) {
    props.set("emitter", emitter_ptr);
  }
  if (sensor_ptr != nullptr) {
    props.set("sensor", sensor_ptr);
  }
  if (interior_medium != nullptr) {
    props.set("interior", interior_medium);
  }
  if (exterior_medium != nullptr) {
    props.set("exterior", exterior_medium);
  }
  if (shape_spec != nullptr && !shape_spec->Empty()) {
    MergePluginProperties(props, *shape_spec,
                          mitsuba::Shape<Float, Spectrum>::Variant);
  }

  mitsuba::ref<mitsuba::Shape<Float, Spectrum>> shape;
  try {
    shape =
        mitsuba::PluginManager::instance()
            ->template create_object<mitsuba::Shape<Float, Spectrum>>(props);
    WarnUnqueriedProperties(props, "shape", id_str);
  } catch (const std::exception& e) {
    TF_WARN("Failed to create curves '%s': %s", id_str.c_str(), e.what());
    return nullptr;
  }
  if (shape->id().empty()) {
    shape->set_id(id_str);
  }

  TraversalCallback cb(/*recurse_objects=*/false);
  shape->traverse(&cb);

  using FloatStorage = mitsuba::DynamicBuffer<dr::float32_array_t<Float>>;
  using IntStorage = mitsuba::DynamicBuffer<dr::uint32_array_t<Float>>;
  using ScalarSize = typename mitsuba::Shape<Float, Spectrum>::ScalarSize;

  using Point3f = mitsuba::Point<float, 3>;
  using Vector3f = mitsuba::Vector<float, 3>;
  const size_t num_floats = spec.control_points.size();
  cb.set<ScalarSize>("control_point_count", num_floats / 4);

  if (spec.transform == ScalarAffineTransform4f()) {
    cb.set<FloatStorage>(
        "control_points",
        dr::load<FloatStorage>(spec.control_points.data(), num_floats));
  } else {
    const float world_scale =
        (dr::norm(spec.transform * Vector3f(1.f, 0.f, 0.f)) +
         dr::norm(spec.transform * Vector3f(0.f, 1.f, 0.f)) +
         dr::norm(spec.transform * Vector3f(0.f, 0.f, 1.f))) /
        3.f;
    std::vector<float> world_control_points(num_floats);
    const float* src = spec.control_points.data();
    float* dst = world_control_points.data();
    for (size_t i = 0; i < num_floats; i += 4) {
      Point3f p = spec.transform * Point3f(src[i], src[i + 1], src[i + 2]);
      dst[i + 0] = p[0];
      dst[i + 1] = p[1];
      dst[i + 2] = p[2];
      dst[i + 3] = src[i + 3] * world_scale;
    }
    cb.set<FloatStorage>(
        "control_points",
        dr::load<FloatStorage>(world_control_points.data(), num_floats));
  }
  cb.set<IntStorage>("segment_indices",
                     dr::load<IntStorage>(spec.segment_indices.data(),
                                          spec.segment_indices.size()));
  shape->parameters_changed();
  return shape;
}

namespace {

// The 'ellipsoids' plugin keeps each particle as one interleaved record of
// centre (3), scale (3) and quaternion (4) floats, and its "data" property
// accepts exactly that layout. Handing it pre-interleaved data skips the
// gather/scatter pass it would otherwise run to assemble the same buffer from
// separate "centers", "scales" and "quaternions" tensors.
constexpr size_t kEllipsoidStride = 10;

bool ParticleFieldSizesValid(const ParticleFieldSpec& spec,
                             const std::string& id_str) {
  const size_t count = spec.points.size();
  if (spec.scales.size() == count && spec.orientations.size() == count &&
      spec.opacities.size() == count) {
    return true;
  }
  TF_WARN(
      "Particle field %s has mismatched primvar sizes (positions: %zu, "
      "scales: %zu, orientations: %zu, opacities: %zu), skipping.",
      id_str.c_str(), count, spec.scales.size(), spec.orientations.size(),
      spec.opacities.size());
  return false;
}

// Splits the prim transform into the uniform scale and rigid rotation that can
// be folded into per-particle scales and orientations. Centres are transformed
// by the full matrix, so only the scale/rotation part needs decomposing.
std::pair<GfQuatf, float> DecomposeParticleFieldTransform(
    const GfMatrix4d& transform, const std::string& id_str) {
  GfMatrix4d r_mat, u_mat, p_mat;
  GfVec3d scale_vec, trans_vec;
  if (!transform.Factor(&r_mat, &scale_vec, &u_mat, &trans_vec, &p_mat)) {
    TF_WARN(
        "Singular transform matrix for particle field %s, ignoring transform "
        "scale/rotation",
        id_str.c_str());
    return {GfQuatf(1.0f), 1.0f};
  }

  const double scale_eps = 1e-3 * std::abs(scale_vec[0]);
  if (std::abs(scale_vec[1] - scale_vec[0]) > scale_eps ||
      std::abs(scale_vec[2] - scale_vec[0]) > scale_eps) {
    TF_WARN(
        "Non-uniform transform scale (%f, %f, %f) on particle field %s is not "
        "supported; applying x-axis scale uniformly.",
        scale_vec[0], scale_vec[1], scale_vec[2], id_str.c_str());
  }
  return {GfQuatf(u_mat.ExtractRotation().GetQuat()),
          static_cast<float>(scale_vec[0])};
}

// Bakes the prim transform into the interleaved per-particle records. The
// plugin rejects "to_world" and "scale_factor" unless it is loading a PLY
// file, so the transform has to be applied on this side.
template <typename Storage>
Storage PackParticleField(const ParticleFieldSpec& spec,
                          const std::string& id_str) {
  const auto [rotation, scale_factor] =
      DecomposeParticleFieldTransform(spec.transform, id_str);

  const size_t count = spec.points.size();
  std::vector<float> packed(count * kEllipsoidStride);
  for (size_t i = 0; i < count; ++i) {
    float* record = packed.data() + i * kEllipsoidStride;

    const GfVec3f center(spec.transform.Transform(spec.points[i]));
    record[0] = center[0];
    record[1] = center[1];
    record[2] = center[2];

    record[3] = spec.scales[i][0] * scale_factor;
    record[4] = spec.scales[i][1] * scale_factor;
    record[5] = spec.scales[i][2] * scale_factor;

    // USD does not guarantee unit-length orientations, and the plugin only
    // normalizes on its PLY path - a non-unit quaternion here would shear the
    // ellipsoid rather than just rotate it.
    const GfQuatf quat = (rotation * spec.orientations[i]).GetNormalized();
    const GfVec3f& imaginary = quat.GetImaginary();
    record[6] = imaginary[0];
    record[7] = imaginary[1];
    record[8] = imaginary[2];
    record[9] = quat.GetReal();
  }
  return dr::load<Storage>(packed.data(), packed.size());
}

// SH coefficients in the plugin's flat (count, num_coeffs * 3) layout. GfVec3f
// is three packed floats, so the prim's array is already that layout and loads
// as-is. Without coefficients, or with a size that disagrees with the declared
// degree, fall back to a uniform white DC term.
template <typename Storage>
Storage LoadShCoefficients(const ParticleFieldSpec& spec) {
  const size_t count = spec.points.size();
  if (!spec.sh_coeffs.empty()) {
    const size_t num_coeffs = (spec.sh_degree + 1) * (spec.sh_degree + 1);
    if (spec.sh_coeffs.size() == count * num_coeffs) {
      return dr::load<Storage>(spec.sh_coeffs.cdata(), count * num_coeffs * 3);
    }
    TF_WARN(
        "SH coefficients size mismatch: %zu vs expected %zu. Defaulting to "
        "uniform white DC color.",
        spec.sh_coeffs.size(), count * num_coeffs);
  }
  return dr::full<Storage>(1.0f, count * 3);
}

// Minimum opacity threshold when adaptive extent clamping is active.
// In Mitsuba's EllipsoidsData::compute_extents(), extents are scaled by
// sqrt(2 * log(opacity / 0.01)). Values <= 0.01 produce 0 or NaN extents, which
// create degenerate or NaN triangles in the BVH. Clamping >= 0.0101 ensures a
// positive minimum extent (~0.141 sigma) while shrinking low-opacity shells.
constexpr float kMinAdaptiveClampingOpacity = 0.0101f;

template <typename Storage>
Storage LoadOpacities(const ParticleFieldSpec& spec) {
  const size_t count = spec.opacities.size();
  Storage loaded = dr::load<Storage>(spec.opacities.cdata(), count);
  return dr::maximum(std::move(loaded), kMinAdaptiveClampingOpacity);
}

}  // namespace

MI_VARIANT mitsuba::ref<mitsuba::Shape<Float, Spectrum>> PrimTranslator<
    Float, Spectrum>::BuildParticleField(const ParticleFieldSpec& spec) {
  const std::string id_str = spec.id.GetAsString();
  const size_t count = spec.points.size();
  if (count == 0 || !ParticleFieldSizesValid(spec, id_str)) {
    return nullptr;
  }

  using FloatStorage = mitsuba::DynamicBuffer<dr::float32_array_t<Float>>;
  using TensorXf32 = dr::Tensor<FloatStorage>;

  mitsuba::Properties props("ellipsoidsmesh");
  props.set("extent_adaptive_clamping", true);
  props.set("data", mitsuba::Any(TensorXf32(
                        PackParticleField<FloatStorage>(spec, id_str),
                        {count, kEllipsoidStride})));
  props.set("opacities", mitsuba::Any(TensorXf32(
                             LoadOpacities<FloatStorage>(spec), {count, 1})));

  FloatStorage sh_coeffs = LoadShCoefficients<FloatStorage>(spec);
  const size_t sh_width = dr::width(sh_coeffs) / count;
  props.set("sh_coeffs",
            mitsuba::Any(TensorXf32(std::move(sh_coeffs), {count, sh_width})));

  mitsuba::ref<mitsuba::Shape<Float, Spectrum>> shape =
      mitsuba::PluginManager::instance()
          ->template create_object<mitsuba::Shape<Float, Spectrum>>(props);
  shape->set_id(id_str);

  return shape;
}

// Pushes new particle data into an existing shape instead of re-creating it.
// Pure SH edits stay cheap without rebuilding the proxy mesh, while opacity
// edits trigger a proxy mesh recomputation when adaptive clamping is active.
MI_VARIANT void PrimTranslator<Float, Spectrum>::UpdateParticleFieldInPlace(
    mitsuba::Shape<Float, Spectrum>* shape, const ParticleFieldSpec& spec) {
  using FloatStorage = mitsuba::DynamicBuffer<dr::float32_array_t<Float>>;

  const std::string id_str = spec.id.GetAsString();
  if (spec.points.empty() || !ParticleFieldSizesValid(spec, id_str)) {
    return;
  }

  TraversalCallback cb;
  shape->traverse(&cb);

  std::vector<std::string> changed;
  if (spec.geometry_dirty) {
    cb.set<FloatStorage>("data", PackParticleField<FloatStorage>(spec, id_str));
    changed.emplace_back("data");
  }
  if (spec.opacities_dirty) {
    cb.set<FloatStorage>("opacities", LoadOpacities<FloatStorage>(spec));
    changed.emplace_back("opacities");
    // Mitsuba's EllipsoidsMesh only calls recompute_mesh() when "data" is in
    // `changed`. When adaptive extent clamping is active, proxy shell extents
    // depend on opacities, so include "data" to trigger mesh recomputation.
    if (!spec.geometry_dirty) {
      changed.emplace_back("data");
    }
  }
  if (spec.sh_dirty) {
    cb.set<FloatStorage>("sh_coeffs", LoadShCoefficients<FloatStorage>(spec));
    changed.emplace_back("sh_coeffs");
  }

  if (changed.empty()) {
    return;
  }
  shape->parameters_changed(changed);
}

namespace {

// Returns a texture that evaluates to the color of the point hit on an
// `ellipsoids` shape, and adds the attribute it reads to `shape_props`.
//
// The `ellipsoids` shape only exposes per-ellipsoid attributes through
// `eval_attribute_1/3`, which `mesh_attribute` textures do not call for
// spectra. Instead, look up the colors in a `lut` texture indexed by the
// point index, which it reads through `eval_attribute_1`.
template <typename Float, typename Spectrum>
mitsuba::ref<mitsuba::Object> PointColorTexture(
    const VtVec3fArray& colors, mitsuba::Properties* shape_props) {
  using FloatStorage = mitsuba::DynamicBuffer<dr::float32_array_t<Float>>;
  using TensorXf32 = dr::Tensor<FloatStorage>;
  using Texture = mitsuba::Texture<Float, Spectrum>;

  const size_t count = colors.size();
  std::vector<float> indices(count);
  std::iota(indices.begin(), indices.end(), 0.f);
  shape_props->set(
      "vertex_point_index",
      mitsuba::Any(TensorXf32(dr::load<FloatStorage>(indices.data(), count),
                              {count, 1})));
  mitsuba::Properties index_props("mesh_attribute");
  index_props.set("name", "vertex_point_index");
  mitsuba::Properties lut_props("lut");
  lut_props.set("input", mitsuba::PluginManager::instance()->create_object(
                             index_props, Texture::Variant, Texture::Type));
  lut_props.set("filter_type", "nearest");
  lut_props.set("input_max", static_cast<float>(count) - 1.f);
  lut_props.set("data", mitsuba::Any(TensorXf32(
                            dr::load<FloatStorage>(colors.cdata(), count * 3),
                            {count, 3})));
  return mitsuba::PluginManager::instance()->create_object(
      lut_props, Texture::Variant, Texture::Type);
}

}  // namespace

MI_VARIANT mitsuba::ref<mitsuba::Shape<Float, Spectrum>>
PrimTranslator<Float, Spectrum>::BuildPoints(
    const std::string& id, const ImplicitSurface& points,
    const ScalarAffineTransform4f& to_world, mitsuba::Object* bsdf,
    const std::string& visibility) {
  using FloatStorage = mitsuba::DynamicBuffer<dr::float32_array_t<Float>>;
  using TensorXf32 = dr::Tensor<FloatStorage>;
  using Point3f = mitsuba::Point<float, 3>;
  using Vector3f = mitsuba::Vector<float, 3>;

  const size_t count = points.points.size();
  const float scale = dr::norm(to_world * Vector3f(1.f, 0.f, 0.f));
  std::vector<float> data(count * kEllipsoidStride, 0.f);
  for (size_t i = 0; i < count; ++i) {
    float* record = data.data() + i * kEllipsoidStride;
    const GfVec3f& point = points.points[i];
    dr::store(record, to_world * Point3f(point[0], point[1], point[2]));
    std::fill_n(
        record + 3, 3,
        scale * (points.radii.empty() ? points.radius : points.radii[i]));
    record[9] = 1.f;  // The real part of the identity quaternion.
  }
  mitsuba::Properties props("ellipsoids");
  props.set("extent", 1.f);
  props.set("visibility", visibility);
  props.set("data", mitsuba::Any(TensorXf32(
                        dr::load<FloatStorage>(data.data(), data.size()),
                        {count, kEllipsoidStride})));
  if (bsdf != nullptr) {
    props.set("bsdf", bsdf);
  } else if (!points.colors.empty()) {
    mitsuba::Properties bsdf_props("diffuse");
    if (count == 1) {
      // The `lut` texture of PointColorTexture requires at least two entries.
      const GfVec3f& color = points.colors[0];
      bsdf_props.set("reflectance",
                     mitsuba::Color<float, 3>(color[0], color[1], color[2]));
    } else {
      bsdf_props.set("reflectance",
                     PointColorTexture<Float, Spectrum>(points.colors, &props));
    }
    props.set("bsdf", mitsuba::PluginManager::instance()->create_object(
                          bsdf_props, mitsuba::BSDF<Float, Spectrum>::Variant,
                          mitsuba::BSDF<Float, Spectrum>::Type));
  }
  mitsuba::ref<mitsuba::Shape<Float, Spectrum>> shape =
      mitsuba::PluginManager::instance()
          ->template create_object<mitsuba::Shape<Float, Spectrum>>(props);
  shape->set_id(id);
  return shape;
}

using mitsuba::Color;
using mitsuba::MuellerMatrix;
using mitsuba::Spectrum;

MI_INSTANTIATE_CLASS(PrimTranslator)

PXR_NAMESPACE_CLOSE_SCOPE
