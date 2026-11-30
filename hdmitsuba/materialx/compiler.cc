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

#include "hdmitsuba/materialx/compiler.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <initializer_list>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/container/inlined_vector.h>
#include <absl/strings/match.h>
#include <absl/types/span.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/spectrum.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/materialSchema.h>
#include <pxr/usd/ar/resolverContextBinder.h>
#include <pxr/usd/ar/resolverScopedCache.h>
#include <pxr/usd/usd/stage.h>
#include <pxr/usdImaging/usdImaging/dataSourceMaterial.h>
#include <pxr/usdImaging/usdImaging/dataSourceStageGlobals.h>

#include "hdmitsuba/material.h"
#include "hdmitsuba/materialx/document_builder.h"
#include "hdmitsuba/materialx/evaluator.h"
#include "hdmitsuba/materialx/expr_lower.h"
#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/optimizer.h"
#include "hdmitsuba/materialx/program.h"
#include "hdmitsuba/materialx/shader_lower.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

struct MaterialXParamState {
  struct Binding {
    TfToken color_space;
    // Per-component `(bsdf, edf)` slots (`kMaxImm` for dead/absent).
    absl::InlinedVector<std::pair<uint16_t, uint16_t>, 4> slots;
  };

  absl::flat_hash_map<mtlx_detail::ParamKey, Binding> bindings;
};

namespace {

namespace mtlx = mitsuba::mtlx;
using mitsuba::Object;
using mitsuba::ObjectType;
using mitsuba::PluginManager;
using mitsuba::Properties;
using mitsuba::ref;
using mtlx::kInvalidNode;
using mtlx::NodeId;
using mtlx_detail::LoweredDocument;
using mtlx_detail::LoweredProgram;
using mtlx_detail::SymbolicImage;

using LookupTextureFn = std::function<const CachedTexture*(const TextureKey&)>;

TextureKey MakeAlphaKey(TextureKey key) {
  key.channel = 3;
  key.color_space.clear();
  return key;
}

template <typename Vec>
void CompactVec(Vec& vec, absl::Span<const uint16_t> live) {
  for (size_t i = 0; i < live.size(); ++i) {
    if (i != live[i]) vec[i] = std::move(vec[live[i]]);
  }
  vec.resize(live.size());
}

void CollectLiveImages(const mtlx::Program& prog,
                       std::vector<SymbolicImage>& images,
                       absl::flat_hash_set<TextureKey>& texture_keys) {
  if (images.empty()) return;
  auto [live_main, live_regions] = mtlx::ComputeLiveMask(prog);
  // Track consumers per image: -2 = dead, 0..3 = only `Op::Chan(k)`,
  // -1 = multi-channel or non-`Chan` consumer.
  std::vector<int> img_single_ch(images.size(), -2);
  auto scan_scope = [&](absl::Span<const mtlx::Node> nodes,
                        absl::Span<const NodeId> extra_args,
                        absl::Span<const uint8_t> live,
                        std::initializer_list<NodeId> roots) {
    auto record_use = [&](NodeId id, int ch) {
      if (id == kInvalidNode || !live[id] || nodes[id].op != mtlx::Op::Image) {
        return;
      }
      int& slot = img_single_ch[nodes[id].imm];
      slot = (ch >= 0 && ch <= 3 && (slot == -2 || slot == ch)) ? ch : -1;
    };
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (!live[i]) continue;
      const mtlx::Node& n = nodes[i];
      if (n.op == mtlx::Op::Chan) {
        record_use(n.args[0], static_cast<int>(n.imm));
      } else {
        mtlx::ForEachValidArg(n, extra_args,
                              [&](NodeId a) { record_use(a, -1); });
      }
    }
    for (NodeId r : roots) record_use(r, -1);
  };

  scan_scope(prog.nodes, prog.extra_args, live_main,
             {prog.result_root, prog.opacity_root});
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (live_regions[k].empty()) continue;
    const mtlx::Region& r = prog.regions[k];
    scan_scope(r.nodes, r.extra_args, live_regions[k],
               {r.height_root, r.tc_root});
  }

  for (size_t idx = 0; idx < images.size(); ++idx) {
    int ch = img_single_ch[idx];
    if (ch == -2) continue;
    SymbolicImage& img = images[idx];
    // Narrow multi-channel images consumed through a single `Op::Chan(k)` to a
    // single-channel texture (4x less VRAM and uniform 1-channel IR): raw
    // images for RGB channels, and alpha-only reads even on color-spaced
    // images (alpha is always linear).
    if (img.color_key.channel < 0 &&
        ((ch >= 0 && ch <= 2 && img.color_key.color_space.empty()) ||
         (ch == 3 && img.has_alpha))) {
      if (ch == 3) img.color_key.color_space.clear();
      img.color_key.channel = ch;
      img.has_alpha = false;
      img.is_vector2 = false;
    }
    texture_keys.insert(img.color_key);
    if (img.has_alpha) texture_keys.insert(MakeAlphaKey(img.color_key));
  }
}

NodeId ResolveOneImage(mtlx::IrBuilder& b, const SymbolicImage& img, NodeId u,
                       NodeId v, NodeId def_val,
                       const LookupTextureFn& lookup_texture,
                       std::vector<ref<Object>>& inputs) {
  NodeId def_out = img.color_key.channel >= 0
                       ? b.Chan(def_val, img.color_key.channel)
                       : def_val;
  const CachedTexture* cached_color = lookup_texture(img.color_key);
  if (!cached_color || !cached_color->texture) return def_out;
  const CachedTexture* cached_alpha = nullptr;
  if (img.has_alpha && cached_color->has_alpha) {
    cached_alpha = lookup_texture(MakeAlphaKey(img.color_key));
    if (!cached_alpha || !cached_alpha->texture) return def_out;
  }

  auto sample_tex = [&](const CachedTexture& cached,
                        uint8_t out_ch = 0) -> NodeId {
    auto it = std::find(inputs.begin(), inputs.end(), cached.texture);
    if (it == inputs.end()) {
      if (inputs.size() >= mtlx::kMaxImm) {
        throw std::runtime_error("materialx: too many texture inputs");
      }
      it = inputs.insert(inputs.end(), cached.texture);
    }
    uint16_t idx = static_cast<uint16_t>(it - inputs.begin());
    uint8_t read_ch = cached.channel_count == 1 ? 1 : 3;
    uint8_t ch = out_ch ? out_ch : read_ch;
    if (u == kInvalidNode) {
      return b.Emit(mtlx::Op::SampleInput, {}, idx, ch, read_ch);
    }
    return b.Emit(mtlx::Op::SampleInputUV, {u, v}, idx, ch, read_ch);
  };

  uint8_t color_ch =
      (img.is_vector2 && cached_color->channel_count != 1) ? 2 : 0;
  NodeId result = sample_tex(*cached_color, color_ch);
  if (img.has_alpha) {
    result = b.Vec4(result, cached_alpha ? sample_tex(*cached_alpha) : b.One());
  }
  using OobMode = SymbolicImage::OobMode;
  if (img.u_oob != OobMode::None || img.v_oob != OobMode::None) {
    auto oob_axis = [&](NodeId c) {
      return b.Add(b.Emit(mtlx::Op::Lt, {c, b.Zero()}),
                   b.Emit(mtlx::Op::Lt, {b.One(), c}));
    };
    auto oob_val = [&](OobMode mode) {
      return mode == OobMode::Black ? b.Zero() : def_out;
    };
    if (img.u_oob == img.v_oob) {
      result =
          b.Select(b.Add(oob_axis(u), oob_axis(v)), oob_val(img.u_oob), result);
    } else {
      if (img.u_oob != OobMode::None) {
        result = b.Select(oob_axis(u), oob_val(img.u_oob), result);
      }
      if (img.v_oob != OobMode::None) {
        result = b.Select(oob_axis(v), oob_val(img.v_oob), result);
      }
    }
  }
  return result;
}

struct ResolveContext {
  const mtlx::Program& prog;
  absl::Span<const SymbolicImage> images;
  const LookupTextureFn& lookup_texture;
  std::vector<ref<Object>>& inputs;
  absl::Span<const uint16_t> region_remap;
};

std::vector<NodeId> ReplayResolvedScope(mtlx::IrBuilder& b, ResolveContext& ctx,
                                        absl::Span<const mtlx::Node> nodes,
                                        absl::Span<const NodeId> extra_args,
                                        absl::Span<const uint8_t> live) {
  std::vector<NodeId> remap(nodes.size(), kInvalidNode);
  for (size_t i = 0; i < nodes.size(); ++i) {
    if (!live[i]) continue;
    const mtlx::Node& n = nodes[i];
    if (n.op == mtlx::Op::Const) {
      remap[i] = b.Const(ctx.prog.consts[n.imm]);
    } else if (n.op == mtlx::Op::Param) {
      remap[i] = b.ParamRef(n.imm);
    } else if (n.op == mtlx::Op::Image) {
      bool default_uv = n.arity == 1;
      NodeId u = default_uv ? kInvalidNode : remap[n.args[0]];
      NodeId v = default_uv ? kInvalidNode : remap[n.args[1]];
      NodeId def_val = remap[default_uv ? n.args[0] : n.args[2]];
      remap[i] = ResolveOneImage(b, ctx.images[n.imm], u, v, def_val,
                                 ctx.lookup_texture, ctx.inputs);
    } else if (n.op == mtlx::Op::HeightToNormal) {
      uint16_t new_r = ctx.region_remap[n.imm];
      remap[i] = new_r == mtlx::kMaxImm ? b.ConstRgb(0.5, 0.5, 1.0)
                                        : b.Emit(mtlx::Op::HeightToNormal,
                                                 {remap[n.args[0]]}, new_r);
    } else {
      absl::InlinedVector<NodeId, 12> args;
      uint8_t orig_max_ch = 1, new_max_ch = 1;
      for (NodeId a : mtlx::NodeArgs(n, extra_args)) {
        if (a == kInvalidNode) {
          args.push_back(kInvalidNode);
          continue;
        }
        orig_max_ch = std::max(orig_max_ch, nodes[a].channels);
        NodeId ra = remap[a];
        new_max_ch = std::max(new_max_ch, b.Channels(ra));
        args.push_back(ra);
      }
      uint8_t explicit_ch =
          mtlx::ElementwiseArity(n.op) == 0
              ? n.channels
              : (n.channels < orig_max_ch ? std::min(n.channels, new_max_ch)
                                          : 0);
      remap[i] = b.Emit(n.op, args, n.imm, explicit_ch, n.flags);
    }
  }
  return remap;
}

// Pass 1 (`ProgramStage::Unresolved -> ProgramStage::Resolved`): replaces
// `Op::Image` with concrete `Op::SampleInput` / `Op::SampleInputUV` / fallback
// expressions via `IrBuilder` so missing textures and narrowed single-channel
// reads fold downstream. Fast no-op when `prog` contains no `Op::Image`.
std::pair<mtlx::Program, std::vector<ref<Object>>> ResolveImages(
    const mtlx::Program& prog, absl::Span<const SymbolicImage> images,
    const LookupTextureFn& lookup_texture) {
  auto has_image = [](absl::Span<const mtlx::Node> nodes) {
    return std::any_of(nodes.begin(), nodes.end(), [](const mtlx::Node& n) {
      return n.op == mtlx::Op::Image;
    });
  };
  bool any_image = has_image(prog.nodes);
  for (const mtlx::Region& r : prog.regions) any_image |= has_image(r.nodes);
  if (!any_image) return {prog, {}};

  std::vector<ref<Object>> inputs;
  auto [live_main, live_regions] = mtlx::ComputeLiveMask(prog);
  mtlx::Program out;
  out.params = prog.params;
  out.attr_names = prog.attr_names;
  out.thin_walled = prog.thin_walled;
  std::vector<uint16_t> region_remap(prog.regions.size(),
                                     static_cast<uint16_t>(mtlx::kMaxImm));
  ResolveContext ctx{prog, images, lookup_texture, inputs, region_remap};

  // Regions are stored bottom-up (nested `HeightToNormal` references
  // `imm < k`).
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (live_regions[k].empty()) continue;
    const mtlx::Region& r = prog.regions[k];
    mtlx::Region reg;
    mtlx::IrBuilder rb(reg, out);
    std::vector<NodeId> remap =
        ReplayResolvedScope(rb, ctx, r.nodes, r.extra_args, live_regions[k]);
    if (rb.IsVarying(remap[r.height_root])) {
      reg.height_root = remap[r.height_root];
      reg.tc_root = r.tc_root == kInvalidNode ? kInvalidNode : remap[r.tc_root];
      region_remap[k] = static_cast<uint16_t>(out.regions.size());
      out.regions.push_back(std::move(reg));
    }
  }

  mtlx::IrBuilder mb(out);
  std::vector<NodeId> remap =
      ReplayResolvedScope(mb, ctx, prog.nodes, prog.extra_args, live_main);
  auto remap_root = [&](NodeId id) {
    return id == kInvalidNode ? kInvalidNode : remap[id];
  };
  out.result_root = remap_root(prog.result_root);
  out.bsdf_root = remap_root(prog.bsdf_root);
  out.opacity_root = remap_root(prog.opacity_root);
  return {std::move(out), std::move(inputs)};
}

bool ProgramUsesUv(const mtlx::Program& prog) {
  auto scan = [&](absl::Span<const mtlx::Node> nodes) {
    return std::any_of(nodes.begin(), nodes.end(), [&](const mtlx::Node& n) {
      return n.op == mtlx::Op::GeomUV || n.op == mtlx::Op::SampleInput ||
             (n.op == mtlx::Op::HeightToNormal &&
              prog.regions[n.imm].tc_root == kInvalidNode);
    });
  };
  if (scan(prog.nodes)) return true;
  return std::any_of(prog.regions.begin(), prog.regions.end(),
                     [&](const mtlx::Region& r) { return scan(r.nodes); });
}

struct CompiledProgram {
  mtlx::Program prog;
  std::vector<ref<Object>> inputs;
  std::vector<std::pair<std::string, int>> attr_requests;
  std::vector<uint16_t> param_remap;
};

// Runs Passes 1-4 (`ResolveImages -> SimplifyClosures -> ExpandClosureParams
// -> PruneAndSchedule`) uniformly for BSDF, EDF, and Displacement programs.
CompiledProgram CompileProgram(const LoweredProgram& lowered,
                               const LookupTextureFn& lookup_texture,
                               bool spectral_result = false) {
  auto [resolved, inputs] =
      ResolveImages(lowered.prog, lowered.images, lookup_texture);
  mtlx::OptimizeResult res =
      mtlx::OptimizeProgram(std::move(resolved), spectral_result);
  std::vector<std::pair<std::string, int>> attr_requests =
      lowered.attr_requests;
  CompactVec(inputs, res.live_inputs);
  CompactVec(attr_requests, res.live_attrs);
  return {std::move(res.prog), std::move(inputs), std::move(attr_requests),
          std::move(res.param_remap)};
}

std::optional<std::array<float, 16>> UnpackParamValues(
    const VtValue& val, const MaterialXParamState::Binding& b) {
  std::array<double, 16> raw;
  if (mtlx_detail::UnpackNumericVtValue(val, raw) != b.slots.size()) {
    return std::nullopt;
  }
  std::array<float, 16> out{};
  auto copy = [&](const auto* data, size_t count) {
    for (size_t i = 0; i < count; ++i) {
      out[i] = static_cast<float>(data[i]);
      if (!std::isfinite(out[i])) return false;
    }
    return true;
  };
  if (!copy(raw.data(), b.slots.size())) return std::nullopt;
  if (!b.color_space.IsEmpty()) {
    GfVec3f c =
        mtlx_detail::ToLinearRec709({out[0], out[1], out[2]}, b.color_space);
    if (!copy(c.data(), 3)) return std::nullopt;
  }
  return out;
}

ref<Object> CreatePlugin(ObjectType type, std::string_view variant,
                         mtlx::Program prog, std::vector<ref<Object>> inputs) {
  bool is_bsdf = type == ObjectType::BSDF;
  if (is_bsdf) {
    mtlx::RegisterMaterialXBsdf();
  } else {
    mtlx::RegisterMaterialXExprTexture();
  }
  Properties props(is_bsdf ? "materialx_bsdf" : "materialx_expr");
  for (size_t i = 0; i < inputs.size(); ++i) {
    props.set("in" + std::to_string(i), std::move(inputs[i]));
  }
  props.set_any("program", std::move(prog));
  return PluginManager::instance()->create_object(props, variant, type);
}

template <typename Float, typename Spectrum>
TranslatedMaterial CompileWithTextureCache(const SdfPath& id,
                                           const LoweredMaterialX& lowered,
                                           std::string_view variant) {
  TextureCache<Float, Spectrum> texture_cache;
  texture_cache.Preload(
      {lowered.texture_keys.begin(), lowered.texture_keys.end()});
  return CompileMaterialXNetwork(
      id, lowered, [&](const TextureKey& k) { return texture_cache.Find(k); },
      variant);
}

}  // namespace

LoweredMaterialX::LoweredMaterialX() = default;
LoweredMaterialX::~LoweredMaterialX() = default;
LoweredMaterialX::LoweredMaterialX(LoweredMaterialX&&) noexcept = default;
LoweredMaterialX& LoweredMaterialX::operator=(LoweredMaterialX&&) noexcept =
    default;

std::optional<LoweredMaterialX> LowerMaterialXNetwork(
    const SdfPath& id, const HdMaterialNetwork2& network) {
  try {
    mtlx_detail::BuiltDocument built =
        mtlx_detail::BuildMaterialXDocument(network);
    if (!built.doc) return std::nullopt;
    std::optional<LoweredDocument> lowered_doc =
        mtlx_detail::LowerMaterialXDocument(built);
    if (!lowered_doc) return std::nullopt;

    absl::flat_hash_set<TextureKey> texture_keys;
    for (auto* p :
         {&lowered_doc->bsdf, &lowered_doc->edf, &lowered_doc->displacement}) {
      if (!*p) continue;
      mtlx::VerifyProgram((*p)->prog, mtlx::ProgramStage::Unresolved);
      CollectLiveImages((*p)->prog, (*p)->images, texture_keys);
    }

    LoweredMaterialX out;
    out.has_surface = lowered_doc->bsdf.has_value();
    out.has_displacement = lowered_doc->has_displacement;
    out.texture_keys.assign(texture_keys.begin(), texture_keys.end());
    out.doc = std::make_unique<LoweredDocument>(std::move(*lowered_doc));
    return out;
  } catch (const std::exception& e) {
    TF_WARN("Failed to translate MaterialX network '%s': %s", id.GetText(),
            e.what());
    return std::nullopt;
  }
}

TranslatedMaterial CompileMaterialXNetwork(
    const SdfPath& id, const LoweredMaterialX& lowered,
    const LookupTextureFn& lookup_texture, std::string_view variant) {
  TranslatedMaterial out;
  if (!lowered.doc) return out;
  const LoweredDocument& doc = *lowered.doc;
  try {
    std::vector<uint16_t> bsdf_param_remap;
    if (doc.bsdf) {
      CompiledProgram compiled = CompileProgram(*doc.bsdf, lookup_texture);
      bsdf_param_remap = std::move(compiled.param_remap);
      out.bsdf =
          CreatePlugin(ObjectType::BSDF, variant, std::move(compiled.prog),
                       std::move(compiled.inputs));
      out.mesh_attributes.insert(compiled.attr_requests.begin(),
                                 compiled.attr_requests.end());
    }

    std::vector<uint16_t> edf_param_remap;
    if (doc.edf) {
      CompiledProgram compiled =
          CompileProgram(*doc.edf, lookup_texture, /*spectral_result=*/true);
      if (!compiled.prog.IsZero(compiled.prog.result_root)) {
        edf_param_remap = std::move(compiled.param_remap);
        ref<Object> radiance =
            CreatePlugin(ObjectType::Texture, variant, std::move(compiled.prog),
                         std::move(compiled.inputs));
        out.edf_texture = radiance;
        if (absl::StrContains(variant, "spectral")) {
          // Linear sRGB colors are relative to the D65 white point. As for
          // Mitsuba's own RGB emitter colors, multiply the upsampled color by
          // the D65 spectrum.
          Properties d65_props("d65");
          d65_props.set("nested", radiance);
          radiance =
              CreateExpandedObject(d65_props, variant, ObjectType::Texture);
        }
        Properties emitter_props("area");
        emitter_props.set("radiance", radiance);
        out.shape_emitter_props = std::move(emitter_props);
        out.mesh_attributes.insert(compiled.attr_requests.begin(),
                                   compiled.attr_requests.end());
      }
    }

    if (doc.displacement) {
      CompiledProgram compiled =
          CompileProgram(*doc.displacement, lookup_texture);
      if (!compiled.prog.IsZero(compiled.prog.result_root)) {
        bool requires_uv = ProgramUsesUv(compiled.prog);
        out.displacement = {
            CreatePlugin(ObjectType::Texture, variant, std::move(compiled.prog),
                         std::move(compiled.inputs)),
            requires_uv, doc.displacement_is_vector,
            MeshAttributeRequests(compiled.attr_requests.begin(),
                                  compiled.attr_requests.end())};
      }
    }

    if (out.bsdf) {
      auto state = std::make_shared<MaterialXParamState>();
      state->bindings.reserve(doc.param_bindings.size());
      for (const auto& [key, lb] : doc.param_bindings) {
        auto& b = state->bindings[key];
        b.color_space = lb.color_space;
        b.slots.reserve(lb.slots.size());
        for (uint16_t s : lb.slots) {
          b.slots.emplace_back(bsdf_param_remap[s],
                               edf_param_remap.empty()
                                   ? static_cast<uint16_t>(mtlx::kMaxImm)
                                   : edf_param_remap[s]);
        }
      }
      out.mtlx_param_state = std::move(state);
    }
  } catch (const std::exception& e) {
    TF_WARN("Failed to translate MaterialX network '%s': %s", id.GetText(),
            e.what());
  }
  return out;
}

std::optional<MaterialXParamPatch> DiffMaterialXParams(
    const MaterialXParamState& state, const HdMaterialNetwork2& prev_network,
    const HdMaterialNetwork2& new_network) {
  if (prev_network.terminals != new_network.terminals ||
      prev_network.config != new_network.config ||
      prev_network.primvars != new_network.primvars ||
      prev_network.nodes.size() != new_network.nodes.size()) {
    return std::nullopt;
  }

  MaterialXParamPatch patch;
  auto prev_node_it = prev_network.nodes.begin();
  for (const auto& [node_path, new_node] : new_network.nodes) {
    const auto& [prev_path, prev_node] = *prev_node_it++;
    if (prev_path != node_path || prev_node.nodeTypeId != new_node.nodeTypeId ||
        prev_node.inputConnections != new_node.inputConnections ||
        prev_node.parameters.size() != new_node.parameters.size()) {
      return std::nullopt;
    }
    auto prev_p_it = prev_node.parameters.begin();
    for (const auto& [param_name, new_val] : new_node.parameters) {
      const auto& [prev_param, prev_val] = *prev_p_it++;
      if (prev_param != param_name) return std::nullopt;
      if (prev_val == new_val) continue;
      auto it = state.bindings.find({node_path, param_name});
      if (it == state.bindings.end()) return std::nullopt;
      const MaterialXParamState::Binding& b = it->second;
      auto prev_vals = UnpackParamValues(prev_val, b);
      auto vals = UnpackParamValues(new_val, b);
      if (!prev_vals || !vals) return std::nullopt;
      for (size_t c = 0; c < b.slots.size(); ++c) {
        if ((*vals)[c] == (*prev_vals)[c]) continue;
        auto [bsdf_slot, edf_slot] = b.slots[c];
        if (bsdf_slot != mtlx::kMaxImm) {
          patch.bsdf_updates.emplace_back(bsdf_slot, (*vals)[c]);
        }
        if (edf_slot != mtlx::kMaxImm) {
          patch.edf_updates.emplace_back(edf_slot, (*vals)[c]);
        }
      }
    }
  }
  return patch;
}

std::optional<std::pair<TranslatedMaterial, bool>> TranslateUsdMaterialX(
    const UsdPrim& prim, UsdTimeCode time, std::string_view variant) {
  if (!prim) return std::nullopt;
  ArResolverContextBinder binder(prim.GetStage()->GetPathResolverContext());
  ArResolverScopedCache resolver_cache;

  struct Globals final : UsdImagingDataSourceStageGlobals {
    UsdTimeCode time;
    explicit Globals(UsdTimeCode t) : time(t) {}
    UsdTimeCode GetTime() const override { return time; }
    void FlagAsTimeVarying(const SdfPath&,
                           const HdDataSourceLocator&) const override {}
    void FlagAsAssetPathDependent(const SdfPath&) const override {}
  } globals(time);

  HdMaterialNetwork2 net = ConvertMaterialSchema(
      HdMaterialSchema(UsdImagingDataSourceMaterial::New(prim, globals)));
  std::optional<LoweredMaterialX> lowered =
      LowerMaterialXNetwork(prim.GetPath(), net);
  if (!lowered) return std::nullopt;
  using namespace mitsuba;
  TranslatedMaterial trans = MI_INVOKE_VARIANT(
      variant, CompileWithTextureCache, prim.GetPath(), *lowered, variant);
  if (trans.bsdf) trans.bsdf->set_id(prim.GetPath().GetAsString());
  return std::make_pair(std::move(trans), lowered->has_displacement);
}

PXR_NAMESPACE_CLOSE_SCOPE
