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

#include "hdmitsuba/materialx/shader_lower.h"

#include <algorithm>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

#include <MaterialXCore/Document.h>
#include <MaterialXCore/Node.h>
#include <MaterialXCore/Types.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/pxr.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/materialx/expr_lower.h"
#include "hdmitsuba/materialx/graph_resolver.h"
#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/program.h"

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {
namespace {

struct SurfaceRoots {
  NodeId bsdf = kInvalidNode;
  NodeId opacity = kInvalidNode;
  NodeId edf = kInvalidNode;
  bool thin_walled = false;
};

struct SurfaceCaches {
  absl::flat_hash_map<NodeKey, SurfaceRoots> surf;
  absl::flat_hash_map<NodeKey, NodeId> bsdf;
  absl::flat_hash_map<NodeKey, NodeId> edf;
};

// Evaluates a compile-time boolean closure flag (`energy_compensation`,
// `retroreflective`, `thin_walled`), tainting any folded `Op::Param` (or
// setting `has_unguarded_branch` on compound expressions).
bool EvalStaticBoolFlag(ScopeLowerState& scope, NodeId id) {
  if (auto c = scope.b.ConstScalar(id)) return *c != 0.0;
  const mtlx::Node& n = scope.b.GetNode(id);
  if (n.op == mtlx::Op::Param) {
    scope.prog_state.folded_params.insert(n.imm);
    return scope.prog_state.prog.params[n.imm] != 0.0;
  }
  scope.prog_state.has_unguarded_branch = true;
  return true;
}

ScopedNode UnwrapTerminal(GraphResolver& r, const mx::OutputPtr& out,
                          const char* mat_input = "surfaceshader") {
  mx::NodePtr node = out ? out->getConnectedNode() : nullptr;
  if (!node) return {};
  ResolvedInput res = ForwardResolved(r,
                                      {ResolvedInput::Connected,
                                       {std::move(node), nullptr},
                                       out->getOutputString(),
                                       nullptr},
                                      mat_input);
  return res.kind == ResolvedInput::Connected ? std::move(res.upstream)
                                              : ScopedNode{};
}

NodeId LowerEdf(ScopeLowerState& scope, const ScopedNode& node,
                absl::flat_hash_map<NodeKey, NodeId>& cache) {
  mtlx::IrBuilder& b = scope.b;
  if (!node) return b.Zero();
  NodeKey key{node.frame, node.node.get()};
  if (auto it = cache.find(key); it != cache.end()) return it->second;

  ProgramLowerState& ps = scope.prog_state;
  auto in = BindInputs(scope, node);
  auto child = [&](const std::string& name) {
    return LowerEdf(scope, ResolveConnected(ps.resolver, node, name), cache);
  };
  const std::string& cat = NodeCategory(ps.resolver, node.node);
  NodeId res = b.Zero();
  if (cat == "uniform_edf" || cat == "conical_edf" || cat == "measured_edf") {
    if (cat == "measured_edf" &&
        !GetStringInput(ps.resolver, node, "file").empty()) {
      WarnUnsupported(
          ps,
          "Unsupported MaterialX 'measured_edf' IES profile; approximating as "
          "uniform_edf.");
    } else if (cat != "uniform_edf") {
      TF_DEBUG(HDMITSUBA_MATERIAL)
          .Msg("Approximating MaterialX '%s' as uniform_edf.\n", cat.c_str());
    }
    res = b.Emit(mtlx::Op::Max, {in("color", b.One()), b.Zero()});
  } else if (cat == "generalized_schlick_edf") {
    NodeId base = child("base");
    if (!b.IsZero(base)) {
      NodeId c0 = in("color0", b.One()), c90 = in("color90", b.One());
      // Weight `base` by the cosine-weighted hemispherical average of
      // `mix(c0, c90, (1 - cos)^exp)`, which equals
      // `mix(c0, c90, 2 / ((exp + 1) * (exp + 2)))`.
      NodeId w = c0;
      if (c0 != c90) {
        NodeId exp =
            b.Emit(mtlx::Op::Max, {in("exponent", b.Const(5.0)), b.Zero()});
        w = b.Mix(c90, c0,
                  b.Div(b.Const(2.0),
                        b.Mul(b.Add(exp, b.One()), b.Add(exp, b.Const(2.0)))));
      }
      res = b.Mul(base, b.Emit(mtlx::Op::Max, {w, b.Zero()}));
    }
  } else if (cat == "add") {
    res = b.Add(child("in1"), child("in2"));
  } else if (cat == "multiply") {
    NodeId base = child("in1");
    if (!b.IsZero(base)) {
      res = b.Mul(base, b.Emit(mtlx::Op::Max, {in("in2", b.One()), b.Zero()}));
    }
  } else if (cat == "mix") {
    res = LowerMixVal(
        b, b.Clip01(in("mix")), [&] { return child("fg"); },
        [&] { return child("bg"); });
  }
  cache[key] = res;
  return res;
}

NodeId LowerDiffuseClosure(ScopeLowerState& scope, const ScopedNode& node,
                           const std::string& cat) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  mtlx::Op op = cat == "translucent_bsdf"      ? mtlx::Op::ClosureTranslucent
                : cat == "burley_diffuse_bsdf" ? mtlx::Op::ClosureBurley
                : cat == "sheen_bsdf"          ? mtlx::Op::ClosureSheen
                                               : mtlx::Op::ClosureDiffuse;
  NodeId w = in("weight", b.One());
  if (b.IsZero(w)) {
    return mtlx::LeafHasLayerThroughput(op, 0) ? b.ClosureNull()
                                               : b.ClosureOpaqueBlocker();
  }
  NodeId color = in("color", b.One());
  NodeId normal = in("normal", b.GeomNormal());
  if (op == mtlx::Op::ClosureTranslucent) {
    return b.ClosureTranslucent(w, color, normal);
  }
  NodeId rough = in("roughness");
  if (op == mtlx::Op::ClosureBurley) {
    return b.ClosureBurley(w, color, rough, normal);
  }
  if (op == mtlx::Op::ClosureSheen) {
    uint16_t mode =
        GetStringInput(scope.prog_state.resolver, node, "mode") == "zeltner"
            ? mtlx::kSheenZeltner
            : mtlx::kSheenContyKulla;
    return b.ClosureSheen(w, color, rough, mode, normal);
  }
  uint16_t energy_comp = (cat == "oren_nayar_diffuse_bsdf" &&
                          EvalStaticBoolFlag(scope, in("energy_compensation")))
                             ? 1
                             : 0;
  return b.ClosureDiffuse(w, color, rough, energy_comp, normal);
}

NodeId LowerMicrofacetClosure(ScopeLowerState& scope, const ScopedNode& node,
                              const std::string& cat) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  GraphResolver& r = scope.prog_state.resolver;
  mtlx::Op op = cat == "dielectric_bsdf"  ? mtlx::Op::ClosureDielectric
                : cat == "conductor_bsdf" ? mtlx::Op::ClosureConductor
                                          : mtlx::Op::ClosureGenSchlick;
  NodeId w = in("weight", b.One());
  uint16_t sm = mtlx::kScatterR;
  if (op != mtlx::Op::ClosureConductor) {
    std::string sm_str = GetStringInput(r, node, "scatter_mode");
    sm = sm_str == "T"    ? mtlx::kScatterT
         : sm_str == "RT" ? mtlx::kScatterRT
                          : mtlx::kScatterR;
  }
  if (b.IsZero(w)) {
    return mtlx::LeafHasLayerThroughput(op, sm) ? b.ClosureNull()
                                                : b.ClosureOpaqueBlocker();
  }
  NodeId tf_t = kInvalidNode, tf_ior = kInvalidNode;
  if (sm != mtlx::kScatterT) {
    if (NodeId thickness = in("thinfilm_thickness"); !b.IsZero(thickness)) {
      tf_t = thickness;
      tf_ior = in("thinfilm_ior", b.Const(1.5));
    }
  }
  uint16_t mode = static_cast<uint16_t>(
      sm | (EvalStaticBoolFlag(scope, in("retroreflective"))
                ? mtlx::kScatterRetroreflective
                : 0));
  NodeId rough = in("roughness");
  NodeId normal = in("normal", b.GeomNormal());
  NodeId tangent = in("tangent", b.GeomTangent());
  if (op == mtlx::Op::ClosureDielectric) {
    return b.ClosureDielectric(w, rough, mode, normal, tangent, tf_t, tf_ior,
                               in("tint", b.One()), in("ior", b.One()));
  }
  if (op == mtlx::Op::ClosureConductor) {
    return b.ClosureConductor(w, rough, mode, normal, tangent, tf_t, tf_ior,
                              in("ior", b.One()), in("extinction"));
  }
  return b.ClosureGenSchlick(w, rough, mode, normal, tangent, tf_t, tf_ior,
                             in("color0", b.One()), in("color82", b.One()),
                             in("color90", b.One()),
                             in("exponent", b.Const(5.0)));
}

NodeId LowerChiangHairClosure(ScopeLowerState& scope, const ScopedNode& node) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  return b.ClosureChiangHair(
      in("tint_R", b.One()), in("tint_TT", b.One()), in("tint_TRT", b.One()),
      in("roughness_R", b.Const(0.1)), in("roughness_TT", b.Const(0.05)),
      in("roughness_TRT", b.Const(0.2)), in("ior", b.Const(1.55)),
      in("absorption_coefficient"), in("cuticle_angle", b.Const(0.5)),
      in("normal", b.GeomNormal()), in("curve_direction", b.GeomTangent()));
}

void CheckVdfWarning(ScopeLowerState& scope, const ScopedNode& node,
                     const std::string& cat) {
  ProgramLowerState& ps = scope.prog_state;
  if (cat == "anisotropic_vdf" || cat == "absorption_vdf") {
    // Nodes/params emitted here are unreferenced by closures and pruned by
    // `PruneAndSchedule` and `CollectLiveImages`.
    if (!scope.b.IsZero(LowerInputExpr(scope, node, "absorption")) ||
        (cat == "anisotropic_vdf" &&
         !scope.b.IsZero(LowerInputExpr(scope, node, "scattering")))) {
      WarnUnsupported(ps, "Unsupported MaterialX VDF closure '" + cat +
                              "'; ignoring volume absorption/scattering.");
    }
  } else {
    WarnUnsupported(ps, "Unsupported MaterialX VDF closure '" + cat +
                            "'; ignoring volume.");
  }
}

NodeId LowerBsdfClosure(ScopeLowerState& scope, const ScopedNode& node,
                        absl::flat_hash_map<NodeKey, NodeId>& cache) {
  mtlx::IrBuilder& b = scope.b;
  if (!node) return b.ClosureNull();
  NodeKey key{node.frame, node.node.get()};
  if (auto it = cache.find(key); it != cache.end()) return it->second;

  ProgramLowerState& ps = scope.prog_state;
  auto child = [&](const std::string& name) {
    return LowerBsdfClosure(scope, ResolveConnected(ps.resolver, node, name),
                            cache);
  };
  const std::string& cat = NodeCategory(ps.resolver, node.node);
  NodeId res = b.ClosureNull();

  if (cat == "oren_nayar_diffuse_bsdf" || cat == "subsurface_bsdf" ||
      cat == "burley_diffuse_bsdf" || cat == "sheen_bsdf" ||
      cat == "translucent_bsdf") {
    res = LowerDiffuseClosure(scope, node, cat);
  } else if (cat == "dielectric_bsdf" || cat == "conductor_bsdf" ||
             cat == "generalized_schlick_bsdf") {
    res = LowerMicrofacetClosure(scope, node, cat);
  } else if (cat == "chiang_hair_bsdf") {
    res = LowerChiangHairClosure(scope, node);
  } else if (node.node->getType() == mx::VDF_TYPE_STRING) {
    CheckVdfWarning(scope, node, cat);
  } else if (cat == "layer" || cat == "add") {
    bool is_layer = cat == "layer";
    NodeId c0 = child(is_layer ? "top" : "in1");
    // Skip occluded BSDF bases (and VDF bases under a zero-weight blocker)
    // before recursing into dead MaterialX subgraphs, while still visiting
    // active `layer_vdf` bases for VDF warnings.
    if (is_layer && b.IsClosureOpaque(c0) &&
        (b.GetNode(c0).op == mtlx::Op::ClosureOpaqueBlocker ||
         InputType(ps.resolver, node.node, "base") != mx::VDF_TYPE_STRING)) {
      res = c0;
    } else {
      NodeId c1 = child(is_layer ? "base" : "in2");
      res = is_layer ? b.ClosureLayer(c0, c1) : b.ClosureAdd(c0, c1);
    }
  } else if (cat == "mix") {
    NodeId m = b.Clip01(LowerInputExpr(scope, node, "mix"));
    if (b.IsZero(m)) {
      res = child("bg");
    } else if (b.IsOne(m)) {
      res = child("fg");
    } else {
      NodeId fg = child("fg"), bg = child("bg");
      res = b.ClosureMix(fg, bg, m);
    }
  } else if (cat == "multiply") {
    NodeId c = child("in1");
    if (b.GetNode(c).op == mtlx::Op::ClosureNull ||
        b.GetNode(c).op == mtlx::Op::ClosureOpaqueBlocker) {
      res = c;
    } else {
      res = b.ClosureMultiply(c, LowerInputExpr(scope, node, "in2", b.One()));
    }
  } else if (node.node->getType() == mx::BSDF_TYPE_STRING &&
             InputType(ps.resolver, node.node, "weight") == "float" &&
             b.IsZero(LowerInputExpr(scope, node, "weight", b.One()))) {
    // Skip inactive unsupported lobes (e.g. zero-weight lobes in
    // `standard_surface`) without warning.
  } else {
    WarnUnsupported(
        ps, "Unsupported MaterialX closure '" + cat + "'; using a null BSDF.");
  }

  cache[key] = res;
  return res;
}

NodeId ScalarizeOpacity(mtlx::IrBuilder& b, NodeId v) {
  return b.IsScalar(v) ? v : b.Emit(mtlx::Op::Dot, {v, b.Const(1.0 / 3.0)}, 3);
}

SurfaceRoots LowerSurface(ScopeLowerState& scope, const ScopedNode& node,
                          SurfaceCaches& caches) {
  mtlx::IrBuilder& b = scope.b;
  if (!node) return {b.ClosureNull(), b.One(), b.Zero()};
  NodeKey key{node.frame, node.node.get()};
  if (auto it = caches.surf.find(key); it != caches.surf.end()) {
    return it->second;
  }

  ProgramLowerState& ps = scope.prog_state;
  const std::string& cat = NodeCategory(ps.resolver, node.node);
  auto in = BindInputs(scope, node);
  auto child = [&](const std::string& name) {
    return LowerSurface(scope, ResolveConnected(ps.resolver, node, name),
                        caches);
  };
  SurfaceRoots res;

  if (cat == "surface") {
    NodeId op = ScalarizeOpacity(b, b.Clip01(in("opacity", b.One())));
    NodeId bsdf = b.ClosureNull(), edf = b.Zero();
    bool thin_walled = false;
    if (!b.IsZero(op)) {
      edf = b.Mul(LowerEdf(scope, ResolveConnected(ps.resolver, node, "edf"),
                           caches.edf),
                  op);
      thin_walled = EvalStaticBoolFlag(scope, in("thin_walled"));
      bsdf = b.ClosureMultiply(
          LowerBsdfClosure(scope, ResolveConnected(ps.resolver, node, "bsdf"),
                           caches.bsdf),
          op);
    }
    res = {bsdf, op, edf, thin_walled};
  } else if (cat == "surface_unlit") {
    NodeId op = ScalarizeOpacity(b, b.Clip01(in("opacity", b.One())));
    NodeId em = b.Zero();
    if (!b.IsZero(op)) {
      em = in("emission", b.One());
      if (!b.IsZero(em)) {
        em = b.Mul(em, b.Sub(b.One(), b.Clip01(in("transmission"))));
      }
      if (!b.IsZero(em)) em = b.Mul(em, in("emission_color", b.One()));
      em = b.Mul(em, op);
    }
    res = {b.ClosureNull(), op, em};
  } else if (cat == "mix" &&
             node.node->getType() == mx::SURFACE_SHADER_TYPE_STRING) {
    NodeId m = b.Clip01(in("mix"));
    if (b.IsZero(m)) {
      res = child("bg");
    } else if (b.IsOne(m)) {
      res = child("fg");
    } else {
      SurfaceRoots fg = child("fg"), bg = child("bg");
      if (fg.thin_walled != bg.thin_walled) ps.has_unguarded_branch = true;
      res = {b.ClosureMix(fg.bsdf, bg.bsdf, m),
             ScalarizeOpacity(b, b.Mix(fg.opacity, bg.opacity, m)),
             b.Mix(fg.edf, bg.edf, m), fg.thin_walled || bg.thin_walled};
    }
  } else if (node.node->getType() == mx::EDF_TYPE_STRING) {
    res = {b.ClosureNull(), b.One(), LowerEdf(scope, node, caches.edf)};
  } else {
    res = {LowerBsdfClosure(scope, node, caches.bsdf), b.One(), b.Zero()};
  }

  caches.surf[key] = res;
  return res;
}

std::pair<NodeId, bool> LowerDisplacement(
    ScopeLowerState& scope, const ScopedNode& node,
    absl::flat_hash_map<NodeKey, std::pair<NodeId, bool>>& cache) {
  mtlx::IrBuilder& b = scope.b;
  if (!node) return {b.Zero(), false};
  NodeKey key{node.frame, node.node.get()};
  if (auto it = cache.find(key); it != cache.end()) return it->second;

  ProgramLowerState& ps = scope.prog_state;
  const std::string& cat = NodeCategory(ps.resolver, node.node);
  std::pair<NodeId, bool> res{b.Zero(), false};
  if (cat == "displacement") {
    NodeId scale = LowerInputExpr(scope, node, "scale", b.One());
    if (!b.IsZero(scale)) {
      NodeId disp_in = LowerInputExpr(scope, node, "displacement");
      if (!b.IsZero(disp_in)) {
        bool is_vec =
            InputType(ps.resolver, node.node, "displacement") == "vector3";
        NodeId disp = b.Mul(disp_in, scale);
        if (!b.IsZero(disp)) {
          res = {is_vec ? disp : b.Chan(disp, 0), is_vec};
        }
      }
    }
  } else if (cat == "mix") {
    auto disp_in = [&](const std::string& name) {
      return LowerDisplacement(
          scope,
          ResolveConnected(ps.resolver, node, name, "displacementshader"),
          cache);
    };
    NodeId m = LowerInputExpr(scope, node, "mix");
    if (b.IsZero(m)) {
      res = disp_in("bg");
    } else if (b.IsOne(m)) {
      res = disp_in("fg");
    } else {
      auto [fg_val, fg_vec] = disp_in("fg");
      auto [bg_val, bg_vec] = disp_in("bg");
      if (!b.IsZero(fg_val) || !b.IsZero(bg_val)) {
        bool is_vec = fg_vec || bg_vec;
        auto promote = [&](NodeId val, bool vec) {
          return (!is_vec || vec) ? val : b.Rgb(b.Zero(), b.Zero(), val);
        };
        res = {b.Mix(promote(fg_val, fg_vec), promote(bg_val, bg_vec), m),
               is_vec};
      }
    }
  } else {
    WarnUnsupported(ps, "Unsupported MaterialX displacement shader '" + cat +
                            "'; ignoring displacement.");
  }
  cache[key] = res;
  return res;
}

}  // namespace

std::optional<LoweredDocument> LowerMaterialXDocument(
    const BuiltDocument& built) {
  const mx::DocumentPtr& doc = built.doc;
  mx::OutputPtr surface_out = doc->getOutput("out_surface");
  mx::OutputPtr displacement_out = doc->getOutput("out_displacement");
  mx::NodePtr surface_node =
      surface_out ? surface_out->getConnectedNode() : nullptr;
  mx::NodePtr displacement_node =
      displacement_out ? displacement_out->getConnectedNode() : nullptr;
  if (!surface_node && !displacement_node) return std::nullopt;

  GraphResolver resolver;
  absl::flat_hash_set<std::string> warned;

  LoweredDocument lowered;
  lowered.has_displacement = displacement_node != nullptr;

  if (surface_node) {
    ScopedNode surf_root = UnwrapTerminal(resolver, surface_out);
    ProgramLowerState ps{doc, resolver, warned, built.param_sources};
    ScopeLowerState scope(ps);
    SurfaceCaches caches;
    SurfaceRoots roots = LowerSurface(scope, surf_root, caches);

    if (!ps.prog.IsZero(roots.edf)) {
      LoweredProgram edf{ps.prog, ps.images, ps.attr_requests};
      edf.prog.result_root = roots.edf;
      lowered.edf = std::move(edf);
    }

    if (!ps.has_unguarded_branch) {
      if (!ps.folded_params.empty()) {
        absl::erase_if(ps.param_bindings, [&](const auto& entry) {
          return std::any_of(
              entry.second.slots.begin(), entry.second.slots.end(),
              [&](uint16_t s) { return ps.folded_params.contains(s); });
        });
      }
      lowered.param_bindings = std::move(ps.param_bindings);
    }

    LoweredProgram bsdf{std::move(ps.prog), std::move(ps.images),
                        std::move(ps.attr_requests)};
    bsdf.prog.bsdf_root = roots.bsdf;
    bsdf.prog.opacity_root =
        bsdf.prog.IsOne(roots.opacity) ? kInvalidNode : roots.opacity;
    bsdf.prog.thin_walled = roots.thin_walled;
    lowered.bsdf = std::move(bsdf);
  }

  ScopedNode disp_root;
  if (surface_node && built.check_surface_displacement &&
      surface_out->getType() == mx::MATERIAL_TYPE_STRING) {
    ScopedNode surf_disp =
        UnwrapTerminal(resolver, surface_out, "displacementshader");
    if (surf_disp &&
        surf_disp.node->getType() == mx::DISPLACEMENT_SHADER_TYPE_STRING) {
      disp_root = std::move(surf_disp);
      lowered.has_displacement = true;
    }
  }
  if (!disp_root && displacement_node) {
    disp_root =
        UnwrapTerminal(resolver, displacement_out, "displacementshader");
  }
  if (disp_root) {
    ProgramLowerState ps{doc, resolver, warned, built.param_sources};
    ScopeLowerState scope(ps);
    absl::flat_hash_map<NodeKey, std::pair<NodeId, bool>> disp_cache;
    auto [disp_val, disp_is_vec] =
        LowerDisplacement(scope, disp_root, disp_cache);
    // Drop displacement-referenced surface bindings even when `disp_val` folds
    // to `Zero()` so editing a shared parameter that could activate
    // displacement triggers a rebuild.
    for (const auto& [key, _] : ps.param_bindings) {
      lowered.param_bindings.erase(key);
    }
    if (!scope.b.IsZero(disp_val)) {
      LoweredProgram dp{std::move(ps.prog), std::move(ps.images),
                        std::move(ps.attr_requests)};
      dp.prog.result_root = disp_val;
      lowered.displacement = std::move(dp);
      lowered.displacement_is_vector = disp_is_vec;
    }
  }

  return lowered;
}

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
