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

#include "hdmitsuba/materialx/optimizer.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>

#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/program.h"

namespace mitsuba::mtlx {
namespace {

// --- Pass 2: SimplifyClosures ---

template <typename Fn>
void WalkClosureSubgraph(const Program& prog, NodeId root,
                         std::vector<uint8_t>& vis, bool descend_layers,
                         Fn&& fn) {
  std::fill(vis.begin(), vis.begin() + root + 1, 0);
  vis[root] = 1;
  for (uint32_t i = root + 1; i-- > 0;) {
    if (!vis[i]) continue;
    const Node& n = prog.nodes[i];
    if (IsCombinatorClosure(n.op) &&
        (descend_layers || n.op != Op::ClosureLayer)) {
      auto args = prog.Args(n);
      vis[args[CombArg::kFirst]] = 1;
      if (n.op != Op::ClosureMultiply) vis[args[CombArg::kSecond]] = 1;
    }
    fn(i);
  }
}

std::vector<uint8_t> ComputeReachableClosures(const Program& prog) {
  std::vector<uint8_t> live(prog.nodes.size(), 0);
  WalkClosureSubgraph(prog, prog.bsdf_root, live, /*descend_layers=*/true,
                      [](uint32_t) {});
  return live;
}

struct ClosureAnalysis {
  std::vector<uint8_t> live;
  std::vector<uint8_t> has_scat;
  std::vector<uint8_t> needs_tp;
};

ClosureAnalysis AnalyzeClosures(const Program& prog) {
  uint32_t limit = static_cast<uint32_t>(prog.nodes.size());
  ClosureAnalysis a{ComputeReachableClosures(prog),
                    std::vector<uint8_t>(limit, 0),
                    std::vector<uint8_t>(limit, 0)};
  for (uint32_t i = 0; i < limit; ++i) {
    if (!a.live[i]) continue;
    const Node& n = prog.nodes[i];
    auto args = prog.Args(n);
    switch (n.op) {
      case Op::ClosureNull:
      case Op::ClosureOpaqueBlocker:
        break;
      case Op::ClosureLayer:
        a.has_scat[i] = a.has_scat[args[CombArg::kFirst]] ||
                        (!prog.IsClosureOpaque(args[CombArg::kFirst]) &&
                         a.has_scat[args[CombArg::kSecond]]);
        break;
      case Op::ClosureAdd:
        a.has_scat[i] = a.has_scat[args[CombArg::kFirst]] ||
                        a.has_scat[args[CombArg::kSecond]];
        break;
      case Op::ClosureMix:
        a.has_scat[i] = (!prog.IsZero(args[CombArg::kWeight]) &&
                         a.has_scat[args[CombArg::kFirst]]) ||
                        (!prog.IsOne(args[CombArg::kWeight]) &&
                         a.has_scat[args[CombArg::kSecond]]);
        break;
      case Op::ClosureMultiply:
        a.has_scat[i] = a.has_scat[args[CombArg::kFirst]] &&
                        !prog.IsZero(args[CombArg::kFactor]);
        break;
      default: {
        NodeId w = LeafWeightId(n, prog.extra_args);
        a.has_scat[i] = (w == kInvalidNode || !prog.IsZero(w)) ? 1 : 0;
        break;
      }
    }
  }
  for (uint32_t i = limit; i-- > 0;) {
    if (!a.live[i]) continue;
    const Node& n = prog.nodes[i];
    if (!IsCombinatorClosure(n.op)) continue;
    auto args = prog.Args(n);
    if (n.op == Op::ClosureLayer) {
      bool top_opaque = prog.IsClosureOpaque(args[CombArg::kFirst]);
      if ((a.has_scat[args[CombArg::kSecond]] && !top_opaque) ||
          a.needs_tp[i]) {
        a.needs_tp[args[CombArg::kFirst]] = 1;
      }
      if (a.needs_tp[i] && !top_opaque) {
        a.needs_tp[args[CombArg::kSecond]] = 1;
      }
    } else if (a.needs_tp[i]) {
      a.needs_tp[args[CombArg::kFirst]] = 1;
      if (n.op != Op::ClosureMultiply) a.needs_tp[args[CombArg::kSecond]] = 1;
    }
  }
  return a;
}

bool ClosureHasScattering(const Program& prog, NodeId root) {
  std::vector<uint8_t> vis(root + 1, 0);
  vis[root] = 1;
  for (uint32_t i = root + 1; i-- > 0;) {
    if (!vis[i]) continue;
    const Node& n = prog.nodes[i];
    if (n.op == Op::ClosureNull || n.op == Op::ClosureOpaqueBlocker) continue;
    auto args = prog.Args(n);
    if (n.op == Op::ClosureMultiply) {
      if (!prog.IsZero(args[CombArg::kFactor])) vis[args[CombArg::kFirst]] = 1;
    } else if (IsCombinatorClosure(n.op)) {
      vis[args[CombArg::kFirst]] = 1;
      vis[args[CombArg::kSecond]] = 1;
    } else {
      NodeId w = LeafWeightId(n, prog.extra_args);
      if (w == kInvalidNode || !prog.IsZero(w)) return true;
    }
  }
  return false;
}

// Attempts to merge matching `ClosureLayer(Dielectric(R), Dielectric(T))` into
// a single `Dielectric(RT)` node so reflection and transmission share
// per-microfacet Fresnel instead of macrosurface layer throughput.
NodeId TryMergeDielectricRT(IrBuilder& b, NodeId top_id, NodeId base_id) {
  const Node& top = b.GetNode(top_id);
  const Node& base = b.GetNode(base_id);
  if (top.op != Op::ClosureDielectric || base.op != Op::ClosureDielectric) {
    return kInvalidNode;
  }
  if ((top.imm & kScatterModeMask) != kScatterR ||
      (base.imm & kScatterModeMask) != kScatterT) {
    return kInvalidNode;
  }
  auto ta = b.Args(top_id);
  auto ba = b.Args(base_id);
  constexpr uint16_t kMatchFlags = kScatterThinWalled | kScatterRetroreflective;
  if (!b.IsOne(ta[MicrofacetArg::kWeight]) ||
      !b.IsOne(ba[MicrofacetArg::kWeight]) ||
      ta[DielectricArg::kIor] != ba[DielectricArg::kIor] ||
      ta[MicrofacetArg::kRoughness] != ba[MicrofacetArg::kRoughness] ||
      ta[MicrofacetArg::kNormal] != ba[MicrofacetArg::kNormal] ||
      ta[MicrofacetArg::kTangent] != ba[MicrofacetArg::kTangent] ||
      (top.imm & kMatchFlags) != (base.imm & kMatchFlags)) {
    return kInvalidNode;
  }
  uint16_t mode = static_cast<uint16_t>(
      (top.imm & ~(kScatterModeMask | kScatterTwoSided | kScatterPairedRefl)) |
      kScatterRT | ((top.imm & kScatterThinWalled) ? kScatterTwoSided : 0));
  return b.ClosureDielectric(
      ta[MicrofacetArg::kWeight], ta[MicrofacetArg::kRoughness], mode,
      ta[MicrofacetArg::kNormal], ta[MicrofacetArg::kTangent],
      ta[MicrofacetArg::kTfThickness], ta[MicrofacetArg::kTfIor],
      ta[DielectricArg::kReflTint], ta[DielectricArg::kIor],
      ba[DielectricArg::kTransTint]);
}

NodeId TryMergeDielectricWithT(IrBuilder& b, NodeId top_id, NodeId t_id) {
  if (NodeId rt = TryMergeDielectricRT(b, top_id, t_id); rt != kInvalidNode) {
    return rt;
  }
  if (b.GetNode(top_id).op == Op::ClosureMix) {
    auto ma = b.Args(top_id);
    NodeId f0 = ma[CombArg::kFirst], f1 = ma[CombArg::kSecond],
           mw = ma[CombArg::kWeight];
    NodeId rt0 = TryMergeDielectricRT(b, f0, t_id);
    NodeId rt1 = TryMergeDielectricRT(b, f1, t_id);
    if (rt0 != kInvalidNode && rt1 != kInvalidNode) {
      return b.ClosureMix(rt0, rt1, mw);
    }
  }
  return kInvalidNode;
}

absl::InlinedVector<NodeId, 4> CollectBaseTransIors(const Program& prog,
                                                    NodeId base) {
  absl::InlinedVector<NodeId, 4> iors;
  std::vector<uint8_t> vis(base + 1, 0);
  WalkClosureSubgraph(
      prog, base, vis, /*descend_layers=*/false, [&](uint32_t j) {
        const Node& cj = prog.nodes[j];
        if (cj.op != Op::ClosureDielectric ||
            (cj.imm & kScatterModeMask) != kScatterT) {
          return;
        }
        NodeId ior_id = prog.Args(cj)[DielectricArg::kIor];
        if (std::find(iors.begin(), iors.end(), ior_id) == iors.end()) {
          iors.push_back(ior_id);
        }
      });
  return iors;
}

// Clones reflection-only dielectrics in `id` (matching `match_iors`, or all
// when empty) with `kScatterPairedRefl` so paired branches stay one-sided
// without mutating shared unpaired uses.
NodeId EmitPairedTop(IrBuilder& b, NodeId id,
                     absl::Span<const NodeId> match_iors,
                     absl::flat_hash_map<NodeId, NodeId>& memo) {
  if (auto it = memo.find(id); it != memo.end()) return it->second;
  Node n = b.GetNode(id);
  absl::InlinedVector<NodeId, 12> a(b.Args(id).begin(), b.Args(id).end());
  NodeId res = id;
  if (IsCombinatorClosure(n.op)) {
    NodeId c0 = EmitPairedTop(b, a[CombArg::kFirst], match_iors, memo);
    NodeId c1 = n.op == Op::ClosureMultiply
                    ? a[CombArg::kSecond]
                    : EmitPairedTop(b, a[CombArg::kSecond], match_iors, memo);
    if (c0 != a[CombArg::kFirst] ||
        (n.op != Op::ClosureMultiply && c1 != a[CombArg::kSecond])) {
      a[CombArg::kFirst] = c0;
      if (n.op != Op::ClosureMultiply) a[CombArg::kSecond] = c1;
      res = b.Emit(n.op, a, n.imm);
    }
  } else if (n.op == Op::ClosureDielectric &&
             (n.imm & kScatterModeMask) == kScatterR &&
             (n.imm & kScatterPairedRefl) == 0 &&
             (match_iors.empty() ||
              std::find(match_iors.begin(), match_iors.end(),
                        a[DielectricArg::kIor]) != match_iors.end())) {
    res = b.Emit(n.op, a, static_cast<uint16_t>(n.imm | kScatterPairedRefl));
  }
  memo[id] = res;
  return res;
}

void SimplifyClosures(Program& prog) {
  if (!prog.HasBsdf()) return;
  IrBuilder b(prog);

  if (prog.opacity_root != kInvalidNode) {
    prog.opacity_root = b.Clip01(prog.opacity_root);
    if (b.IsZero(prog.opacity_root)) {
      prog.bsdf_root = b.ClosureNull();
      return;
    }
    if (b.IsOne(prog.opacity_root)) {
      prog.opacity_root = kInvalidNode;
    }
  }

  uint32_t orig_end = static_cast<uint32_t>(prog.nodes.size());
  ClosureAnalysis info = AnalyzeClosures(prog);
  std::vector<NodeId> remap(orig_end, kInvalidNode);

  auto emit_unmerged_layer = [&](NodeId top, NodeId base) {
    if (!prog.thin_walled) {
      auto iors = CollectBaseTransIors(prog, base);
      if (!iors.empty()) {
        absl::flat_hash_map<NodeId, NodeId> memo;
        top = EmitPairedTop(b, top, iors, memo);
      }
    }
    return b.ClosureLayer(top, base);
  };

  for (uint32_t i = 0; i < orig_end; ++i) {
    if (!info.live[i]) continue;
    Node n = prog.nodes[i];
    absl::InlinedVector<NodeId, 12> orig_args(prog.Args(n).begin(),
                                              prog.Args(n).end());

    if (!IsCombinatorClosure(n.op)) {
      if (!info.has_scat[i]) {
        remap[i] =
            (b.IsClosureOpaque(static_cast<NodeId>(i)) && info.needs_tp[i])
                ? b.ClosureOpaqueBlocker()
                : b.ClosureNull();
      } else {
        if (n.op == Op::ClosureConductor) {
          n.imm |= kScatterTwoSided;
        } else if (n.op == Op::ClosureGenSchlick) {
          if ((n.imm & kScatterModeMask) == kScatterR) {
            n.imm |= kScatterTwoSided;
          }
          if (prog.thin_walled) n.imm |= kScatterThinWalled | kScatterTwoSided;
        } else if (n.op == Op::ClosureDielectric && prog.thin_walled) {
          n.imm |= kScatterThinWalled | kScatterTwoSided;
        }
        remap[i] = b.Emit(n.op, orig_args, n.imm);
      }
      continue;
    }

    NodeId old0 = orig_args[CombArg::kFirst];
    NodeId c0 = remap[old0];
    if (n.op == Op::ClosureMultiply) {
      NodeId w = orig_args[CombArg::kFactor];
      if (b.IsZero(w) && !info.needs_tp[i]) {
        remap[i] = b.ClosureNull();
      } else if (b.IsZero(w) && b.IsClosureOpaque(old0)) {
        remap[i] = b.ClosureOpaqueBlocker();
      } else {
        // Preserve partial `tp[c]` for `Layer.top` even when `w == 0`.
        remap[i] = b.ClosureMultiply(c0, w);
      }
      continue;
    }

    NodeId old1 = orig_args[CombArg::kSecond];
    NodeId c1 = remap[old1];
    if (n.op == Op::ClosureLayer) {
      if (b.IsClosureOpaque(old0) || b.GetNode(c1).op == Op::ClosureNull ||
          (!info.has_scat[old1] && !info.needs_tp[i])) {
        remap[i] = c0;
      } else if (b.GetNode(c0).op == Op::ClosureNull) {
        remap[i] = c1;
      } else if (NodeId merged = TryMergeDielectricWithT(b, c0, c1);
                 merged != kInvalidNode) {
        remap[i] = merged;
      } else if (b.GetNode(c1).op == Op::ClosureMix) {
        auto ma = b.Args(c1);
        NodeId fg = ma[CombArg::kFirst], bg = ma[CombArg::kSecond],
               mw = ma[CombArg::kWeight];
        auto layer_other = [&](NodeId other) {
          NodeId ptop = c0;
          if (!prog.thin_walled) {
            absl::flat_hash_map<NodeId, NodeId> memo;
            ptop = EmitPairedTop(b, c0, {}, memo);
          }
          return (b.GetNode(other).op == Op::ClosureNull ||
                  (!info.needs_tp[i] && !ClosureHasScattering(prog, other)))
                     ? ptop
                     : b.ClosureLayer(ptop, other);
        };
        NodeId m_fg = TryMergeDielectricWithT(b, c0, fg);
        NodeId m_bg = TryMergeDielectricWithT(b, c0, bg);
        remap[i] = (m_fg != kInvalidNode || m_bg != kInvalidNode)
                       ? b.ClosureMix(
                             m_fg != kInvalidNode ? m_fg : layer_other(fg),
                             m_bg != kInvalidNode ? m_bg : layer_other(bg), mw)
                       : emit_unmerged_layer(c0, c1);
      } else {
        remap[i] = emit_unmerged_layer(c0, c1);
      }
    } else if (n.op == Op::ClosureAdd) {
      if (!info.has_scat[old0] &&
          (!info.needs_tp[i] || b.IsClosureOpaque(old1))) {
        remap[i] = c1;
      } else if (!info.has_scat[old1] &&
                 (!info.needs_tp[i] || b.IsClosureOpaque(old0))) {
        remap[i] = c0;
      } else {
        remap[i] = b.ClosureAdd(c0, c1);
      }
    } else {  // ClosureMix
      remap[i] = (!info.has_scat[i] && !info.needs_tp[i])
                     ? b.ClosureNull()
                     : b.ClosureMix(c0, c1, orig_args[CombArg::kWeight]);
    }
  }

  prog.bsdf_root = remap[prog.bsdf_root];
  if (prog.nodes[prog.bsdf_root].op == Op::ClosureOpaqueBlocker) {
    prog.bsdf_root = b.ClosureNull();
  }

  uint32_t new_end = static_cast<uint32_t>(prog.nodes.size());
  ClosureAnalysis final_info = AnalyzeClosures(prog);

  // Mark every unpaired reflection-only `Dielectric` two-sided and clear the
  // temporary `kScatterPairedRefl` tag from cloned paired nodes.
  if (!prog.thin_walled) {
    for (uint32_t i = 0; i < new_end; ++i) {
      if (!final_info.live[i]) continue;
      Node& n = prog.nodes[i];
      if (n.op == Op::ClosureDielectric &&
          (n.imm & kScatterModeMask) == kScatterR) {
        if (!(n.imm & kScatterPairedRefl)) n.imm |= kScatterTwoSided;
        n.imm &= static_cast<uint16_t>(~kScatterPairedRefl);
      }
    }
  }

  for (uint32_t i = 0; i < new_end; ++i) {
    if (!IsClosureOp(prog.nodes[i].op)) continue;
    prog.nodes[i].flags &= static_cast<uint8_t>(~kNodeClosureNeedsTp);
    if (final_info.needs_tp[i]) prog.nodes[i].flags |= kNodeClosureNeedsTp;
  }
}

// --- Pass 3: ExpandClosureParams ---

NodeId BuildSafeDielectricIor(IrBuilder& b, NodeId ior_raw, bool solid_trans) {
  constexpr double kIorEps = 1e-4;
  NodeId ior = b.Emit(Op::Max, {ior_raw, b.Const(kIorEps)});
  if (!solid_trans) return ior;
  NodeId near_one = b.Emit(
      Op::Lt, {b.Emit(Op::Abs, {b.Sub(ior, b.One())}), b.Const(kIorEps)});
  NodeId nudged = b.Select(b.Emit(Op::Lt, {ior, b.One()}),
                           b.Const(1.0 - kIorEps), b.Const(1.0 + kIorEps));
  return b.Select(near_one, nudged, ior);
}

NodeId BuildF0ToIor(IrBuilder& b, NodeId color0) {
  NodeId f0 = b.IsScalar(color0)
                  ? color0
                  : b.Emit(Op::Dot, {b.Clip01(color0), b.Const(1.0 / 3.0)}, 3);
  NodeId s =
      b.Emit(Op::Sqrt, {b.Emit(Op::Clip, {f0, b.Const(0.01), b.Const(0.99)})});
  return b.Div(b.Add(b.One(), s), b.Sub(b.One(), s));
}

void ExpandClosureParams(Program& prog, bool spectral_result) {
  if ((!spectral_result || prog.result_root == kInvalidNode) &&
      !prog.HasBsdf()) {
    return;
  }
  IrBuilder b(prog);

  if (spectral_result && prog.result_root != kInvalidNode) {
    prog.result_root = b.ToSpectrum(prog.result_root, /*unbounded=*/true);
  }
  if (!prog.HasBsdf()) return;

  constexpr double kMinRoughness = 1e-3;
  uint32_t orig_end = static_cast<uint32_t>(prog.nodes.size());
  std::vector<uint8_t> live = ComputeReachableClosures(prog);
  std::vector<NodeId> remap(orig_end, kInvalidNode);

  for (uint32_t i = 0; i < orig_end; ++i) {
    if (!live[i]) continue;
    Node n = prog.nodes[i];
    uint8_t keep_flags = n.flags & kNodeClosureNeedsTp;
    absl::InlinedVector<NodeId, 12> a(prog.Args(n).begin(), prog.Args(n).end());

    if (IsMicrofacetClosure(n.op)) {
      a[MicrofacetArg::kWeight] =
          b.Emit(Op::Max, {a[MicrofacetArg::kWeight], b.Zero()});
      a[MicrofacetArg::kRoughness] = b.Emit(
          Op::Clip,
          {a[MicrofacetArg::kRoughness], b.Const(kMinRoughness), b.One()});
    } else if (IsCombinatorClosure(n.op)) {
      a[CombArg::kFirst] = remap[a[CombArg::kFirst]];
      if (n.op != Op::ClosureMultiply) {
        a[CombArg::kSecond] = remap[a[CombArg::kSecond]];
      }
    }

    switch (n.op) {
      case Op::ClosureDiffuse:
      case Op::ClosureBurley:
      case Op::ClosureSheen:
      case Op::ClosureTranslucent:
        a[DiffuseArg::kWeight] =
            b.Emit(Op::Max, {a[DiffuseArg::kWeight], b.Zero()});
        a[DiffuseArg::kColor] = b.ToSpectrum(a[DiffuseArg::kColor]);
        if (n.op == Op::ClosureDiffuse || n.op == Op::ClosureBurley) {
          a[DiffuseArg::kRoughness] = b.Clip01(a[DiffuseArg::kRoughness]);
        }
        break;
      case Op::ClosureDielectric: {
        bool solid_trans = (n.imm & kScatterThinWalled) == 0 &&
                           (n.imm & kScatterModeMask) != kScatterR;
        a[DielectricArg::kIor] =
            BuildSafeDielectricIor(b, a[DielectricArg::kIor], solid_trans);
        a[DielectricArg::kReflTint] = b.ToSpectrum(a[DielectricArg::kReflTint]);
        a[DielectricArg::kTransTint] =
            b.ToSpectrum(a[DielectricArg::kTransTint]);
        break;
      }
      case Op::ClosureConductor:
        a[ConductorArg::kIor] =
            b.ToSpectrum(b.Emit(Op::Max, {a[ConductorArg::kIor], b.Zero()}),
                         /*unbounded=*/true);
        a[ConductorArg::kExt] =
            b.ToSpectrum(b.Emit(Op::Max, {a[ConductorArg::kExt], b.Zero()}),
                         /*unbounded=*/true);
        break;
      case Op::ClosureGenSchlick:
        a[GenSchlickArg::kIor] =
            (n.imm & kScatterTwoSided) == 0
                ? BuildF0ToIor(b, a[GenSchlickArg::kColor0])
                : kInvalidNode;
        a[GenSchlickArg::kColor0] = b.ToSpectrum(a[GenSchlickArg::kColor0]);
        a[GenSchlickArg::kColor82] = b.ToSpectrum(a[GenSchlickArg::kColor82]);
        a[GenSchlickArg::kColor90] = b.ToSpectrum(a[GenSchlickArg::kColor90]);
        break;
      case Op::ClosureChiangHair:
        a[HairArg::kTintR] = b.ToSpectrum(a[HairArg::kTintR]);
        a[HairArg::kTintTt] = b.ToSpectrum(a[HairArg::kTintTt]);
        a[HairArg::kTintTrt] = b.ToSpectrum(a[HairArg::kTintTrt]);
        a[HairArg::kAbsorption] =
            b.ToSpectrum(b.Emit(Op::Max, {a[HairArg::kAbsorption], b.Zero()}),
                         /*unbounded=*/true);
        a[HairArg::kRoughR] =
            b.Emit(Op::Max, {a[HairArg::kRoughR], b.Const(kMinRoughness)});
        a[HairArg::kRoughTt] =
            b.Emit(Op::Max, {a[HairArg::kRoughTt], b.Const(kMinRoughness)});
        a[HairArg::kRoughTrt] =
            b.Emit(Op::Max, {a[HairArg::kRoughTrt], b.Const(kMinRoughness)});
        break;
      case Op::ClosureMix:
        a[CombArg::kWeight] = b.ToSpectrum(a[CombArg::kWeight]);
        break;
      case Op::ClosureMultiply:
        a[CombArg::kFactor] = b.ToSpectrum(a[CombArg::kFactor]);
        break;
      default:
        break;
    }
    remap[i] = b.EmitRaw(n.op, a, n.imm, 0, keep_flags);
  }
  prog.bsdf_root = remap[prog.bsdf_root];
}

// --- Pass 4: PruneAndSchedule ---

std::vector<uint8_t> ComputeVarying(absl::Span<const Node> nodes,
                                    absl::Span<const NodeId> extra_args) {
  std::vector<uint8_t> varying(nodes.size(), 0);
  for (size_t i = 0; i < nodes.size(); ++i) {
    const Node& n = nodes[i];
    bool v = IsSpatiallyVaryingOp(n.op) || IsClosureOp(n.op);
    ForEachValidArg(n, extra_args, [&](NodeId a) { v |= varying[a] != 0; });
    varying[i] = v ? 1 : 0;
  }
  return varying;
}

int HoistedParamArg(const Node& n) {
  if (n.op == Op::NormalMap) return 1;
  if (n.op == Op::HeightToNormal) return 0;
  if (IsMicrofacetClosure(n.op))
    return static_cast<int>(MicrofacetArg::kRoughness);
  return -1;
}

std::vector<uint16_t> BuildCompaction(std::vector<uint16_t>& map) {
  std::vector<uint16_t> live;
  uint16_t next = 0;
  for (size_t i = 0; i < map.size(); ++i) {
    if (map[i] == kMaxImm) continue;
    live.push_back(static_cast<uint16_t>(i));
    map[i] = next++;
  }
  return live;
}

template <typename Vec>
void CompactVec(Vec& vec, absl::Span<const uint16_t> live) {
  for (size_t i = 0; i < live.size(); ++i) {
    if (i != live[i]) vec[i] = std::move(vec[live[i]]);
  }
  vec.resize(live.size());
}

// Monotonically compacts `params`, `attr_names`, and texture `inputs`,
// returning `{live_inputs, live_attrs}`.
std::pair<std::vector<uint16_t>, std::vector<uint16_t>> CompactProgramTables(
    Program& out) {
  auto for_each_node = [&](auto&& fn) {
    for (Node& n : out.nodes) fn(n);
    for (Region& r : out.regions) {
      for (Node& n : r.nodes) fn(n);
    }
  };
  std::vector<uint16_t> param_map(out.params.size(), kMaxImm);
  std::vector<uint16_t> attr_map(out.attr_names.size(), kMaxImm);
  std::vector<uint16_t> input_map;
  for_each_node([&](const Node& n) {
    switch (GetOpInfo(n.op).imm_kind) {
      case ImmKind::Param:
        param_map[n.imm] = 0;
        break;
      case ImmKind::Attr:
        attr_map[n.imm] = 0;
        break;
      case ImmKind::Input:
        if (n.imm >= input_map.size()) input_map.resize(n.imm + 1, kMaxImm);
        input_map[n.imm] = 0;
        break;
      default:
        break;
    }
  });
  CompactVec(out.params, BuildCompaction(param_map));
  std::vector<uint16_t> live_attrs = BuildCompaction(attr_map);
  CompactVec(out.attr_names, live_attrs);
  std::vector<uint16_t> live_inputs = BuildCompaction(input_map);
  for_each_node([&](Node& n) {
    switch (GetOpInfo(n.op).imm_kind) {
      case ImmKind::Param:
        n.imm = param_map[n.imm];
        break;
      case ImmKind::Attr:
        n.imm = attr_map[n.imm];
        break;
      case ImmKind::Input:
        n.imm = input_map[n.imm];
        break;
      default:
        break;
    }
  });
  return {std::move(live_inputs), std::move(live_attrs)};
}

// Packs uniform values read outside `[0 .. uniform_end)` into opaque
// `uniform_scalars_` so instances differing only in constant parameter values
// deduplicate in Dr.Jit vcalls. Keeps literal 0.0 and 1.0 outside
// `[hoisted_const_begin .. uniform_end)` so algebraic folds stay intact.
void PackUniformScalars(Program& out, uint32_t hoisted_const_begin) {
  std::vector<uint8_t> escaped(out.uniform_end, 0);
  auto mark_esc = [&](NodeId id) {
    if (id != kInvalidNode && id < out.uniform_end) escaped[id] = 1;
  };
  for (size_t i = out.uniform_end; i < out.nodes.size(); ++i) {
    ForEachValidArg(out.nodes[i], out.extra_args, mark_esc);
  }
  mark_esc(out.result_root);
  if (out.result_root != kInvalidNode &&
      out.nodes[out.result_root].op == Op::ToSpectrum) {
    mark_esc(out.nodes[out.result_root].args[0]);
  }
  mark_esc(out.opacity_root);
  for (const Region& r : out.regions) {
    for (const Node& n : r.nodes) {
      ForEachValidArg(n, r.extra_args, mark_esc);
    }
    mark_esc(r.height_root);
    mark_esc(r.tc_root);
  }

  out.uniform_offsets.assign(out.uniform_end, kNoUniformScalar);
  for (uint32_t u = 0; u < out.uniform_end; ++u) {
    Op op = out.nodes[u].op;
    if (!escaped[u] || op == Op::Param) continue;
    if (u < hoisted_const_begin && (out.IsZero(u) || out.IsOne(u))) continue;
    out.uniform_offsets[u] = out.uniform_scalar_count;
    out.uniform_scalar_count += out.nodes[u].channels;
  }
}

OptimizeResult PruneAndSchedule(Program prog) {
  auto [live, live_regions] = ComputeLiveMask(prog);

  std::vector<uint8_t> varying = ComputeVarying(prog.nodes, prog.extra_args);
  std::vector<std::vector<uint8_t>> varying_regions(prog.regions.size());
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (!live_regions[k].empty()) {
      varying_regions[k] =
          ComputeVarying(prog.regions[k].nodes, prog.regions[k].extra_args);
    }
  }

  std::vector<uint8_t> in_opacity(prog.nodes.size(), 0);
  if (prog.opacity_root != kInvalidNode && varying[prog.opacity_root]) {
    in_opacity[prog.opacity_root] = 1;
    for (uint32_t i = static_cast<uint32_t>(prog.nodes.size()); i-- > 0;) {
      if (!in_opacity[i]) continue;
      ForEachValidArg(prog.nodes[i], prog.extra_args, [&](NodeId a) {
        if (varying[a]) in_opacity[a] = 1;
      });
    }
  }

  // Schedule main `nodes` into 4 bands: [uniform | opacity | surface |
  // closures], with varying `HeightToNormal` slices stored in `out.regions`.
  Program out;
  out.params = std::move(prog.params);
  out.attr_names = std::move(prog.attr_names);
  out.thin_walled = prog.thin_walled;
  IrBuilder b(out);
  std::vector<NodeId> remap(prog.nodes.size(), kInvalidNode);
  std::vector<std::vector<NodeId>> region_node_remap(prog.regions.size());
  std::vector<uint16_t> region_remap(prog.regions.size(), kMaxImm);
  uint16_t next_region = 0;
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (!live_regions[k].empty()) {
      region_node_remap[k].assign(prog.regions[k].nodes.size(), kInvalidNode);
      region_remap[k] = next_region++;
    }
  }

  NodeId hoisted_zero = kInvalidNode;
  NodeId hoisted_one = kInvalidNode;
  auto remap_args = [&](const Node& n, absl::Span<const NodeId> extra_args,
                        absl::Span<const NodeId> id_remap) {
    absl::InlinedVector<NodeId, 12> args;
    int hoist_j = HoistedParamArg(n);
    auto orig_args = NodeArgs(n, extra_args);
    for (size_t j = 0; j < orig_args.size(); ++j) {
      NodeId a =
          orig_args[j] == kInvalidNode ? kInvalidNode : id_remap[orig_args[j]];
      if (static_cast<int>(j) == hoist_j && a != kInvalidNode) {
        if (hoisted_zero != kInvalidNode && out.IsZero(a)) {
          a = hoisted_zero;
        } else if (hoisted_one != kInvalidNode && out.IsOne(a)) {
          a = hoisted_one;
        }
      }
      args.push_back(a);
    }
    return args;
  };

  auto emit_main = [&](const Node& n, absl::Span<const NodeId> extra_args,
                       absl::Span<const NodeId> id_remap) -> NodeId {
    if (n.op == Op::Const) return b.Const(prog.consts[n.imm]);
    if (n.op == Op::Param) return b.ParamRef(n.imm);
    auto args = remap_args(n, extra_args, id_remap);
    uint16_t imm = n.op == Op::HeightToNormal ? region_remap[n.imm] : n.imm;
    return b.EmitRaw(n.op, args, imm, n.channels, n.flags);
  };

  // Band 1: [0 .. uniform_end)
  for (uint32_t i = 0; i < prog.nodes.size(); ++i) {
    if (live[i] && !varying[i]) {
      remap[i] = emit_main(prog.nodes[i], prog.extra_args, remap);
    }
  }
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (live_regions[k].empty()) continue;
    const Region& r = prog.regions[k];
    for (uint32_t i = 0; i < r.nodes.size(); ++i) {
      if (live_regions[k][i] && !varying_regions[k][i]) {
        region_node_remap[k][i] =
            emit_main(r.nodes[i], r.extra_args, region_node_remap[k]);
      }
    }
  }
  // Clone literal 0.0/1.0 `Op::Const` operands used in parameter slots where
  // boundary values should deduplicate with interior values (`NormalMap` /
  // `HeightToNormal` scale, microfacet roughness) into dedicated uniform nodes
  // so shared literal 0.0/1.0 elsewhere (e.g. Lambertian `ClosureDiffuse`
  // roughness, unit weights) keep folding algebraically.
  uint32_t hoisted_const_begin = static_cast<uint32_t>(out.nodes.size());
  auto hoist_for_nodes = [&](absl::Span<const Node> nodes,
                             absl::Span<const NodeId> extra_args,
                             absl::Span<const uint8_t> node_live,
                             absl::Span<const NodeId> id_remap) {
    for (size_t i = 0; i < nodes.size(); ++i) {
      if (!node_live[i]) continue;
      int j = HoistedParamArg(nodes[i]);
      if (j < 0) continue;
      NodeId id = id_remap[NodeArgs(nodes[i], extra_args)[j]];
      if (id == kInvalidNode) continue;
      if (out.IsZero(id) && hoisted_zero == kInvalidNode) {
        hoisted_zero = b.CloneConst(0);
      } else if (out.IsOne(id) && hoisted_one == kInvalidNode) {
        hoisted_one = b.CloneConst(1);
      }
    }
  };
  hoist_for_nodes(prog.nodes, prog.extra_args, live, remap);
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (!live_regions[k].empty()) {
      hoist_for_nodes(prog.regions[k].nodes, prog.regions[k].extra_args,
                      live_regions[k], region_node_remap[k]);
    }
  }
  out.uniform_end = static_cast<uint32_t>(out.nodes.size());

  // Band 2: [uniform_end .. opacity_end)
  for (uint32_t i = 0; i < prog.nodes.size(); ++i) {
    if (in_opacity[i]) {
      remap[i] = emit_main(prog.nodes[i], prog.extra_args, remap);
    }
  }
  out.opacity_end = static_cast<uint32_t>(out.nodes.size());

  // Band 3: [opacity_end .. surface_end)
  for (uint32_t i = 0; i < prog.nodes.size(); ++i) {
    if (live[i] && varying[i] && !IsClosureOp(prog.nodes[i].op) &&
        !in_opacity[i]) {
      remap[i] = emit_main(prog.nodes[i], prog.extra_args, remap);
    }
  }
  out.surface_end = static_cast<uint32_t>(out.nodes.size());

  // Band 4: [surface_end .. out.nodes.size())
  for (uint32_t i = 0; i < prog.nodes.size(); ++i) {
    if (live[i] && IsClosureOp(prog.nodes[i].op)) {
      remap[i] = emit_main(prog.nodes[i], prog.extra_args, remap);
    }
  }

  // Regions: varying nodes only, with `NodeId`s offset by `out.uniform_end`.
  out.regions.reserve(next_region);
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (live_regions[k].empty()) continue;
    const Region& r = prog.regions[k];
    Region new_reg;
    absl::flat_hash_map<LvnKey, NodeId> reg_lvn;
    for (uint32_t i = 0; i < r.nodes.size(); ++i) {
      if (!live_regions[k][i] || !varying_regions[k][i]) continue;
      const Node& n = r.nodes[i];
      auto args = remap_args(n, r.extra_args, region_node_remap[k]);
      uint16_t imm = n.op == Op::HeightToNormal ? region_remap[n.imm] : n.imm;
      LvnKey key = LvnKey::Make(n.op, n.channels, n.flags, imm, args);
      if (auto it = reg_lvn.find(key); it != reg_lvn.end()) {
        new_reg.nodes[it->second - out.uniform_end].flags |=
            n.flags & ~kNodeReadChannelsMask;
        region_node_remap[k][i] = it->second;
        continue;
      }
      if (out.uniform_end + new_reg.nodes.size() >= kMaxImm) {
        throw std::runtime_error("materialx: too many SSA nodes");
      }
      NodeId id = static_cast<NodeId>(out.uniform_end + new_reg.nodes.size());
      new_reg.nodes.push_back(PackNode(new_reg.extra_args, n.op, n.channels,
                                       n.flags, imm, key.args));
      reg_lvn.emplace(std::move(key), id);
      region_node_remap[k][i] = id;
    }
    new_reg.height_root = region_node_remap[k][r.height_root];
    new_reg.tc_root = r.tc_root == kInvalidNode
                          ? kInvalidNode
                          : region_node_remap[k][r.tc_root];
    out.regions.push_back(std::move(new_reg));
  }

  auto remap_root = [&](NodeId id) {
    return id == kInvalidNode ? kInvalidNode : remap[id];
  };
  out.result_root = remap_root(prog.result_root);
  out.bsdf_root = remap_root(prog.bsdf_root);
  out.opacity_root = remap_root(prog.opacity_root);

  auto [live_inputs, live_attrs] = CompactProgramTables(out);
  PackUniformScalars(out, hoisted_const_begin);
  return {std::move(out), std::move(live_inputs), std::move(live_attrs)};
}

// --- Verification & Dumping ---

void Check(bool cond, const char* msg) {
  if (!cond) throw std::logic_error(std::string("materialx verify: ") + msg);
}

void VerifyNodeScope(const Program& prog, ProgramStage stage,
                     absl::Span<const Node> nodes,
                     absl::Span<const NodeId> extra_args, int reg) {
  bool scheduled = stage == ProgramStage::Scheduled;
  uint32_t base = (reg >= 0 && scheduled) ? prog.uniform_end : 0;
  for (size_t i = 0; i < nodes.size(); ++i) {
    const Node& n = nodes[i];
    const OpInfo& info = GetOpInfo(n.op);
    if (stage != ProgramStage::Unresolved) {
      Check(info.kind != OpKind::Symbolic, "symbolic op after ResolveImages");
    }
    if (info.kind == OpKind::Closure) {
      Check(n.channels == 0, "closure node must have 0 channels");
      Check(reg < 0, "closure node inside region");
    } else {
      Check(n.channels >= 1 && n.channels <= 4, "invalid node channels");
    }
    if (n.arity > 3) {
      Check(static_cast<size_t>(n.args[0]) + n.arity <= extra_args.size(),
            "extra_args slice out of bounds");
    }
    auto args = NodeArgs(n, extra_args);
    if (scheduled && reg < 0) {
      if (i < prog.uniform_end) {
        Check(!info.is_varying && info.kind == OpKind::Value,
              "varying or non-value op in uniform band");
      } else if (i < prog.surface_end) {
        Check(info.kind == OpKind::Value, "non-value op in value band");
      } else {
        Check(info.kind == OpKind::Closure, "non-closure op in closure band");
      }
    }
    for (size_t j = 0; j < args.size(); ++j) {
      NodeId a = args[j];
      if (a == kInvalidNode) {
        Check(info.kind == OpKind::Closure,
              "kInvalidNode operand on non-closure op");
        continue;
      }
      bool order_ok = reg < 0 ? a < i
                              : ((a >= base && a < base + i) ||
                                 (scheduled && a < prog.uniform_end));
      Check(order_ok, "operand violates topological order or region isolation");
      const Node& arg_node =
          (reg >= 0 && a >= base) ? nodes[a - base] : prog.nodes[a];
      bool expect_closure =
          IsCombinatorClosure(n.op) &&
          (j == CombArg::kFirst ||
           (j == CombArg::kSecond && n.op != Op::ClosureMultiply));
      Check(IsClosureOp(arg_node.op) == expect_closure,
            "closure/value operand kind mismatch");
    }
    if (info.elementwise_arity != 0) {
      Check(n.arity == info.elementwise_arity, "elementwise arity mismatch");
    }
    auto check_req = [&](NodeId id) {
      Check(id != kInvalidNode, "missing required closure operand");
    };
    auto check_spec = [&](NodeId id) {
      check_req(id);
      if (scheduled) {
        Check(
            prog.nodes[id].channels == 1 || prog.nodes[id].op == Op::ToSpectrum,
            "non-scalar spectral closure operand must be ToSpectrum");
      }
    };
    switch (n.op) {
      case Op::Const:
        Check(n.arity == 0 && n.imm < prog.consts.size(), "invalid Const");
        break;
      case Op::Param:
        Check(n.arity == 0 && n.imm < prog.params.size(), "invalid Param");
        break;
      case Op::Image:
        Check(n.arity == 1 || n.arity == 3, "invalid Image arity");
        break;
      case Op::SampleInput: {
        uint8_t read_ch = n.flags & kNodeReadChannelsMask;
        Check(n.arity == 0 && (read_ch == 1 || read_ch == 3),
              "invalid SampleInput");
        break;
      }
      case Op::SampleInputUV: {
        uint8_t read_ch = n.flags & kNodeReadChannelsMask;
        Check(n.arity == 2 && (read_ch == 1 || read_ch == 3),
              "invalid SampleInputUV");
        break;
      }
      case Op::Attr: {
        uint8_t read_ch = n.flags & kNodeReadChannelsMask;
        Check(n.arity == 1 && n.imm < prog.attr_names.size() &&
                  (read_ch == 1 || read_ch == 3),
              "invalid Attr");
        break;
      }
      case Op::MakeVec:
        Check(n.arity >= 2 && n.arity <= 4, "invalid MakeVec arity");
        break;
      case Op::ToSpectrum:
        Check(n.arity == 1 && reg < 0, "invalid ToSpectrum");
        break;
      case Op::HeightToNormal:
        Check(n.arity == 1 && n.imm < prog.regions.size() &&
                  (reg < 0 || static_cast<int>(n.imm) < reg),
              "invalid HeightToNormal region");
        break;
      case Op::NormalMap:
        Check(n.arity == (n.imm == kNormalMapDefaultFrame ? 2 : 5),
              "invalid NormalMap arity");
        break;
      case Op::ClosureNull:
      case Op::ClosureOpaqueBlocker:
        Check(n.arity == 0, "invalid sentinel closure arity");
        break;
      case Op::ClosureDiffuse:
      case Op::ClosureBurley:
      case Op::ClosureSheen:
      case Op::ClosureTranslucent:
        Check(n.arity == DiffuseArg::kCount, "invalid diffuse closure arity");
        check_req(args[DiffuseArg::kWeight]);
        check_spec(args[DiffuseArg::kColor]);
        if (n.op != Op::ClosureTranslucent) {
          check_req(args[DiffuseArg::kRoughness]);
        }
        break;
      case Op::ClosureDielectric:
        Check(n.arity == DielectricArg::kCount, "invalid Dielectric arity");
        check_req(args[MicrofacetArg::kWeight]);
        check_req(args[MicrofacetArg::kRoughness]);
        check_req(args[DielectricArg::kIor]);
        check_spec(args[DielectricArg::kReflTint]);
        check_spec(args[DielectricArg::kTransTint]);
        if (scheduled) {
          Check((n.imm & kScatterPairedRefl) == 0,
                "kScatterPairedRefl must be cleared after SimplifyClosures");
        }
        break;
      case Op::ClosureConductor:
        Check(n.arity == ConductorArg::kCount, "invalid Conductor arity");
        check_req(args[MicrofacetArg::kWeight]);
        check_req(args[MicrofacetArg::kRoughness]);
        check_spec(args[ConductorArg::kIor]);
        check_spec(args[ConductorArg::kExt]);
        break;
      case Op::ClosureGenSchlick:
        Check(n.arity == GenSchlickArg::kCount, "invalid GenSchlick arity");
        check_req(args[MicrofacetArg::kWeight]);
        check_req(args[MicrofacetArg::kRoughness]);
        check_req(args[GenSchlickArg::kExponent]);
        if (scheduled && (n.imm & kScatterTwoSided) == 0) {
          Check(args[GenSchlickArg::kIor] != kInvalidNode,
                "GenSchlick missing expanded ior");
        }
        check_spec(args[GenSchlickArg::kColor0]);
        check_spec(args[GenSchlickArg::kColor82]);
        check_spec(args[GenSchlickArg::kColor90]);
        break;
      case Op::ClosureChiangHair:
        Check(n.arity == HairArg::kCount, "invalid ChiangHair arity");
        check_spec(args[HairArg::kTintR]);
        check_spec(args[HairArg::kTintTt]);
        check_spec(args[HairArg::kTintTrt]);
        check_req(args[HairArg::kRoughR]);
        check_req(args[HairArg::kRoughTt]);
        check_req(args[HairArg::kRoughTrt]);
        check_req(args[HairArg::kIor]);
        check_spec(args[HairArg::kAbsorption]);
        check_req(args[HairArg::kCuticleAngle]);
        break;
      case Op::ClosureLayer:
        Check(n.arity == 2, "invalid Layer arity");
        check_req(args[CombArg::kFirst]);
        check_req(args[CombArg::kSecond]);
        if (scheduled) {
          Check((prog.nodes[args[CombArg::kFirst]].flags &
                 kNodeClosureNeedsTp) != 0,
                "Layer top missing kNodeClosureNeedsTp");
        }
        break;
      case Op::ClosureAdd:
        Check(n.arity == 2, "invalid Add arity");
        check_req(args[CombArg::kFirst]);
        check_req(args[CombArg::kSecond]);
        break;
      case Op::ClosureMix:
        Check(n.arity == 3, "invalid Mix arity");
        check_req(args[CombArg::kFirst]);
        check_req(args[CombArg::kSecond]);
        check_spec(args[CombArg::kWeight]);
        break;
      case Op::ClosureMultiply:
        Check(n.arity == 2, "invalid Multiply arity");
        check_req(args[CombArg::kFirst]);
        check_spec(args[CombArg::kFactor]);
        break;
      default:
        break;
    }
  }
}

void DumpBand(std::ostringstream& os, const Program& prog,
              std::string_view label, absl::Span<const Node> nodes,
              absl::Span<const NodeId> extra_args, uint32_t begin, uint32_t end,
              uint32_t id_base = 0) {
  if (begin >= end) return;
  os << "[" << label << "]\n";
  for (uint32_t i = begin; i < end; ++i) {
    const Node& n = nodes[i];
    const OpInfo& info = GetOpInfo(n.op);
    os << "  %" << (id_base + i) << " = " << info.name;
    if (n.op == Op::Const) {
      os << "(" << prog.consts[n.imm] << ")";
    } else if (n.op == Op::Param) {
      os << "[" << n.imm << "](" << prog.params[n.imm] << ")";
    } else {
      bool show_imm =
          n.imm != 0 || n.op == Op::Chan ||
          (info.imm_kind != ImmKind::None && info.imm_kind != ImmKind::Literal);
      if (show_imm) os << "[" << n.imm << "]";
      os << "(";
      if (n.op == Op::Attr) os << "\"" << prog.attr_names[n.imm] << "\", ";
      auto args = NodeArgs(n, extra_args);
      for (size_t j = 0; j < args.size(); ++j) {
        if (j > 0) os << ", ";
        if (args[j] == kInvalidNode) {
          os << "_";
        } else {
          os << "%" << args[j];
        }
      }
      os << ")";
    }
    if (n.channels > 1) os << " : f" << static_cast<int>(n.channels);
    if (n.flags & kNodeClosureNeedsTp) os << " [needs_tp]";
    if (id_base == 0 && i < prog.uniform_offsets.size() &&
        prog.uniform_offsets[i] != kNoUniformScalar) {
      os << "  // u[" << prog.uniform_offsets[i] << "]";
    }
    os << "\n";
  }
}

}  // namespace

std::pair<std::vector<uint8_t>, std::vector<std::vector<uint8_t>>>
ComputeLiveMask(const Program& prog) {
  std::vector<uint8_t> live_main(prog.nodes.size(), 0);
  std::vector<uint8_t> region_used(prog.regions.size(), 0);
  std::vector<std::vector<uint8_t>> live_regions(prog.regions.size());

  auto mark_main = [&](NodeId id) {
    if (id != kInvalidNode) live_main[id] = 1;
  };
  mark_main(prog.result_root);
  mark_main(prog.bsdf_root);
  mark_main(prog.opacity_root);

  auto walk_back = [&](absl::Span<const Node> nodes,
                       absl::Span<const NodeId> extra_args,
                       std::vector<uint8_t>& live, uint32_t base_offset) {
    for (uint32_t i = static_cast<uint32_t>(nodes.size()); i-- > 0;) {
      if (!live[i]) continue;
      ForEachValidArg(nodes[i], extra_args, [&](NodeId a) {
        if (a < base_offset) {
          live_main[a] = 1;
        } else {
          live[a - base_offset] = 1;
        }
      });
      if (nodes[i].op == Op::HeightToNormal) region_used[nodes[i].imm] = 1;
    }
  };

  walk_back(prog.nodes, prog.extra_args, live_main, 0);
  for (size_t k = prog.regions.size(); k-- > 0;) {
    if (!region_used[k]) continue;
    const Region& r = prog.regions[k];
    auto& lr = live_regions[k];
    lr.assign(r.nodes.size(), 0);
    auto mark_reg = [&](NodeId id) {
      if (id == kInvalidNode) return;
      if (id < prog.uniform_end) {
        live_main[id] = 1;
      } else {
        lr[id - prog.uniform_end] = 1;
      }
    };
    mark_reg(r.height_root);
    mark_reg(r.tc_root);
    walk_back(r.nodes, r.extra_args, lr, prog.uniform_end);
  }
  if (prog.uniform_end > 0) {
    walk_back(absl::MakeConstSpan(prog.nodes).first(prog.uniform_end),
              prog.extra_args, live_main, 0);
  }
  return {std::move(live_main), std::move(live_regions)};
}

OptimizeResult OptimizeProgram(Program prog, bool spectral_result) {
  VerifyProgram(prog, ProgramStage::Resolved);
  SimplifyClosures(prog);
  ExpandClosureParams(prog, spectral_result);
  OptimizeResult res = PruneAndSchedule(std::move(prog));
  VerifyProgram(res.prog, ProgramStage::Scheduled);
  return res;
}

void VerifyProgram(const Program& prog, ProgramStage stage) {
  bool scheduled = stage == ProgramStage::Scheduled;
  uint32_t main_size = static_cast<uint32_t>(prog.nodes.size());
  Check(
      prog.consts.size() >= 2 && prog.consts[0] == 0.0 && prog.consts[1] == 1.0,
      "consts must start with {0.0, 1.0}");
  if (scheduled) {
    Check(prog.uniform_end <= prog.opacity_end &&
              prog.opacity_end <= prog.surface_end &&
              prog.surface_end <= main_size &&
              prog.uniform_offsets.size() == prog.uniform_end,
          "invalid schedule bounds");
  } else {
    Check(prog.uniform_end == 0, "uniform_end must be 0 before scheduling");
  }

  VerifyNodeScope(prog, stage, prog.nodes, prog.extra_args, -1);
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    const Region& r = prog.regions[k];
    uint32_t base = scheduled ? prog.uniform_end : 0;
    uint32_t end = base + static_cast<uint32_t>(r.nodes.size());
    bool tc_ok = r.tc_root == kInvalidNode ||
                 (r.tc_root >= base && r.tc_root < end) ||
                 (scheduled && r.tc_root < prog.uniform_end);
    Check(!r.nodes.empty() && r.height_root >= base && r.height_root < end &&
              tc_ok,
          "invalid region bounds or roots");
    VerifyNodeScope(prog, stage, r.nodes, r.extra_args, static_cast<int>(k));
  }

  auto check_val_root = [&](NodeId id, uint32_t lim, const char* msg) {
    if (id != kInvalidNode) {
      Check(id < lim && !IsClosureOp(prog.nodes[id].op), msg);
    }
  };
  check_val_root(prog.result_root, scheduled ? prog.surface_end : main_size,
                 "invalid result_root");
  check_val_root(prog.opacity_root, scheduled ? prog.opacity_end : main_size,
                 "invalid opacity_root");
  if (scheduled && prog.opacity_root != kInvalidNode) {
    Check(prog.IsClipped01(prog.opacity_root),
          "opacity_root must be clipped to [0, 1] when scheduled");
  }
  if (prog.bsdf_root != kInvalidNode) {
    Check(prog.bsdf_root < main_size &&
              IsClosureOp(prog.nodes[prog.bsdf_root].op),
          "invalid bsdf_root");
    if (scheduled) {
      Check(main_size > prog.surface_end && prog.bsdf_root == main_size - 1,
            "bsdf_root must sit at nodes.size() - 1 when scheduled");
    }
  }
}

std::string DumpProgram(const Program& prog) {
  std::ostringstream os;
  uint32_t main_size = static_cast<uint32_t>(prog.nodes.size());
  if (prog.surface_end == 0 && !prog.nodes.empty() &&
      !IsClosureOp(prog.nodes[0].op)) {
    DumpBand(os, prog, "nodes", prog.nodes, prog.extra_args, 0, main_size);
  } else {
    DumpBand(os, prog, "uniform", prog.nodes, prog.extra_args, 0,
             prog.uniform_end);
    DumpBand(os, prog, "opacity", prog.nodes, prog.extra_args, prog.uniform_end,
             prog.opacity_end);
    DumpBand(os, prog, "surface", prog.nodes, prog.extra_args, prog.opacity_end,
             prog.surface_end);
    DumpBand(os, prog, "closures", prog.nodes, prog.extra_args,
             prog.surface_end, main_size);
  }
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    const Region& r = prog.regions[k];
    std::string hdr = "region " + std::to_string(k) + " height=%" +
                      std::to_string(r.height_root);
    if (r.tc_root != kInvalidNode) {
      hdr += " tc=%" + std::to_string(r.tc_root);
    }
    DumpBand(os, prog, hdr, r.nodes, r.extra_args, 0,
             static_cast<uint32_t>(r.nodes.size()), prog.uniform_end);
  }
  if (prog.result_root != kInvalidNode) {
    os << "result = %" << prog.result_root << "\n";
  }
  if (prog.bsdf_root != kInvalidNode) {
    os << "bsdf = %" << prog.bsdf_root << "\n";
  }
  if (prog.opacity_root != kInvalidNode) {
    os << "opacity = %" << prog.opacity_root << "\n";
  }
  if (prog.thin_walled) os << "thin_walled = true\n";
  return os.str();
}

}  // namespace mitsuba::mtlx
