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
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>

#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/program.h"

namespace mitsuba::mtlx {
namespace {

void Check(bool cond, const char* msg) {
  if (!cond) throw std::logic_error(std::string("MtlxSSA verify: ") + msg);
}

std::vector<uint8_t> ComputeVarying(const MtlxValueProgram& prog) {
  std::vector<uint8_t> varying(prog.nodes.size(), 0);
  for (size_t i = 0; i < prog.nodes.size(); ++i) {
    const Node& n = prog.nodes[i];
    bool v = IsSpatiallyVaryingOp(n.op) || n.op == Op::SampleInput;
    for (ValueId a : NodeArgs(n, prog.extra_args)) v |= (varying[a] != 0);
    varying[i] = v ? 1 : 0;
  }
  return varying;
}

struct ClosureAnalysis {
  std::vector<uint8_t> is_opaque;
  std::vector<uint8_t> has_scat;
  std::vector<uint8_t> needs_tp;
};

ClosureAnalysis AnalyzeClosures(absl::Span<const ClosureNode> closures,
                                const MtlxValueProgram& values) {
  size_t n = closures.size();
  ClosureAnalysis a{std::vector<uint8_t>(n, 0), std::vector<uint8_t>(n, 0),
                    std::vector<uint8_t>(n, 0)};
  for (size_t i = 0; i < n; ++i) {
    const ClosureNode& c = closures[i];
    switch (c.op) {
      case ClosureOp::Null:
        break;
      case ClosureOp::OpaqueBlocker:
        a.is_opaque[i] = 1;
        break;
      case ClosureOp::Layer:
      case ClosureOp::Add:
        a.is_opaque[i] =
            a.is_opaque[c.comb.first] || a.is_opaque[c.comb.second];
        a.has_scat[i] = a.has_scat[c.comb.first] || a.has_scat[c.comb.second];
        break;
      case ClosureOp::Mix:
        a.is_opaque[i] =
            a.is_opaque[c.comb.first] && a.is_opaque[c.comb.second];
        a.has_scat[i] = a.has_scat[c.comb.first] || a.has_scat[c.comb.second];
        break;
      case ClosureOp::Multiply:
        a.is_opaque[i] = a.is_opaque[c.comb.first];
        a.has_scat[i] =
            a.has_scat[c.comb.first] && !IsConstZero(values, c.comb.weight);
        break;
      default: {
        ValueId w = LeafWeightId(c);
        a.is_opaque[i] = !LeafHasLayerThroughput(c);
        a.has_scat[i] = (w == kInvalidValue || !IsConstZero(values, w)) ? 1 : 0;
        break;
      }
    }
  }
  for (size_t i = n; i-- > 0;) {
    const ClosureNode& c = closures[i];
    if (c.op == ClosureOp::Layer) {
      if ((a.has_scat[c.comb.second] && !a.is_opaque[c.comb.first]) ||
          a.needs_tp[i]) {
        a.needs_tp[c.comb.first] = 1;
      }
      if (a.needs_tp[i] && !a.is_opaque[c.comb.first]) {
        a.needs_tp[c.comb.second] = 1;
      }
    } else if (a.needs_tp[i] && IsCombinator(c.op)) {
      a.needs_tp[c.comb.first] = 1;
      if (c.comb.second >= 0) a.needs_tp[c.comb.second] = 1;
    }
  }
  return a;
}

// Merges a matching `Layer(Dielectric(R), Dielectric(T))` pair into a single
// `Dielectric(RT)` closure so reflection and transmission share per-microfacet
// Fresnel instead of macrosurface layer throughput.
bool TryMergeDielectricRT(const MtlxValueProgram& values,
                          const ClosureNode& top, const ClosureNode& base,
                          ClosureNode& out) {
  if (top.op != ClosureOp::Dielectric || base.op != ClosureOp::Dielectric) {
    return false;
  }
  const auto& tm = top.microfacet;
  const auto& bm = base.microfacet;
  if ((tm.mode & kScatterModeMask) != kScatterR ||
      (bm.mode & kScatterModeMask) != kScatterT) {
    return false;
  }
  constexpr uint16_t kMatchFlags = kScatterThinWalled | kScatterRetroreflective;
  if (!IsConstOne(values, tm.weight) || !IsConstOne(values, bm.weight) ||
      tm.p[1] != bm.p[1] || tm.roughness != bm.roughness ||
      tm.normal != bm.normal || tm.tangent != bm.tangent ||
      (tm.mode & kMatchFlags) != (bm.mode & kMatchFlags)) {
    return false;
  }
  out = top;
  out.microfacet.mode = static_cast<uint16_t>(
      (tm.mode & ~(kScatterModeMask | kScatterTwoSided)) | kScatterRT |
      ((tm.mode & kScatterThinWalled) ? kScatterTwoSided : 0));
  out.microfacet.p[2] = bm.p[0] == tm.p[0] ? kInvalidValue : bm.p[0];
  return true;
}

void SimplifyClosures(MtlxBsdfProgram& prog) {
  auto clear_if_op = [&](ValueId& id, Op op) {
    if (id != kInvalidValue && prog.values.nodes[id].op == op) {
      id = kInvalidValue;
    }
  };

  for (ClosureNode& c : prog.closures) {
    if (prog.thin_walled && (c.op == ClosureOp::Dielectric ||
                             c.op == ClosureOp::GeneralizedSchlick)) {
      c.microfacet.mode |= kScatterThinWalled | kScatterTwoSided;
    }
    if (c.op >= ClosureOp::OrenNayarDiffuse && c.op <= ClosureOp::Translucent) {
      clear_if_op(c.diffuse.normal, Op::GeomNormalWorld);
    } else if (c.op >= ClosureOp::Dielectric &&
               c.op <= ClosureOp::GeneralizedSchlick) {
      clear_if_op(c.microfacet.normal, Op::GeomNormalWorld);
      clear_if_op(c.microfacet.tangent, Op::GeomTangentWorld);
      if (c.microfacet.tf_thickness != kInvalidValue &&
          IsConstZero(prog.values, c.microfacet.tf_thickness)) {
        c.microfacet.tf_thickness = c.microfacet.tf_ior = kInvalidValue;
      }
    } else if (c.op == ClosureOp::ChiangHair) {
      clear_if_op(c.hair.normal, Op::GeomNormalWorld);
      clear_if_op(c.hair.curve_direction, Op::GeomTangentWorld);
    }
  }

  if (prog.opacity_root != kInvalidValue) {
    if (IsConstZero(prog.values, prog.opacity_root)) {
      prog.closures = {ClosureNode::MakeNull()};
      return;
    }
    if (IsConstOne(prog.values, prog.opacity_root)) {
      prog.opacity_root = kInvalidValue;
    }
  }

  ClosureAnalysis info = AnalyzeClosures(prog.closures, prog.values);
  size_t n = prog.closures.size();
  std::vector<ClosureNode> simp;
  simp.reserve(n);
  std::vector<uint8_t> paired_simp;
  paired_simp.reserve(n);
  std::vector<int32_t> remap(n, -1);
  int32_t null_idx = -1, blocker_idx = -1;
  auto emit_node = [&](ClosureNode node, uint8_t paired = 0) -> int32_t {
    int32_t* cached = node.op == ClosureOp::Null            ? &null_idx
                      : node.op == ClosureOp::OpaqueBlocker ? &blocker_idx
                                                            : nullptr;
    if (cached && *cached >= 0) return *cached;
    int32_t idx = static_cast<int32_t>(simp.size());
    simp.push_back(node);
    paired_simp.push_back(paired);
    if (cached) *cached = idx;
    return idx;
  };
  auto is_null = [&](int32_t idx) { return simp[idx].op == ClosureOp::Null; };

  for (size_t i = 0; i < n; ++i) {
    ClosureNode c = prog.closures[i];
    if (!IsCombinator(c.op)) {
      remap[i] =
          emit_node(!info.has_scat[i] ? (info.is_opaque[i] && info.needs_tp[i]
                                             ? ClosureNode::MakeOpaqueBlocker()
                                             : ClosureNode::MakeNull())
                                      : c);
      continue;
    }
    int32_t old0 = c.comb.first, old1 = c.comb.second;
    int32_t c0 = remap[old0], c1 = old1 >= 0 ? remap[old1] : -1;
    int32_t folded = -1;
    if (c.op == ClosureOp::Layer) {
      if (info.is_opaque[old0] ||
          (!info.has_scat[old1] &&
           (!info.needs_tp[i] || !info.is_opaque[old1]))) {
        folded = c0;
      } else if (is_null(c0)) {
        folded = c1;
      } else {
        // Merge matching `Layer(Dielectric(R), Dielectric(T))` into a single
        // `Dielectric(RT)` (handling `Mix` on `top` for thin-film blends and
        // `Mix` on `base` for partial transmission in OpenPBR/StandardSurface).
        auto try_merge_with_t = [&](int32_t top_idx,
                                    ClosureNode t_node) -> int32_t {
          ClosureNode rt;
          if (TryMergeDielectricRT(prog.values, simp[top_idx], t_node, rt)) {
            return emit_node(rt);
          }
          if (simp[top_idx].op == ClosureOp::Mix) {
            ClosureNode rt0, rt1;
            int32_t f0 = simp[top_idx].comb.first;
            int32_t f1 = simp[top_idx].comb.second;
            ValueId mw = simp[top_idx].comb.weight;
            if (TryMergeDielectricRT(prog.values, simp[f0], t_node, rt0) &&
                TryMergeDielectricRT(prog.values, simp[f1], t_node, rt1)) {
              int32_t m0 = emit_node(rt0);
              int32_t m1 = emit_node(rt1);
              return emit_node(ClosureNode::MakeMix(m0, m1, mw));
            }
          }
          return -1;
        };

        if (int32_t merged = try_merge_with_t(c0, simp[c1]); merged >= 0) {
          folded = merged;
        } else if (simp[c1].op == ClosureOp::Mix) {
          int32_t fg = simp[c1].comb.first, bg = simp[c1].comb.second;
          ValueId mw = simp[c1].comb.weight;
          // Clone `c0` with `paired = 1` so the distributed `(1 - mw)`
          // `Dielectric(R)` keeps the same one-sided TIR as its `Dielectric(T)`
          // sibling without affecting unrelated shared uses of `c0`.
          auto emit_paired_top = [&]() -> int32_t {
            if (simp[c0].op == ClosureOp::Mix) {
              int32_t p0 = emit_node(simp[simp[c0].comb.first], /*paired=*/1);
              int32_t p1 = emit_node(simp[simp[c0].comb.second], /*paired=*/1);
              return emit_node(
                  ClosureNode::MakeMix(p0, p1, simp[c0].comb.weight));
            }
            return emit_node(simp[c0], /*paired=*/1);
          };
          auto layer_other = [&](int32_t other) {
            int32_t ptop = emit_paired_top();
            return is_null(other) ||
                           (simp[other].op == ClosureOp::OpaqueBlocker &&
                            !info.needs_tp[i])
                       ? ptop
                       : emit_node(ClosureNode::MakeLayer(ptop, other));
          };
          if (int32_t merged_fg = try_merge_with_t(c0, simp[fg]);
              merged_fg >= 0) {
            folded =
                emit_node(ClosureNode::MakeMix(merged_fg, layer_other(bg), mw));
          } else if (int32_t merged_bg = try_merge_with_t(c0, simp[bg]);
                     merged_bg >= 0) {
            folded =
                emit_node(ClosureNode::MakeMix(layer_other(fg), merged_bg, mw));
          }
        }
      }
    } else if (c.op == ClosureOp::Add) {
      if (is_null(c0) || (!info.has_scat[old0] &&
                          (!info.needs_tp[i] || info.is_opaque[old1]))) {
        folded = c1;
      } else if (is_null(c1) || (!info.has_scat[old1] &&
                                 (!info.needs_tp[i] || info.is_opaque[old0]))) {
        folded = c0;
      }
    } else if (c.op == ClosureOp::Mix) {
      if (IsConstZero(prog.values, c.comb.weight))
        folded = c1;
      else if (IsConstOne(prog.values, c.comb.weight) || c0 == c1)
        folded = c0;
    } else {  // Multiply
      if (IsConstOne(prog.values, c.comb.weight) || is_null(c0) ||
          simp[c0].op == ClosureOp::OpaqueBlocker) {
        folded = c0;
      } else if (IsConstZero(prog.values, c.comb.weight)) {
        if (!info.needs_tp[i]) {
          folded = emit_node(ClosureNode::MakeNull());
        } else if (info.is_opaque[old0]) {
          folded = emit_node(ClosureNode::MakeOpaqueBlocker());
        }
        // Else keep `Multiply` to preserve partial `tp[c]` for `Layer.top`.
      }
    }
    if (folded >= 0) {
      remap[i] = folded;
    } else {
      c.comb.first = c0;
      c.comb.second = c1;
      remap[i] = emit_node(c);
    }
  }

  int32_t root = remap[n - 1];
  if (simp[root].op == ClosureOp::OpaqueBlocker) {
    prog.closures = {ClosureNode::MakeNull()};
    return;
  }

  std::vector<uint8_t> live(simp.size(), 0);
  live[root] = 1;
  for (int32_t i = root; i >= 0; --i) {
    if (!live[i] || !IsCombinator(simp[i].op)) continue;
    live[simp[i].comb.first] = 1;
    if (simp[i].comb.second >= 0) live[simp[i].comb.second] = 1;
  }

  std::vector<ClosureNode> compact;
  std::vector<uint8_t> paired_refl;
  std::vector<int32_t> cremap(simp.size(), -1);
  for (int32_t i = 0; i <= root; ++i) {
    if (!live[i]) continue;
    ClosureNode c = simp[i];
    c.flags = kClosureNone;
    if (IsCombinator(c.op)) {
      c.comb.first = cremap[c.comb.first];
      if (c.comb.second >= 0) c.comb.second = cremap[c.comb.second];
    }
    cremap[i] = static_cast<int32_t>(compact.size());
    compact.push_back(c);
    paired_refl.push_back(paired_simp[i]);
  }

  // Mark every reflection-only `Dielectric` two-sided unless it sits in a
  // `Layer` directly paired above an unmerged solid `Dielectric(T)` sharing
  // the same IOR (e.g., `standard_surface` with
  // `transmission_extra_roughness`), or was split off from such a pair when
  // distributing over a partial-transmission `Mix`. Exterior coats (such as
  // `coat_bsdf` over solid glass) stay two-sided so exiting rays never trap in
  // bogus back-face TIR.
  if (!prog.thin_walled) {
    auto mark_matching_r = [&](int32_t top_root, ValueId ior_id) {
      std::vector<uint8_t> vis(compact.size(), 0);
      vis[top_root] = 1;
      for (int32_t j = top_root; j >= 0; --j) {
        if (!vis[j]) continue;
        const ClosureNode& cj = compact[j];
        if (IsCombinator(cj.op)) {
          vis[cj.comb.first] = 1;
          if (cj.comb.second >= 0) vis[cj.comb.second] = 1;
        } else if (cj.op == ClosureOp::Dielectric &&
                   (cj.microfacet.mode & kScatterModeMask) == kScatterR &&
                   cj.microfacet.p[1] == ior_id) {
          paired_refl[j] = 1;
        }
      }
    };
    for (size_t i = 0; i < compact.size(); ++i) {
      if (compact[i].op != ClosureOp::Layer) continue;
      int32_t top = compact[i].comb.first, base = compact[i].comb.second;
      std::vector<uint8_t> vis(compact.size(), 0);
      vis[base] = 1;
      for (int32_t j = base; j >= 0; --j) {
        if (!vis[j]) continue;
        const ClosureNode& cj = compact[j];
        if (IsCombinator(cj.op) && cj.op != ClosureOp::Layer) {
          vis[cj.comb.first] = 1;
          if (cj.comb.second >= 0) vis[cj.comb.second] = 1;
        } else if (cj.op == ClosureOp::Dielectric &&
                   (cj.microfacet.mode & kScatterModeMask) == kScatterT) {
          mark_matching_r(top, cj.microfacet.p[1]);
        }
      }
    }
    for (size_t i = 0; i < compact.size(); ++i) {
      ClosureNode& c = compact[i];
      if (c.op == ClosureOp::Dielectric &&
          (c.microfacet.mode & kScatterModeMask) == kScatterR &&
          !paired_refl[i]) {
        c.microfacet.mode |= kScatterTwoSided;
      }
    }
  }

  ClosureAnalysis final_info = AnalyzeClosures(compact, prog.values);
  for (size_t i = 0; i < compact.size(); ++i) {
    if (final_info.needs_tp[i]) compact[i].flags |= kClosureNeedsTp;
  }
  prog.closures = std::move(compact);
}

OptimizeResult PruneAndSchedule(MtlxValueProgram& prog, MtlxBsdfProgram* bsdf) {
  LiveMask live_mask = ComputeLiveMask(prog, bsdf);
  const std::vector<uint8_t>& live = live_mask.node;
  const std::vector<uint8_t>& live_region = live_mask.region;

  std::vector<uint8_t> varying = ComputeVarying(prog);
  std::vector<uint8_t> in_opacity(prog.main_end, 0);
  if (bsdf && bsdf->opacity_root != kInvalidValue &&
      varying[bsdf->opacity_root]) {
    in_opacity[bsdf->opacity_root] = 1;
    for (uint32_t i = prog.main_end; i-- > 0;) {
      if (!in_opacity[i]) continue;
      for (ValueId a : NodeArgs(prog.nodes[i], prog.extra_args)) {
        if (varying[a]) in_opacity[a] = 1;
      }
    }
  }

  // Schedule into 4 bands: [uniform | opacity | surface | regions].
  MtlxValueProgram out;
  out.opaques = prog.opaques;
  out.attr_names = prog.attr_names;
  IrBuilder b(out);
  std::vector<ValueId> remap(prog.nodes.size(), kInvalidValue);
  std::vector<uint16_t> region_remap(prog.regions.size(), kMaxImm);
  uint16_t next_region = 0;
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (live_region[k]) region_remap[k] = next_region++;
  }

  auto hoisted_arg = [](const Node& n) -> int {
    if (n.op == Op::NormalMap) return 1;
    if (n.op == Op::HeightToNormal) return 0;
    return -1;
  };
  uint32_t hoisted_const_begin = kMaxImm;
  ValueId hoisted_zero = kInvalidValue;
  ValueId hoisted_one = kInvalidValue;
  auto hoist_unit_const = [&](ValueId id) -> ValueId {
    if (id == kInvalidValue || id >= hoisted_const_begin) return id;
    const Node& n = out.nodes[id];
    if (n.op != Op::Const) return id;
    double v = out.consts[n.imm];
    if (v != 0.0 && v != 1.0) return id;
    ValueId& slot = (v == 0.0) ? hoisted_zero : hoisted_one;
    if (slot == kInvalidValue) {
      if (out.nodes.size() >= kMaxImm) {
        throw std::runtime_error("materialx_expr: too many SSA nodes");
      }
      slot = static_cast<ValueId>(out.nodes.size());
      out.nodes.push_back(n);
    }
    return slot;
  };

  auto emit = [&](uint32_t i) -> ValueId {
    const Node& n = prog.nodes[i];
    if (n.op == Op::Const) return b.Const(prog.consts[n.imm]);
    if (n.op == Op::Opaque) return b.OpaqueRef(n.imm);
    absl::InlinedVector<ValueId, 8> args;
    int hoist_j = varying[i] ? hoisted_arg(n) : -1;
    auto orig_args = NodeArgs(n, prog.extra_args);
    for (size_t j = 0; j < orig_args.size(); ++j) {
      ValueId a = remap[orig_args[j]];
      if (static_cast<int>(j) == hoist_j) a = hoist_unit_const(a);
      args.push_back(a);
    }
    uint16_t imm = n.op == Op::HeightToNormal ? region_remap[n.imm] : n.imm;
    return b.EmitRaw(n.op, args, imm, n.channels, n.flags);
  };

  for (uint32_t i = 0; i < prog.main_end; ++i) {
    if (live[i] && !varying[i]) remap[i] = emit(i);
  }
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (!live_region[k]) continue;
    for (uint32_t i = prog.regions[k].begin; i < prog.regions[k].end; ++i) {
      if (live[i] && !varying[i]) remap[i] = emit(i);
    }
  }
  // Clone literal 0.0/1.0 `Op::Const` operands used in parameter slots where
  // boundary values should deduplicate with interior values (`NormalMap` /
  // `HeightToNormal` scale, microfacet roughness) into dedicated uniform nodes
  // so shared literal 0.0/1.0 elsewhere (e.g. Lambertian `OrenNayarDiffuse`
  // roughness, unit weights) keep folding algebraically.
  hoisted_const_begin = static_cast<uint32_t>(out.nodes.size());
  for (uint32_t i = 0; i < prog.nodes.size(); ++i) {
    if (!live[i] || !varying[i]) continue;
    int j = hoisted_arg(prog.nodes[i]);
    if (j >= 0) {
      (void)hoist_unit_const(
          remap[NodeArgs(prog.nodes[i], prog.extra_args)[j]]);
    }
  }
  if (bsdf) {
    for (const ClosureNode& c : bsdf->closures) {
      if (c.op == ClosureOp::Dielectric || c.op == ClosureOp::Conductor ||
          c.op == ClosureOp::GeneralizedSchlick) {
        (void)hoist_unit_const(remap[c.microfacet.roughness]);
      }
    }
  }
  out.uniform_end = static_cast<uint32_t>(out.nodes.size());

  for (uint32_t i = 0; i < prog.main_end; ++i) {
    if (live[i] && varying[i] && in_opacity[i]) remap[i] = emit(i);
  }
  out.opacity_end = static_cast<uint32_t>(out.nodes.size());

  for (uint32_t i = 0; i < prog.main_end; ++i) {
    if (live[i] && varying[i] && !in_opacity[i]) remap[i] = emit(i);
  }
  out.main_end = static_cast<uint32_t>(out.nodes.size());

  out.regions.reserve(next_region);
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    if (!live_region[k]) continue;
    b.ResetGvn();
    uint32_t begin = static_cast<uint32_t>(out.nodes.size());
    for (uint32_t i = prog.regions[k].begin; i < prog.regions[k].end; ++i) {
      if (live[i] && varying[i]) remap[i] = emit(i);
    }
    out.regions.push_back({begin, static_cast<uint32_t>(out.nodes.size()),
                           remap[prog.regions[k].root],
                           prog.regions[k].has_texcoord});
  }

  if (prog.result_root != kInvalidValue) {
    out.result_root = remap[prog.result_root];
  }
  if (bsdf) {
    if (bsdf->opacity_root != kInvalidValue) {
      bsdf->opacity_root = remap[bsdf->opacity_root];
    }
    for (ClosureNode& c : bsdf->closures) {
      ForEachClosureValueId(c, [&](ValueId& id) { id = remap[id]; });
      if (c.op == ClosureOp::Dielectric || c.op == ClosureOp::Conductor ||
          c.op == ClosureOp::GeneralizedSchlick) {
        c.microfacet.roughness = hoist_unit_const(c.microfacet.roughness);
      }
    }
  }

  // Monotonically compact `opaques`, `attr_names`, and texture `inputs`.
  auto compact_table = [](std::vector<uint16_t>& map, auto parallel_vec,
                          std::vector<uint16_t>* live_out) {
    uint16_t next = 0;
    for (size_t i = 0; i < map.size(); ++i) {
      if (map[i] == kMaxImm) continue;
      if constexpr (!std::is_null_pointer_v<decltype(parallel_vec)>) {
        if (next != i) (*parallel_vec)[next] = std::move((*parallel_vec)[i]);
      }
      if (live_out) live_out->push_back(static_cast<uint16_t>(i));
      map[i] = next++;
    }
    if constexpr (!std::is_null_pointer_v<decltype(parallel_vec)>) {
      parallel_vec->resize(next);
    }
  };
  std::vector<uint16_t> opaque_map(out.opaques.size(), kMaxImm);
  std::vector<uint16_t> attr_map(out.attr_names.size(), kMaxImm);
  std::vector<uint16_t> input_map;
  for (const Node& n : out.nodes) {
    if (n.op == Op::Opaque) {
      opaque_map[n.imm] = 0;
    } else if (n.op == Op::Attr) {
      attr_map[n.imm] = 0;
    } else if (n.op == Op::SampleInput || n.op == Op::SampleInputUV) {
      if (n.imm >= input_map.size()) input_map.resize(n.imm + 1, kMaxImm);
      input_map[n.imm] = 0;
    }
  }
  OptimizeResult result;
  compact_table(opaque_map, &out.opaques, nullptr);
  compact_table(attr_map, &out.attr_names, &result.live_attrs);
  compact_table(input_map, nullptr, &result.live_inputs);
  for (Node& n : out.nodes) {
    if (n.op == Op::Opaque)
      n.imm = opaque_map[n.imm];
    else if (n.op == Op::Attr)
      n.imm = attr_map[n.imm];
    else if (n.op == Op::SampleInput || n.op == Op::SampleInputUV) {
      n.imm = input_map[n.imm];
    }
  }

  // Pack uniform values read outside `[0 .. uniform_end)` into opaque
  // `uniform_scalars_` so instances differing only in constant parameter values
  // (e.g. IOR, roughness, normal scale, UV scale/offset) deduplicate in Dr.Jit
  // vcalls. Keep literal 0.0 and 1.0 outside `[hoisted_const_begin ..
  // uniform_end)` so algebraic folds (Lambertian `OrenNayarDiffuse`, unit
  // weights, `Clip(x, 0, 1)`) stay intact.
  std::vector<uint8_t> escaped(out.uniform_end, 0);
  auto mark_esc = [&](ValueId id) {
    if (id != kInvalidValue && id < out.uniform_end) escaped[id] = 1;
  };
  for (size_t i = out.uniform_end; i < out.nodes.size(); ++i) {
    for (ValueId a : NodeArgs(out.nodes[i], out.extra_args)) mark_esc(a);
  }
  mark_esc(out.result_root);
  if (bsdf) {
    mark_esc(bsdf->opacity_root);
    for (const ClosureNode& c : bsdf->closures) {
      ForEachClosureValueId(c, mark_esc);
    }
  }
  out.uniform_offsets.assign(out.uniform_end, kNoUniformScalar);
  for (uint32_t u = 0; u < out.uniform_end; ++u) {
    Op op = out.nodes[u].op;
    if (!escaped[u] || op == Op::Opaque) continue;
    if (op == Op::Const && u < hoisted_const_begin) {
      double v = out.consts[out.nodes[u].imm];
      if (v == 0.0 || v == 1.0) continue;
    }
    out.uniform_offsets[u] = out.uniform_scalar_count;
    out.uniform_scalar_count += out.nodes[u].channels;
  }
  prog = std::move(out);
  return result;
}

const char* OpName(Op op) {
  static constexpr const char* kNames[] = {
      "const",     "opaque", "sample",  "sample_uv", "attr",      "uv",
      "pos_w",     "n_w",    "t_w",     "b_w",       "wi_w",      "normalmap",
      "h2n",       "neg",    "abs",     "sin",       "cos",       "tan",
      "exp",       "round",  "floor",   "ceil",      "sqrt",      "log",
      "asin",      "acos",   "fract",   "add",       "mul",       "eq",
      "min",       "max",    "sub",     "div",       "lt",        "le",
      "pow",       "atan2",  "select",  "mix",       "clip",      "fma",
      "chan",      "dot",    "vec2",    "rot2d",     "normalize", "rgb",
      "cross",     "rot3d",  "rgb2hsv", "hsv2rgb",   "blackbody", "vec4",
      "cellnoise", "noise",  "worley",  "fractal",
  };
  static_assert(std::size(kNames) == static_cast<size_t>(Op::Fractal) + 1);
  return kNames[static_cast<size_t>(op)];
}

const char* ClosureOpName(ClosureOp op) {
  static constexpr const char* kNames[] = {
      "null",        "opaque_blocker", "diffuse",    "burley",
      "sheen",       "translucent",    "dielectric", "conductor",
      "gen_schlick", "chiang_hair",    "layer",      "mix",
      "add",         "multiply",
  };
  static_assert(std::size(kNames) ==
                static_cast<size_t>(ClosureOp::Multiply) + 1);
  return kNames[static_cast<size_t>(op)];
}

void DumpBand(std::ostringstream& os, const MtlxValueProgram& prog,
              const char* label, uint32_t begin, uint32_t end) {
  if (begin >= end) return;
  os << "[" << label << "]\n";
  for (uint32_t i = begin; i < end; ++i) {
    const Node& n = prog.nodes[i];
    os << "  %" << i << " = " << OpName(n.op);
    if (n.op == Op::Const) {
      os << "(" << prog.consts[n.imm] << ")";
    } else if (n.op == Op::Opaque) {
      os << "[" << n.imm << "](" << prog.opaques[n.imm] << ")";
    } else {
      if (n.imm != 0 || n.op == Op::SampleInput || n.op == Op::SampleInputUV ||
          n.op == Op::Attr || n.op == Op::HeightToNormal || n.op == Op::Chan) {
        os << "[" << n.imm << "]";
      }
      os << "(";
      if (n.op == Op::Attr) os << "\"" << prog.attr_names[n.imm] << "\", ";
      auto args = NodeArgs(n, prog.extra_args);
      for (size_t j = 0; j < args.size(); ++j) {
        if (j > 0) os << ", ";
        os << "%" << args[j];
      }
      os << ")";
    }
    if (n.channels > 1) os << " : f" << int(n.channels);
    if (i < prog.uniform_offsets.size() &&
        prog.uniform_offsets[i] != kNoUniformScalar) {
      os << "  // u[" << prog.uniform_offsets[i] << "]";
    }
    os << "\n";
  }
}

}  // namespace

LiveMask ComputeLiveMask(const MtlxValueProgram& prog,
                         const MtlxBsdfProgram* bsdf) {
  LiveMask live{std::vector<uint8_t>(prog.nodes.size(), 0),
                std::vector<uint8_t>(prog.regions.size(), 0)};
  auto mark = [&](ValueId id) {
    if (id != kInvalidValue) live.node[id] = 1;
  };
  if (bsdf) {
    mark(bsdf->opacity_root);
    for (const ClosureNode& c : bsdf->closures) {
      ForEachClosureValueId(c, mark);
    }
  } else {
    mark(prog.result_root);
  }
  auto walk_back = [&](uint32_t begin, uint32_t end) {
    for (uint32_t i = end; i-- > begin;) {
      if (!live.node[i]) continue;
      for (ValueId a : NodeArgs(prog.nodes[i], prog.extra_args)) {
        live.node[a] = 1;
      }
      if (prog.nodes[i].op == Op::HeightToNormal) {
        live.region[prog.nodes[i].imm] = 1;
      }
    }
  };
  walk_back(0, prog.main_end);
  for (size_t k = prog.regions.size(); k-- > 0;) {
    if (!live.region[k]) continue;
    live.node[prog.regions[k].root] = 1;
    walk_back(prog.regions[k].begin, prog.regions[k].end);
  }
  return live;
}

void VerifyValueProgram(const MtlxValueProgram& prog, bool scheduled) {
  Check(
      prog.consts.size() >= 2 && prog.consts[0] == 0.0 && prog.consts[1] == 1.0,
      "consts must start with {0.0, 1.0}");
  Check(prog.main_end <= prog.nodes.size(), "main_end out of range");
  if (scheduled) {
    Check(prog.uniform_end <= prog.opacity_end &&
              prog.opacity_end <= prog.main_end &&
              prog.uniform_offsets.size() == prog.uniform_end,
          "invalid schedule bounds");
  }

  std::vector<int> node_region(prog.nodes.size(), -1);
  uint32_t cursor = prog.main_end;
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    const Region& r = prog.regions[k];
    Check(r.begin == cursor && r.begin < r.end && r.end <= prog.nodes.size() &&
              r.root >= r.begin && r.root < r.end,
          "invalid region bounds or root");
    std::fill(node_region.begin() + r.begin, node_region.begin() + r.end,
              static_cast<int>(k));
    cursor = r.end;
  }
  Check(cursor == prog.nodes.size(), "trailing nodes outside regions");

  for (size_t i = 0; i < prog.nodes.size(); ++i) {
    const Node& n = prog.nodes[i];
    Check(n.channels >= 1 && n.channels <= 4, "invalid node channels");
    if (n.arity > 3) {
      Check(static_cast<size_t>(n.args[0]) + n.arity <= prog.extra_args.size(),
            "extra_args slice out of bounds");
    }
    auto args = NodeArgs(n, prog.extra_args);
    int reg = node_region[i];
    if (scheduled && i < prog.uniform_end) {
      Check(!IsSpatiallyVaryingOp(n.op) && n.op != Op::SampleInput,
            "varying op in uniform band");
    }
    for (ValueId a : args) {
      bool order_ok = reg < 0 ? a < i
                              : ((a >= prog.regions[reg].begin && a < i) ||
                                 (scheduled && a < prog.uniform_end));
      Check(order_ok, "operand violates topological order or region isolation");
    }
    if (int ew = ElementwiseArity(n.op)) {
      Check(n.arity == ew, "elementwise arity mismatch");
    }
    switch (n.op) {
      case Op::Const:
        Check(n.arity == 0 && n.imm < prog.consts.size(), "invalid Const");
        break;
      case Op::Opaque:
        Check(n.arity == 0 && n.imm < prog.opaques.size(), "invalid Opaque");
        break;
      case Op::Attr: {
        uint8_t read_ch = n.flags & kNodeReadChannelsMask;
        Check(n.arity == 1 && n.imm < prog.attr_names.size() &&
                  (read_ch == 1 || read_ch == 3),
              "invalid Attr");
        break;
      }
      case Op::HeightToNormal:
        Check(n.arity == 1 && n.imm < prog.regions.size() &&
                  (reg < 0 || static_cast<int>(n.imm) < reg),
              "invalid HeightToNormal region");
        break;
      case Op::NormalMap:
        Check(n.arity == (n.imm == kNormalMapDefaultFrame ? 2 : 5),
              "invalid NormalMap arity");
        break;
      default:
        break;
    }
  }
  if (prog.result_root != kInvalidValue) {
    Check(prog.result_root < prog.main_end, "invalid result_root");
  }
}

void VerifyBsdfProgram(const MtlxBsdfProgram& prog, bool scheduled) {
  VerifyValueProgram(prog.values, scheduled);
  Check(prog.values.result_root == kInvalidValue && !prog.closures.empty(),
        "invalid BSDF program roots");
  if (prog.opacity_root != kInvalidValue) {
    uint32_t lim = scheduled ? prog.values.opacity_end : prog.values.main_end;
    Check(prog.opacity_root < lim, "invalid opacity_root");
  }
  for (size_t i = 0; i < prog.closures.size(); ++i) {
    const ClosureNode& c = prog.closures[i];
    ForEachClosureValueId(c, [&](ValueId id) {
      Check(id < prog.values.main_end, "closure ValueId out of bounds");
    });
    if (IsCombinator(c.op)) {
      Check(
          c.comb.first >= 0 && static_cast<size_t>(c.comb.first) < i &&
              (c.op == ClosureOp::Multiply ||
               (c.comb.second >= 0 && static_cast<size_t>(c.comb.second) < i)),
          "combinator child index out of bounds");
    }
  }
}

std::string DumpValueProgram(const MtlxValueProgram& prog) {
  std::ostringstream os;
  DumpBand(os, prog, "uniform", 0, prog.uniform_end);
  DumpBand(os, prog, "opacity", prog.uniform_end, prog.opacity_end);
  DumpBand(os, prog, "surface", prog.opacity_end, prog.main_end);
  for (size_t k = 0; k < prog.regions.size(); ++k) {
    const Region& r = prog.regions[k];
    std::string hdr = "region " + std::to_string(k) + " root=%" +
                      std::to_string(r.root) +
                      (r.has_texcoord ? " tc=1" : " tc=0");
    DumpBand(os, prog, hdr.c_str(), r.begin, r.end);
  }
  if (prog.result_root != kInvalidValue) {
    os << "result = %" << prog.result_root << "\n";
  }
  return os.str();
}

std::string DumpBsdfProgram(const MtlxBsdfProgram& prog) {
  std::ostringstream os;
  os << DumpValueProgram(prog.values) << "[closures]\n";
  for (size_t i = 0; i < prog.closures.size(); ++i) {
    const ClosureNode& c = prog.closures[i];
    os << "  #" << i << " = " << ClosureOpName(c.op) << "(";
    bool first = true;
    if (IsCombinator(c.op)) {
      os << "#" << c.comb.first;
      if (c.comb.second >= 0) os << ", #" << c.comb.second;
      first = false;
    }
    ForEachClosureValueId(c, [&](ValueId id) {
      if (!first) os << ", ";
      os << "%" << id;
      first = false;
    });
    os << ")";
    if (c.flags & kClosureNeedsTp) os << " [needs_tp]";
    os << "\n";
  }
  if (prog.opacity_root != kInvalidValue) {
    os << "opacity = %" << prog.opacity_root << "\n";
  }
  if (prog.thin_walled) os << "thin_walled = true\n";
  return os.str();
}

OptimizeResult OptimizeValueProgram(MtlxValueProgram& prog) {
  VerifyValueProgram(prog, false);
  OptimizeResult res = PruneAndSchedule(prog, nullptr);
  VerifyValueProgram(prog, true);
  return res;
}

OptimizeResult OptimizeBsdfProgram(MtlxBsdfProgram& prog) {
  VerifyBsdfProgram(prog, false);
  SimplifyClosures(prog);
  VerifyBsdfProgram(prog, false);
  OptimizeResult res = PruneAndSchedule(prog.values, &prog);
  VerifyBsdfProgram(prog, true);
  return res;
}

}  // namespace mitsuba::mtlx
