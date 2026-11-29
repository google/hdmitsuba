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

#include "hdmitsuba/materialx/ir_builder.h"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>
#include <mitsuba/core/vector.h>

#include "hdmitsuba/materialx/math.h"
#include "hdmitsuba/materialx/program.h"

namespace mitsuba::mtlx {
namespace {

uint64_t ConstKey(double v) {
  if (v == 0.0) v = 0.0;
  uint64_t bits = 0;
  std::memcpy(&bits, &v, sizeof(bits));
  return bits;
}

}  // namespace

IrBuilder::IrBuilder(std::vector<Node>& nodes, std::vector<NodeId>& extra_args,
                     std::vector<double>& consts, std::vector<double>& params)
    : nodes_(nodes), extra_args_(extra_args), consts_(consts), params_(params) {
  for (size_t i = 0; i < consts_.size(); ++i) {
    const_map_.try_emplace(ConstKey(consts_[i]), static_cast<uint16_t>(i));
  }
  varying_.reserve(nodes_.size());
  for (const Node& n : nodes_) varying_.push_back(ComputeVarying(n));
}

IrBuilder::IrBuilder(Program& prog)
    : IrBuilder(prog.nodes, prog.extra_args, prog.consts, prog.params) {}

IrBuilder::IrBuilder(Region& region, Program& prog)
    : IrBuilder(region.nodes, region.extra_args, prog.consts, prog.params) {}

NodeId IrBuilder::Const(double value) {
  if (value == 0.0) value = 0.0;  // Canonicalize -0.0 to +0.0.
  auto [it, inserted] = const_map_.try_emplace(
      ConstKey(value), static_cast<uint16_t>(consts_.size()));
  if (inserted) {
    if (consts_.size() >= kMaxImm) {
      throw std::runtime_error("materialx: too many constants");
    }
    consts_.push_back(value);
  }
  return EmitRaw(Op::Const, {}, it->second, 1, 0);
}

NodeId IrBuilder::ConstRgb(double r, double g, double b) {
  return (r == g && g == b) ? Const(r) : Rgb(Const(r), Const(g), Const(b));
}

uint16_t IrBuilder::AddParam(double value) {
  if (params_.size() >= kMaxImm) {
    throw std::runtime_error("materialx: too many parameters");
  }
  params_.push_back(value);
  return static_cast<uint16_t>(params_.size() - 1);
}

std::optional<std::array<double, 4>> IrBuilder::ConstValue(NodeId id) const {
  const Node& n = nodes_[id];
  if (n.op == Op::Const) {
    double v = consts_[n.imm];
    return std::array<double, 4>{v, v, v, v};
  }
  if (n.op == Op::MakeVec) {
    std::array<double, 4> out{};
    auto args = NodeArgs(n, extra_args_);
    for (size_t i = 0; i < args.size(); ++i) {
      std::optional<double> v = ConstScalar(args[i]);
      if (!v) return std::nullopt;
      out[i] = *v;
    }
    return out;
  }
  return std::nullopt;
}

NodeId IrBuilder::CloneConst(uint16_t const_imm) {
  if (nodes_.size() >= kMaxImm) {
    throw std::runtime_error("materialx: too many SSA nodes");
  }
  Node n{Op::Const, 1, 0, 0, const_imm, {}};
  n.flags = ComputeNodeFlags(n);
  NodeId id = static_cast<NodeId>(nodes_.size());
  nodes_.push_back(n);
  varying_.push_back(0);
  return id;
}

NodeId IrBuilder::EmitRaw(Op op, absl::Span<const NodeId> args, uint16_t imm,
                          uint8_t ch, uint8_t flags) {
  LvnKey key = LvnKey::Make(op, ch, flags, imm, args);
  if (auto it = lvn_.find(key); it != lvn_.end()) {
    nodes_[it->second].flags |= flags & ~kNodeReadChannelsMask;
    return it->second;
  }
  if (nodes_.size() >= kMaxImm) {
    throw std::runtime_error("materialx: too many SSA nodes");
  }
  Node n = PackNode(extra_args_, op, ch, flags, imm, key.args);
  n.flags = ComputeNodeFlags(n);
  NodeId id = static_cast<NodeId>(nodes_.size());
  nodes_.push_back(n);
  varying_.push_back(ComputeVarying(n));
  lvn_.emplace(std::move(key), id);
  return id;
}

NodeId IrBuilder::Emit(Op op, absl::Span<const NodeId> args, uint16_t imm,
                       uint8_t explicit_ch, uint8_t flags) {
  if (IsClosureOp(op)) return EmitClosure(op, args, imm, flags);

  switch (op) {
    case Op::Chan: {
      if (IsScalar(args[0])) return args[0];
      const Node& src = nodes_[args[0]];
      if (src.op == Op::MakeVec) {
        auto vargs = NodeArgs(src, extra_args_);
        if (imm < vargs.size()) return Chan(vargs[imm], 0);
      }
      break;
    }
    case Op::Dot:
      for (int i = 0; i < 2; ++i) {
        if (IsScalar(args[i])) {
          if (auto cv = ConstValue(args[1 - i])) {
            double sum = (*cv)[0] + (*cv)[1] + (imm >= 3 ? (*cv)[2] : 0.0) +
                         (imm == 4 ? (*cv)[3] : 0.0);
            if (std::abs(sum - 1.0) <= 1e-12) return args[i];
          }
        }
      }
      break;
    case Op::MakeVec:
      if (IsScalar(args[0]) &&
          std::all_of(args.begin() + 1, args.end(),
                      [&](NodeId a) { return a == args[0]; })) {
        return args[0];
      }
      if (nodes_[args[0]].op == Op::Chan && nodes_[args[0]].imm == 0) {
        NodeId src = nodes_[args[0]].args[0];
        if (Channels(src) == args.size()) {
          bool identity = true;
          for (size_t i = 1; i < args.size(); ++i) {
            identity &= nodes_[args[i]].op == Op::Chan &&
                        nodes_[args[i]].imm == i &&
                        nodes_[args[i]].args[0] == src;
          }
          if (identity) return src;
        }
      }
      break;
    case Op::ToSpectrum:
      if (IsScalar(args[0])) return imm != 0 ? args[0] : Clip01(args[0]);
      if (nodes_[args[0]].op == Op::ToSpectrum && nodes_[args[0]].imm == imm) {
        return args[0];
      }
      break;
    case Op::Neg:
      if (IsZero(args[0])) return Zero();
      if (nodes_[args[0]].op == Op::Neg) return nodes_[args[0]].args[0];
      break;
    case Op::Add:
      if (IsZero(args[0])) return args[1];
      if (IsZero(args[1])) return args[0];
      if (nodes_[args[1]].op == Op::Neg) {
        return Emit(Op::Sub, {args[0], nodes_[args[1]].args[0]}, 0,
                    explicit_ch);
      }
      if (nodes_[args[0]].op == Op::Neg) {
        return Emit(Op::Sub, {args[1], nodes_[args[0]].args[0]}, 0,
                    explicit_ch);
      }
      break;
    case Op::Sub:
      if (args[0] == args[1]) return Zero();
      if (IsZero(args[1])) return args[0];
      if (IsZero(args[0])) return Neg(args[1]);
      if (nodes_[args[1]].op == Op::Neg) {
        return Emit(Op::Add, {args[0], nodes_[args[1]].args[0]}, 0,
                    explicit_ch);
      }
      break;
    case Op::Mul:
      if (IsZero(args[0]) || IsZero(args[1])) return Zero();
      if (IsOne(args[0])) return args[1];
      if (IsOne(args[1])) return args[0];
      break;
    case Op::Div:
      if (IsZero(args[0]) || IsZero(args[1])) return Zero();
      if (IsOne(args[1])) return args[0];
      break;
    case Op::Pow:
      if (auto ev = ConstScalar(args[1])) {
        if (*ev == 0.0) return One();
        if (*ev == 1.0) return args[0];
        if (*ev == 0.5) return Emit(Op::Sqrt, {args[0]});
        if (*ev == 2.0) return Mul(args[0], args[0]);
        if (*ev == 3.0) return Mul(Mul(args[0], args[0]), args[0]);
      }
      break;
    case Op::Fma:
      if (IsZero(args[0]) || IsZero(args[1])) return args[2];
      if (IsZero(args[2])) {
        return Emit(Op::Mul, {args[0], args[1]}, 0, explicit_ch);
      }
      if (IsOne(args[0])) {
        return Emit(Op::Add, {args[1], args[2]}, 0, explicit_ch);
      }
      if (IsOne(args[1])) {
        return Emit(Op::Add, {args[0], args[2]}, 0, explicit_ch);
      }
      break;
    case Op::Clip:
      if (IsClipped01(args[0]) && IsZero(args[1]) && IsOne(args[2])) {
        return args[0];
      }
      break;
    case Op::Select: {
      if (IsZero(args[0]) || args[1] == args[2]) return args[2];
      if (IsOne(args[0])) return args[1];
      const Node& cn = nodes_[args[0]];
      if (IsOne(args[1]) && IsZero(args[2]) &&
          (cn.op == Op::Lt || cn.op == Op::Le || cn.op == Op::Eq)) {
        return args[0];
      }
      if (IsZero(args[1]) && IsOne(args[2])) {
        if (cn.op == Op::Lt) return Emit(Op::Le, {cn.args[1], cn.args[0]});
        if (cn.op == Op::Le) return Emit(Op::Lt, {cn.args[1], cn.args[0]});
      }
      break;
    }
    case Op::Mix:
      if (IsZero(args[2]) || args[0] == args[1]) return args[1];
      if (IsOne(args[2])) return args[0];
      break;
    case Op::Lt:
      if (args[0] == args[1]) return Zero();
      break;
    case Op::Le:
    case Op::Eq:
      if (args[0] == args[1]) return One();
      break;
    case Op::Min:
    case Op::Max:
      if (args[0] == args[1]) return args[0];
      break;
    case Op::Rotate2D:
    case Op::Rotate3D:
      if (IsZero(args[1])) return args[0];
      break;
    case Op::Normalize: {
      const Node& an = nodes_[args[0]];
      if ((an.op == Op::Normalize && an.imm == imm) ||
          (imm == 3 && IsUnitNormal(args[0]))) {
        return args[0];
      }
      break;
    }
    case Op::NormalMap: {
      auto c = ConstValue(args[0]);
      if (IsZero(args[1]) || IsZero(args[0]) ||
          (c && (*c)[0] == 0.5 && (*c)[1] == 0.5 && (*c)[2] >= 0.5)) {
        return (imm == kNormalMapDefaultFrame || IsZero(args[2]))
                   ? GeomNormal()
                   : Emit(Op::Normalize, {args[2]}, 3);
      }
      if (imm == 0 && nodes_[args[2]].op == Op::GeomNormalWorld &&
          nodes_[args[3]].op == Op::GeomTangentWorld &&
          nodes_[args[4]].op == Op::GeomBitangentWorld) {
        return Emit(Op::NormalMap, {args[0], args[1]}, kNormalMapDefaultFrame);
      }
      break;
    }
    case Op::HeightToNormal:
      if (IsZero(args[0])) return ConstRgb(0.5, 0.5, 1.0);
      break;
    default:
      break;
  }

  uint8_t ch = explicit_ch ? explicit_ch : DeduceChannels(op, args, imm);

  // Fold pure ops whose operands are all compile-time constants.
  if (IsPureOp(op) && op != Op::MakeVec && args.size() <= 3) {
    Vector<double, 4> cargs[3], out(0.0);
    bool all_const = true;
    for (size_t i = 0; i < args.size() && all_const; ++i) {
      if (auto cv = ConstValue(args[i])) {
        cargs[i] = Vector<double, 4>((*cv)[0], (*cv)[1], (*cv)[2], (*cv)[3]);
      } else {
        all_const = false;
      }
    }
    Node tmp{op, ch, static_cast<uint8_t>(args.size()), flags, imm, {}};
    if (all_const && detail::EvalPureOp<double>(tmp, cargs, out)) {
      bool ok = true;
      for (uint8_t c = 0; c < ch; ++c) {
        ok &= std::abs(out[c]) <= std::numeric_limits<float>::max();
      }
      if (ok) {
        if (ch == 1) return Const(out[0]);
        NodeId comps[4];
        for (uint8_t c = 0; c < ch; ++c) comps[c] = Const(out[c]);
        return MakeVec(absl::MakeConstSpan(comps, ch));
      }
    }
  }

  // Collapse affine ops on a single varying value (`x * scale + bias`) and
  // hoist uniform scale/bias arithmetic out of the varying chain.
  if (auto af = TryDecomposeAffine(op, args, ch)) {
    bool clipped = (flags & kNodeClipped01) != 0 ||
                   (op == Op::Mix && IsClipped01(args[0]) &&
                    IsClipped01(args[1]) && IsClipped01(args[2]));
    NodeId res = EmitAffine(*af, ch);
    if (clipped) nodes_[res].flags |= kNodeClipped01;
    return res;
  }

  return EmitRaw(op, args, imm, ch, flags);
}

NodeId IrBuilder::ClosureDiffuse(NodeId weight, NodeId color, NodeId roughness,
                                 uint16_t energy_comp, NodeId normal) {
  return Emit(Op::ClosureDiffuse, {weight, color, roughness, normal},
              energy_comp);
}

NodeId IrBuilder::ClosureBurley(NodeId weight, NodeId color, NodeId roughness,
                                NodeId normal) {
  return Emit(Op::ClosureBurley, {weight, color, roughness, normal});
}

NodeId IrBuilder::ClosureSheen(NodeId weight, NodeId color, NodeId roughness,
                               uint16_t mode, NodeId normal) {
  return Emit(Op::ClosureSheen, {weight, color, roughness, normal}, mode);
}

NodeId IrBuilder::ClosureTranslucent(NodeId weight, NodeId color,
                                     NodeId normal) {
  return Emit(Op::ClosureTranslucent, {weight, color, kInvalidNode, normal});
}

NodeId IrBuilder::ClosureDielectric(NodeId weight, NodeId roughness,
                                    uint16_t mode, NodeId normal,
                                    NodeId tangent, NodeId tf_thickness,
                                    NodeId tf_ior, NodeId refl_tint, NodeId ior,
                                    NodeId trans_tint) {
  return Emit(
      Op::ClosureDielectric,
      {weight, roughness, normal, tangent, tf_thickness, tf_ior, refl_tint, ior,
       trans_tint == kInvalidNode ? refl_tint : trans_tint},
      mode);
}

NodeId IrBuilder::ClosureConductor(NodeId weight, NodeId roughness,
                                   uint16_t mode, NodeId normal, NodeId tangent,
                                   NodeId tf_thickness, NodeId tf_ior,
                                   NodeId ior, NodeId ext) {
  return Emit(
      Op::ClosureConductor,
      {weight, roughness, normal, tangent, tf_thickness, tf_ior, ior, ext},
      mode);
}

NodeId IrBuilder::ClosureGenSchlick(NodeId weight, NodeId roughness,
                                    uint16_t mode, NodeId normal,
                                    NodeId tangent, NodeId tf_thickness,
                                    NodeId tf_ior, NodeId color0,
                                    NodeId color82, NodeId color90,
                                    NodeId exponent) {
  return Emit(Op::ClosureGenSchlick,
              {weight, roughness, normal, tangent, tf_thickness, tf_ior, color0,
               color82, color90, exponent, kInvalidNode},
              mode);
}

NodeId IrBuilder::ClosureChiangHair(NodeId tint_r, NodeId tint_tt,
                                    NodeId tint_trt, NodeId rough_r,
                                    NodeId rough_tt, NodeId rough_trt,
                                    NodeId ior, NodeId absorption,
                                    NodeId cuticle_angle, NodeId normal,
                                    NodeId curve_dir) {
  return Emit(Op::ClosureChiangHair,
              {tint_r, tint_tt, tint_trt, rough_r, rough_tt, rough_trt, ior,
               absorption, cuticle_angle, normal, curve_dir});
}

NodeId IrBuilder::EmitClosure(Op op, absl::Span<const NodeId> in_args,
                              uint16_t imm, uint8_t flags) {
  if (op == Op::ClosureNull || op == Op::ClosureOpaqueBlocker) {
    return EmitRaw(op, {}, 0, 0, flags);
  }
  if (IsCombinatorClosure(op)) {
    // Bottom-up folds that are unconditionally sound without `needs_tp`.
    NodeId c0 = in_args[CombArg::kFirst];
    if (op == Op::ClosureLayer) {
      NodeId c1 = in_args[CombArg::kSecond];
      if (nodes_[c0].op == Op::ClosureNull) return c1;
      if (IsClosureOpaque(c0) || nodes_[c1].op == Op::ClosureNull) return c0;
    } else if (op == Op::ClosureAdd) {
      NodeId c1 = in_args[CombArg::kSecond];
      if (nodes_[c0].op == Op::ClosureNull) return c1;
      if (nodes_[c1].op == Op::ClosureNull) return c0;
    } else if (op == Op::ClosureMix) {
      NodeId c1 = in_args[CombArg::kSecond];
      if (IsZero(in_args[CombArg::kWeight])) return c1;
      if (IsOne(in_args[CombArg::kWeight]) || c0 == c1) return c0;
    } else if (op == Op::ClosureMultiply) {
      if (IsOne(in_args[CombArg::kFactor]) ||
          nodes_[c0].op == Op::ClosureNull ||
          nodes_[c0].op == Op::ClosureOpaqueBlocker) {
        return c0;
      }
    }
    return EmitRaw(op, in_args, imm, 0, flags);
  }
  if ((IsDiffuseClosure(op) || IsMicrofacetClosure(op)) && IsZero(in_args[0])) {
    return LeafHasLayerThroughput(op, imm) ? ClosureNull()
                                           : ClosureOpaqueBlocker();
  }
  auto clear_if_op = [&](NodeId& id, Op match) {
    if (id != kInvalidNode && nodes_[id].op == match) id = kInvalidNode;
  };
  absl::InlinedVector<NodeId, 12> a(in_args.begin(), in_args.end());
  if (IsDiffuseClosure(op)) {
    clear_if_op(a[DiffuseArg::kNormal], Op::GeomNormalWorld);
  } else if (IsMicrofacetClosure(op)) {
    clear_if_op(a[MicrofacetArg::kNormal], Op::GeomNormalWorld);
    clear_if_op(a[MicrofacetArg::kTangent], Op::GeomTangentWorld);
    if (a[MicrofacetArg::kTfThickness] != kInvalidNode &&
        IsZero(a[MicrofacetArg::kTfThickness])) {
      a[MicrofacetArg::kTfThickness] = kInvalidNode;
      a[MicrofacetArg::kTfIor] = kInvalidNode;
    }
  } else if (op == Op::ClosureChiangHair) {
    clear_if_op(a[HairArg::kNormal], Op::GeomNormalWorld);
    clear_if_op(a[HairArg::kCurveDir], Op::GeomTangentWorld);
  }
  return EmitRaw(op, a, imm, 0, flags);
}

uint8_t IrBuilder::ComputeVarying(const Node& n) const {
  if (IsSpatiallyVaryingOp(n.op) || IsClosureOp(n.op)) return 1;
  bool v = false;
  ForEachValidArg(n, extra_args_, [&](NodeId a) { v |= IsVarying(a); });
  return v ? 1 : 0;
}

uint8_t IrBuilder::ComputeNodeFlags(const Node& n) const {
  auto args = NodeArgs(n, extra_args_);
  if (IsClosureOp(n.op)) {
    bool opaque = !LeafHasLayerThroughput(n);
    if (n.op == Op::ClosureNull) {
      opaque = false;
    } else if (n.op == Op::ClosureLayer || n.op == Op::ClosureAdd) {
      opaque = IsClosureOpaque(args[0]) || IsClosureOpaque(args[1]);
    } else if (n.op == Op::ClosureMix) {
      opaque = IsClosureOpaque(args[0]) && IsClosureOpaque(args[1]);
    } else if (n.op == Op::ClosureMultiply) {
      opaque = IsClosureOpaque(args[0]);
    }
    return static_cast<uint8_t>((n.flags & kNodeClosureNeedsTp) |
                                (opaque ? kNodeClosureOpaque : 0));
  }

  bool clip = (n.flags & kNodeClipped01) != 0;
  bool unit = (n.flags & kNodeUnitNormal) != 0;
  switch (n.op) {
    case Op::Const:
      clip |= consts_[n.imm] >= 0.0 && consts_[n.imm] <= 1.0;
      break;
    case Op::Fract:
    case Op::Lt:
    case Op::Le:
    case Op::Eq:
    case Op::CellNoise:
      clip = true;
      break;
    case Op::Chan:
      clip |= IsClipped01(args[0]);
      break;
    case Op::Clip:
    case Op::Select:
      clip |= IsClipped01(args[1]) && IsClipped01(args[2]);
      if (n.op == Op::Select) {
        unit |= IsUnitNormal(args[1]) && IsUnitNormal(args[2]);
      }
      break;
    case Op::MakeVec:
    case Op::Min:
    case Op::Max:
    case Op::Mul:
    case Op::Mix:
      clip |= std::all_of(args.begin(), args.end(),
                          [&](NodeId a) { return IsClipped01(a); });
      break;
    case Op::GeomNormalWorld:
    case Op::GeomTangentWorld:
    case Op::GeomBitangentWorld:
    case Op::GeomIncidentDir:
    case Op::NormalMap:
      unit = true;
      break;
    default:
      break;
  }
  return static_cast<uint8_t>((n.flags & kNodeReadChannelsMask) |
                              (clip ? kNodeClipped01 : 0) |
                              (unit ? kNodeUnitNormal : 0));
}

std::optional<IrBuilder::AffineForm> IrBuilder::TryDecomposeAffine(
    Op op, absl::Span<const NodeId> in, uint8_t out_ch) {
  if (ElementwiseArity(op) == 0) return std::nullopt;
  // Copy operands locally before emitting uniform helpers that may grow
  // `nodes_`.
  NodeId a[3] = {};
  uint8_t max_ch = 1;
  for (size_t i = 0; i < in.size(); ++i) {
    a[i] = in[i];
    max_ch = std::max(max_ch, Channels(a[i]));
  }
  if (out_ch != max_ch) return std::nullopt;
  switch (op) {
    case Op::Neg:
      if (IsVarying(a[0])) return AffineForm{a[0], Const(-1.0), Zero()};
      return std::nullopt;
    case Op::Add:
    case Op::Mul: {
      bool v0 = IsVarying(a[0]), v1 = IsVarying(a[1]);
      if (v0 == v1) return std::nullopt;
      NodeId vx = v0 ? a[0] : a[1], u = v0 ? a[1] : a[0];
      return op == Op::Add ? AffineForm{vx, One(), u}
                           : AffineForm{vx, u, Zero()};
    }
    case Op::Sub: {
      bool v0 = IsVarying(a[0]), v1 = IsVarying(a[1]);
      if (v0 && !v1) return AffineForm{a[0], One(), Neg(a[1])};
      if (!v0 && v1) return AffineForm{a[1], Const(-1.0), a[0]};
      return std::nullopt;
    }
    case Op::Div:
      if (IsVarying(a[0]) && !IsVarying(a[1])) {
        return AffineForm{a[0], Div(One(), a[1]), Zero()};
      }
      return std::nullopt;
    case Op::Fma: {
      bool v0 = IsVarying(a[0]), v1 = IsVarying(a[1]);
      if (!IsVarying(a[2]) && v0 != v1) {
        return AffineForm{v0 ? a[0] : a[1], v0 ? a[1] : a[0], a[2]};
      }
      return std::nullopt;
    }
    case Op::Mix:
      if (!IsVarying(a[0]) && !IsVarying(a[1]) && IsVarying(a[2])) {
        return AffineForm{a[2], Sub(a[0], a[1]), a[1]};
      }
      return std::nullopt;
    default:
      return std::nullopt;
  }
}

NodeId IrBuilder::EmitAffine(AffineForm af, uint8_t ch) {
  if (IsZero(af.scale)) return af.bias;
  if (IsOne(af.scale) && IsZero(af.bias)) return af.x;

  // Collapse chained affine `up(x) * scale + bias` into one varying op.
  Node dn = nodes_[af.x];
  if (dn.arity <= 3) {
    if (auto up = TryDecomposeAffine(
            dn.op, absl::MakeConstSpan(dn.args, dn.arity), dn.channels)) {
      auto ok = [ch](uint8_t c) { return c == 1 || c == ch; };
      if (ok(Channels(af.x)) && ok(Channels(up->x)) &&
          ok(Channels(up->scale)) && ok(Channels(up->bias)) &&
          ok(Channels(af.scale)) && ok(Channels(af.bias))) {
        af.x = up->x;
        af.bias = Fma(up->bias, af.scale, af.bias);
        af.scale = Mul(up->scale, af.scale);
        if (IsZero(af.scale)) return af.bias;
        if (IsOne(af.scale) && IsZero(af.bias)) return af.x;
      }
    }
  }

  auto is_neg_one = [&](NodeId id) { return ConstScalar(id) == -1.0; };
  if (IsZero(af.bias)) {
    return is_neg_one(af.scale) ? EmitRaw(Op::Neg, {af.x}, 0, ch, 0)
                                : EmitRaw(Op::Mul, {af.x, af.scale}, 0, ch, 0);
  }
  if (IsOne(af.scale)) {
    return nodes_[af.bias].op == Op::Neg
               ? EmitRaw(Op::Sub, {af.x, nodes_[af.bias].args[0]}, 0, ch, 0)
               : EmitRaw(Op::Add, {af.x, af.bias}, 0, ch, 0);
  }
  if (is_neg_one(af.scale)) {
    return EmitRaw(Op::Sub, {af.bias, af.x}, 0, ch, 0);
  }
  return EmitRaw(Op::Fma, {af.x, af.scale, af.bias}, 0, ch, 0);
}

uint8_t IrBuilder::DeduceChannels(Op op, absl::Span<const NodeId> args,
                                  uint16_t imm) const {
  if (ElementwiseArity(op) != 0) {
    uint8_t ch = 1;
    for (NodeId a : args) ch = std::max(ch, nodes_[a].channels);
    return ch;
  }
  switch (op) {
    case Op::Const:
    case Op::Param:
    case Op::Chan:
    case Op::Dot:
      return 1;
    case Op::GeomUV:
    case Op::Rotate2D:
      return 2;
    case Op::MakeVec:
      return static_cast<uint8_t>(args.size());
    case Op::Normalize:
      return imm == 4 ? 4 : (imm == 2 ? 2 : 3);
    case Op::ToSpectrum:
      return imm != 0 ? 4 : 3;
    case Op::CellNoise:
    case Op::Noise:
    case Op::Worley:
    case Op::Fractal:
      return NoiseIsVec3(imm) ? 3 : 1;
    case Op::RgbToHsv:
    case Op::HsvToRgb:
      return nodes_[args[0]].channels == 4 ? 4 : 3;
    default:
      return 3;
  }
}

}  // namespace mitsuba::mtlx
