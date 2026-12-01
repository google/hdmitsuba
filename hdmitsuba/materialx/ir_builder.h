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

#include <array>
#include <cstdint>
#include <optional>
#include <utility>
#include <vector>

#include <absl/container/flat_hash_map.h>
#include <absl/container/inlined_vector.h>
#include <absl/types/span.h>

#include "hdmitsuba/materialx/program.h"

namespace mitsuba::mtlx {

// Lookup key for per-scope local value numbering (LVN), deduplicating
// structurally identical nodes within a single basic-block SSA scope.
struct LvnKey {
  Op op;
  uint8_t channels;
  uint8_t flags;
  uint16_t imm;
  absl::InlinedVector<NodeId, 4> args;

  static LvnKey Make(Op op, uint8_t ch, uint8_t flags, uint16_t imm,
                     absl::Span<const NodeId> args) {
    LvnKey key{op,
               ch,
               static_cast<uint8_t>(flags & kNodeReadChannelsMask),
               imm,
               {args.begin(), args.end()}};
    if ((IsCommutativeOp(op) || op == Op::Fma) && key.args.size() >= 2 &&
        key.args[0] > key.args[1]) {
      std::swap(key.args[0], key.args[1]);
    }
    return key;
  }

  bool operator==(const LvnKey& o) const {
    return op == o.op && channels == o.channels && flags == o.flags &&
           imm == o.imm && args == o.args;
  }

  template <typename H>
  friend H AbslHashValue(H h, const LvnKey& k) {
    return H::combine(std::move(h), k.op, k.channels, k.flags, k.imm, k.args);
  }
};

// Builds flat SSA `Node`s into `(nodes, extra_args)` with O(1) local value
// numbering (LVN / hash-consing within the current SSA scope), commutative
// canonicalization, pure constant folding, and all bottom-up algebraic,
// affine, `Clip01`, and closure rewrites on construction (analogous to
// `drjit-core/src/op.cpp`).
class IrBuilder {
  struct AffineForm {
    NodeId x, scale, bias;
  };

 public:
  explicit IrBuilder(Program& prog);
  IrBuilder(Region& region, Program& prog);

  NodeId Zero() { return Const(0.0); }
  NodeId One() { return Const(1.0); }
  NodeId Const(double value);
  NodeId ConstRgb(double r, double g, double b) {
    return Rgb(Const(r), Const(g), Const(b));
  }

  uint16_t AddParam(double value);
  NodeId Param(double value) { return ParamRef(AddParam(value)); }
  NodeId ParamRef(uint16_t idx) { return EmitRaw(Op::Param, {}, idx, 1, 0); }

  bool IsZero(NodeId id) const {
    return nodes_[id].op == Op::Const && nodes_[id].imm == 0;
  }
  bool IsOne(NodeId id) const {
    return nodes_[id].op == Op::Const && nodes_[id].imm == 1;
  }
  std::optional<double> ConstScalar(NodeId id) const {
    return nodes_[id].op == Op::Const
               ? std::optional<double>(consts_[nodes_[id].imm])
               : std::nullopt;
  }
  std::optional<std::array<double, 4>> ConstValue(NodeId id) const;
  bool IsVarying(NodeId id) const { return varying_[id] != 0; }
  bool IsClipped01(NodeId id) const {
    return (nodes_[id].flags & kNodeClipped01) != 0;
  }
  bool IsUnitNormal(NodeId id) const {
    return (nodes_[id].flags & kNodeUnitNormal) != 0;
  }
  bool IsClosureOpaque(NodeId id) const {
    return (nodes_[id].flags & kNodeClosureOpaque) != 0;
  }
  uint8_t Channels(NodeId id) const { return nodes_[id].channels; }
  bool IsScalar(NodeId id) const { return nodes_[id].channels == 1; }
  const Node& GetNode(NodeId id) const { return nodes_[id]; }
  absl::Span<const NodeId> Args(NodeId id) const {
    return NodeArgs(nodes_[id], extra_args_);
  }

  // Appends an un-deduplicated `Op::Const` node (used by `PruneAndSchedule`
  // for dedicated uniform constant clones).
  NodeId CloneConst(uint16_t const_imm);

  // Emits a node directly with commutative canonicalization and LVN
  // deduplication (no algebraic rewrites or constant folding).
  NodeId EmitRaw(Op op, absl::Span<const NodeId> args, uint16_t imm, uint8_t ch,
                 uint8_t flags);

  NodeId Emit(Op op, absl::Span<const NodeId> args = {}, uint16_t imm = 0,
              uint8_t explicit_ch = 0, uint8_t flags = 0);

  // Value constructors.
  NodeId GeomUV(uint8_t ch = 2) { return Emit(Op::GeomUV, {}, 0, ch); }
  NodeId GeomPos() { return Emit(Op::GeomPosWorld); }
  NodeId GeomNormal() { return Emit(Op::GeomNormalWorld); }
  NodeId GeomTangent() { return Emit(Op::GeomTangentWorld); }
  NodeId GeomBitangent() { return Emit(Op::GeomBitangentWorld); }
  NodeId Chan(NodeId v, uint16_t c) { return Emit(Op::Chan, {v}, c); }
  NodeId Neg(NodeId a) { return Emit(Op::Neg, {a}); }
  NodeId Sqrt(NodeId a) { return Emit(Op::Sqrt, {a}); }
  NodeId Add(NodeId a, NodeId b) { return Emit(Op::Add, {a, b}); }
  NodeId Sub(NodeId a, NodeId b) { return Emit(Op::Sub, {a, b}); }
  NodeId Mul(NodeId a, NodeId b) { return Emit(Op::Mul, {a, b}); }
  NodeId Div(NodeId a, NodeId b) { return Emit(Op::Div, {a, b}); }
  NodeId Min(NodeId a, NodeId b) { return Emit(Op::Min, {a, b}); }
  NodeId Max(NodeId a, NodeId b) { return Emit(Op::Max, {a, b}); }
  NodeId Lt(NodeId a, NodeId b) { return Emit(Op::Lt, {a, b}); }
  NodeId Le(NodeId a, NodeId b) { return Emit(Op::Le, {a, b}); }
  NodeId Fma(NodeId a, NodeId b, NodeId c) { return Emit(Op::Fma, {a, b, c}); }
  NodeId Select(NodeId c, NodeId t, NodeId f) {
    return Emit(Op::Select, {c, t, f});
  }
  NodeId Mix(NodeId fg, NodeId bg, NodeId m) {
    return Emit(Op::Mix, {fg, bg, m});
  }
  NodeId Clip(NodeId v, NodeId lo, NodeId hi) {
    return Emit(Op::Clip, {v, lo, hi});
  }
  NodeId Clip01(NodeId v) { return Clip(v, Zero(), One()); }
  NodeId MakeVec(absl::Span<const NodeId> elems) {
    return Emit(Op::MakeVec, elems);
  }
  NodeId Vec2(NodeId x, NodeId y) { return Emit(Op::MakeVec, {x, y}); }
  NodeId Rgb(NodeId r, NodeId g, NodeId b) {
    return Emit(Op::MakeVec, {r, g, b});
  }
  NodeId Vec4(NodeId xyz, NodeId w) {
    NodeId c[4] = {Chan(xyz, 0), Chan(xyz, 1), Chan(xyz, 2), w};
    return Emit(Op::MakeVec, c);
  }
  NodeId ToSpectrum(NodeId v, bool unbounded = false) {
    return Emit(Op::ToSpectrum, {v}, unbounded ? 1 : 0);
  }

  // Closure constructors.
  NodeId ClosureNull() { return EmitRaw(Op::ClosureNull, {}, 0, 0, 0); }
  NodeId ClosureOpaqueBlocker() {
    return EmitRaw(Op::ClosureOpaqueBlocker, {}, 0, 0, 0);
  }
  NodeId ClosureDiffuse(NodeId weight, NodeId color, NodeId roughness,
                        uint16_t energy_comp, NodeId normal) {
    return Emit(Op::ClosureDiffuse, {weight, color, roughness, normal},
                energy_comp);
  }
  NodeId ClosureBurley(NodeId weight, NodeId color, NodeId roughness,
                       NodeId normal) {
    return Emit(Op::ClosureBurley, {weight, color, roughness, normal});
  }
  NodeId ClosureSheen(NodeId weight, NodeId color, NodeId roughness,
                      uint16_t mode, NodeId normal) {
    return Emit(Op::ClosureSheen, {weight, color, roughness, normal}, mode);
  }
  NodeId ClosureTranslucent(NodeId weight, NodeId color, NodeId normal) {
    return Emit(Op::ClosureTranslucent, {weight, color, kInvalidNode, normal});
  }
  NodeId ClosureDielectric(NodeId weight, NodeId roughness, uint16_t mode,
                           NodeId normal, NodeId tangent, NodeId tf_thickness,
                           NodeId tf_ior, NodeId refl_tint, NodeId ior,
                           NodeId trans_tint = kInvalidNode) {
    return Emit(
        Op::ClosureDielectric,
        {weight, roughness, normal, tangent, tf_thickness, tf_ior, refl_tint,
         ior, trans_tint == kInvalidNode ? refl_tint : trans_tint},
        mode);
  }
  NodeId ClosureConductor(NodeId weight, NodeId roughness, uint16_t mode,
                          NodeId normal, NodeId tangent, NodeId tf_thickness,
                          NodeId tf_ior, NodeId ior, NodeId ext) {
    return Emit(
        Op::ClosureConductor,
        {weight, roughness, normal, tangent, tf_thickness, tf_ior, ior, ext},
        mode);
  }
  NodeId ClosureGenSchlick(NodeId weight, NodeId roughness, uint16_t mode,
                           NodeId normal, NodeId tangent, NodeId tf_thickness,
                           NodeId tf_ior, NodeId color0, NodeId color82,
                           NodeId color90, NodeId exponent) {
    return Emit(Op::ClosureGenSchlick,
                {weight, roughness, normal, tangent, tf_thickness, tf_ior,
                 color0, color82, color90, exponent, kInvalidNode},
                mode);
  }
  NodeId ClosureChiangHair(NodeId tint_r, NodeId tint_tt, NodeId tint_trt,
                           NodeId rough_r, NodeId rough_tt, NodeId rough_trt,
                           NodeId ior, NodeId absorption, NodeId cuticle_angle,
                           NodeId normal, NodeId curve_dir) {
    return Emit(Op::ClosureChiangHair,
                {tint_r, tint_tt, tint_trt, rough_r, rough_tt, rough_trt, ior,
                 absorption, cuticle_angle, normal, curve_dir});
  }
  NodeId ClosureLayer(NodeId top, NodeId base) {
    return Emit(Op::ClosureLayer, {top, base});
  }
  NodeId ClosureMix(NodeId fg, NodeId bg, NodeId weight) {
    return Emit(Op::ClosureMix, {fg, bg, weight});
  }
  NodeId ClosureAdd(NodeId in1, NodeId in2) {
    return Emit(Op::ClosureAdd, {in1, in2});
  }
  NodeId ClosureMultiply(NodeId in1, NodeId factor) {
    return Emit(Op::ClosureMultiply, {in1, factor});
  }

 private:
  IrBuilder(std::vector<Node>& nodes, std::vector<NodeId>& extra_args,
            std::vector<double>& consts, std::vector<double>& params);

  NodeId EmitClosure(Op op, absl::Span<const NodeId> in_args, uint16_t imm,
                     uint8_t flags);
  uint8_t ComputeVarying(const Node& n) const;
  uint8_t ComputeNodeFlags(const Node& n) const;
  std::optional<AffineForm> TryDecomposeAffine(Op op,
                                               absl::Span<const NodeId> in,
                                               uint8_t out_ch);
  NodeId EmitAffine(AffineForm af, uint8_t ch);
  uint8_t DeduceChannels(Op op, absl::Span<const NodeId> args,
                         uint16_t imm) const;

  std::vector<Node>& nodes_;
  std::vector<NodeId>& extra_args_;
  std::vector<double>& consts_;
  std::vector<double>& params_;
  std::vector<uint8_t> varying_;
  absl::flat_hash_map<uint64_t, uint16_t> const_map_;
  absl::flat_hash_map<LvnKey, NodeId> lvn_;
};

}  // namespace mitsuba::mtlx
