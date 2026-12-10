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

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include <absl/types/span.h>

namespace mitsuba::mtlx {

using NodeId = uint16_t;
inline constexpr NodeId kInvalidNode = std::numeric_limits<NodeId>::max();
inline constexpr uint16_t kMaxImm = std::numeric_limits<uint16_t>::max();
inline constexpr uint32_t kNoUniformScalar =
    std::numeric_limits<uint32_t>::max();

// Matches MaterialX's `M_FLOAT_EPS`.
inline constexpr double kFloatEps = 1e-8;

// `Node::imm` flag for `Op::NormalMap`: takes 2 operands `(in, scale)` and
// evaluates against the shading frame's default world basis.
inline constexpr uint16_t kNormalMapDefaultFrame = 1;

// Bit flags in `Node::imm` for `CellNoise`, `Noise`, `Worley`, `Fractal`, and
// `Flake`. For `Worley`, `kWorleyDistanceOnly` specializes constant distance
// mode (`style != 1`) to 2 operands `(coord, jitter)`. For `Fractal`, bits from
// `kFractalOctavesShift` hold the constant octave count, or
// `kFractalDynamicOctaves` when octaves are passed as the last operand.
inline constexpr uint16_t kNoise3D = 1, kNoiseVec3 = 2;
inline constexpr uint16_t kWorleyDistanceOnly = 4;
inline constexpr int kMaxFractalOctaves = 16;
inline constexpr int kFractalOctavesShift = 2;
inline constexpr uint16_t kFractalDynamicOctaves = kMaxFractalOctaves + 1;

constexpr uint16_t PackNoiseImm(bool is_3d, bool is_vec3,
                                uint16_t octaves = 0) {
  return static_cast<uint16_t>((is_3d ? kNoise3D : 0) |
                               (is_vec3 ? kNoiseVec3 : 0) |
                               (octaves << kFractalOctavesShift));
}
constexpr bool NoiseIs3D(uint16_t imm) { return (imm & kNoise3D) != 0; }
constexpr bool NoiseIsVec3(uint16_t imm) { return (imm & kNoiseVec3) != 0; }
constexpr bool WorleyDistanceOnly(uint16_t imm) {
  return (imm & kWorleyDistanceOnly) != 0;
}
constexpr uint16_t FractalOctaves(uint16_t imm) {
  return static_cast<uint16_t>(imm >> kFractalOctavesShift);
}

// Microfacet closure `Node::imm` scatter mode values (`kScatterModeMask`) and
// flags. `kScatterPairedRefl` is used internally by `SimplifyClosures` to keep
// paired reflection-only dielectrics one-sided and cleared before exiting.
inline constexpr uint16_t kScatterR = 0, kScatterT = 1, kScatterRT = 2;
inline constexpr uint16_t kScatterModeMask = 3, kScatterThinWalled = 4,
                          kScatterTwoSided = 8, kScatterRetroreflective = 16,
                          kScatterPairedRefl = 32;

inline constexpr uint16_t kSheenContyKulla = 0, kSheenZeltner = 1;

// Per-node flags stored in `Node::flags`:
// - Low 2 bits: read channel count (1 or 3) for `SampleInput`,
//   `SampleInputUV`, and `Attr` (part of the LVN key).
// - High bits: proven value and closure properties.
enum NodeFlag : uint8_t {
  kNodeReadChannelsMask = 0x3,
  // Value is guaranteed in `[0, 1]` on all active channels.
  kNodeClipped01 = 1 << 2,
  // 3-channel vector is guaranteed finite unit length.
  kNodeUnitNormal = 1 << 3,
  // Closure layer throughput is identically 0.
  kNodeClosureOpaque = 1 << 4,
  // Closure throughput contributes to a `ClosureLayer` top above a scattering
  // base (set by `SimplifyClosures`).
  kNodeClosureNeedsTp = 1 << 5,
};

enum class OpKind : uint8_t { Symbolic, Value, Closure };
enum class ImmKind : uint8_t {
  None,
  Const,
  Param,
  Image,
  Input,
  Attr,
  Region,
  Literal
};

enum class ProgramStage : uint8_t {
  Unresolved,  // May contain `Op::Image`; unscheduled.
  Resolved,    // Zero `Op::Image`; closures may be raw or simplified.
  Scheduled,   // Legalized, pruned, and partitioned into 4 bands + regions.
};

enum class Op : uint8_t {
  // Symbolic (compile-time only; eliminated by `ResolveImages`).
  Image,

  // Runtime leaves and inputs.
  Const,
  Param,
  SampleInput,
  SampleInputUV,
  Attr,

  // Spatially varying geometric intrinsics and normal perturbation.
  GeomUV,
  GeomPosWorld,
  GeomNormalWorld,
  GeomTangentWorld,
  GeomBitangentWorld,
  GeomIncidentDir,
  NormalMap,
  HeightToNormal,

  // 1-ary pure element-wise ops.
  Neg,
  Abs,
  Sin,
  Cos,
  Tan,
  Exp,
  Round,
  Floor,
  Ceil,
  Sqrt,
  Log,
  Asin,
  Acos,
  Fract,

  // 2-ary commutative pure element-wise ops.
  Add,
  Mul,
  Eq,
  Min,
  Max,

  // 2-ary non-commutative pure element-wise ops.
  Sub,
  Div,
  Lt,
  Le,
  Pow,
  Atan2,

  // 3-ary pure element-wise ops.
  Select,
  Mix,
  Clip,
  Fma,

  // Non-element-wise pure vector & color ops.
  Chan,
  MakeVec,
  Dot,
  Normalize,
  Cross,
  Rotate2D,
  Rotate3D,
  RgbToHsv,
  HsvToRgb,
  Blackbody,

  // Variant-dependent spectral conversion (`imm = 0` bounded [0,1], `1`
  // unbounded).
  ToSpectrum,

  // Procedural noise ops (see `PackNoiseImm`).
  CellNoise,
  Noise,
  Worley,
  Fractal,
  Flake,

  // BSDF closure ops (executed by `MtlxBsdf` over
  // `[surface_end..nodes.size())`).
  ClosureNull,
  ClosureOpaqueBlocker,
  ClosureDiffuse,
  ClosureBurley,
  ClosureSheen,
  ClosureTranslucent,
  ClosureDielectric,
  ClosureConductor,
  ClosureGenSchlick,
  ClosureChiangHair,
  ClosureLayer,
  ClosureMix,
  ClosureAdd,
  ClosureMultiply,
};

struct OpInfo {
  const char* name;
  OpKind kind;
  ImmKind imm_kind;
  uint8_t elementwise_arity;
  bool is_pure;
  bool is_varying;
  bool is_commutative;
};

inline constexpr OpInfo kOpInfo[] = {
    // Symbolic
    {"image", OpKind::Symbolic, ImmKind::Image, 0, false, true, false},

    // Leaves & inputs
    {"const", OpKind::Value, ImmKind::Const, 0, false, false, false},
    {"param", OpKind::Value, ImmKind::Param, 0, false, false, false},
    {"sample", OpKind::Value, ImmKind::Input, 0, false, true, false},
    {"sample_uv", OpKind::Value, ImmKind::Input, 0, false, true, false},
    {"attr", OpKind::Value, ImmKind::Attr, 0, false, true, false},

    // Geometric & normal ops
    {"uv", OpKind::Value, ImmKind::None, 0, false, true, false},
    {"pos_w", OpKind::Value, ImmKind::None, 0, false, true, false},
    {"n_w", OpKind::Value, ImmKind::None, 0, false, true, false},
    {"t_w", OpKind::Value, ImmKind::None, 0, false, true, false},
    {"b_w", OpKind::Value, ImmKind::None, 0, false, true, false},
    {"wi_w", OpKind::Value, ImmKind::None, 0, false, true, false},
    {"normalmap", OpKind::Value, ImmKind::Literal, 0, false, true, false},
    {"h2n", OpKind::Value, ImmKind::Region, 0, false, true, false},

    // 1-ary pure element-wise
    {"neg", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"abs", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"sin", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"cos", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"tan", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"exp", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"round", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"floor", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"ceil", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"sqrt", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"log", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"asin", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"acos", OpKind::Value, ImmKind::None, 1, true, false, false},
    {"fract", OpKind::Value, ImmKind::None, 1, true, false, false},

    // 2-ary commutative pure element-wise
    {"add", OpKind::Value, ImmKind::None, 2, true, false, true},
    {"mul", OpKind::Value, ImmKind::None, 2, true, false, true},
    {"eq", OpKind::Value, ImmKind::None, 2, true, false, true},
    {"min", OpKind::Value, ImmKind::None, 2, true, false, true},
    {"max", OpKind::Value, ImmKind::None, 2, true, false, true},

    // 2-ary non-commutative pure element-wise
    {"sub", OpKind::Value, ImmKind::None, 2, true, false, false},
    {"div", OpKind::Value, ImmKind::None, 2, true, false, false},
    {"lt", OpKind::Value, ImmKind::None, 2, true, false, false},
    {"le", OpKind::Value, ImmKind::None, 2, true, false, false},
    {"pow", OpKind::Value, ImmKind::None, 2, true, false, false},
    {"atan2", OpKind::Value, ImmKind::None, 2, true, false, false},

    // 3-ary pure element-wise
    {"select", OpKind::Value, ImmKind::None, 3, true, false, false},
    {"mix", OpKind::Value, ImmKind::None, 3, true, false, false},
    {"clip", OpKind::Value, ImmKind::None, 3, true, false, false},
    {"fma", OpKind::Value, ImmKind::None, 3, true, false, false},

    // Vector & color pure ops
    {"chan", OpKind::Value, ImmKind::Literal, 0, true, false, false},
    {"vec", OpKind::Value, ImmKind::None, 0, true, false, false},
    {"dot", OpKind::Value, ImmKind::Literal, 0, true, false, true},
    {"normalize", OpKind::Value, ImmKind::Literal, 0, true, false, false},
    {"cross", OpKind::Value, ImmKind::None, 0, true, false, false},
    {"rot2d", OpKind::Value, ImmKind::None, 0, true, false, false},
    {"rot3d", OpKind::Value, ImmKind::None, 0, true, false, false},
    {"rgb2hsv", OpKind::Value, ImmKind::None, 0, true, false, false},
    {"hsv2rgb", OpKind::Value, ImmKind::None, 0, true, false, false},
    {"blackbody", OpKind::Value, ImmKind::None, 0, true, false, false},

    // Spectral conversion
    {"to_spec", OpKind::Value, ImmKind::Literal, 0, false, false, false},

    // Procedural noise
    {"cellnoise", OpKind::Value, ImmKind::Literal, 0, false, false, false},
    {"noise", OpKind::Value, ImmKind::Literal, 0, false, false, false},
    {"worley", OpKind::Value, ImmKind::Literal, 0, false, false, false},
    {"fractal", OpKind::Value, ImmKind::Literal, 0, false, false, false},
    {"flake", OpKind::Value, ImmKind::Literal, 0, false, false, false},

    // Closures
    {"null", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"opaque_blocker", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"diffuse", OpKind::Closure, ImmKind::Literal, 0, false, false, false},
    {"burley", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"sheen", OpKind::Closure, ImmKind::Literal, 0, false, false, false},
    {"translucent", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"dielectric", OpKind::Closure, ImmKind::Literal, 0, false, false, false},
    {"conductor", OpKind::Closure, ImmKind::Literal, 0, false, false, false},
    {"gen_schlick", OpKind::Closure, ImmKind::Literal, 0, false, false, false},
    {"chiang_hair", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"layer", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"closure_mix", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"closure_add", OpKind::Closure, ImmKind::None, 0, false, false, false},
    {"closure_mul", OpKind::Closure, ImmKind::None, 0, false, false, false},
};
static_assert(std::size(kOpInfo) ==
              static_cast<size_t>(Op::ClosureMultiply) + 1);

constexpr const OpInfo& GetOpInfo(Op op) {
  return kOpInfo[static_cast<size_t>(op)];
}
constexpr int ElementwiseArity(Op op) {
  return GetOpInfo(op).elementwise_arity;
}
constexpr bool IsPureOp(Op op) { return GetOpInfo(op).is_pure; }
constexpr bool IsSpatiallyVaryingOp(Op op) { return GetOpInfo(op).is_varying; }
constexpr bool IsCommutativeOp(Op op) { return GetOpInfo(op).is_commutative; }
constexpr bool IsClosureOp(Op op) {
  return GetOpInfo(op).kind == OpKind::Closure;
}
constexpr bool IsDiffuseClosure(Op op) {
  return op >= Op::ClosureDiffuse && op <= Op::ClosureTranslucent;
}
constexpr bool IsMicrofacetClosure(Op op) {
  return op >= Op::ClosureDielectric && op <= Op::ClosureGenSchlick;
}
constexpr bool IsLeafClosure(Op op) {
  return op >= Op::ClosureDiffuse && op <= Op::ClosureChiangHair;
}
constexpr bool IsCombinatorClosure(Op op) {
  return op >= Op::ClosureLayer && op <= Op::ClosureMultiply;
}

// Named operand indices for BSDF closure ops.
namespace DiffuseArg {
enum : size_t { kWeight = 0, kColor, kRoughness, kNormal, kCount };
}  // namespace DiffuseArg

namespace MicrofacetArg {
enum : size_t {
  kWeight = 0,
  kRoughness,
  kNormal,
  kTangent,
  kTfThickness,
  kTfIor,
  kBaseCount
};
}  // namespace MicrofacetArg

namespace DielectricArg {
enum : size_t {
  kReflTint = MicrofacetArg::kBaseCount,
  kIor,
  kTransTint,
  kCount
};
}  // namespace DielectricArg

namespace ConductorArg {
enum : size_t { kIor = MicrofacetArg::kBaseCount, kExt, kCount };
}  // namespace ConductorArg

namespace GenSchlickArg {
enum : size_t {
  kColor0 = MicrofacetArg::kBaseCount,
  kColor82,
  kColor90,
  kExponent,
  kIor,
  kCount
};
}  // namespace GenSchlickArg

namespace HairArg {
enum : size_t {
  kTintR = 0,
  kTintTt,
  kTintTrt,
  kRoughR,
  kRoughTt,
  kRoughTrt,
  kIor,
  kAbsorption,
  kCuticleAngle,
  kNormal,
  kCurveDir,
  kCount
};
}  // namespace HairArg

namespace CombArg {
enum : size_t { kFirst = 0, kSecond = 1, kFactor = 1, kWeight = 2 };
}  // namespace CombArg

// Flat SSA IR node stored in `Program::nodes`.
//
// Operands are stored inline in `args[0..arity-1]` when `arity <= 3`, or as a
// slice `extra_args[args[0] .. args[0] + arity)` when `arity > 3`.
struct Node {
  Op op = Op::Const;
  // Output active channel count (1..4 for value/symbolic ops, 0 for closures).
  uint8_t channels = 1;
  uint8_t arity = 0;
  // Bitmask of `NodeFlag` values.
  uint8_t flags = 0;
  uint16_t imm = 0;
  NodeId args[3] = {};
};
static_assert(sizeof(Node) == 12);
static_assert(std::has_unique_object_representations_v<Node>);

inline absl::Span<const NodeId> NodeArgs(const Node& n,
                                         absl::Span<const NodeId> extra_args) {
  return n.arity <= 3 ? absl::MakeConstSpan(n.args, n.arity)
                      : extra_args.subspan(n.args[0], n.arity);
}

inline Node PackNode(std::vector<NodeId>& extra_args, Op op, uint8_t ch,
                     uint8_t flags, uint16_t imm,
                     absl::Span<const NodeId> args) {
  Node n{op, ch, static_cast<uint8_t>(args.size()), flags, imm, {}};
  if (args.size() <= 3) {
    for (size_t i = 0; i < args.size(); ++i) n.args[i] = args[i];
  } else {
    if (extra_args.size() + args.size() > kMaxImm) {
      throw std::runtime_error("materialx: too many SSA operands");
    }
    n.args[0] = static_cast<uint16_t>(extra_args.size());
    extra_args.insert(extra_args.end(), args.begin(), args.end());
  }
  return n;
}

template <typename Fn>
inline void ForEachValidArg(const Node& n, absl::Span<const NodeId> extra_args,
                            Fn&& fn) {
  for (NodeId a : NodeArgs(n, extra_args)) {
    if (a != kInvalidNode) fn(a);
  }
}

constexpr bool LeafHasLayerThroughput(Op op, uint16_t imm) {
  return op == Op::ClosureSheen ||
         ((op == Op::ClosureDielectric || op == Op::ClosureGenSchlick) &&
          (imm & kScatterModeMask) == kScatterR);
}

inline bool LeafHasLayerThroughput(const Node& n) {
  return LeafHasLayerThroughput(n.op, n.imm);
}

inline NodeId LeafWeightId(const Node& n, absl::Span<const NodeId> extra_args) {
  static_assert(DiffuseArg::kWeight == 0 && MicrofacetArg::kWeight == 0);
  if (IsDiffuseClosure(n.op) || IsMicrofacetClosure(n.op)) {
    return NodeArgs(n, extra_args)[0];
  }
  return kInvalidNode;
}

// Self-contained SSA slice evaluated at perturbed surface interactions by
// `Op::HeightToNormal`.
// - Before scheduling (`prog.uniform_end == 0`): region-local `NodeId`s are
//   `0 .. nodes.size() - 1`.
// - After scheduling: operands `< prog.uniform_end` reference hoisted uniform
//   values in `prog.nodes`, and `>= prog.uniform_end` reference
//   `nodes[id - prog.uniform_end]`.
struct Region {
  std::vector<Node> nodes;
  std::vector<NodeId> extra_args;
  NodeId height_root = kInvalidNode;
  NodeId tc_root = kInvalidNode;
};

// Unified flat SSA program for MaterialX textures (`MtlxExprTexture`) and
// BSDFs (`MtlxBsdf`). See `hdmitsuba/materialx/ir_spec.md`.
//
// After `PruneAndSchedule`, `nodes` is laid out as:
//   [0 .. uniform_end)          : spatially-invariant values (main + regions)
//   [uniform_end .. opacity_end): varying values for early cutout opacity
//   [opacity_end .. surface_end): remaining varying values (surface / expr)
//   [surface_end .. nodes.size()): BSDF closure DAG in topological post-order
struct Program {
  std::vector<Node> nodes;
  std::vector<NodeId> extra_args;
  std::vector<Region> regions;
  std::vector<double> consts = {0.0, 1.0};
  std::vector<double> params;
  std::vector<std::string> attr_names;

  // For each `id < uniform_end`, the offset into
  // `Evaluator::uniform_scalars_` if `id` is hoisted, or
  // `kNoUniformScalar` otherwise.
  std::vector<uint32_t> uniform_offsets;
  uint32_t uniform_scalar_count = 0;

  uint32_t uniform_end = 0;
  uint32_t opacity_end = 0;
  uint32_t surface_end = 0;

  // Program roots (`kInvalidNode` when absent).
  NodeId result_root = kInvalidNode;
  NodeId bsdf_root = kInvalidNode;
  NodeId opacity_root = kInvalidNode;
  bool thin_walled = false;

  bool HasBsdf() const { return bsdf_root != kInvalidNode; }
  bool IsZero(NodeId id) const {
    return nodes[id].op == Op::Const && nodes[id].imm == 0;
  }
  bool IsOne(NodeId id) const {
    return nodes[id].op == Op::Const && nodes[id].imm == 1;
  }
  bool IsScalar(NodeId id) const { return nodes[id].channels == 1; }
  bool IsClipped01(NodeId id) const {
    return (nodes[id].flags & kNodeClipped01) != 0;
  }
  bool IsUnitNormal(NodeId id) const {
    return (nodes[id].flags & kNodeUnitNormal) != 0;
  }
  bool IsClosureOpaque(NodeId id) const {
    return (nodes[id].flags & kNodeClosureOpaque) != 0;
  }
  bool ResultScalar() const { return IsScalar(result_root); }
  absl::Span<const NodeId> Args(const Node& n) const {
    return NodeArgs(n, extra_args);
  }
  absl::Span<const NodeId> Args(NodeId id) const {
    return NodeArgs(nodes[id], extra_args);
  }
};

}  // namespace mitsuba::mtlx
