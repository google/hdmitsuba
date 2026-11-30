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

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <drjit-core/jit.h>
#include <gmock/gmock.h>
#include <gtest/gtest.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/fresolver.h>
#include <mitsuba/core/logger.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/thread.h>
#include <mitsuba/core/util.h>
#include <mitsuba/render/interaction.h>
#include <mitsuba/render/srgb.h>
#include <mitsuba/render/texture.h>
#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/material.h"
#include "hdmitsuba/materialx/compiler.h"
#include "hdmitsuba/materialx/evaluator.h"
#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/optimizer.h"
#include "hdmitsuba/materialx/program.h"
#include "hdmitsuba/texture_cache.h"

namespace mitsuba::mtlx {
namespace {

using ::testing::HasSubstr;

NodeId Tex3(IrBuilder& b, uint16_t idx) {
  return b.Emit(Op::SampleInput, {}, idx, 3, 3);
}

NodeId Diffuse(IrBuilder& b, NodeId col, NodeId w = kInvalidNode,
               NodeId normal = kInvalidNode) {
  return b.ClosureDiffuse(w == kInvalidNode ? b.One() : w, col, b.Zero(), 0,
                          normal);
}

NodeId Sheen(IrBuilder& b, NodeId col) {
  return b.ClosureSheen(b.One(), col, b.Const(0.5), kSheenContyKulla,
                        kInvalidNode);
}

NodeId Dielectric(IrBuilder& b, uint16_t mode, NodeId ior, NodeId rough,
                  NodeId tint = kInvalidNode, NodeId tf_thick = kInvalidNode,
                  NodeId tf_ior = kInvalidNode) {
  return b.ClosureDielectric(b.One(), rough, mode, kInvalidNode, kInvalidNode,
                             tf_thick, tf_ior,
                             tint == kInvalidNode ? b.One() : tint, ior);
}

uint32_t NumClosures(const Program& p) {
  return static_cast<uint32_t>(p.nodes.size()) - p.surface_end;
}

TEST(MaterialXOptimizerTest, VerifyProgramCatchesInvariantViolations) {
  auto make_val = [] {
    Program p;
    IrBuilder b(p);
    p.result_root = b.Const(0.5);
    return p;
  };
  {
    auto p = make_val();
    p.consts[0] = 2.0;
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  {
    auto p = make_val();
    p.nodes[0].channels = 0;
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  {
    auto p = make_val();
    // Self-referential operand violates topological order `a < i`.
    p.nodes.push_back(
        {Op::Neg, 1, 1, 0, 0, {static_cast<NodeId>(p.nodes.size())}});
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    p.result_root = b.Emit(Op::Image, {b.Zero()}, 0, 3);
    EXPECT_NO_THROW(VerifyProgram(p, ProgramStage::Unresolved));
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    p.result_root = b.Emit(Op::GeomUV, {}, 0, 2);
    p.uniform_end = p.opacity_end = p.surface_end =
        static_cast<uint32_t>(p.nodes.size());
    p.uniform_offsets.assign(p.uniform_end, kNoUniformScalar);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Scheduled), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    NodeId uv = b.Emit(Op::GeomUV, {}, 0, 2);
    p.result_root = uv;
    Region reg;
    reg.nodes.push_back({Op::Neg, 2, 1, 0, 0, {uv}});
    reg.height_root = 0;
    p.regions.push_back(std::move(reg));
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  // Closure operand kind and schedule bounds checks.
  {
    Program p;
    IrBuilder b(p);
    p.bsdf_root = Diffuse(b, b.One());
    p = OptimizeProgram(std::move(p)).prog;
    p.opacity_root = static_cast<NodeId>(p.opacity_end);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Scheduled), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    p.bsdf_root = b.Const(0.5);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    NodeId c = b.Const(0.5);
    p.nodes.push_back({Op::ClosureAdd, 0, 2, 0, 0, {c, c}});
    p.bsdf_root = static_cast<NodeId>(p.nodes.size() - 1);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  // Malformed closure arity and missing required combinator child throw
  // cleanly rather than indexing OOB.
  {
    Program p;
    p.nodes.push_back({Op::ClosureDiffuse, 0, 0, 0, 0, {}});
    p.bsdf_root = 0;
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    NodeId d = Diffuse(b, b.One());
    p.nodes.push_back({Op::ClosureLayer, 0, 2, 0, 0, {kInvalidNode, d}});
    p.bsdf_root = static_cast<NodeId>(p.nodes.size() - 1);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  // `Op::ToSpectrum` is forbidden inside a `Region`.
  {
    Program p;
    IrBuilder b(p);
    p.result_root = b.Emit(Op::HeightToNormal, {b.One()}, 0);
    Region reg;
    IrBuilder rb(reg, p);
    reg.height_root = rb.ToSpectrum(rb.ConstRgb(0.2, 0.4, 0.6));
    p.regions.push_back(std::move(reg));
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Resolved), std::logic_error);
  }
  // Scheduled closure invariants: `ToSpectrum`, `kNodeClosureNeedsTp`,
  // `kScatterPairedRefl` cleared, and clipped `opacity_root`.
  {
    Program p;
    IrBuilder b(p);
    p.bsdf_root = Diffuse(b, b.ConstRgb(0.8, 0.2, 0.1));
    p = OptimizeProgram(std::move(p)).prog;
    NodeId spec = p.Args(p.bsdf_root)[DiffuseArg::kColor];
    p.extra_args[p.nodes[p.bsdf_root].args[0] + DiffuseArg::kColor] =
        p.nodes[spec].args[0];
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Scheduled), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    p.bsdf_root = b.ClosureLayer(Sheen(b, b.One()), Diffuse(b, b.One()));
    p = OptimizeProgram(std::move(p)).prog;
    p.nodes[p.Args(p.bsdf_root)[0]].flags &=
        static_cast<uint8_t>(~kNodeClosureNeedsTp);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Scheduled), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    p.bsdf_root = Dielectric(b, kScatterR, b.Const(1.5), b.Const(0.2));
    p = OptimizeProgram(std::move(p)).prog;
    p.nodes[p.bsdf_root].imm |= kScatterPairedRefl;
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Scheduled), std::logic_error);
  }
  {
    Program p;
    IrBuilder b(p);
    p.opacity_root = b.Param(0.5);
    p.bsdf_root = Diffuse(b, b.One());
    p = OptimizeProgram(std::move(p)).prog;
    p.nodes[p.opacity_root].flags &= static_cast<uint8_t>(~kNodeClipped01);
    EXPECT_THROW(VerifyProgram(p, ProgramStage::Scheduled), std::logic_error);
  }
}

TEST(MaterialXOptimizerTest, IrBuilderLvnCanonicalizationAndConstFold) {
  Program p;
  IrBuilder b(p);
  NodeId p0 = b.Param(2.0), p1 = b.Param(3.0);
  EXPECT_EQ(b.Add(p0, p1), b.Add(p1, p0));
  EXPECT_EQ(b.Mul(p0, p1), b.Mul(p1, p0));
  EXPECT_EQ(b.Fma(p0, p1, b.Const(5.0)), b.Fma(p1, p0, b.Const(5.0)));

  EXPECT_EQ(
      b.ConstScalar(b.Add(b.Mul(b.Const(3.0), b.Const(4.0)), b.Const(5.0))),
      17.0);
  EXPECT_EQ(b.Sub(p0, p0), b.Zero());
  EXPECT_EQ(b.Add(p0, b.Neg(p1)), b.Sub(p0, p1));
  EXPECT_EQ(b.Chan(p0, 2), p0);
  EXPECT_FALSE(b.IsVarying(p0));
  EXPECT_TRUE(b.IsClipped01(b.Const(0.5)));

  NodeId tex3 = Tex3(b, 0);
  EXPECT_EQ(b.Rgb(b.Chan(tex3, 0), b.Chan(tex3, 1), b.Chan(tex3, 2)), tex3);
  NodeId uv = b.Emit(Op::GeomUV, {}, 0, 2);
  EXPECT_EQ(b.Vec2(b.Chan(uv, 0), b.Chan(uv, 1)), uv);
  NodeId v4 = b.Vec4(tex3, p0);
  EXPECT_EQ(b.Chan(v4, 3), p0);
  EXPECT_EQ(
      b.Vec4(b.Rgb(b.Chan(v4, 0), b.Chan(v4, 1), b.Chan(v4, 2)), b.Chan(v4, 3)),
      v4);

  // Constant flat normal maps fold to the normalized base normal; inverted
  // normals (`z < 0.5`) stay unfolded.
  NodeId n_w = b.Emit(Op::GeomNormalWorld);
  EXPECT_EQ(b.Emit(Op::NormalMap, {b.ConstRgb(0.5, 0.5, 1.0), b.One()},
                   kNormalMapDefaultFrame),
            n_w);
  EXPECT_EQ(b.Emit(Op::NormalMap, {b.Zero(), b.One()}, kNormalMapDefaultFrame),
            n_w);
  EXPECT_NE(b.Emit(Op::NormalMap, {b.ConstRgb(0.5, 0.5, 0.0), b.One()},
                   kNormalMapDefaultFrame),
            n_w);
  NodeId custom_n = b.Emit(Op::Normalize, {tex3}, 3);
  for (NodeId base_n : {custom_n, tex3}) {
    EXPECT_EQ(b.Emit(Op::NormalMap, {b.ConstRgb(0.5, 0.5, 1.0), b.One(), base_n,
                                     b.Emit(Op::GeomTangentWorld),
                                     b.Emit(Op::GeomBitangentWorld)}),
              custom_n);
  }
  NodeId luma = b.ConstRgb(0.2722287, 0.6740818, 0.0536895);
  EXPECT_EQ(b.Emit(Op::Dot, {p0, luma}, 3), p0);
  EXPECT_EQ(b.Emit(Op::Dot, {luma, p0}, 3), p0);
  EXPECT_EQ(b.Emit(Op::Dot, {tex3, custom_n}, 3),
            b.Emit(Op::Dot, {custom_n, tex3}, 3));
  // `HsvToRgb` on a collapsed scalar deduces 3 RGB channels, not 1.
  NodeId hsv_scalar = b.Emit(Op::HsvToRgb, {b.Const(0.5)});
  EXPECT_EQ(b.Channels(hsv_scalar), 3);

  // `kNodeClipped01` and `kNodeUnitNormal` persist through re-emission and
  // `OptimizeProgram`.
  NodeId clipped_mix =
      b.Mix(b.Const(0.8), b.Const(0.2), b.Emit(Op::Fract, {b.Chan(uv, 0)}));
  EXPECT_TRUE(b.IsClipped01(clipped_mix));
  NodeId replayed_fma = b.Emit(b.GetNode(clipped_mix).op, b.Args(clipped_mix),
                               0, 0, b.GetNode(clipped_mix).flags);
  EXPECT_TRUE(b.IsClipped01(replayed_fma));
  NodeId nmap =
      b.Emit(Op::NormalMap, {tex3, b.Param(0.5)}, kNormalMapDefaultFrame);
  EXPECT_TRUE(b.IsUnitNormal(nmap));
  p.result_root = b.Select(clipped_mix, nmap, b.Emit(Op::GeomNormalWorld));
  p = OptimizeProgram(std::move(p)).prog;
  EXPECT_TRUE(p.IsUnitNormal(p.result_root));
}

TEST(MaterialXOptimizerTest, IrBuilderAffineCollapseDivMixAndUniformHoist) {
  Program p;
  IrBuilder b(p);
  NodeId u = b.Chan(b.Emit(Op::GeomUV, {}, 0, 2), 0);
  NodeId p0 = b.Param(2.0), p1 = b.Param(3.0), p2 = b.Param(4.0),
         p3 = b.Param(5.0);
  // Chain: `Mix(p3, p2, Div(u * p0 + p1, p2))` collapses to one varying `Fma`.
  NodeId scaled = b.Div(b.Add(b.Mul(u, p0), p1), p2);
  p.result_root = b.Mix(p3, p2, scaled);

  p = OptimizeProgram(std::move(p)).prog;
  EXPECT_EQ(p.surface_end - p.uniform_end, 3u);
  EXPECT_EQ(p.nodes[p.result_root].op, Op::Fma);
  auto args = p.Args(p.result_root);
  EXPECT_NE(args[0] < p.uniform_end, args[1] < p.uniform_end);
  EXPECT_LT(args[2], p.uniform_end);
}

TEST(MaterialXOptimizerTest, IrBuilderClipPowSelectAndNormalRewrites) {
  Program p;
  IrBuilder b(p);
  NodeId u = b.Chan(b.Emit(Op::GeomUV, {}, 0, 2), 0);
  NodeId clipped =
      b.Emit(Op::Clip, {b.Emit(Op::Fract, {u}), b.Zero(), b.One()});
  NodeId p2 =
      b.Emit(Op::Pow, {b.Emit(Op::Pow, {clipped, b.Const(0.5)}), b.Const(2.0)});
  NodeId sel = b.Select(b.Emit(Op::Lt, {u, p2}), b.Zero(), b.One());
  NodeId n = b.Emit(Op::Normalize, {b.Emit(Op::GeomNormalWorld)}, 3);
  NodeId h2n0 = b.Emit(Op::HeightToNormal, {b.Zero()}, 0);
  p.result_root = b.Add(b.Add(n, sel), h2n0);

  p = OptimizeProgram(std::move(p)).prog;
  for (const Node& node : p.nodes) {
    EXPECT_NE(node.op, Op::Clip);
    EXPECT_NE(node.op, Op::Pow);
    EXPECT_NE(node.op, Op::Select);
    EXPECT_NE(node.op, Op::Normalize);
    EXPECT_NE(node.op, Op::HeightToNormal);
  }
}

TEST(MaterialXOptimizerTest, UniformOnlyProgramAllocatesZeroVaryingSlots) {
  Program p;
  IrBuilder b(p);
  p.result_root = b.Add(b.Mul(b.Param(0.25), b.Param(0.75)), b.Const(0.5));

  p = OptimizeProgram(std::move(p)).prog;
  EXPECT_EQ(p.uniform_end, p.surface_end);
  EXPECT_EQ(p.opacity_end, p.surface_end);
  EXPECT_LT(p.result_root, p.uniform_end);
  EXPECT_EQ(p.uniform_scalar_count, 1u);
}

TEST(MaterialXOptimizerTest, PruneAndScheduleHoistsSharedRegionUniforms) {
  Program p;
  IrBuilder b(p);
  NodeId shared = b.Add(b.Param(2.0), b.Const(1.0));
  p.result_root = b.Emit(Op::HeightToNormal, {shared}, 0);

  Region reg;
  IrBuilder rb(reg, p);
  reg.height_root = rb.Mul(rb.Chan(rb.Emit(Op::GeomUV, {}, 0, 2), 0),
                           rb.Add(rb.ParamRef(0), rb.Const(1.0)));
  ASSERT_TRUE(rb.IsVarying(reg.height_root));
  p.regions.push_back(std::move(reg));

  p = OptimizeProgram(std::move(p)).prog;
  ASSERT_EQ(p.regions.size(), 1u);
  for (const Node& rn : p.regions[0].nodes) {
    EXPECT_NE(rn.op, Op::Param);
    EXPECT_NE(rn.op, Op::Add);
  }
  int adds = 0;
  for (const Node& n : p.nodes) adds += (n.op == Op::Add);
  EXPECT_EQ(adds, 1);

  // `ComputeLiveMask` on a scheduled program must transitively mark operands
  // of hoisted uniform nodes used only by a region.
  Program reg_only;
  IrBuilder b2(reg_only);
  reg_only.result_root = b2.Emit(Op::HeightToNormal, {b2.One()}, 0);
  Region r2;
  IrBuilder rb2(r2, reg_only);
  r2.height_root = rb2.Mul(rb2.Chan(rb2.GeomUV(), 0),
                           rb2.Add(rb2.Param(2.0), rb2.Const(3.0)));
  reg_only.regions.push_back(std::move(r2));
  reg_only = OptimizeProgram(std::move(reg_only)).prog;
  auto [live_main, live_regions] = ComputeLiveMask(reg_only);
  for (uint32_t i = 0; i < reg_only.uniform_end; ++i) {
    if (reg_only.nodes[i].op == Op::Param) EXPECT_EQ(live_main[i], 1u);
  }
}

TEST(MaterialXOptimizerTest, OpacityPrefixSeparatesOpacityFromSurface) {
  Program p;
  IrBuilder b(p);
  p.opacity_root = b.Emit(Op::SampleInput, {}, 0, 1, 1);
  p.bsdf_root = Diffuse(b, Tex3(b, 1));

  OptimizeResult res = OptimizeProgram(std::move(p));
  p = std::move(res.prog);
  EXPECT_EQ(res.live_inputs, (std::vector<uint16_t>{0, 1}));
  EXPECT_GE(p.opacity_root, p.uniform_end);
  EXPECT_LT(p.opacity_root, p.opacity_end);
  NodeId col = p.Args(p.bsdf_root)[DiffuseArg::kColor];
  EXPECT_GE(col, p.opacity_end);
  EXPECT_LT(col, p.surface_end);
}

TEST(MaterialXOptimizerTest,
     SimplifyClosuresPrunesOccludedBaseAndDeadResources) {
  Program p;
  p.attr_names = {"dead_attr", "live_attr"};
  IrBuilder b(p);
  NodeId dead_a = b.Emit(Op::Attr, {b.Param(0.1)}, 0, 3, 3);
  NodeId live_a = b.Emit(Op::Attr, {b.Param(0.9)}, 1, 3, 3);
  NodeId top_col = b.Add(Tex3(b, 1), live_a);
  NodeId base_col = b.Add(Tex3(b, 0), dead_a);
  // Zero-scale NormalMap folds to GeomNormalWorld in `IrBuilder::Emit`, which
  // `ClosureDiffuse` clears to `kInvalidNode`.
  NodeId trivial_n =
      b.Emit(Op::NormalMap, {b.ConstRgb(0.6, 0.5, 1.0), b.Zero()},
             kNormalMapDefaultFrame);
  NodeId top = Diffuse(b, top_col, b.One(), trivial_n);
  NodeId base = Diffuse(b, base_col);
  p.bsdf_root = b.ClosureLayer(top, base);

  OptimizeResult res = OptimizeProgram(std::move(p));
  p = std::move(res.prog);
  ASSERT_EQ(NumClosures(p), 1u);
  EXPECT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureDiffuse);
  EXPECT_EQ(p.Args(p.bsdf_root)[DiffuseArg::kNormal], kInvalidNode);
  EXPECT_EQ(res.live_inputs, (std::vector<uint16_t>{1}));
  EXPECT_EQ(res.live_attrs, (std::vector<uint16_t>{1}));
  EXPECT_EQ(res.param_remap, (std::vector<uint16_t>{kMaxImm, 0}));
  ASSERT_EQ(p.params.size(), 1u);
  EXPECT_DOUBLE_EQ(p.params[0], 0.9);
  EXPECT_EQ(p.attr_names, (std::vector<std::string>{"live_attr"}));
}

TEST(MaterialXOptimizerTest,
     SimplifyClosuresZeroMultiplySoundnessUnderNeedsTp) {
  // Opaque `Multiply(Diffuse, 0)` inside a non-opaque `Mix` over `Diffuse`
  // lowers to `OpaqueBlocker` under `needs_tp` and prunes its dead texture.
  {
    Program p;
    IrBuilder b(p);
    NodeId m0 = b.ClosureMultiply(Diffuse(b, Tex3(b, 0)), b.Zero());
    NodeId mx = b.ClosureMix(m0, Sheen(b, Tex3(b, 1)), b.Param(0.5));
    p.bsdf_root = b.ClosureLayer(mx, Diffuse(b, Tex3(b, 2)));
    OptimizeResult res = OptimizeProgram(std::move(p));
    p = std::move(res.prog);
    NodeId top_mix = p.Args(p.bsdf_root)[0];
    EXPECT_EQ(p.nodes[p.Args(top_mix)[0]].op, Op::ClosureOpaqueBlocker);
    EXPECT_EQ(res.live_inputs, (std::vector<uint16_t>{1, 2}));
  }
  // Nested `Layer` base with partial throughput (`Multiply(Sheen, 0)` or
  // `Mix(OpaqueBlocker, Null)`) must be preserved when `needs_tp` is true.
  {
    Program p;
    IrBuilder b(p);
    NodeId inner_base = b.ClosureMultiply(Sheen(b, Tex3(b, 0)), b.Zero());
    NodeId inner = b.ClosureLayer(Sheen(b, Tex3(b, 1)), inner_base);
    p.bsdf_root = b.ClosureLayer(inner, Diffuse(b, Tex3(b, 2)));
    OptimizeResult res = OptimizeProgram(std::move(p));
    p = std::move(res.prog);
    EXPECT_EQ(p.nodes[p.Args(p.bsdf_root)[0]].op, Op::ClosureLayer);
    EXPECT_EQ(res.live_inputs, (std::vector<uint16_t>{0, 1, 2}));
  }
  // Transmissive `Multiply(Sheen, 0)` under `Layer` preserves partial `tp`.
  {
    Program p;
    IrBuilder b(p);
    NodeId sh = Sheen(b, Tex3(b, 0));
    NodeId m0 = b.ClosureMultiply(sh, b.Zero());
    NodeId d1 = Diffuse(b, Tex3(b, 1));
    p.bsdf_root = b.ClosureLayer(m0, d1);
    OptimizeResult res = OptimizeProgram(std::move(p));
    p = std::move(res.prog);
    ASSERT_EQ(NumClosures(p), 4u);
    auto la = p.Args(p.bsdf_root);
    NodeId mul_id = la[0], diff_id = la[1];
    NodeId sheen_id = p.Args(mul_id)[0];
    EXPECT_EQ(p.nodes[mul_id].op, Op::ClosureMultiply);
    EXPECT_NE(p.nodes[sheen_id].flags & kNodeClosureNeedsTp, 0u);
    EXPECT_NE(p.nodes[mul_id].flags & kNodeClosureNeedsTp, 0u);
    EXPECT_EQ(p.nodes[diff_id].flags & kNodeClosureNeedsTp, 0u);
    EXPECT_EQ(res.live_inputs, (std::vector<uint16_t>{0, 1}));
  }
  // Root `Multiply(Sheen, 0)` (`!needs_tp`) folds to `Null`.
  {
    Program p;
    IrBuilder b(p);
    NodeId sh = Sheen(b, Tex3(b, 0));
    p.bsdf_root = b.ClosureMultiply(sh, b.Zero());
    OptimizeResult res = OptimizeProgram(std::move(p));
    p = std::move(res.prog);
    ASSERT_EQ(NumClosures(p), 1u);
    EXPECT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureNull);
    EXPECT_TRUE(res.live_inputs.empty());
  }
}

TEST(MaterialXOptimizerTest, SimplifyClosuresAddOpaqueBlockerSoundness) {
  // At root, opaque `Add(Sheen, OpaqueBlocker)` occludes base and drops
  // blocker.
  {
    Program p;
    IrBuilder b(p);
    NodeId sh = Sheen(b, Tex3(b, 0));
    NodeId blk = b.ClosureOpaqueBlocker();
    NodeId add = b.ClosureAdd(sh, blk);
    NodeId d = Diffuse(b, Tex3(b, 1));
    p.bsdf_root = b.ClosureLayer(add, d);
    OptimizeResult res = OptimizeProgram(std::move(p));
    p = std::move(res.prog);
    ASSERT_EQ(NumClosures(p), 1u);
    EXPECT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureSheen);
    EXPECT_EQ(res.live_inputs, (std::vector<uint16_t>{0}));
  }
  // Inside non-opaque `Mix` over `Diffuse`, `Add` must retain `OpaqueBlocker`.
  {
    Program p;
    IrBuilder b(p);
    NodeId sh = Sheen(b, b.One());
    NodeId blk = b.ClosureOpaqueBlocker();
    NodeId add = b.ClosureAdd(sh, blk);
    NodeId mx = b.ClosureMix(add, sh, b.Param(0.5));
    NodeId d = Diffuse(b, b.One());
    p.bsdf_root = b.ClosureLayer(mx, d);
    p = OptimizeProgram(std::move(p)).prog;
    bool has_blocker = false;
    for (uint32_t i = p.surface_end; i < p.nodes.size(); ++i) {
      has_blocker |= (p.nodes[i].op == Op::ClosureOpaqueBlocker);
    }
    EXPECT_TRUE(has_blocker);
  }
}

TEST(MaterialXOptimizerTest, SimplifyClosuresPrunesZeroWeightLeaf) {
  // `Pow(p0, 0) - 1` folds to `Zero()` in `IrBuilder`, then `ClosureDiffuse`
  // folds to `OpaqueBlocker` and `SimplifyClosures` folds root blocker to
  // `Null`, dropping its dead texture and parameter.
  Program p;
  IrBuilder b(p);
  NodeId w = b.Sub(b.Emit(Op::Pow, {b.Param(0.7), b.Zero()}), b.One());
  p.bsdf_root = Diffuse(b, Tex3(b, 0), w);

  OptimizeResult res = OptimizeProgram(std::move(p));
  p = std::move(res.prog);
  ASSERT_EQ(NumClosures(p), 1u);
  EXPECT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureNull);
  EXPECT_TRUE(res.live_inputs.empty());
  EXPECT_TRUE(p.params.empty());
}

TEST(MaterialXOptimizerTest, SimplifyClosuresMergesMatchingDielectricRT) {
  // Matching `Layer(Dielectric(R), Dielectric(T))` merges into `Dielectric(RT)`
  // with `trans_tint == refl_tint` when tints match, or distinct otherwise.
  for (bool distinct_tints : {false, true}) {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.5), rough = b.Const(0.2);
    NodeId refl_tint = b.ConstRgb(1.0, 0.5, 0.2);
    NodeId trans_tint = distinct_tints ? b.ConstRgb(0.2, 0.8, 1.0) : refl_tint;
    NodeId dr = Dielectric(b, kScatterR, ior, rough, refl_tint);
    NodeId dt = b.ClosureDielectric(b.One(), rough, kScatterT, kInvalidNode,
                                    kInvalidNode, kInvalidNode, kInvalidNode,
                                    refl_tint, ior, trans_tint);
    p.bsdf_root = b.ClosureLayer(dr, dt);
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(NumClosures(p), 1u);
    const Node& rt = p.nodes[p.bsdf_root];
    EXPECT_EQ(rt.op, Op::ClosureDielectric);
    EXPECT_EQ(rt.imm & kScatterModeMask, kScatterRT);
    EXPECT_EQ(rt.imm & kScatterTwoSided, 0u);
    auto a = p.Args(p.bsdf_root);
    if (distinct_tints) {
      EXPECT_NE(a[DielectricArg::kTransTint], a[DielectricArg::kReflTint]);
    } else {
      EXPECT_EQ(a[DielectricArg::kTransTint], a[DielectricArg::kReflTint]);
    }
  }

  // `Layer(Dielectric(R), Mix(w, Dielectric(T), Diffuse))` distributes to
  // `Mix(w, Dielectric(RT), Layer(Dielectric(R, one-sided), Diffuse))` so the
  // `(1 - w)` branch preserves matching back-face TIR.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.5), rough = b.Const(0.3), mw = b.Param(0.5);
    NodeId dr = Dielectric(b, kScatterR, ior, rough);
    NodeId dt = Dielectric(b, kScatterT, ior, rough);
    NodeId df = Diffuse(b, b.One());
    p.bsdf_root = b.ClosureLayer(dr, b.ClosureMix(dt, df, mw));
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureMix);
    auto ma = p.Args(p.bsdf_root);
    const Node& fg = p.nodes[ma[0]];
    const Node& bg = p.nodes[ma[1]];
    EXPECT_EQ(fg.op, Op::ClosureDielectric);
    EXPECT_EQ(fg.imm & kScatterModeMask, kScatterRT);
    EXPECT_EQ(fg.imm & kScatterTwoSided, 0u);
    ASSERT_EQ(bg.op, Op::ClosureLayer);
    const Node& bg_top = p.nodes[p.Args(ma[1])[0]];
    EXPECT_EQ(bg_top.op, Op::ClosureDielectric);
    EXPECT_EQ(bg_top.imm & kScatterModeMask, kScatterR);
    EXPECT_EQ(bg_top.imm & kScatterTwoSided, 0u);
  }

  // `Layer(Dielectric(R), Mix(w, Dielectric(T), OpaqueBlocker))` at root prunes
  // the unneeded blocker and folds to `Mix(w, Dielectric(RT), Dielectric(R))`
  // with `Dielectric(R)` kept one-sided for exact back-face TIR.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.7), rough = b.Const(0.01), mw = b.Param(0.94);
    NodeId dr = Dielectric(b, kScatterR, ior, rough);
    NodeId dt = Dielectric(b, kScatterT, ior, rough);
    NodeId blk = b.ClosureOpaqueBlocker();
    p.bsdf_root = b.ClosureLayer(dr, b.ClosureMix(dt, blk, mw));
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(NumClosures(p), 3u);
    ASSERT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureMix);
    auto ma = p.Args(p.bsdf_root);
    EXPECT_EQ(p.nodes[ma[0]].imm & kScatterModeMask, kScatterRT);
    EXPECT_EQ(p.nodes[ma[1]].imm & kScatterModeMask, kScatterR);
    EXPECT_EQ(p.nodes[ma[1]].imm & kScatterTwoSided, 0u);
  }

  // `Layer(Mix(w, Dielectric(R, tf), Dielectric(R)), Dielectric(T))` merges
  // both top branches into `Mix(w, Dielectric(RT, tf), Dielectric(RT))`.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.5), rough = b.Const(0.2), mw = b.Param(0.5);
    NodeId dr_tf = Dielectric(b, kScatterR, ior, rough, b.One(), b.Const(400.0),
                              b.Const(1.4));
    NodeId dr = Dielectric(b, kScatterR, ior, rough);
    NodeId dt = Dielectric(b, kScatterT, ior, rough);
    p.bsdf_root = b.ClosureLayer(b.ClosureMix(dr_tf, dr, mw), dt);
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(NumClosures(p), 3u);
    ASSERT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureMix);
    auto ma = p.Args(p.bsdf_root);
    EXPECT_EQ(p.nodes[ma[0]].imm & kScatterModeMask, kScatterRT);
    EXPECT_NE(p.Args(ma[0])[MicrofacetArg::kTfThickness], kInvalidNode);
    EXPECT_EQ(p.nodes[ma[1]].imm & kScatterModeMask, kScatterRT);
    EXPECT_EQ(p.Args(ma[1])[MicrofacetArg::kTfThickness], kInvalidNode);
  }

  // Shared zero-scattering compound closure (`Mix(Null, OpaqueBlocker)`) used
  // under both `needs_tp=1` and a `Layer(dR, Mix(dT, shared))` with
  // `needs_tp=0` must elide the dead layer and pass `VerifyProgram(Scheduled)`.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.5), rough = b.Const(0.2);
    NodeId blk = b.ClosureOpaqueBlocker();
    NodeId shared = b.ClosureMix(b.ClosureNull(), blk, b.Param(0.5));
    NodeId branch_a = b.ClosureLayer(shared, Diffuse(b, b.One()));
    NodeId dr = Dielectric(b, kScatterR, ior, rough);
    NodeId dt = Dielectric(b, kScatterT, ior, rough);
    NodeId branch_b =
        b.ClosureLayer(dr, b.ClosureMix(dt, shared, b.Param(0.5)));
    p.bsdf_root = b.ClosureAdd(branch_a, branch_b);
    p = OptimizeProgram(std::move(p)).prog;
    NodeId b_mix = p.Args(p.bsdf_root)[1];
    ASSERT_EQ(p.nodes[b_mix].op, Op::ClosureMix);
    EXPECT_EQ(p.nodes[p.Args(b_mix)[1]].op, Op::ClosureDielectric);
  }

  // `Layer(Dielectric(R), Mix(Dielectric(T, tint1), Dielectric(T, tint2), w))`
  // merges BOTH transmission branches into `Dielectric(RT)`.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.5), rough = b.Const(0.2), mw = b.Param(0.5);
    NodeId dr = Dielectric(b, kScatterR, ior, rough);
    NodeId dt0 =
        Dielectric(b, kScatterT, ior, rough, b.ConstRgb(1.0, 0.2, 0.2));
    NodeId dt1 =
        Dielectric(b, kScatterT, ior, rough, b.ConstRgb(0.2, 0.2, 1.0));
    p.bsdf_root = b.ClosureLayer(dr, b.ClosureMix(dt0, dt1, mw));
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(NumClosures(p), 3u);
    ASSERT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureMix);
    auto ma = p.Args(p.bsdf_root);
    EXPECT_EQ(p.nodes[ma[0]].op, Op::ClosureDielectric);
    EXPECT_EQ(p.nodes[ma[0]].imm & kScatterModeMask, kScatterRT);
    EXPECT_EQ(p.nodes[ma[1]].op, Op::ClosureDielectric);
    EXPECT_EQ(p.nodes[ma[1]].imm & kScatterModeMask, kScatterRT);
  }

  // Unfolded raw `Layer(OpaqueBlocker, Diffuse)` / `Mix(Diffuse, Blocker, 0)`
  // under a transmissive top must not overestimate `has_scat` and violate
  // `VerifyProgram(Scheduled)`.
  {
    Program p;
    IrBuilder b(p);
    NodeId raw_layer =
        b.EmitRaw(Op::ClosureLayer,
                  {b.ClosureOpaqueBlocker(), Diffuse(b, b.One())}, 0, 0, 0);
    p.bsdf_root = b.ClosureLayer(Sheen(b, b.One()), raw_layer);
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(NumClosures(p), 1u);
    EXPECT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureSheen);
  }
}

TEST(MaterialXOptimizerTest, SimplifyClosuresTwoSidedDielectricClassification) {
  // Unmerged `Layer(spec_R(ior_g, r1), trans_T(ior_g, r2))` keeps `spec_R`
  // one-sided, while an exterior `coat_R` layered over it is marked two-sided
  // so exiting rays never trap in back-face TIR.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior_g = b.Const(1.5), ior_c = b.Const(1.8);
    NodeId coat = Dielectric(b, kScatterR, ior_c, b.Const(0.05));
    NodeId spec_r = Dielectric(b, kScatterR, ior_g, b.Const(0.1));
    NodeId trans_t = Dielectric(b, kScatterT, ior_g, b.Const(0.3));
    p.bsdf_root = b.ClosureLayer(coat, b.ClosureLayer(spec_r, trans_t));
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(NumClosures(p), 5u);
    auto outer = p.Args(p.bsdf_root);
    const Node& coat_n = p.nodes[outer[0]];
    const Node& inner_n = p.nodes[outer[1]];
    ASSERT_EQ(inner_n.op, Op::ClosureLayer);
    const Node& spec_r_n = p.nodes[p.Args(outer[1])[0]];
    EXPECT_NE(coat_n.imm & kScatterTwoSided, 0u);
    EXPECT_EQ(spec_r_n.imm & kScatterTwoSided, 0u);
  }
  // A shared `Dielectric(R)` used in both a paired unmerged glass layer and an
  // unpaired coated diffuse layer must stay one-sided on the glass branch and
  // two-sided on the coated diffuse branch.
  {
    Program p;
    IrBuilder b(p);
    NodeId ior = b.Const(1.5);
    NodeId shared_r = Dielectric(b, kScatterR, ior, b.Const(0.1));
    NodeId trans_t = Dielectric(b, kScatterT, ior, b.Const(0.3));
    NodeId glass = b.ClosureLayer(shared_r, trans_t);
    NodeId coated = b.ClosureLayer(shared_r, Diffuse(b, b.One()));
    p.bsdf_root = b.ClosureMix(glass, coated, b.Param(0.5));
    p = OptimizeProgram(std::move(p)).prog;
    ASSERT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureMix);
    auto ma = p.Args(p.bsdf_root);
    const Node& glass_top = p.nodes[p.Args(ma[0])[0]];
    const Node& coated_top = p.nodes[p.Args(ma[1])[0]];
    EXPECT_EQ(glass_top.imm & kScatterTwoSided, 0u);
    EXPECT_NE(coated_top.imm & kScatterTwoSided, 0u);
  }
  // Out-of-range constant opacity folds via `Clip01` in `SimplifyClosures`.
  {
    Program p;
    IrBuilder b(p);
    p.opacity_root = b.Const(1.5);
    p.bsdf_root = Diffuse(b, b.One());
    p = OptimizeProgram(std::move(p)).prog;
    EXPECT_EQ(p.opacity_root, kInvalidNode);
  }
  {
    Program p;
    IrBuilder b(p);
    p.opacity_root = b.Const(-0.2);
    p.bsdf_root = Diffuse(b, b.One());
    p = OptimizeProgram(std::move(p)).prog;
    EXPECT_EQ(p.nodes[p.bsdf_root].op, Op::ClosureNull);
  }
}

TEST(MaterialXOptimizerTest, ExpandClosureParamsHoistsToSpectrumAndF0ToIor) {
  Program p;
  IrBuilder b(p);
  NodeId col = b.ConstRgb(0.8, 0.2, 0.1);
  p.bsdf_root = b.ClosureGenSchlick(
      b.One(), b.Const(0.2), kScatterRT, kInvalidNode, kInvalidNode,
      kInvalidNode, kInvalidNode, col, b.One(), b.One(), b.Const(5.0));

  p = OptimizeProgram(std::move(p)).prog;
  auto args = p.Args(p.bsdf_root);
  NodeId spec0 = args[GenSchlickArg::kColor0];
  NodeId ior = args[GenSchlickArg::kIor];
  EXPECT_EQ(p.nodes[spec0].op, Op::ToSpectrum);
  EXPECT_LT(spec0, p.uniform_end);
  EXPECT_NE(p.uniform_offsets[spec0], kNoUniformScalar);
  ASSERT_NE(ior, kInvalidNode);
  ASSERT_LT(ior, p.uniform_end);
  EXPECT_NE(p.uniform_offsets[ior], kNoUniformScalar);
  ASSERT_EQ(p.nodes[ior].op, Op::Const);
  double s = std::sqrt((0.8 + 0.2 + 0.1) / 3.0);
  EXPECT_NEAR(p.consts[p.nodes[ior].imm], (1.0 + s) / (1.0 - s), 1e-6);
}

TEST(MaterialXOptimizerTest, DumpProgramFormatsBandsRegionsAndClosures) {
  Program p;
  IrBuilder b(p);
  NodeId scale = b.Add(b.Param(2.0), b.Const(0.5));
  p.opacity_root = b.Emit(Op::SampleInput, {}, 0, 1, 1);
  NodeId col = b.Mul(Tex3(b, 1), scale);
  NodeId h2n = b.Emit(Op::HeightToNormal, {scale}, 0);
  p.bsdf_root = b.ClosureLayer(Sheen(b, col), Diffuse(b, h2n));
  p.thin_walled = true;

  Region reg;
  IrBuilder rb(reg, p);
  reg.height_root = rb.Chan(rb.Emit(Op::GeomUV, {}, 0, 2), 0);
  p.regions.push_back(std::move(reg));

  // Unscheduled value programs dump under `[nodes]` rather than `[closures]`.
  std::string unsched = DumpProgram(p);
  EXPECT_THAT(unsched, HasSubstr("[nodes]"));
  EXPECT_THAT(unsched, ::testing::Not(HasSubstr("[closures]")));

  p = OptimizeProgram(std::move(p)).prog;
  std::string dump = DumpProgram(p);
  EXPECT_THAT(dump, HasSubstr("[uniform]"));
  EXPECT_THAT(dump, HasSubstr("[opacity]"));
  EXPECT_THAT(dump, HasSubstr("[surface]"));
  EXPECT_THAT(dump, HasSubstr("[closures]"));
  EXPECT_THAT(dump, HasSubstr("[region 0 height=%"));
  EXPECT_THAT(dump, HasSubstr("[needs_tp]"));
  EXPECT_THAT(dump, HasSubstr("opacity = %"));
  EXPECT_THAT(dump, HasSubstr("thin_walled = true"));
}

TEST(MaterialXOptimizerTest, SelectiveConstHoistingMatchesBoundaryAndInterior) {
  auto build = [](double nm_scale, double rough, double ior) {
    Program p;
    IrBuilder b(p);
    NodeId nm = b.Emit(Op::NormalMap, {Tex3(b, 1), b.Const(nm_scale)},
                       kNormalMapDefaultFrame);
    NodeId d = Diffuse(b, Tex3(b, 0), b.One(), nm);
    NodeId g = Dielectric(b, kScatterR, b.Const(ior), b.Const(rough));
    p.bsdf_root = b.ClosureLayer(g, d);
    return OptimizeProgram(std::move(p)).prog;
  };
  // All three hoist only `(nm_scale, rough, ior)`, keeping unit weights and
  // Lambertian `ClosureDiffuse` roughness (`0.0`) unhoisted.
  EXPECT_EQ(build(1.0, 0.2, 1.5).uniform_scalar_count, 3u);
  EXPECT_EQ(build(0.5, 1.0, 1.5).uniform_scalar_count, 3u);
  EXPECT_EQ(build(0.5, 0.2, 1.33).uniform_scalar_count, 3u);
}

TEST(MaterialXOptimizerTest, SampleInputUvPreservesFootprint) {
  using Spectrum = Color<float, 3>;
  using SI = SurfaceInteraction<float, Spectrum>;
  class ProbeTex final : public Texture<float, Spectrum> {
   public:
    ProbeTex() : Texture(Properties()) {}
    Spectrum eval_3(const SI& si, bool) const override {
      return {si.footprint(0, 0), si.footprint(1, 1), si.footprint_scale};
    }
    bool is_spatially_varying() const override { return true; }
  };

  Program prog;
  IrBuilder b(prog);
  prog.result_root =
      b.Emit(Op::SampleInputUV, {b.Const(0.25), b.Const(0.75)}, 0, 3, 3);

  Properties props("materialx_expr");
  props.set("in0", ref<Object>(new ProbeTex()));
  props.set_any("program", OptimizeProgram(std::move(prog)).prog);
  Evaluator<float, Spectrum> eval;
  eval.Init(props);

  SI si = dr::zeros<SI>();
  si.footprint = dr::Matrix<float, 2>(0.2f, 0.0f, 0.0f, 0.4f);
  si.footprint_scale = 0.5f;
  Spectrum out = eval.Eval3(si, true);
  EXPECT_NEAR(out.x(), 0.2f, 1e-5f);
  EXPECT_NEAR(out.y(), 0.4f, 1e-5f);
  EXPECT_NEAR(out.z(), 0.5f, 1e-5f);
}

template <typename Float, typename Spectrum>
void RunSpectralResultTest() {
  if constexpr (is_spectral_v<Spectrum>) {
    using SI = SurfaceInteraction<Float, Spectrum>;
    using Mask = dr::mask_t<Float>;

    struct ScopedMitsubaCore {
      ScopedMitsubaCore() {
        Thread::static_initialization();
        Logger::static_initialization();
        if constexpr (dr::is_jit_v<Float>) {
          jit_init(1u << static_cast<uint32_t>(dr::backend_v<Float>));
        }
        FileResolver* fr = file_resolver();
        fs::path base_path = util::library_path().parent_path();
        if (!fr->contains(base_path)) fr->append(base_path);
      }
      ~ScopedMitsubaCore() {
        SRGBModel<Float, Spectrum>::static_shutdown();
        Logger::static_shutdown();
        Thread::static_shutdown();
        if constexpr (dr::is_jit_v<Float>) jit_shutdown();
      }
    } mi_core;

    // Spectral `ToSpectrum` result root must still return RGB from `Eval3`
    // rather than raw Jakob-Hanika polynomial coefficients.
    {
      Program prog;
      IrBuilder b(prog);
      prog.result_root = b.ConstRgb(1.0, 0.2, 0.0);

      Properties props("materialx_expr");
      props.set_any(
          "program",
          OptimizeProgram(std::move(prog), /*spectral_result=*/true).prog);
      Evaluator<Float, Spectrum> eval;
      eval.Init(props);
      SI si = dr::zeros<SI>();
      Color<Float, 3> rgb = eval.Eval3(si, Mask(true));
      EXPECT_NEAR(dr::slice(rgb.x(), 0), 1.0f, 1e-5f);
      EXPECT_NEAR(dr::slice(rgb.y(), 0), 0.2f, 1e-5f);
      EXPECT_NEAR(dr::slice(rgb.z(), 0), 0.0f, 1e-5f);
    }
    // Non-`ToSpectrum` 3-channel root (vector displacement) upsamples cleanly
    // in spectral `EvalSpectrum`.
    {
      Program prog;
      IrBuilder b(prog);
      prog.result_root = b.ConstRgb(0.0, 1.0, 0.0);

      Properties props("materialx_expr");
      props.set_any(
          "program",
          OptimizeProgram(std::move(prog), /*spectral_result=*/false).prog);
      Evaluator<Float, Spectrum> eval;
      eval.Init(props);
      SI si = dr::zeros<SI>();
      si.wavelengths = Spectrum(450.0f, 550.0f, 650.0f, 700.0f);
      typename Evaluator<Float, Spectrum>::EvalState state;
      eval.EvalSurface(si, Mask(true), state);
      Spectrum out = eval.EvalSpectrum(eval.GetProgram().result_root,
                                       si.wavelengths, state);
      Spectrum expected =
          srgb_model_eval<Spectrum>(SRGBModel<Float, Spectrum>::fetch(
                                        Color<Float, 3>(0.0f, 0.5f, 0.0f)),
                                    si.wavelengths) *
          2.0f;
      for (size_t i = 0; i < 4; ++i) {
        EXPECT_NEAR(dr::slice(out[i], 0), dr::slice(expected[i], 0), 1e-5f);
      }
    }
  }
}

std::string_view FindCpuSpectralVariant() {
  for (std::string_view pref : {"llvm_ad_spectral", "scalar_spectral"}) {
    std::string_view all(MI_VARIANTS);
    for (size_t pos = 0; pos < all.size();) {
      size_t end = all.find('\n', pos);
      if (end == std::string_view::npos) end = all.size();
      if (all.substr(pos, end - pos) == pref) return pref;
      pos = end + 1;
    }
  }
  return {};
}

TEST(MaterialXOptimizerTest, SpectralResultUnwrapsEval3AndUpsamplesRawRoot) {
  std::string_view variant = FindCpuSpectralVariant();
  if (variant.empty()) GTEST_SKIP() << "No CPU spectral variant enabled";
  MI_INVOKE_VARIANT(variant, RunSpectralResultTest);
}

TEST(MaterialXOptimizerTest, OptimizeProgramReturnsParamRemapAcrossRegions) {
  Program p;
  IrBuilder b(p);
  b.Param(0.1);  // Dead param 0.
  NodeId p1 = b.Param(0.2);
  b.Param(0.3);  // Dead param 2.
  p.result_root = b.Emit(Op::HeightToNormal, {p1}, 0);

  Region reg;
  IrBuilder rb(reg, p);
  reg.height_root = rb.Mul(rb.Chan(rb.GeomUV(), 0), rb.Param(0.4));
  p.regions.push_back(std::move(reg));

  OptimizeResult res = OptimizeProgram(std::move(p));
  EXPECT_EQ(res.param_remap, (std::vector<uint16_t>{kMaxImm, 0, kMaxImm, 1}));
  EXPECT_EQ(res.prog.params, (std::vector<double>{0.2, 0.4}));
}

}  // namespace
}  // namespace mitsuba::mtlx

PXR_NAMESPACE_OPEN_SCOPE
namespace {

class MaterialXParamDiffTest : public ::testing::Test {
 protected:
  static void SetUpTestSuite() {
    mitsuba::Thread::static_initialization();
    mitsuba::Logger::static_initialization();
  }
  static void TearDownTestSuite() {
    mitsuba::Logger::static_shutdown();
    mitsuba::Thread::static_shutdown();
  }
};

TranslatedMaterial CompileTestNetwork(const HdMaterialNetwork2& net) {
  SdfPath id("/Mat");
  std::optional<LoweredMaterialX> lowered = LowerMaterialXNetwork(id, net);
  EXPECT_TRUE(lowered.has_value());
  if (!lowered) return {};
  TranslatedMaterial tm = CompileMaterialXNetwork(
      id, *lowered, [](const TextureKey&) { return nullptr; }, "scalar_rgb");
  EXPECT_NE(tm.bsdf, nullptr);
  return tm;
}

void AddNode(
    HdMaterialNetwork2& net, const char* path, const char* type_id,
    std::initializer_list<std::pair<const char*, VtValue>> params = {},
    std::initializer_list<std::pair<const char*, const char*>> conns = {},
    const char* terminal = nullptr) {
  HdMaterialNode2& n = net.nodes[SdfPath(path)];
  n.nodeTypeId = TfToken(type_id);
  for (const auto& [k, v] : params) n.parameters[TfToken(k)] = v;
  for (const auto& [k, src] : conns) {
    n.inputConnections[TfToken(k)] = {{SdfPath(src), TfToken("out")}};
  }
  if (terminal) {
    net.terminals[TfToken(terminal)] = {SdfPath(path), TfToken("out")};
  }
}

template <typename T>
std::optional<MaterialXParamPatch> DiffWithParam(const TranslatedMaterial& tm,
                                                 const HdMaterialNetwork2& net,
                                                 const char* path,
                                                 const char* param, T val) {
  EXPECT_NE(tm.mtlx_param_state, nullptr);
  if (!tm.mtlx_param_state) return std::nullopt;
  HdMaterialNetwork2 next = net;
  next.nodes[SdfPath(path)].parameters[TfToken(param)] =
      VtValue(std::move(val));
  return DiffMaterialXParams(*tm.mtlx_param_state, net, next);
}

TEST_F(MaterialXParamDiffTest, SlotRoutingColorSpaceAndRejections) {
  HdMaterialNetwork2 net;
  AddNode(net, "/Mat/OpenPBR", "ND_open_pbr_surface_surfaceshader",
          {{"base_color", VtValue(GfVec3f(0.5f, 0.25f, 0.1f))},
           {"colorSpace:base_color", VtValue(TfToken("srgb_texture"))},
           {"coat_weight", VtValue(0.0f)},
           {"base_weight", VtValue(1.0f)},
           {"emission_luminance", VtValue(2.0f)},
           {"geometry_opacity", VtValue(0.5f)}},
          {}, "mtlx:surface");
  TranslatedMaterial tm = CompileTestNetwork(net);
  ASSERT_NE(tm.mtlx_param_state, nullptr);
  ASSERT_NE(tm.edf_texture, nullptr);
  auto diff = [&](const char* param, auto val) {
    return DiffWithParam(tm, net, "/Mat/OpenPBR", param, std::move(val));
  };

  auto noop = DiffMaterialXParams(*tm.mtlx_param_state, net, net);
  ASSERT_TRUE(noop.has_value());
  EXPECT_TRUE(noop->Empty());

  // sRGB `base_color` converts to linear Rec.709 and updates BSDF only.
  auto bsdf_only = diff("base_color", GfVec3f(0.6f, 0.0f, 1.0f));
  ASSERT_TRUE(bsdf_only.has_value());
  ASSERT_EQ(bsdf_only->bsdf_updates.size(), 3u);
  EXPECT_TRUE(bsdf_only->edf_updates.empty());
  EXPECT_NEAR(bsdf_only->bsdf_updates[0].second, 0.318547f, 1e-4f);
  EXPECT_NEAR(bsdf_only->bsdf_updates[1].second, 0.0f, 1e-6f);
  EXPECT_NEAR(bsdf_only->bsdf_updates[2].second, 1.0f, 1e-5f);

  // `emission_luminance` updates EDF only; `geometry_opacity` updates both.
  auto edf_only = diff("emission_luminance", 5.0f);
  ASSERT_TRUE(edf_only.has_value());
  EXPECT_TRUE(edf_only->bsdf_updates.empty());
  ASSERT_EQ(edf_only->edf_updates.size(), 1u);
  EXPECT_FLOAT_EQ(edf_only->edf_updates[0].second, 5.0f);

  auto dual = diff("geometry_opacity", 0.75f);
  ASSERT_TRUE(dual.has_value());
  ASSERT_EQ(dual->bsdf_updates.size(), 1u);
  ASSERT_EQ(dual->edf_updates.size(), 1u);
  EXPECT_FLOAT_EQ(dual->bsdf_updates[0].second, 0.75f);
  EXPECT_FLOAT_EQ(dual->edf_updates[0].second, 0.75f);

  // Baked 0/1, non-finite, metadata, and added-param edits require rebuild.
  EXPECT_FALSE(diff("coat_weight", 0.25f));
  EXPECT_FALSE(diff("base_weight", 0.5f));
  EXPECT_FALSE(
      diff("geometry_opacity", std::numeric_limits<float>::quiet_NaN()));
  EXPECT_FALSE(
      diff("geometry_opacity", std::numeric_limits<float>::infinity()));
  EXPECT_FALSE(diff("colorSpace:base_color", TfToken("lin_rec709")));
  EXPECT_FALSE(diff("fuzz_weight", 0.3f));
}

TEST_F(MaterialXParamDiffTest, DeadChannelAndMatrixParams) {
  // Dead alpha channel on `color4` -> `convert` -> `color3` yields empty patch.
  {
    HdMaterialNetwork2 net;
    AddNode(net, "/Mat/C4", "ND_constant_color4",
            {{"value", VtValue(GfVec4f(0.4f, 0.5f, 0.6f, 0.2f))}});
    AddNode(net, "/Mat/Conv", "ND_convert_color4_color3", {},
            {{"in", "/Mat/C4"}});
    AddNode(net, "/Mat/Surf", "ND_open_pbr_surface_surfaceshader", {},
            {{"base_color", "/Mat/Conv"}}, "mtlx:surface");
    auto patch = DiffWithParam(CompileTestNetwork(net), net, "/Mat/C4", "value",
                               GfVec4f(0.4f, 0.5f, 0.6f, 0.9f));
    ASSERT_TRUE(patch.has_value());
    EXPECT_TRUE(patch->Empty());
  }

  // Non-baked `matrix33` updates in place; a matrix with an all-zero baked row
  // falls back to rebuild.
  {
    GfMatrix3d m(0.5, 0.1, 0.0, 0.2, 0.6, 0.0, 0.0, 0.0, 0.8);
    HdMaterialNetwork2 net;
    AddNode(net, "/Mat/Xform", "ND_transformmatrix_vector3",
            {{"in", VtValue(GfVec3f(0.2f, 0.3f, 0.4f))}, {"mat", VtValue(m)}});
    AddNode(net, "/Mat/Conv", "ND_convert_vector3_color3", {},
            {{"in", "/Mat/Xform"}});
    AddNode(net, "/Mat/Surf", "ND_open_pbr_surface_surfaceshader", {},
            {{"base_color", "/Mat/Conv"}}, "mtlx:surface");

    GfMatrix3d m2 = m;
    m2[0][0] = 0.7;
    auto ok =
        DiffWithParam(CompileTestNetwork(net), net, "/Mat/Xform", "mat", m2);
    ASSERT_TRUE(ok.has_value());
    ASSERT_EQ(ok->bsdf_updates.size(), 1u);
    EXPECT_FLOAT_EQ(ok->bsdf_updates[0].second, 0.7f);

    m[2][2] = m2[2][2] = 0.0;
    net.nodes[SdfPath("/Mat/Xform")].parameters[TfToken("mat")] = VtValue(m);
    EXPECT_FALSE(
        DiffWithParam(CompileTestNetwork(net), net, "/Mat/Xform", "mat", m2));
  }
}

TEST_F(MaterialXParamDiffTest, FoldedConditionsAndBoolFlags) {
  // Folded `ND_ifgreater_boolean` driving `geometry_thin_walled` rebuilds on
  // either operand while `base_color` updates; compound expr disables updates.
  {
    HdMaterialNetwork2 net;
    AddNode(net, "/Mat/F", "ND_constant_float", {{"value", VtValue(0.5f)}});
    AddNode(net, "/Mat/Cmp", "ND_ifgreater_boolean",
            {{"value2", VtValue(0.2f)}}, {{"value1", "/Mat/F"}});
    AddNode(net, "/Mat/OpenPBR", "ND_open_pbr_surface_surfaceshader",
            {{"base_color", VtValue(GfVec3f(0.5f, 0.3f, 0.2f))}},
            {{"geometry_thin_walled", "/Mat/Cmp"}}, "mtlx:surface");
    TranslatedMaterial tm = CompileTestNetwork(net);
    EXPECT_TRUE(DiffWithParam(tm, net, "/Mat/OpenPBR", "base_color",
                              GfVec3f(0.2f, 0.7f, 0.3f)));
    EXPECT_FALSE(DiffWithParam(tm, net, "/Mat/F", "value", 0.8f));
    EXPECT_FALSE(DiffWithParam(tm, net, "/Mat/Cmp", "value2", 0.3f));

    AddNode(net, "/Mat/Add", "ND_add_float", {{"in2", VtValue(0.1f)}},
            {{"in1", "/Mat/F"}});
    net.nodes[SdfPath("/Mat/Cmp")].inputConnections[TfToken("value1")] = {
        {SdfPath("/Mat/Add"), TfToken("out")}};
    EXPECT_FALSE(DiffWithParam(CompileTestNetwork(net), net, "/Mat/OpenPBR",
                               "base_color", GfVec3f(0.2f, 0.7f, 0.3f)));
  }

  // `ND_mix_surfaceshader` combining differing `thin_walled` branches disables
  // incremental updates; matching `thin_walled` branches keep them enabled.
  {
    HdMaterialNetwork2 net;
    AddNode(net, "/Mat/Fg", "ND_open_pbr_surface_surfaceshader",
            {{"geometry_thin_walled", VtValue(true)}});
    AddNode(net, "/Mat/Bg", "ND_open_pbr_surface_surfaceshader",
            {{"geometry_thin_walled", VtValue(false)}});
    AddNode(net, "/Mat/Mix", "ND_mix_surfaceshader", {{"mix", VtValue(0.5f)}},
            {{"fg", "/Mat/Fg"}, {"bg", "/Mat/Bg"}}, "mtlx:surface");
    EXPECT_FALSE(
        DiffWithParam(CompileTestNetwork(net), net, "/Mat/Mix", "mix", 0.7f));

    net.nodes[SdfPath("/Mat/Bg")].parameters[TfToken("geometry_thin_walled")] =
        VtValue(true);
    EXPECT_TRUE(
        DiffWithParam(CompileTestNetwork(net), net, "/Mat/Mix", "mix", 0.7f));
  }
}

TEST_F(MaterialXParamDiffTest, UpgradeNormalmapAndFoldedDisplacementSafety) {
  // 1.38 `ND_normalmap` without `bitangent`: `upgradeVersion()` mutates it so
  // its params rebuild while intact surface node params still update.
  {
    HdMaterialNetwork2 net;
    AddNode(net, "/Mat/NM", "ND_normalmap",
            {{"in", VtValue(GfVec3f(0.4f, 0.6f, 0.9f))},
             {"scale", VtValue(0.5f)},
             {"normal", VtValue(GfVec3f(0.0f, 0.2f, 0.98f))},
             {"tangent", VtValue(GfVec3f(0.98f, 0.2f, 0.0f))}});
    AddNode(net, "/Mat/OpenPBR", "ND_open_pbr_surface_surfaceshader",
            {{"base_color", VtValue(GfVec3f(0.5f, 0.3f, 0.2f))}},
            {{"geometry_normal", "/Mat/NM"}}, "mtlx:surface");
    TranslatedMaterial tm = CompileTestNetwork(net);
    EXPECT_FALSE(DiffWithParam(tm, net, "/Mat/NM", "normal",
                               GfVec3f(0.1f, 0.2f, 0.97f)));
    auto surf_patch = DiffWithParam(tm, net, "/Mat/OpenPBR", "base_color",
                                    GfVec3f(0.2f, 0.6f, 0.3f));
    ASSERT_TRUE(surf_patch.has_value());
    EXPECT_EQ(surf_patch->bsdf_updates.size(), 3u);
  }

  // Shared float feeding surface roughness and a displacement shader that folds
  // to `Zero()` must still reject fast updates.
  {
    HdMaterialNetwork2 net;
    AddNode(net, "/Mat/Shared", "ND_constant_float",
            {{"value", VtValue(0.2f)}});
    AddNode(net, "/Mat/If", "ND_ifgreater_float",
            {{"value2", VtValue(0.5f)}, {"in1", VtValue(0.3f)}},
            {{"value1", "/Mat/Shared"}});
    AddNode(net, "/Mat/Disp", "ND_displacement_float", {},
            {{"displacement", "/Mat/If"}}, "mtlx:displacement");
    AddNode(net, "/Mat/OpenPBR", "ND_open_pbr_surface_surfaceshader", {},
            {{"specular_roughness", "/Mat/Shared"}}, "mtlx:surface");
    TranslatedMaterial tm = CompileTestNetwork(net);
    EXPECT_EQ(tm.displacement.texture, nullptr);
    EXPECT_FALSE(DiffWithParam(tm, net, "/Mat/Shared", "value", 0.8f));
  }
}

}  // namespace
PXR_NAMESPACE_CLOSE_SCOPE
