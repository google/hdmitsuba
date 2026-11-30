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

#include "hdmitsuba/materialx/expr_lower.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXCore/Node.h>
#include <MaterialXCore/Types.h>
#include <MaterialXCore/Value.h>
#include <absl/base/no_destructor.h>
#include <absl/container/flat_hash_map.h>
#include <absl/strings/ascii.h>
#include <absl/strings/strip.h>
#include <absl/types/span.h>
#include <pxr/base/gf/color.h>
#include <pxr/base/gf/colorSpace.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/tf/token.h>
#include <pxr/usd/ar/resolvedPath.h>
#include <pxr/usd/ar/resolver.h>

#include "hdmitsuba/materialx/graph_resolver.h"
#include "hdmitsuba/materialx/ir_builder.h"
#include "hdmitsuba/materialx/program.h"
#include "hdmitsuba/texture_cache.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE
namespace mtlx_detail {
namespace {

enum class AddressMode : uint8_t {
  Periodic,
  Clamp,
  Mirror,
  Constant,
  Black,
};

AddressMode ParseAddressMode(std::string_view mode) {
  if (mode == "clamp") return AddressMode::Clamp;
  if (mode == "mirror") return AddressMode::Mirror;
  if (mode == "constant") return AddressMode::Constant;
  if (mode == "black") return AddressMode::Black;
  return AddressMode::Periodic;
}

SymbolicImage::OobMode ToOobMode(AddressMode mode) {
  using OobMode = SymbolicImage::OobMode;
  if (mode == AddressMode::Constant) return OobMode::Constant;
  if (mode == AddressMode::Black) return OobMode::Black;
  return OobMode::None;
}

bool IsFourChannelType(std::string_view type) {
  return type == "color4" || type == "vector4";
}

bool IsValueType(std::string_view type) {
  return type == "float" || type == "integer" || type == "boolean" ||
         type == "vector2" || type == "vector3" || type == "color3" ||
         type == "vector4" || type == "color4";
}

bool IsGeomIntrinsic(std::string_view kind) {
  return kind == "texcoord" || kind == "position" || kind == "normal" ||
         kind == "tangent" || kind == "bitangent" || kind == "viewdirection" ||
         kind == "geomcolor";
}

uint8_t TypeChannels(std::string_view type) {
  if (type == "float" || type == "integer" || type == "boolean") return 1;
  if (type == "vector2") return 2;
  return IsFourChannelType(type) ? 4 : 3;
}

bool IsAuthoredInput(const ProgramLowerState& ps,
                     const mx::ValueElementPtr& elem) {
  mx::ElementPtr parent = elem->getParent();
  return parent && parent->isA<mx::Node>() && parent->getParent() == ps.doc;
}

MatVal IdentityMatrix(mtlx::IrBuilder& b, int n) {
  MatVal m;
  m.n = n;
  NodeId z = b.Zero(), o = b.One();
  for (int i = 0; i < n; ++i) {
    NodeId e[4] = {z, z, z, z};
    e[i] = o;
    m.rows[i] = b.MakeVec(absl::MakeConstSpan(e, n));
  }
  return m;
}

NodeId PackTuple(mtlx::IrBuilder& b, const NodeId* e, int n) {
  return n == 1 ? e[0] : b.MakeVec(absl::MakeConstSpan(e, n));
}

AuthoredParam RecordAuthoredTuple(mtlx::IrBuilder& b,
                                  std::initializer_list<float> vals) {
  AuthoredParam a;
  a.n = static_cast<uint8_t>(vals.size());
  a.all_zero =
      std::all_of(vals.begin(), vals.end(), [](float x) { return x == 0.0f; });
  a.all_one =
      std::all_of(vals.begin(), vals.end(), [](float x) { return x == 1.0f; });
  if (a.all_zero || a.all_one) return a;
  int i = 0;
  for (float v : vals) a.idx[i++] = b.AddParam(v);
  return a;
}

NodeId MaterializeAuthored(mtlx::IrBuilder& b, const AuthoredParam& a) {
  if (a.all_zero) return b.Zero();
  if (a.all_one) return b.One();
  NodeId e[4];
  for (int i = 0; i < a.n; ++i) e[i] = b.ParamRef(a.idx[i]);
  return PackTuple(b, e, a.n);
}

NodeId EmitConstTuple(mtlx::IrBuilder& b, std::initializer_list<float> vals) {
  NodeId e[4];
  int n = 0;
  for (float v : vals) e[n++] = b.Const(v);
  return PackTuple(b, e, n);
}

void RecordParamBinding(ProgramLowerState& ps, const mx::ValueElement* elem,
                        absl::Span<const AuthoredParam> tuples,
                        TfToken color_space = {}) {
  auto it = ps.param_sources.find(elem);
  if (it == ps.param_sources.end()) return;
  absl::InlinedVector<uint16_t, 4> slots;
  for (const AuthoredParam& ap : tuples) {
    if (ap.all_zero || ap.all_one) return;
    for (uint8_t i = 0; i < ap.n; ++i) slots.push_back(ap.idx[i]);
  }
  ps.param_bindings.emplace(
      it->second,
      LoweredParamBinding{std::move(color_space), std::move(slots)});
}

NodeId LowerLinearRemap(mtlx::IrBuilder& b, NodeId x, NodeId ilo, NodeId ihi,
                        NodeId olo, NodeId ohi) {
  NodeId scale = b.Div(b.Sub(ohi, olo), b.Sub(ihi, ilo));
  return b.Fma(b.Sub(x, ilo), scale, olo);
}

// Maps MaterialX `cmlib` and USD `GfColorSpace` names to a canonical
// `GfColorSpace` token when conversion to linear Rec.709 is needed, or an empty
// token if `color_space` is empty, data/raw, or already linear Rec.709.
TfToken ResolveSourceColorSpace(ProgramLowerState& ps,
                                std::string_view color_space) {
  if (color_space.empty()) return {};
  std::string cs = absl::AsciiStrToLower(color_space);
  static const absl::NoDestructor<
      absl::flat_hash_map<std::string_view, TfToken>>
      kMtlxAliases({
          {"lin_rec709", GfColorSpaceNames->LinearRec709},
          {"lin_srgb", GfColorSpaceNames->LinearRec709},
          {"none", GfColorSpaceNames->Raw},
          {"acescg", GfColorSpaceNames->LinearAP1},
          {"g22_ap1", GfColorSpaceNames->G22AP1},
          {"g22_rec709", GfColorSpaceNames->G22Rec709},
          {"g18_rec709", GfColorSpaceNames->G18Rec709},
          // Use token string directly: some OpenUSD 26.05 snapshots (e.g.
          // Houdini 22.0) omit the `GfColorSpaceNames->G24Rec709` constant.
          {"rec709_display", TfToken("g24_rec709_scene")},
          {"srgb", GfColorSpaceNames->SRGBRec709},
          {"srgb_texture", GfColorSpaceNames->SRGBRec709},
          {"srgb_tx", GfColorSpaceNames->SRGBRec709},
          {"lin_adobergb", GfColorSpaceNames->LinearAdobeRGB},
          {"adobergb", GfColorSpaceNames->G22AdobeRGB},
          {"srgb_displayp3", GfColorSpaceNames->SRGBP3D65},
          {"lin_displayp3", GfColorSpaceNames->LinearP3D65},
      });
  auto it = kMtlxAliases->find(cs);
  TfToken token = it != kMtlxAliases->end() ? it->second : TfToken(cs);
  if (token == GfColorSpaceNames->LinearRec709 ||
      token == GfColorSpaceNames->Raw || token == GfColorSpaceNames->Data ||
      token == GfColorSpaceNames->Identity ||
      token == GfColorSpaceNames->Unknown) {
    return {};
  }
  if (!GfColorSpace::IsValid(token)) {
    WarnUnsupported(ps, "Unsupported MaterialX color space '" +
                            std::string(color_space) +
                            "'; treating as linear Rec.709.");
    return {};
  }
  return token;
}

NodeId MeshAttr(ScopeLowerState& scope, std::string_view name, int dim,
                NodeId def, uint8_t out_ch = 0) {
  ProgramLowerState& ps = scope.prog_state;
  std::pair<std::string, int> req{std::string(name), dim};
  auto it = std::find(ps.attr_requests.begin(), ps.attr_requests.end(), req);
  if (it == ps.attr_requests.end()) {
    if (ps.attr_requests.size() >= mtlx::kMaxImm) {
      throw std::runtime_error("materialx: too many attributes");
    }
    ps.prog.attr_names.push_back(MeshAttributeName(name, dim));
    it = ps.attr_requests.insert(ps.attr_requests.end(), std::move(req));
  }
  uint8_t read_ch = static_cast<uint8_t>(dim);
  uint8_t ch =
      out_ch ? out_ch : std::max<uint8_t>(scope.b.Channels(def), read_ch);
  return scope.b.Emit(mtlx::Op::Attr, {def},
                      static_cast<uint16_t>(it - ps.attr_requests.begin()), ch,
                      read_ch);
}

NodeId LowerNodeOutputExpr(ScopeLowerState& scope, const ScopedNode& node,
                           const std::string& output_name);
MatVal LowerMatrixNode(ScopeLowerState& scope, const ScopedNode& node,
                       const std::string& output_name);

NodeId LowerGeomIntrinsic(ScopeLowerState& scope, std::string_view kind,
                          std::string_view space, std::string_view type,
                          bool non_zero_index) {
  ProgramLowerState& ps = scope.prog_state;
  if (non_zero_index && (kind == "texcoord" || kind == "tangent" ||
                         kind == "bitangent" || kind == "geomcolor")) {
    WarnUnsupported(ps, "Unsupported MaterialX '" + std::string(kind) +
                            "' index; using index 0.");
  }
  if (space.empty()) space = kind == "viewdirection" ? "world" : "object";
  auto warn_world_space = [&] {
    if (space != "world") {
      WarnUnsupported(ps, "Unsupported MaterialX " + std::string(kind) +
                              " space '" + std::string(space) +
                              "'; evaluating in world space.");
    }
  };
  if (kind == "texcoord") {
    return scope.b.GeomUV(type == "vector3" ? 3 : 2);
  }
  if (kind == "geomcolor") {
    NodeId color = MeshAttr(scope, "displayColor", type == "float" ? 1 : 3,
                            scope.b.Zero());
    // The alpha channel of `geomcolor` is the display opacity.
    return type == "color4"
               ? scope.b.Vec4(
                     color, MeshAttr(scope, "displayOpacity", 1, scope.b.One()))
               : color;
  }
  if (kind == "position") {
    if (space == "object" || space == "model") {
      return MeshAttr(scope, "__p_object", 3, scope.b.GeomPos());
    }
    warn_world_space();
    return scope.b.GeomPos();
  }
  if (kind == "normal") {
    if (space == "object" || space == "model") {
      return scope.b.Emit(
          mtlx::Op::Normalize,
          {MeshAttr(scope, "__n_object", 3, scope.b.GeomNormal())}, 3);
    }
    if (space == "tangent") return scope.b.ConstRgb(0.0, 0.0, 1.0);
    warn_world_space();
    return scope.b.GeomNormal();
  }
  if (kind == "viewdirection") {
    warn_world_space();
    return scope.b.Emit(mtlx::Op::GeomIncidentDir);
  }
  bool bitangent = kind == "bitangent";
  if (space == "tangent") {
    return bitangent ? scope.b.ConstRgb(0.0, 1.0, 0.0)
                     : scope.b.ConstRgb(1.0, 0.0, 0.0);
  }
  warn_world_space();
  return bitangent ? scope.b.GeomBitangent() : scope.b.GeomTangent();
}

template <typename DefaultFn>
NodeId LowerGeomProp(ScopeLowerState& scope, const std::string& prop_name,
                     std::string_view type, DefaultFn&& default_fn) {
  uint8_t ch = TypeChannels(type);
  if (mx::GeomPropDefPtr gpd =
          scope.prog_state.doc->getGeomPropDef(prop_name)) {
    const std::string& gp = gpd->getGeomProp();
    if (IsGeomIntrinsic(gp)) {
      std::string_view idx = gpd->getIndex();
      NodeId e = LowerGeomIntrinsic(scope, gp, gpd->getSpace(), type,
                                    !idx.empty() && idx != "0");
      if (ch == 1) return scope.b.Chan(e, 0);
      if (ch == 2 && scope.b.Channels(e) > 2) {
        return scope.b.Vec2(scope.b.Chan(e, 0), scope.b.Chan(e, 1));
      }
      return e;
    }
  }
  return MeshAttr(scope, prop_name, ch == 1 ? 1 : 3, default_fn(), ch);
}

NodeId LowerValueElement(ScopeLowerState& scope,
                         const mx::ValueElementPtr& elem, NodeId default_val) {
  ProgramLowerState& ps = scope.prog_state;
  bool is_authored = IsAuthoredInput(ps, elem);
  if (is_authored) {
    if (auto it = ps.authored_param_val.find(elem.get());
        it != ps.authored_param_val.end()) {
      return MaterializeAuthored(scope.b, it->second);
    }
  }
  const std::string& type = elem->getType();
  if (type == "boolean") {
    const std::string& s = elem->getValueString();
    return (s == "true" || s == "1") ? scope.b.One() : scope.b.Zero();
  }
  mx::ValuePtr val = elem->getValue();
  if (!val) return default_val;
  // Integers and booleans select code paths (e.g. switch branches) and are
  // baked as constants.
  if (type == "integer") return scope.b.Const(val->asA<int>());

  auto emit = [&](std::initializer_list<float> vals,
                  TfToken src_cs = {}) -> NodeId {
    if (!is_authored) return EmitConstTuple(scope.b, vals);
    AuthoredParam ap = RecordAuthoredTuple(scope.b, vals);
    ps.authored_param_val.emplace(elem.get(), ap);
    RecordParamBinding(ps, elem.get(), {ap}, std::move(src_cs));
    return MaterializeAuthored(scope.b, ap);
  };

  if (type == "float") return emit({val->asA<float>()});
  if (type == "color3") {
    mx::Color3 v = val->asA<mx::Color3>();
    TfToken src_cs = ResolveSourceColorSpace(ps, elem->getActiveColorSpace());
    GfVec3f c = ToLinearRec709({v[0], v[1], v[2]}, src_cs);
    return emit({c[0], c[1], c[2]}, std::move(src_cs));
  }
  if (type == "color4") {
    mx::Color4 v = val->asA<mx::Color4>();
    TfToken src_cs = ResolveSourceColorSpace(ps, elem->getActiveColorSpace());
    GfVec3f c = ToLinearRec709({v[0], v[1], v[2]}, src_cs);
    return emit({c[0], c[1], c[2], v[3]}, std::move(src_cs));
  }
  if (type == "vector2") {
    mx::Vector2 v = val->asA<mx::Vector2>();
    return emit({v[0], v[1]});
  }
  if (type == "vector3") {
    mx::Vector3 v = val->asA<mx::Vector3>();
    return emit({v[0], v[1], v[2]});
  }
  if (type == "vector4") {
    mx::Vector4 v = val->asA<mx::Vector4>();
    return emit({v[0], v[1], v[2], v[3]});
  }
  return default_val;
}

NodeId LowerResolvedInput(ScopeLowerState& scope, const ResolvedInput& r,
                          NodeId default_val) {
  if (r.kind == ResolvedInput::Connected) {
    NodeOutKey key{r.upstream.frame, r.upstream.node.get(), r.output_name};
    auto it = scope.node_output_val.find(key);
    if (it == scope.node_output_val.end()) {
      NodeId v = LowerNodeOutputExpr(scope, r.upstream, r.output_name);
      it = scope.node_output_val.emplace(std::move(key), v).first;
    }
    return it->second;
  }
  if (r.kind == ResolvedInput::GeomProp) {
    return LowerGeomProp(scope,
                         r.elem->asA<mx::Input>()->getDefaultGeomPropString(),
                         r.elem->getType(), [&] { return scope.b.Zero(); });
  }
  return r.kind == ResolvedInput::Value
             ? LowerValueElement(scope, r.elem, default_val)
             : default_val;
}

std::optional<int> ConstIntInput(ScopeLowerState& scope, const ScopedNode& node,
                                 const std::string& name) {
  if (auto d = scope.b.ConstScalar(LowerInputExpr(scope, node, name))) {
    return static_cast<int>(std::clamp<double>(
        *d, std::numeric_limits<int>::min(), std::numeric_limits<int>::max()));
  }
  return std::nullopt;
}

NodeId LowerIfCondition(ScopeLowerState& scope, const ScopedNode& node,
                        std::string_view cat) {
  NodeId v1 = LowerInputExpr(scope, node, "value1");
  NodeId v2 = LowerInputExpr(scope, node, "value2");
  // Fold leaf `Const`/`Param` comparisons (matching `RecordAuthoredTuple`'s
  // 0/1 baking so shader feature switches prune dead closures/flags), and taint
  // any folded `Param` so incremental edits to it trigger a rebuild.
  auto static_scalar = [&](NodeId id) -> std::optional<double> {
    if (auto c = scope.b.ConstScalar(id)) return c;
    const mtlx::Node& n = scope.b.GetNode(id);
    if (n.op == mtlx::Op::Param) return scope.prog_state.prog.params[n.imm];
    return std::nullopt;
  };
  if (auto d1 = static_scalar(v1), d2 = static_scalar(v2); d1 && d2) {
    for (NodeId id : {v1, v2}) {
      const mtlx::Node& n = scope.b.GetNode(id);
      if (n.op == mtlx::Op::Param) scope.prog_state.folded_params.insert(n.imm);
    }
    bool c = cat == "ifgreater"     ? *d1 > *d2
             : cat == "ifgreatereq" ? *d1 >= *d2
                                    : *d1 == *d2;
    return c ? scope.b.One() : scope.b.Zero();
  }
  if (cat == "ifgreater") return scope.b.Emit(mtlx::Op::Lt, {v2, v1});
  if (cat == "ifgreatereq") return scope.b.Emit(mtlx::Op::Le, {v2, v1});
  return scope.b.Emit(mtlx::Op::Eq, {v1, v2});
}

MatVal LowerMatrixTranspose(mtlx::IrBuilder& b, const MatVal& m) {
  MatVal out;
  out.n = m.n;
  for (int i = 0; i < m.n; ++i) {
    NodeId e[4];
    for (int j = 0; j < m.n; ++j) {
      e[j] = b.Chan(m.rows[j], static_cast<uint16_t>(i));
    }
    out.rows[i] = b.MakeVec(absl::MakeConstSpan(e, m.n));
  }
  return out;
}

MatVal LowerMatrixMul(mtlx::IrBuilder& b, const MatVal& a, const MatVal& bm) {
  MatVal out;
  out.n = a.n;
  for (int i = 0; i < a.n; ++i) {
    NodeId acc = b.Mul(b.Chan(a.rows[i], 0), bm.rows[0]);
    for (int k = 1; k < a.n; ++k) {
      acc = b.Fma(b.Chan(a.rows[i], static_cast<uint16_t>(k)), bm.rows[k], acc);
    }
    out.rows[i] = acc;
  }
  return out;
}

struct Mat4Minors {
  NodeId a[4][4];
  NodeId s[6];
  NodeId c[6];
  NodeId det;
};

Mat4Minors ComputeMat4Minors(mtlx::IrBuilder& b, const MatVal& m) {
  Mat4Minors r;
  for (int i = 0; i < 4; ++i) {
    for (int j = 0; j < 4; ++j) {
      r.a[i][j] = b.Chan(m.rows[i], static_cast<uint16_t>(j));
    }
  }
  auto det2 = [&](int r0, int r1, int c0, int c1) {
    return b.Sub(b.Mul(r.a[r0][c0], r.a[r1][c1]),
                 b.Mul(r.a[r1][c0], r.a[r0][c1]));
  };
  r.s[0] = det2(0, 1, 0, 1);
  r.s[1] = det2(0, 1, 0, 2);
  r.s[2] = det2(0, 1, 0, 3);
  r.s[3] = det2(0, 1, 1, 2);
  r.s[4] = det2(0, 1, 1, 3);
  r.s[5] = det2(0, 1, 2, 3);
  r.c[5] = det2(2, 3, 2, 3);
  r.c[4] = det2(2, 3, 1, 3);
  r.c[3] = det2(2, 3, 1, 2);
  r.c[2] = det2(2, 3, 0, 3);
  r.c[1] = det2(2, 3, 0, 2);
  r.c[0] = det2(2, 3, 0, 1);
  r.det = b.Add(b.Sub(b.Add(b.Sub(b.Mul(r.s[0], r.c[5]), b.Mul(r.s[1], r.c[4])),
                            b.Mul(r.s[2], r.c[3])),
                      b.Sub(b.Mul(r.s[4], r.c[1]), b.Mul(r.s[3], r.c[2]))),
                b.Mul(r.s[5], r.c[0]));
  return r;
}

NodeId LowerMatrixDet(mtlx::IrBuilder& b, const MatVal& m) {
  if (m.n == 3) {
    NodeId c0 = b.Emit(mtlx::Op::Cross, {m.rows[1], m.rows[2]});
    return b.Emit(mtlx::Op::Dot, {m.rows[0], c0}, 3);
  }
  return ComputeMat4Minors(b, m).det;
}

MatVal LowerMatrixInverse(mtlx::IrBuilder& b, const MatVal& m) {
  MatVal out;
  out.n = m.n;
  if (m.n == 3) {
    NodeId c0 = b.Emit(mtlx::Op::Cross, {m.rows[1], m.rows[2]});
    NodeId c1 = b.Emit(mtlx::Op::Cross, {m.rows[2], m.rows[0]});
    NodeId c2 = b.Emit(mtlx::Op::Cross, {m.rows[0], m.rows[1]});
    // `Op::Div` uses `MxSafeDiv`, returning 0 for singular matrices (`det ==
    // 0`).
    NodeId inv_det = b.Div(b.One(), b.Emit(mtlx::Op::Dot, {m.rows[0], c0}, 3));
    for (int i = 0; i < 3; ++i) {
      uint16_t ci = static_cast<uint16_t>(i);
      out.rows[i] =
          b.Mul(b.Rgb(b.Chan(c0, ci), b.Chan(c1, ci), b.Chan(c2, ci)), inv_det);
    }
    return out;
  }
  Mat4Minors d = ComputeMat4Minors(b, m);
  NodeId inv_det = b.Div(b.One(), d.det);
  auto cof3 = [&](NodeId x0, NodeId y0, NodeId x1, NodeId y1, NodeId x2,
                  NodeId y2) {
    return b.Add(b.Sub(b.Mul(x0, y0), b.Mul(x1, y1)), b.Mul(x2, y2));
  };
  auto row = [&](NodeId e0, NodeId e1, NodeId e2, NodeId e3) {
    return b.Mul(b.MakeVec({e0, e1, e2, e3}), inv_det);
  };
  out.rows[0] =
      row(cof3(d.a[1][1], d.c[5], d.a[1][2], d.c[4], d.a[1][3], d.c[3]),
          b.Neg(cof3(d.a[0][1], d.c[5], d.a[0][2], d.c[4], d.a[0][3], d.c[3])),
          cof3(d.a[3][1], d.s[5], d.a[3][2], d.s[4], d.a[3][3], d.s[3]),
          b.Neg(cof3(d.a[2][1], d.s[5], d.a[2][2], d.s[4], d.a[2][3], d.s[3])));
  out.rows[1] =
      row(b.Neg(cof3(d.a[1][0], d.c[5], d.a[1][2], d.c[2], d.a[1][3], d.c[1])),
          cof3(d.a[0][0], d.c[5], d.a[0][2], d.c[2], d.a[0][3], d.c[1]),
          b.Neg(cof3(d.a[3][0], d.s[5], d.a[3][2], d.s[2], d.a[3][3], d.s[1])),
          cof3(d.a[2][0], d.s[5], d.a[2][2], d.s[2], d.a[2][3], d.s[1]));
  out.rows[2] =
      row(cof3(d.a[1][0], d.c[4], d.a[1][1], d.c[2], d.a[1][3], d.c[0]),
          b.Neg(cof3(d.a[0][0], d.c[4], d.a[0][1], d.c[2], d.a[0][3], d.c[0])),
          cof3(d.a[3][0], d.s[4], d.a[3][1], d.s[2], d.a[3][3], d.s[0]),
          b.Neg(cof3(d.a[2][0], d.s[4], d.a[2][1], d.s[2], d.a[2][3], d.s[0])));
  out.rows[3] =
      row(b.Neg(cof3(d.a[1][0], d.c[3], d.a[1][1], d.c[1], d.a[1][2], d.c[0])),
          cof3(d.a[0][0], d.c[3], d.a[0][1], d.c[1], d.a[0][2], d.c[0]),
          b.Neg(cof3(d.a[3][0], d.s[3], d.a[3][1], d.s[1], d.a[3][2], d.s[0])),
          cof3(d.a[2][0], d.s[3], d.a[2][1], d.s[1], d.a[2][2], d.s[0]));
  return out;
}

MatVal LowerMatrixInput(ScopeLowerState& scope, const ScopedNode& node,
                        const std::string& input_name) {
  ProgramLowerState& ps = scope.prog_state;
  ResolvedInput r =
      ForwardResolved(ps.resolver, ResolveInput(ps.resolver, node, input_name));
  if (r.kind == ResolvedInput::Connected) {
    return LowerMatrixNode(scope, r.upstream, r.output_name);
  }
  auto fallback_identity = [&] {
    int n = InputType(ps.resolver, node.node, input_name) == "matrix44" ? 4 : 3;
    return IdentityMatrix(scope.b, n);
  };
  if (r.kind != ResolvedInput::Value) return fallback_identity();
  const std::string& t = r.elem->getType();
  if (t != "matrix33" && t != "matrix44") return fallback_identity();
  int dim = t == "matrix44" ? 4 : 3;
  MatVal out;
  out.n = dim;
  bool is_authored = IsAuthoredInput(ps, r.elem);
  if (is_authored) {
    if (auto it = ps.authored_param_matrix.find(r.elem.get());
        it != ps.authored_param_matrix.end()) {
      for (int i = 0; i < dim; ++i) {
        out.rows[i] = MaterializeAuthored(scope.b, it->second[i]);
      }
      return out;
    }
  }
  mx::ValuePtr val = r.elem->getValue();
  if (!val) return IdentityMatrix(scope.b, dim);
  auto for_each_row = [&](auto&& fn) {
    if (dim == 4) {
      mx::Matrix44 m = val->asA<mx::Matrix44>();
      for (int i = 0; i < 4; ++i) fn(i, {m[i][0], m[i][1], m[i][2], m[i][3]});
    } else {
      mx::Matrix33 m = val->asA<mx::Matrix33>();
      for (int i = 0; i < 3; ++i) fn(i, {m[i][0], m[i][1], m[i][2]});
    }
  };
  if (is_authored) {
    std::array<AuthoredParam, 4> rows{};
    for_each_row([&](int i, std::initializer_list<float> row) {
      rows[i] = RecordAuthoredTuple(scope.b, row);
      out.rows[i] = MaterializeAuthored(scope.b, rows[i]);
    });
    ps.authored_param_matrix.emplace(r.elem.get(), rows);
    RecordParamBinding(ps, r.elem.get(), absl::MakeConstSpan(rows.data(), dim));
    return out;
  }
  for_each_row([&](int i, std::initializer_list<float> row) {
    out.rows[i] = EmitConstTuple(scope.b, row);
  });
  return out;
}

MatVal LowerMatrixNode(ScopeLowerState& scope, const ScopedNode& node,
                       const std::string& output_name) {
  NodeOutKey key{node.frame, node.node.get(), output_name};
  if (auto it = scope.node_matrix_val.find(key);
      it != scope.node_matrix_val.end()) {
    return it->second;
  }
  ProgramLowerState& ps = scope.prog_state;
  int n = node.node->getType() == "matrix44" ? 4 : 3;
  const std::string& cat = NodeCategory(ps.resolver, node.node);
  MatVal res;
  res.n = n;
  if (cat == "creatematrix") {
    // The rows of a 4x4 matrix are either `vector4` or `vector3` values, which
    // are extended by the fourth column of the identity.
    bool extend =
        n == 4 && InputType(ps.resolver, node.node, "in1") != "vector4";
    for (int i = 0; i < n; ++i) {
      NodeId row = LowerInputExpr(scope, node, "in" + std::to_string(i + 1));
      res.rows[i] =
          extend ? scope.b.Vec4(row, i == 3 ? scope.b.One() : scope.b.Zero())
                 : row;
    }
  } else if (cat == "transpose") {
    res = LowerMatrixTranspose(scope.b, LowerMatrixInput(scope, node, "in"));
  } else if (cat == "invertmatrix") {
    res = LowerMatrixInverse(scope.b, LowerMatrixInput(scope, node, "in"));
  } else if (cat == "add" || cat == "subtract") {
    MatVal m1 = LowerMatrixInput(scope, node, "in1");
    mtlx::Op op = cat == "add" ? mtlx::Op::Add : mtlx::Op::Sub;
    if (InputType(ps.resolver, node.node, "in2") == "float") {
      NodeId s = LowerInputExpr(scope, node, "in2");
      for (int i = 0; i < n; ++i)
        res.rows[i] = scope.b.Emit(op, {m1.rows[i], s});
    } else {
      MatVal m2 = LowerMatrixInput(scope, node, "in2");
      for (int i = 0; i < n; ++i) {
        res.rows[i] = scope.b.Emit(op, {m1.rows[i], m2.rows[i]});
      }
    }
  } else if (cat == "multiply" || cat == "divide") {
    MatVal m1 = LowerMatrixInput(scope, node, "in1");
    MatVal m2 = LowerMatrixInput(scope, node, "in2");
    if (cat == "divide") m2 = LowerMatrixInverse(scope.b, m2);
    res = LowerMatrixMul(scope.b, m1, m2);
  } else if (cat == "ifgreater" || cat == "ifgreatereq" || cat == "ifequal") {
    NodeId cond = LowerIfCondition(scope, node, cat);
    if (scope.b.IsOne(cond) || scope.b.IsZero(cond)) {
      res = LowerMatrixInput(scope, node, scope.b.IsOne(cond) ? "in1" : "in2");
    } else {
      MatVal m1 = LowerMatrixInput(scope, node, "in1"),
             m2 = LowerMatrixInput(scope, node, "in2");
      for (int i = 0; i < n; ++i) {
        res.rows[i] = scope.b.Select(cond, m1.rows[i], m2.rows[i]);
      }
    }
  } else {
    WarnUnsupported(ps, "Unsupported MaterialX matrix node category '" + cat +
                            "'; using identity.");
    res = IdentityMatrix(scope.b, n);
  }

  scope.node_matrix_val[std::move(key)] = res;
  return res;
}

NodeId WrapTexcoordAxis(mtlx::IrBuilder& b, NodeId c, AddressMode mode) {
  if (mode == AddressMode::Periodic) return b.Emit(mtlx::Op::Fract, {c});
  if (mode == AddressMode::Mirror) {
    NodeId f = b.Emit(mtlx::Op::Fract, {b.Mul(c, b.Const(0.5))});
    return b.Sub(b.One(), b.Emit(mtlx::Op::Abs,
                                 {b.Sub(b.Mul(f, b.Const(2.0)), b.One())}));
  }
  return c;
}

// Lowers an `<image>` node into a symbolic `Op::Image` referencing
// `prog_state.images[imm]`, with UV axis wrapping and V-flip already lowered.
NodeId LowerImage(ScopeLowerState& scope, const ScopedNode& node) {
  ProgramLowerState& ps = scope.prog_state;
  mx::ValueElementPtr file_in = GetValueInput(ps.resolver, node, "file");
  if (!file_in || file_in->getValueString().empty()) {
    return LowerInputExpr(scope, node, "default");
  }

  const std::string& type = node.node->getType();
  AddressMode u_mode = ParseAddressMode(
      GetStringInput(ps.resolver, node, "uaddressmode", "periodic"));
  AddressMode v_mode = ParseAddressMode(
      GetStringInput(ps.resolver, node, "vaddressmode", "periodic"));
  using OobMode = SymbolicImage::OobMode;
  OobMode u_oob = ToOobMode(u_mode), v_oob = ToOobMode(v_mode);
  bool mixed_wrap =
      u_mode != v_mode || u_oob != OobMode::None || v_oob != OobMode::None;
  if (!GetStringInput(ps.resolver, node, "layer").empty()) {
    WarnUnsupported(
        ps, "Unsupported MaterialX image 'layer'; reading default layer.");
  }
  if (!GetStringInput(ps.resolver, node, "framerange").empty()) {
    WarnUnsupported(
        ps, "Unsupported MaterialX image 'framerange'; reading static file.");
  }

  TextureKey key;
  key.filename =
      ArGetResolver().Resolve(file_in->getValueString()).GetPathString();
  // Keep raw filename when unresolved so `TextureCache::Preload` logs missing
  // files (`TF_WARN`) and `<UDIM>` tiles (`TF_DEBUG(HDMITSUBA_MATERIAL)`).
  if (key.filename.empty()) key.filename = file_in->getValueString();
  // Images load raw: like MaterialX, an image without a color space is in the
  // working color space, while `key.color_space` converts all others at load
  // time in `TextureCache`.
  key.raw = true;
  if (type == "color3" || type == "color4") {
    std::string cs = file_in->getActiveColorSpace();
    if (cs.empty()) {
      mx::InputPtr img_file = node.node->getInput("file");
      cs = img_file ? img_file->getActiveColorSpace()
                    : node.node->getActiveColorSpace();
    }
    key.color_space = ResolveSourceColorSpace(ps, cs).GetString();
  }
  if (type == "float") key.channel = 0;
  // Mitsuba's `bitmap` supports a single `wrap_mode`; mixed or out-of-bounds
  // (`"constant"` / `"black"`) address modes clamp at the border and remap UVs
  // explicitly below.
  key.wrap_mode = (mixed_wrap || u_mode == AddressMode::Clamp) ? "clamp"
                  : u_mode == AddressMode::Mirror              ? "mirror"
                                                               : "repeat";
  key.filter_type =
      GetStringInput(ps.resolver, node, "filtertype", "linear") == "closest"
          ? "nearest"
          : "bilinear";

  NodeId def_tc = scope.b.GeomUV();
  NodeId tc = LowerInputExpr(scope, node, "texcoord", def_tc);
  NodeId def_val = LowerInputExpr(scope, node, "default");
  bool default_uv = !mixed_wrap && tc == def_tc;

  SymbolicImage img{std::move(key), IsFourChannelType(type), type == "vector2",
                    u_oob, v_oob};
  auto it = std::find(ps.images.begin(), ps.images.end(), img);
  if (it == ps.images.end()) {
    if (ps.images.size() >= mtlx::kMaxImm) {
      throw std::runtime_error("materialx: too many texture inputs");
    }
    it = ps.images.insert(ps.images.end(), std::move(img));
  }
  uint16_t idx = static_cast<uint16_t>(it - ps.images.begin());
  uint8_t ch = TypeChannels(type);
  mtlx::IrBuilder& b = scope.b;
  if (default_uv) {
    return b.Emit(mtlx::Op::Image, {def_val}, idx, ch);
  }
  NodeId u = b.Chan(tc, 0), v = b.Chan(tc, 1);
  if (mixed_wrap) {
    u = WrapTexcoordAxis(b, u, u_mode);
    v = WrapTexcoordAxis(b, v, v_mode);
  }
  return b.Emit(mtlx::Op::Image, {u, b.Sub(b.One(), v), def_val}, idx, ch);
}

NodeId LowerHeightToNormal(ScopeLowerState& scope, const ScopedNode& node) {
  NodeId scale = LowerInputExpr(scope, node, "scale", scope.b.One());
  if (scope.b.IsZero(scale)) return scope.b.ConstRgb(0.5, 0.5, 1.0);

  // Lower `in` (and `texcoord` if non-default) into an isolated `Region` with
  // its own `ScopeLowerState` so `Op::HeightToNormal` can evaluate the subgraph
  // at perturbed surface interactions. Uniform subexpressions are hoisted back
  // into the shared uniform band by `PruneAndSchedule`.
  mtlx::Region reg;
  ScopeLowerState reg_scope(scope.prog_state, reg);
  NodeId h = reg_scope.b.Chan(LowerInputExpr(reg_scope, node, "in"), 0);
  if (!reg_scope.b.IsVarying(h)) return scope.b.ConstRgb(0.5, 0.5, 1.0);

  NodeId def_tc = reg_scope.b.GeomUV();
  NodeId tc = LowerInputExpr(reg_scope, node, "texcoord", def_tc);
  reg.height_root = h;
  reg.tc_root = tc != def_tc ? tc : kInvalidNode;

  ProgramLowerState& ps = scope.prog_state;
  if (ps.prog.regions.size() >= mtlx::kMaxImm) {
    throw std::runtime_error("materialx: too many heighttonormal nodes");
  }
  uint16_t reg_idx = static_cast<uint16_t>(ps.prog.regions.size());
  ps.prog.regions.push_back(std::move(reg));
  return scope.b.Emit(mtlx::Op::HeightToNormal, {scale}, reg_idx);
}

std::optional<NodeId> LowerChannelNode(ScopeLowerState& scope,
                                       const ScopedNode& node,
                                       const std::string& cat,
                                       const std::string& type) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  GraphResolver& r = scope.prog_state.resolver;
  if (cat == "constant") return in("value");
  if (cat == "dot") return in("in");
  if (cat == "extract") {
    int idx = ConstIntInput(scope, node, "index").value_or(0);
    std::string_view in_type = InputType(r, node.node, "in");
    if (in_type == "matrix33" || in_type == "matrix44") {
      MatVal mat = LowerMatrixInput(scope, node, "in");
      return mat.rows[std::clamp(idx, 0, mat.n - 1)];
    }
    return b.Chan(in("in"), static_cast<uint16_t>(
                                std::clamp(idx, 0, TypeChannels(in_type) - 1)));
  }
  if (cat == "combine2") {
    NodeId i1 = in("in1"), i2 = in("in2");
    if (!IsFourChannelType(type)) return b.Vec2(i1, i2);
    // A 3-channel value and a float, or two `vector2` values.
    if (InputType(r, node.node, "in1") != "vector2") return b.Vec4(i1, i2);
    return b.MakeVec(
        {b.Chan(i1, 0), b.Chan(i1, 1), b.Chan(i2, 0), b.Chan(i2, 1)});
  }
  if (cat == "combine3") {
    return b.MakeVec({in("in1"), in("in2"), in("in3")});
  }
  if (cat == "combine4") {
    return b.MakeVec({in("in1"), in("in2"), in("in3"), in("in4")});
  }
  return std::nullopt;
}

std::optional<NodeId> LowerMathNode(ScopeLowerState& scope,
                                    const ScopedNode& node,
                                    const std::string& cat) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  GraphResolver& r = scope.prog_state.resolver;
  if (cat == "multiply") {
    NodeId i1, i2;
    if (GetValueInput(r, node, "in2") && !GetValueInput(r, node, "in1")) {
      i2 = in("in2", b.One());
      if (b.IsZero(i2)) return b.Zero();
      i1 = in("in1");
    } else {
      i1 = in("in1");
      if (b.IsZero(i1)) return b.Zero();
      i2 = in("in2", b.One());
    }
    return b.Mul(i1, i2);
  }
  if (cat == "divide") {
    NodeId i1 = in("in1");
    return b.IsZero(i1) ? b.Zero() : b.Div(i1, in("in2", b.One()));
  }
  if (cat == "power") {
    NodeId exp = in("in2", b.One());
    // Skip compiling dead `in1` (and its textures/params) when `exp == 0`.
    if (b.IsZero(exp)) return b.One();
    return b.Emit(mtlx::Op::Pow, {in("in1"), exp});
  }
  if (cat == "mix") {
    return LowerMixVal(
        b, in("mix"), [&] { return in("fg"); }, [&] { return in("bg"); });
  }
  if (cat == "clamp") {
    return b.Emit(mtlx::Op::Clip, {in("in"), in("low"), in("high", b.One())});
  }
  if (cat == "invert") {
    NodeId amt = in("amount", b.One()), x = in("in");
    return b.Sub(amt, x);
  }
  if (cat == "sign") {
    NodeId x = in("in");
    return b.Sub(b.Emit(mtlx::Op::Lt, {b.Zero(), x}),
                 b.Emit(mtlx::Op::Lt, {x, b.Zero()}));
  }
  if (cat == "modulo") {
    NodeId x = in("in1"), y = in("in2", b.One());
    if (b.IsOne(y)) return b.Emit(mtlx::Op::Fract, {x});
    return b.Sub(x, b.Mul(y, b.Emit(mtlx::Op::Floor, {b.Div(x, y)})));
  }
  if (cat == "remap") {
    return LowerLinearRemap(b, in("in"), in("inlow"), in("inhigh", b.One()),
                            in("outlow"), in("outhigh", b.One()));
  }
  return std::nullopt;
}

std::optional<NodeId> LowerLogicNode(ScopeLowerState& scope,
                                     const ScopedNode& node,
                                     const std::string& cat,
                                     const std::string& type) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  if (cat == "ifgreater" || cat == "ifgreatereq" || cat == "ifequal") {
    NodeId cond = LowerIfCondition(scope, node, cat);
    if (type == "boolean") return cond;
    if (b.IsOne(cond)) return in("in1");
    if (b.IsZero(cond)) return in("in2");
    NodeId i1 = in("in1"), i2 = in("in2");
    return b.Select(cond, i1, i2);
  }
  if (cat == "and" || cat == "or") {
    auto to_bool = [&](NodeId e) { return b.Select(e, b.One(), b.Zero()); };
    NodeId b1 = to_bool(in("in1")), b2 = to_bool(in("in2"));
    if (cat == "and") return b.Mul(b1, b2);
    return b.Select(b1, b.One(), b2);
  }
  if (cat == "not") return b.Emit(mtlx::Op::Eq, {in("in"), b.Zero()});
  return std::nullopt;
}

std::optional<NodeId> LowerVectorNode(ScopeLowerState& scope,
                                      const ScopedNode& node,
                                      const std::string& cat) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  ProgramLowerState& ps = scope.prog_state;
  if (cat == "normalize" || cat == "magnitude" || cat == "dotproduct") {
    std::string_view in_type =
        InputType(ps.resolver, node.node, cat == "dotproduct" ? "in1" : "in");
    uint16_t vec_imm = TypeChannels(in_type);
    if (cat == "normalize") {
      return b.Emit(mtlx::Op::Normalize, {in("in")}, vec_imm);
    }
    if (cat == "magnitude") {
      NodeId v = in("in");
      return b.Emit(mtlx::Op::Sqrt, {b.Emit(mtlx::Op::Dot, {v, v}, vec_imm)});
    }
    return b.Emit(mtlx::Op::Dot, {in("in1"), in("in2")}, vec_imm);
  }
  if (cat == "rotate3d") {
    NodeId x = in("in"), amt = in("amount");
    if (b.IsZero(amt)) return x;
    return b.Emit(mtlx::Op::Rotate3D,
                  {x, amt, in("axis", b.ConstRgb(0.0, 1.0, 0.0))});
  }
  if (cat == "normalmap") {
    std::string space = GetStringInput(ps.resolver, node, "space", "tangent");
    if (space != "tangent") {
      WarnUnsupported(ps, "Unsupported MaterialX normalmap space '" + space +
                              "'; evaluating in tangent space.");
    }
    NodeId scale = in("scale", b.One());
    if (b.IsZero(scale)) {
      NodeId n = in("normal", b.GeomNormal());
      return b.IsZero(n) ? b.GeomNormal() : b.Emit(mtlx::Op::Normalize, {n}, 3);
    }
    NodeId args[] = {in("in"), scale, in("normal", b.GeomNormal()),
                     in("tangent", b.GeomTangent()),
                     in("bitangent", b.GeomBitangent())};
    return b.Emit(mtlx::Op::NormalMap, args);
  }
  if (cat == "heighttonormal") return LowerHeightToNormal(scope, node);
  return std::nullopt;
}

std::optional<NodeId> LowerGeomNode(ScopeLowerState& scope,
                                    const ScopedNode& node,
                                    const std::string& cat,
                                    const std::string& type) {
  auto in = BindInputs(scope, node);
  ProgramLowerState& ps = scope.prog_state;
  if (cat == "image") return LowerImage(scope, node);
  if (IsGeomIntrinsic(cat)) {
    return LowerGeomIntrinsic(
        scope, cat, GetStringInput(ps.resolver, node, "space"), type,
        ConstIntInput(scope, node, "index").value_or(0) != 0);
  }
  if (cat == "geompropvalue") {
    std::string p = GetStringInput(ps.resolver, node, "geomprop");
    if (p.empty()) return in("default");
    return LowerGeomProp(scope, p, type, [&] { return in("default"); });
  }
  if (cat == "transformpoint" || cat == "transformvector" ||
      cat == "transformnormal") {
    std::string from = GetStringInput(ps.resolver, node, "fromspace");
    std::string to = GetStringInput(ps.resolver, node, "tospace");
    auto canon_space = [](std::string_view s) {
      return (s.empty() || s == "model") ? std::string_view("object") : s;
    };
    if (canon_space(from) != canon_space(to)) {
      WarnUnsupported(ps, "Unsupported MaterialX space transform '" + cat +
                              "(" + from + "->" + to +
                              ")'; passing input through.");
    }
    return in("in");
  }
  return std::nullopt;
}

std::optional<NodeId> LowerMatrixValueNode(ScopeLowerState& scope,
                                           const ScopedNode& node,
                                           const std::string& cat,
                                           const std::string& type) {
  mtlx::IrBuilder& b = scope.b;
  if (cat == "transformmatrix") {
    // Row vectors are transformed as `v * M`. The last coordinate of a vector
    // with fewer coordinates than the matrix is 1.
    NodeId v = LowerInputExpr(scope, node, "in");
    MatVal mat = LowerMatrixInput(scope, node, "mat");
    NodeId last = type == (mat.n == 4 ? "vector3" : "vector2")
                      ? b.One()
                      : b.Chan(v, static_cast<uint16_t>(mat.n - 1));
    NodeId res = b.Mul(mat.rows[0], b.Chan(v, 0));
    for (int k = 1; k < mat.n; ++k) {
      res = b.Fma(mat.rows[k],
                  k == mat.n - 1 ? last : b.Chan(v, static_cast<uint16_t>(k)),
                  res);
    }
    if (type == "vector2") return b.Vec2(b.Chan(res, 0), b.Chan(res, 1));
    if (type == "vector3" && b.Channels(res) == 4) {
      return b.Rgb(b.Chan(res, 0), b.Chan(res, 1), b.Chan(res, 2));
    }
    return res;
  }
  if (cat == "determinant") {
    return LowerMatrixDet(b, LowerMatrixInput(scope, node, "in"));
  }
  return std::nullopt;
}

std::optional<NodeId> LowerCompositingNode(ScopeLowerState& scope,
                                           const ScopedNode& node,
                                           const std::string& cat) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  if (cat == "plus" || cat == "minus" || cat == "difference" ||
      cat == "screen" || cat == "burn" || cat == "dodge") {
    NodeId fg = in("fg"), bg = in("bg"), m = in("mix", b.One());
    // Like MaterialX, burn and dodge are 0 where they divide by 0.
    if (cat == "burn" || cat == "dodge") {
      NodeId denom = cat == "burn" ? fg : b.Sub(b.One(), fg);
      NodeId blend = cat == "burn"
                         ? b.Sub(b.One(), b.Div(b.Sub(b.One(), bg), denom))
                         : b.Div(bg, denom);
      return b.Select(b.Emit(mtlx::Op::Lt, {b.Emit(mtlx::Op::Abs, {denom}),
                                            b.Const(mtlx::kFloatEps)}),
                      b.Zero(), b.Mix(blend, bg, m));
    }
    NodeId blend = cat == "plus"    ? b.Add(bg, fg)
                   : cat == "minus" ? b.Sub(bg, fg)
                   : cat == "difference"
                       ? b.Emit(mtlx::Op::Abs, {b.Sub(bg, fg)})
                   : b.IsOne(fg) ? b.One()
                                 : b.Fma(b.Sub(b.One(), bg), fg, bg);
    return b.Mix(blend, bg, m);
  }
  if (cat == "inside") return b.Mul(in("in"), in("mask", b.One()));
  if (cat == "outside") return b.Mul(in("in"), b.Sub(b.One(), in("mask")));
  if (cat == "premult" || cat == "unpremult") {
    NodeId in_e = in("in");
    NodeId a = b.Chan(in_e, 3);
    NodeId rgb_scaled = b.Emit(cat == "premult" ? mtlx::Op::Mul : mtlx::Op::Div,
                               {in_e, a}, 0, 3);
    return b.Vec4(rgb_scaled, a);
  }
  if (cat == "over" || cat == "in" || cat == "out" || cat == "mask" ||
      cat == "matte" || cat == "disjointover") {
    NodeId fg = in("fg"), bg = in("bg");
    NodeId fa = b.Chan(fg, 3), ba = b.Chan(bg, 3);
    NodeId composite;
    if (cat == "over") {
      composite = b.Add(fg, b.Mul(bg, b.Sub(b.One(), fa)));
    } else if (cat == "in") {
      composite = b.Mul(fg, ba);
    } else if (cat == "out") {
      composite = b.Mul(fg, b.Sub(b.One(), ba));
    } else if (cat == "mask") {
      composite = b.Mul(bg, fa);
    } else if (cat == "matte") {
      composite = b.Add(b.Mul(fg, fa), b.Mul(bg, b.Sub(b.One(), fa)));
      composite = b.Vec4(composite, b.Add(fa, b.Mul(ba, b.Sub(b.One(), fa))));
    } else {
      composite = b.Select(
          b.Emit(mtlx::Op::Le, {b.Add(fa, ba), b.One()}), b.Add(fg, bg),
          b.Select(
              b.Emit(mtlx::Op::Lt,
                     {b.Emit(mtlx::Op::Abs, {ba}), b.Const(mtlx::kFloatEps)}),
              b.Zero(), b.Add(fg, b.Mul(bg, b.Div(b.Sub(b.One(), fa), ba)))));
      composite =
          b.Vec4(composite, b.Emit(mtlx::Op::Min, {b.Add(fa, ba), b.One()}));
    }
    return b.Mix(composite, bg, in("mix", b.One()));
  }
  if (cat == "ramplr" || cat == "ramptb" || cat == "splitlr" ||
      cat == "splittb") {
    bool lr = (cat == "ramplr" || cat == "splitlr");
    NodeId v0 = in(lr ? "valuer" : "valuet"), v1 = in(lr ? "valuel" : "valueb");
    NodeId tc = in("texcoord", b.GeomUV());
    NodeId tc_comp = b.Chan(tc, lr ? 0 : 1);
    if (cat == "ramplr" || cat == "ramptb") {
      return b.Mix(v0, v1, b.Clip01(tc_comp));
    }
    return b.Select(b.Emit(mtlx::Op::Le, {in("center", b.Const(0.5)), tc_comp}),
                    v0, v1);
  }
  return std::nullopt;
}

std::optional<NodeId> LowerColorPbrNode(ScopeLowerState& scope,
                                        const ScopedNode& node,
                                        const std::string& cat,
                                        const std::string& type,
                                        const std::string& output_name) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  GraphResolver& r = scope.prog_state.resolver;
  if (cat == "rgbtohsv" || cat == "hsvtorgb") {
    return b.Emit(cat == "rgbtohsv" ? mtlx::Op::RgbToHsv : mtlx::Op::HsvToRgb,
                  {in("in")}, 0, type == "color4" ? 4 : 3);
  }
  if (cat == "luminance") {
    // The luminance of a gray value is the value itself, which keeps e.g. the
    // default `opacity` color of `standard_surface` a constant 1.
    NodeId in_e = in("in");
    ResolvedInput cr = ResolveInput(r, node, "lumacoeffs");
    bool has_coeffs =
        cr.kind != ResolvedInput::None &&
        !(cr.kind == ResolvedInput::Value &&
          cr.elem->getParent() == GetNodeInfo(r, node.node).nodedef);
    if (!has_coeffs && b.IsScalar(in_e)) return in_e;
    NodeId lum =
        b.Emit(mtlx::Op::Dot,
               {in_e, has_coeffs ? LowerResolvedInput(scope, cr, b.Zero())
                                 : b.ConstRgb(0.2722287, 0.6740818, 0.0536895)},
               3);
    return type == "color4" ? b.Vec4(lum, b.Chan(in_e, 3)) : lum;
  }
  if (cat == "blackbody") {
    return b.Emit(mtlx::Op::Blackbody, {in("temperature", b.Const(5000.0))});
  }
  if (cat == "roughness_anisotropy") {
    NodeId rough = b.Clip01(in("roughness"));
    NodeId r2 = b.Emit(mtlx::Op::Clip, {b.Mul(rough, rough),
                                        b.Const(mtlx::kFloatEps), b.One()});
    NodeId aspect = b.Emit(
        mtlx::Op::Sqrt,
        {b.Sub(b.One(), b.Emit(mtlx::Op::Clip,
                               {in("anisotropy"), b.Zero(), b.Const(0.98)}))});
    if (b.IsOne(aspect)) return r2;
    return b.Vec2(b.Emit(mtlx::Op::Min, {b.Div(r2, aspect), b.One()}),
                  b.Mul(r2, aspect));
  }
  if (cat == "roughness_dual") {
    NodeId rough = in("roughness");
    if (b.IsScalar(rough)) {
      return b.Emit(mtlx::Op::Clip,
                    {b.Mul(rough, rough), b.Const(mtlx::kFloatEps), b.One()});
    }
    NodeId rx = b.Chan(rough, 0);
    NodeId ry = b.Select(b.Emit(mtlx::Op::Lt, {b.Chan(rough, 1), b.Zero()}), rx,
                         b.Chan(rough, 1));
    return b.Vec2(b.Emit(mtlx::Op::Clip,
                         {b.Mul(rx, rx), b.Const(mtlx::kFloatEps), b.One()}),
                  b.Emit(mtlx::Op::Clip,
                         {b.Mul(ry, ry), b.Const(mtlx::kFloatEps), b.One()}));
  }
  if (cat == "artistic_ior") {
    NodeId g = in("edge_color");
    if (b.IsZero(g) && output_name == "extinction") return b.Zero();
    NodeId rv =
        b.Emit(mtlx::Op::Clip, {in("reflectivity"), b.Zero(), b.Const(0.99)});
    if (b.IsOne(g)) {
      NodeId inv = b.Div(b.One(), b.Add(b.One(), rv));
      return output_name != "extinction"
                 ? b.Mul(b.Sub(b.One(), rv), inv)
                 : b.Mul(b.Mul(b.Const(2.0), b.Emit(mtlx::Op::Sqrt, {rv})),
                         inv);
    }
    NodeId r_sqrt = b.Emit(mtlx::Op::Sqrt, {rv});
    if (b.IsZero(g)) {
      return b.Div(b.Add(b.One(), r_sqrt), b.Sub(b.One(), r_sqrt));
    }
    NodeId eta =
        b.Mix(b.Div(b.Sub(b.One(), rv), b.Add(b.One(), rv)),
              b.Div(b.Add(b.One(), r_sqrt), b.Sub(b.One(), r_sqrt)), g);
    if (output_name != "extinction") return eta;
    NodeId np1 = b.Add(eta, b.One()), nm1 = b.Sub(eta, b.One());
    return b.Emit(mtlx::Op::Sqrt,
                  {b.Div(b.Sub(b.Mul(b.Mul(np1, np1), rv), b.Mul(nm1, nm1)),
                         b.Sub(b.One(), rv))});
  }
  if (cat == "chiang_hair_roughness") {
    auto clip_in = [&](const char* name, double def) {
      return b.Emit(mtlx::Op::Clip,
                    {in(name, b.Const(def)), b.Const(1e-3), b.One()});
    };
    NodeId lr = clip_in("longitudinal", 0.1), ar = clip_in("azimuthal", 0.2);
    NodeId v_sqrt = b.Add(
        b.Add(b.Mul(b.Const(0.726), lr), b.Mul(b.Const(0.812), b.Mul(lr, lr))),
        b.Mul(b.Const(3.7), b.Emit(mtlx::Op::Pow, {lr, b.Const(20.0)})));
    if (output_name == "roughness_TT" || output_name == "roughness_TRT") {
      bool is_tt = output_name == "roughness_TT";
      v_sqrt = b.Mul(v_sqrt, in(is_tt ? "scale_TT" : "scale_TRT",
                                b.Const(is_tt ? 0.5 : 2.0)));
    }
    NodeId s = b.Add(
        b.Add(b.Mul(b.Const(0.265), ar), b.Mul(b.Const(1.194), b.Mul(ar, ar))),
        b.Mul(b.Const(5.372), b.Emit(mtlx::Op::Pow, {ar, b.Const(22.0)})));
    return b.Vec2(b.Mul(v_sqrt, v_sqrt), s);
  }
  if (cat == "chiang_hair_absorption_from_color") {
    NodeId c =
        b.Emit(mtlx::Op::Clip, {in("color", b.One()), b.Const(1e-3), b.One()});
    NodeId bv = in("azimuthal_roughness", b.Const(0.2));
    NodeId b_fac = b.Const(0.245);
    for (double coeff : {5.574, -10.73, 2.532, -0.215, 5.969}) {
      b_fac = b.Fma(bv, b_fac, b.Const(coeff));
    }
    NodeId sigma = b.Div(b.Emit(mtlx::Op::Log, {c}), b_fac);
    return b.Mul(sigma, sigma);
  }
  if (cat == "deon_hair_absorption_from_melanin") {
    NodeId log_conc = b.Emit(
        mtlx::Op::Log,
        {b.Emit(mtlx::Op::Max,
                {b.Sub(b.One(), in("melanin_concentration", b.Const(0.25))),
                 b.Const(1e-4)})});
    NodeId pigment = LowerMixVal(
        b, in("melanin_redness", b.Const(0.5)),
        [&] {
          return b.Emit(mtlx::Op::Log,
                        {in("pheomelanin_color",
                            b.ConstRgb(0.829444, 0.67032, 0.349938))});
        },
        [&] {
          return b.Emit(mtlx::Op::Log,
                        {in("eumelanin_color",
                            b.ConstRgb(0.657704, 0.498077, 0.254107))});
        });
    return b.Emit(mtlx::Op::Max, {b.Mul(log_conc, pigment), b.Zero()});
  }
  return std::nullopt;
}

std::optional<NodeId> LowerNoiseNode(ScopeLowerState& scope,
                                     const ScopedNode& node,
                                     const std::string& cat,
                                     const std::string& type) {
  std::string_view noise = cat;
  bool is_3d = absl::ConsumeSuffix(&noise, "3d");
  if ((!is_3d && !absl::ConsumeSuffix(&noise, "2d")) ||
      (noise != "cellnoise" && noise != "worleynoise" && noise != "noise" &&
       noise != "fractal")) {
    return std::nullopt;
  }
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;
  uint16_t imm = mtlx::PackNoiseImm(is_3d, type != "float");
  NodeId coord =
      is_3d ? in("position", MeshAttr(scope, "__p_object", 3, b.GeomPos()))
            : in("texcoord", b.GeomUV());
  if (noise == "cellnoise") {
    return b.Emit(mtlx::Op::CellNoise, {coord}, imm);
  }
  if (noise == "worleynoise") {
    NodeId jitter = in("jitter", b.One()), style = in("style");
    uint8_t ch = TypeChannels(type);
    if (auto style_val = b.ConstScalar(style);
        style_val && std::round(*style_val) != 1.0) {
      return b.Emit(mtlx::Op::Worley, {coord, jitter},
                    static_cast<uint16_t>(imm | mtlx::kWorleyDistanceOnly), ch);
    }
    return b.Emit(mtlx::Op::Worley, {coord, jitter, style}, imm, ch);
  }
  bool is_noise = noise == "noise";
  NodeId lac = kInvalidNode, dim = kInvalidNode, dyn_oct = kInvalidNode;
  std::optional<int> oct;
  if (!is_noise) {
    lac = in("lacunarity", b.Const(2.0));
    dim = in("diminish", b.Const(0.5));
    dyn_oct = in("octaves");
    if (auto d = b.ConstScalar(dyn_oct)) {
      oct = static_cast<int>(
          std::clamp<double>(*d, 0.0, mtlx::kMaxFractalOctaves));
    }
  }
  auto eval_one = [&](bool vec3, NodeId p, uint8_t ch = 0) {
    if (is_noise) {
      return b.Emit(mtlx::Op::Noise, {p}, mtlx::PackNoiseImm(is_3d, vec3), ch);
    }
    if (oct) {
      return b.Emit(
          mtlx::Op::Fractal, {p, lac, dim},
          mtlx::PackNoiseImm(is_3d, vec3, static_cast<uint16_t>(*oct)), ch);
    }
    NodeId args[] = {p, lac, dim, dyn_oct};
    return b.Emit(mtlx::Op::Fractal, args,
                  mtlx::PackNoiseImm(is_3d, vec3, mtlx::kFractalDynamicOctaves),
                  ch);
  };
  auto offset_coord = [&]() {
    constexpr double kNoiseOffset[3] = {19.0, 73.0, 29.0};
    constexpr double kFractalOffset[3] = {19.0, 193.0, 17.0};
    const double* off = is_noise ? kNoiseOffset : kFractalOffset;
    if (is_3d) return b.Add(coord, b.ConstRgb(off[0], off[1], off[2]));
    return b.Add(coord, b.Vec2(b.Const(off[0]), b.Const(off[1])));
  };
  NodeId res;
  if (IsFourChannelType(type)) {
    // Like MaterialX, a fourth channel is scalar noise at an offset.
    res = b.Vec4(eval_one(true, coord), eval_one(false, offset_coord()));
  } else if (!is_noise && type == "vector2") {
    // Like MaterialX, `vector2` fractals are two scalar fractals.
    res = b.Vec2(eval_one(false, coord), eval_one(false, offset_coord()));
  } else {
    uint8_t ch = type == "vector2" ? 2 : 0;
    res = eval_one(type != "float", coord, ch);
  }
  res = b.Mul(res, in("amplitude", b.One()));
  return is_noise ? b.Add(res, in("pivot")) : res;
}

// Fast-path and native overrides that must intercept stdlib `NodeGraph`
// implementations before `graph_impl` expansion.
std::optional<NodeId> TryLowerBeforeGraphImpl(ScopeLowerState& scope,
                                              const ScopedNode& node,
                                              const std::string& cat,
                                              const std::string& type) {
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;

  // Fast path for `range` with unit gamma, collapsing `abs + pow + sign + mul`
  // (e.g. default `range` nodes inside `NG_unifiednoise*`) to a linear remap.
  if (cat == "range" && b.IsOne(in("gamma", b.One()))) {
    NodeId ilo = in("inlow"), ihi = in("inhigh", b.One()), olo = in("outlow"),
           ohi = in("outhigh", b.One());
    NodeId res = LowerLinearRemap(b, in("in"), ilo, ihi, olo, ohi);
    NodeId doclamp = in("doclamp");
    if (b.IsZero(doclamp)) return res;
    return b.Select(doclamp, b.Emit(mtlx::Op::Clip, {res, olo, ohi}), res);
  }
  if (cat == "smoothstep") {
    // Handle before `graph_impl` expansion so multi-channel `NG_smoothstep_*`
    // stays vectorized. Like OSL, a step function at `low` if `low >= high`.
    NodeId lo = in("low"), hi = in("high", b.One()), x = in("in");
    NodeId t = b.Div(b.Sub(x, lo), b.Sub(hi, lo));
    return b.Select(
        b.Emit(mtlx::Op::Lt, {x, lo}), b.Zero(),
        b.Select(b.Emit(mtlx::Op::Le, {hi, x}), b.One(),
                 b.Mul(b.Mul(t, t), b.Fma(b.Const(-2.0), t, b.Const(3.0)))));
  }
  if (cat == "hsvadjust") {
    NodeId amt = in("amount", b.ConstRgb(0.0, 1.0, 1.0));
    if (auto v = b.ConstValue(amt);
        v && (*v)[0] == 0.0 && (*v)[1] == 1.0 && (*v)[2] == 1.0) {
      return in("in");
    }
  }
  if (cat == "contrast" && b.IsOne(in("amount", b.One()))) {
    return in("in");
  }
  // Fast-path safe no-op, scalar-broadcast, and narrowing `ND_convert_*`
  // before `stdlib_ng.mtlx` expands them into `separate` + `combine`.
  if (cat == "convert") {
    std::string_view in_type =
        InputType(scope.prog_state.resolver, node.node, "in");
    if (IsValueType(in_type) && IsValueType(type) &&
        !(in_type == "integer" && type == "boolean")) {
      uint8_t in_ch = TypeChannels(in_type), out_ch = TypeChannels(type);
      if (in_ch == out_ch || in_ch == 1) return in("in");
      if (in_ch > out_ch) {
        NodeId v = in("in");
        if (b.Channels(v) <= out_ch) return v;
        if (out_ch == 3) {
          return b.Rgb(b.Chan(v, 0), b.Chan(v, 1), b.Chan(v, 2));
        }
        return b.Vec2(b.Chan(v, 0), b.Chan(v, 1));
      }
    }
  }
  return LowerNoiseNode(scope, node, cat, type);
}

NodeId LowerNodeOutputExpr(ScopeLowerState& scope, const ScopedNode& node,
                           const std::string& output_name) {
  ProgramLowerState& ps = scope.prog_state;
  const std::string& cat = NodeCategory(ps.resolver, node.node);
  const std::string& type = node.node->getType();
  auto in = BindInputs(scope, node);
  mtlx::IrBuilder& b = scope.b;

  if (auto e = TryLowerBeforeGraphImpl(scope, node, cat, type)) return *e;

  if (auto impl = ResolveGraphImpl(ps.resolver, node, output_name)) {
    return LowerResolvedInput(scope, *impl, b.Zero());
  }

  // Unary and binary ops that map to a single SSA op.
  static constexpr struct {
    std::string_view name;
    mtlx::Op op;
  } kUnaryOps[] = {
      {"absval", mtlx::Op::Abs},  {"floor", mtlx::Op::Floor},
      {"ceil", mtlx::Op::Ceil},   {"round", mtlx::Op::Round},
      {"fract", mtlx::Op::Fract}, {"sin", mtlx::Op::Sin},
      {"cos", mtlx::Op::Cos},     {"tan", mtlx::Op::Tan},
      {"asin", mtlx::Op::Asin},   {"acos", mtlx::Op::Acos},
      {"sqrt", mtlx::Op::Sqrt},   {"ln", mtlx::Op::Log},
      {"exp", mtlx::Op::Exp},
  };
  for (const auto& [name, op] : kUnaryOps) {
    if (cat == name) {
      return b.Emit(op, {in("in", op == mtlx::Op::Log ? b.One() : b.Zero())});
    }
  }
  static constexpr struct {
    std::string_view name;
    const char *in1, *in2;
    mtlx::Op op;
    bool def2_one;
  } kBinaryOps[] = {
      {"add", "in1", "in2", mtlx::Op::Add, false},
      {"subtract", "in1", "in2", mtlx::Op::Sub, false},
      {"min", "in1", "in2", mtlx::Op::Min, false},
      {"max", "in1", "in2", mtlx::Op::Max, false},
      {"atan2", "iny", "inx", mtlx::Op::Atan2, true},
      {"crossproduct", "in1", "in2", mtlx::Op::Cross, false},
      {"rotate2d", "in", "amount", mtlx::Op::Rotate2D, false},
  };
  for (const auto& [name, in1, in2, op, def2_one] : kBinaryOps) {
    if (cat == name) {
      return b.Emit(op, {in(in1), in(in2, def2_one ? b.One() : b.Zero())});
    }
  }

  if (auto e = LowerChannelNode(scope, node, cat, type)) return *e;
  if (auto e = LowerMathNode(scope, node, cat)) return *e;
  if (auto e = LowerLogicNode(scope, node, cat, type)) return *e;
  if (auto e = LowerVectorNode(scope, node, cat)) return *e;
  if (auto e = LowerGeomNode(scope, node, cat, type)) return *e;
  if (auto e = LowerMatrixValueNode(scope, node, cat, type)) return *e;
  if (auto e = LowerCompositingNode(scope, node, cat)) return *e;
  if (auto e = LowerColorPbrNode(scope, node, cat, type, output_name)) {
    return *e;
  }

  WarnUnsupported(ps, "Unsupported MaterialX node category '" + cat +
                          "'; passing through its 'in' input.");
  return in("in");
}

}  // namespace

NodeId LowerInputExpr(ScopeLowerState& scope, const ScopedNode& node,
                      const std::string& input_name, NodeId default_val) {
  if (default_val == kInvalidNode) default_val = scope.b.Zero();
  return LowerResolvedInput(
      scope, ResolveInput(scope.prog_state.resolver, node, input_name),
      default_val);
}

GfVec3f ToLinearRec709(GfVec3f rgb_val, const TfToken& canonical_src_cs) {
  if (canonical_src_cs.IsEmpty() || rgb_val == GfVec3f(0.0f)) return rgb_val;
  rgb_val = GfColorSpace(GfColorSpaceNames->LinearRec709)
                .Convert(GfColorSpace(canonical_src_cs), rgb_val)
                .GetRGB();
  // Snap 1-ULP float32 transfer/matrix rounding at `(1, 1, 1)` (e.g. sRGB
  // `opacity = (1, 1, 1)` under `UsdColorSpaceAPI`) so `EmitConstTuple` /
  // `RecordAuthoredTuple` folds opaque white to `One()`, while preserving
  // spaces where `(1, 1, 1)` does not map to Rec.709 white.
  if (GfIsClose(rgb_val, GfVec3f(1.0f), 1e-5f)) rgb_val = GfVec3f(1.0f);
  return rgb_val;
}

}  // namespace mtlx_detail
PXR_NAMESPACE_CLOSE_SCOPE
