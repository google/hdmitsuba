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

#include "hdmitsuba/materialx/document_builder.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <MaterialXCore/Definition.h>
#include <MaterialXCore/Document.h>
#include <MaterialXCore/Element.h>
#include <MaterialXCore/Node.h>
#include <MaterialXFormat/File.h>
#include <MaterialXFormat/Util.h>
#include <MaterialXFormat/XmlIo.h>
#include <absl/base/no_destructor.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/match.h>
#include <absl/strings/str_cat.h>
#include <absl/strings/str_format.h>
#include <absl/strings/strip.h>
#include <absl/synchronization/mutex.h>
#include <pxr/base/gf/matrix3d.h>
#include <pxr/base/gf/matrix4d.h>
#include <pxr/base/gf/vec2d.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec3d.h>
#include <pxr/base/gf/vec3f.h>
#include <pxr/base/gf/vec4d.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/getenv.h>
#include <pxr/base/tf/token.h>
#include <pxr/base/vt/value.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hd/tokens.h>
#include <pxr/pxr.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/path.h>
#include <pxr/usd/sdr/registry.h>
#include <pxr/usd/sdr/shaderNode.h>

#include "hdmitsuba/material.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace {

namespace mx = MaterialX;

// Prepares a MaterialX library document before use:
// 1. Resolves non-empty relative filenames (`importLibrary` and lazy
//    `NodeGraph` compilation drop enclosing `<materialx>` / `<nodegraph>`
//    `fileprefix` attributes).
// 2. Forwards `thin_walled` / `geometry_thin_walled` onto `<surface>` nodes
//    inside `surfaceshader` implementation nodegraphs when omitted (e.g.,
//    `standard_surface.mtlx`), matching `open_pbr_surface.mtlx`.
void PrepareLibraryDocument(const mx::DocumentPtr& doc) {
  std::vector<mx::ElementPtr> with_prefix;
  for (const mx::ElementPtr& elem : doc->traverseTree()) {
    if (elem->hasFilePrefix()) with_prefix.push_back(elem);
    auto ve = elem->asA<mx::ValueElement>();
    if (!ve || ve->getType() != mx::FILENAME_TYPE_STRING) continue;
    const std::string& raw = ve->getValueString();
    if (raw.empty() || mx::FilePath(raw).isAbsolute()) continue;
    mx::FilePath p(ve->getActiveFilePrefix() + raw);
    mx::FilePath dir = mx::FilePath(ve->getActiveSourceUri()).getParentPath();
    if (!p.isAbsolute() && !dir.isEmpty()) p = dir / p;
    ve->setValueString(p.asString(mx::FilePath::FormatPosix));
  }
  for (const mx::ElementPtr& elem : with_prefix) {
    elem->removeAttribute(mx::Element::FILE_PREFIX_ATTRIBUTE);
  }
  for (const mx::NodeDefPtr& nd : doc->getNodeDefs()) {
    if (nd->getType() != mx::SURFACE_SHADER_TYPE_STRING) continue;
    mx::InputPtr tw = nd->getActiveInput("thin_walled");
    if (!tw) tw = nd->getActiveInput("geometry_thin_walled");
    mx::ElementPtr impl = tw ? nd->getImplementation() : nullptr;
    auto ng = impl ? impl->asA<mx::NodeGraph>() : nullptr;
    if (!ng) continue;
    for (const mx::NodePtr& s : ng->getNodes("surface")) {
      if (!s->getInput("thin_walled")) {
        s->addInput("thin_walled", "boolean")->setInterfaceName(tw->getName());
      }
    }
  }
}

// Returns the immutable MaterialX standard libraries (initialized once).
const mx::ConstDocumentPtr& GetMaterialXStdLibraries() {
  static const absl::NoDestructor<mx::ConstDocumentPtr> std_libs([] {
    mx::FileSearchPath search_path;
    for (const char* env :
         {"PXR_MTLX_PLUGIN_SEARCH_PATHS", "PXR_MTLX_STDLIB_SEARCH_PATHS"}) {
      search_path.append(mx::FileSearchPath(TfGetenv(env)));
    }
    search_path.append(mx::getEnvironmentPath());
    if (mx::FilePath build_dir(HDMITSUBA_MATERIALX_STDLIB_DIR);
        !build_dir.isEmpty() && build_dir.exists()) {
      search_path.append(build_dir);
    }
    for (const mx::FilePath& p : mx::getDefaultDataSearchPath()) {
      mx::FilePath libs = p / "libraries";
      search_path.append(libs.exists() ? libs : p);
    }
    mx::DocumentPtr doc = mx::createDocument();
    mx::loadLibraries({}, search_path, doc);
    PrepareLibraryDocument(doc);
    return mx::ConstDocumentPtr(std::move(doc));
  }());
  return *std_libs;
}

// Loads and caches an immutable custom Sdr `.mtlx` library by URI.
mx::ConstDocumentPtr LoadCustomLibrary(const std::string& uri) {
  static absl::NoDestructor<absl::Mutex> cache_mu;
  static absl::NoDestructor<
      absl::flat_hash_map<std::string, mx::ConstDocumentPtr>>
      cache;
  {
    absl::MutexLock lock(*cache_mu);
    if (auto it = cache->find(uri); it != cache->end()) return it->second;
  }
  mx::DocumentPtr raw_doc = mx::createDocument();
  mx::readFromXmlFile(raw_doc, uri);
  PrepareLibraryDocument(raw_doc);
  mx::DocumentPtr lib_doc = mx::createDocument();
  lib_doc->importLibrary(raw_doc);
  absl::MutexLock lock(*cache_mu);
  return cache->try_emplace(uri, mx::ConstDocumentPtr(std::move(lib_doc)))
      .first->second;
}

bool IsMaterialXNode(const HdMaterialNode2& node) {
  return absl::StartsWith(node.nodeTypeId.GetString(), "ND_") ||
         (!node.nodeTypeId.IsEmpty() &&
          SdrRegistry::GetInstance().GetShaderNodeByIdentifierAndType(
              node.nodeTypeId, TfToken("mtlx")) != nullptr);
}

bool IsMaterialXTerminal(const HdMaterialNetwork2& network,
                         const HdMaterialConnection2* conn) {
  auto it = conn ? network.nodes.find(conn->upstreamNode) : network.nodes.end();
  return it != network.nodes.end() && IsMaterialXNode(it->second);
}

// Resolves a Hydra parameter's MaterialX type and formats its `VtValue` string
// in a single type dispatch. Returns `{mtlx_type, value_string}`, or
// `std::nullopt` if `val` holds an unsupported type.
std::optional<std::pair<std::string, std::string>> FormatMtlxParam(
    const mx::NodeDef* nd, const HdMaterialNode2& hd_node,
    const std::string& name, const VtValue& val, std::string_view forced_type) {
  std::string explicit_type(forced_type);
  if (explicit_type.empty() && nd) {
    if (mx::InputPtr p = nd->getActiveInput(name)) explicit_type = p->getType();
  }
  std::string_view usd_type;
  if (explicit_type.empty()) {
    if (auto it =
            hd_node.parameters.find(TfToken(absl::StrCat("typeName:", name)));
        it != hd_node.parameters.end() && it->second.IsHolding<TfToken>()) {
      usd_type = it->second.UncheckedGet<TfToken>().GetString();
    }
  }

  auto make = [&](std::string_view inferred_type, std::string val_str) {
    return std::make_pair(explicit_type.empty() ? std::string(inferred_type)
                                                : std::move(explicit_type),
                          std::move(val_str));
  };

  if (val.IsHolding<bool>()) {
    return make("boolean", val.UncheckedGet<bool>() ? "true" : "false");
  }
  if (val.IsHolding<int>()) {
    int v = val.UncheckedGet<int>();
    return make("integer", explicit_type == "boolean" ? (v ? "true" : "false")
                                                      : absl::StrCat(v));
  }
  if (val.IsHolding<SdfAssetPath>()) {
    return make("filename", ResolvePathFromValue(val));
  }
  if (val.IsHolding<std::string>()) {
    return make(usd_type == "asset" ? "filename" : "string",
                val.UncheckedGet<std::string>());
  }
  if (val.IsHolding<TfToken>()) {
    return make(usd_type == "asset" ? "filename" : "string",
                val.UncheckedGet<TfToken>().GetString());
  }
  std::array<double, 16> nums;
  if (size_t n = mtlx_detail::UnpackNumericVtValue(val, nums)) {
    std::string_view inferred =
        n == 1   ? "float"
        : n == 2 ? "vector2"
        : n == 3 ? ((usd_type == "float3" || usd_type == "double3" ||
                     usd_type == "vector3f" || usd_type == "vector3d" ||
                     usd_type == "normal3f" || usd_type == "normal3d" ||
                     usd_type == "point3f" || usd_type == "point3d")
                        ? "vector3"
                        : "color3")
        : n == 4 ? ((usd_type == "float4" || usd_type == "double4") ? "vector4"
                                                                    : "color4")
        : n == 9 ? "matrix33"
                 : "matrix44";
    std::string s;
    for (size_t i = 0; i < n; ++i) {
      if (i) s += ", ";
      absl::StrAppendFormat(&s, "%.9g", nums[i]);
    }
    return make(inferred, std::move(s));
  }

  TF_WARN("Unsupported MaterialX parameter type '%s'",
          val.GetTypeName().c_str());
  return std::nullopt;
}

// Parses legacy MaterialX 1.38 `ND_swizzle_<in>_<out>` identifiers into
// `{in_type, out_type}` so `mx::Document::upgradeVersion()` upgrades them to
// `extract` / `combine`.
std::optional<std::pair<std::string_view, std::string_view>>
ParseSwizzleNodeDef(std::string_view type_str) {
  if (!absl::ConsumePrefix(&type_str, "ND_swizzle_")) return std::nullopt;
  size_t sep = type_str.find('_');
  if (sep == std::string_view::npos || sep == 0 || sep + 1 >= type_str.size() ||
      type_str.find('_', sep + 1) != std::string_view::npos) {
    return std::nullopt;
  }
  return std::pair<std::string_view, std::string_view>(
      type_str.substr(0, sep), type_str.substr(sep + 1));
}

// Resolves a MaterialX `NodeDef` from `std_libs`, handling legacy 1.38
// `ND_normalmap` and custom Sdr `.mtlx` assets (recorded in `custom_libs`).
mx::NodeDefPtr ResolveNodeDef(const TfToken& hd_node_type,
                              const mx::ConstDocumentPtr& std_libs,
                              std::vector<mx::ConstDocumentPtr>& custom_libs) {
  const std::string& type_str = hd_node_type.GetString();
  if (mx::NodeDefPtr nd = std_libs->getNodeDef(type_str)) return nd;
  if (type_str == "ND_normalmap") {
    if (mx::NodeDefPtr nd = std_libs->getNodeDef("ND_normalmap_float")) {
      return nd;
    }
  }

  SdrShaderNodeConstPtr sdr_node =
      SdrRegistry::GetInstance().GetShaderNodeByIdentifierAndType(
          hd_node_type, TfToken("mtlx"));
  if (!sdr_node) return nullptr;
  const std::string& impl_name = sdr_node->GetImplementationName();
  if (mx::NodeDefPtr nd = std_libs->getNodeDef(impl_name)) return nd;
  const std::string& uri = sdr_node->GetResolvedImplementationURI();
  if (uri.empty()) return nullptr;
  mx::ConstDocumentPtr lib = LoadCustomLibrary(uri);
  if (mx::NodeDefPtr nd = lib->getNodeDef(impl_name)) {
    if (std::find(custom_libs.begin(), custom_libs.end(), lib) ==
        custom_libs.end()) {
      custom_libs.push_back(std::move(lib));
    }
    return nd;
  }
  return nullptr;
}

const std::string* GetMtlxVersion(const HdMaterialNetwork2& net2) {
  auto it = net2.config.find(TfToken("mtlx:version"));
  return (it != net2.config.end() && it->second.IsHolding<std::string>())
             ? &it->second.UncheckedGet<std::string>()
             : nullptr;
}

using BuiltNode = std::pair<mx::NodePtr, mx::NodeDefPtr>;

struct DocBuildCtx {
  const HdMaterialNetwork2& net2;
  const mx::ConstDocumentPtr& std_libs;
  mx::DocumentPtr doc;
  std::vector<mx::ConstDocumentPtr> custom_libs = {};
  absl::flat_hash_map<SdfPath, BuiltNode, SdfPath::Hash> built = {};
  absl::flat_hash_set<SdfPath, SdfPath::Hash> visiting = {};
};

template <typename AddPortFn>
bool ConnectPort(AddPortFn&& add_port, const BuiltNode& up,
                 const TfToken& output_name) {
  const auto& [up_node, up_nd] = up;
  if (!up_node) return false;
  if (up_node->isMultiOutputType()) {
    mx::OutputPtr out_port =
        up_nd ? up_nd->getActiveOutput(output_name.GetString()) : nullptr;
    if (!out_port) return false;
    mx::PortElementPtr port = add_port(out_port->getType());
    port->setConnectedNode(up_node);
    port->setOutputString(out_port->getName());
  } else {
    add_port(up_node->getType())->setConnectedNode(up_node);
  }
  return true;
}

BuiltNode BuildDocumentNode(DocBuildCtx& ctx, const SdfPath& path) {
  if (ctx.visiting.contains(path)) {
    TF_WARN("Cycle detected in MaterialX network at '%s'; breaking cycle.",
            path.GetText());
    return {};
  }
  if (auto it = ctx.built.find(path); it != ctx.built.end()) return it->second;
  auto node_it = ctx.net2.nodes.find(path);
  if (node_it == ctx.net2.nodes.end()) return {};
  const HdMaterialNode2& hd_node = node_it->second;

  std::string mx_name = absl::StrCat("n_", ctx.built.size());
  mx::NodePtr mx_node;
  mx::NodeDefPtr nd;
  auto swizzle = ParseSwizzleNodeDef(hd_node.nodeTypeId.GetString());
  if (swizzle) {
    mx_node =
        ctx.doc->addNode("swizzle", mx_name, std::string(swizzle->second));
  } else {
    nd = ResolveNodeDef(hd_node.nodeTypeId, ctx.std_libs, ctx.custom_libs);
    if (!nd) {
      TF_WARN("No MaterialX NodeDef '%s' for node '%s'; ignoring the node.",
              hd_node.nodeTypeId.GetText(), path.GetText());
      ctx.built.emplace(path, BuiltNode{});
      return {};
    }
    mx_node = ctx.doc->addNodeInstance(nd, mx_name);
  }
  ctx.built.emplace(path, BuiltNode{mx_node, nd});

  ctx.visiting.insert(path);
  for (const auto& [in_tok, conns] : hd_node.inputConnections) {
    if (conns.empty()) continue;
    const HdMaterialConnection2& c = conns[0];
    const std::string& in_name = in_tok.GetString();
    ConnectPort(
        [&](const std::string& type) {
          return mx_node->addInput(in_name, type);
        },
        BuildDocumentNode(ctx, c.upstreamNode), c.upstreamOutputName);
  }
  ctx.visiting.erase(path);

  for (const auto& [param_tok, val] : hd_node.parameters) {
    const std::string& p_name = param_tok.GetString();
    if (mx_node->getInput(p_name) || absl::StartsWith(p_name, "colorSpace:") ||
        absl::StartsWith(p_name, "typeName:")) {
      continue;
    }
    std::string_view forced_type = (swizzle && p_name == "in") ? swizzle->first
                                   : (swizzle && p_name == "channels")
                                       ? std::string_view("string")
                                       : std::string_view();
    auto formatted =
        FormatMtlxParam(nd.get(), hd_node, p_name, val, forced_type);
    if (!formatted) continue;
    mx::InputPtr mx_in =
        mx_node->setInputValue(p_name, formatted->second, formatted->first);
    if (auto cs_it = hd_node.parameters.find(
            TfToken(absl::StrCat("colorSpace:", p_name)));
        cs_it != hd_node.parameters.end() &&
        cs_it->second.IsHolding<TfToken>()) {
      const TfToken& cs = cs_it->second.UncheckedGet<TfToken>();
      if (!cs.IsEmpty()) mx_in->setColorSpace(cs.GetString());
    }
  }

  return {mx_node, nd};
}

// Upgrades `doc` while preserving constant `which >= 5` on 10-input 1.39
// `switch` nodes (`in6`..`in10` authored) when `mtlx:version` was not set.
void UpgradeMaterialXDocument(const mx::DocumentPtr& doc,
                              bool has_explicit_version) {
  std::vector<std::pair<mx::InputPtr, std::string>> saved_switch_which;
  if (!has_explicit_version) {
    for (const mx::NodePtr& node : doc->getNodes("switch")) {
      mx::InputPtr which = node->getInput("which");
      if (!which || !which->hasValueString()) continue;
      for (int i = 6; i <= 10; ++i) {
        if (node->getInput(absl::StrCat("in", i))) {
          saved_switch_which.emplace_back(which, which->getValueString());
          break;
        }
      }
    }
  }
  doc->upgradeVersion();
  for (const auto& [which, val_str] : saved_switch_which) {
    which->setValueString(val_str);
  }
}

}  // namespace

namespace mtlx_detail {

size_t UnpackNumericVtValue(const VtValue& val, std::array<double, 16>& out) {
  auto copy = [&](const auto* p, size_t n) {
    for (size_t i = 0; i < n; ++i) out[i] = static_cast<double>(p[i]);
    return n;
  };
  auto try_vec = [&](auto tag, size_t n) -> size_t {
    using T = decltype(tag);
    return val.IsHolding<T>() ? copy(val.UncheckedGet<T>().data(), n) : 0;
  };
  if (val.IsHolding<float>()) return copy(&val.UncheckedGet<float>(), 1);
  if (val.IsHolding<double>()) return copy(&val.UncheckedGet<double>(), 1);
  if (size_t n = try_vec(GfVec2f{}, 2)) return n;
  if (size_t n = try_vec(GfVec2d{}, 2)) return n;
  if (size_t n = try_vec(GfVec3f{}, 3)) return n;
  if (size_t n = try_vec(GfVec3d{}, 3)) return n;
  if (size_t n = try_vec(GfVec4f{}, 4)) return n;
  if (size_t n = try_vec(GfVec4d{}, 4)) return n;
  if (size_t n = try_vec(GfMatrix3d{}, 9)) return n;
  if (size_t n = try_vec(GfMatrix4d{}, 16)) return n;
  return 0;
}

BuiltDocument BuildMaterialXDocument(const HdMaterialNetwork2& network) {
  auto [surface_conn, surf_rank] =
      FindTerminalConnection(network, HdMaterialTerminalTokens->surface);
  auto [disp_conn, disp_rank] =
      FindTerminalConnection(network, HdMaterialTerminalTokens->displacement);
  if (!IsMaterialXTerminal(network, surface_conn)) surface_conn = nullptr;
  if (!IsMaterialXTerminal(network, disp_conn)) disp_conn = nullptr;
  if (!surface_conn && !disp_conn) return {};

  const mx::ConstDocumentPtr& std_libs = GetMaterialXStdLibraries();
  const std::string* version = GetMtlxVersion(network);
  DocBuildCtx ctx{network, std_libs, mx::createDocument()};
  ctx.doc->setVersionString(version ? *version : "1.38");
  auto add_terminal = [&](const char* out_name,
                          const HdMaterialConnection2* conn) {
    return conn && ConnectPort(
                       [&](const std::string& type) {
                         return ctx.doc->addOutput(out_name, type);
                       },
                       BuildDocumentNode(ctx, conn->upstreamNode),
                       conn->upstreamOutputName);
  };
  bool ok = add_terminal("out_surface", surface_conn);
  ok |= add_terminal("out_displacement", disp_conn);
  if (!ok) return {};

  // Snapshot built nodes before `upgradeVersion()` so provenance is retained
  // only for nodes left intact; `ctx.built` pins every `NodePtr` across the
  // upgrade against pointer reuse.
  std::vector<std::string> node_reprs;
  node_reprs.reserve(ctx.built.size());
  for (const auto& [_, built] : ctx.built) {
    node_reprs.push_back(built.first ? mx::prettyPrint(built.first)
                                     : std::string());
  }

  // Upgrade the small standalone user graph BEFORE attaching `std_libs`.
  UpgradeMaterialXDocument(ctx.doc, version != nullptr);

  ParamSourceMap param_sources;
  size_t idx = 0;
  for (const auto& [path, built] : ctx.built) {
    const std::string& repr = node_reprs[idx++];
    if (!built.first || built.first->getParent() != ctx.doc ||
        mx::prettyPrint(built.first) != repr) {
      continue;
    }
    for (const mx::InputPtr& in : built.first->getInputs()) {
      if (in->hasValueString()) {
        param_sources.emplace(in.get(), ParamKey{path, TfToken(in->getName())});
      }
    }
  }

  if (ctx.custom_libs.empty()) {
    ctx.doc->setDataLibrary(std_libs);
  } else {
    mx::DocumentPtr overlay = mx::createDocument();
    overlay->setDataLibrary(std_libs);
    for (const mx::ConstDocumentPtr& lib : ctx.custom_libs) {
      overlay->importLibrary(lib);
    }
    ctx.doc->setDataLibrary(overlay);
  }
  return {std::move(ctx.doc), disp_rank < surf_rank, std::move(param_sources)};
}

}  // namespace mtlx_detail

PXR_NAMESPACE_CLOSE_SCOPE
