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

#include "hdmitsuba/texture_cache.h"

#include <cstdint>
#include <cstring>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

#include <absl/base/no_destructor.h>
#include <absl/container/flat_hash_map.h>
#include <absl/container/flat_hash_set.h>
#include <absl/strings/ascii.h>
#include <absl/strings/match.h>
#include <drjit/matrix.h>
#include <mitsuba/core/config.h>
#include <mitsuba/core/filesystem.h>
#include <mitsuba/core/mstream.h>
#include <mitsuba/core/plugin.h>
#include <mitsuba/core/properties.h>
#include <mitsuba/core/string.h>
#include <mitsuba/render/texture.h>
#include <nanothread/nanothread.h>
#include <pxr/base/gf/colorSpace.h>
#include <pxr/base/gf/vec2f.h>
#include <pxr/base/gf/vec4f.h>
#include <pxr/base/tf/diagnostic.h>
#include <pxr/base/tf/errorMark.h>
#include <pxr/base/tf/span.h>
#include <pxr/base/tf/staticTokens.h>
#include <pxr/base/tf/type.h>
#include <pxr/imaging/hd/material.h>
#include <pxr/imaging/hio/image.h>
#include <pxr/imaging/hio/types.h>
#include <pxr/usd/ar/asset.h>
#include <pxr/usd/ar/resolvedPath.h>
#include <pxr/usd/ar/resolver.h>
#include <pxr/usd/sdf/assetPath.h>
#include <pxr/usd/sdf/path.h>

#include "hdmitsuba/debug_codes.h"
#include "hdmitsuba/utils.h"

PXR_NAMESPACE_OPEN_SCOPE

namespace dr = drjit;

// clang-format off
TF_DEFINE_PRIVATE_TOKENS(
    _tokens,
    (UsdTransform2d)
    (UsdUVTexture)
    (bias)
    ((colorSpace_file, "colorSpace:file"))
    (file)
    (filename)
    (in)
    (mitsuba_bitmap)
    (normal)
    (rotation)
    (scale)
    (sourceColorSpace)
    (st)
    (translation)
    (wrapS)
    (wrapT)
);
// clang-format on

namespace {

// Converts the source color space to the Mitsuba Bitmap's `raw` flag.
// Non-color inputs are classified based on the UsdPreviewSurface's
// specification.
bool UseRawBitmap(const std::string& source_color_space,
                  const TfToken& input_name, int channel) {
  if (channel == 3) return true;
  // Covers the GfColorSpace names (e.g. `lin_rec709_scene`, `srgb_ap1_scene`,
  // `g22_rec709_scene`, `raw`) as well as UsdUVTexture's `sRGB` token and
  // common OCIO aliases (e.g. `lin_srgb`, `srgb_texture`).
  const std::string lower = absl::AsciiStrToLower(source_color_space);
  if (!lower.empty() && lower != "auto" && lower != "unknown") {
    if (lower == "raw" || lower == "data" || lower == "identity" ||
        lower == "linear" || lower == "acescg" ||
        absl::StartsWith(lower, "lin_")) {
      return true;
    }
    if (lower == "srgb" || absl::StartsWith(lower, "srgb_") ||
        absl::StartsWith(lower, "g18_") || absl::StartsWith(lower, "g22_") ||
        absl::StartsWith(lower, "g24_")) {
      return false;
    }
  }
  static const absl::NoDestructor<
      absl::flat_hash_set<TfToken, TfToken::HashFunctor>>
      kNonColorInputs({
          _tokens->normal,
          TfToken("normalmap"),
          TfToken("bump"),
          TfToken("bumpmap"),
          TfToken("roughness"),
          TfToken("metallic"),
          TfToken("displacement"),
          TfToken("specular"),
          TfToken("clearcoat"),
          TfToken("clearcoatRoughness"),
          TfToken("ior"),
          TfToken("opacity"),
      });
  return kNonColorInputs->contains(input_name);
}

TextureKey::UvMatrix ToUvMatrix(const dr::Matrix<float, 3>& m) {
  return {m(0, 0), m(0, 1), m(0, 2), m(1, 0), m(1, 1),
          m(1, 2), m(2, 0), m(2, 1), m(2, 2)};
}

// Converts a matrix-valued `to_uv` shader parameter to the 3x3 Mitsuba-space
// matrix stored in TextureKey. 4x4 inputs are reduced with
// Transform::extract(), which is what Properties::get<Transform3f>() would do
// with them anyway.
std::optional<TextureKey::UvMatrix> UvMatrixFromValue(const VtValue& val) {
  if (auto t3 = ExtractTransform3f(val)) return ToUvMatrix(t3->matrix);
  if (auto t4 = ExtractTransform4f(val)) {
    return ToUvMatrix(t4->extract().matrix);
  }
  return std::nullopt;
}

ScalarAffineTransform3f UvMatrixToTransform(const TextureKey::UvMatrix& m) {
  return ScalarAffineTransform3f(dr::Matrix<float, 3>(
      m[0], m[1], m[2], m[3], m[4], m[5], m[6], m[7], m[8]));
}

TextureKey::UvMatrix ExtractUsdTransform2d(const HdMaterialNetwork2& network,
                                           const HdMaterialNode2& tex_node) {
  using Matrix3f = dr::Matrix<float, 3>;
  auto next = [](const HdMaterialNode2& n, const TfToken& input) {
    auto it = n.inputConnections.find(input);
    return (it != n.inputConnections.end() && !it->second.empty())
               ? it->second[0].upstreamNode
               : SdfPath();
  };
  Matrix3f m_usd = dr::identity<Matrix3f>();
  for (SdfPath p = next(tex_node, _tokens->st); !p.IsEmpty();) {
    auto xf_it = network.nodes.find(p);
    if (xf_it == network.nodes.end() ||
        xf_it->second.nodeTypeId != _tokens->UsdTransform2d) {
      break;
    }
    const auto& params = xf_it->second.parameters;
    auto get = [&](const TfToken& name, auto def) {
      auto it = params.find(name);
      return it == params.end() ? def : it->second.GetWithDefault(def);
    };
    const GfVec2f t = get(_tokens->translation, GfVec2f(0.0f));
    const GfVec2f s = get(_tokens->scale, GfVec2f(1.0f));
    m_usd = m_usd * dr::translate<Matrix3f>({t[0], t[1]}) *
            dr::rotate<Matrix3f>(dr::deg_to_rad(get(_tokens->rotation, 0.0f))) *
            dr::scale<Matrix3f>({s[0], s[1]});
    p = next(xf_it->second, _tokens->in);
  }
  // Mesh UVs are V-flipped on load (uv_mi = F * uv_usd, with F = F^-1), so
  // conjugate the USD-space transform into Mitsuba UV space: F * m_usd * F.
  const Matrix3f flip(1.0f, 0.0f, 0.0f, 0.0f, -1.0f, 1.0f, 0.0f, 0.0f, 1.0f);
  return ToUvMatrix(flip * m_usd * flip);
}

// Wraps `texture` in a Mitsuba `math` texture computing
// `texture * key.scale + key.bias`, unless that is the identity.
mitsuba::ref<mitsuba::Object> ApplyScaleBias(
    const TextureKey& key, mitsuba::ref<mitsuba::Object> texture,
    std::string_view variant) {
  const TextureKey::Rgb& s = key.scale;
  const TextureKey::Rgb& b = key.bias;
  if (s == TextureKey::Rgb{1, 1, 1} && b == TextureKey::Rgb{0, 0, 0}) {
    return texture;
  }
  // Scale and bias are expression literals, which (unlike `srgb` constants)
  // are not clamped to `[0, 1]` in spectral variants. Per-channel values need
  // the `rgb()` color op, which is only reached by full images.
  mitsuba::Properties props("math");
  props.set("expr", s[0] == s[1] && s[1] == s[2] && b[0] == b[1] && b[1] == b[2]
                        ? tfm::format("fma(in[0], %.9g, %.9g)", s[0], b[0])
                        : tfm::format("rgb(fma(in[0].r, %.9g, %.9g), "
                                      "fma(in[0].g, %.9g, %.9g), "
                                      "fma(in[0].b, %.9g, %.9g))",
                                      s[0], b[0], s[1], b[1], s[2], b[2]));
  props.set("in0", texture);
  return CreateExpandedObject(props, variant, mitsuba::ObjectType::Texture);
}

// A single-channel OpenEXR image with an "A" channel is loaded as a
// multi-channel bitmap without alpha, whose only channel is the alpha.
bool IsSingleAlphaBitmap(const mitsuba::Bitmap& bitmap) {
  return bitmap.pixel_format() == mitsuba::Bitmap::PixelFormat::MultiChannel &&
         bitmap.channel_count() == 1 && bitmap.channel_names()[0] == "A";
}

mitsuba::ref<mitsuba::Object> CreateUniformTexture(float value,
                                                   std::string_view variant) {
  mitsuba::Properties props("uniform");
  props.set("value", value);
  return CreateExpandedObject(props, variant, mitsuba::ObjectType::Texture);
}

CachedTexture CreateBitmapTexture(const TextureKey& key,
                                  const mitsuba::Bitmap& bitmap,
                                  std::string_view variant, bool is_spectral) {
  if (key.channel == 3 && !bitmap.has_alpha() && !IsSingleAlphaBitmap(bitmap)) {
    return CachedTexture{
        CreateUniformTexture(key.scale[0] + key.bias[0], variant),
        /*channel_count=*/1, /*has_alpha=*/false};
  }
  mitsuba::ref<mitsuba::Bitmap> view;
  bool raw = key.raw;
  if (key.channel >= 0 && bitmap.channel_count() > 1) {
    // Alpha is the last channel. Color channels missing from the image
    // (e.g. `g` of a grayscale+alpha image) read the first channel.
    const size_t color_ch = bitmap.channel_count() - bitmap.has_alpha();
    const size_t ch = static_cast<size_t>(key.channel);
    const size_t src_ch = ch == 3 ? color_ch : (ch < color_ch ? ch : 0);
    view = new mitsuba::Bitmap(mitsuba::Bitmap::PixelFormat::Y,
                               bitmap.component_format(), bitmap.size());
    // Alpha stays linear since UseRawBitmap() always sets `raw` for it.
    view->set_srgb_gamma(bitmap.srgb_gamma());
    const size_t bpp = bitmap.bytes_per_pixel();
    const size_t ch_bytes = bpp / bitmap.channel_count();
    const uint8_t* src = bitmap.uint8_data();
    uint8_t* dst = view->uint8_data();
    for (size_t i = 0, n = view->pixel_count(); i < n; ++i) {
      std::memcpy(dst + i * ch_bytes, src + i * bpp + src_ch * ch_bytes,
                  ch_bytes);
    }
  } else {
    // Wrap the decoded pixel buffer in a non-owning Bitmap header view so
    // BitmapTexture::load_bitmap() can safely mutate srgb_gamma in-place
    // (when raw == true) without copying pixel memory or racing across
    // threads that share the same source Bitmap.
    //
    // Lifetime: the expanded texture copies the pixels into its own tensor
    // (either via Bitmap::convert() or the TensorXf constructor) and the
    // un-expanded BitmapTexture holding `view` is dropped below, so neither
    // `view` nor `bitmap` needs to outlive this function.
    //
    // Mitsuba rejects 1-channel multi-channel bitmaps without channel names,
    // so these are viewed as luminance.
    const auto pixel_format =
        bitmap.pixel_format() == mitsuba::Bitmap::PixelFormat::MultiChannel &&
                bitmap.channel_count() == 1
            ? mitsuba::Bitmap::PixelFormat::Y
            : bitmap.pixel_format();
    view = new mitsuba::Bitmap(pixel_format, bitmap.component_format(),
                               bitmap.size(), bitmap.channel_count(), {},
                               const_cast<uint8_t*>(bitmap.uint8_data()));
    view->set_srgb_gamma(bitmap.srgb_gamma());
    view->set_premultiplied_alpha(bitmap.premultiplied_alpha());
    if (key.channel < 0 && !key.color_space.empty()) {
      using PF = mitsuba::Bitmap::PixelFormat;
      // Keep 8-bit `srgb_rec709_scene` images as native sRGB `BitmapTexture`
      // (hardware sRGB decode, 4x less VRAM). Skip 3-channel RGB/RGBA on
      // spectral variants so `raw = false` does not allocate an unused
      // Float32 spectral-upsampling table for MaterialX's `eval_3()`.
      if (key.color_space == GfColorSpaceNames->SRGBRec709.GetString() &&
          bitmap.component_format() == struct_jit::Type::UInt8 &&
          (pixel_format == PF::Y || pixel_format == PF::YA ||
           (!is_spectral &&
            (pixel_format == PF::RGB || pixel_format == PF::RGBA)))) {
        view->set_srgb_gamma(true);
        raw = false;
      } else {
        // Convert raw encoded pixel values to linear Rec.709 Float32 RGB before
        // Mitsuba builds its bitmap texture so bilinear filtering happens in
        // linear space and evaluation pays zero per-sample color-space cost.
        view->set_srgb_gamma(false);
        view = view->convert(PF::RGB, struct_jit::Type::Float32,
                             /*srgb_gamma=*/false);
        GfColorSpace(TfToken(key.color_space))
            .ConvertRGBSpan(GfColorSpace(GfColorSpaceNames->LinearRec709),
                            TfSpan<float>(static_cast<float*>(view->data()),
                                          view->pixel_count() * 3));
      }
    }
  }

  mitsuba::Properties props("bitmap");
  props.set("bitmap", mitsuba::ref<mitsuba::Object>(view.get()));
  props.set("raw", raw);
  props.set("wrap_mode", key.wrap_mode);
  props.set("filter_type", key.filter_type);
  props.set("max_anisotropy", key.max_anisotropy);
  props.set("format", key.format);
  props.set("accel", key.accel);
  if (key.to_uv != TextureKey::kIdentityUv) {
    props.set("to_uv", UvMatrixToTransform(key.to_uv));
  }
  return CachedTexture{
      ApplyScaleBias(
          key,
          CreateExpandedObject(props, variant, mitsuba::ObjectType::Texture),
          variant),
      key.channel >= 0 ? 1 : view->channel_count() - view->has_alpha(),
      bitmap.has_alpha() || IsSingleAlphaBitmap(bitmap)};
}

struct_jit::Type HioComponentFormat(HioType type) {
  switch (type) {
    case HioTypeUnsignedByte:
      return struct_jit::Type::UInt8;
    case HioTypeSignedByte:
      return struct_jit::Type::Int8;
    case HioTypeUnsignedShort:
      return struct_jit::Type::UInt16;
    case HioTypeSignedShort:
      return struct_jit::Type::Int16;
    case HioTypeUnsignedInt:
      return struct_jit::Type::UInt32;
    case HioTypeInt:
      return struct_jit::Type::Int32;
    case HioTypeHalfFloat:
      return struct_jit::Type::Float16;
    case HioTypeFloat:
      return struct_jit::Type::Float32;
    case HioTypeDouble:
      return struct_jit::Type::Float64;
    default:
      return struct_jit::Type::Invalid;
  }
}

mitsuba::ref<mitsuba::Bitmap> ReadBitmapViaHio(const std::string& path) {
  // Suppress internal Hio diagnostics (e.g. Hio_StbImage calling HioGetFormat
  // with 0 channels on corrupt files, or HioOIIO_Image on unsupported formats)
  // when decoding fails.
  TfErrorMark error_mark;
  auto fail = [&]() -> mitsuba::ref<mitsuba::Bitmap> {
    error_mark.Clear();
    return nullptr;
  };
  HioImageSharedPtr image = HioImage::OpenForReading(
      path, /*subimage=*/0, /*mip=*/0, HioImage::SourceColorSpace::Auto,
      /*suppressErrors=*/true);
  if (!image) return fail();
  int width = image->GetWidth();
  int height = image->GetHeight();
  HioFormat format = image->GetFormat();
  if (!error_mark.IsClean() || width <= 0 || height <= 0 ||
      format == HioFormatInvalid || HioIsCompressed(format)) {
    return fail();
  }
  struct_jit::Type component_format = HioComponentFormat(HioGetHioType(format));
  if (component_format == struct_jit::Type::Invalid) return fail();

  constexpr mitsuba::Bitmap::PixelFormat kPixelFormats[] = {
      mitsuba::Bitmap::PixelFormat::Y,
      mitsuba::Bitmap::PixelFormat::YA,
      mitsuba::Bitmap::PixelFormat::RGB,
      mitsuba::Bitmap::PixelFormat::RGBA,
  };
  mitsuba::ref<mitsuba::Bitmap> bitmap = new mitsuba::Bitmap(
      kPixelFormats[HioGetComponentCount(format) - 1], component_format,
      {static_cast<uint32_t>(width), static_cast<uint32_t>(height)});
  // HioImageIO_Image draws into `storage.data` with CGContextDrawImage using
  // default alpha blending without clearing the destination, so
  // semi-transparent pixels would otherwise blend over uninitialized memory.
  bitmap->clear();

  HioImage::StorageSpec storage;
  storage.width = width;
  storage.height = height;
  storage.depth = 1;
  storage.format = format;
  storage.flipped = false;
  storage.data = bitmap->data();
  if (!image->Read(storage)) return fail();

  // HioOIIO_Image (OIIO default `unassociatedalpha = 0`) and HioImageIO_Image
  // (CoreGraphics `kCGImageAlphaPremultipliedLast`) premultiply color channels
  // by alpha in encoded space. Unpremultiply before enabling `srgb_gamma` so
  // `Bitmap::convert()` divides in encoded space rather than linearizing first.
  const std::string& type_name = TfType::Find(*image).GetTypeName();
  if (bitmap->has_alpha() &&
      (type_name == "HioOIIO_Image" || type_name == "HioImageIO_Image")) {
    bitmap->set_srgb_gamma(false);
    bitmap->set_premultiplied_alpha(true);
    bitmap = bitmap->convert(bitmap->pixel_format(), component_format,
                             /*srgb_gamma=*/false,
                             mitsuba::Bitmap::AlphaTransform::Unpremultiply);
  }
  bitmap->set_srgb_gamma(image->IsColorSpaceSRGB() ||
                         component_format == struct_jit::Type::UInt8);
  bitmap->set_premultiplied_alpha(type_name == "Hio_OpenEXRImage");
  return bitmap;
}

}  // namespace

std::pair<TextureKey::Rgb, TextureKey::Rgb> UsdUVTextureScaleBias(
    const HdMaterialNode2& node, const TfToken& input_name, int channel) {
  // UsdUVTexture outputs `texture * scale + bias`.
  auto get_rgb = [&](const TfToken& name, float fallback) {
    GfVec4f v(fallback);
    if (auto it = node.parameters.find(name); it != node.parameters.end()) {
      v = it->second.GetWithDefault(v);
    }
    return channel >= 0 ? TextureKey::Rgb{v[channel], v[channel], v[channel]}
                        : TextureKey::Rgb{v[0], v[1], v[2]};
  };
  TextureKey::Rgb scale = get_rgb(_tokens->scale, 1.0f);
  TextureKey::Rgb bias = get_rgb(_tokens->bias, 0.0f);
  if (input_name == _tokens->normal) {
    // UsdPreviewSurface expects `inputs:normal` in `[-1, 1]`
    // (https://openusd.org/release/spec_usdpreviewsurface.html#preview-surface),
    // whereas Mitsuba's `normalmap` decodes its texture `t` as `2 * t - 1`.
    for (int i = 0; i < 3; ++i) {
      scale[i] *= 0.5f;
      bias[i] = 0.5f * bias[i] + 0.5f;
    }
  }
  return {scale, bias};
}

std::optional<TextureKey> ExtractTextureKey(const HdMaterialNetwork2& network,
                                            const HdMaterialNode2& node,
                                            const TfToken& input_name,
                                            const TfToken& output_name) {
  const auto& parameters = node.parameters;
  const bool is_usd_uv = (node.nodeTypeId == _tokens->UsdUVTexture);
  if (!is_usd_uv && node.nodeTypeId != _tokens->mitsuba_bitmap) {
    return std::nullopt;
  }
  std::string resolved_path;
  if (auto file_it =
          parameters.find(is_usd_uv ? _tokens->file : _tokens->filename);
      file_it != parameters.end()) {
    resolved_path = ResolvePathFromValue(file_it->second);
  }
  if (resolved_path.empty()) {
    return std::nullopt;
  }

  auto set_string = [](const VtValue& v, std::string& dst) {
    if (v.IsHolding<std::string>())
      dst = v.Get<std::string>();
    else if (v.IsHolding<TfToken>())
      dst = v.Get<TfToken>().GetString();
    else
      return false;
    return true;
  };

  TextureKey key;
  key.filename = std::move(resolved_path);
  if (is_usd_uv) {
    key.channel = UsdUVTextureChannel(output_name);
    auto get_str = [&](const TfToken& k) {
      std::string s;
      if (auto it = parameters.find(k); it != parameters.end()) {
        set_string(it->second, s);
      }
      return s;
    };
    // UsdImaging forwards the `colorSpace` metadata of `inputs:file` as
    // `colorSpace:file`, which applies if `sourceColorSpace` is unset or auto.
    std::string cs = get_str(_tokens->sourceColorSpace);
    if (cs.empty() || cs == "auto") cs = get_str(_tokens->colorSpace_file);
    key.raw = UseRawBitmap(cs, input_name, key.channel);

    // Mitsuba's bitmap only has a single wrap_mode: use wrapS, falling back to
    // wrapT if wrapS is unauthored, `useMetadata` or unsupported.
    for (const TfToken& param : {_tokens->wrapS, _tokens->wrapT}) {
      std::string w = get_str(param);
      if (w == "repeat" || w == "clamp" || w == "mirror") {
        key.wrap_mode = std::move(w);
        break;
      }
      if (!w.empty() && w != "useMetadata") {
        TF_WARN(
            "Unsupported wrap mode '%s' on '%s' for UsdUVTexture '%s'; "
            "ignoring.",
            w.c_str(), param.GetText(), key.filename.c_str());
      }
    }
    key.to_uv = ExtractUsdTransform2d(network, node);

    std::tie(key.scale, key.bias) =
        UsdUVTextureScaleBias(node, input_name, key.channel);
  } else {
    // Each setter returns false if `v` does not hold the expected type.
    auto set_as = [](const VtValue& v, auto& dst) {
      using T = std::decay_t<decltype(dst)>;
      if (!v.IsHolding<T>()) return false;
      dst = v.Get<T>();
      return true;
    };
    auto set_uv = [](const VtValue& v, TextureKey::UvMatrix& dst) {
      auto uv = UvMatrixFromValue(v);
      if (uv) dst = *uv;
      return uv.has_value();
    };
    for (const auto& [param_token, val] : parameters) {
      const std::string& name = param_token.GetString();
      bool ok = true;
      if (name == "filename" || name == "fallback") {
        // Consumed above / by the material parser's fallback texture.
      } else if (absl::StartsWith(name, "colorSpace:") ||
                 absl::StartsWith(name, "typeName:")) {
        // Color space or type metadata of another parameter.
      } else if (name == "raw") {
        ok = set_as(val, key.raw);
      } else if (name == "accel") {
        ok = set_as(val, key.accel);
      } else if (name == "max_anisotropy") {
        ok = set_as(val, key.max_anisotropy);
      } else if (name == "wrap_mode") {
        ok = set_string(val, key.wrap_mode);
      } else if (name == "filter_type") {
        ok = set_string(val, key.filter_type);
      } else if (name == "format") {
        ok = set_string(val, key.format);
      } else if (name == "to_uv") {
        ok = set_uv(val, key.to_uv);
      } else {
        ok = false;
      }
      if (!ok) {
        TF_WARN(
            "Ignoring parameter '%s' (%s) on mitsuba_bitmap texture '%s': "
            "unsupported name or value type.",
            name.c_str(), val.GetTypeName().c_str(), key.filename.c_str());
      }
    }
  }
  return key;
}

mitsuba::ref<mitsuba::Bitmap> ReadBitmap(const std::string& path) {
  try {
    if (std::shared_ptr<ArAsset> asset =
            ArGetResolver().OpenAsset(ArResolvedPath(path))) {
      if (std::shared_ptr<const char> buffer = asset->GetBuffer()) {
        std::string_view data(buffer.get(), asset->GetSize());
        // TODO: Fix this upstream in Mitsuba — Bitmap::detect_file_format()
        // reads 8 bytes and underflows `stream->size() - 18` on MemoryStream
        // for buffers shorter than 18 bytes.
        mitsuba::Bitmap::FileFormat format = mitsuba::Bitmap::FileFormat::Auto;
        if (data.size() < 18) {
          format = absl::StartsWith(data, "P6")
                       ? mitsuba::Bitmap::FileFormat::PPM
                   : absl::StartsWith(data, "Pf")
                       ? mitsuba::Bitmap::FileFormat::PFM
                       : mitsuba::Bitmap::FileFormat::Unknown;
        }
        mitsuba::ref<mitsuba::MemoryStream> stream = new mitsuba::MemoryStream(
            const_cast<char*>(data.data()), data.size());
        return new mitsuba::Bitmap(stream.get(), format);
      }
    }
    return new mitsuba::Bitmap(path);
  } catch (const std::exception&) {
    if (auto bitmap = ReadBitmapViaHio(path)) return bitmap;
    throw;
  }
}

MI_VARIANT const CachedTexture* TextureCache<Float, Spectrum>::Find(
    const TextureKey& key) const {
  auto it = textures_.find(key);
  return it == textures_.end() ? nullptr : &it->second;
}

MI_VARIANT void TextureCache<Float, Spectrum>::Preload(
    const absl::flat_hash_set<TextureKey>& keys) {
  std::vector<TextureKey> texture_list;
  std::vector<const TextureKey*> uniform_alpha_keys;
  std::vector<std::string> file_list;
  std::vector<std::vector<size_t>> file_to_textures;
  absl::flat_hash_map<std::string, size_t> file_indices;
  std::optional<absl::flat_hash_set<std::string_view>> no_alpha_files;

  for (const TextureKey& key : keys) {
    if (textures_.contains(key)) continue;
    // Skip re-decoding images already known to lack an alpha channel (e.g.
    // MaterialX `color4` alpha discovery on subsequent interactive commits).
    if (key.channel == 3 && !textures_.empty()) {
      if (!no_alpha_files) {
        no_alpha_files.emplace();
        for (const auto& [cached_key, cached_tex] : textures_) {
          if (cached_tex.texture && !cached_tex.has_alpha) {
            no_alpha_files->insert(cached_key.filename);
          }
        }
      }
      if (no_alpha_files->contains(key.filename)) {
        uniform_alpha_keys.push_back(&key);
        continue;
      }
    }
    const size_t tex_idx = texture_list.size();
    texture_list.push_back(key);
    auto [it, inserted] =
        file_indices.try_emplace(key.filename, file_list.size());
    if (inserted) {
      file_list.push_back(key.filename);
      file_to_textures.emplace_back();
    }
    file_to_textures[it->second].push_back(tex_idx);
  }

  for (const TextureKey* key : uniform_alpha_keys) {
    textures_.emplace(
        *key, CachedTexture{CreateUniformTexture(
                                key->scale[0] + key->bias[0],
                                mitsuba::Texture<Float, Spectrum>::Variant),
                            /*channel_count=*/1, /*has_alpha=*/false});
    dirty_ = true;
  }
  if (texture_list.empty()) return;

  // Decode each unique image file once in parallel, immediately instantiate all
  // TextureKey plugins referencing it while the decoded Bitmap is hot in cache,
  // and release the uncompressed Bitmap on the worker thread to bound peak RAM.
  std::vector<CachedTexture> loaded_textures(texture_list.size());
  JitParallelFor<Float>(file_list.size(), [&](size_t i) {
    mitsuba::ref<mitsuba::Bitmap> bmp = LoadBitmap(file_list[i]);
    if (!bmp) return;
    for (size_t tex_idx : file_to_textures[i]) {
      loaded_textures[tex_idx] = LoadTexture(texture_list[tex_idx], *bmp);
    }
  });

  for (size_t i = 0; i < texture_list.size(); ++i) {
    textures_[texture_list[i]] = std::move(loaded_textures[i]);
  }
  dirty_ = true;
}

MI_VARIANT void TextureCache<Float, Spectrum>::GarbageCollect() {
  if (!dirty_) return;
  for (auto it = textures_.begin(); it != textures_.end();) {
    if (!it->second.texture || it->second.texture->ref_count() == 1) {
      textures_.erase(it++);
    } else {
      ++it;
    }
  }
  dirty_ = false;
}

MI_VARIANT mitsuba::ref<mitsuba::Bitmap>
TextureCache<Float, Spectrum>::LoadBitmap(const std::string& filename) {
  if (absl::StrContains(filename, "<UDIM>")) {
    TF_DEBUG(HDMITSUBA_MATERIAL)
        .Msg("UDIM textures are not supported. Ignoring texture '%s'.\n",
             filename.c_str());
    return nullptr;
  }
  try {
    return ReadBitmap(filename);
  } catch (const std::exception& e) {
    TF_WARN("Failed to load texture '%s': %s.", filename.c_str(), e.what());
    return nullptr;
  }
}

MI_VARIANT CachedTexture TextureCache<Float, Spectrum>::LoadTexture(
    const TextureKey& key, const mitsuba::Bitmap& bitmap) {
  try {
    return CreateBitmapTexture(key, bitmap,
                               mitsuba::Texture<Float, Spectrum>::Variant,
                               mitsuba::is_spectral_v<Spectrum>);
  } catch (const std::exception& e) {
    TF_WARN("Failed to load texture '%s': %s.", key.filename.c_str(), e.what());
    return CachedTexture{};
  }
}

using mitsuba::Color;
using mitsuba::Spectrum;

MI_INSTANTIATE_CLASS(TextureCache)

PXR_NAMESPACE_CLOSE_SCOPE
