# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Tests for the hdMitsuba render settings."""

from __future__ import annotations

import gc
import threading
from typing import Any

import drjit as dr
import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Tf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender
from pxr import UsdShade
import pytest

from hdmitsuba.tests import test_helpers
from usd_mitsuba import render_settings as usd_render_settings
from usd_mitsuba import translator as usd_mitsuba
import usd_render

_SPP = 4
_AOV_SPECS = (
    ("color", slice(0, 3), 0.05),
    ("albedo", slice(3, 6), 0.05),
    ("normal", slice(6, 9), 0.05),
    ("depth", slice(9, 10), 0.5),
)


def _assert_aovs_match(
    results_hd: dict[str, np.ndarray],
    scene_dict: dict[str, Any],
    aov_specs: tuple[tuple[str, slice, float], ...],
    prefix: str,
) -> None:
  image_mi = np.array(mi.render(mi.load_dict(scene_dict), spp=_SPP))
  for aov_name, channel_slice, atol in aov_specs:
    hd_img = results_hd[aov_name]
    hd_img_compare = hd_img[..., :3] if aov_name == "color" else hd_img
    mi_img = image_mi[:, :, channel_slice]
    suffix = "" if aov_name == "color" else f"_{aov_name}"
    test_helpers.write_image(hd_img, f"{prefix}{suffix}_hd.png")
    test_helpers.write_image(mi_img, f"{prefix}{suffix}_usd.png")
    test_helpers.robust_assert_close(hd_img_compare, mi_img, atol=atol)


def test_basic_render_settings():
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")

  # Add an additional ground plane to better distinguish between direct
  # and path integrators.
  plane = UsdGeom.Plane.Define(stage, "/World/Plane")
  plane.GetWidthAttr().Set(10)
  plane.GetLengthAttr().Set(10)

  settings_prim = test_helpers.create_render_settings(stage, spp=4).GetPrim()
  settings_prim.CreateAttribute(
      "mitsuba:integrator:type", Sdf.ValueTypeNames.String
  ).Set("direct")

  scene_dict = usd_mitsuba.convert_to_mitsuba(stage)
  assert scene_dict["integrator"]["type"] == "direct"

  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix="test_basic_render_settings",
      atol=0.1,
  )


def test_aovs():
  stage = Usd.Stage.Open(
      f"{test_helpers.TEST_ASSETS_PATH}/render_settings/aovs.usda"
  )

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  assert list(engine.get_aov_sources().items()) == [
      ("color", "raw"),
      ("albedo", "albedo"),
      ("normal", "normal"),
      ("depth", "depth"),
  ]
  results_hd = engine.render()
  scene_dict = usd_mitsuba.convert_to_mitsuba(stage)

  assert scene_dict["integrator"]["type"] == "aov"
  assert (
      scene_dict["integrator"]["aovs"]
      == "albedo:albedo,normal:sh_normal,depth:depth"
  )
  assert scene_dict["integrator"]["integrator"]["type"] == "path"

  assert set(results_hd.keys()) == {"color", "albedo", "normal", "depth"}
  _assert_aovs_match(results_hd, scene_dict, _AOV_SPECS, "test_aovs")


def test_aovs_multiple_products():
  stage = Usd.Stage.Open(
      f"{test_helpers.TEST_ASSETS_PATH}/render_settings/aovs_multiple_products.usda"
  )

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  assert list(engine.get_aov_sources().items()) == [
      ("color", "raw"),
      ("albedo", "albedo"),
      ("normal", "normal"),
      ("depth", "depth"),
  ]
  results_hd = engine.render()
  scene_dict = usd_mitsuba.convert_to_mitsuba(stage)
  assert scene_dict["integrator"]["type"] == "path"

  scene_dict_aov = usd_mitsuba.convert_to_mitsuba(
      stage, render_product_path="/root/Render/Products/AovOutput"
  )
  assert scene_dict_aov["integrator"]["type"] == "aov"
  assert (
      scene_dict_aov["integrator"]["aovs"]
      == "albedo:albedo,normal:sh_normal,depth:depth"
  )

  assert set(results_hd.keys()) == {"color", "albedo", "normal", "depth"}
  _assert_aovs_match(
      results_hd, scene_dict, _AOV_SPECS[:1], "test_aovs_multiple_products"
  )
  _assert_aovs_match(
      results_hd, scene_dict_aov, _AOV_SPECS[1:], "test_aovs_multiple_products"
  )


def test_aovs_dynamic_update():
  stage = Usd.Stage.Open(
      f"{test_helpers.TEST_ASSETS_PATH}/render_settings/aovs.usda"
  )
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  results = engine.render()
  assert set(results.keys()) == {"color", "albedo", "normal", "depth"}

  product_prim = stage.GetPrimAtPath("/root/Render/Products/MainOutput")
  render_product = UsdRender.Product(product_prim)
  render_product.GetOrderedVarsRel().SetTargets([
      Sdf.Path("/root/Render/Vars/color"),
      Sdf.Path("/root/Render/Vars/normal"),
  ])

  results_updated = engine.render()
  assert set(results_updated.keys()) == {"color", "normal"}
  test_helpers.robust_assert_close(
      results["color"], results_updated["color"], atol=0.05
  )
  test_helpers.robust_assert_close(
      results["normal"], results_updated["normal"], atol=0.05
  )

  stage.GetPrimAtPath("/root/Render/Vars/normal").SetActive(False)
  assert set(engine.render().keys()) == {"color"}
  assert engine.get_aov_sources() == {"color": "raw"}
  assert usd_mitsuba.convert_to_mitsuba(stage)["integrator"]["type"] == "path"

  # Renamed beauty var, unsupported AOV filtering, and missing sourceName
  # fallback to the RenderVar prim name.
  beauty = UsdRender.Var.Define(stage, "/root/Render/Vars/beauty")
  beauty.CreateSourceNameAttr("raw")
  invalid = UsdRender.Var.Define(stage, "/root/Render/Vars/invalid")
  invalid.CreateSourceNameAttr("unsupported_aov")
  stage.GetPrimAtPath("/root/Render/Vars/albedo").GetAttribute(
      "sourceName"
  ).Clear()
  render_product.GetOrderedVarsRel().SetTargets([
      Sdf.Path("/root/Render/Vars/depth"),
      invalid.GetPath(),
      beauty.GetPath(),
      Sdf.Path("/root/Render/Vars/albedo"),
  ])
  results_renamed = engine.render()
  expected = [("depth", "depth"), ("beauty", "raw"), ("albedo", "albedo")]
  assert list(engine.get_aov_sources().items()) == expected
  assert set(results_renamed.keys()) == {name for name, _ in expected}


def test_aovs_camera_from_configure():
  stage = test_helpers.open_test_stage("render_settings/aovs.usda")
  UsdRender.Product(
      stage.GetPrimAtPath("/root/Render/Products/MainOutput")
  ).GetCameraRel().SetTargets([])

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      camera_path="/root/Camera/Camera",
  )
  scene_dict = usd_mitsuba.convert_to_mitsuba(stage)
  assert (
      scene_dict["integrator"]["aovs"]
      == "albedo:albedo,normal:sh_normal,depth:depth"
  )
  assert set(engine.render().keys()) == {"color", "albedo", "normal", "depth"}


@pytest.mark.parametrize(
    "variant", ["llvm_ad_rgb", "cuda_ad_rgb", "metal_ad_rgb"]
)
def test_aovs_duplicate_resolving(variant: str):
  try:
    mi.set_variant(variant)
  except ImportError as error:
    pytest.skip(f"Variant {variant} is not available: {error}")

  # Duplicate/aliased AOVs and multiple color buffers (raw 3f + color 4f)
  # deduplicate and fan out cleanly on both CPU and GPU.
  stage = test_helpers.open_test_stage("render_settings/aovs.usda")
  product = UsdRender.Product.Get(stage, "/root/Render/Products/MainOutput")
  targets = list(product.GetOrderedVarsRel().GetTargets())
  for path, source, data_type in (
      ("/root/Render/Vars/color_rgba", "color", "color4f"),
      ("/root/Render/Vars/sh_normal", "sh_normal", "normal3f"),
      ("/root/Render/Vars/depth_half", "depth", "half"),
      ("/root/Render/Vars/primId", "primId", "int"),
      ("/root/Render/Vars/instanceId", "instanceId", "int"),
  ):
    var = UsdRender.Var.Define(stage, path)
    var.CreateSourceNameAttr(source)
    var.CreateDataTypeAttr(data_type)
    targets.append(var.GetPath())
  product.GetOrderedVarsRel().SetTargets(targets)

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      width=32,
      overrides={"mitsuba:variant": variant, "mitsuba:sampler:sample_count": 1},
  )
  out = engine.render()
  assert np.max(out["color"]) > 0.1
  np.testing.assert_allclose(
      out["color_rgba"][..., :3], out["color"], rtol=1e-5, atol=1e-5
  )
  assert np.any(out["color_rgba"][..., 3] > 0.5)
  assert np.any(out["color_rgba"][..., 3] == 0.0)
  np.testing.assert_array_equal(out["sh_normal"], out["normal"])
  assert out["depth"].dtype == np.float32 and np.any(out["depth"] > 0.0)
  assert out["depth_half"].dtype == np.float16
  np.testing.assert_allclose(
      out["depth_half"].astype(np.float32), out["depth"], rtol=1e-2, atol=1e-2
  )
  assert np.any(out["primId"] != 0)
  np.testing.assert_array_equal(out["primId"], out["instanceId"])


def test_aov_only_skips_color_integrator():
  stage = test_helpers.open_test_stage("render_settings/aovs.usda")
  product = UsdRender.Product.Get(stage, "/root/Render/Products/MainOutput")
  all_vars = list(product.GetOrderedVarsRel().GetTargets())
  aov_vars = all_vars[1:]
  product.GetOrderedVarsRel().SetTargets(aov_vars)

  called = [False]

  class _SentinelSamplingIntegrator(mi.SamplingIntegrator):

    def sample(self, scene, sampler, ray, medium=None, active=True):
      del scene, sampler, ray, medium, active
      called[0] = True
      return mi.Spectrum(0.5), mi.Mask(True)

  mi.register_integrator("_test_sentinel_sampling", _SentinelSamplingIntegrator)
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      width=32,
      overrides={
          "mitsuba:variant": mi.variant(),
          "mitsuba:integrator:type": "_test_sentinel_sampling",
          "mitsuba:sampler:sample_count": 1,
      },
  )

  # Render twice per mode so FrozenRender records and invalidates on toggles.
  aov_only = [engine.render() for _ in range(2)][-1]
  assert not called[0] and np.any(aov_only["depth"] > 0.0)

  product.GetOrderedVarsRel().SetTargets(all_vars)
  with_color = [engine.render() for _ in range(2)][-1]
  assert called[0]
  np.testing.assert_allclose(with_color["color"], 0.5, atol=1e-5)

  called[0] = False
  product.GetOrderedVarsRel().SetTargets(aov_vars)
  aov_again = [engine.render() for _ in range(2)][-1]
  assert not called[0]
  np.testing.assert_allclose(aov_again["depth"], aov_only["depth"], atol=1e-5)


def test_crop_rendering():
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
  render_settings = test_helpers.create_render_settings(
      stage, resolution=(512, 512), spp=4
  )

  # Render full image first
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  image_full = engine.render()["color"]

  render_settings.CreateDataWindowNDCAttr().Set((0.25, 0.1, 0.75, 0.4))

  # Re-render with crop without reconfiguring the engine
  image_crop = engine.render()["color"]

  test_helpers.write_image(image_full, "test_crop_rendering_full.png")
  test_helpers.write_image(image_crop, "test_crop_rendering_crop.png")

  # Verify content in cropped region (rows [307, 460], cols [128, 384] inclusive, so [307:461, 128:384])
  crop_region_full = image_full[307:461, 128:384, :3]
  crop_region_crop = image_crop[307:461, 128:384, :3]
  test_helpers.robust_assert_close(
      crop_region_crop, crop_region_full, atol=0.02
  )

  # Verify everything else is black
  mask = np.ones((512, 512), dtype=bool)
  mask[307:461, 128:384] = False
  np.testing.assert_array_equal(image_crop[..., :3][mask], 0.0)


@pytest.mark.parametrize(
    "variant", ["llvm_ad_rgb", "cuda_ad_rgb", "metal_ad_rgb"]
)
def test_crop_overscan_and_half_float_aovs(variant: str):
  try:
    mi.set_variant(variant)
  except ImportError as error:
    pytest.skip(f"Variant {variant} is not available: {error}")

  # Half-float AOVs (color4h, albedo color3h, normal3h, depth half) match f32.
  stage = test_helpers.open_test_stage("render_settings/aovs.usda")
  UsdRender.Var.Get(stage, "/root/Render/Vars/color").GetDataTypeAttr().Set(
      "color4f"
  )
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      overrides={"mitsuba:variant": variant, "mitsuba:sampler:sample_count": 4},
  )
  ref = engine.render()

  for name, half_type in (
      ("color", "color4h"),
      ("albedo", "color3h"),
      ("normal", "normal3h"),
      ("depth", "half"),
  ):
    UsdRender.Var.Get(stage, f"/root/Render/Vars/{name}").GetDataTypeAttr().Set(
        half_type
    )
  half_out = engine.render()
  for name, expected in ref.items():
    assert half_out[name].dtype == np.float16
    assert half_out[name].shape == expected.shape
    np.testing.assert_allclose(
        half_out[name].astype(np.float32), expected, rtol=1e-2, atol=1e-2
    )

  # Overscan clamps to [0:100] cols and [70:140] rows; disjoint clears/converges.
  ndc_attr = UsdRender.Settings.Get(
      stage, "/root/Render/Settings"
  ).CreateDataWindowNDCAttr()
  ndc_attr.Set((-0.25, -0.25, 0.5, 0.5))
  partial = engine.render()["color"].astype(np.float32)
  test_helpers.robust_assert_close(
      partial[70:140, 0:100, :3], ref["color"][70:140, 0:100, :3], atol=0.05
  )
  outside = np.ones((140, 200), dtype=bool)
  outside[70:140, 0:100] = False
  np.testing.assert_array_equal(partial[..., :3][outside], 0.0)

  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      overrides={
          "mitsuba:variant": variant,
          "mitsuba:sampler:sample_count": 4,
          "enableInteractive": True,
      },
  )
  ndc_attr.Set((1.2, 0.0, 1.5, 1.0))
  empty = engine.render()["color"]
  assert engine.is_converged()
  np.testing.assert_array_equal(empty, 0.0)
  ndc_attr.Set((-0.25, -0.25, 1.25, 1.25))
  restored = engine.render()["color"].astype(np.float32)
  assert not engine.is_converged()
  np.testing.assert_allclose(
      np.mean(restored[..., :3]), np.mean(ref["color"][..., :3]), atol=0.05
  )


def test_variant_change_dynamic():
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
  variant_attr = (
      test_helpers.create_render_settings(stage)
      .GetPrim()
      .GetAttribute("mitsuba:variant")
  )
  variant_attr.Set("scalar_rgb")

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  results_scalar = engine.render()

  # Change the variant setting dynamically without reconfiguring the engine
  variant_attr.Set("llvm_ad_rgb")
  results_llvm = engine.render()

  test_helpers.robust_assert_close(
      results_scalar["color"], results_llvm["color"], atol=0.05
  )


def test_seed_render_setting():
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
  render_settings = test_helpers.create_render_settings(
      stage, resolution=(64, 64), spp=1
  )
  settings_prim = render_settings.GetPrim()
  seed_attr = settings_prim.CreateAttribute(
      "mitsuba:seed", Sdf.ValueTypeNames.Int
  )
  seed_attr.Set(0)

  scene = mi.load_dict(usd_mitsuba.convert_to_mitsuba(stage))

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  hd_seed_0 = engine.render()["color"][..., :3]
  mi_seed_0 = np.array(mi.render(scene, spp=1, seed=0))
  np.testing.assert_allclose(hd_seed_0, mi_seed_0, rtol=1e-4, atol=1e-4)

  seed_attr.Set(42)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  hd_seed_42 = engine.render()["color"][..., :3]
  mi_seed_42 = np.array(mi.render(scene, spp=1, seed=42))
  np.testing.assert_allclose(hd_seed_42, mi_seed_42, rtol=1e-4, atol=1e-4)
  assert not np.allclose(hd_seed_0, hd_seed_42, atol=1e-4)


@pytest.mark.parametrize("jitter", [False, True])
@pytest.mark.parametrize("use_kernel_freezing", [False, True])
def test_batch_samples_per_pass(use_kernel_freezing: bool, jitter: bool):
  stage = test_helpers.open_test_stage("materials/mitsuba_bitmap.usda")
  UsdShade.Shader.Get(
      stage, "/root/_materials/ground/myshader/base_color"
  ).CreateInput("filter_type", Sdf.ValueTypeNames.String).Set("trilinear")
  camera = stage.GetPrimAtPath("/root/Camera/Camera")
  for name, type_name, value in (
      ("film:rfilter:type", Sdf.ValueTypeNames.String, "lanczos"),
      ("cone_scale", Sdf.ValueTypeNames.Float, 2.0),
      ("jitter", Sdf.ValueTypeNames.Bool, jitter),
  ):
    camera.CreateAttribute(f"mitsuba:sensor:{name}", type_name).Set(value)
  aovs = ("color", "albedo", "depth")
  settings = test_helpers.create_aov_render_settings(stage, aovs)
  settings.GetPrim().CreateAttribute(
      "mitsuba:sampler:type", Sdf.ValueTypeNames.String
  ).Set("stratified")

  engine = usd_render.RenderEngine(stage)
  for samples_per_pass, passes in (
      (4, (3, 3, 3, 4)),
      (9, (6, 7)),
      (9, (9, 9, 9)),
  ):
    engine.configure(
        hydra_delegate_id="HdMitsubaRendererPlugin",
        overrides={
            "mitsuba:sampler:sample_count": sum(passes),
            "mitsuba:batch_samples_per_pass": samples_per_pass,
            "mitsuba:use_kernel_freezing": use_kernel_freezing,
        },
    )
    results = engine.render()

    # As in a single pass, jittered rays filter textures for the total sample
    # count, and the pixel filter weights are only divided out once.
    scene_dict = usd_mitsuba.convert_to_mitsuba(stage)
    if jitter:
      scene_dict["_root_Camera_Camera"]["cone_scale"] /= np.sqrt(len(passes))
    scene = mi.load_dict(scene_dict)
    film_contents = []
    for i, spp in enumerate(passes):
      mi.render(scene, spp=spp, seed=mi.sample_tea_32(0, sum(passes[:i]))[0])
      film_contents.append(np.array(scene.sensors()[0].film().storage()))
    samples = np.sum(film_contents, axis=0)
    np.testing.assert_allclose(
        np.concatenate([results[aov] for aov in aovs], axis=-1),
        samples[..., :-1] / samples[..., -1:],
        rtol=1e-3,
        atol=1e-4,
    )


def test_integrator_depth_render_settings():
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
  plane = UsdGeom.Plane.Define(stage, "/World/Plane")
  plane.GetWidthAttr().Set(10)
  plane.GetLengthAttr().Set(10)

  settings_prim = test_helpers.create_render_settings(
      stage, resolution=(64, 64), spp=4
  ).GetPrim()
  settings_prim.CreateAttribute(
      "mitsuba:integrator:max_depth", Sdf.ValueTypeNames.Int
  ).Set(2)
  settings_prim.CreateAttribute(
      "mitsuba:integrator:rr_depth", Sdf.ValueTypeNames.Int
  ).Set(2)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  test_helpers.assert_hydra_equal_to_offline(
      stage, output_prefix="test_integrator_depth_2", spp=4, engine=engine
  )

  settings_prim.GetAttribute("mitsuba:integrator:max_depth").Set(6)
  settings_prim.GetAttribute("mitsuba:integrator:rr_depth").Set(4)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  test_helpers.assert_hydra_equal_to_offline(
      stage, output_prefix="test_integrator_depth_6", spp=4, engine=engine
  )


def test_interactive_default_max_depth_is_8():
  """Unauthored `max_depth` defaults to 8 only in interactive mode."""
  # Enclosed bright box with inward normals and high rr_depth so bounces > 8
  # dominate under unlimited depth.
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  room = UsdGeom.Mesh.Define(stage, "/World/Room")
  room.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
  room.GetPointsAttr().Set([
      Gf.Vec3f(x, y, z)
      for z in (-2.0, 2.0)
      for y in (-2.0, 2.0)
      for x in (-2.0, 2.0)
  ])
  room.GetFaceVertexCountsAttr().Set([4] * 6)
  room.GetFaceVertexIndicesAttr().Set(
      [0, 1, 3, 2, 5, 4, 6, 7, 4, 0, 2, 6, 1, 5, 7, 3, 4, 5, 1, 0, 2, 3, 7, 6]
  )
  room.GetDisplayColorAttr().Set([Gf.Vec3f(0.95, 0.95, 0.95)])
  cam = UsdGeom.Camera.Define(stage, "/World/Camera")
  cam.GetClippingRangeAttr().Set(Gf.Vec2f(0.1, 100.0))
  cam.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 1.5))
  light = UsdLux.SphereLight.Define(stage, "/World/Light")
  light.CreateTreatAsPointAttr(True)
  light.CreateIntensityAttr(10.0)
  light.AddTranslateOp().Set(Gf.Vec3d(0.0, 1.0, 0.0))

  rs = test_helpers.create_render_settings(stage, resolution=(32, 32), spp=32)
  rs.GetPrim().CreateAttribute(
      "mitsuba:integrator:rr_depth", Sdf.ValueTypeNames.Int
  ).Set(64)
  assert "max_depth" not in usd_mitsuba.convert_to_mitsuba(stage)["integrator"]

  # Batch mode keeps Mitsuba's native unlimited depth and matches offline.
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  batch_img, _ = test_helpers.assert_hydra_equal_to_offline(
      stage, output_prefix="test_batch_default_max_depth", spp=32, engine=engine
  )

  def render_override(overrides: dict[str, Any] | None = None) -> np.ndarray:
    engine.configure(
        hydra_delegate_id="HdMitsubaRendererPlugin", overrides=overrides
    )
    return engine.render()["color"]

  interactive_base: dict[str, Any] = {
      "enableInteractive": True,
      "mitsuba:interactive_samples_per_pass": 32,
      "mitsuba:interactive_downsample": 1,
  }
  interactive_img = render_override(interactive_base)
  interactive_mean = float(np.mean(interactive_img[..., :3]))
  assert interactive_mean > 0.1
  assert float(np.mean(batch_img[..., :3])) > 2.0 * interactive_mean

  np.testing.assert_allclose(
      render_override({**interactive_base, "mitsuba:integrator:max_depth": 8}),
      interactive_img,
      rtol=1e-5,
      atol=1e-5,
  )
  unlimited = render_override(
      {**interactive_base, "mitsuba:integrator:max_depth": -1}
  )
  assert float(np.mean(unlimited[..., :3])) > 2.0 * interactive_mean
  np.testing.assert_allclose(
      render_override(interactive_base), interactive_img, rtol=1e-5, atol=1e-5
  )
  np.testing.assert_allclose(render_override(), batch_img, rtol=1e-5, atol=1e-5)


def test_unsupported_integrator_setting_is_ignored():
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
  settings_prim = test_helpers.create_render_settings(
      stage, resolution=(64, 64), spp=4
  ).GetPrim()
  # The `direct` integrator does not support `max_depth`.
  settings_prim.CreateAttribute(
      "mitsuba:integrator:type", Sdf.ValueTypeNames.String
  ).Set("direct")
  settings_prim.CreateAttribute(
      "mitsuba:integrator:max_depth", Sdf.ValueTypeNames.Int
  ).Set(2)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  hd_image = engine.render()["color"][..., :3]

  scene_dict = usd_mitsuba.convert_to_mitsuba(stage)
  scene_dict["integrator"] = {"type": "direct"}
  mi_image = np.array(mi.render(mi.load_dict(scene_dict), spp=4))
  test_helpers.robust_assert_close(hd_image, mi_image, atol=0.05)


@pytest.mark.parametrize(
    "variant", ["llvm_ad_rgb", "cuda_ad_rgb", "metal_ad_rgb"]
)
def test_denoise_render_settings(variant: str):
  try:
    mi.set_variant(variant)
  except ImportError as error:
    pytest.skip(f"Variant {variant} is not available: {error}")

  stage = test_helpers.open_test_stage("render_settings/aovs.usda")
  # Request alpha to cover the RGBA denoising path.
  UsdRender.Var.Get(stage, "/root/Render/Vars/color").GetDataTypeAttr().Set(
      "color4f"
  )
  engine = usd_render.RenderEngine(stage)

  def render(denoise: bool | int, width: int | None = None, **extra):
    engine.configure(
        hydra_delegate_id="HdMitsubaRendererPlugin",
        width=width,
        overrides={
            "mitsuba:variant": variant,
            "mitsuba:sampler:sample_count": 1,
            "mitsuba:denoise": denoise,
            **extra,
        },
    )
    return engine.render()

  # Enabling denoising forces the box pixel filter in batch mode, even when
  # the camera explicitly authors another filter.
  default_depth = render(denoise=False)["depth"]
  error_mark = Tf.Error.Mark()
  denoised_results = render(denoise=True)
  assert not np.allclose(denoised_results["depth"], default_depth)

  pixel_filter_attr = stage.GetPrimAtPath(
      "/root/Camera/Camera"
  ).CreateAttribute(
      "mitsuba:sensor:film:pixel_filter:type", Sdf.ValueTypeNames.String
  )
  pixel_filter_attr.Set("tent")
  assert not np.allclose(
      render(denoise=False)["depth"], denoised_results["depth"]
  )
  np.testing.assert_allclose(
      render(denoise=True)["depth"], denoised_results["depth"], atol=1e-5
  )
  if any(
      "HDMITSUBA_ENABLE_OIDN" in error.commentary
      for error in error_mark.GetErrors()
  ):
    error_mark.Clear()
    pytest.skip("OpenImageDenoise is not enabled in this build")

  # Compare denoised output against a box-filtered noisy reference.
  pixel_filter_attr.Set("box")
  noisy_results = render(denoise=False)
  noisy_rgb = noisy_results["color"][..., :3]
  denoised_rgb = denoised_results["color"][..., :3]
  assert not np.allclose(denoised_rgb, noisy_rgb)
  np.testing.assert_allclose(
      np.mean(denoised_rgb), np.mean(noisy_rgb), atol=0.05
  )
  np.testing.assert_array_equal(
      denoised_results["color"][..., 3], noisy_results["color"][..., 3]
  )
  for aov_name in ("albedo", "normal", "depth"):
    np.testing.assert_allclose(
        denoised_results[aov_name], noisy_results[aov_name], atol=1e-5
    )

  # Hosts like Houdini Solaris pass toggle settings as integers (0 / 1).
  np.testing.assert_allclose(
      render(denoise=1)["color"][..., :3], denoised_rgb, rtol=1e-5, atol=1e-5
  )
  np.testing.assert_allclose(
      render(denoise=0)["color"][..., :3], noisy_rgb, rtol=1e-5, atol=1e-5
  )

  # Exercise denoiser cache across resolution switches and eviction.
  assert render(denoise=True, width=64)["color"].shape == (64, 64, 4)
  np.testing.assert_allclose(
      render(denoise=True)["color"][..., :3], denoised_rgb, rtol=1e-5, atol=1e-5
  )
  assert render(denoise=True, width=32)["color"].shape == (32, 32, 4)

  # Requesting normals without albedo falls back to unguided color denoising.
  UsdRender.Product(
      stage.GetPrimAtPath("/root/Render/Products/MainOutput")
  ).GetOrderedVarsRel().SetTargets([
      Sdf.Path("/root/Render/Vars/color"),
      Sdf.Path("/root/Render/Vars/normal"),
  ])
  unguided_results = render(denoise=True)
  unguided_rgb = unguided_results["color"][..., :3]
  assert not np.allclose(unguided_rgb, noisy_rgb)
  assert not np.allclose(unguided_rgb, denoised_rgb)
  np.testing.assert_allclose(
      unguided_results["normal"], noisy_results["normal"], atol=1e-5
  )

  # User-configured `aov` integrator prepends its channels before Hydra AOVs;
  # guided denoising must offset albedo/normal channels past user AOVs.
  UsdRender.Product(
      stage.GetPrimAtPath("/root/Render/Products/MainOutput")
  ).GetOrderedVarsRel().SetTargets([
      Sdf.Path("/root/Render/Vars/color"),
      Sdf.Path("/root/Render/Vars/albedo"),
      Sdf.Path("/root/Render/Vars/normal"),
  ])
  settings_prim = stage.GetPrimAtPath("/root/Render/Settings")
  settings_prim.CreateAttribute(
      "mitsuba:integrator:type", Sdf.ValueTypeNames.String
  ).Set("aov")
  settings_prim.CreateAttribute(
      "mitsuba:integrator:aovs", Sdf.ValueTypeNames.String
  ).Set("dd.y:depth")
  settings_prim.CreateAttribute(
      "mitsuba:integrator:sub:type", Sdf.ValueTypeNames.String
  ).Set("path")
  user_aov_denoised = render(denoise=True)
  np.testing.assert_allclose(
      user_aov_denoised["color"][..., :3], denoised_rgb, rtol=1e-5, atol=1e-5
  )
  np.testing.assert_allclose(
      user_aov_denoised["albedo"], noisy_results["albedo"], atol=1e-5
  )
  np.testing.assert_allclose(
      user_aov_denoised["normal"], noisy_results["normal"], atol=1e-5
  )

  # Cropped denoising writes denoised RGB inside the crop, preserves alpha and
  # guide AOVs inside, and zeroes outside.
  crop = {"dataWindowNDC": Gf.Vec4f(0.25, 0.25, 0.75, 0.75)}
  cropped_noisy = render(denoise=False, width=64, **crop)
  cropped_denoised = render(denoise=True, width=64, **crop)
  outside = np.ones((64, 64), dtype=bool)
  outside[16:48, 16:48] = False
  for name in ("color", "albedo", "normal"):
    np.testing.assert_array_equal(cropped_denoised[name][outside], 0.0)
  np.testing.assert_array_equal(
      cropped_denoised["color"][16:48, 16:48, 3],
      cropped_noisy["color"][16:48, 16:48, 3],
  )
  for name in ("albedo", "normal"):
    np.testing.assert_allclose(
        cropped_denoised[name], cropped_noisy[name], atol=1e-5
    )
  assert not np.allclose(
      cropped_denoised["color"][16:48, 16:48, :3],
      cropped_noisy["color"][16:48, 16:48, :3],
  )

  # Integrator-emitted `albedo.{R,G,B}` and `sh_normal.{X,Y,Z}` guide
  # denoising even when Hydra requests only `color`.
  UsdRender.Product(
      stage.GetPrimAtPath("/root/Render/Products/MainOutput")
  ).GetOrderedVarsRel().SetTargets([Sdf.Path("/root/Render/Vars/color")])
  settings_prim.GetAttribute("mitsuba:integrator:aovs").Set(
      "albedo:albedo,sh_normal:sh_normal"
  )
  np.testing.assert_allclose(
      render(denoise=True)["color"][..., :3], denoised_rgb, rtol=1e-5, atol=1e-5
  )


def test_render_settings_prim_precedence():
  """The active RenderSettings prim applies, unless it is overridden."""
  stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
  settings_prim = test_helpers.create_render_settings(
      stage, resolution=(16, 16), spp=1
  ).GetPrim()
  layer = stage.GetRootLayer()
  Sdf.CopySpec(layer, settings_prim.GetPath(), layer, "/Render/Other")
  engine = usd_render.RenderEngine(stage)

  def render(render_settings_path: str | None = None, **overrides: int):
    engine.configure(
        hydra_delegate_id="HdMitsubaRendererPlugin",
        render_settings_path=render_settings_path,
        overrides={f"mitsuba:integrator:{k}": v for k, v in overrides.items()},
    )
    return engine.render()["color"][..., :3]

  image_default = render()
  # Authored after configuring the engine, the setting only reaches the render
  # delegate through the prim, like in hosts that do not forward its attributes.
  settings_prim.CreateAttribute(
      "mitsuba:integrator:max_depth", Sdf.ValueTypeNames.Int
  ).Set(1)
  image_limited = engine.render()["color"][..., :3]
  assert not np.allclose(image_limited, image_default, atol=0.05)
  # Editing another RenderSettings prim has no effect.
  stage.GetPrimAtPath("/Render/Other").CreateAttribute(
      "mitsuba:seed", Sdf.ValueTypeNames.Int
  ).Set(0)
  np.testing.assert_allclose(
      engine.render()["color"][..., :3], image_limited, atol=1e-4
  )
  # Overrides take precedence over the prim.
  assert not np.allclose(render(max_depth=2), image_limited, atol=0.05)
  # Switching to the other prim drops the settings of the previous one.
  np.testing.assert_allclose(render("/Render/Other"), image_default, atol=1e-4)


def test_integrator_parameters():
  def _register_flat_color(*_):
    if not mi.variant():
      return

    class _FlatColorIntegrator(mi.SamplingIntegrator):

      def __init__(self, props: mi.Properties):
        super().__init__(props)
        self._tint = tuple(props.get("tint", (0.1, 0.2, 0.3)))

      def sample(self, scene, sampler, ray, medium=None, active=True):
        del scene, sampler, ray, medium, active
        return mi.Color3f(*self._tint), True

    mi.register_integrator("_test_flat_color", _FlatColorIntegrator)

  mi.detail.add_variant_callback(_register_flat_color)
  try:
    _register_flat_color()

    stage = Usd.Stage.Open(f"{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda")
    render_settings = test_helpers.create_render_settings(
        stage, resolution=(16, 16), spp=1
    )
    settings_prim = render_settings.GetPrim()
    settings_prim.CreateAttribute(
        "mitsuba:integrator:type", Sdf.ValueTypeNames.String
    ).Set("_test_flat_color")
    tint_attr = settings_prim.CreateAttribute(
        "mitsuba:integrator:tint", Sdf.ValueTypeNames.Color3f
    )
    tint_attr.Set(Gf.Vec3f(0.25, 0.5, 0.75))

    engine = usd_render.RenderEngine(stage)
    engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
    np.testing.assert_allclose(
        engine.render()["color"][0, 0, :3], [0.25, 0.5, 0.75], atol=1e-5
    )

    # Edits to the RenderSettings prim (including attribute removal) are picked
    # up on the next render without reconfiguring the engine.
    tint_attr.Set(Gf.Vec3f(0.8, 0.4, 0.2))
    np.testing.assert_allclose(
        engine.render()["color"][0, 0, :3], [0.8, 0.4, 0.2], atol=1e-5
    )

    settings_prim.RemoveProperty("mitsuba:integrator:tint")
    np.testing.assert_allclose(
        engine.render()["color"][0, 0, :3], [0.1, 0.2, 0.3], atol=1e-5
    )
  finally:
    mi.detail.remove_variant_callback(_register_flat_color)


def test_switch_active_render_settings_prim():
  stage = test_helpers.open_test_stage("shapes/cube.usda")
  first_settings = UsdRender.Settings.Define(stage, "/Render/FirstSettings")
  first_settings.CreateResolutionAttr().Set(Gf.Vec2i(8, 8))
  sample_count_attr = first_settings.GetPrim().CreateAttribute(
      "mitsuba:sampler:sample_count", Sdf.ValueTypeNames.Int
  )
  sample_count_attr.Set(4)

  second_settings = UsdRender.Settings.Define(stage, "/Render/SecondSettings")
  second_settings.CreateResolutionAttr().Set(Gf.Vec2i(16, 12))
  second_settings.GetPrim().CreateAttribute(
      "mitsuba:sampler:sample_count", Sdf.ValueTypeNames.Int
  ).Set(12)

  stage.SetMetadata(
      UsdRender.Tokens.renderSettingsPrimPath, "/Render/FirstSettings"
  )

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      overrides={"enableInteractive": True},
  )
  # Edits between configure() and the first render() are not shadowed.
  sample_count_attr.Set(6)
  first = engine.render()["color"]
  assert first.shape[:2] == (8, 8)
  assert engine.get_render_stats()["totalSamples"] == 6

  # Switch active UsdRenderSettings via stage metadata without reconfiguring.
  stage.SetMetadata(
      UsdRender.Tokens.renderSettingsPrimPath, "/Render/SecondSettings"
  )
  second = engine.render()["color"]
  assert second.shape[:2] == (12, 16)
  assert engine.get_render_stats()["totalSamples"] == 12

  # Deactivating an inactive prim preserves active settings; deactivating the
  # active prim reverts to defaults (including resolution) without letting
  # another prim take over.
  first_settings.GetPrim().SetActive(False)
  engine.render()
  assert engine.get_render_stats()["totalSamples"] == 12

  second_settings.GetPrim().SetActive(False)
  first_settings.GetPrim().SetActive(True)
  sample_count_attr.Set(7)
  deactivated = engine.render()["color"]
  assert deactivated.shape[:2] != (12, 16)
  assert engine.get_render_stats()["totalSamples"] == 128
  assert usd_render_settings.get_render_settings(stage) is None

  # Switching from an active prim to a deactivated prim clears stale settings.
  stage.SetMetadata(
      UsdRender.Tokens.renderSettingsPrimPath, "/Render/FirstSettings"
  )
  assert engine.render()["color"].shape[:2] == (8, 8)
  assert engine.get_render_stats()["totalSamples"] == 7
  stage.SetMetadata(
      UsdRender.Tokens.renderSettingsPrimPath, "/Render/SecondSettings"
  )
  engine.render()
  assert engine.get_render_stats()["totalSamples"] == 128
  assert usd_render_settings.get_render_settings(stage) is None

  # Removing the active prim reverts to defaults without letting another prim
  # take over.
  second_settings.GetPrim().SetActive(True)
  assert engine.render()["color"].shape[:2] == (12, 16)
  assert engine.get_render_stats()["totalSamples"] == 12
  stage.RemovePrim("/Render/SecondSettings")
  engine.render()
  assert engine.get_render_stats()["totalSamples"] == 128
  assert usd_render_settings.get_render_settings(stage) is None

  # Removing an authored property on the active prim restores its default.
  stage.SetMetadata(
      UsdRender.Tokens.renderSettingsPrimPath, "/Render/FirstSettings"
  )
  first_settings.GetPrim().RemoveProperty("mitsuba:sampler:sample_count")
  engine.render()
  assert engine.get_render_stats()["totalSamples"] == 128


def test_nested_integrator_settings():
  stage = test_helpers.open_test_stage("render_settings/nested_integrator.usda")
  settings_prim = stage.GetPrimAtPath("/Render/Settings")

  # Invalid non-string `:type` or empty `:id` entries must not create ghost
  # child specs.
  settings_prim.CreateAttribute(
      "mitsuba:integrator:ghost_int:type", Sdf.ValueTypeNames.Int
  ).Set(123)
  settings_prim.CreateAttribute(
      "mitsuba:integrator:ghost_empty:id", Sdf.ValueTypeNames.String
  ).Set("")

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  outputs = engine.render()
  image_hd = outputs["color"]
  assert "albedo" in outputs
  scene_dict = usd_mitsuba.convert_to_mitsuba(stage)
  image_mi = np.array(mi.render(mi.load_dict(scene_dict), spp=4))
  test_helpers.robust_assert_close(
      image_hd[..., :3], image_mi[..., :3], atol=0.05
  )
  np.testing.assert_allclose(image_hd[0, 0, :3], [0.2, 0.4, 0.6], atol=1e-4)
  assert np.mean(image_hd[16, 16, :3]) > 0.25

  # Deprecated `mitsuba:integrator:hide_emitters` is ignored in both pipelines.
  settings_prim.CreateAttribute(
      "mitsuba:integrator:hide_emitters", Sdf.ValueTypeNames.Bool
  ).Set(True)
  ignored_hd = engine.render()["color"]
  np.testing.assert_allclose(ignored_hd[0, 0, :3], [0.2, 0.4, 0.6], atol=1e-4)
  ignored_dict = usd_mitsuba.convert_to_mitsuba(stage)["integrator"]
  assert "hide_emitters" not in ignored_dict
  assert "hide_emitters" not in ignored_dict["integrator"]

  # Incompatible plugin type (`diffuse`) falls back to the default `path`
  # tracer, and malformed child entries warn and are skipped without aborting
  # the valid parent integrator.
  type_attr = settings_prim.GetAttribute("mitsuba:integrator:type")
  type_attr.Set("diffuse")
  assert np.mean(engine.render()["color"][16, 16, :3]) > 0.25
  type_attr.Set("aov")
  settings_prim.CreateAttribute(
      "mitsuba:integrator:missing_child:max_depth", Sdf.ValueTypeNames.Int
  ).Set(2)
  for bad_name, bad_type in [
      ("bad_rgb", "rgb"),
      ("bad_vec", "vector"),
      ("bad_spec", "spectrum"),
      ("bad_plugin", "nonexistent_plugin"),
  ]:
    settings_prim.CreateAttribute(
        f"mitsuba:integrator:{bad_name}:type", Sdf.ValueTypeNames.String
    ).Set(bad_type)
  assert np.mean(engine.render()["color"][16, 16, :3]) > 0.25


def test_sampler_render_settings():
  stage = test_helpers.open_test_stage(
      "render_settings/sampler_stratified.usda"
  )

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id="HdMitsubaRendererPlugin")
  stratified_hd, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix="test_sampler_stratified",
      spp=None,
      atol=0.05,
      engine=engine,
  )
  assert engine.get_render_stats()["totalSamples"] == 16

  # Host overrides take precedence over the prim-authored sample count.
  override_engine = usd_render.RenderEngine(stage)
  override_engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      overrides={"mitsuba:sampler:sample_count": 8},
  )
  override_engine.render()
  assert override_engine.get_render_stats()["totalSamples"] == 8
  override_engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      overrides={"mitsuba:sampler:sample_count": 12},
  )
  override_engine.render()
  assert override_engine.get_render_stats()["totalSamples"] == 12

  # Live update of sampler plugin type without calling configure(), and
  # graceful fallback when an invalid sampler type is specified.
  settings_prim = stage.GetPrimAtPath("/Render/Settings")
  sampler_type_attr = settings_prim.GetAttribute("mitsuba:sampler:type")
  sampler_type_attr.Set("nonexistent_sampler")
  assert np.max(engine.render()["color"][..., :3]) > 0.1
  sampler_type_attr.Set("independent")
  independent_hd = engine.render()["color"]
  assert not np.allclose(
      stratified_hd[..., :3], independent_hd[..., :3], atol=1e-4
  )

  # Interactive progressive rendering uses `independent` so structured samplers
  # with `jitter = false` do not collapse 1-SPP passes to identical grids.
  sampler_type_attr.Set("stratified")
  engine.configure(
      hydra_delegate_id="HdMitsubaRendererPlugin",
      overrides={
          "enableInteractive": True,
          "mitsuba:sampler:sample_count": 2,
      },
  )
  pass1 = engine.render()["color"]
  pass2 = engine.render()["color"]
  assert not np.allclose(pass1[..., :3], pass2[..., :3], atol=1e-4)


@pytest.mark.parametrize(
    ("variant", "backend"),
    [
        ("llvm_ad_rgb", dr.JitBackend.LLVM),
        ("cuda_ad_rgb", dr.JitBackend.CUDA),
        ("metal_ad_rgb", dr.JitBackend.Metal),
    ],
)
def test_cross_thread_teardown_releases_buffers(
    variant: str, backend: dr.JitBackend
):
  try:
    mi.set_variant(variant)
  except ImportError as error:
    pytest.skip(f"Variant {variant} is not available: {error}")

  stage = Usd.Stage.Open(
      f"{test_helpers.TEST_ASSETS_PATH}/render_settings/aovs.usda"
  )

  def render_and_destroy_on_worker() -> int:
    engine = usd_render.RenderEngine(stage)
    for width in (128, 64):
      engine.configure(
          hydra_delegate_id="HdMitsubaRendererPlugin",
          width=width,
          overrides={
              "mitsuba:variant": variant,
              "mitsuba:sampler:sample_count": 1,
          },
      )
      engine.render()
    holder = [engine]
    del engine
    worker = threading.Thread(target=holder.clear)
    worker.start()
    worker.join()
    gc.collect()
    dr.sync_thread()
    dr.flush_malloc_cache()
    dr.detail.malloc_clear_statistics()
    return dr.detail.malloc_watermark(backend)

  baseline = render_and_destroy_on_worker()
  after = render_and_destroy_on_worker()
  assert after == baseline


def test_mitsuba_plugin_specs_usda():
  stage = test_helpers.open_test_stage(
      "render_settings/mitsuba_plugin_specs.usda"
  )
  image_hd, image_mi = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix="test_mitsuba_plugin_specs_usda",
      spp=None,
  )
  assert np.max(image_mi) > 0.1
  # Corner pixel hits the backdrop, verifying `mitsuba:shape:flip_normals = 1`.
  assert np.mean(image_hd[0, -1, :3]) > 0.1


def test_temporal_optix_denoising():
  try:
    mi.set_variant("cuda_ad_rgb")
  except ImportError as error:
    pytest.skip(f"Variant cuda_ad_rgb is not available: {error}")

  state = {"frame": 0, "flow": (0.0, 0.0)}

  def _register_temporal_integrator(*_):
    if mi.variant() != "cuda_ad_rgb":
      return

    class _TemporalTestIntegrator(mi.SamplingIntegrator):

      def aov_names(self, film: mi.Film) -> list[str]:
        del film
        return [
            "albedo.R",
            "albedo.G",
            "albedo.B",
            "sh_normal.X",
            "sh_normal.Y",
            "sh_normal.Z",
            "flow.X",
            "flow.Y",
        ]

      def render(self, scene, sensor, *_):
        del scene
        w, h = sensor.film().crop_size()
        out = np.empty((h, w, 11), dtype=np.float32)
        out[..., :3] = (
            np.random.default_rng(state["frame"]).random((h, w, 3)) > 0.5
        ) * 2.0
        out[..., 3:6] = 0.5
        out[..., 6:9] = (0.0, 0.0, 1.0)
        out[..., 9:11] = state["flow"]
        return mi.TensorXf(out)

    mi.register_integrator("_test_temporal_denoise", _TemporalTestIntegrator)

  mi.detail.add_variant_callback(_register_temporal_integrator)
  try:
    _register_temporal_integrator()

    stage = test_helpers.open_test_stage("shapes/cube.usda")
    UsdGeom.Camera.Define(stage, "/root/Camera/Camera2")
    cam_translate = stage.GetPrimAtPath("/root/Camera").GetAttribute(
        "xformOp:translate"
    )
    test_helpers.create_render_settings(stage, resolution=(32, 32), spp=1)
    base_overrides: dict[str, Any] = {
        "mitsuba:integrator:type": "_test_temporal_denoise",
        "mitsuba:use_kernel_freezing": False,
        "mitsuba:denoise": True,
    }

    def configure(
        eng: usd_render.RenderEngine,
        *,
        camera: str = "/root/Camera/Camera",
        width: int | None = None,
        overrides: dict[str, Any] | None = None,
    ) -> None:
      eng.configure(
          hydra_delegate_id="HdMitsubaRendererPlugin",
          camera_path=camera,
          width=width,
          overrides={**base_overrides, **(overrides or {})},
      )

    def make_engine(**kwargs: Any) -> usd_render.RenderEngine:
      eng = usd_render.RenderEngine(stage)
      configure(eng, **kwargs)
      return eng

    def render_frame(
        eng: usd_render.RenderEngine,
        frame_idx: int,
        flow: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
      state["frame"], state["flow"] = frame_idx, flow
      return eng.render()["color"][..., :3].copy()

    def nudge_camera() -> None:
      cam_translate.Set(cam_translate.Get() + Gf.Vec3d(0.1, 0, 0))

    fresh_f1 = render_frame(make_engine(), 1)

    # Temporal carryover across moving-camera frames (zero vs non-zero flow).
    eng = make_engine()
    fresh_f0 = render_frame(eng, 0)
    nudge_camera()
    temp_f1_zflow = render_frame(eng, 1)
    assert np.max(np.abs(temp_f1_zflow - fresh_f1)) > 0.01

    eng_flow = make_engine()
    render_frame(eng_flow, 0)
    nudge_camera()
    temp_f1_sflow = render_frame(eng_flow, 1, flow=(4.0, -3.0))
    assert np.max(np.abs(temp_f1_sflow - temp_f1_zflow)) > 0.005

    # Single-pass interactive preserves temporal history; multi-pass disables it.
    inter_base = {
        "enableInteractive": True,
        "mitsuba:interactive_downsample": 1,
    }
    eng_inter = make_engine(overrides=inter_base)
    render_frame(eng_inter, 0)
    nudge_camera()
    np.testing.assert_allclose(
        render_frame(eng_inter, 1), temp_f1_zflow, rtol=1e-5, atol=1e-5
    )

    configure(
        eng_inter,
        overrides={
            **inter_base,
            "mitsuba:sampler:sample_count": 4,
            "mitsuba:interactive_samples_per_pass": 1,
        },
    )
    assert np.max(np.abs(render_frame(eng_inter, 0) - fresh_f0)) > 0.01

    # Interactive denoise toggle resets temporal history without rebuilding sensors.
    eng_toggle = make_engine(overrides=inter_base)
    render_frame(eng_toggle, 0)
    configure(eng_toggle, overrides={**inter_base, "mitsuba:denoise": False})
    nudge_camera()
    render_frame(eng_toggle, 0)
    configure(eng_toggle, overrides={**inter_base, "mitsuba:denoise": True})
    nudge_camera()
    reset_f1 = render_frame(eng_toggle, 1)
    assert np.max(np.abs(temp_f1_zflow - reset_f1)) > 0.01

    # Remaining invalidations also reset cached temporal history.
    def resize_and_back(e: usd_render.RenderEngine) -> None:
      configure(e, width=16)
      render_frame(e, 0)
      configure(e)

    mesh = UsdGeom.Mesh.Get(stage, "/root/Cube/Cube")
    mesh_pts = list(mesh.GetPointsAttr().Get())
    mesh_pts[0] += Gf.Vec3f(0, 0, 0.1)
    for action in (
        resize_and_back,
        lambda e: configure(e, overrides={"mitsuba:integrator:id": "alt"}),
        lambda _: stage.GetPrimAtPath(
            "/root/_materials/Material/Principled_BSDF"
        )
        .GetAttribute("inputs:diffuseColor")
        .Set(Gf.Vec3f(0.4, 0.5, 0.5)),
        lambda _: stage.GetPrimAtPath("/root/Light/Light")
        .GetAttribute("inputs:intensity")
        .Set(100.0),
        lambda _: mesh.GetPointsAttr().Set(mesh_pts),
        lambda e: configure(e, camera="/root/Camera/Camera2"),
        lambda _: UsdGeom.Sphere.Define(stage, "/root/ExtraSphere"),
    ):
      e = make_engine()
      render_frame(e, 0)
      action(e)
      np.testing.assert_allclose(
          render_frame(e, 1), reset_f1, rtol=1e-5, atol=1e-5
      )
  finally:
    mi.detail.remove_variant_callback(_register_temporal_integrator)


def test_non_sampling_integrator_aovs():
  variant = mi.variant()
  stage = test_helpers.open_test_stage("render_settings/aovs.usda")
  engine = usd_render.RenderEngine(stage)

  def render(
      integrator: str, overrides: dict[str, Any] | None = None
  ) -> dict[str, np.ndarray]:
    engine.configure(
        hydra_delegate_id="HdMitsubaRendererPlugin",
        width=32,
        overrides={
            "mitsuba:variant": variant,
            "mitsuba:integrator:type": integrator,
            "mitsuba:sampler:sample_count": 1,
            **(overrides or {}),
        },
    )
    return engine.render()

  # Built-in non-SamplingIntegrator (`ptracer`) skips the `aov` wrapper and
  # zero-fills unsupported Hydra AOVs.
  path_out = render("path")
  assert np.any(path_out["depth"] > 0.0)
  ptracer_out = render("ptracer")
  assert np.max(ptracer_out["color"][..., :3]) > 0.0
  for name in ("albedo", "normal", "depth"):
    np.testing.assert_array_equal(ptracer_out[name], 0.0)

  # Offline translator matches `hdMitsuba` by skipping the `aov` wrapper.
  stage.GetPrimAtPath("/root/Render/Settings").CreateAttribute(
      "mitsuba:integrator:type", Sdf.ValueTypeNames.String
  ).Set("ptracer")
  scene_dict = usd_mitsuba.convert_to_mitsuba(stage, variant_name=variant)
  assert scene_dict["integrator"] == {"type": "ptracer"}
  assert isinstance(mi.load_dict(scene_dict).integrator(), mi.AdjointIntegrator)

  # AOV-only pass with `ptracer` runs bare `aov` in both Hydra and offline.
  product = UsdRender.Product.Get(stage, "/root/Render/Products/MainOutput")
  orig_vars = list(product.GetOrderedVarsRel().GetTargets())
  product.GetOrderedVarsRel().SetTargets(orig_vars[1:])
  ptracer_aov = render("ptracer")
  for name in ("albedo", "normal", "depth"):
    test_helpers.robust_assert_close(
        ptracer_aov[name], path_out[name], atol=0.05
    )
  assert usd_mitsuba.convert_to_mitsuba(stage, variant_name=variant)[
      "integrator"
  ] == {"type": "aov", "aovs": "albedo:albedo,normal:sh_normal,depth:depth"}
  product.GetOrderedVarsRel().SetTargets(orig_vars)

  # Non-SamplingIntegrator emitting standard Mitsuba AOV channels passes them
  # through while zero-filling any unemitted AOVs.
  class _GuideAdjointIntegrator(mi.AdjointIntegrator):

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self._emit_guides = bool(props.get("emit_guides", True))
      self._emit_depth = bool(props.get("emit_depth", False))

    def aov_names(self, film: mi.Film) -> list[str]:
      del film
      names: list[str] = []
      if self._emit_guides:
        names.extend(f"albedo.{c}" for c in "RGB")
        names.extend(f"sh_normal.{c}" for c in "XYZ")
      if self._emit_depth:
        names.append("depth.T")
      return names

    def render(self, scene, sensor, *_):
      del scene
      w, h = sensor.film().crop_size()
      extra = 6 * int(self._emit_guides) + int(self._emit_depth)
      out = np.empty((h, w, 3 + extra), dtype=np.float32)
      out[..., :3] = (np.random.default_rng(0).random((h, w, 3)) > 0.5) * 2.0
      offset = 3
      if self._emit_guides:
        out[..., offset : offset + 3] = (0.2, 0.4, 0.6)
        out[..., offset + 3 : offset + 6] = (0.0, 0.0, 1.0)
        offset += 6
      if self._emit_depth:
        out[..., offset] = 3.5
      return mi.TensorXf(out)

  mi.register_integrator("_test_guide_adjoint", _GuideAdjointIntegrator)

  guided = render(
      "_test_guide_adjoint",
      {"mitsuba:integrator:emit_guides": True},
  )
  np.testing.assert_allclose(guided["albedo"] - [0.2, 0.4, 0.6], 0.0, atol=1e-5)
  np.testing.assert_allclose(guided["normal"] - [0.0, 0.0, 1.0], 0.0, atol=1e-5)
  np.testing.assert_array_equal(guided["depth"], 0.0)

  depth_only = render(
      "_test_guide_adjoint",
      {
          "mitsuba:integrator:emit_guides": False,
          "mitsuba:integrator:emit_depth": True,
      },
  )
  np.testing.assert_allclose(depth_only["depth"], 3.5, atol=1e-5)
  for name in ("albedo", "normal"):
    np.testing.assert_array_equal(depth_only[name], 0.0)

  unguided = render(
      "_test_guide_adjoint",
      {"mitsuba:integrator:emit_guides": False},
  )
  for name in ("albedo", "normal", "depth"):
    np.testing.assert_array_equal(unguided[name], 0.0)

  if variant == "cuda_ad_rgb":
    den_guided = render(
        "_test_guide_adjoint",
        {"mitsuba:integrator:emit_guides": True, "mitsuba:denoise": True},
    )
    den_unguided = render(
        "_test_guide_adjoint",
        {"mitsuba:integrator:emit_guides": False, "mitsuba:denoise": True},
    )
    assert not np.allclose(
        den_guided["color"][..., :3], guided["color"][..., :3]
    )
    assert not np.allclose(
        den_guided["color"][..., :3], den_unguided["color"][..., :3]
    )
