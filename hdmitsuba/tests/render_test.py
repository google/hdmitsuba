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

"""Tests for the hdMitsuba render delegate."""

from __future__ import annotations

import mitsuba as mi
import numpy as np
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender
from pxr import UsdShade
import pytest

from hdmitsuba.tests import test_helpers
import usd_render


@pytest.fixture(autouse=True)
def _set_mitsuba_variant():
  mi.set_variant('cuda_ad_rgb', 'llvm_ad_rgb')


def test_alpha_channel():
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Sphere.Define(stage, '/sphere')
  camera = UsdGeom.Camera.Define(stage, '/camera')
  camera.AddTranslateOp().Set((0, 0, 5))
  light = UsdLux.DistantLight.Define(stage, '/light')
  light.CreateIntensityAttr(1.0)
  test_helpers.create_render_settings(
      stage, resolution=(32, 32), spp=4, color_data_type='color4f'
  )

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/camera'
  )
  image = engine.render()['color']
  assert image.shape[2] == 4
  np.testing.assert_allclose(image[16, 16, 3], 1.0, atol=1e-6)
  np.testing.assert_allclose(image[0, 0], [0.0, 0.0, 0.0, 0.0], atol=1e-6)

  # Requesting a 3-channel buffer switches the film back to RGB.
  UsdRender.Var.Get(stage, '/Render/Vars/color').GetDataTypeAttr().Set(
      'color3f'
  )
  rgb_image = engine.render()['color']
  np.testing.assert_allclose(rgb_image, image[..., :3], atol=1e-6)

  # Leaving dataType empty falls back to the delegate's default descriptor
  # (RGBA, required by Hydra hosts such as Blender).
  UsdRender.Var.Get(stage, '/Render/Vars/color').GetDataTypeAttr().Set('')
  default_image = engine.render()['color']
  assert default_image.shape[2] == 4
  np.testing.assert_allclose(default_image, image, atol=1e-6)


def test_purposes_update_dynamically():
  stage = Usd.Stage.CreateInMemory()
  stage.GetRootLayer().subLayerPaths.append(
      f'{test_helpers.TEST_ASSETS_PATH}/shapes/implicit_surfaces.usda'
  )
  test_helpers.create_render_settings(stage, resolution=(64, 64), spp=4)
  UsdGeom.Imageable.Get(stage, '/root/Sphere').CreatePurposeAttr(
      UsdGeom.Tokens.render
  )
  for path in ('/root/CylinderZ', '/root/Instancer'):
    UsdGeom.Imageable.Get(stage, path).CreatePurposeAttr(UsdGeom.Tokens.proxy)

  engine = usd_render.RenderEngine(stage)

  def render(purposes: list[str] | None = None) -> np.ndarray:
    if purposes is not None:
      engine.configure(
          hydra_delegate_id='HdMitsubaRendererPlugin', purposes=purposes
      )
    return engine.render()['color']

  def fresh_render(purposes: list[str]) -> np.ndarray:
    ref = usd_render.RenderEngine(stage)
    ref.configure(
        hydra_delegate_id='HdMitsubaRendererPlugin', purposes=purposes
    )
    return ref.render()['color']

  # Sync proxy shapes (`#` sub-shapes and PointInstancer), then disable them.
  with_proxy = render(['default', 'proxy'])
  with_render = render(['default', 'render'])
  assert np.max(np.abs(with_render - with_proxy)) > 0.3
  np.testing.assert_allclose(
      with_render, fresh_render(['default', 'render']), atol=1e-5
  )

  # Live USD purpose edit + material edit while excluded + re-enable.
  sphere_purpose = UsdGeom.Imageable.Get(stage, '/root/Sphere').GetPurposeAttr()
  sphere_purpose.Set(UsdGeom.Tokens.proxy)
  default_only = render()
  assert np.max(np.abs(default_only - with_render)) > 0.3
  np.testing.assert_allclose(default_only, fresh_render(['default']), atol=1e-5)

  UsdShade.Shader.Get(stage, '/root/_materials/Red/Principled_BSDF').GetInput(
      'diffuseColor'
  ).Set((0.05, 0.9, 0.05))
  np.testing.assert_allclose(render(), default_only, atol=1e-5)

  sphere_purpose.Set(UsdGeom.Tokens.render)
  reenabled = render()
  assert np.max(np.abs(reenabled - with_render)) > 0.3
  np.testing.assert_allclose(
      reenabled, fresh_render(['default', 'render']), atol=1e-5
  )

  # Empty purposes renders everything.
  all_purposes = render([])
  assert np.max(np.abs(all_purposes - reenabled)) > 0.3
  np.testing.assert_allclose(all_purposes, fresh_render([]), atol=1e-5)
