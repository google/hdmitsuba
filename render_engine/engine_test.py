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

from __future__ import annotations

import numpy as np
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender
import pytest

import usd_render

_RENDER_SETTINGS_PATH = '/Render/PrimarySettings'


@pytest.fixture(params=['HdMitsubaRendererPlugin', 'HdEmbreeRendererPlugin'])
def delegate_id(request: pytest.FixtureRequest) -> str:
  if request.param not in usd_render.get_registered_renderers():
    pytest.skip(f'{request.param} not available')
  return request.param


def _create_stage() -> Usd.Stage:
  stage = Usd.Stage.CreateInMemory()

  mesh = UsdGeom.Mesh.Define(stage, '/mesh')
  mesh.GetPointsAttr().Set([(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)])
  mesh.GetFaceVertexCountsAttr().Set([4])
  mesh.GetFaceVertexIndicesAttr().Set([3, 2, 1, 0])

  UsdLux.DomeLight.Define(stage, '/World/dome_light')

  camera = UsdGeom.Camera.Define(stage, '/World/camera')
  camera.AddTranslateOp().Set((4, 5, 6))
  camera.AddRotateXOp().Set(-40)
  camera.AddRotateYOp().Set(30)
  camera.GetHorizontalApertureOffsetAttr().Set(0.1)
  camera.GetVerticalApertureOffsetAttr().Set(-0.3)
  settings = UsdRender.Settings.Define(stage, _RENDER_SETTINGS_PATH)
  settings.CreateCameraRel().SetTargets(['/World/camera'])
  stage.GetRootLayer().renderSettingsPrimPath = _RENDER_SETTINGS_PATH
  return stage


def test_basic_render(delegate_id: str):
  stage = _create_stage()
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=100,
  )
  images = engine.render()
  assert images is not None
  assert 'color' in images
  assert np.mean(images['color']) > 0.1


def test_render_different_cameras(delegate_id: str):
  stage = _create_stage()
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=100,
      camera_path='/World/camera',
  )
  images = engine.render()
  assert images is not None
  assert 'color' in images
  color_image = images['color']
  assert color_image.shape == (73, 100, 3)

  # Modify camera position and render again.
  xformable = UsdGeom.Xformable.Get(stage, '/World/camera')
  xformable.AddTranslateOp(opSuffix='new_translation').Set((1.0, 1.0, 1.0))
  images_mod = engine.render()
  assert images_mod is not None
  assert 'color' in images_mod
  color_image_modified = images_mod['color']
  assert color_image_modified.shape == (73, 100, 3)

  assert np.mean(np.abs(color_image_modified - color_image)) > 0.1

  # Add a new camera to the stage and switch to it.
  new_camera = UsdGeom.Camera.Define(stage, '/World/new_camera')
  new_camera.AddTranslateOp().Set((0, 8, 0))
  new_camera.AddRotateXOp().Set(-90)
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=100,
      camera_path='/World/new_camera',
  )
  color_image_new_cam = engine.render()['color']
  assert np.mean(np.abs(color_image_new_cam - color_image_modified)) > 0.05


@pytest.mark.parametrize('force_rebuild', [True, False])
def test_change_width(force_rebuild: bool, delegate_id: str):
  stage = _create_stage()

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=100,
  )
  images = engine.render()
  assert images is not None
  assert images['color'].shape == (73, 100, 3)

  render_settings_path = _RENDER_SETTINGS_PATH if force_rebuild else None
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=50,
      render_settings_path=render_settings_path,
  )
  images = engine.render()
  assert images is not None
  assert images['color'].shape == (36, 50, 3)


def test_render_resolution_updates_on_camera_aspect_ratio_change(
    delegate_id: str,
):
  stage = _create_stage()
  camera = UsdGeom.Camera.Get(stage, '/World/camera')
  camera.GetHorizontalApertureAttr().Set(36.0)
  camera.GetVerticalApertureAttr().Set(24.0)

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=300,
      camera_path='/World/camera',
  )
  images = engine.render()
  assert images['color'].shape == (200, 300, 3)

  # Change camera aspect ratio to 1.0
  camera.GetVerticalApertureAttr().Set(36.0)

  # Re-configure to trigger resolution update
  engine.configure(
      hydra_delegate_id=delegate_id,
      width=300,
      camera_path='/World/camera',
  )
  assert engine.render()['color'].shape == (300, 300, 3)


def test_invalid_camera_throws():
  stage = Usd.Stage.CreateInMemory()
  engine = usd_render.RenderEngine(stage)
  renderers = usd_render.get_registered_renderers()
  if not renderers:
    pytest.skip('No renderers registered')
  with pytest.raises(RuntimeError, match='No camera found'):
    engine.configure(hydra_delegate_id=renderers[0])


def test_render_purposes(delegate_id: str):
  # Red default (left), green render (center) and blue proxy (right) cubes.
  stage = Usd.Stage.CreateInMemory()
  for i, purpose in enumerate(('default', 'render', 'proxy')):
    cube = UsdGeom.Cube.Define(stage, f'/{purpose}')
    cube.AddTranslateOp().Set((1.4 * (i - 1), 0, 0))
    cube.GetDisplayColorAttr().Set([tuple(float(i == j) for j in range(3))])
    cube.GetPurposeAttr().Set(purpose)
  UsdLux.DomeLight.Define(stage, '/dome_light')
  UsdGeom.Camera.Define(stage, '/camera').AddTranslateOp().Set((0, 0, 10))
  engine = usd_render.RenderEngine(stage)

  def visible(**kwargs) -> list[bool]:
    engine.configure(hydra_delegate_id=delegate_id, width=96, **kwargs)
    row = engine.render()['color'][36]
    # A cube is visible if its color dominates the pixel at its center.
    return [row[x, i] > 2 * row[x].mean() for i, x in enumerate((16, 48, 80))]

  assert visible() == [True, True, False]
  assert visible(purposes=['default', 'proxy']) == [True, False, True]


def test_get_aov_sources(delegate_id: str):
  stage = _create_stage()
  engine = usd_render.RenderEngine(stage)
  assert engine.get_aov_sources() == {}

  engine.configure(
      hydra_delegate_id=delegate_id,
      render_settings_path=_RENDER_SETTINGS_PATH,
      width=32,
  )
  assert engine.get_aov_sources() == {'color': 'color'}

  beauty_source = 'raw' if delegate_id == 'HdMitsubaRendererPlugin' else 'color'
  depth_var = UsdRender.Var.Define(stage, '/Render/Vars/z')
  depth_var.CreateSourceNameAttr('depth')
  depth_var.CreateDataTypeAttr('float')
  beauty_var = UsdRender.Var.Define(stage, '/Render/Vars/beauty')
  beauty_var.CreateSourceNameAttr(beauty_source)
  beauty_var.CreateDataTypeAttr('color3f')
  invalid_var = UsdRender.Var.Define(stage, '/Render/Vars/invalid')
  invalid_var.CreateSourceNameAttr('unsupported_aov')
  fallback_var = UsdRender.Var.Define(stage, '/Render/Vars/color')
  fallback_var.CreateDataTypeAttr('color3f')

  product = UsdRender.Product.Define(stage, '/Render/Products/Main')
  product.CreateOrderedVarsRel().SetTargets([
      depth_var.GetPath(),
      invalid_var.GetPath(),
      beauty_var.GetPath(),
      fallback_var.GetPath(),
  ])
  settings = UsdRender.Settings.Get(stage, _RENDER_SETTINGS_PATH)
  settings.CreateProductsRel().SetTargets([product.GetPath()])

  engine.configure(
      hydra_delegate_id=delegate_id,
      render_settings_path=_RENDER_SETTINGS_PATH,
      width=32,
  )
  expected = [
      ('z', 'depth'),
      ('beauty', beauty_source),
      ('color', 'color'),
  ]
  assert list(engine.get_aov_sources().items()) == expected
  assert set(engine.render().keys()) == {name for name, _ in expected}
