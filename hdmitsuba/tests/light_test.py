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

"""Tests for the hdMitsuba render delegate lights."""

from __future__ import annotations

from typing import Any

import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
import pytest

from hdmitsuba.tests import test_helpers
import usd_render

_RENDER_RESOLUTION = (64, 64)


def _open_ies_stage(light_type: str) -> Usd.Stage:
  """Opens the `ies_<light_type>.usda` scene with 256 spp render settings."""
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/lights/ies_{light_type}.usda'
  )
  test_helpers.create_render_settings(
      stage, resolution=_RENDER_RESOLUTION, spp=256
  )
  return stage


def _render(
    stage: Usd.Stage,
    renderer: str = 'HdMitsubaRendererPlugin',
    overrides: dict[str, Any] | None = None,
) -> np.ndarray:
  """Renders `stage` with the Hydra `renderer` and render setting overrides."""
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id=renderer, overrides=overrides)
  return engine.render()['color']


def test_dome_light_corrupt_texture_falls_back_to_constant():
  stage = test_helpers.open_test_stage('lights/constant.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  reference = engine.render()['color'][..., :3]

  # Invalid envmap path should get ignored.
  dome_light = UsdLux.DomeLight.Get(stage, '/root/env_light')
  dome_light.CreateTextureFileAttr().Set(
      f'{test_helpers.TEST_ASSETS_PATH}/lights/envmap.usda'
  )
  image = engine.render()['color'][..., :3]

  np.testing.assert_allclose(image, reference, atol=0.1)


@pytest.mark.parametrize(
    'scene_name',
    [
        'area',
        'area_shadow_passthrough',
        'color_temperature',
        'constant',
        'cylinder',
        'directional',
        'directional_wide',
        'disk',
        'disk_non_uniform',
        'emissive_material_plane',
        'emissive_material_textured',
        'envmap',
        'envmap_1x1',
        'envmap_tinted',
        'mesh',
        'mesh_light_api',
        'mesh_light_normalize',
        'mesh_light_unbound',
        'point',
        'point_non_uniform',
        'point_unnormalized',
        'point_zero_radius',
        'portal',
        'shaping',
        'shaping_without_api',
        'sphere',
        'sphere_non_uniform',
        'spot',
        'textured_rect',
        'ies',
        'ies_disk',
        'ies_mesh',
        'ies_mesh_subsets',
        'ies_point',
        'ies_rect',
        'ies_sphere',
        'mitsuba_emitter_overrides',
    ],
)
def test_render(scene_name: str):
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/lights/{scene_name}.usda'
  )
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_render_{scene_name}',
      atol=0.1,
  )


def test_change_light_type():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/lights/sphere.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  image_original = engine.render()['color']

  test_helpers.write_image(
      image_original, 'test_change_light_type_original.png'
  )

  # Change the light type to `Dome`
  light_path = '/root/Area/Area'
  light_prim = stage.GetPrimAtPath(light_path)
  light_prim.SetTypeName('DomeLight')

  image_modified, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_change_light_type_modified',
      atol=0.1,
      engine=engine,
  )
  assert (
      np.mean(np.abs(image_modified[..., :3] - image_original[..., :3])) > 0.1
  )


@pytest.mark.parametrize('mode', ['visibility', 'active'])
def test_visibility_and_active(mode: str):
  stage = test_helpers.open_test_stage('lights/sphere.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  image_original = engine.render()['color']
  assert np.max(image_original[..., :3]) > 0.1

  light_prim = stage.GetPrimAtPath('/root/Area/Area')
  if mode == 'visibility':
    UsdGeom.Imageable(light_prim).MakeInvisible()
  else:
    light_prim.SetActive(False)

  image_hidden, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_{mode}_hidden',
      atol=0.1,
      engine=engine,
  )
  assert np.max(image_hidden[..., :3]) < 0.01

  if mode == 'visibility':
    UsdGeom.Imageable(light_prim).MakeVisible()
  else:
    light_prim.SetActive(True)
  image_restored, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=f'test_{mode}_restored',
      atol=0.1,
      engine=engine,
  )
  np.testing.assert_allclose(image_original, image_restored, atol=0.05)


def test_update_treat_as_point():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/lights/sphere.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  # 1. Initial render (treatAsPoint = False by default)
  image_hd_before, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_treat_as_point_before',
      atol=0.1,
      engine=engine,
  )

  # 2. Toggle treatAsPoint to True
  light_prim = stage.GetPrimAtPath('/root/Area/Area')
  UsdLux.SphereLight(light_prim).CreateTreatAsPointAttr().Set(True)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_treat_as_point_after',
      atol=0.1,
      engine=engine,
  )

  # 3. Toggle treatAsPoint back to False
  UsdLux.SphereLight(light_prim).CreateTreatAsPointAttr().Set(False)
  image_hd_restored = engine.render()['color']
  test_helpers.robust_assert_close(
      image_hd_restored, image_hd_before, atol=0.05
  )


def test_update_dome_light_intensity():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/lights/envmap.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  _ = engine.render()['color'][..., :3]

  env_light = UsdLux.DomeLight.Get(stage, '/root/env_light')
  env_light.GetIntensityAttr().Set(3.0)

  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_dome_light_intensity',
      atol=0.2,
      engine=engine,
  )


def test_update_spot_shaping_softness():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/lights/spot.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  _ = engine.render()['color'][..., :3]

  spot_light = UsdLux.SphereLight.Get(stage, '/root/Area/Area')
  shaping = UsdLux.ShapingAPI(spot_light.GetPrim())
  shaping.GetShapingConeSoftnessAttr().Set(0.0)

  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_spot_shaping_softness',
      atol=0.2,
      engine=engine,
  )


def test_update_mesh_light_intensity():
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/lights/mesh_light_api.usda'
  )
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  # 1. Initial render (intensity = 5 by default)
  image_original = engine.render()['color']
  assert np.max(image_original[..., :3]) > 0.1

  # 2. Update intensity to 0 (turn off the light)
  mesh_light_path = '/root/MeshLight/MeshLight'
  mesh_light_prim = stage.GetPrimAtPath(mesh_light_path)

  # Set intensity to 0
  intensity_attr = mesh_light_prim.GetAttribute('inputs:intensity')
  assert intensity_attr.IsValid()
  intensity_attr.Set(0.0)

  image_modified, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_mesh_light_intensity_off',
      atol=0.1,
      engine=engine,
  )
  # The image should be completely black (or very close to it)
  assert np.max(image_modified[..., :3]) < 0.01

  # 3. Update intensity to 20 (much brighter)
  intensity_attr.Set(20.0)
  image_bright, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_mesh_light_intensity_bright',
      atol=0.1,
      engine=engine,
  )
  # The bright image should be brighter than the original
  assert np.max(image_bright[..., :3]) > np.max(image_original[..., :3])

  # 4. Remove and re-apply MeshLightAPI to exercise emitter_spec presence transitions.
  mesh_light_prim.RemoveAPI(UsdLux.MeshLightAPI)
  mesh_light_prim.RemoveProperty('inputs:intensity')
  assert np.max(engine.render()['color'][..., :3]) < 0.01

  UsdLux.MeshLightAPI.Apply(mesh_light_prim)
  UsdLux.LightAPI(mesh_light_prim).CreateIntensityAttr().Set(5.0)
  assert np.max(engine.render()['color'][..., :3]) > 0.1


def test_update_unbound_mesh_light_intensity():
  """An unbound mesh light still absorbs light after an in-place update."""
  stage = Usd.Stage.Open(
      f'{test_helpers.TEST_ASSETS_PATH}/lights/mesh_light_unbound.usda'
  )
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  engine.render()

  plane = stage.GetPrimAtPath('/root/Plane/Plane')
  UsdLux.LightAPI(plane).GetIntensityAttr().Set(0.4)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_unbound_mesh_light_intensity',
      atol=0.1,
      engine=engine,
  )


def test_area_light_primary_visibility():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/lights/sphere.usda')
  UsdGeom.Xformable(stage.GetPrimAtPath('/root/Area')).ClearXformOpOrder()
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  image_default, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_area_light_vis_default',
      atol=0.1,
      engine=engine,
  )
  assert 0.1 < np.max(image_default[..., :3]) < 6.0

  vis_attr = stage.GetPrimAtPath('/root/Area/Area').CreateAttribute(
      'mitsuba:visibility', Sdf.ValueTypeNames.String
  )
  vis_attr.Set('all')
  image_all, _ = test_helpers.assert_hydra_equal_to_offline(
      stage, output_prefix='test_area_light_vis_all', atol=0.1, engine=engine
  )
  assert np.max(image_all[..., :3]) > 10.0

  vis_attr.Set('secondary')
  test_helpers.robust_assert_close(
      engine.render()['color'], image_default, atol=0.05
  )


def test_dome_light_selection_by_light_link():
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.Camera.Define(stage, '/Camera')
  # The first DomeLight in path order has a restricted lightLink.
  background = UsdLux.DomeLight.Define(stage, '/Lights/Background')
  background.CreateColorAttr((1, 0, 0))
  link = UsdLux.LightAPI(background).GetLightLinkCollectionAPI()
  link.GetExcludesRel().AddTarget('/World')
  UsdLux.DomeLight.Define(stage, '/Lights/Sky').CreateColorAttr((0, 0, 1))
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/Camera'
  )
  # Only the blue sky dome is visible.
  assert np.allclose(engine.render()['color'][..., :3], [0, 0, 1], atol=1e-5)


def test_update_ies_light():
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/lights/ies.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  engine.render()

  # 1. Update intensity in place on the IES DiskLight.
  disk_light = UsdLux.DiskLight.Get(stage, '/root/Area/Area')
  disk_light.GetIntensityAttr().Set(6.0)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_ies_light_intensity',
      atol=1e-3,
      engine=engine,
  )

  # 2. Update shaping:ies:angleScale and turn off shaping:ies:normalize, with
  # the intensity scaled by ~1 / 1000 cd, the average of `step.ies`.
  shaping = UsdLux.ShapingAPI(disk_light.GetPrim())
  shaping.GetShapingIesAngleScaleAttr().Set(0.75)
  shaping.GetShapingIesNormalizeAttr().Set(False)
  disk_light.GetIntensityAttr().Set(0.006)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_ies_light_shaping',
      atol=1e-3,
      engine=engine,
  )

  # 3. Dynamically clear the IES file path (switches from 'ies' back to 'area').
  shaping.GetShapingIesFileAttr().Set(Sdf.AssetPath(''))
  disk_light.GetIntensityAttr().Set(6.0)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_ies_light_cleared',
      atol=1e-3,
      engine=engine,
  )


def test_ies_mesh_light_matches_rect_light():
  """Quad mesh lights with an IES profile match the same `RectLight`."""
  images = {
      light_type: _render(_open_ies_stage(light_type))
      for light_type in ('rect', 'mesh', 'mesh_subsets')
  }
  for light_type, image in images.items():
    test_helpers.write_image(image, f'test_ies_mesh_light_{light_type}.png')
  for light_type in ('mesh', 'mesh_subsets'):
    test_helpers.robust_assert_close(
        images[light_type], images['rect'], atol=1e-3
    )


def test_update_ies_mesh_light_transform():
  """Rotating an IES mesh light updates its light frame."""
  stage = _open_ies_stage('mesh')
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  engine.render()

  light = UsdGeom.Xformable(stage.GetPrimAtPath('/light'))
  light.GetOrderedXformOps()[1].Set(120.0)
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_update_ies_mesh_light_transform',
      atol=1e-3,
      spp=256,
      engine=engine,
  )


@pytest.mark.parametrize(
    ('light_type', 'angle_scale', 'normalize'),
    [
        ('disk', 0.0, False),
        ('rect', 0.0, False),
        ('sphere', 0.0, False),
        ('disk', 0.75, True),
    ],
)
def test_ies_matches_hdembree(
    light_type: str, angle_scale: float, normalize: bool
):
  """Checks IES lights against OpenUSD's hdEmbree reference.

  The profile brightens with the horizontal angle and drops back at 360 deg,
  so any rotation or mirroring of the light frame is visible on the floor.
  This also checks `shaping:ies:angleScale` cone scaling and
  `shaping:ies:normalize` total-power scaling.

  Args:
    light_type: The USD light type.
    angle_scale: The `shaping:ies:angleScale` value.
    normalize: The `shaping:ies:normalize` value.
  """
  if 'HdEmbreeRendererPlugin' not in usd_render.get_registered_renderers():
    pytest.skip('HdEmbreeRendererPlugin not available')
  stage = _open_ies_stage(light_type)
  shaping = UsdLux.ShapingAPI(stage.GetPrimAtPath('/light'))
  shaping.GetShapingIesAngleScaleAttr().Set(angle_scale)
  shaping.GetShapingIesNormalizeAttr().Set(normalize)
  name = f'{light_type}_{angle_scale}_{normalize}'

  def luminance(image: np.ndarray) -> np.ndarray:
    luminance = np.array(image)[..., :3].mean(axis=-1)
    # Average 4x4 pixel blocks to suppress hdEmbree's sampling noise.
    return luminance.reshape(16, 4, 16, 4).mean(axis=(1, 3))

  images = {}
  for renderer, overrides in (
      (
          'HdEmbreeRendererPlugin',
          {
              'enableLighting': True,
              'ambientOcclusionSamples': 0,
              'convergedSamplesPerPixel': 256,
          },
      ),
      ('HdMitsubaRendererPlugin', None),
  ):
    images[renderer] = luminance(_render(stage, renderer, overrides))
    test_helpers.write_image(
        images[renderer] / images[renderer].max(),
        f'test_ies_matches_hdembree_{name}_{renderer}.png',
    )
  test_helpers.robust_assert_close(
      images['HdMitsubaRendererPlugin'],
      images['HdEmbreeRendererPlugin'],
      quantile=0.98,
      atol=0.05,
      rtol=0.1,
  )


def test_mitsuba_emitter_override_and_invalidation():
  stage = test_helpers.open_test_stage('lights/spot.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_before = engine.render()['color'][..., :3]

  spot_prim = stage.GetPrimAtPath('/root/Area/Area')
  cutoff_attr = spot_prim.CreateAttribute(
      'mitsuba:emitter:cutoff_angle', Sdf.ValueTypeNames.Float
  )
  cutoff_attr.Set(8.0)
  beam_attr = spot_prim.CreateAttribute(
      'mitsuba:emitter:beam_width', Sdf.ValueTypeNames.Float
  )
  beam_attr.Set(8.0)
  spot_prim.CreateAttribute(
      'mitsuba:emitter:intensity:type', Sdf.ValueTypeNames.String
  ).Set('rgb')
  intensity_attr = spot_prim.CreateAttribute(
      'mitsuba:emitter:intensity:value', Sdf.ValueTypeNames.Color3f
  )
  intensity_attr.Set((0.0, 15.0, 0.0))

  image_after, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_emitter_override_spot',
      atol=0.1,
      engine=engine,
  )
  assert np.mean(np.abs(image_after[..., :3] - image_before)) > 0.02
  assert np.mean(image_after[..., 1]) > np.mean(image_after[..., 0]) * 5.0

  # Updating existing mitsuba:emitter:* attributes must match offline rendering.
  cutoff_attr.Set(22.0)
  beam_attr.Set(12.0)
  intensity_attr.Set((0.0, 0.0, 18.0))
  image_blue, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_emitter_override_spot_updated',
      atol=0.1,
      engine=engine,
  )
  assert np.mean(image_blue[..., 2]) > np.mean(image_blue[..., 1]) * 5.0

  # Removing mitsuba:emitter:beam_width reverts to USD cone shaping.
  spot_prim.RemoveProperty('mitsuba:emitter:beam_width')
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_emitter_override_spot_beam_removed',
      atol=0.1,
      engine=engine,
  )

  # Editing USD light params on an overridden light rebuilds cleanly while
  # preserving authored mitsuba:emitter:* overrides.
  UsdLux.SphereLight(spot_prim).GetColorAttr().Set((1.0, 0.0, 0.0))
  UsdLux.ShapingAPI(spot_prim).GetShapingConeSoftnessAttr().Set(0.8)
  image_usd_edit, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_emitter_override_spot_usd_edit',
      atol=0.1,
      engine=engine,
  )
  assert np.mean(image_usd_edit[..., 2]) > np.mean(image_usd_edit[..., 0]) * 5.0


def test_mitsuba_distant_direction_stripped_for_usd_xform():
  stage = test_helpers.open_test_stage('lights/directional.usda')
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_baseline = engine.render()['color'][..., :3]

  light_prim = stage.GetPrimAtPath('/root/Area/Area')
  light_prim.CreateAttribute(
      'mitsuba:emitter:direction', Sdf.ValueTypeNames.Vector3f
  ).Set((0.3, 0.2, 1.0))

  image_distant, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_distant_direction_stripped',
      engine=engine,
  )
  np.testing.assert_allclose(image_distant[..., :3], image_baseline, atol=0.05)

  # Flipping the light xform by 180 degrees still controls the render.
  parent_xform = UsdGeom.Xformable(stage.GetPrimAtPath('/root/Area'))
  parent_xform.GetOrderedXformOps()[1].Set((180.0, 0.0, 0.0))
  image_flipped, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mitsuba_distant_direction_flipped',
      engine=engine,
  )
  assert np.mean(np.abs(image_flipped[..., :3] - image_baseline)) > 0.05


def test_mesh_mitsuba_emitter_dynamic_invalidation():
  stage = test_helpers.open_test_stage('lights/mesh_light_api.usda')
  test_helpers.create_render_settings(
      stage, resolution=_RENDER_RESOLUTION, spp=32
  )
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_before = engine.render()['color'][..., :3]

  mesh_prim = stage.GetPrimAtPath('/root/MeshLight/MeshLight')
  mesh_prim.CreateAttribute(
      'mitsuba:emitter:radiance:type', Sdf.ValueTypeNames.String
  ).Set('rgb')
  mesh_prim.CreateAttribute(
      'mitsuba:emitter:radiance:value', Sdf.ValueTypeNames.Color3f
  ).Set((0.0, 20.0, 0.0))

  image_green, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mesh_mitsuba_emitter_green',
      spp=None,
      atol=0.1,
      engine=engine,
  )
  assert np.mean(image_green[..., 1]) > np.mean(image_green[..., 0]) * 5.0

  # Moving the mesh in place must not clobber the mitsuba:emitter:radiance override.
  xformable = UsdGeom.Xformable(mesh_prim)
  prev_ops, prev_reset = (
      xformable.GetOrderedXformOps(),
      xformable.GetResetXformStack(),
  )
  translate_op = xformable.AddTranslateOp(opSuffix='test')
  translate_op.Set((0.05, 0.0, 0.0))
  image_moved, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mesh_mitsuba_emitter_moved',
      spp=None,
      atol=0.1,
      engine=engine,
  )
  assert np.mean(image_moved[..., 1]) > np.mean(image_moved[..., 0]) * 5.0
  # Editing MeshLightAPI intensity rebuilds while preserving the override.
  intensity_attr = UsdLux.LightAPI(mesh_prim).GetIntensityAttr()
  prev_intensity = intensity_attr.Get()
  intensity_attr.Set(50.0)
  image_intensity, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mesh_mitsuba_emitter_intensity',
      spp=None,
      atol=0.1,
      engine=engine,
  )
  assert (
      np.mean(image_intensity[..., 1]) > np.mean(image_intensity[..., 0]) * 5.0
  )
  xformable.SetXformOpOrder(prev_ops, prev_reset)
  mesh_prim.RemoveProperty(translate_op.GetName())
  intensity_attr.Set(prev_intensity)

  mesh_prim.RemoveProperty('mitsuba:emitter:radiance:type')
  mesh_prim.RemoveProperty('mitsuba:emitter:radiance:value')
  image_reverted, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_mesh_mitsuba_emitter_reverted',
      spp=None,
      atol=0.1,
      engine=engine,
  )
  np.testing.assert_allclose(image_reverted[..., :3], image_before, atol=0.05)


def test_directional_emitter_bbox_update():
  stage = test_helpers.open_test_stage('lights/ies_base.usda')
  test_helpers.create_render_settings(stage, resolution=(32, 32), spp=16)
  sun = UsdLux.DistantLight.Define(stage, '/sun')
  sun.CreateIntensityAttr(2.0)
  sun.CreateAngleAttr(0.0)
  occluder = UsdGeom.Sphere.Define(stage, '/occluder')
  occluder.CreateRadiusAttr(0.6)
  translate_op = UsdGeom.Xformable(occluder).AddTranslateOp()
  translate_op.Set((0.0, 0.0, 0.5))

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_directional_bbox_initial',
      spp=None,
      atol=0.05,
      engine=engine,
  )

  # Move the occluder well outside the initial scene bounding sphere so a stale
  # DirectionalEmitter shadow-ray distance would miss it.
  translate_op.Set((0.0, 0.0, 10.0))
  image_moved, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_directional_bbox_expanded',
      spp=None,
      atol=0.05,
      engine=engine,
  )
  # The floor center must remain shadowed by the raised sphere.
  assert np.mean(image_moved[14:18, 14:18, :3]) < 0.1
  assert np.mean(image_moved[0:4, 0:4, :3]) > 0.5


def test_directionalarea_emitter_scale_rebuild():
  stage = test_helpers.open_test_stage('lights/ies_base.usda')
  settings = test_helpers.create_render_settings(
      stage, resolution=(32, 32), spp=64
  )
  settings.GetPrim().CreateAttribute(
      'mitsuba:integrator:type', Sdf.ValueTypeNames.String
  ).Set('ptracer')

  rect = UsdLux.RectLight.Define(stage, '/light')
  rect.CreateWidthAttr(0.4)
  rect.CreateHeightAttr(0.4)
  xform = UsdGeom.Xformable(rect)
  xform.AddTranslateOp().Set((0.0, 0.0, 1.0))
  scale_op = xform.AddScaleOp()
  scale_op.Set((1.0, 1.0, 1.0))
  light_prim = rect.GetPrim()
  light_prim.CreateAttribute(
      'mitsuba:emitter:type', Sdf.ValueTypeNames.String
  ).Set('directionalarea')
  light_prim.CreateAttribute(
      'mitsuba:emitter:radiance:type', Sdf.ValueTypeNames.String
  ).Set('rgb')
  light_prim.CreateAttribute(
      'mitsuba:emitter:radiance:value', Sdf.ValueTypeNames.Color3f
  ).Set((2.0, 2.0, 2.0))

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_initial, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_directionalarea_initial',
      spp=None,
      atol=0.1,
      engine=engine,
  )

  # Scaling the light in place increases surface area 4x, requiring a rebuild
  # so `directionalarea` refreshes its cached `m_area`.
  scale_op.Set((2.0, 2.0, 1.0))
  image_scaled, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_directionalarea_scaled',
      spp=None,
      atol=0.1,
      engine=engine,
  )
  assert np.mean(image_scaled[..., :3]) > np.mean(image_initial[..., :3]) * 2.5


@pytest.mark.parametrize('emitter_override', [False, True])
def test_mesh_light_normalize(emitter_override: bool):
  """`MeshLightAPI` with `inputs:normalize` divides emission by world area."""
  stage = test_helpers.open_test_stage('lights/mesh_light_normalize.usda')
  test_helpers.create_render_settings(stage, resolution=(16, 16), spp=4)
  if emitter_override:
    # Overridden emitters are rebuilt rather than updated in place.
    stage.GetPrimAtPath('/root/MeshLight/MeshLight').CreateAttribute(
        'mitsuba:emitter:twosided', Sdf.ValueTypeNames.Bool
    ).Set(True)
  scale = stage.GetAttributeAtPath('/root/MeshLight.xformOp:scale')
  scale.Set(Gf.Vec3f(1.0))
  normalize = stage.GetAttributeAtPath(
      '/root/MeshLight/MeshLight.inputs:normalize'
  )
  normalize.Set(False)
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  ref_1x = engine.render()['color'][..., :3]  # 0.6x0.6 quad -> area = 0.36
  assert ref_1x.max() > 0.1
  normalize.Set(True)  # metadata-only toggle
  norm_1x = engine.render()['color'][..., :3]
  np.testing.assert_allclose(norm_1x, ref_1x / 0.36, rtol=1e-3, atol=1e-3)
  scale.Set(Gf.Vec3f(2.0, 2.0, 1.0))  # in-place scale -> area = 1.44
  scaled_norm = engine.render()['color'][..., :3]
  normalize.Set(False)
  ref_2x = engine.render()['color'][..., :3]
  np.testing.assert_allclose(scaled_norm, ref_2x / 1.44, rtol=1e-3, atol=1e-3)


def test_dome_light_1_pole_axis():
  """`DomeLight_1` aligns its pole with `poleAxis` and updates in place."""
  stage = test_helpers.open_test_stage('lights/envmap.usda')
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  test_helpers.create_render_settings(stage, resolution=_RENDER_RESOLUTION)
  stage.RemovePrim('/root/env_light')
  dome = UsdLux.DomeLight_1.Define(stage, '/root/env_light')
  dome.CreateIntensityAttr(1.5)
  dome.CreateTextureFileAttr(
      Sdf.AssetPath(
          f'{test_helpers.TEST_ASSETS_PATH}/lights/textures/envmap.png'
      )
  )
  # `envmap.usda` is Z-up, so `poleAxis = "scene"` rotates the pole to +Z.
  dome.CreatePoleAxisAttr(UsdLux.Tokens.scene)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image_z, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_dome_light_1_pole_axis_scene',
      atol=0.1,
      engine=engine,
  )

  dome.GetPoleAxisAttr().Set(UsdLux.Tokens.Y)
  image_y, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix='test_dome_light_1_pole_axis_y',
      atol=0.1,
      engine=engine,
  )
  assert np.mean(np.abs(image_z[..., :3] - image_y[..., :3])) > 0.05


def test_portal_light():
  """`PortalLight` guides dome sampling and rebuilds when moved."""
  stage = test_helpers.open_test_stage('lights/portal.usda')
  test_helpers.create_render_settings(stage, resolution=(16, 16), spp=32)
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      overrides={
          'mitsuba:integrator:type': 'direct',
          'mitsuba:integrator:bsdf_samples': 0,
      },
  )

  # Analytic floor-center radiance through the 0.1 x 0.1 pinhole 2 m above is
  # (1 / pi) * 400 * (0.01 / 4) ~= 0.318 (median ~= 0.28).
  np.testing.assert_allclose(
      np.median(engine.render()['color'][..., :3]), 0.28, atol=0.04
  )

  # Moving the portal off the pinhole rebuilds cached portal data.
  stage.GetAttributeAtPath('/portal.xformOp:translate').Set(
      Gf.Vec3d(1.5, 0.0, 2.0)
  )
  np.testing.assert_allclose(
      np.median(engine.render()['color'][..., :3]), 0.0, atol=1e-6
  )
