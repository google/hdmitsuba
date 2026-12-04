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

"""Fuzz tests for Mitsuba emitter plugin spec live updates."""

from __future__ import annotations

from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade
from pxr import Vt
import pytest

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers


def _create_directional_scene(integrator_type: str, spp: int) -> Usd.Stage:
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, '/World')
  UsdGeom.Scope.Define(stage, '/World/Materials')

  settings = test_helpers.create_render_settings(
      stage, resolution=(40, 40), spp=spp
  )
  settings_attrs: dict[str, object] = {
      'mitsuba:seed': 0,
      'mitsuba:integrator:type': integrator_type,
  }
  if integrator_type != 'direct':
    settings_attrs['mitsuba:integrator:max_depth'] = 4
  fuzz_helpers.set_attrs(settings.GetPrim(), settings_attrs)

  camera = UsdGeom.Camera.Define(stage, '/World/Camera')
  camera.CreateFocalLengthAttr(30.0)
  camera.CreateHorizontalApertureAttr(36.0)
  camera.CreateVerticalApertureAttr(36.0)
  camera.CreateClippingRangeAttr(Gf.Vec2f(0.1, 200.0))
  camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 3.5))

  fuzz_helpers.add_quad_mesh(
      stage,
      '/World/Receiver',
      [
          (-1.0, -1.0, 0.0),
          (1.0, -1.0, 0.0),
          (1.0, 1.0, 0.0),
          (-1.0, 1.0, 0.0),
      ],
      diffuse_color=(0.8, 0.8, 0.8),
  )
  occluder = UsdGeom.Sphere.Define(stage, '/World/Occluder')
  occluder.CreateRadiusAttr(0.35)
  occluder.AddTranslateOp().Set(Gf.Vec3d(-0.1, 0.0, 0.6))
  occluder_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/OccluderMat', diffuse_color=(0.85, 0.25, 0.2)
  )
  fuzz_helpers.bind_material(occluder.GetPrim(), occluder_material)

  sun = UsdLux.DistantLight.Define(stage, '/World/Sun')
  sun.CreateAngleAttr(0.0)
  sun.CreateIntensityAttr(2.5)
  sun.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.8))
  sun.AddRotateXYZOp().Set(Gf.Vec3f(-25.0, 25.0, 0.0))
  return stage


def test_point_spot_and_projector_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(48, 48),
      spp=64,
      integrator_type='direct',
      include_subject=False,
  )
  light_prim = stage.GetPrimAtPath('/World/KeyLight')

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'emitters_point_spot_projector'
  )
  harness.verify('initial_point_light', atol=0.03)

  # Override `point` intensity and explicit spatial `position`.
  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:type': 'point',
          'mitsuba:emitter:intensity': Gf.Vec3f(25.0, 4.0, 2.0),
      },
  )
  harness.verify('point_red_rgb_intensity', atol=0.03)

  # Move via USD xformOp (explicit `mitsuba:emitter:position` is rejected).
  light_xform = UsdGeom.Xformable(light_prim)
  light_xform.ClearXformOpOrder()
  light_translate = light_xform.AddTranslateOp()
  light_translate.Set(Gf.Vec3d(-0.7, -0.5, 0.4))
  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:intensity': Gf.Vec3f(3.0, 20.0, 8.0),
      },
  )
  harness.verify('point_position_and_green_edit', atol=0.03)

  # Switch to `spot` aimed at BackWall (-Z in USD; Mitsuba spot shines down +Z).
  light_translate.Set(Gf.Vec3d(0.0, 0.0, 1.2))
  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:type': 'spot',
          'mitsuba:emitter:intensity': Gf.Vec3f(18.0, 16.0, 4.0),
          'mitsuba:emitter:cutoff_angle': 18.0,
          'mitsuba:emitter:beam_width': 10.0,
      },
  )
  harness.verify('switch_to_spot_narrow', atol=0.03)

  # Widen spot cone angles and attach a nested checkerboard gobo texture.
  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:cutoff_angle': 36.0,
          'mitsuba:emitter:beam_width': 28.0,
          'mitsuba:emitter:texture:type': 'checkerboard',
          'mitsuba:emitter:texture:color0': Gf.Vec3f(1.0, 0.1, 0.8),
          'mitsuba:emitter:texture:color1': Gf.Vec3f(0.1, 1.0, 0.3),
      },
  )
  harness.verify('spot_wide_with_checkerboard_gobo', atol=0.03)

  fuzz_helpers.set_attrs(
      light_prim,
      {'mitsuba:emitter:texture:color0': Gf.Vec3f(0.05, 0.2, 1.0)},
  )
  harness.verify('spot_checkerboard_color_edit', atol=0.03)

  # Switch to `projector` projecting a bitmap onto BackWall, then swap bitmap.
  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:intensity': None,
          'mitsuba:emitter:cutoff_angle': None,
          'mitsuba:emitter:beam_width': None,
          'mitsuba:emitter:texture:type': None,
          'mitsuba:emitter:texture:color0': None,
          'mitsuba:emitter:texture:color1': None,
          'mitsuba:emitter:type': 'projector',
          'mitsuba:emitter:fov': 28.0,
          'mitsuba:emitter:scale': 25.0,
          'mitsuba:emitter:irradiance:type': 'bitmap',
          'mitsuba:emitter:irradiance:filename': (
              f'{test_helpers.TEST_ASSETS_PATH}/materials/textures/'
              'uv_quadrants.png'
          ),
      },
  )
  harness.verify('switch_to_projector_fov28', atol=0.03)

  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:fov': 54.0,
          'mitsuba:emitter:scale': 40.0,
          'mitsuba:emitter:irradiance:filename': (
              f'{test_helpers.TEST_ASSETS_PATH}/materials/textures/albedo.png'
          ),
      },
  )
  harness.verify('projector_fov54_swapped_bitmap', atol=0.03)


@pytest.mark.parametrize('light_kind', ['point', 'rect'])
def test_nested_d65_spectrum_overrides(light_kind: str):
  """Overrides USD point or rect light emission with a nested `d65` spectrum."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=64 if light_kind == 'rect' else 32,
      integrator_type='direct',
      include_subject=light_kind == 'rect',
      include_key_light=light_kind == 'point',
  )
  if light_kind == 'point':
    light_prim = stage.GetPrimAtPath('/World/KeyLight')
    emitter_type = 'point'
    spectrum_param = 'intensity'
    initial_scale = 6.0
    updated_scale = 18.0
    atol = 0.03
  else:
    rect = UsdLux.RectLight.Define(stage, '/World/RectKey')
    rect.CreateWidthAttr(1.2)
    rect.CreateHeightAttr(0.8)
    rect.CreateIntensityAttr(6.0)
    rect.AddTranslateOp().Set(Gf.Vec3d(0.0, 1.35, 0.0))
    rect.AddRotateXOp().Set(-90.0)
    light_prim = rect.GetPrim()
    emitter_type = 'area'
    spectrum_param = 'radiance'
    initial_scale = 3.5
    updated_scale = 8.0
    atol = 0.05

  harness = fuzz_helpers.LiveUpdateHarness(stage, f'emitters_d65_{light_kind}')
  harness.verify('initial_rgb_light', atol=atol)

  fuzz_helpers.set_attrs(
      light_prim,
      {
          'mitsuba:emitter:type': emitter_type,
          f'mitsuba:emitter:{spectrum_param}:type': 'd65',
          f'mitsuba:emitter:{spectrum_param}:scale': initial_scale,
      },
  )
  harness.verify('d65_override', atol=atol)

  fuzz_helpers.set_attrs(
      light_prim,
      {f'mitsuba:emitter:{spectrum_param}:scale': updated_scale},
  )
  harness.verify('d65_scale_in_place', atol=atol)


def test_directional_emitter_params_and_bbox_expansion():
  """Edits `directional` params and moves geometry past initial `m_bsphere`."""
  stage = _create_directional_scene('direct', spp=64)
  sun = UsdLux.DistantLight.Get(stage, '/World/Sun')
  sun_prim = sun.GetPrim()

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'emitters_directional_and_bbox'
  )
  harness.verify('initial_distant_light', atol=0.03)

  # Edit USD intensity, color, and rotation.
  sun.GetIntensityAttr().Set(4.0)
  sun.GetColorAttr().Set(Gf.Vec3f(0.4, 0.8, 1.0))
  UsdGeom.Xformable(sun_prim).ClearXformOpOrder()
  UsdGeom.Xformable(sun_prim).AddRotateXYZOp().Set(Gf.Vec3f(20.0, -35.0, 0.0))
  harness.verify('usd_color_intensity_rotation_edit', atol=0.03)

  def _aim_sun(direction: tuple[float, float, float]) -> None:
    xform = UsdGeom.Xformable(sun_prim)
    xform.ClearXformOpOrder()
    rotation = Gf.Rotation(
        Gf.Vec3d(0.0, 0.0, -1.0), Gf.Vec3d(*direction).GetNormalized()
    )
    xform.AddOrientOp().Set(Gf.Quatf(rotation.GetQuat()))

  # Override via `mitsuba:emitter:type = "directional"` and rotate via USD.
  _aim_sun((0.3, -0.2, -1.0))
  fuzz_helpers.set_attrs(
      sun_prim,
      {
          'mitsuba:emitter:type': 'directional',
          'mitsuba:emitter:irradiance': Gf.Vec3f(2.2, 0.8, 0.3),
      },
  )
  harness.verify('mitsuba_directional_override', atol=0.03)

  _aim_sun((-0.45, 0.25, -1.0))
  fuzz_helpers.set_attrs(
      sun_prim,
      {'mitsuba:emitter:irradiance': Gf.Vec3f(0.3, 1.8, 1.2)},
  )
  harness.verify('mitsuba_directional_in_place_edit', atol=0.03)

  # Translate scene far from origin with an occluder > 2 * initial bsphere
  # radius away from the receiver so stale `m_bsphere` would clip shadows.
  UsdGeom.Xformable.Get(stage, '/World/Receiver').AddTranslateOp().Set(
      Gf.Vec3d(25.0, 0.0, 0.0)
  )
  UsdGeom.Sphere.Get(stage, '/World/Occluder').GetRadiusAttr().Set(0.7)
  occluder_xform = UsdGeom.Xformable.Get(stage, '/World/Occluder')
  occluder_xform.ClearXformOpOrder()
  occluder_xform.AddTranslateOp().Set(Gf.Vec3d(23.8, 0.0, 8.0))
  camera_xform = UsdGeom.Xformable.Get(stage, '/World/Camera')
  camera_xform.ClearXformOpOrder()
  camera_xform.AddTranslateOp().Set(Gf.Vec3d(25.0, 0.0, 3.5))
  _aim_sun((0.15, 0.0, -1.0))
  fuzz_helpers.set_attrs(
      sun_prim,
      {'mitsuba:emitter:irradiance': Gf.Vec3f(2.5, 2.5, 2.5)},
  )
  harness.verify('direct_shadow_after_large_bbox_expansion', atol=0.03)

  # Switch to `ptracer` so emitter `sample_ray` also relies on updated bsphere.
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:sampler:sample_count': 512,
          'mitsuba:integrator:type': 'ptracer',
          'mitsuba:integrator:max_depth': 3,
      },
  )
  harness.verify('ptracer_after_bbox_expansion', atol=0.12, quantile=0.98)


def test_constant_envmap_and_sunsky_live_updates():
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, '/World')
  UsdGeom.Scope.Define(stage, '/World/Materials')

  settings = test_helpers.create_render_settings(
      stage, resolution=(40, 40), spp=64
  )
  fuzz_helpers.set_attrs(
      settings.GetPrim(),
      {
          'mitsuba:seed': 0,
          'mitsuba:integrator:type': 'path',
          'mitsuba:integrator:max_depth': 4,
      },
  )

  camera = UsdGeom.Camera.Define(stage, '/World/Camera')
  camera.CreateFocalLengthAttr(28.0)
  camera.CreateHorizontalApertureAttr(36.0)
  camera.CreateVerticalApertureAttr(36.0)
  camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.4, 3.4))

  fuzz_helpers.add_quad_mesh(
      stage,
      '/World/Ground',
      [
          (-2.5, -0.8, 2.0),
          (2.5, -0.8, 2.0),
          (2.5, -0.8, -2.0),
          (-2.5, -0.8, -2.0),
      ],
      diffuse_color=(0.65, 0.65, 0.65),
  )
  mirror = UsdGeom.Sphere.Define(stage, '/World/MirrorSphere')
  mirror.CreateRadiusAttr(0.6)
  mirror.AddTranslateOp().Set(Gf.Vec3d(-0.65, -0.2, 0.0))
  fuzz_helpers.set_attrs(
      mirror.GetPrim(), {'mitsuba:shape:bsdf:type': 'conductor'}
  )

  matte = UsdGeom.Sphere.Define(stage, '/World/MatteSphere')
  matte.CreateRadiusAttr(0.6)
  matte.AddTranslateOp().Set(Gf.Vec3d(0.65, -0.2, 0.0))
  matte_material = fuzz_helpers.add_preview_material(
      stage, '/World/Materials/Matte', diffuse_color=(0.85, 0.85, 0.85)
  )
  fuzz_helpers.bind_material(matte.GetPrim(), matte_material)

  dome = UsdLux.DomeLight.Define(stage, '/World/Sky')
  dome.CreateIntensityAttr(0.8)
  dome.CreateColorAttr(Gf.Vec3f(0.3, 0.6, 1.0))
  dome_rotation = dome.AddRotateYOp()
  dome_rotation.Set(0.0)
  dome_prim = dome.GetPrim()

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_environment')
  harness.verify('initial_constant_dome', atol=0.04)

  dome.GetColorAttr().Set(Gf.Vec3f(1.0, 0.45, 0.2))
  dome.GetIntensityAttr().Set(1.4)
  harness.verify('constant_dome_warm_orange', atol=0.04)

  # Attach USD texture -> `envmap`, rotate/scale, toggle visibility, swap file.
  dome.CreateTextureFileAttr(
      Sdf.AssetPath(
          f'{test_helpers.TEST_ASSETS_PATH}/lights/textures/envmap.png'
      )
  )
  dome.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
  dome.GetIntensityAttr().Set(1.0)
  harness.verify('switch_to_envmap', atol=0.06)

  dome_rotation.Set(110.0)
  dome.GetIntensityAttr().Set(2.2)
  harness.verify('envmap_rotate_and_intensity_edit', atol=0.06)

  fuzz_helpers.set_attrs(dome_prim, {'mitsuba:visibility': 'secondary'})
  harness.verify('envmap_visibility_secondary_only', atol=0.06)

  fuzz_helpers.set_attrs(
      dome_prim,
      {
          'mitsuba:visibility': 'all',
          'mitsuba:emitter:filename': (
              f'{test_helpers.TEST_ASSETS_PATH}/materials/textures/'
              'uv_quadrants.png'
          ),
          'mitsuba:emitter:scale': 0.75,
      },
  )
  harness.verify('envmap_override_filename_and_scale', atol=0.06)

  # Override DomeLight to `sunsky` and edit atmospheric parameters in place.
  fuzz_helpers.set_attrs(
      dome_prim,
      {
          'inputs:texture:file': None,
          'mitsuba:emitter:filename': None,
          'mitsuba:emitter:scale': None,
          'mitsuba:emitter:type': 'sunsky',
          'mitsuba:emitter:turbidity': 2.2,
          'mitsuba:emitter:sun_direction': (
              Sdf.ValueTypeNames.Vector3f,
              Gf.Vec3f(0.4, 0.7, 0.5),
          ),
          'mitsuba:emitter:sun_scale': 0.2,
          'mitsuba:emitter:sky_scale': 0.15,
      },
  )
  harness.verify('switch_to_sunsky_clear', atol=0.08, rtol=0.03)

  fuzz_helpers.set_attrs(
      dome_prim,
      {
          'mitsuba:emitter:turbidity': 8.5,
          'mitsuba:emitter:sun_direction': (
              Sdf.ValueTypeNames.Vector3f,
              Gf.Vec3f(-0.7, 0.18, 0.65),
          ),
          'mitsuba:emitter:albedo': Gf.Vec3f(0.85, 0.3, 0.1),
          'mitsuba:emitter:sun_scale': 0.0,
          'mitsuba:emitter:sky_scale': 0.35,
      },
  )
  harness.verify('sunsky_hazy_sunset_in_place_edit', atol=0.08, rtol=0.03)


def test_emitter_sampling_weight_pmf_updates():
  """Uses `direct` (`bsdf_samples=0`) so `sampling_weight=0` turns lights off."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=64,
      integrator_type='direct',
      include_key_light=False,
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:emitter_samples': 1,
          'mitsuba:integrator:bsdf_samples': 0,
      },
  )

  # Define shape emitter before light emitter so offline traversal order matches
  # Hydra's shapes-before-lights ordering at seed=0.
  cyan_orb = UsdGeom.Sphere.Define(stage, '/World/CyanOrb')
  cyan_orb.CreateRadiusAttr(0.32)
  cyan_orb.AddTranslateOp().Set(Gf.Vec3d(0.85, 0.75, 0.3))
  orb_prim = cyan_orb.GetPrim()
  fuzz_helpers.set_attrs(
      orb_prim,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(0.1, 6.0, 8.0),
          'mitsuba:emitter:sampling_weight': 1.0,
      },
  )

  red_point = UsdLux.SphereLight.Define(stage, '/World/RedPoint')
  red_point.CreateTreatAsPointAttr(True)
  red_point.CreateIntensityAttr(14.0)
  red_point.CreateColorAttr(Gf.Vec3f(1.0, 0.2, 0.1))
  red_point.AddTranslateOp().Set(Gf.Vec3d(-0.9, 0.9, 0.6))
  red_prim = red_point.GetPrim()
  fuzz_helpers.set_attrs(
      red_prim,
      {
          'mitsuba:emitter:type': 'point',
          'mitsuba:emitter:sampling_weight': 1.0,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_sampling_weights')
  harness.verify('initial_both_emitters_weight_1', atol=0.05)

  fuzz_helpers.set_attrs(red_prim, {'mitsuba:emitter:sampling_weight': 0.0})
  harness.verify('red_point_weight_zero', atol=0.05)

  fuzz_helpers.set_attrs(red_prim, {'mitsuba:emitter:sampling_weight': 1.0})
  fuzz_helpers.set_attrs(orb_prim, {'mitsuba:emitter:sampling_weight': 0.0})
  harness.verify('shape_emitter_weight_zero_point_restored', atol=0.05)

  fuzz_helpers.set_attrs(orb_prim, {'mitsuba:emitter:sampling_weight': None})
  harness.verify('shape_emitter_weight_attr_removed', atol=0.05)


def test_area_lights_and_visibility_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=256,
      integrator_type='path',
      include_key_light=False,
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(settings_prim, {'mitsuba:sampler:type': 'ldsampler'})

  # Author lights alphabetically after `/World/Subject` so Hydra `shapes_`
  # ordering matches offline traversal order.
  disk = UsdLux.DiskLight.Define(stage, '/World/Z1DiskAccent')
  disk.CreateRadiusAttr(0.4)
  disk.CreateIntensityAttr(4.5)
  disk.CreateColorAttr(Gf.Vec3f(0.2, 0.6, 1.0))
  disk_move = disk.AddTranslateOp()
  disk_move.Set(Gf.Vec3d(0.65, 0.4, -1.42))
  disk.AddRotateYOp().Set(180.0)
  disk_prim = disk.GetPrim()

  rect = UsdLux.RectLight.Define(stage, '/World/Z2RectKey')
  rect.CreateWidthAttr(1.0)
  rect.CreateHeightAttr(0.6)
  rect.CreateIntensityAttr(9.0)
  rect.CreateColorAttr(Gf.Vec3f(1.0, 0.9, 0.7))
  rect.AddTranslateOp().Set(Gf.Vec3d(-0.3, 1.42, 0.0))
  rect.AddRotateXOp().Set(-90.0)

  sphere = UsdLux.SphereLight.Define(stage, '/World/Z3SphereFill')
  sphere.CreateRadiusAttr(0.2)
  sphere.CreateNormalizeAttr(True)
  sphere.CreateIntensityAttr(4.0)
  sphere.CreateColorAttr(Gf.Vec3f(0.3, 1.0, 0.4))
  sphere.AddTranslateOp().Set(Gf.Vec3d(-1.0, -0.3, 0.5))

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_area_lights')
  harness.verify('initial_rect_disk_sphere', atol=0.11, rtol=0.05)

  # Resize RectLight/DiskLight/SphereLight and shift color in place.
  rect.GetWidthAttr().Set(1.8)
  rect.GetHeightAttr().Set(1.2)
  rect.GetColorAttr().Set(Gf.Vec3f(1.0, 0.55, 0.25))
  disk.GetRadiusAttr().Set(0.55)
  disk_move.Set(Gf.Vec3d(-0.55, 0.5, -1.42))
  sphere.GetRadiusAttr().Set(0.42)
  harness.verify('resized_area_lights', atol=0.11, rtol=0.05)

  # Toggle DiskLight primary-ray visibility (`secondary` -> `all` ->
  # `secondary`).
  fuzz_helpers.set_attrs(disk_prim, {'mitsuba:visibility': 'all'})
  harness.verify('disk_visibility_all_camera_visible', atol=0.11, rtol=0.05)

  rect.GetIntensityAttr().Set(5.0)
  fuzz_helpers.set_attrs(disk_prim, {'mitsuba:visibility': 'secondary'})
  harness.verify('disk_visibility_restored_secondary', atol=0.11, rtol=0.05)


def test_rect_light_color_temperature_live_update():
  """Verifies UsdLux `enableColorTemperature` / `colorTemperature` parity."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=64,
      integrator_type='direct',
      include_key_light=False,
  )
  rect = UsdLux.RectLight.Define(stage, '/World/RectKey')
  rect.CreateWidthAttr(1.2)
  rect.CreateHeightAttr(1.0)
  rect.CreateIntensityAttr(8.0)
  rect.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
  rect.AddTranslateOp().Set(Gf.Vec3d(0.0, 1.42, 0.0))
  rect.AddRotateXOp().Set(-90.0)

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_color_temperature')
  harness.verify('initial_neutral_white_rect', atol=0.05)

  rect.CreateEnableColorTemperatureAttr(True)
  rect.CreateColorTemperatureAttr(2200.0)
  harness.verify('enabled_2200k_candlelight_temperature', atol=0.05)


def test_directionalarea_switch_radiance_and_resize():
  """Tests `directionalarea` live switch, radiance edit, and disk resize."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=512,
      integrator_type='ptracer',
      include_subject=False,
      include_key_light=False,
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:sampler:type': 'ldsampler',
          'mitsuba:integrator:max_depth': 3,
      },
  )

  disk = UsdLux.DiskLight.Define(stage, '/World/TopDiskBeam')
  disk.CreateRadiusAttr(0.45)
  disk.CreateIntensityAttr(8.0)
  disk.CreateColorAttr(Gf.Vec3f(0.9, 0.85, 0.7))
  disk.AddTranslateOp().Set(Gf.Vec3d(0.0, 1.35, -0.1))
  disk.AddRotateXOp().Set(-90.0)
  disk_prim = disk.GetPrim()

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'emitters_directionalarea_ptracer'
  )
  harness.verify('initial_diffuse_area_ptracer', atol=0.08, quantile=0.98)

  fuzz_helpers.set_attrs(
      disk_prim,
      {
          'mitsuba:emitter:type': 'directionalarea',
          'mitsuba:emitter:radiance': Gf.Vec3f(0.4, 3.5, 6.0),
      },
  )
  harness.verify('switched_to_directionalarea_cyan', atol=0.08, quantile=0.98)

  fuzz_helpers.set_attrs(
      disk_prim,
      {'mitsuba:emitter:radiance': Gf.Vec3f(6.0, 3.2, 0.4)},
  )
  harness.verify(
      'in_place_directionalarea_radiance_gold', atol=0.08, quantile=0.98
  )

  # Double radius (4x surface area) to verify `DirectionalArea::m_area` updates.
  disk.GetRadiusAttr().Set(0.9)
  harness.verify(
      'resized_directionalarea_disk_radius', atol=0.08, quantile=0.98
  )


def test_shape_attached_emitter_lifecycle():
  """Attaches, edits, deforms, flips, hides, and removes shape emitters."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44), spp=96, integrator_type='path'
  )

  panel = fuzz_helpers.add_quad_mesh(
      stage,
      '/World/EmissivePanel',
      [
          (-0.5, 1.2, -0.4),
          (0.5, 1.2, -0.4),
          (0.5, 0.9, 0.4),
          (-0.5, 0.9, 0.4),
      ],
      diffuse_color=(0.2, 0.2, 0.2),
      double_sided=False,
  )
  panel_prim = panel.GetPrim()
  subject = UsdGeom.Sphere.Get(stage, '/World/Subject')
  subject_prim = subject.GetPrim()

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'emitters_shape_attached_lifecycle'
  )
  harness.verify('initial_non_emissive_shapes', atol=0.05)

  # Dynamically attach `area` emitters onto both Mesh and Sphere.
  UsdLux.SphereLight.Get(stage, '/World/KeyLight').GetIntensityAttr().Set(1.5)
  fuzz_helpers.set_attrs(
      panel_prim,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(8.0, 5.0, 1.5),
      },
  )
  fuzz_helpers.set_attrs(
      subject_prim,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(0.4, 3.0, 7.0),
      },
  )
  harness.verify('attached_area_emitters_to_mesh_and_sphere', atol=0.07)

  # In-place radiance swap without rebuilding geometry.
  fuzz_helpers.set_attrs(
      panel_prim, {'mitsuba:emitter:radiance': Gf.Vec3f(1.0, 9.0, 2.0)}
  )
  fuzz_helpers.set_attrs(
      subject_prim, {'mitsuba:emitter:radiance': Gf.Vec3f(6.0, 0.6, 4.0)}
  )
  harness.verify('in_place_radiance_color_swap', atol=0.07)

  # Resize emissive Sphere and deform emissive Mesh vertices in place.
  subject.GetRadiusAttr().Set(0.32)
  UsdGeom.Xformable(subject_prim).AddTranslateOp(opSuffix='shift').Set(
      Gf.Vec3d(-0.6, -0.2, 0.3)
  )
  panel.GetPointsAttr().Set(
      Vt.Vec3fArray([
          Gf.Vec3f(-1.2, 1.35, -0.9),
          Gf.Vec3f(1.2, 1.35, -0.9),
          Gf.Vec3f(1.2, 0.85, 0.7),
          Gf.Vec3f(-1.2, 0.85, 0.7),
      ])
  )
  harness.verify('resized_sphere_and_deformed_emissive_mesh', atol=0.07)

  # Flip normals on single-sided emissive Mesh.
  fuzz_helpers.set_attrs(panel_prim, {'mitsuba:shape:flip_normals': True})
  harness.verify('flipped_normals_on_emissive_mesh', atol=0.07)

  # Switch Sphere to `directionalarea` and toggle Panel visibility.
  fuzz_helpers.set_attrs(
      subject_prim, {'mitsuba:emitter:type': 'directionalarea'}
  )
  UsdGeom.Imageable(panel_prim).MakeInvisible()
  harness.verify('sphere_directionalarea_panel_invisible', atol=0.07)

  UsdGeom.Imageable(panel_prim).MakeVisible()
  fuzz_helpers.set_attrs(panel_prim, {'mitsuba:shape:flip_normals': False})
  harness.verify('panel_visible_normals_restored', atol=0.07)

  # Remove `mitsuba:emitter:*` completely so both shapes become scatterers.
  for prim in (panel_prim, subject_prim):
    fuzz_helpers.clear_attrs(prim, 'mitsuba:emitter:')
  UsdLux.SphereLight.Get(stage, '/World/KeyLight').GetIntensityAttr().Set(18.0)
  harness.verify('removed_all_shape_emitters', atol=0.06)


def test_cube_cylinder_emitters_and_mesh_light_api_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=512,
      integrator_type='path',
      include_subject=False,
      include_key_light=False,
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(settings_prim, {'mitsuba:sampler:type': 'ldsampler'})

  # Author shapes alphabetically after `/World/RightWall`.
  lamp_mesh = fuzz_helpers.add_quad_mesh(
      stage,
      '/World/TopStrip',
      [
          (-0.8, 1.2, -0.2),
          (0.8, 1.2, -0.2),
          (0.8, 1.2, 0.2),
          (-0.8, 1.2, 0.2),
      ],
      double_sided=True,
  )
  lamp_material = UsdShade.Material.Define(stage, '/World/Materials/LampMat')
  lamp_shader = UsdShade.Shader.Define(
      stage, '/World/Materials/LampMat/Surface'
  )
  lamp_shader.CreateIdAttr('UsdPreviewSurface')
  lamp_shader.CreateInput('diffuseColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(0.0, 0.0, 0.0)
  )
  emissive_input = lamp_shader.CreateInput(
      'emissiveColor', Sdf.ValueTypeNames.Color3f
  )
  emissive_input.Set(Gf.Vec3f(1.0, 1.0, 1.0))
  lamp_material.CreateSurfaceOutput().ConnectToSource(
      lamp_shader.ConnectableAPI(), 'surface'
  )
  fuzz_helpers.bind_material(lamp_mesh.GetPrim(), lamp_material)
  UsdLux.MeshLightAPI.Apply(lamp_mesh.GetPrim())
  lamp_light = UsdLux.LightAPI(lamp_mesh.GetPrim())
  lamp_light.CreateIntensityAttr(2.0)
  lamp_light.CreateColorAttr(Gf.Vec3f(0.8, 1.0, 0.3))

  cube = UsdGeom.Cube.Define(stage, '/World/Z1GlowCube')
  cube.CreateSizeAttr(0.65)
  cube.AddTranslateOp().Set(Gf.Vec3d(-0.75, -0.45, 0.0))
  cube_prim = cube.GetPrim()
  fuzz_helpers.set_attrs(
      cube_prim,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(2.4, 0.9, 0.35),
      },
  )

  cylinder = UsdGeom.Cylinder.Define(stage, '/World/Z2GlowTube')
  cylinder.CreateRadiusAttr(0.18)
  cylinder.CreateHeightAttr(1.0)
  cylinder.CreateAxisAttr(UsdGeom.Tokens.y)
  cylinder.AddTranslateOp().Set(Gf.Vec3d(0.75, -0.2, -0.2))
  cylinder_prim = cylinder.GetPrim()
  fuzz_helpers.set_attrs(
      cylinder_prim,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(0.25, 1.5, 2.8),
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'emitters_cube_cylinder_meshlight'
  )
  # Hydra tessellates `UsdGeom.Cube` while offline uses Mitsuba's `cube` plugin.
  harness.verify('initial_cube_cylinder_and_meshlight', atol=0.15, rtol=0.05)

  cube.GetSizeAttr().Set(0.85)
  cylinder.GetAxisAttr().Set(UsdGeom.Tokens.x)
  cylinder.GetRadiusAttr().Set(0.26)
  fuzz_helpers.set_attrs(
      cylinder_prim, {'mitsuba:emitter:radiance': Gf.Vec3f(2.8, 0.35, 2.4)}
  )
  lamp_light.GetIntensityAttr().Set(4.5)
  emissive_input.Set(Gf.Vec3f(0.2, 1.0, 0.8))
  harness.verify(
      'resized_cube_rotated_cylinder_boosted_meshlight', atol=0.15, rtol=0.05
  )

  cube_prim.SetActive(False)
  harness.verify('cube_emitter_deactivated', atol=0.08, rtol=0.05)

  cube_prim.SetActive(True)
  harness.verify('cube_emitter_reactivated', atol=0.15, rtol=0.05)


def test_unbound_emitter_mesh_default_bsdf_absorbs_incident_light():
  """Verifies unbound emitter shapes default to black (`reflectance=0`) BSDF."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(32, 32),
      spp=64,
      integrator_type='direct',
      include_subject=False,
  )
  emitter_card = fuzz_helpers.add_quad_mesh(
      stage,
      '/World/Z1UnboundEmitterCard',
      [
          (-0.7, -0.7, -0.3),
          (0.7, -0.7, -0.3),
          (0.7, 0.7, -0.3),
          (-0.7, 0.7, -0.3),
      ],
      double_sided=False,
  )
  card_prim = emitter_card.GetPrim()
  fuzz_helpers.set_attrs(
      card_prim,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(0.2, 0.3, 0.5),
      },
  )
  UsdLux.SphereLight.Get(stage, '/World/KeyLight').GetIntensityAttr().Set(12.0)

  harness = fuzz_helpers.LiveUpdateHarness(
      stage, 'emitters_unbound_default_bsdf'
  )
  harness.verify('initial_unbound_emitter_absorbs_keylight', atol=0.04)

  fuzz_helpers.set_attrs(
      card_prim, {'mitsuba:emitter:radiance': Gf.Vec3f(0.5, 0.2, 0.3)}
  )
  harness.verify('updated_unbound_emitter_radiance', atol=0.04)


def test_ies_shaping_profile_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(44, 44),
      spp=64,
      integrator_type='direct',
      include_subject=False,
  )
  light = UsdLux.SphereLight.Get(stage, '/World/KeyLight')
  light_prim = light.GetPrim()
  light.GetIntensityAttr().Set(24.0)
  shaping = UsdLux.ShapingAPI.Apply(light_prim)
  ies_base = f'{test_helpers.TEST_ASSETS_PATH}/lights/textures/ies'
  shaping.CreateShapingIesFileAttr(Sdf.AssetPath(f'{ies_base}/step.ies'))
  shaping.CreateShapingIesNormalizeAttr(True)
  shaping.CreateShapingIesAngleScaleAttr(1.0)
  rotation_op = light.AddRotateXYZOp()
  rotation_op.Set(Gf.Vec3f(90.0, 0.0, 0.0))

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_ies_profiles')
  harness.verify('initial_step_ies', atol=0.05)

  shaping.GetShapingIesFileAttr().Set(
      Sdf.AssetPath(f'{ies_base}/asymmetric.ies')
  )
  rotation_op.Set(Gf.Vec3f(65.0, 25.0, 0.0))
  harness.verify('swapped_to_asymmetric_ies_and_rotated', atol=0.05)

  shaping.GetShapingIesAngleScaleAttr().Set(0.55)
  shaping.GetShapingIesNormalizeAttr().Set(False)
  light.GetIntensityAttr().Set(6.0)
  harness.verify('edited_ies_angle_scale_and_normalize', atol=0.05)

  # Remove IES file so emitter unwraps back to a normal point light.
  fuzz_helpers.set_attrs(light_prim, {'inputs:shaping:ies:file': None})
  light.GetIntensityAttr().Set(18.0)
  harness.verify('removed_ies_profile_back_to_point', atol=0.04)


def test_portal_emitter_with_environment_live_updates():
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=128,
      integrator_type='direct',
      include_key_light=False,
  )
  stage.RemovePrim('/World/RightWall')
  fuzz_helpers.add_quad_mesh(
      stage,
      '/World/RightTopBlocker',
      [
          (1.6, 0.4, -1.5),
          (1.6, 0.4, 1.5),
          (1.6, 1.5, 1.5),
          (1.6, 1.5, -1.5),
      ],
      diffuse_color=(0.2, 0.2, 0.25),
  )
  fuzz_helpers.add_quad_mesh(
      stage,
      '/World/RightBottomBlocker',
      [
          (1.6, -1.5, -1.5),
          (1.6, -1.5, 1.5),
          (1.6, -0.4, 1.5),
          (1.6, -0.4, -1.5),
      ],
      diffuse_color=(0.2, 0.2, 0.25),
  )

  dome = UsdLux.DomeLight.Define(stage, '/World/Env')
  dome.CreateIntensityAttr(2.5)
  dome.CreateTextureFileAttr(
      Sdf.AssetPath(
          f'{test_helpers.TEST_ASSETS_PATH}/lights/textures/envmap.png'
      )
  )
  dome_rotation = dome.AddRotateYOp()
  dome_rotation.Set(0.0)

  portal_light = UsdLux.SphereLight.Define(stage, '/World/WindowPortal')
  portal_light.CreateTreatAsPointAttr(True)
  portal_translate = portal_light.AddTranslateOp()
  portal_translate.Set(Gf.Vec3d(1.6, 0.0, 0.0))
  portal_light.AddRotateYOp().Set(90.0)
  portal_prim = portal_light.GetPrim()
  fuzz_helpers.set_attrs(portal_prim, {'mitsuba:emitter:type': 'portal'})

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_portal')
  harness.verify('initial_envmap_with_portal', atol=0.07)

  stage.RemovePrim('/World/RightTopBlocker')
  portal_translate.Set(Gf.Vec3d(1.6, 0.55, 0.0))
  dome_rotation.Set(120.0)
  harness.verify('portal_moved_and_envmap_rotated', atol=0.08)


def test_portal_in_place_to_world_move_to_pinhole_window():
  """Moves only a `portal`'s `to_world` onto a pinhole skylight in place."""
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(24, 24),
      spp=16,
      integrator_type='direct',
      include_subject=False,
      include_key_light=False,
  )
  settings_prim = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:integrator:bsdf_samples': 0,
          'mitsuba:integrator:emitter_samples': 1,
      },
  )

  stage.RemovePrim('/World/Ceiling')
  half_width = 0.04
  ceiling_quads = {
      'CeilNorth': [
          (-1.6, 1.5, -1.5),
          (1.6, 1.5, -1.5),
          (1.6, 1.5, -half_width),
          (-1.6, 1.5, -half_width),
      ],
      'CeilSouth': [
          (-1.6, 1.5, half_width),
          (1.6, 1.5, half_width),
          (1.6, 1.5, 1.5),
          (-1.6, 1.5, 1.5),
      ],
      'CeilWest': [
          (-1.6, 1.5, -half_width),
          (-half_width, 1.5, -half_width),
          (-half_width, 1.5, half_width),
          (-1.6, 1.5, half_width),
      ],
      'CeilEast': [
          (half_width, 1.5, -half_width),
          (1.6, 1.5, -half_width),
          (1.6, 1.5, half_width),
          (half_width, 1.5, half_width),
      ],
  }
  for name, points in ceiling_quads.items():
    fuzz_helpers.add_quad_mesh(
        stage, f'/World/{name}', points, diffuse_color=(0.2, 0.2, 0.2)
    )

  dome = UsdLux.DomeLight.Define(stage, '/World/Env')
  dome.CreateIntensityAttr(400.0)
  dome.CreateColorAttr(Gf.Vec3f(1.0, 0.9, 0.5))

  portal_light = UsdLux.SphereLight.Define(stage, '/World/PinholePortal')
  portal_light.CreateTreatAsPointAttr(True)
  portal_translate = portal_light.AddTranslateOp()
  portal_translate.Set(Gf.Vec3d(-3.5, 1.49, 0.0))
  portal_light.AddRotateXOp().Set(-90.0)
  portal_prim = portal_light.GetPrim()
  fuzz_helpers.set_attrs(portal_prim, {'mitsuba:emitter:type': 'portal'})

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'emitters_portal_in_place')
  harness.verify('initial_occluded_portal', atol=0.05)

  portal_translate.Set(Gf.Vec3d(0.0, 1.49, 0.0))
  harness.verify('portal_moved_onto_pinhole_in_place', atol=0.05)
