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

"""Fuzz tests for participating media, volumes, and phase function updates."""

from __future__ import annotations

from pxr import Gf
from pxr import Sdf
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers


def test_homogeneous_medium_and_null_bsdf_lifecycle() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=128,
      integrator_type='volpath',
      include_subject=False,
  )
  box_prim = fuzz_helpers.add_box_mesh(
      stage,
      '/World/FogBox',
      half_extents=(0.45, 0.45, 0.45),
      center=(-0.45, -0.35, 0.0),
  ).GetPrim()
  box_scale = UsdGeom.Xformable(box_prim).AddScaleOp()
  box_scale.Set(Gf.Vec3f(1.0, 1.0, 1.0))

  glass_orb = UsdGeom.Sphere.Define(stage, '/World/GlassOrb')
  glass_orb.CreateRadiusAttr(0.42)
  glass_orb.AddTranslateOp().Set(Gf.Vec3d(0.65, -0.45, 0.1))
  orb_prim = glass_orb.GetPrim()
  fuzz_helpers.set_attrs(
      orb_prim,
      {
          'mitsuba:shape:bsdf:type': 'dielectric',
          'mitsuba:shape:bsdf:int_ior': 1.5,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_homogeneous_medium')
  harness.verify('initial_no_media', atol=0.06)

  # Dynamically attach interior media (auto `null` BSDF on unbound FogBox).
  fuzz_helpers.set_attrs(
      box_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.75, 0.6, 0.3),
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.15, 0.85, 0.9),
          'mitsuba:shape:interior:scale': 4.0,
      },
  )
  fuzz_helpers.set_attrs(
      orb_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.1, 0.625, 1.0),
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.95, 0.6, 0.1),
          'mitsuba:shape:interior:scale': 7.2,
      },
  )
  harness.verify('attached_interior_media', atol=0.07)

  fuzz_helpers.set_attrs(
      box_prim,
      {
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.95, 0.2, 0.75),
          'mitsuba:shape:interior:scale': 9.0,
      },
  )
  box_scale.Set(Gf.Vec3f(1.35, 1.5, 1.2))
  glass_orb.GetRadiusAttr().Set(0.58)
  fuzz_helpers.set_attrs(
      orb_prim, {'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.9, 0.08, 0.9)}
  )
  harness.verify('edited_albedo_density_and_size', atol=0.07)

  fuzz_helpers.clear_attrs(box_prim, 'mitsuba:shape:interior:')
  harness.verify('removed_fogbox_medium', atol=0.07)


def test_usd_shade_volume_material_updates() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=128,
      integrator_type='volpath',
      include_subject=False,
  )
  cloud = fuzz_helpers.add_box_mesh(
      stage,
      '/World/ShaderCloud',
      half_extents=(0.7, 0.7, 0.55),
      center=(0.0, -0.2, 0.0),
  )
  material = UsdShade.Material.Define(stage, '/World/Materials/VolMat')
  volume_shader = UsdShade.Shader.Define(
      stage, '/World/Materials/VolMat/Volume'
  )
  volume_shader.CreateIdAttr('mitsuba_homogeneous')
  sigma_input = volume_shader.CreateInput('sigma_t', Sdf.ValueTypeNames.Float)
  sigma_input.Set(2.5)
  albedo_shader = UsdShade.Shader.Define(
      stage, '/World/Materials/VolMat/Albedo'
  )
  albedo_shader.CreateIdAttr('mitsuba_srgb')
  color_input = albedo_shader.CreateInput('color', Sdf.ValueTypeNames.Color3f)
  color_input.Set(Gf.Vec3f(0.2, 0.85, 0.35))
  volume_shader.CreateInput(
      'albedo', Sdf.ValueTypeNames.Color3f
  ).ConnectToSource(
      albedo_shader.CreateOutput('rgb', Sdf.ValueTypeNames.Color3f)
  )
  phase_shader = UsdShade.Shader.Define(stage, '/World/Materials/VolMat/Phase')
  phase_shader.CreateIdAttr('mitsuba_hg')
  g_input = phase_shader.CreateInput('g', Sdf.ValueTypeNames.Float)
  g_input.Set(-0.5)
  volume_shader.CreateInput('phase', Sdf.ValueTypeNames.Token).ConnectToSource(
      phase_shader.CreateOutput('out', Sdf.ValueTypeNames.Token)
  )
  material.CreateOutput(
      'mitsuba:volume', Sdf.ValueTypeNames.Token
  ).ConnectToSource(
      volume_shader.CreateOutput('volume', Sdf.ValueTypeNames.Token)
  )
  fuzz_helpers.bind_material(cloud.GetPrim(), material)

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_usd_shade_volume')
  harness.verify('initial_green_cloud', atol=0.07)

  sigma_input.Set(5.0)
  color_input.Set(Gf.Vec3f(0.95, 0.55, 0.15))
  g_input.Set(0.65)
  harness.verify('updated_sigma_albedo_and_hg', atol=0.07)


def test_heterogeneous_gridvolume_and_constvolume() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=128,
      integrator_type='volpathmis',
      include_subject=False,
  )
  smoke_prim = fuzz_helpers.add_box_mesh(
      stage,
      '/World/SmokeBox',
      half_extents=(1.0, 1.0, 0.9),
      center=(0.0, -0.2, 0.0),
  ).GetPrim()
  volume_path = (
      f'{test_helpers.TEST_ASSETS_PATH}/materials/textures/density.vol'
  )
  initial_xform = Gf.Matrix4d().SetScale(
      Gf.Vec3d(1.4, 1.4, 1.4)
  ) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(-0.7, -0.9, -0.7))

  fuzz_helpers.set_attrs(
      smoke_prim,
      {
          'mitsuba:shape:interior:type': 'heterogeneous',
          'mitsuba:shape:interior:scale': 12.0,
          'mitsuba:shape:interior:sigma_t:type': 'gridvolume',
          'mitsuba:shape:interior:sigma_t:filename': volume_path,
          'mitsuba:shape:interior:sigma_t:filter_type': 'trilinear',
          'mitsuba:shape:interior:sigma_t:to_world': initial_xform,
          'mitsuba:shape:interior:albedo:type': 'constvolume',
          'mitsuba:shape:interior:albedo:value': Gf.Vec3f(0.9, 0.85, 0.8),
      },
  )
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_heterogeneous_volumes')
  harness.verify('initial_smoke', atol=0.07)

  fuzz_helpers.set_attrs(
      smoke_prim,
      {
          'mitsuba:shape:interior:albedo:value': Gf.Vec3f(0.15, 0.9, 0.55),
          'mitsuba:shape:interior:scale': 35.0,
      },
  )
  harness.verify('edited_albedo_and_scale', atol=0.08)

  shifted_xform = Gf.Matrix4d().SetScale(
      Gf.Vec3d(0.85, 1.3, 0.85)
  ) * Gf.Matrix4d().SetTranslate(Gf.Vec3d(0.05, -0.7, -0.3))
  fuzz_helpers.set_attrs(
      smoke_prim, {'mitsuba:shape:interior:sigma_t:to_world': shifted_xform}
  )
  UsdGeom.Xformable(smoke_prim).AddScaleOp().Set(Gf.Vec3f(1.2, 1.1, 1.0))
  harness.verify('resized_gridvolume_and_box', atol=0.08)

  fuzz_helpers.set_attrs(
      smoke_prim, {'mitsuba:shape:interior:sigma_t:filter_type': 'nearest'}
  )
  harness.verify('filter_nearest', atol=0.08, min_max_delta=0.005)

  fuzz_helpers.set_attrs(
      smoke_prim,
      {
          'mitsuba:shape:interior:sigma_t:filename': None,
          'mitsuba:shape:interior:sigma_t:filter_type': None,
          'mitsuba:shape:interior:sigma_t:to_world': None,
          'mitsuba:shape:interior:sigma_t:type': 'constvolume',
          'mitsuba:shape:interior:sigma_t:value': Gf.Vec3f(0.1, 0.05, 0.2),
      },
  )
  harness.verify('swapped_to_constvolume', atol=0.08)


def test_phase_function_transitions() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=128,
      integrator_type='volpathmis',
      include_subject=False,
      include_key_light=False,
  )
  backlight = UsdLux.SphereLight.Define(stage, '/World/BackPoint')
  backlight.CreateTreatAsPointAttr(True)
  backlight.CreateIntensityAttr(28.0)
  backlight.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.85))
  backlight.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, -1.2))

  slab_prim = fuzz_helpers.add_box_mesh(
      stage,
      '/World/ScatteringSlab',
      half_extents=(1.1, 1.1, 0.35),
      center=(0.0, 0.0, 0.1),
  ).GetPrim()
  prefix = 'mitsuba:shape:interior:phase'
  fuzz_helpers.set_attrs(
      slab_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.8, 0.8, 0.8),
          'mitsuba:shape:interior:scale': 2.0,
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.92, 0.92, 0.92),
          f'{prefix}:type': 'isotropic',
      },
  )
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_phase_functions')
  harness.verify('initial_isotropic', atol=0.07)

  steps = (
      (
          'hg_backward',
          {f'{prefix}:type': 'hg', f'{prefix}:g': -0.75},
          0.07,
          1e-2,
      ),
      ('hg_forward', {f'{prefix}:g': 0.78}, 0.09, 0.03),
      (
          'rayleigh',
          {f'{prefix}:g': None, f'{prefix}:type': 'rayleigh'},
          0.07,
          1e-2,
      ),
      (
          'blendphase_01',
          {
              f'{prefix}:type': 'blendphase',
              f'{prefix}:weight': 0.1,
              f'{prefix}:phase_0:type': 'hg',
              f'{prefix}:phase_0:g': -0.7,
              f'{prefix}:phase_1:type': 'hg',
              f'{prefix}:phase_1:g': 0.75,
          },
          0.08,
          1e-2,
      ),
      (
          'blendphase_09_nested_edit',
          {f'{prefix}:weight': 0.9, f'{prefix}:phase_1:g': 0.85},
          0.09,
          0.03,
      ),
      (
          'tabphase_3bins',
          {
              f'{prefix}:weight': None,
              f'{prefix}:phase_0:type': None,
              f'{prefix}:phase_0:g': None,
              f'{prefix}:phase_1:type': None,
              f'{prefix}:phase_1:g': None,
              f'{prefix}:type': 'tabphase',
              f'{prefix}:values': '2.0, 0.4, 0.05',
          },
          0.07,
          1e-2,
      ),
      (
          'tabphase_resized_5bins',
          {f'{prefix}:values': '0.02, 0.1, 0.3, 1.5, 4.0'},
          0.09,
          0.03,
      ),
  )
  for label, attrs, atol, rtol in steps:
    fuzz_helpers.set_attrs(slab_prim, attrs)
    harness.verify(label, atol=atol, rtol=rtol)


def test_sensor_medium_immersion() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40), spp=128, integrator_type='volpath'
  )
  hull_prim = fuzz_helpers.add_box_mesh(
      stage,
      '/World/RoomMediumHull',
      half_extents=(1.7, 1.6, 3.2),
      center=(0.0, 0.0, 1.5),
  ).GetPrim()
  camera_prim = stage.GetPrimAtPath('/World/Camera')

  def set_matching_fog(
      sigma_t: Gf.Vec3f, albedo: Gf.Vec3f, scale: float, anisotropy: float
  ) -> None:
    for prim, prefix in (
        (hull_prim, 'mitsuba:shape:interior'),
        (camera_prim, 'mitsuba:sensor:medium'),
    ):
      fuzz_helpers.set_attrs(
          prim,
          {
              f'{prefix}:type': 'homogeneous',
              f'{prefix}:sigma_t': sigma_t,
              f'{prefix}:albedo': albedo,
              f'{prefix}:scale': scale,
              f'{prefix}:phase:type': 'hg',
              f'{prefix}:phase:g': anisotropy,
          },
      )

  set_matching_fog(
      Gf.Vec3f(0.25, 0.35, 0.55), Gf.Vec3f(0.85, 0.9, 0.95), 0.8, 0.2
  )
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_sensor_medium')
  harness.verify('initial_blue_haze', atol=0.07)

  set_matching_fog(
      Gf.Vec3f(0.45, 0.35, 0.2), Gf.Vec3f(0.95, 0.6, 0.2), 1.4, 0.65
  )
  harness.verify('denser_amber_fog', atol=0.08)

  UsdGeom.Xformable(camera_prim).ClearXformOpOrder()
  UsdGeom.Xformable(camera_prim).AddTranslateOp().Set(Gf.Vec3d(0.0, -0.1, 1.8))
  harness.verify('camera_moved_inside_fog', atol=0.08)

  fuzz_helpers.clear_attrs(camera_prim, 'mitsuba:sensor:medium:')
  hull_prim.SetActive(False)
  harness.verify('removed_sensor_medium', atol=0.06)
