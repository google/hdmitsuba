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

"""Fuzz tests for `mitsuba:sensor:*` plugin specs, filters, and meters."""

from __future__ import annotations

from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import Vt

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers


def test_projective_sensor_specs() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(48, 48),
      spp=64,
      integrator_type='direct',
      include_subject=False,
  )
  for name, radius, pos, color in (
      ('NearSphere', 0.42, (-0.45, -0.25, 1.4), (0.15, 0.85, 0.75)),
      ('FarSphere', 0.55, (0.55, 0.2, -0.9), (0.95, 0.72, 0.15)),
  ):
    sphere = UsdGeom.Sphere.Define(stage, f'/World/{name}')
    sphere.CreateRadiusAttr(radius)
    sphere.AddTranslateOp().Set(Gf.Vec3d(*pos))
    material = fuzz_helpers.add_preview_material(
        stage, f'/World/Materials/{name}Mat', diffuse_color=color
    )
    fuzz_helpers.bind_material(sphere.GetPrim(), material)

  fuzz_helpers.set_attrs(
      stage.GetPrimAtPath('/World/BackWall'),
      {
          'mitsuba:shape:bsdf:type': 'diffuse',
          'mitsuba:shape:bsdf:reflectance:type': 'checkerboard',
          'mitsuba:shape:bsdf:reflectance:color0': Gf.Vec3f(0.9, 0.9, 0.9),
          'mitsuba:shape:bsdf:reflectance:color1': Gf.Vec3f(0.12, 0.12, 0.15),
      },
  )

  camera = UsdGeom.Camera.Get(stage, '/World/Camera')
  camera_prim = camera.GetPrim()
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_sensors_projective')
  harness.verify('initial_usd_perspective', atol=0.03)

  camera.GetFocalLengthAttr().Set(22.0)
  harness.verify('usd_focal_length_22', atol=0.03)

  steps = (
      (
          'mitsuba_perspective_fov34',
          {
              'mitsuba:sensor:type': 'perspective',
              'mitsuba:sensor:fov': 34.0,
              'mitsuba:sensor:fov_axis': 'x',
          },
          0.03,
      ),
      ('perspective_near_clip_slice', {'mitsuba:sensor:near_clip': 3.3}, 0.03),
      (
          'perspective_fov52_restored_clip',
          {'mitsuba:sensor:near_clip': 0.1, 'mitsuba:sensor:fov': 52.0},
          0.03,
      ),
      (
          'thinlens_focus_near',
          {
              'mitsuba:sensor:type': 'thinlens',
              'mitsuba:sensor:aperture_radius': 0.25,
              'mitsuba:sensor:focus_distance': 2.55,
          },
          0.05,
      ),
      (
          'thinlens_rack_focus_far',
          {
              'mitsuba:sensor:focus_distance': 5.2,
              'mitsuba:sensor:aperture_radius': 0.32,
          },
          0.05,
      ),
      (
          'orthographic_default',
          {
              'mitsuba:sensor:fov': None,
              'mitsuba:sensor:fov_axis': None,
              'mitsuba:sensor:aperture_radius': None,
              'mitsuba:sensor:focus_distance': None,
              'mitsuba:sensor:type': 'orthographic',
          },
          0.03,
      ),
      (
          'perspective_restored',
          {
              'mitsuba:sensor:type': 'perspective',
              'mitsuba:sensor:fov': 48.0,
          },
          0.03,
      ),
  )
  for label, attrs, atol in steps:
    fuzz_helpers.set_attrs(camera_prim, attrs)
    harness.verify(label, atol=atol)

  camera_xform = UsdGeom.Xformable(camera_prim)
  camera_xform.ClearXformOpOrder()
  camera_translate = camera_xform.AddTranslateOp()
  camera_translate.Set(Gf.Vec3d(0.35, 0.15, 3.6))
  harness.verify('usd_camera_translate', atol=0.03)

  camera_translate.Set(Gf.Vec3d(0.0, 0.0, 4.0))
  harness.verify('usd_camera_translate_back', atol=0.03)


def test_usd_camera_projection_to_orthographic() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40), spp=48, integrator_type='direct'
  )
  camera = UsdGeom.Camera.Get(stage, '/World/Camera')
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_usd_ortho_projection')
  harness.verify('initial_perspective', atol=0.03)

  camera.CreateProjectionAttr().Set(UsdGeom.Tokens.orthographic)
  camera.GetHorizontalApertureAttr().Set(24.0)
  camera.GetVerticalApertureAttr().Set(24.0)
  harness.verify('switched_to_orthographic', atol=0.04)

  camera.GetHorizontalApertureAttr().Set(14.0)
  camera.GetVerticalApertureAttr().Set(14.0)
  harness.verify('zoomed_orthographic_aperture', atol=0.04)


def test_radiancemeter_and_distant_specs() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(1, 1),
      spp=128,
      integrator_type='direct',
      include_subject=False,
  )
  camera_prim = stage.GetPrimAtPath('/World/Camera')
  camera_xform = UsdGeom.Xformable(camera_prim)
  camera_xform.ClearXformOpOrder()
  camera_translate = camera_xform.AddTranslateOp()
  camera_rotate_y = camera_xform.AddRotateYOp()
  camera_translate.Set(Gf.Vec3d(0.0, 0.0, 0.0))
  camera_rotate_y.Set(90.0)
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': 'radiancemeter',
          'mitsuba:sensor:film:rfilter:type': 'box',
      },
  )
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_radiancemeter')
  harness.verify('initial_left_red_wall', atol=0.02)

  camera_rotate_y.Set(-90.0)
  harness.verify('point_right_blue_wall', atol=0.02)

  camera_translate.Set(Gf.Vec3d(0.0, 1.15, 0.9))
  harness.verify('shift_origin_near_light', atol=0.02)

  camera_translate.Set(Gf.Vec3d(0.0, 0.0, 4.0))
  camera_rotate_y.Set(0.0)
  harness.verify('usd_camera_backwall', atol=0.02)

  camera_translate.Set(Gf.Vec3d(0.0, 0.0, 0.0))
  camera_rotate_y.Set(90.0)
  harness.verify('rotate_usd_camera_to_left_wall', atol=0.02)

  # Non-unit RenderSettings resolution broadcasts identically to 1x1 offline.
  fuzz_helpers.set_attrs(
      stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH),
      {'resolution': Gf.Vec2i(4, 4)},
  )
  harness.verify('radiancemeter_res4x4', atol=0.02, expect_changed=False)

  # Distant sensor direction update and multi-sphere scene bsphere expansion.
  distant_stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(distant_stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(distant_stage, 1.0)
  UsdGeom.Xform.Define(distant_stage, '/World')
  settings = test_helpers.create_render_settings(
      distant_stage, resolution=(1, 1), spp=512
  )
  fuzz_helpers.set_attrs(
      settings.GetPrim(),
      {'mitsuba:seed': 0, 'mitsuba:integrator:type': 'direct'},
  )
  sphere_a = UsdGeom.Sphere.Define(distant_stage, '/World/SphereA')
  sphere_a.CreateRadiusAttr(1.0)
  fuzz_helpers.set_attrs(
      sphere_a.GetPrim(),
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(2.0, 0.2, 0.1),
      },
  )
  sphere_b = UsdGeom.Sphere.Define(distant_stage, '/World/SphereB')
  sphere_b.CreateRadiusAttr(0.8)
  move_b = sphere_b.AddTranslateOp()
  move_b.Set(Gf.Vec3d(0.0, 0.0, 0.0))
  fuzz_helpers.set_attrs(
      sphere_b.GetPrim(),
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(0.1, 4.0, 0.2),
      },
  )
  distant_cam = UsdGeom.Camera.Define(distant_stage, '/World/Camera').GetPrim()
  fuzz_helpers.set_attrs(
      distant_cam,
      {
          'mitsuba:sensor:type': 'distant',
          'mitsuba:sensor:film:rfilter:type': 'box',
      },
  )
  distant_harness = fuzz_helpers.LiveUpdateHarness(
      distant_stage, 'fuzz_distant_sensor'
  )
  distant_harness.verify('initial_bsphere', atol=0.05)

  move_b.Set(Gf.Vec3d(3.5, 0.0, 0.0))
  distant_harness.verify('expanded_bsphere', atol=0.05)

  UsdGeom.Xformable(distant_cam).AddRotateYOp().Set(90.0)
  distant_harness.verify('edited_direction_x', atol=0.05)


def test_film_rfilters_per_camera_sampler_and_crop() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(32, 32),
      spp=64,
      integrator_type='direct',
      include_key_light=False,
  )
  subject = stage.GetPrimAtPath('/World/Subject')
  UsdGeom.Xformable(subject).AddScaleOp().Set(Gf.Vec3f(1.25, 0.65, 1.0))
  fuzz_helpers.set_attrs(
      subject,
      {
          'mitsuba:emitter:type': 'area',
          'mitsuba:emitter:radiance': Gf.Vec3f(3.0, 2.5, 0.8),
      },
  )
  camera_prim = stage.GetPrimAtPath('/World/Camera')
  fuzz_helpers.set_attrs(
      camera_prim, {'mitsuba:sensor:film:rfilter:type': 'box'}
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_film_rfilters')
  harness.verify('initial_box', atol=0.03)

  rfilter_steps = (
      (
          'tent_r22',
          {
              'mitsuba:sensor:film:rfilter:type': 'tent',
              'mitsuba:sensor:film:rfilter:radius': 2.2,
          },
          0.015,
      ),
      (
          'gaussian_035',
          {
              'mitsuba:sensor:film:rfilter:radius': None,
              'mitsuba:sensor:film:rfilter:type': 'gaussian',
              'mitsuba:sensor:film:rfilter:stddev': 0.35,
          },
          0.015,
      ),
      ('gaussian_25', {'mitsuba:sensor:film:rfilter:stddev': 2.5}, 0.015),
      (
          'mitchell_b0_c1',
          {
              'mitsuba:sensor:film:rfilter:stddev': None,
              'mitsuba:sensor:film:rfilter:type': 'mitchell',
              'mitsuba:sensor:film:rfilter:B': 0.0,
              'mitsuba:sensor:film:rfilter:C': 1.0,
          },
          0.015,
      ),
      (
          'catmullrom',
          {
              'mitsuba:sensor:film:rfilter:B': None,
              'mitsuba:sensor:film:rfilter:C': None,
              'mitsuba:sensor:film:rfilter:type': 'catmullrom',
          },
          0.015,
      ),
      (
          'lanczos_lobes4',
          {
              'mitsuba:sensor:film:rfilter:type': 'lanczos',
              'mitsuba:sensor:film:rfilter:lobes': 4,
          },
          0.005,
      ),
  )
  for label, attrs, min_delta in rfilter_steps:
    fuzz_helpers.set_attrs(camera_prim, attrs)
    harness.verify(label, atol=0.03, min_max_delta=min_delta)

  # Per-camera sampler attach/edit/remove and dynamic crop window updates.
  crop_stage = fuzz_helpers.create_cornell_stage(
      resolution=(48, 48), spp=36, integrator_type='path'
  )
  crop_cam = crop_stage.GetPrimAtPath('/World/Camera')
  crop_harness = fuzz_helpers.LiveUpdateHarness(
      crop_stage, 'fuzz_cam_sampler_crop'
  )
  crop_harness.verify('initial_full_frame', atol=0.05)

  fuzz_helpers.set_attrs(
      crop_cam,
      {
          'mitsuba:sensor:sampler:type': 'stratified',
          'mitsuba:sensor:sampler:sample_count': 4,
          'mitsuba:sensor:sampler:jitter': False,
      },
  )
  crop_harness.verify('camera_stratified_spp4', atol=0.06)

  fuzz_helpers.set_attrs(
      crop_cam,
      {
          'mitsuba:sensor:sampler:sample_count': 36,
          'mitsuba:sensor:sampler:jitter': True,
      },
  )
  crop_harness.verify('camera_stratified_spp36', atol=0.05)

  fuzz_helpers.clear_attrs(crop_cam, 'mitsuba:sensor:sampler:')
  crop_harness.verify('camera_sampler_removed', atol=0.05)

  fuzz_helpers.set_attrs(
      crop_cam,
      {
          'mitsuba:sensor:film:crop_offset_x': 8,
          'mitsuba:sensor:film:crop_offset_y': 6,
          'mitsuba:sensor:film:crop_width': 24,
          'mitsuba:sensor:film:crop_height': 20,
      },
  )
  crop_harness.verify('crop_8_6_24_20', atol=0.05, crop_box=(8, 6, 24, 20))

  fuzz_helpers.set_attrs(
      crop_cam,
      {
          'mitsuba:sensor:film:crop_offset_x': 16,
          'mitsuba:sensor:film:crop_offset_y': 14,
      },
  )
  crop_harness.verify('crop_16_14_24_20', atol=0.05, crop_box=(16, 14, 24, 20))

  fuzz_helpers.clear_attrs(crop_cam, 'mitsuba:sensor:film:crop_')
  crop_harness.verify('crop_removed_full_frame', atol=0.05)


def test_irradiancemeter_deform_retarget_and_late_shape() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(1, 1),
      spp=512,
      integrator_type='direct',
      include_subject=False,
      include_key_light=False,
  )
  meter_quad = fuzz_helpers.add_quad_mesh(
      stage,
      '/World/MeterQuad',
      [(-0.3, 0.0, 0.3), (0.3, 0.0, 0.3), (0.3, 0.0, -0.3), (-0.3, 0.0, -0.3)],
      diffuse_color=(0.5, 0.5, 0.5),
      double_sided=False,
  )
  quad_translate = UsdGeom.Xformable(meter_quad).AddTranslateOp()
  quad_translate.Set(Gf.Vec3d(0.0, -0.4, 0.5))

  meter_sphere = UsdGeom.Sphere.Define(stage, '/World/MeterSphere')
  meter_sphere.CreateRadiusAttr(0.25)
  sphere_translate = meter_sphere.AddTranslateOp()
  sphere_translate.Set(Gf.Vec3d(-1.0, -0.8, 0.0))

  # Alphabetical emitter order matches Hydra's map order at seed=0.
  blue_light = UsdLux.SphereLight.Define(stage, '/World/BlueFill')
  blue_light.CreateTreatAsPointAttr(True)
  blue_light.CreateIntensityAttr(8.0)
  blue_light.CreateColorAttr(Gf.Vec3f(0.1, 0.3, 1.0))
  blue_light.AddTranslateOp().Set(Gf.Vec3d(-1.0, -0.2, 0.0))

  key_light = UsdLux.SphereLight.Define(stage, '/World/KeyLight')
  key_light.CreateTreatAsPointAttr(True)
  key_light.CreateIntensityAttr(18.0)
  key_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
  key_light.AddTranslateOp().Set(Gf.Vec3d(0.35, 1.15, 0.9))

  camera_prim = stage.GetPrimAtPath('/World/Camera')
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': 'irradiancemeter',
          'mitsuba:sensor:shape': '/World/MeterQuad',
          'mitsuba:sensor:film:rfilter:type': 'box',
      },
  )
  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_irradiancemeter_edits')
  harness.verify('initial_quad_meter', atol=0.06)

  key_light.GetIntensityAttr().Set(32.0)
  key_light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.4, 0.2))
  harness.verify('edit_light', atol=0.08)

  quad_translate.Set(Gf.Vec3d(0.35, 0.55, 0.9))
  harness.verify('translate_quad_near_light', atol=0.12, rtol=0.03)

  meter_quad.GetPointsAttr().Set(
      Vt.Vec3fArray([
          Gf.Vec3f(-0.5, -0.6, 0.5),
          Gf.Vec3f(0.5, -0.1, 0.5),
          Gf.Vec3f(0.5, -0.1, -0.5),
          Gf.Vec3f(-0.5, -0.6, -0.5),
      ])
  )
  harness.verify('deform_quad_vertices', atol=0.1, rtol=0.03)

  fuzz_helpers.set_attrs(
      camera_prim, {'mitsuba:sensor:shape': '/World/MeterSphere'}
  )
  harness.verify('retarget_to_sphere', atol=0.08, rtol=0.03)

  meter_sphere.GetRadiusAttr().Set(0.5)
  sphere_translate.Set(Gf.Vec3d(-1.0, -0.95, 0.0))
  harness.verify('resize_and_move_sphere', atol=0.08, rtol=0.03)

  # Late target creation and deactivation/reactivation on a second camera.
  late_stage = fuzz_helpers.create_cornell_stage(
      resolution=(1, 1),
      spp=256,
      integrator_type='direct',
      include_subject=False,
  )
  fuzz_helpers.set_attrs(
      late_stage.GetPrimAtPath('/World/Camera'),
      {
          'mitsuba:sensor:type': 'radiancemeter',
          'mitsuba:sensor:film:rfilter:type': 'box',
      },
  )
  meter_cam = UsdGeom.Camera.Define(late_stage, '/World/MeterCam').GetPrim()
  fuzz_helpers.set_attrs(
      meter_cam,
      {
          'mitsuba:sensor:type': 'irradiancemeter',
          'mitsuba:sensor:shape': '/World/LatePatch',
          'mitsuba:sensor:film:rfilter:type': 'box',
      },
  )
  meter_cam.SetActive(False)

  late_harness = fuzz_helpers.LiveUpdateHarness(
      late_stage, 'fuzz_irradiancemeter_late', camera_path='/World/Camera'
  )
  late_harness.verify('before_patch_exists', atol=0.05)

  late_patch = fuzz_helpers.add_quad_mesh(
      late_stage,
      '/World/LatePatch',
      [
          (-0.4, -0.5, 0.4),
          (0.4, -0.5, 0.4),
          (0.4, -0.5, -0.4),
          (-0.4, -0.5, -0.4),
      ],
      diffuse_color=(0.6, 0.6, 0.6),
      double_sided=False,
  )
  meter_cam.SetActive(True)
  late_harness.set_camera('/World/MeterCam')
  late_harness.verify('activate_with_new_patch', atol=0.08)

  late_patch.GetPrim().SetActive(False)
  meter_cam.SetActive(False)
  late_harness.set_camera('/World/Camera')
  late_harness.verify('deactivated', atol=0.05)

  late_patch.GetPrim().SetActive(True)
  UsdGeom.Xformable(late_patch).AddTranslateOp().Set(Gf.Vec3d(0.3, 0.8, 0.6))
  meter_cam.SetActive(True)
  late_harness.set_camera('/World/MeterCam')
  late_harness.verify('reactivated_closer', atol=0.12, rtol=0.03)
