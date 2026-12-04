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

"""Fuzz tests for integrator, sampler, AOV, and kernel-freezing live updates."""

from __future__ import annotations

import numpy as np
from pxr import Gf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers
import usd_render


def _add_visible_rect_panel(
    stage: Usd.Stage,
    path: str,
    width: float,
    height: float,
    intensity: float,
    color: Gf.Vec3f,
    translate: Gf.Vec3d,
) -> UsdLux.RectLight:
  panel = UsdLux.RectLight.Define(stage, path)
  panel.CreateWidthAttr(width)
  panel.CreateHeightAttr(height)
  panel.CreateIntensityAttr(intensity)
  panel.CreateColorAttr(color)
  panel.AddTranslateOp().Set(translate)
  panel.AddRotateYOp().Set(180.0)
  fuzz_helpers.set_attrs(panel.GetPrim(), {'mitsuba:visibility': 'all'})
  return panel


def test_surface_integrator_transitions() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=256,
      integrator_type='path',
      include_key_light=False,
  )
  settings = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(
      settings,
      {'mitsuba:sampler:type': 'ldsampler', 'mitsuba:integrator:max_depth': 2},
  )
  _add_visible_rect_panel(
      stage,
      '/World/TopLight',
      width=0.9,
      height=0.5,
      intensity=3.5,
      color=Gf.Vec3f(0.9, 0.95, 1.0),
      translate=Gf.Vec3d(0.0, 0.85, -1.35),
  )
  key_light = UsdLux.SphereLight.Define(stage, '/World/KeyLight')
  key_light.CreateTreatAsPointAttr(True)
  key_light.CreateIntensityAttr(6.0)
  key_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
  key_light.AddTranslateOp().Set(Gf.Vec3d(0.35, 0.45, 0.65))

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_surface_integrators')
  harness.verify('initial_path_depth2', atol=0.12, rtol=0.05)

  steps: tuple[
      tuple[str, dict[str, object], float, float, float | None, float], ...
  ] = (
      (
          'path_depth6_rr2',
          {'mitsuba:integrator:max_depth': 6, 'mitsuba:integrator:rr_depth': 2},
          0.12,
          0.05,
          None,
          0.99,
      ),
      (
          'switch_to_direct',
          {
              'mitsuba:integrator:max_depth': None,
              'mitsuba:integrator:rr_depth': None,
              'mitsuba:integrator:type': 'direct',
              'mitsuba:integrator:emitter_samples': 2,
              'mitsuba:integrator:bsdf_samples': 2,
          },
          0.12,
          0.05,
          None,
          0.99,
      ),
      (
          'direct_zero_emitter_samples',
          {
              'mitsuba:integrator:emitter_samples': 0,
              'mitsuba:integrator:bsdf_samples': 4,
          },
          0.12,
          0.05,
          None,
          0.99,
      ),
      (
          'switch_to_depth',
          {
              'mitsuba:integrator:emitter_samples': None,
              'mitsuba:integrator:bsdf_samples': None,
              'mitsuba:integrator:type': 'depth',
          },
          0.01,
          1e-2,
          1e-4,
          0.99,
      ),
      (
          'switch_to_ptracer',
          {
              'mitsuba:sampler:sample_count': 512,
              'mitsuba:integrator:type': 'ptracer',
              'mitsuba:integrator:max_depth': 4,
          },
          0.16,
          0.05,
          None,
          0.98,
      ),
      (
          'restore_path',
          {
              'mitsuba:sampler:sample_count': 256,
              'mitsuba:integrator:type': 'path',
          },
          0.12,
          0.05,
          None,
          0.99,
      ),
  )
  for label, attrs, atol, rtol, fresh_atol, quantile in steps:
    fuzz_helpers.set_attrs(settings, attrs)
    harness.verify(
        label, atol=atol, rtol=rtol, fresh_atol=fresh_atol, quantile=quantile
    )


def test_auxiliary_integrators_and_visibility_toggle() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(32, 32),
      spp=64,
      integrator_type='path',
      include_key_light=False,
  )
  settings = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(settings, {'mitsuba:sampler:type': 'ldsampler'})
  panel = _add_visible_rect_panel(
      stage,
      '/World/TopLight',
      width=1.0,
      height=0.7,
      intensity=3.5,
      color=Gf.Vec3f(0.9, 0.95, 1.0),
      translate=Gf.Vec3d(0.0, 0.8, -1.35),
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_aux_integrators')
  baseline_hd, _ = harness.verify('initial_path', atol=0.08, rtol=0.04)

  # Deprecated `hide_emitters` is ignored; `mitsuba:visibility` controls rays.
  fuzz_helpers.set_attrs(settings, {'mitsuba:integrator:hide_emitters': True})
  ignored_hd, _ = harness.verify(
      'hide_emitters_ignored', expect_changed=False, atol=0.08, rtol=0.04
  )
  test_helpers.robust_assert_close(
      ignored_hd[..., :3], baseline_hd[..., :3], atol=0.08
  )

  fuzz_helpers.set_attrs(settings, {'mitsuba:integrator:hide_emitters': None})
  fuzz_helpers.set_attrs(panel.GetPrim(), {'mitsuba:visibility': 'secondary'})
  harness.verify('panel_visibility_secondary', atol=0.08, rtol=0.04)

  fuzz_helpers.set_attrs(panel.GetPrim(), {'mitsuba:visibility': 'all'})
  harness.verify('panel_visibility_restored', atol=0.08, rtol=0.04)

  # Live switch to `aov` wrapping `direct`, then `moment` wrapping `direct`.
  fuzz_helpers.set_attrs(
      settings,
      {
          'mitsuba:integrator:max_depth': None,
          'mitsuba:integrator:type': 'aov',
          'mitsuba:integrator:aovs': 'nn:sh_normal,dd:depth',
          'mitsuba:integrator:beauty:type': 'direct',
      },
  )
  harness.verify('switch_to_aov_wrapping_direct', atol=0.08, rtol=0.04)

  fuzz_helpers.set_attrs(
      settings,
      {
          'mitsuba:integrator:aovs': None,
          'mitsuba:integrator:type': 'moment',
      },
  )
  harness.verify('switch_to_moment', atol=0.08, rtol=0.04, expect_changed=False)


def test_volumetric_integrator_transitions() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=256,
      integrator_type='path',
      include_subject=False,
      include_key_light=False,
  )
  settings = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(settings, {'mitsuba:sampler:type': 'ldsampler'})
  backlight = _add_visible_rect_panel(
      stage,
      '/World/TopBackLight',
      width=0.8,
      height=0.8,
      intensity=4.5,
      color=Gf.Vec3f(0.4, 0.8, 1.0),
      translate=Gf.Vec3d(0.0, 0.4, -1.35),
  )
  medium_box = fuzz_helpers.add_box_mesh(
      stage,
      '/World/VolumeBox',
      half_extents=(0.65, 0.65, 0.45),
      center=(0.0, -0.3, -0.05),
  )
  fuzz_helpers.set_attrs(
      medium_box.GetPrim(),
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.9, 0.6, 0.3),
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.92, 0.85, 0.25),
          'mitsuba:shape:interior:scale': 3.6,
      },
  )
  key_light = UsdLux.SphereLight.Define(stage, '/World/KeyLight')
  key_light.CreateTreatAsPointAttr(True)
  key_light.CreateIntensityAttr(4.5)
  key_light.CreateColorAttr(Gf.Vec3f(1.0, 0.98, 0.94))
  key_light.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.85, 1.1))

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_volumetric_integrators')
  harness.verify('initial_surface_path', atol=0.12, rtol=0.05)

  fuzz_helpers.set_attrs(
      settings,
      {'mitsuba:integrator:type': 'volpath', 'mitsuba:integrator:max_depth': 8},
  )
  harness.verify('volpath_depth8', atol=0.14, rtol=0.05)

  fuzz_helpers.set_attrs(settings, {'mitsuba:integrator:max_depth': 2})
  harness.verify('volpath_depth2', atol=0.14, rtol=0.05)

  fuzz_helpers.set_attrs(settings, {'mitsuba:integrator:max_depth': 8})
  fuzz_helpers.set_attrs(
      backlight.GetPrim(), {'mitsuba:visibility': 'secondary'}
  )
  harness.verify('volpath_backlight_secondary', atol=0.14, rtol=0.05)

  fuzz_helpers.set_attrs(
      settings,
      {
          'mitsuba:integrator:type': 'volpathmis',
          'mitsuba:integrator:rr_depth': 3,
      },
  )
  fuzz_helpers.set_attrs(backlight.GetPrim(), {'mitsuba:visibility': 'all'})
  harness.verify('volpathmis', atol=0.14, rtol=0.05)


def test_sampler_types_and_seed_reset() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(36, 36),
      spp=4,
      integrator_type='path',
      include_key_light=False,
  )
  settings = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  area_light = UsdLux.RectLight.Define(stage, '/World/AreaKey')
  area_light.CreateWidthAttr(1.4)
  area_light.CreateHeightAttr(1.4)
  area_light.CreateIntensityAttr(7.0)
  area_light.CreateColorAttr(Gf.Vec3f(1.0, 0.95, 0.85))
  area_light.AddTranslateOp().Set(Gf.Vec3d(0.0, 1.45, 0.0))
  area_light.AddRotateXOp().Set(-90.0)

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_samplers')
  harness.verify('initial_independent_spp4_seed0', atol=0.05)

  steps = (
      ('independent_seed37', {'mitsuba:seed': 37}, 0.05),
      ('independent_spp16', {'mitsuba:sampler:sample_count': 16}, 0.05),
      (
          'stratified_no_jitter',
          {
              'mitsuba:sampler:type': 'stratified',
              'mitsuba:sampler:jitter': False,
          },
          0.04,
      ),
      ('stratified_jitter', {'mitsuba:sampler:jitter': True}, 0.04),
      ('multijitter', {'mitsuba:sampler:type': 'multijitter'}, 0.04),
      (
          'orthogonal',
          {
              'mitsuba:sampler:sample_count': 25,
              'mitsuba:sampler:type': 'orthogonal',
          },
          0.04,
      ),
      (
          'ldsampler',
          {
              'mitsuba:sampler:sample_count': 16,
              'mitsuba:sampler:jitter': None,
              'mitsuba:sampler:type': 'ldsampler',
          },
          0.04,
      ),
      (
          'remove_sample_count_and_seed',
          {
              'mitsuba:sampler:type': 'independent',
              'mitsuba:sampler:sample_count': None,
              'mitsuba:seed': None,
          },
          0.05,
      ),
  )
  for label, attrs, atol in steps:
    fuzz_helpers.set_attrs(settings, attrs)
    harness.verify(label, atol=atol)


def test_kernel_freezing_plugin_spec_updates() -> None:
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40), spp=96, integrator_type='volpath'
  )
  settings = stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH)
  fuzz_helpers.set_attrs(settings, {'mitsuba:use_kernel_freezing': True})

  subject_prim = stage.GetPrimAtPath('/World/Subject')
  fuzz_helpers.set_attrs(
      subject_prim,
      {
          'mitsuba:shape:bsdf:type': 'diffuse',
          'mitsuba:shape:bsdf:reflectance': Gf.Vec3f(0.2, 0.85, 0.3),
      },
  )
  camera_prim = stage.GetPrimAtPath('/World/Camera')
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': 'thinlens',
          'mitsuba:sensor:aperture_radius': 0.05,
          'mitsuba:sensor:focus_distance': 4.0,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_frozen_jit_plugins')
  harness.verify('initial_frozen_render', atol=0.06)

  fuzz_helpers.set_attrs(
      subject_prim,
      {'mitsuba:shape:bsdf:reflectance': Gf.Vec3f(0.9, 0.15, 0.7)},
  )
  harness.verify('frozen_bsdf_reflectance', atol=0.06)

  key_light = UsdLux.SphereLight.Get(stage, '/World/KeyLight')
  key_light.GetColorAttr().Set(Gf.Vec3f(0.3, 0.8, 1.0))
  key_light.GetIntensityAttr().Set(28.0)
  UsdGeom.Xformable(camera_prim).ClearXformOpOrder()
  UsdGeom.Xformable(camera_prim).AddTranslateOp().Set(Gf.Vec3d(0.35, 0.1, 3.5))
  harness.verify('frozen_light_and_camera_move', atol=0.06)

  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:aperture_radius': 0.35,
          'mitsuba:sensor:focus_distance': 2.2,
      },
  )
  harness.verify('frozen_thinlens_focus', atol=0.06)


def test_kernel_freezing_scalar_cpp_plugin_updates() -> None:
  # Probes C++ scalar plugin fields (`HomogeneousMedium::m_scale` and
  # `ProjectiveCamera::m_near_clip`) that frozen traces bake as constants.
  stage = fuzz_helpers.create_cornell_stage(
      resolution=(40, 40),
      spp=96,
      integrator_type='volpath',
      include_subject=False,
  )
  fuzz_helpers.set_attrs(
      stage.GetPrimAtPath(fuzz_helpers.RENDER_SETTINGS_PATH),
      {'mitsuba:use_kernel_freezing': True},
  )
  fog_prim = fuzz_helpers.add_box_mesh(
      stage,
      '/World/FogCube',
      half_extents=(0.8, 0.8, 0.7),
      center=(0.0, -0.2, 0.2),
  ).GetPrim()
  fuzz_helpers.set_attrs(
      fog_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(1.0, 0.8, 0.5),
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.2, 0.9, 0.8),
          'mitsuba:shape:interior:scale': 0.25,
      },
  )
  camera_prim = stage.GetPrimAtPath('/World/Camera')
  fuzz_helpers.set_attrs(
      camera_prim,
      {
          'mitsuba:sensor:type': 'perspective',
          'mitsuba:sensor:fov': 48.0,
          'mitsuba:sensor:near_clip': 0.1,
      },
  )

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_frozen_scalar_cpp')
  harness.verify('initial_thin_fog', atol=0.07)

  fuzz_helpers.set_attrs(fog_prim, {'mitsuba:shape:interior:scale': 6.0})
  harness.verify('medium_scale_025_to_60', atol=0.08)

  fuzz_helpers.set_attrs(camera_prim, {'mitsuba:sensor:near_clip': 4.8})
  harness.verify('camera_near_clip_slices_fog', atol=0.06)


def test_rgba_depth_aov_invalidation_and_progressive_reset() -> None:
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  UsdGeom.Xform.Define(stage, '/World')
  settings = test_helpers.create_render_settings(
      stage, resolution=(40, 40), spp=64, color_data_type='color4f'
  )
  settings_prim = settings.GetPrim()
  fuzz_helpers.set_attrs(
      settings_prim,
      {
          'mitsuba:seed': 0,
          'mitsuba:integrator:type': 'path',
          'mitsuba:integrator:max_depth': 4,
      },
  )
  depth_var = UsdRender.Var.Define(stage, '/Render/Vars/depth')
  depth_var.CreateDataTypeAttr('float')
  depth_var.CreateSourceNameAttr('depth')
  UsdRender.Product.Get(stage, '/Render/Product').GetOrderedVarsRel().AddTarget(
      depth_var.GetPath()
  )

  camera = UsdGeom.Camera.Define(stage, '/World/Camera')
  camera.CreateFocalLengthAttr(35.0)
  camera.CreateHorizontalApertureAttr(36.0)
  camera.CreateVerticalApertureAttr(36.0)
  camera.AddTranslateOp().Set(Gf.Vec3d(0.0, 0.0, 4.0))

  sphere = UsdGeom.Sphere.Define(stage, '/World/Sphere')
  sphere.CreateRadiusAttr(0.85)
  sphere_move = sphere.AddTranslateOp()
  sphere_move.Set(Gf.Vec3d(0.0, 0.0, 0.0))
  sphere_prim = sphere.GetPrim()
  fuzz_helpers.set_attrs(
      sphere_prim,
      {
          'mitsuba:shape:bsdf:type': 'diffuse',
          'mitsuba:shape:bsdf:reflectance': Gf.Vec3f(0.2, 0.85, 0.4),
      },
  )
  sun = UsdLux.DistantLight.Define(stage, '/World/Sun')
  sun.CreateIntensityAttr(2.5)
  sun.CreateNormalizeAttr(True)
  sun.AddRotateXYZOp().Set(Gf.Vec3f(-30.0, 30.0, 0.0))

  harness = fuzz_helpers.LiveUpdateHarness(stage, 'fuzz_aov_rgba')
  image_initial, _ = harness.verify('initial_rgba_depth', atol=0.05)
  assert image_initial.shape == (40, 40, 4)
  assert float(image_initial[20, 20, 3]) > 0.99
  assert float(image_initial[0, 0, 3]) < 0.01
  depth_initial = np.squeeze(
      np.array(harness.engine.render()['depth'], copy=True)
  )
  assert 2.05 < float(depth_initial[20, 20]) < 2.30

  sphere_move.Set(Gf.Vec3d(0.0, 0.0, 1.5))
  fuzz_helpers.set_attrs(
      sphere_prim,
      {
          'mitsuba:shape:bsdf:reflectance': None,
          'mitsuba:shape:bsdf:type': 'mask',
          'mitsuba:shape:bsdf:opacity': 0.35,
          'mitsuba:shape:bsdf:bsdf:type': 'diffuse',
          'mitsuba:shape:bsdf:bsdf:reflectance': Gf.Vec3f(0.95, 0.25, 0.5),
      },
  )
  image_masked, _ = harness.verify('moved_with_mask_opacity', atol=0.06)
  assert 0.3 < float(image_masked[20, 20, 3]) < 0.85
  depth_masked = np.squeeze(
      np.array(harness.engine.render()['depth'], copy=True)
  )
  assert float(depth_masked[20, 20]) < float(depth_initial[20, 20]) - 0.5

  fuzz_helpers.clear_attrs(sphere_prim, 'mitsuba:shape:bsdf:')
  fuzz_helpers.set_attrs(settings_prim, {'mitsuba:integrator:type': 'volpath'})
  fuzz_helpers.set_attrs(
      sphere_prim,
      {
          'mitsuba:shape:interior:type': 'homogeneous',
          'mitsuba:shape:interior:sigma_t': Gf.Vec3f(0.9, 0.6, 0.3),
          'mitsuba:shape:interior:scale': 3.5,
          'mitsuba:shape:interior:albedo': Gf.Vec3f(0.95, 0.8, 0.2),
      },
  )
  harness.verify('volpath_with_active_depth_aov', atol=0.07)

  # Verify progressive accumulation resets cleanly on in-place plugin edits.
  prog_stage = fuzz_helpers.create_cornell_stage(
      resolution=(32, 32), spp=32, integrator_type='direct'
  )
  subject = prog_stage.GetPrimAtPath('/World/Subject')
  fuzz_helpers.set_attrs(
      subject,
      {
          'mitsuba:shape:bsdf:type': 'diffuse',
          'mitsuba:shape:bsdf:reflectance': Gf.Vec3f(0.95, 0.1, 0.1),
      },
  )
  interactive_overrides = {
      'enableInteractive': True,
      'mitsuba:interactive_samples_per_pass': 8,
  }
  prog_engine = usd_render.RenderEngine(prog_stage)
  prog_engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      overrides=interactive_overrides,
  )
  image_red = np.array(prog_engine.render()['color'][..., :3], copy=True)

  fuzz_helpers.set_attrs(
      subject, {'mitsuba:shape:bsdf:reflectance': Gf.Vec3f(0.05, 0.95, 0.1)}
  )
  UsdLux.SphereLight.Get(prog_stage, '/World/KeyLight').GetIntensityAttr().Set(
      26.0
  )
  image_green = np.array(prog_engine.render()['color'][..., :3], copy=True)

  ref_engine = usd_render.RenderEngine(prog_stage)
  ref_engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      overrides=interactive_overrides,
  )
  image_green_ref = np.array(ref_engine.render()['color'][..., :3], copy=True)
  assert float(np.max(np.abs(image_green - image_red))) > 0.2
  np.testing.assert_allclose(image_green, image_green_ref, atol=1e-4, rtol=1e-4)
