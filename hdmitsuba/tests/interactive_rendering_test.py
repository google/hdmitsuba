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

"""Tests for interactive progressive rendering in hdMitsuba."""

from __future__ import annotations

import threading
from typing import Any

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
import usd_render


def _create_stage() -> Usd.Stage:
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.y)
  mesh = UsdGeom.Mesh.Define(stage, '/World/Quad')
  mesh.CreatePointsAttr([
      Gf.Vec3f(-1, -1, 0),
      Gf.Vec3f(1, -1, 0),
      Gf.Vec3f(1, 1, 0),
      Gf.Vec3f(-1, 1, 0),
  ])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
  camera = UsdGeom.Camera.Define(stage, '/World/Camera')
  camera.AddTranslateOp().Set(Gf.Vec3d(0, 0, 5))
  camera.GetPrim().CreateAttribute(
      'mitsuba:sensor:film:pixel_filter:type', Sdf.ValueTypeNames.String
  ).Set('box')
  light = UsdLux.DomeLight.Define(stage, '/World/Light')
  light.CreateIntensityAttr(1.0)
  settings = UsdRender.Settings.Define(stage, '/Render/PrimarySettings')
  settings.GetPrim().CreateAttribute(
      'mitsuba:variant', Sdf.ValueTypeNames.String
  ).Set(mi.variant())
  return stage


@pytest.mark.parametrize('use_kernel_freezing', [False, True])
def test_progressive_rendering_accumulates(use_kernel_freezing: bool):
  stage = _create_stage()
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )

  first = engine.render()['color'].astype(np.float64)
  second = engine.render()['color'].astype(np.float64)
  early_delta = np.mean(np.abs(second - first))

  for _ in range(64):
    engine.render()
  late_a = engine.render()['color'].astype(np.float64)
  late_b = engine.render()['color'].astype(np.float64)
  late_delta = np.mean(np.abs(late_b - late_a))

  assert early_delta > 0.0
  assert late_delta < early_delta


@pytest.mark.parametrize('use_kernel_freezing', [False, True])
def test_interactive_samples_per_pass_updates_dynamically(
    use_kernel_freezing: bool,
):
  stage = _create_stage()
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:sampler:sample_count': 8,
          'mitsuba:interactive_samples_per_pass': 1,
          'mitsuba:interactive_downsample': 1,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )
  pass_1 = engine.render()['color']
  assert engine.get_render_stats()['numCompletedSamples'] == 1
  assert not engine.is_converged()

  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:sampler:sample_count': 8,
          'mitsuba:interactive_samples_per_pass': 4,
          'mitsuba:interactive_downsample': 1,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )
  pass_2 = engine.render()['color']
  assert engine.get_render_stats()['numCompletedSamples'] == 5
  assert not engine.is_converged()

  pass_3 = engine.render()['color']
  stats = engine.get_render_stats()
  assert stats['numCompletedSamples'] == 8
  assert stats['totalSamples'] == 8
  assert engine.is_converged()

  # Column 0 lies outside the [-1, 1] quad and only sees the unit dome light.
  for pass_image in (pass_1, pass_2, pass_3):
    np.testing.assert_allclose(pass_image[:, 0], 1.0, rtol=1e-5, atol=1e-5)

  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:sampler:sample_count': 12,
          'mitsuba:interactive_samples_per_pass': 4,
          'mitsuba:interactive_downsample': 1,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )
  engine.render()
  assert engine.get_render_stats()['numCompletedSamples'] == 4
  assert not engine.is_converged()


@pytest.mark.parametrize('use_kernel_freezing', [False, True])
def test_interactive_matches_non_interactive_odd_sample_count(
    use_kernel_freezing: bool,
):
  stage = _create_stage()
  batch_engine = usd_render.RenderEngine(stage)
  batch_engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': False,
          'mitsuba:sampler:sample_count': 7,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )
  batch_color = batch_engine.render()['color'].astype(np.float64)
  assert batch_engine.is_converged()

  interactive_engine = usd_render.RenderEngine(stage)
  interactive_engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:sampler:sample_count': 7,
          'mitsuba:interactive_samples_per_pass': 2,
          'mitsuba:interactive_downsample': 1,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )

  expected_completed = [2, 4, 6, 7]
  interactive_color = None
  for expected in expected_completed:
    interactive_color = interactive_engine.render()['color'].astype(np.float64)
    assert (
        interactive_engine.get_render_stats()['numCompletedSamples'] == expected
    )
    assert interactive_engine.is_converged() == (expected == 7)

  assert interactive_color is not None
  assert interactive_engine.get_render_stats()['totalSamples'] == 7
  # Unoccluded dome-light pixels have zero Monte Carlo variance and verify exact
  # sample weighting across the (2, 2, 2, 1) passes (sum of weights = 7).
  dome_mask = batch_color[:, :, 0] == 1.0
  np.testing.assert_allclose(
      interactive_color[dome_mask], batch_color[dome_mask], rtol=1e-5, atol=1e-5
  )
  # Across the full frame (including diffuse Monte Carlo shading with different
  # per-pass TEA seeds), the 7-sample interactive mean matches the 7-sample
  # batch mean.
  np.testing.assert_allclose(
      np.mean(interactive_color, axis=(0, 1)),
      np.mean(batch_color, axis=(0, 1)),
      rtol=1e-2,
      atol=1e-2,
  )


def test_interactive_textures_match_split_batch() -> None:
  # Textures must be filtered for all samples instead of those of a single pass,
  # also after changing the sample count.
  stage = test_helpers.open_test_stage('materials/mitsuba_bitmap.usda')
  UsdShade.Shader.Get(
      stage, '/root/_materials/ground/myshader/base_color'
  ).CreateInput('filter_type', Sdf.ValueTypeNames.String).Set('trilinear')
  stage.GetPrimAtPath('/root/Camera/Camera').CreateAttribute(
      'mitsuba:sensor:film:rfilter:type', Sdf.ValueTypeNames.String
  ).Set('box')
  test_helpers.create_aov_render_settings(stage, ('albedo',))

  def render(interactive: bool) -> np.ndarray:
    engine = usd_render.RenderEngine(stage)
    for sample_count in (1, 16):
      engine.configure(
          hydra_delegate_id='HdMitsubaRendererPlugin',
          overrides={
              'enableInteractive': interactive,
              'mitsuba:interactive_downsample': 1,
              'mitsuba:batch_samples_per_pass': 1,
              'mitsuba:sampler:sample_count': sample_count,
          },
      )
      albedo = engine.render()['albedo']
    while not engine.is_converged():
      albedo = engine.render()['albedo']
    return albedo

  np.testing.assert_allclose(render(True), render(False), rtol=1e-4, atol=1e-4)


@pytest.mark.parametrize('use_kernel_freezing', [False, True])
def test_seed_change_resets_progressive_rendering(use_kernel_freezing: bool):
  stage = _create_stage()
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:sampler:sample_count': 4,
          'mitsuba:interactive_samples_per_pass': 2,
          'mitsuba:interactive_downsample': 1,
          'mitsuba:seed': 0,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )
  pass_0_seed_0 = engine.render()['color'].astype(np.float64)
  assert engine.get_render_stats()['numCompletedSamples'] == 2
  converged_seed_0 = engine.render()['color'].astype(np.float64)
  assert engine.get_render_stats()['numCompletedSamples'] == 4
  assert engine.is_converged()

  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      render_settings_path='/Render/PrimarySettings',
      width=64,
      overrides={
          'enableInteractive': True,
          'mitsuba:sampler:sample_count': 4,
          'mitsuba:interactive_samples_per_pass': 2,
          'mitsuba:interactive_downsample': 1,
          'mitsuba:seed': 2,
          'mitsuba:use_kernel_freezing': use_kernel_freezing,
      },
  )
  pass_0_seed_2 = engine.render()['color'].astype(np.float64)
  assert engine.get_render_stats()['numCompletedSamples'] == 2
  assert not engine.is_converged()
  converged_seed_2 = engine.render()['color'].astype(np.float64)
  assert engine.is_converged()
  assert not np.allclose(pass_0_seed_0, pass_0_seed_2, atol=1e-5)
  pass_1_seed_0 = 2.0 * converged_seed_0 - pass_0_seed_0
  assert not np.allclose(pass_1_seed_0, pass_0_seed_2, atol=1e-5)
  assert not np.allclose(converged_seed_0, converged_seed_2, atol=1e-5)


@pytest.mark.parametrize(
    'variant', ['llvm_ad_rgb', 'cuda_ad_rgb', 'metal_ad_rgb']
)
def test_interactive_denoise_preserves_raw_accumulation(variant: str):
  try:
    mi.set_variant(variant)
  except ImportError as error:
    pytest.skip(f'Variant {variant} is not available: {error}')

  stage = _create_stage()

  def configure(
      engine: usd_render.RenderEngine,
      denoise: bool,
      sample_count: int = 2,
      downsample: int = 1,
      interactive: bool = True,
  ) -> None:
    engine.configure(
        hydra_delegate_id='HdMitsubaRendererPlugin',
        render_settings_path='/Render/PrimarySettings',
        width=64,
        overrides={
            'mitsuba:variant': variant,
            'enableInteractive': interactive,
            'mitsuba:sampler:sample_count': sample_count,
            'mitsuba:interactive_downsample': downsample,
            'mitsuba:denoise': denoise,
        },
    )

  reference_engine = usd_render.RenderEngine(stage)
  configure(reference_engine, denoise=False)
  denoised_engine = usd_render.RenderEngine(stage)
  configure(denoised_engine, denoise=True)
  for _ in range(2):
    reference = reference_engine.render()['color']
    error_mark = Tf.Error.Mark()
    denoised = denoised_engine.render()['color']
    if any(
        'HDMITSUBA_ENABLE_OIDN' in error.commentary
        for error in error_mark.GetErrors()
    ):
      error_mark.Clear()
      pytest.skip('OpenImageDenoise is not enabled in this build')
    # Every displayed pass is denoised.
    assert not np.allclose(denoised[..., :3], reference[..., :3])
  assert denoised_engine.is_converged()

  # Toggling denoising after convergence must immediately mark the pass
  # unconverged and switch between raw and denoised accumulation without
  # rendering additional samples.
  configure(denoised_engine, denoise=False)
  assert not denoised_engine.is_converged()
  np.testing.assert_array_equal(denoised_engine.render()['color'], reference)
  assert denoised_engine.is_converged()
  configure(denoised_engine, denoise=True)
  assert not denoised_engine.is_converged()
  np.testing.assert_array_equal(denoised_engine.render()['color'], denoised)
  assert denoised_engine.is_converged()
  assert denoised_engine.get_render_stats()['numCompletedSamples'] == 2

  # Toggling denoising with zero target samples (empty accumulator) must still
  # converge cleanly after render().
  configure(denoised_engine, denoise=False, sample_count=0)
  assert not denoised_engine.is_converged()
  denoised_engine.render()
  assert denoised_engine.is_converged()

  # Coarse-to-fine denoising (exercises 2-slot cache across coarse/full).
  configure(reference_engine, denoise=False, sample_count=1, downsample=2)
  configure(denoised_engine, denoise=True, sample_count=1, downsample=2)
  raw_c, den_c = (
      reference_engine.render()['color'],
      denoised_engine.render()['color'],
  )
  assert denoised_engine.get_render_stats()['numCompletedSamples'] == 0
  np.testing.assert_array_equal(den_c[:, 0::2], den_c[:, 1::2])
  assert not np.allclose(den_c[..., :3], raw_c[..., :3])
  assert not np.allclose(
      denoised_engine.render()['color'][..., :3],
      reference_engine.render()['color'][..., :3],
  )
  assert denoised_engine.is_converged()

  fresh_batch = usd_render.RenderEngine(stage)
  configure(denoised_engine, denoise=True, sample_count=1, interactive=False)
  configure(fresh_batch, denoise=True, sample_count=1, interactive=False)
  np.testing.assert_allclose(
      denoised_engine.render()['color'],
      fresh_batch.render()['color'],
      rtol=1e-4,
      atol=1e-4,
  )


def test_purpose_change_resets_progressive_rendering():
  stage = _create_stage()
  UsdGeom.Imageable.Get(stage, '/World/Quad').CreatePurposeAttr(
      UsdGeom.Tokens.proxy
  )
  engine = usd_render.RenderEngine(stage)
  overrides = {
      'enableInteractive': True,
      'mitsuba:sampler:sample_count': 4,
      'mitsuba:interactive_samples_per_pass': 2,
      'mitsuba:interactive_downsample': 1,
      'mitsuba:use_kernel_freezing': True,
  }

  def configure(purposes: list[str]) -> None:
    engine.configure(
        hydra_delegate_id='HdMitsubaRendererPlugin',
        render_settings_path='/Render/PrimarySettings',
        width=64,
        overrides=overrides,
        purposes=purposes,
    )

  configure(['default', 'proxy'])
  engine.render()
  img = engine.render()['color']
  assert engine.is_converged()
  assert img[img.shape[0] // 2, img.shape[1] // 2].mean() < 0.7

  # Disabling proxy after convergence must reset accumulation and clear the
  # quad so the white dome light shows through.
  configure(['default'])
  img = engine.render()['color']
  assert engine.get_render_stats()['numCompletedSamples'] == 2
  assert not engine.is_converged()
  assert img[img.shape[0] // 2, img.shape[1] // 2].mean() > 0.9

  # Finish converging, then remove the already-excluded quad: progressive
  # accumulation must stay intact.
  engine.render()
  assert engine.is_converged()
  stage.RemovePrim('/World/Quad')
  engine.render()
  assert engine.is_converged()
  assert engine.get_render_stats()['numCompletedSamples'] == 4


def test_concurrent_render_engines():
  """Two RenderEngines rendering/editing concurrently on separate threads."""

  def make_scene(red: float, gb: float):
    stage = _create_stage()
    mat = UsdShade.Material.Define(stage, '/World/Mat')
    shader = UsdShade.Shader.Define(stage, '/World/Mat/Diffuse')
    shader.CreateIdAttr('mitsuba_diffuse')
    refl = shader.CreateInput('reflectance', Sdf.ValueTypeNames.Color3f)
    refl.Set(Gf.Vec3f(red, gb, gb))
    mat.CreateSurfaceOutput('mitsuba').ConnectToSource(
        shader.ConnectableAPI(), 'surface'
    )
    UsdShade.MaterialBindingAPI.Apply(stage.GetPrimAtPath('/World/Quad')).Bind(
        mat
    )
    engine = usd_render.RenderEngine(stage)
    engine.configure(
        hydra_delegate_id='HdMitsubaRendererPlugin',
        render_settings_path='/Render/PrimarySettings',
        width=64,
        overrides={
            'enableInteractive': True,
            'mitsuba:sampler:sample_count': 4,
            'mitsuba:interactive_samples_per_pass': 1,
            'mitsuba:use_kernel_freezing': True,
        },
    )
    return stage, engine, refl

  def center_mean(img: np.ndarray) -> np.ndarray:
    cy, cx = img.shape[0] // 2, img.shape[1] // 2
    return img[cy - 4 : cy + 4, cx - 4 : cx + 4].mean(axis=(0, 1))

  vp_stage, vp_engine, vp_refl = make_scene(0.8, 0.3)
  vp_engine.render()
  errors: list[BaseException] = []

  def viewport_worker():
    try:
      for i in range(8):
        red = 0.2 + 0.08 * i
        vp_refl.Set(Gf.Vec3f(red, 0.3, 0.3))
        out = vp_engine.render()['color']
        for _ in range(2):
          out = vp_engine.render()['color']
        np.testing.assert_allclose(center_mean(out), [red, 0.3, 0.3], atol=0.04)
    except BaseException as exc:  # pylint: disable=broad-except
      errors.append(exc)

  def preview_worker():
    try:
      for _ in range(6):
        _, preview_engine, _ = make_scene(0.5, 0.2)
        out = preview_engine.render()['color']
        for _ in range(2):
          out = preview_engine.render()['color']
        np.testing.assert_allclose(center_mean(out), [0.5, 0.2, 0.2], atol=0.04)
        del preview_engine
    except BaseException as exc:  # pylint: disable=broad-except
      errors.append(exc)

  threads = [
      threading.Thread(target=viewport_worker),
      threading.Thread(target=preview_worker),
  ]
  for t in threads:
    t.start()
  for t in threads:
    t.join()
  assert vp_stage is not None
  assert not errors, errors


@pytest.mark.parametrize(
    'variant', ['llvm_ad_rgb', 'cuda_ad_rgb', 'metal_ad_rgb']
)
def test_interactive_coarse_to_fine(variant: str):
  try:
    mi.set_variant(variant)
  except ImportError as error:
    pytest.skip(f'Variant {variant} is not available: {error}')

  def make_stage(res: tuple[int, int]) -> Usd.Stage:
    s = _create_stage()
    UsdGeom.Mesh.Get(s, '/World/Quad').AddRotateZOp().Set(17.0)
    s.GetPrimAtPath('/Render/PrimarySettings').CreateAttribute(
        UsdRender.Tokens.resolution, Sdf.ValueTypeNames.Int2
    ).Set(Gf.Vec2i(*res))
    return s

  stage = make_stage((64, 48))
  base: dict[str, Any] = {
      'mitsuba:variant': variant,
      'enableInteractive': True,
      'mitsuba:sampler:sample_count': 4,
      'mitsuba:interactive_samples_per_pass': 2,
      'mitsuba:seed': 7,
  }

  def cfg(s: Usd.Stage = stage, **extra: Any) -> usd_render.RenderEngine:
    eng = usd_render.RenderEngine(s)
    eng.configure(
        hydra_delegate_id='HdMitsubaRendererPlugin',
        render_settings_path='/Render/PrimarySettings',
        overrides={**base, **extra},
    )
    return eng

  # Default interactive_downsample=2 renders a 1/2-res coarse pass first.
  engine = cfg()
  coarse = engine.render()['color']
  assert engine.get_render_stats()['numCompletedSamples'] == 0
  np.testing.assert_array_equal(coarse[0::2, 0::2], coarse[0::2, 1::2])
  np.testing.assert_array_equal(coarse[0::2, 0::2], coarse[1::2, 0::2])
  half_ref = cfg(
      make_stage((32, 24)),
      **{
          'mitsuba:sampler:sample_count': 1,
          'mitsuba:interactive_downsample': 1,
      },
  ).render()['color']
  np.testing.assert_allclose(coarse[0::2, 0::2], half_ref, atol=1e-5)

  # Panning stays coarse; stopping converges identically to downsample=1.
  UsdGeom.Camera.Get(stage, '/World/Camera').GetOrderedXformOps()[0].Set(
      Gf.Vec3d(0.5, 0.0, 5.0)
  )
  panned = engine.render()['color']
  assert engine.get_render_stats()['numCompletedSamples'] == 0
  np.testing.assert_array_equal(panned[0::2, 0::2], panned[0::2, 1::2])
  assert not np.allclose(panned, coarse, atol=1e-3)

  full_1 = engine.render()['color']
  assert engine.get_render_stats()['numCompletedSamples'] == 2
  assert not np.allclose(full_1[0::2, 0::2], full_1[0::2, 1::2])
  converged = engine.render()['color']
  assert engine.is_converged()
  ref = cfg(**{'mitsuba:interactive_downsample': 1})
  ref.render()
  np.testing.assert_allclose(
      converged, ref.render()['color'], rtol=1e-5, atol=1e-5
  )

  if variant == 'llvm_ad_rgb':
    # Cropped coarse preview upscales within crop and zeroes exterior.
    rs = UsdRender.Settings.Get(stage, '/Render/PrimarySettings')
    rs.CreateDataWindowNDCAttr().Set((0.25, 0.25, 0.75, 0.75))
    crop_eng = cfg(**{'mitsuba:sampler:sample_count': 2})
    crop_c = crop_eng.render()['color']
    np.testing.assert_array_equal(
        crop_c[12:36:2, 16:48:2], crop_c[12:36:2, 17:48:2]
    )
    np.testing.assert_array_equal(crop_c[:12, :, :3], 0.0)
    np.testing.assert_allclose(
        crop_eng.render()['color'],
        cfg(**{
            'mitsuba:sampler:sample_count': 2,
            'mitsuba:interactive_downsample': 1,
        }).render()['color'],
        rtol=1e-5,
        atol=1e-5,
    )
