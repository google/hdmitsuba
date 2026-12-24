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

"""Tests for Dr.Jit kernel freezing in hdMitsuba."""

from __future__ import annotations

from collections.abc import Callable

import drjit as dr
import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdRender
import pytest

from hdmitsuba.tests import test_helpers
import usd_render


def _define_light(stage: Usd.Stage, path: str = '/light') -> None:
  light = UsdLux.DomeLight.Define(stage, path)
  light.CreateIntensityAttr(1.3)
  light.CreateColorAttr((1.0, 1.0, 1.0))


def _setup_stage(stage: Usd.Stage, freeze_enabled: bool) -> None:
  geometry = UsdGeom.Mesh.Define(stage, '/mesh')
  points = [(-1, 0, -1), (1, 0, -1), (1, 0, 1), (-1, 0, 1)]
  face_vertex_counts = [4]
  face_vertex_indices = [3, 2, 1, 0]
  geometry.GetPointsAttr().Set(points)
  geometry.GetFaceVertexCountsAttr().Set(face_vertex_counts)
  geometry.GetFaceVertexIndicesAttr().Set(face_vertex_indices)
  camera = UsdGeom.Camera.Define(stage, '/camera')
  camera.AddTranslateOp().Set((0, 2, 5))  # Look down at the plane
  camera.AddRotateXOp().Set(-20)
  _define_light(stage)
  render_settings = UsdRender.Settings.Define(stage, '/Render/PrimarySettings')
  render_settings.GetPrim().CreateAttribute(
      'mitsuba:use_kernel_freezing', Sdf.ValueTypeNames.Bool
  ).Set(freeze_enabled)


def _create_engine(
    freeze_enabled: bool, overrides: dict | None = None
) -> tuple[Usd.Stage, usd_render.RenderEngine]:
  stage = Usd.Stage.CreateInMemory()
  _setup_stage(stage, freeze_enabled=freeze_enabled)
  test_helpers.create_render_settings(stage)
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      camera_path='/camera',
      width=256,
      overrides=overrides,
  )
  return stage, engine


def _render_outputs(
    engine: usd_render.RenderEngine, expect_replay: bool
) -> dict[str, np.ndarray]:
  if not expect_replay:
    return engine.render()
  with dr.kernel_history() as kh:
    outputs = engine.render()
  modes = {entry.recording_mode for entry in kh}
  assert dr.KernelRecordingMode.Replayed in modes
  assert dr.KernelRecordingMode.Recorded not in modes
  return outputs


def _check_frozen_sequence(
    render_sequence: Callable[[bool], list[np.ndarray]],
) -> None:
  # Render sequentially: a live second engine would invalidate the recording.
  frozen_frames = render_sequence(True)
  ref_frames = render_sequence(False)
  for prev, curr in zip(frozen_frames, frozen_frames[1:]):
    assert not np.allclose(prev, curr, atol=1e-3)
  for frozen, ref in zip(frozen_frames, ref_frames):
    np.testing.assert_allclose(frozen, ref, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize(
    'overrides',
    [
        pytest.param(None, id='batch'),
        pytest.param(
            {'mitsuba:sampler:sample_count': 4, 'enableInteractive': True},
            id='interactive',
        ),
    ],
)
def test_kernel_freezing_camera_motion(overrides: dict | None) -> None:
  def run_sequence(freeze_enabled: bool) -> list[np.ndarray]:
    stage, engine = _create_engine(
        freeze_enabled=freeze_enabled, overrides=overrides
    )
    translate_op = UsdGeom.Xformable(
        UsdGeom.Camera.Get(stage, '/camera')
    ).GetOrderedXformOps()[0]
    frames = [engine.render()['color']]
    for x_offset in (0.5, 1.0):
      translate_op.Set((x_offset, 2.0, 5.0))
      frames.append(engine.render()['color'])
    return frames

  _check_frozen_sequence(run_sequence)


def test_kernel_freezing_structural_change_invalidation():
  # Verify that structural changes correctly invalidate the frozen cache.
  stage, engine = _create_engine(freeze_enabled=True)
  img_before = engine.render()['color']
  # Dynamically add a new geometry
  new_mesh = UsdGeom.Mesh.Define(stage, '/new_mesh')
  new_mesh.GetPointsAttr().Set(
      [(-0.5, 1, 1), (0.5, 1, 1), (0.5, 1, 2), (-0.5, 1, 2)]
  )
  new_mesh.GetFaceVertexCountsAttr().Set([4])
  new_mesh.GetFaceVertexIndicesAttr().Set([3, 2, 1, 0])
  # Verify that the new geometry is visible and the cache was invalidated
  assert not np.allclose(img_before, engine.render()['color'], atol=1e-2)


def test_kernel_freezing_dynamic_toggle():
  # Verify that dynamically toggling freezing ON/OFF/ON mid-render works perfectly.
  stage, engine = _create_engine(freeze_enabled=True)
  engine.render()
  img_frozen = engine.render()['color']
  # Dynamically turn freezing OFF via settings prim!
  settings_prim = stage.GetPrimAtPath('/Render/PrimarySettings')
  settings_prim.GetAttribute('mitsuba:use_kernel_freezing').Set(False)
  img_disabled = engine.render()['color']
  np.testing.assert_allclose(img_frozen, img_disabled, atol=1e-4, rtol=1e-4)
  # Dynamically turn freezing ON again!
  settings_prim.GetAttribute('mitsuba:use_kernel_freezing').Set(True)
  np.testing.assert_allclose(
      img_disabled, engine.render()['color'], atol=1e-4, rtol=1e-4
  )


def _render_instancing_frames(freeze_enabled: bool) -> list[np.ndarray]:
  stage, engine = _create_engine(freeze_enabled=freeze_enabled)
  instancer = UsdGeom.PointInstancer.Define(stage, '/instancer')
  instancer.CreatePrototypesRel().SetTargets(['/mesh'])
  proto_indices = instancer.CreateProtoIndicesAttr([0, 0])
  positions = instancer.CreatePositionsAttr([(-1.5, 0.5, 0), (1.5, 0.5, 0)])
  camera = UsdGeom.Xformable(
      stage.GetPrimAtPath('/camera')
  ).GetOrderedXformOps()[0]
  points = UsdGeom.Mesh.Get(stage, '/mesh').GetPointsAttr()

  frames = [_render_outputs(engine, False)['color']]  # Warm-up.
  camera.Set((0.5, 2.0, 5.0))
  frames.append(_render_outputs(engine, False)['color'])  # Records the kernel.
  camera.Set((1.0, 2.0, 5.0))
  frames.append(_render_outputs(engine, freeze_enabled)['color'])
  positions.Set([(-1.2, 0.8, 0.3), (1.5, 0.5, -0.2)])
  frames.append(_render_outputs(engine, freeze_enabled)['color'])
  points.Set([p * 1.4 for p in points.Get()])
  frames.append(_render_outputs(engine, freeze_enabled)['color'])
  # Changing the instance count is structural and must invalidate the kernel.
  proto_indices.Set([0, 0, 0])
  positions.Set([(-1.2, 0.8, 0.3), (1.5, 0.5, -0.2), (0.0, 1.0, 1.5)])
  frames.append(_render_outputs(engine, False)['color'])
  return frames


def test_kernel_freezing_instancing():
  """Tests frozen kernel replay and invalidation with a PointInstancer."""
  _check_frozen_sequence(_render_instancing_frames)


@pytest.mark.parametrize('kind', ['dome', 'point', 'rect', 'distant'])
def test_kernel_freezing_light_emission_updates(kind: str) -> None:
  """Tests that in-place light emission updates replay without re-recording."""
  stage, engine = _create_engine(freeze_enabled=True)
  if kind == 'dome':
    intensity = UsdLux.DomeLight.Get(stage, '/light').GetIntensityAttr()
  else:
    stage.RemovePrim('/light')
    light = {
        'point': UsdLux.SphereLight,
        'rect': UsdLux.RectLight,
        'distant': UsdLux.DistantLight,
    }[kind].Define(stage, '/test_light')
    light.AddTranslateOp().Set((0, 2, 0))
    light.AddRotateXOp().Set(-90)
    if kind == 'point':
      light.CreateTreatAsPointAttr(True)
    intensity = light.CreateIntensityAttr(2.0)
  engine.render()  # Warm-up.
  intensity.Set(2.0 * intensity.Get())
  assert np.max(engine.render()['color'][..., :3]) > 0.0  # Records the kernel.
  intensity.Set(0.0)
  img = _render_outputs(engine, expect_replay=True)['color'][..., :3]
  assert np.max(img) == 0.0


def _render_area_light_frames(
    kind: str, freeze_enabled: bool
) -> list[np.ndarray]:
  stage, engine = _create_engine(freeze_enabled=freeze_enabled)
  stage.RemovePrim('/light')
  if kind == 'rect':
    light = UsdLux.RectLight.Define(stage, '/test_light')
    width = light.CreateWidthAttr(1.0)
    height = light.CreateHeightAttr(1.0)
    resize = lambda: (width.Set(2.0), height.Set(1.5))
  elif kind == 'disk':
    light = UsdLux.DiskLight.Define(stage, '/test_light')
    radius = light.CreateRadiusAttr(0.5)
    resize = lambda: radius.Set(1.0)
  elif kind == 'sphere':
    light = UsdLux.SphereLight.Define(stage, '/test_light')
    radius = light.CreateRadiusAttr(0.5)
    resize = lambda: radius.Set(0.8)
  else:
    light = UsdLux.CylinderLight.Define(stage, '/test_light')
    radius = light.CreateRadiusAttr(0.3)
    length = light.CreateLengthAttr(1.0)
    resize = lambda: (radius.Set(0.6), length.Set(2.0))

  translate = light.AddTranslateOp()
  translate.Set((0.0, 2.0, 0.0))
  light.AddRotateXOp().Set(-90)
  light.CreateIntensityAttr(4.0)

  frames = [_render_outputs(engine, False)['color']]  # Warm-up.
  translate.Set((-0.8, 2.0, 0.3))
  frames.append(_render_outputs(engine, False)['color'])  # Records the kernel.
  translate.Set((0.8, 1.5, -0.3))
  frames.append(_render_outputs(engine, freeze_enabled)['color'])
  resize()
  frames.append(_render_outputs(engine, freeze_enabled)['color'])
  return frames


@pytest.mark.parametrize('kind', ['rect', 'disk', 'sphere', 'cylinder'])
def test_kernel_freezing_area_light_updates(kind: str) -> None:
  """Tests that area light moves and resizes replay without re-recording."""
  _check_frozen_sequence(lambda freeze: _render_area_light_frames(kind, freeze))


def test_kernel_freezing_emitter_tree_reorder() -> None:
  """Tests frozen rendering when moving a light permutes emitter-tree codes."""

  def run_sequence(freeze_enabled: bool) -> list[np.ndarray]:
    stage, engine = _create_engine(
        freeze_enabled=freeze_enabled,
        overrides={'mitsuba:sampler:sample_count': 32},
    )
    stage.RemovePrim('/light')
    for i, x in enumerate((-2.5, 0.0, 2.5)):
      light = UsdLux.RectLight.Define(stage, f'/rect_{i}')
      light.CreateWidthAttr(0.8)
      light.CreateHeightAttr(0.8)
      light.CreateIntensityAttr(4.0)
      light.AddTranslateOp().Set((x, 2.0, 0.0))
      light.AddRotateXOp().Set(-90)
    move_op = UsdLux.RectLight.Get(stage, '/rect_0').GetOrderedXformOps()[0]

    frames = [engine.render()['color']]  # Warm-up.
    recorded = dr.KernelRecordingMode.Recorded
    replayed = dr.KernelRecordingMode.Replayed
    # Record, replay same tree order, permute tree codes, replay cached order.
    for x, expected in (
        (-2.2, recorded),
        (-1.8, replayed),
        (6.0, recorded),
        (-2.0, replayed),
    ):
      move_op.Set((x, 2.0, 0.0))
      with dr.kernel_history() as kh:
        frames.append(engine.render()['color'])
      if freeze_enabled:
        modes = {entry.recording_mode for entry in kh}
        assert modes & {recorded, replayed} == {expected}
    return frames

  _check_frozen_sequence(run_sequence)


def test_kernel_freezing_progressive_pass_ramping() -> None:
  def run_sequence(freeze_enabled: bool) -> list[np.ndarray]:
    stage, engine = _create_engine(freeze_enabled=freeze_enabled)
    translate_op = UsdGeom.Camera.Get(stage, '/camera').GetOrderedXformOps()[0]

    def configure(step_spp: int) -> None:
      engine.configure(
          hydra_delegate_id='HdMitsubaRendererPlugin',
          camera_path='/camera',
          width=32,
          overrides={
              'mitsuba:sampler:sample_count': 8,
              'mitsuba:interactive_samples_per_pass': step_spp,
              'mitsuba:interactive_downsample': 1,
              'enableInteractive': True,
          },
      )

    # Warm up once so the initial literal camera transform does not record
    # throwaway entries before the pose loop.
    configure(1)
    engine.render()

    outputs = []
    for pose_index, x_offset in enumerate((0.5, 1.0)):
      translate_op.Set((x_offset, 2.0, 5.0))
      for step_spp, completed in ((1, 1), (1, 2), (2, 4), (4, 8)):
        configure(step_spp)
        outputs.append(
            _render_outputs(
                engine, expect_replay=freeze_enabled and pose_index == 1
            )['color']
        )
        assert engine.get_render_stats()['numCompletedSamples'] == completed
      assert engine.is_converged()
    return outputs

  frozen_outputs = run_sequence(True)
  ref_outputs = run_sequence(False)
  assert not np.allclose(frozen_outputs[3], frozen_outputs[7], atol=1e-3)
  np.testing.assert_allclose(frozen_outputs, ref_outputs, atol=1e-4, rtol=1e-4)


def test_kernel_freezing_dynamic_resolution_switching() -> None:
  def run_sequence(freeze_enabled: bool) -> list[dict[str, np.ndarray]]:
    stage, engine = _create_engine(freeze_enabled=freeze_enabled)
    # Attach a depth AOV to verify per-pass aov_integrator preservation across
    # dynamic resolution switches.
    test_helpers.create_aov_render_settings(stage, ('color', 'depth'))

    translate_op = UsdGeom.Camera.Get(stage, '/camera').GetOrderedXformOps()[0]
    outputs = []
    for step_index, width in enumerate((32, 16, 32, 24, 32, 16, 24)):
      translate_op.Set((0.15 * step_index, 2.0, 5.0))
      engine.configure(
          hydra_delegate_id='HdMitsubaRendererPlugin',
          camera_path='/camera',
          width=width,
          overrides={
              'mitsuba:sampler:sample_count': 4,
              'enableInteractive': True,
          },
      )
      frame = _render_outputs(
          engine, expect_replay=freeze_enabled and step_index >= 4
      )
      assert frame['color'].shape[1] == width
      assert frame['depth'].shape[1] == width
      outputs.append(frame)
    return outputs

  frozen_outputs = run_sequence(True)
  ref_outputs = run_sequence(False)
  for prev_index, curr_index in ((2, 4), (1, 5), (3, 6)):
    assert not np.allclose(
        frozen_outputs[prev_index]['color'],
        frozen_outputs[curr_index]['color'],
        atol=1e-3,
    )
  for frozen, reference in zip(frozen_outputs, ref_outputs):
    np.testing.assert_allclose(
        frozen['color'], reference['color'], atol=1e-4, rtol=1e-4
    )
    np.testing.assert_allclose(
        frozen['depth'], reference['depth'], atol=1e-4, rtol=1e-4
    )


def test_kernel_freezing_camera_fast_path() -> None:
  """Tests transform-only, param-only, and combined in-place camera updates."""

  def run_sequence(freeze_enabled: bool) -> list[np.ndarray]:
    stage, engine = _create_engine(freeze_enabled=freeze_enabled)
    camera = UsdGeom.Camera.Get(stage, '/camera')
    translate_op = UsdGeom.Xformable(camera).GetOrderedXformOps()[0]
    focal_length = camera.GetFocalLengthAttr()
    focal_length.Set(50.0)

    def render(
        expect_replay: bool = False,
        expect_no_scalar_jit: bool = False,
    ) -> np.ndarray:
      with dr.kernel_history() as kh:
        img = engine.render()['color']
      if freeze_enabled and expect_replay:
        modes = {entry.recording_mode for entry in kh}
        assert dr.KernelRecordingMode.Replayed in modes
        assert dr.KernelRecordingMode.Recorded not in modes
        # Non-animated camera updates must not trigger device->host matrix
        # readbacks (`m_to_world = m_to_world.value().update()`).
        assert not [
            e
            for e in kh
            if e.recording_mode == dr.KernelRecordingMode.Inactive
            and e.type == dr.KernelType.Memcpy
            and e.size == 4
        ]
        if expect_no_scalar_jit:
          assert not [
              e
              for e in kh
              if e.recording_mode == dr.KernelRecordingMode.Inactive
              and e.type == dr.KernelType.JIT
              and e.size == 1
          ]
      return img

    frames = [render()]  # Warm-up.
    translate_op.Set((0.5, 2.0, 5.0))
    frames.append(render())  # Records the frozen kernel.
    # Transform change with a redundant DirtyParams (same focal length): must
    # take the scalar transform fast path with no projection recomputation.
    translate_op.Set((1.0, 2.0, 5.0))
    focal_length.Set(50.0)
    frames.append(render(expect_replay=True, expect_no_scalar_jit=True))
    # Intrinsic-only update (zoom).
    focal_length.Set(35.0)
    frames.append(render(expect_replay=True))
    # Simultaneous transform and intrinsic update.
    translate_op.Set((1.5, 2.0, 5.0))
    focal_length.Set(60.0)
    frames.append(render(expect_replay=True))
    # Clipping-plane updates (`near_clip`/`far_clip` are host scalars baked into
    # frozen kernels) must re-record rather than replay stale clip distances.
    clipping_range = camera.GetClippingRangeAttr()
    clipping_range.Set(Gf.Vec2f(5.0, 100.0))
    frames.append(render())
    clipping_range.Set(Gf.Vec2f(0.1, 5.0))
    frames.append(render())
    # Returning to a previously recorded clip range reuses its cached kernel.
    clipping_range.Set(Gf.Vec2f(5.0, 100.0))
    frames.append(render(expect_replay=True))
    return frames

  _check_frozen_sequence(run_sequence)


def test_kernel_freezing_python_plugin_jit_state() -> None:
  """Tests freezing a Python plugin holding JIT state in __dict__."""

  class LutTintIntegrator(mi.SamplingIntegrator):

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      lut = np.array([[0.2], [0.5], [0.8], [1.0]], dtype=np.float32)
      self.lut = mi.Texture1f(mi.TensorXf(lut))
      self.gain = dr.opaque(mi.Float, 0.75)

    def sample(self, scene, sampler, ray, medium=None, active=True):
      si = scene.ray_intersect(ray, active)
      valid = active & si.is_valid()
      coord = mi.Point1f(dr.clip(0.5 * (ray.d.x + 1.0), 0.0, 1.0))
      tint = self.lut.eval_cubic(coord, active)[0] * self.gain
      jitter = 0.8 + 0.4 * sampler.next_1d(active)
      color = dr.select(valid, tint * jitter, 0.1 * jitter)
      return mi.Spectrum(color), valid

  plugin_name = 'test_kernel_freezing_lut_tint'
  mi.register_integrator(plugin_name, LutTintIntegrator)

  def run_sequence(freeze_enabled: bool) -> list[np.ndarray]:
    _, engine = _create_engine(
        freeze_enabled=freeze_enabled,
        overrides={
            'enableInteractive': True,
            'mitsuba:integrator:type': plugin_name,
            'mitsuba:sampler:sample_count': 4,
            'mitsuba:interactive_samples_per_pass': 1,
        },
    )
    return [
        _render_outputs(engine, expect_replay=freeze_enabled and i >= 2)[
            'color'
        ]
        for i in range(4)
    ]

  _check_frozen_sequence(run_sequence)


def test_kernel_freezing_python_plugin_replay_and_refs() -> None:
  """Tests JIT mutation replay, cycles, cached scene refs, and C++ wrappers."""
  instances = []
  captured_scene = []

  class ConfigurableIntegrator(mi.SamplingIntegrator):

    def __init__(self, props: mi.Properties):
      super().__init__(props)
      self.gain = dr.opaque(mi.Float, 0.4)
      self.cycle: dict[str, object] = {}
      self.cycle['self'] = self.cycle
      instances.append(self)

    def sample(self, scene, sampler, ray, medium=None, active=True):
      del sampler, ray, medium
      if not captured_scene:
        captured_scene.append(scene)
      return mi.Spectrum(self.gain), active

  plugin_name = 'test_kernel_freezing_configurable'
  mi.register_integrator(plugin_name, ConfigurableIntegrator)
  stage, engine = _create_engine(
      freeze_enabled=True,
      overrides={
          'mitsuba:integrator:type': plugin_name,
          'mitsuba:sampler:sample_count': 1,
      },
  )
  translate_op = UsdGeom.Xformable(
      UsdGeom.Camera.Get(stage, '/camera')
  ).GetOrderedXformOps()[0]
  step = 0

  def render_step(expect_replay: bool = False) -> np.ndarray:
    nonlocal step
    step += 1
    translate_op.Set((0.1 * step, 2.0, 5.0))
    return _render_outputs(engine, expect_replay=expect_replay)['color'][
        ..., :3
    ]

  render_step()  # Warm-up (makes initial camera transform opaque).
  base = render_step()  # Records frozen kernel.
  integrator = instances[-1]
  np.testing.assert_allclose(base, 0.4, atol=1e-4)

  # Wrapping plain C++ scene objects in Python must not invalidate the cache.
  wrapped_cpp_objects = [
      captured_scene[0].shapes()[0],
      captured_scene[0].sensors()[0].film(),
  ]
  np.testing.assert_allclose(render_step(expect_replay=True), base, atol=1e-4)
  del wrapped_cpp_objects

  # Mutating a JIT attribute replays and picks up the updated buffer value.
  integrator.gain = dr.opaque(mi.Float, 0.8)
  np.testing.assert_allclose(render_step(expect_replay=True), 0.8, atol=1e-4)

  # Caching scene/sensor/film on self deduplicates against C++ traversal
  # (including skipping Film::m_storage) and replays on subsequent passes.
  integrator.cached_scene = captured_scene[0]
  integrator.cached_sensor = captured_scene[0].sensors()[0]
  integrator.cached_film = integrator.cached_sensor.film()
  render_step()
  np.testing.assert_allclose(render_step(expect_replay=True), 0.8, atol=1e-4)


def test_kernel_freezing_coarse_to_fine_panning() -> None:
  """Verifies coarse and full-res kernels stay frozen across pan cycles."""

  def run_sequence(freeze_enabled: bool) -> list[np.ndarray]:
    stage, engine = _create_engine(
        freeze_enabled=freeze_enabled,
        overrides={
            'enableInteractive': True,
            'mitsuba:sampler:sample_count': 2,
            'mitsuba:interactive_downsample': 2,
        },
    )
    cam = UsdGeom.Camera.Get(stage, '/camera').GetOrderedXformOps()[0]
    frames: list[np.ndarray] = []
    # (x_offset or None, expect_replay, expected_completed_samples)
    steps = [
        (None, False, 0),
        (None, False, 1),
        (None, True, 2),
        (0.5, False, 0),
        (1.0, True, 0),
        (None, True, 1),
        (None, True, 2),
        (1.5, True, 0),
    ]
    for x, replay, samples in steps:
      if x is not None:
        cam.Set((x, 2.0, 5.0))
      frames.append(
          _render_outputs(engine, expect_replay=freeze_enabled and replay)[
              'color'
          ]
      )
      assert engine.get_render_stats()['numCompletedSamples'] == samples
    return frames

  _check_frozen_sequence(run_sequence)
