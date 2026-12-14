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

"""Tests for transformation motion blur in hdMitsuba."""

from __future__ import annotations

import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
import pytest

from hdmitsuba.tests import test_helpers
import usd_render

_CAMERA_PATH = '/root/Camera/Camera'
_SPP = 256
_TIME = Usd.TimeCode(0.5)


def _set_keyframes(
    stage: Usd.Stage, attr_path: str, start, end
) -> Usd.Attribute:
  attr = stage.GetAttributeAtPath(attr_path)
  if not attr:
    prim_path, op_name = attr_path.split('.xformOp:')
    op_type = UsdGeom.XformOp.GetOpTypeEnum(op_name)
    attr = UsdGeom.Xformable.Get(stage, prim_path).AddXformOp(op_type).GetAttr()
  attr.Set(start, 0.0)
  attr.Set(end, 1.0)
  return attr


def _set_shutter(
    stage: Usd.Stage, shutter: tuple[float, float], path: str = _CAMERA_PATH
) -> None:
  camera = UsdGeom.Camera.Get(stage, path)
  camera.GetShutterOpenAttr().Set(shutter[0])
  camera.GetShutterCloseAttr().Set(shutter[1])


def _load_stage(scene_name: str = 'point') -> Usd.Stage:
  subdir = 'shapes' if scene_name == 'geom_subsets' else 'lights'
  stage = test_helpers.open_test_stage(f'{subdir}/{scene_name}.usda')
  _set_shutter(stage, (-0.5, 0.5))
  test_helpers.create_render_settings(stage, resolution=(32, 32), spp=_SPP)
  return stage


def _assert_hydra_equal_to_offline(
    stage: Usd.Stage, engine: usd_render.RenderEngine, output_prefix: str
) -> np.ndarray:
  image_hd, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      output_prefix=output_prefix,
      spp=_SPP,
      atol=1e-3,
      time=_TIME,
      engine=engine,
  )
  return image_hd[..., :3]


@pytest.mark.parametrize(
    'scene_name,attr_path,start,end',
    [
        (
            'point',
            '/root/Camera.xformOp:translate',
            (-1.5, -2, 2.5),
            (1.5, -2, 2.5),
        ),
        (
            'directional',
            '/root/Area.xformOp:rotateXYZ',
            (-60, 0, 0),
            (60, 0, 0),
        ),
        (
            'envmap',
            '/root/env_light.xformOp:rotateXYZ',
            (90, 0, 0),
            (90, 0, 300),
        ),
        ('point', '/root/Area.xformOp:translate', (-2, 0, 1), (2, 0, 1)),
        ('spot', '/root/Area.xformOp:translate', (-2, 0, 1), (2, 0, 1)),
        ('sphere', '/root/Area.xformOp:translate', (-2, 0, 1), (2, 0, 1)),
        (
            'point',
            '/root/Plane.xformOp:translate',
            (0.0, 0.0, -0.8),
            (0.0, 0.0, 0.8),
        ),
        (
            'point',
            '/root/Plane.xformOp:rotateXYZ',
            (-80.0, -80.0, 0.0),
            (80.0, 80.0, 0.0),
        ),
        (
            'point',
            '/root/Plane.xformOp:scale',
            (0.05, 0.05, 1.0),
            (2.0, 2.0, 1.0),
        ),
        (
            'geom_subsets',
            '/root/Cube.xformOp:translate',
            (-4.0, 0.0, 0.0),
            (2.0, -2.0, 1.0),
        ),
    ],
)
def test_motion_blur(scene_name: str, attr_path: str, start, end):
  stage = _load_stage(scene_name)
  if scene_name == 'directional':
    # Non-uniform scale verifies that scale and induced shear are stripped.
    stage.GetAttributeAtPath('/root/Area.xformOp:scale').Set((1.0, 2.0, 1.0))
  _set_keyframes(stage, attr_path, start, end)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image = _assert_hydra_equal_to_offline(
      stage, engine, f'test_motion_{scene_name}'
  )
  _set_shutter(stage, (0.0, 0.0))
  image_static = engine.render(time_code=_TIME)['color'][..., :3]
  # Area lights ('sphere') do not support motion blur and render at frame time.
  if scene_name != 'sphere':
    assert np.mean(np.abs(image - image_static)) > 0.01
  else:
    test_helpers.robust_assert_close(image, image_static, atol=0.1)


def test_interactive_motion_updates():
  stage = _load_stage()
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path=_CAMERA_PATH
  )

  # Static -> animated.
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_static')
  light_translate = _set_keyframes(
      stage, '/root/Area.xformOp:translate', (-1.0, 0.0, 1.3), (1.0, 0.0, 1.3)
  )
  camera_translate = _set_keyframes(
      stage, '/root/Camera.xformOp:translate', (-0.5, -2, 2.5), (0.5, -2, 2.5)
  )
  plane_translate = _set_keyframes(
      stage, '/root/Plane.xformOp:translate', (-0.5, 0.0, 0.0), (0.5, 0.0, 0.0)
  )
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_animated')

  # Animated -> animated with the same keyframe count (records frozen kernel),
  # then with a different keyframe count (replays with updated keyframe count).
  camera_translate.Set((-1.5, -2, 2.5), 0.0)
  plane_translate.Set((-0.8, 0.0, 0.0), 0.0)
  engine.render(time_code=_TIME)
  light_translate.Set((0.0, 0.8, 1.3), 0.3)
  plane_translate.Set((0.0, 0.5, 0.0), 0.3)
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_keyframes')

  # Overriding `primvars:mitsuba:motion_samples` interactively updates sampling.
  UsdGeom.PrimvarsAPI(stage.GetPrimAtPath('/root/Plane')).CreatePrimvar(
      'mitsuba:motion_samples', Sdf.ValueTypeNames.Int
  ).Set(2)
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_motion_samples')

  # Adding another camera widens the scene motion interval (including Points).
  points = UsdGeom.Points.Define(stage, '/root/Points')
  points.CreatePointsAttr([(0.0, 0.0, 0.2)])
  points.CreateWidthsAttr([0.5])
  _set_keyframes(
      stage, '/root/Points.xformOp:translate', (-0.8, 0.0, 0.0), (0.8, 0.0, 0.0)
  )
  _set_shutter(stage, (0.0, 0.0))
  engine.render(time_code=_TIME)
  _set_shutter(stage, (0.0, 0.5))
  camera_2 = UsdGeom.Camera.Define(stage, '/camera2')
  _set_shutter(stage, (-1.0, 0.5), '/camera2')
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_camera2')

  # Inverted shutter on the rendered camera shoots rays at shutter offset 0,
  # even while camera_2 keeps the scene motion interval non-empty.
  _set_shutter(stage, (0.5, -0.5))
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_inverted_shutter')

  # Removing camera_2 leaves no valid shutter (animated -> static).
  camera_2.GetPrim().SetActive(False)
  _assert_hydra_equal_to_offline(stage, engine, 'test_updates_static_end')


def test_emissive_mesh_renders_static():
  """Emissive meshes keep their emitter and render at frame time, like area lights."""
  stage = _load_stage()
  _set_keyframes(
      stage, '/root/Plane.xformOp:translate', (-1.0, 0.0, 0.3), (1.0, 0.0, 0.3)
  )
  mesh_prim = stage.GetPrimAtPath('/root/Plane/Plane')
  UsdLux.MeshLightAPI.Apply(mesh_prim)
  UsdLux.LightAPI(mesh_prim).CreateIntensityAttr().Set(2.0)

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image = _assert_hydra_equal_to_offline(stage, engine, 'test_emissive_motion')
  assert np.max(image) > 0.1

  # Removing the emitter interactively switches the mesh to motion blur, and
  # re-applying it switches back to a static emissive mesh.
  mesh_prim.RemoveAPI(UsdLux.MeshLightAPI)
  mesh_prim.RemoveProperty('inputs:intensity')
  image_blurred = _assert_hydra_equal_to_offline(
      stage, engine, 'test_emissive_motion_removed'
  )
  UsdLux.MeshLightAPI.Apply(mesh_prim)
  UsdLux.LightAPI(mesh_prim).CreateIntensityAttr().Set(2.0)
  test_helpers.robust_assert_close(
      _assert_hydra_equal_to_offline(
          stage, engine, 'test_emissive_motion_reapplied'
      ),
      image,
      atol=0.05,
  )

  _set_shutter(stage, (0.0, 0.0))
  image_static = engine.render(time_code=_TIME)['color'][..., :3]
  test_helpers.robust_assert_close(image, image_static, atol=0.05)
  assert np.mean(np.abs(image_blurred - image_static)) > 0.01


def test_point_instancer_motion_blur():
  stage = _load_stage()
  instancer = UsdGeom.PointInstancer.Define(stage, '/root/Instancer')
  plane_prim = stage.GetPrimAtPath('/root/Plane')
  Sdf.CopySpec(
      plane_prim.GetPrimStack()[-1].layer,
      '/root/Plane',
      stage.GetRootLayer(),
      '/root/Instancer/ProtoPlane',
  )
  plane_prim.SetActive(False)
  UsdGeom.Xformable.Get(stage, '/root/Instancer/ProtoPlane').AddScaleOp().Set(
      (0.7, 0.7, 1.0)
  )
  instancer.GetPrototypesRel().SetTargets(['/root/Instancer/ProtoPlane'])
  instancer.GetProtoIndicesAttr().Set([0, 0])

  # Time-sampled positions and orientations (including a mid-shutter sample to
  # exercise uniform keyframe resampling on PointInstancer).
  positions_attr = _set_keyframes(
      stage,
      '/root/Instancer.positions',
      [(-0.7, -0.4, -0.8), (0.7, 0.4, -0.8)],
      [(0.7, -0.4, -0.8), (-0.7, 0.4, -0.8)],
  )
  positions_attr.Set([(-0.2, 0.3, 0.8), (0.2, -0.3, 0.8)], 0.3)

  q0 = Gf.Quath(Gf.Rotation(Gf.Vec3d(0, 0, 1), -30.0).GetQuat())
  q1 = Gf.Quath(Gf.Rotation(Gf.Vec3d(0, 0, 1), 30.0).GetQuat())
  _set_keyframes(stage, '/root/Instancer.orientations', [q0, q1], [q1, q0])

  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  image = _assert_hydra_equal_to_offline(
      stage, engine, 'test_point_instancer_motion'
  )

  # In-place update of animated PointInstancer keyframes.
  positions_attr.Set([(0.9, 0.2, -0.8), (-0.9, -0.2, -0.8)], 1.0)
  image_updated = _assert_hydra_equal_to_offline(
      stage, engine, 'test_point_instancer_motion_updated'
  )

  _set_shutter(stage, (0.0, 0.0))
  image_static = engine.render(time_code=_TIME)['color'][..., :3]
  assert np.mean(np.abs(image - image_static)) > 0.02
  assert np.mean(np.abs(image_updated - image_static)) > 0.02
