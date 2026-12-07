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

"""Tests for geometry instancing in hdMitsuba."""

from __future__ import annotations

from collections.abc import Callable, Sequence

import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade
from pxr import Vt
import pytest

from hdmitsuba.tests import test_helpers
import usd_render


def _clone_cube_stage() -> Usd.Stage:
  layer = Sdf.Layer.FindOrOpen(
      f'{test_helpers.TEST_ASSETS_PATH}/shapes/cube.usda'
  )
  anon_layer = Sdf.Layer.CreateAnonymous()
  anon_layer.TransferContent(layer)
  return Usd.Stage.Open(anon_layer)


def _render_stage(stage: Usd.Stage, prefix: str | None = None) -> np.ndarray:
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  img = engine.render()['color']
  if prefix is not None:
    test_helpers.write_image(img, f'{prefix}.png')
  return img


def _create_instanced_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  # Define Instancer first so CopySpec has parent
  instancer = UsdGeom.PointInstancer.Define(stage, '/root/Instancer')

  # Copy /root/Cube to /root/Instancer/ProtoCube
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/Instancer/ProtoCube',
  )
  stage.RemovePrim('/root/Cube')

  instancer.GetPrototypesRel().SetTargets(['/root/Instancer/ProtoCube'])

  positions = Vt.Vec3fArray([Gf.Vec3f(-1.5, 0, 0), Gf.Vec3f(1.5, 0, 0)])
  proto_indices = Vt.IntArray([0, 0])
  instancer.GetPositionsAttr().Set(positions)
  instancer.GetProtoIndicesAttr().Set(proto_indices)
  return stage


def _create_custom_flattened_stage(positions: Sequence[Gf.Vec3d]) -> Usd.Stage:
  stage = _clone_cube_stage()

  for i in range(len(positions)):
    Sdf.CopySpec(
        stage.GetRootLayer(),
        '/root/Cube',
        stage.GetRootLayer(),
        f'/root/Cube{i}',
    )
  stage.RemovePrim('/root/Cube')

  for i, pos in enumerate(positions):
    cube = UsdGeom.Xformable.Get(stage, f'/root/Cube{i}')
    cube.AddTranslateOp().Set(pos)
  return stage


def _create_native_instanced_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  stage.DefinePrim('/root/Prototypes', 'Scope')
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/Prototypes/CubePrototype',
  )
  stage.RemovePrim('/root/Cube')

  instance1 = stage.DefinePrim('/root/Instance1', 'Xform')
  instance1.SetInstanceable(True)
  instance1.GetReferences().AddInternalReference(
      '/root/Prototypes/CubePrototype'
  )
  UsdGeom.Xformable(instance1).AddTranslateOp().Set(Gf.Vec3d(-1.5, 0, 0))

  instance2 = stage.DefinePrim('/root/Instance2', 'Xform')
  instance2.SetInstanceable(True)
  instance2.GetReferences().AddInternalReference(
      '/root/Prototypes/CubePrototype'
  )
  UsdGeom.Xformable(instance2).AddTranslateOp().Set(Gf.Vec3d(1.5, 0, 0))

  stage.GetPrimAtPath('/root/Prototypes').SetActive(False)
  return stage


def _create_nested_instanced_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  parent_instancer = UsdGeom.PointInstancer.Define(
      stage, '/root/ParentInstancer'
  )

  stage.DefinePrim('/root/ParentInstancer/ChildInstancer', 'Scope')
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/ParentInstancer/ChildInstancer/ProtoCube',
  )
  stage.RemovePrim('/root/Cube')

  child_instancer = UsdGeom.PointInstancer.Define(
      stage, '/root/ParentInstancer/ChildInstancer/Instancer'
  )
  child_instancer.GetPrototypesRel().SetTargets(
      ['/root/ParentInstancer/ChildInstancer/ProtoCube']
  )
  child_instancer.GetPositionsAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(0, -0.5, 0), Gf.Vec3f(0, 0.5, 0)])
  )
  child_instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0, 0]))

  parent_instancer.GetPrototypesRel().SetTargets(
      ['/root/ParentInstancer/ChildInstancer/Instancer']
  )
  parent_instancer.GetPositionsAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(-2.0, 0, 0), Gf.Vec3f(2.0, 0, 0)])
  )
  parent_instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0, 0]))
  return stage


def _create_scale_rotate_instanced_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  instancer = UsdGeom.PointInstancer.Define(stage, '/root/Instancer')
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/Instancer/ProtoCube',
  )
  stage.RemovePrim('/root/Cube')
  instancer.GetPrototypesRel().SetTargets(['/root/Instancer/ProtoCube'])

  positions = Vt.Vec3fArray([Gf.Vec3f(-2.0, 0, 0), Gf.Vec3f(2.0, 0, 0)])
  scales = Vt.Vec3fArray([Gf.Vec3f(1.0, 2.0, 0.5), Gf.Vec3f(0.5, 1.0, 2.0)])
  q1 = Gf.Quath(Gf.Rotation(Gf.Vec3d(0, 0, 1), 45).GetQuat())
  q2 = Gf.Quath(Gf.Rotation(Gf.Vec3d(0, 1, 0), 90).GetQuat())
  rotations = Vt.QuathArray([q1, q2])

  instancer.GetPositionsAttr().Set(positions)
  instancer.GetScalesAttr().Set(scales)
  instancer.GetOrientationsAttr().Set(rotations)
  instancer.GetProtoIndicesAttr().Set(Vt.IntArray([0, 0]))
  return stage


def _create_scale_rotate_flattened_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  Sdf.CopySpec(
      stage.GetRootLayer(), '/root/Cube', stage.GetRootLayer(), '/root/Cube1'
  )
  Sdf.CopySpec(
      stage.GetRootLayer(), '/root/Cube', stage.GetRootLayer(), '/root/Cube2'
  )
  stage.RemovePrim('/root/Cube')

  cube1 = UsdGeom.Xformable.Get(stage, '/root/Cube1')
  cube1.AddTranslateOp().Set(Gf.Vec3d(-2.0, 0, 0))
  cube1.AddOrientOp().Set(
      Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), 45).GetQuat())
  )
  cube1.AddScaleOp().Set(Gf.Vec3d(1.0, 2.0, 0.5))

  cube2 = UsdGeom.Xformable.Get(stage, '/root/Cube2')
  cube2.AddTranslateOp().Set(Gf.Vec3d(2.0, 0, 0))
  cube2.AddOrientOp().Set(
      Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 1, 0), 90).GetQuat())
  )
  cube2.AddScaleOp().Set(Gf.Vec3d(0.5, 1.0, 2.0))
  return stage


def _create_multi_proto_instanced_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  instancer = UsdGeom.PointInstancer.Define(stage, '/root/Instancer')
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/Instancer/ProtoCube1',
  )
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/Instancer/ProtoCube2',
  )
  slab = UsdGeom.Xformable.Get(stage, '/root/Instancer/ProtoCube2')
  slab.AddScaleOp().Set(Gf.Vec3d(1.0, 0.2, 1.0))
  stage.RemovePrim('/root/Cube')

  instancer.GetPrototypesRel().SetTargets(
      ['/root/Instancer/ProtoCube1', '/root/Instancer/ProtoCube2']
  )

  positions = Vt.Vec3fArray(
      [Gf.Vec3f(-2.0, 0, 0), Gf.Vec3f(0, 0, 0), Gf.Vec3f(2.0, 0, 0)]
  )
  proto_indices = Vt.IntArray([0, 1, 0])

  instancer.GetPositionsAttr().Set(positions)
  instancer.GetProtoIndicesAttr().Set(proto_indices)
  return stage


def _create_multi_proto_flattened_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  Sdf.CopySpec(
      stage.GetRootLayer(), '/root/Cube', stage.GetRootLayer(), '/root/Cube1'
  )
  Sdf.CopySpec(
      stage.GetRootLayer(), '/root/Cube', stage.GetRootLayer(), '/root/Cube2'
  )
  Sdf.CopySpec(
      stage.GetRootLayer(), '/root/Cube', stage.GetRootLayer(), '/root/Cube3'
  )
  stage.RemovePrim('/root/Cube')

  UsdGeom.Xformable.Get(stage, '/root/Cube1').AddTranslateOp().Set(
      Gf.Vec3d(-2.0, 0, 0)
  )

  cube2 = UsdGeom.Xformable.Get(stage, '/root/Cube2')
  cube2.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0))
  cube2.AddScaleOp().Set(Gf.Vec3d(1.0, 0.2, 1.0))

  UsdGeom.Xformable.Get(stage, '/root/Cube3').AddTranslateOp().Set(
      Gf.Vec3d(2.0, 0, 0)
  )
  return stage


def _create_invisible_instanced_stage() -> Usd.Stage:
  stage = _clone_cube_stage()

  instancer = UsdGeom.PointInstancer.Define(stage, '/root/Instancer')
  Sdf.CopySpec(
      stage.GetRootLayer(),
      '/root/Cube',
      stage.GetRootLayer(),
      '/root/Instancer/ProtoCube',
  )
  stage.RemovePrim('/root/Cube')
  instancer.GetPrototypesRel().SetTargets(['/root/Instancer/ProtoCube'])

  positions = Vt.Vec3fArray(
      [Gf.Vec3f(-2.0, 0, 0), Gf.Vec3f(0, 0, 0), Gf.Vec3f(2.0, 0, 0)]
  )
  proto_indices = Vt.IntArray([0, 0, 0])
  instancer.GetPositionsAttr().Set(positions)
  instancer.GetProtoIndicesAttr().Set(proto_indices)
  instancer.GetInvisibleIdsAttr().Set(Vt.Int64Array([1]))
  return stage


@pytest.mark.parametrize(
    ('name', 'make_instanced', 'make_flattened'),
    [
        pytest.param(
            'point_instancer',
            _create_instanced_stage,
            lambda: _create_custom_flattened_stage(
                [Gf.Vec3d(-1.5, 0, 0), Gf.Vec3d(1.5, 0, 0)]
            ),
            id='point_instancer',
        ),
        pytest.param(
            'native',
            _create_native_instanced_stage,
            lambda: _create_custom_flattened_stage(
                [Gf.Vec3d(-1.5, 0, 0), Gf.Vec3d(1.5, 0, 0)]
            ),
            id='native',
        ),
        pytest.param(
            'nested',
            _create_nested_instanced_stage,
            lambda: _create_custom_flattened_stage([
                Gf.Vec3d(-2.0, -0.5, 0),
                Gf.Vec3d(-2.0, 0.5, 0),
                Gf.Vec3d(2.0, -0.5, 0),
                Gf.Vec3d(2.0, 0.5, 0),
            ]),
            id='nested',
        ),
        pytest.param(
            'scale_rotate',
            _create_scale_rotate_instanced_stage,
            _create_scale_rotate_flattened_stage,
            id='scale_rotate',
        ),
        pytest.param(
            'multi_proto',
            _create_multi_proto_instanced_stage,
            _create_multi_proto_flattened_stage,
            id='multi_proto',
        ),
        pytest.param(
            'invisible',
            _create_invisible_instanced_stage,
            lambda: _create_custom_flattened_stage(
                [Gf.Vec3d(-2.0, 0, 0), Gf.Vec3d(2.0, 0, 0)]
            ),
            id='invisible',
        ),
    ],
)
def test_instancing_vs_flattened(
    name: str,
    make_instanced: Callable[[], Usd.Stage],
    make_flattened: Callable[[], Usd.Stage],
):
  img_inst = _render_stage(make_instanced(), f'test_instancing_{name}')
  img_flat = _render_stage(
      make_flattened(), f'test_instancing_{name}_flattened'
  )
  np.testing.assert_allclose(img_inst, img_flat, atol=0.05)


def test_modify_instance_transforms():
  stage = _create_instanced_stage()
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  img_orig = engine.render()['color']
  test_helpers.write_image(img_orig, 'test_modify_instances_original.png')

  # Modify positions
  instancer = UsdGeom.PointInstancer.Get(stage, '/root/Instancer')
  positions = Vt.Vec3fArray([Gf.Vec3f(-1.0, 0.5, 0), Gf.Vec3f(1.0, -0.5, 0)])
  instancer.GetPositionsAttr().Set(positions)

  img_mod = engine.render()['color']
  test_helpers.write_image(img_mod, 'test_modify_instances_modified.png')

  # Compare with expected modified flattened render
  img_flat_mod = _render_stage(
      _create_custom_flattened_stage(
          [Gf.Vec3d(-1.0, 0.5, 0), Gf.Vec3d(1.0, -0.5, 0)]
      )
  )
  np.testing.assert_allclose(img_mod, img_flat_mod, atol=0.05)


def test_change_instance_count():
  stage = _create_instanced_stage()
  test_helpers.create_render_settings(stage, resolution=(256, 256))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')

  img_orig = engine.render()['color']
  test_helpers.write_image(img_orig, 'test_change_count_original.png')

  # 1. Add an instance (change count from 2 to 3)
  instancer = UsdGeom.PointInstancer.Get(stage, '/root/Instancer')
  positions_3 = Vt.Vec3fArray(
      [Gf.Vec3f(-1.5, 0, 0), Gf.Vec3f(1.5, 0, 0), Gf.Vec3f(0.0, 1.0, 0)]
  )
  proto_indices_3 = Vt.IntArray([0, 0, 0])
  instancer.GetPositionsAttr().Set(positions_3)
  instancer.GetProtoIndicesAttr().Set(proto_indices_3)

  img_3 = engine.render()['color']
  test_helpers.write_image(img_3, 'test_change_count_3_instances.png')

  # Compare with expected 3-instance flattened render
  img_flat_3 = _render_stage(
      _create_custom_flattened_stage(
          [Gf.Vec3d(-1.5, 0, 0), Gf.Vec3d(1.5, 0, 0), Gf.Vec3d(0.0, 1.0, 0)]
      )
  )
  np.testing.assert_allclose(img_3, img_flat_3, atol=0.05)

  # 2. Remove instances (change count from 3 to 1)
  positions_1 = Vt.Vec3fArray([Gf.Vec3f(0.0, 1.0, 0)])
  proto_indices_1 = Vt.IntArray([0])
  instancer.GetPositionsAttr().Set(positions_1)
  instancer.GetProtoIndicesAttr().Set(proto_indices_1)

  img_1 = engine.render()['color']
  test_helpers.write_image(img_1, 'test_change_count_1_instance.png')

  # Compare with expected 1-instance flattened render
  img_flat_1 = _render_stage(
      _create_custom_flattened_stage([Gf.Vec3d(0.0, 1.0, 0)])
  )
  np.testing.assert_allclose(img_1, img_flat_1, atol=0.05)


def test_instancing_emitter_warning(capfd):
  stage = _create_instanced_stage()

  # Make the material of the prototype emissive
  shader = UsdShade.Shader.Get(
      stage, '/root/_materials/Material/Principled_BSDF'
  )
  shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(1.0, 1.0, 1.0)
  )

  # Render to trigger Sync and Commit
  _render_stage(stage)

  captured = capfd.readouterr()
  assert 'is instanced but has an emitter attached' in captured.err


def _render_after_parent_edit(child_path: str) -> np.ndarray:
  """Renders quads `/mesh` and `child_path` after editing `/mesh`."""
  stage = Usd.Stage.CreateInMemory()
  UsdGeom.Camera.Define(stage, '/camera').AddTranslateOp().Set((0, 1, 8))
  UsdLux.DomeLight.Define(stage, '/light')
  for path in ('/mesh', child_path):
    quad = UsdGeom.Mesh.Define(stage, path)
    quad.GetPointsAttr().Set([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    quad.GetFaceVertexCountsAttr().Set([4])
    quad.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
  quad.AddTranslateOp().Set((0, 2, 0))
  test_helpers.create_render_settings(stage, resolution=(64, 64))
  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin', camera_path='/camera'
  )
  engine.render()
  mesh = UsdGeom.Mesh.Get(stage, '/mesh')
  mesh.GetFaceVertexCountsAttr().Set([3])
  mesh.GetFaceVertexIndicesAttr().Set([0, 1, 2])
  return engine.render()['color']


def test_parent_edit_preserves_nested_prims():
  """Editing a mesh must not affect the rendering of prims nested under it."""
  np.testing.assert_allclose(
      _render_after_parent_edit('/mesh/child'),
      _render_after_parent_edit('/child'),
      atol=1e-4,
  )


def test_nested_instancer_masked_parent_is_empty():
  """Masking out all parent instances must hide nested child instances."""
  stage = _create_nested_instanced_stage()
  UsdGeom.Sphere.Define(
      stage, '/root/ParentInstancer/ChildInstancer/ProtoCube/Sphere'
  )
  test_helpers.create_render_settings(stage, resolution=(64, 64))
  engine = usd_render.RenderEngine(stage)
  engine.configure(hydra_delegate_id='HdMitsubaRendererPlugin')
  assert engine.render()['color'][..., :3].max() > 0.1
  parent_instancer = UsdGeom.PointInstancer.Get(stage, '/root/ParentInstancer')
  parent_instancer.GetInvisibleIdsAttr().Set(Vt.Int64Array([0, 1]))
  np.testing.assert_allclose(engine.render()['color'][..., :3], 0.0, atol=1e-5)
