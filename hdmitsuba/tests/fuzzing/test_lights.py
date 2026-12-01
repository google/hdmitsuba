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

"""Fuzz tests for lights, shaping, dynamic emitters, and multi-light scenes."""

from __future__ import annotations

from collections.abc import Sequence
import math
from typing import Any

import numpy as np
from pxr import Gf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade
from pxr import Vt
import pytest

from hdmitsuba.tests.fuzzing import fuzz_helpers


def _set_attr(
    path: str, attr_name: str, value: Any
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    stage.GetPrimAtPath(path).GetAttribute(attr_name).Set(value)

  return _mutate


def _add_rotate(
    path: str, angles: tuple[float, float, float], suffix: str = 'fuzz_rot'
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdGeom.Xformable.Get(stage, path).AddRotateXYZOp(opSuffix=suffix).Set(
        angles
    )

  return _mutate


def _add_translate(
    path: str, offset: tuple[float, float, float], suffix: str = 'fuzz_trans'
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdGeom.Xformable.Get(stage, path).AddTranslateOp(opSuffix=suffix).Set(
        offset
    )

  return _mutate


def _define_sphere_light(
    stage: Usd.Stage,
    path: str,
    pos: tuple[float, float, float],
    *,
    intensity: float = 50.0,
    color: Gf.Vec3f | None = None,
    radius: float | None = None,
    treat_as_point: bool | None = None,
    rot: tuple[float, float, float] | None = None,
    cone_angle: float | None = None,
    cone_softness: float | None = None,
) -> UsdLux.SphereLight:
  light = UsdLux.SphereLight.Define(stage, path)
  if treat_as_point is not None:
    light.CreateTreatAsPointAttr(treat_as_point)
  if radius is not None:
    light.CreateRadiusAttr(radius)
  light.CreateIntensityAttr(intensity)
  if color is not None:
    light.CreateColorAttr(color)
  light.AddTranslateOp().Set(pos)
  if rot is not None:
    light.AddRotateXYZOp().Set(rot)
  if cone_angle is not None or cone_softness is not None:
    shaping = UsdLux.ShapingAPI.Apply(light.GetPrim())
    if cone_angle is not None:
      shaping.CreateShapingConeAngleAttr(cone_angle)
    if cone_softness is not None:
      shaping.CreateShapingConeSoftnessAttr(cone_softness)
  return light


def _point_apply_shaping(stage: Usd.Stage) -> None:
  shaping = UsdLux.ShapingAPI.Apply(stage.GetPrimAtPath('/root/Area/Area'))
  shaping.CreateShapingConeAngleAttr(30.0)
  shaping.CreateShapingConeSoftnessAttr(0.5)


_SPHERE_AND_POINT_CASES = [
    (
        'sphere_intensity',
        'shapes/cube.usda',
        _set_attr('/root/Light/Light', 'inputs:intensity', 800.0),
    ),
    (
        'sphere_color',
        'shapes/cube.usda',
        _set_attr('/root/Light/Light', 'inputs:color', Gf.Vec3f(0.2, 0.5, 0.9)),
    ),
    (
        'sphere_radius',
        'lights/sphere.usda',
        _set_attr('/root/Area/Area', 'inputs:radius', 0.8),
    ),
    (
        'point_overdrive_intensity',
        'lights/point.usda',
        _set_attr('/root/Area/Area', 'inputs:intensity', 10000.0),
    ),
    ('point_apply_shaping', 'lights/point.usda', _point_apply_shaping),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate'),
    _SPHERE_AND_POINT_CASES,
    ids=[c[0] for c in _SPHERE_AND_POINT_CASES],
)
def test_sphere_and_point_light_mutations(
    name: str, scene: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, output_prefix=f'fuzz_light_{name}'
  )


def _setup_added_rect(stage: Usd.Stage) -> None:
  rect = UsdLux.RectLight.Define(stage, '/root/RectLight')
  rect.CreateWidthAttr(1.0)
  rect.CreateHeightAttr(1.0)
  rect.CreateIntensityAttr(5.0)
  rect.AddTranslateOp().Set((0.0, 0.0, 3.0))


def _rect_dims(
    path: str, width: float, height: float
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    rect = UsdLux.RectLight.Get(stage, path)
    rect.GetWidthAttr().Set(width)
    rect.GetHeightAttr().Set(height)

  return _mutate


def _rect_nonuniform_scale(stage: Usd.Stage) -> None:
  UsdGeom.Xformable.Get(stage, '/root/Area').AddScaleOp(
      opSuffix='fuzz_scale'
  ).Set((5.0, 0.1, 1.0))


def _rect_overdrive_black_diffuse(stage: Usd.Stage) -> None:
  UsdLux.RectLight.Get(stage, '/root/Area/Area').GetIntensityAttr().Set(10000.0)
  UsdShade.Shader.Get(
      stage, '/root/_materials/Material_001/Principled_BSDF'
  ).GetInput('diffuseColor').Set(Gf.Vec3f(0.0, 0.0, 0.0))


_RECT_LIGHT_CASES = [
    (
        'added_rect_dims',
        'shapes/cube.usda',
        _setup_added_rect,
        _rect_dims('/root/RectLight', 3.0, 2.0),
    ),
    (
        'extreme_aspect',
        'lights/area.usda',
        None,
        _rect_dims('/root/Area/Area', 0.2, 10.0),
    ),
    (
        'large_planar',
        'lights/area.usda',
        None,
        _rect_dims('/root/Area/Area', 20.0, 20.0),
    ),
    (
        'normalize_false',
        'lights/area.usda',
        None,
        _set_attr('/root/Area/Area', 'inputs:normalize', False),
    ),
    ('nonuniform_scale', 'lights/area.usda', None, _rect_nonuniform_scale),
    (
        'translate',
        'lights/area.usda',
        None,
        _add_translate('/root/Area', (1.5, 0.0, -1.0), 'fuzz_slide'),
    ),
    (
        'overdrive_black_diffuse',
        'lights/area.usda',
        None,
        _rect_overdrive_black_diffuse,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'setup', 'mutate'),
    _RECT_LIGHT_CASES,
    ids=[c[0] for c in _RECT_LIGHT_CASES],
)
def test_rect_light_mutations(
    name: str,
    scene: str,
    setup: fuzz_helpers.StageCallback | None,
    mutate: fuzz_helpers.StageCallback,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, setup=setup, output_prefix=f'fuzz_rect_{name}'
  )


_DISK_LIGHT_CASES = [
    ('radius_large', None, _set_attr('/root/Area/Area', 'inputs:radius', 0.8)),
    (
        'radius_near_zero',
        None,
        _set_attr('/root/Area/Area', 'inputs:radius', 0.001),
    ),
    ('tilt', None, _add_rotate('/root/Area', (45.0, 30.0, 0.0))),
    ('edge_on', None, _add_rotate('/root/Area', (90.0, 0.0, 0.0))),
    (
        'eclipse_behind_plane',
        None,
        _add_translate('/root/Area', (0.0, 0.0, -2.0), 'fuzz_eclipse'),
    ),
    (
        'low_to_overdrive',
        _set_attr('/root/Area/Area', 'inputs:intensity', 0.001),
        _set_attr('/root/Area/Area', 'inputs:intensity', 1000.0),
    ),
]


@pytest.mark.parametrize(
    ('name', 'setup', 'mutate'),
    _DISK_LIGHT_CASES,
    ids=[c[0] for c in _DISK_LIGHT_CASES],
)
def test_disk_light_mutations(
    name: str,
    setup: fuzz_helpers.StageCallback | None,
    mutate: fuzz_helpers.StageCallback,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'lights/disk.usda', mutate, setup=setup, output_prefix=f'fuzz_disk_{name}'
  )


_DISTANT_LIGHT_CASES = [
    ('intensity', _set_attr('/root/Area/Area', 'inputs:intensity', 2.5)),
    (
        'intensity_overdrive',
        _set_attr('/root/Area/Area', 'inputs:intensity', 5000.0),
    ),
    (
        'color_tint',
        _set_attr('/root/Area/Area', 'inputs:color', Gf.Vec3f(0.9, 0.2, 0.9)),
    ),
    ('reverse_angle', _add_rotate('/root/Area', (180.0, 0.0, 0.0), 'fuzz_rev')),
    ('azimuth_pan', _add_rotate('/root/Area', (45.0, 45.0, 0.0), 'fuzz_pan')),
    (
        'azimuth_sweep_multistep',
        [
            _add_rotate('/root/Area', (0.0, 90.0, 0.0), 'az_90'),
            _add_rotate('/root/Area', (0.0, 270.0, 0.0), 'az_270'),
        ],
    ),
]


@pytest.mark.parametrize(
    ('name', 'mutate'),
    _DISTANT_LIGHT_CASES,
    ids=[c[0] for c in _DISTANT_LIGHT_CASES],
)
def test_distant_light_mutations(
    name: str,
    mutate: fuzz_helpers.StageCallback | Sequence[fuzz_helpers.StageCallback],
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'lights/directional.usda', mutate, output_prefix=f'fuzz_distant_{name}'
  )


def _setup_added_dome(stage: Usd.Stage) -> None:
  dome = UsdLux.DomeLight.Define(stage, '/root/DomeLight')
  dome.CreateIntensityAttr(0.5)
  dome.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))


def _setup_envmap_plus_sphere(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage,
      '/root/SecondarySphere',
      (0.0, 0.0, 3.0),
      intensity=50.0,
      color=Gf.Vec3f(0.9, 0.2, 0.2),
  )


def _mutate_envmap_plus_sphere(stage: Usd.Stage) -> None:
  UsdLux.SphereLight.Get(stage, '/root/SecondarySphere').GetColorAttr().Set(
      Gf.Vec3f(0.2, 0.2, 0.9)
  )
  UsdLux.DomeLight.Get(stage, '/root/env_light').GetIntensityAttr().Set(2.5)


_DOME_AND_ENVMAP_CASES = [
    (
        'added_dome_intensity',
        'shapes/cube.usda',
        _setup_added_dome,
        _set_attr('/root/DomeLight', 'inputs:intensity', 2.0),
        0.1,
    ),
    (
        'constant_zero_intensity',
        'lights/constant.usda',
        None,
        _set_attr('/root/env_light', 'inputs:intensity', 0.0),
        0.2,
    ),
    (
        'constant_recolor',
        'lights/constant.usda',
        None,
        _set_attr('/root/env_light', 'inputs:color', Gf.Vec3f(0.1, 0.9, 0.2)),
        0.2,
    ),
    (
        'envmap_sawtooth',
        'lights/envmap.usda',
        None,
        [
            _set_attr('/root/env_light', 'inputs:intensity', 10.0),
            _set_attr('/root/env_light', 'inputs:intensity', 0.1),
        ],
        0.2,
    ),
    (
        'envmap_rotate_180',
        'lights/envmap.usda',
        None,
        _add_rotate('/root/env_light', (0.0, 0.0, 180.0)),
        0.2,
    ),
    (
        'envmap_rotate_3axis',
        'lights/envmap.usda',
        None,
        _add_rotate('/root/env_light', (45.0, -60.0, 135.0)),
        0.2,
    ),
    (
        'envmap_plus_sphere',
        'lights/envmap.usda',
        _setup_envmap_plus_sphere,
        _mutate_envmap_plus_sphere,
        0.35,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'setup', 'mutate', 'atol'),
    _DOME_AND_ENVMAP_CASES,
    ids=[c[0] for c in _DOME_AND_ENVMAP_CASES],
)
def test_dome_and_envmap_mutations(
    name: str,
    scene: str,
    setup: fuzz_helpers.StageCallback | None,
    mutate: fuzz_helpers.StageCallback | Sequence[fuzz_helpers.StageCallback],
    atol: float,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, setup=setup, output_prefix=f'fuzz_dome_{name}', atol=atol
  )


def _spot_wobble_and_cone(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Plane/Plane')
  points = np.array(mesh.GetPointsAttr().Get())
  points[0] += np.array([0.0, 0.0, 0.5])
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
  UsdLux.ShapingAPI(
      stage.GetPrimAtPath('/root/Area/Area')
  ).GetShapingConeAngleAttr().Set(20.0)


def _setup_subdiv_spot(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage, '/root/FuzzSpot', (0.0, 0.0, 0.0), intensity=50.0, cone_angle=45.0
  )


def _mutate_subdiv_spot(stage: Usd.Stage) -> None:
  mesh = UsdGeom.Mesh.Get(stage, '/root/Cube/Cube')
  points = np.array(mesh.GetPointsAttr().Get()) * 1.2
  mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(points))
  UsdLux.ShapingAPI(
      stage.GetPrimAtPath('/root/FuzzSpot')
  ).GetShapingConeAngleAttr().Set(20.0)


def _setup_two_spots_softness(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage,
      '/root/Spot1',
      (2.0, 0.0, 3.0),
      intensity=200.0,
      rot=(0.0, 35.0, 0.0),
      cone_angle=30.0,
      cone_softness=0.0,
  )
  _define_sphere_light(
      stage,
      '/root/Spot2',
      (-2.0, 0.0, 3.0),
      intensity=200.0,
      rot=(0.0, -35.0, 0.0),
      cone_angle=45.0,
      cone_softness=1.0,
  )


def _mutate_two_spots_flip_softness(stage: Usd.Stage) -> None:
  UsdLux.ShapingAPI(
      stage.GetPrimAtPath('/root/Spot1')
  ).GetShapingConeSoftnessAttr().Set(1.0)
  UsdLux.ShapingAPI(
      stage.GetPrimAtPath('/root/Spot2')
  ).GetShapingConeSoftnessAttr().Set(0.0)


def _setup_colocated_spot(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage,
      '/root/FuzzSpotColocated',
      (0.0, 0.0, 3.0),
      treat_as_point=True,
      intensity=50.0,
      rot=(0.0, 10.0, 0.0),
      cone_angle=45.0,
      cone_softness=0.0,
  )


def _mutate_colocated_spot(stage: Usd.Stage) -> None:
  UsdLux.ShapingAPI(
      stage.GetPrimAtPath('/root/Area/Area')
  ).GetShapingConeSoftnessAttr().Set(0.0)
  UsdLux.ShapingAPI(
      stage.GetPrimAtPath('/root/FuzzSpotColocated')
  ).GetShapingConeSoftnessAttr().Set(1.0)


def _setup_three_converging_spots(stage: Usd.Stage) -> None:
  for idx, (pos, rot) in enumerate(
      [
          ((2.0, 0.0, 3.0), (0.0, 35.0, 0.0)),
          ((-2.0, 0.0, 3.0), (0.0, -35.0, 0.0)),
          ((0.0, -2.0, 3.0), (35.0, 0.0, 0.0)),
      ],
      start=1,
  ):
    _define_sphere_light(
        stage,
        f'/root/Conv{idx}',
        pos,
        treat_as_point=True,
        intensity=50.0,
        rot=rot,
        cone_angle=15.0,
    )


def _mutate_three_converging_spots(stage: Usd.Stage) -> None:
  for idx in (1, 2, 3):
    UsdLux.ShapingAPI(
        stage.GetPrimAtPath(f'/root/Conv{idx}')
    ).GetShapingConeAngleAttr().Set(35.0)


_SPOT_SHAPING_CASES = [
    (
        'cone_angle_30',
        'lights/spot.usda',
        None,
        _set_attr('/root/Area/Area', 'inputs:shaping:cone:angle', 30.0),
        None,
        0.2,
    ),
    (
        'cone_angle_tight',
        'lights/spot.usda',
        None,
        _set_attr('/root/Area/Area', 'inputs:shaping:cone:angle', 5.0),
        None,
        0.25,
    ),
    (
        'cone_boundary_transition',
        'lights/spot.usda',
        None,
        [
            _set_attr('/root/Area/Area', 'inputs:shaping:cone:angle', 0.0),
            _set_attr('/root/Area/Area', 'inputs:shaping:cone:angle', 45.0),
        ],
        None,
        0.2,
    ),
    (
        'softness_extremes',
        'lights/spot.usda',
        None,
        [
            _set_attr('/root/Area/Area', 'inputs:shaping:cone:softness', 0.0),
            _set_attr('/root/Area/Area', 'inputs:shaping:cone:softness', 1.0),
        ],
        None,
        0.2,
    ),
    (
        'turned_backwards',
        'lights/spot.usda',
        None,
        _add_rotate('/root/Area', (180.0, 0.0, 0.0), 'fuzz_back'),
        None,
        0.2,
    ),
    (
        'mesh_wobble_and_cone',
        'lights/spot.usda',
        None,
        _spot_wobble_and_cone,
        None,
        0.2,
    ),
    (
        'subdiv_points_and_cone',
        'shapes/subdiv_cube.usda',
        _setup_subdiv_spot,
        _mutate_subdiv_spot,
        2,
        0.2,
    ),
    (
        'two_spots_flip_softness',
        'shapes/cube.usda',
        _setup_two_spots_softness,
        _mutate_two_spots_flip_softness,
        None,
        0.2,
    ),
    (
        'colocated_spots_softness',
        'lights/spot.usda',
        _setup_colocated_spot,
        _mutate_colocated_spot,
        None,
        0.2,
    ),
    (
        'three_converging_spots',
        'shapes/cube.usda',
        _setup_three_converging_spots,
        _mutate_three_converging_spots,
        None,
        0.2,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'setup', 'mutate', 'refine_level', 'atol'),
    _SPOT_SHAPING_CASES,
    ids=[c[0] for c in _SPOT_SHAPING_CASES],
)
def test_spot_and_shaping_mutations(
    name: str,
    scene: str,
    setup: fuzz_helpers.StageCallback | None,
    mutate: fuzz_helpers.StageCallback | Sequence[fuzz_helpers.StageCallback],
    refine_level: int | None,
    atol: float,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene,
      mutate,
      setup=setup,
      output_prefix=f'fuzz_spot_{name}',
      refine_level=refine_level,
      atol=atol,
  )


def _add_distant_light(stage: Usd.Stage) -> None:
  light = UsdLux.DistantLight.Define(stage, '/root/DistantLight')
  light.CreateIntensityAttr(3.0)
  light.CreateNormalizeAttr(True)
  light.CreateColorAttr(Gf.Vec3f(0.8, 0.9, 1.0))
  light.AddRotateXYZOp().Set((45.0, 0.0, 0.0))


def _add_rect_light(stage: Usd.Stage) -> None:
  light = UsdLux.RectLight.Define(stage, '/root/NewRectLight')
  light.CreateIntensityAttr(4.0)
  light.CreateColorAttr(Gf.Vec3f(1.0, 0.2, 0.2))
  light.CreateWidthAttr(2.0)
  light.CreateHeightAttr(1.5)
  light.AddTranslateOp().Set((0.0, -3.0, 3.0))


def _add_disk_light(stage: Usd.Stage) -> None:
  light = UsdLux.DiskLight.Define(stage, '/root/NewDiskLight')
  light.CreateIntensityAttr(5.0)
  light.CreateColorAttr(Gf.Vec3f(0.3, 0.9, 0.3))
  light.CreateRadiusAttr(1.2)
  light.AddTranslateOp().Set((2.0, 2.0, 3.0))


def _add_spot_light(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage,
      '/root/FuzzSpot',
      (3.0, 0.0, 3.0),
      treat_as_point=True,
      intensity=500.0,
      color=Gf.Vec3f(0.9, 0.9, 0.2),
      rot=(0.0, 45.0, 0.0),
      cone_angle=45.0,
      cone_softness=0.2,
  )


def _add_ten_point_lights_ring(stage: Usd.Stage) -> None:
  for i in range(10):
    theta = 2.0 * math.pi * i / 10.0
    _define_sphere_light(
        stage,
        f'/root/RingPoint_{i}',
        (3.0 * math.cos(theta), 3.0 * math.sin(theta), 3.0),
        treat_as_point=True,
        intensity=10.0,
        color=Gf.Vec3f(
            0.5 + 0.5 * math.cos(theta), 0.5 + 0.5 * math.sin(theta), 1.0
        ),
    )


def _add_five_rect_lights(stage: Usd.Stage) -> None:
  for i in range(5):
    rect = UsdLux.RectLight.Define(stage, f'/root/StressRect_{i}')
    rect.CreateWidthAttr(0.5)
    rect.CreateHeightAttr(0.5)
    rect.CreateIntensityAttr(5.0)
    rect.CreateColorAttr(Gf.Vec3f(0.2 * i, 0.8, 1.0 - 0.2 * i))
    rect.AddTranslateOp().Set((-2.0 + i * 1.0, 2.0, 2.0))


def _deactivate_and_replace_light(stage: Usd.Stage) -> None:
  stage.GetPrimAtPath('/root/Light/Light').SetActive(False)
  _define_sphere_light(
      stage,
      '/root/FreshSphereLight',
      (0.0, 3.0, 3.0),
      treat_as_point=False,
      radius=0.5,
      intensity=50.0,
      color=Gf.Vec3f(0.8, 0.8, 0.9),
  )


_DYNAMIC_LIGHT_CASES = [
    ('add_distant', 'shapes/cube.usda', _add_distant_light),
    ('add_rect', 'shapes/cube.usda', _add_rect_light),
    ('add_disk', 'shapes/cube.usda', _add_disk_light),
    ('add_spot', 'shapes/cube.usda', _add_spot_light),
    ('add_ten_point_ring', 'shapes/cube.usda', _add_ten_point_lights_ring),
    ('add_five_rects', 'lights/area.usda', _add_five_rect_lights),
    (
        'deactivate_and_replace',
        'shapes/cube.usda',
        _deactivate_and_replace_light,
    ),
]


@pytest.mark.parametrize(
    ('name', 'scene', 'mutate'),
    _DYNAMIC_LIGHT_CASES,
    ids=[c[0] for c in _DYNAMIC_LIGHT_CASES],
)
def test_dynamic_light_insertion_and_replacement(
    name: str, scene: str, mutate: fuzz_helpers.StageCallback
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      scene, mutate, output_prefix=f'fuzz_dynlight_{name}'
  )


def _setup_mixed_multilight(stage: Usd.Stage) -> None:
  UsdLux.DomeLight.Define(stage, '/root/DomeLight').CreateIntensityAttr(0.2)
  dist = UsdLux.DistantLight.Define(stage, '/root/DistantLight')
  dist.CreateIntensityAttr(1.5)
  dist.CreateNormalizeAttr(True)
  dist.AddRotateXYZOp().Set((30.0, 45.0, 0.0))


def _mutate_mixed_multilight(stage: Usd.Stage) -> None:
  UsdLux.SphereLight.Get(stage, '/root/Light/Light').GetIntensityAttr().Set(
      500.0
  )
  UsdLux.DomeLight.Get(stage, '/root/DomeLight').GetIntensityAttr().Set(0.5)
  UsdLux.DistantLight.Get(stage, '/root/DistantLight').GetColorAttr().Set(
      Gf.Vec3f(0.9, 0.8, 0.2)
  )


def _setup_two_points(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage,
      '/root/Point1',
      (3.0, 3.0, 3.0),
      treat_as_point=True,
      intensity=50.0,
  )
  _define_sphere_light(
      stage,
      '/root/Point2',
      (-3.0, -3.0, 3.0),
      treat_as_point=True,
      intensity=30.0,
      color=Gf.Vec3f(0.2, 0.9, 0.2),
  )


def _mutate_two_points(stage: Usd.Stage) -> None:
  UsdLux.SphereLight.Get(stage, '/root/Point1').GetIntensityAttr().Set(10.0)
  UsdLux.SphereLight.Get(stage, '/root/Point2').GetIntensityAttr().Set(80.0)


def _setup_two_areas(stage: Usd.Stage) -> None:
  _define_sphere_light(
      stage,
      '/root/Area1',
      (2.0, 2.0, 2.0),
      treat_as_point=False,
      radius=0.5,
      intensity=5.0,
  )
  _define_sphere_light(
      stage,
      '/root/Area2',
      (-2.0, -2.0, 2.0),
      treat_as_point=False,
      radius=0.8,
      intensity=3.0,
      color=Gf.Vec3f(0.8, 0.2, 0.2),
  )


def _mutate_two_areas(stage: Usd.Stage) -> None:
  UsdLux.SphereLight.Get(stage, '/root/Area1').GetRadiusAttr().Set(1.0)
  UsdLux.SphereLight.Get(stage, '/root/Area2').GetColorAttr().Set(
      Gf.Vec3f(0.2, 0.2, 0.9)
  )


def _setup_rgb_areas(stage: Usd.Stage) -> None:
  for name, color, pos in [
      ('LightRed', Gf.Vec3f(1, 0, 0), (2.0, 0.0, 2.0)),
      ('LightGreen', Gf.Vec3f(0, 1, 0), (-2.0, 0.0, 2.0)),
      ('LightBlue', Gf.Vec3f(0, 0, 1), (0.0, 2.0, 2.0)),
  ]:
    _define_sphere_light(
        stage,
        f'/root/{name}',
        pos,
        treat_as_point=False,
        radius=0.5,
        intensity=20.0,
        color=color,
    )


def _mutate_rgb_areas(stage: Usd.Stage) -> None:
  for name, color in [
      ('LightRed', Gf.Vec3f(0, 1, 1)),
      ('LightGreen', Gf.Vec3f(1, 0, 1)),
      ('LightBlue', Gf.Vec3f(1, 1, 0)),
  ]:
    UsdLux.SphereLight.Get(stage, f'/root/{name}').GetColorAttr().Set(color)


def _setup_distant_lattice(stage: Usd.Stage) -> None:
  for idx, rot in enumerate(
      [(90.0, 0.0, 0.0), (0.0, 90.0, 0.0), (0.0, 0.0, 90.0)], start=1
  ):
    light = UsdLux.DistantLight.Define(stage, f'/root/Dir{idx}')
    light.CreateIntensityAttr(2.0)
    light.CreateNormalizeAttr(True)
    light.CreateColorAttr(Gf.Vec3f(1.0, 1.0, 1.0))
    light.AddRotateXYZOp().Set(rot)


def _mutate_distant_lattice(stage: Usd.Stage) -> None:
  for idx, color in enumerate(
      [
          Gf.Vec3f(0.8, 0.2, 0.2),
          Gf.Vec3f(0.2, 0.8, 0.2),
          Gf.Vec3f(0.2, 0.2, 0.8),
      ],
      start=1,
  ):
    UsdLux.DistantLight.Get(stage, f'/root/Dir{idx}').GetColorAttr().Set(color)


def _setup_rainbow_points(stage: Usd.Stage) -> None:
  for idx, (color, pos) in enumerate(
      [
          (Gf.Vec3f(1, 0, 0), (3.0, 0.0, 3.0)),
          (Gf.Vec3f(0, 1, 0), (-3.0, 0.0, 3.0)),
      ],
      start=1,
  ):
    _define_sphere_light(
        stage,
        f'/root/Rain{idx}',
        pos,
        treat_as_point=True,
        intensity=50.0,
        color=color,
    )


def _mutate_rainbow_step(
    c1: Gf.Vec3f, c2: Gf.Vec3f
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdLux.SphereLight.Get(stage, '/root/Rain1').GetColorAttr().Set(c1)
    UsdLux.SphereLight.Get(stage, '/root/Rain2').GetColorAttr().Set(c2)

  return _mutate


_MULTILIGHT_CASES = [
    (
        'mixed_sphere_dome_distant',
        _setup_mixed_multilight,
        _mutate_mixed_multilight,
    ),
    ('two_point_intensities', _setup_two_points, _mutate_two_points),
    ('two_area_radius_color', _setup_two_areas, _mutate_two_areas),
    ('three_rgb_area_chroma', _setup_rgb_areas, _mutate_rgb_areas),
    ('three_distant_lattice', _setup_distant_lattice, _mutate_distant_lattice),
    (
        'two_point_rainbow',
        _setup_rainbow_points,
        [
            _mutate_rainbow_step(Gf.Vec3f(1, 1, 0), Gf.Vec3f(0, 1, 1)),
            _mutate_rainbow_step(Gf.Vec3f(1, 0, 1), Gf.Vec3f(0, 0, 1)),
        ],
    ),
]


@pytest.mark.parametrize(
    ('name', 'setup', 'mutate'),
    _MULTILIGHT_CASES,
    ids=[c[0] for c in _MULTILIGHT_CASES],
)
def test_multilight_concurrent_mutations(
    name: str,
    setup: fuzz_helpers.StageCallback,
    mutate: fuzz_helpers.StageCallback | Sequence[fuzz_helpers.StageCallback],
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/cube.usda',
      mutate,
      setup=setup,
      output_prefix=f'fuzz_multilight_{name}',
  )
