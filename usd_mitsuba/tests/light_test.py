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

"""Tests for light translation."""

from __future__ import annotations

import os

import drjit as dr
import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
from pxr import UsdShade
import pytest

from usd_mitsuba import light
from usd_mitsuba import translator

_IES_PATH = os.path.abspath(
    'hdmitsuba/test_assets/lights/textures/ies/step.ies'
)


def _create_stage_with_light(
    light_type: (
        type[UsdLux.BoundableLightBase] | type[UsdLux.NonboundableLightBase]
    ),
    name: str = 'light',
) -> tuple[Usd.Stage, Usd.Prim]:
  stage = Usd.Stage.CreateInMemory()
  light_prim = light_type.Define(stage, Sdf.Path(f'/{name}'))
  return stage, light_prim.GetPrim()


def test_distant_light():
  stage, prim = _create_stage_with_light(UsdLux.DistantLight)
  usd_light = UsdLux.DistantLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.5, 0.25))
  usd_light.GetIntensityAttr().Set(2.0)
  usd_light.GetExposureAttr().Set(2.0)  # 2.0 * 2^2 = 8.0 intensity
  usd_light.GetAngleAttr().Set(1.5)
  transform_api = UsdGeom.Xformable(prim)
  transform_api.AddRotateXOp().Set(90.0)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'directional'
  assert emitter_dict['angle'] == pytest.approx(1.5)
  # The radiance times the solid angle of the cone of half-angle 0.75 deg.
  cos_theta = np.cos(np.radians(0.75))
  np.testing.assert_allclose(
      emitter_dict['irradiance']['value'],
      mi.ScalarColor3f(8.0, 4.0, 2.0) * 2.0 * np.pi * (1.0 - cos_theta),
      rtol=1e-5,
  )
  # `normalize` divides the radiance by pi sin^2(theta).
  usd_light.GetNormalizeAttr().Set(True)
  np.testing.assert_allclose(
      light.convert_light(prim)['irradiance']['value'],
      mi.ScalarColor3f(8.0, 4.0, 2.0) * 2.0 / (1.0 + cos_theta),
      rtol=1e-5,
  )

  # Check transform: USD default direction is -Z, while Mitsuba directional
  # emitter points along +Z. The translation rotates by 180 degrees around X.
  # With the added 90 degrees rotation around X in USD, the final direction in
  # Mitsuba should point along +Y.
  to_world = emitter_dict['to_world']
  direction = to_world @ mi.ScalarVector3f(0, 0, 1)
  np.testing.assert_allclose(direction, mi.ScalarVector3f(0, 1, 0), atol=1e-6)


def test_light_diffuse_and_color_temperature():
  stage, prim = _create_stage_with_light(UsdLux.DomeLight)
  usd_light = UsdLux.DomeLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.5, 0.25))
  usd_light.GetIntensityAttr().Set(2.0)
  usd_light.GetDiffuseAttr().Set(0.5)
  usd_light.GetEnableColorTemperatureAttr().Set(True)
  usd_light.GetColorTemperatureAttr().Set(3000.0)

  emitter_dict = light.convert_light(prim)

  np.testing.assert_allclose(
      emitter_dict['radiance']['value'],
      mi.ScalarColor3f(1.0, 0.5, 0.25)
      * mi.ScalarColor3f(*UsdLux.BlackbodyTemperatureAsRgb(3000.0)),
      rtol=1e-6,
  )


def test_dome_light_constant():
  stage, prim = _create_stage_with_light(UsdLux.DomeLight)
  usd_light = UsdLux.DomeLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(0.5, 0.5, 0.5))
  usd_light.GetIntensityAttr().Set(1.5)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'constant'
  np.testing.assert_allclose(
      emitter_dict['radiance']['value'],
      mi.ScalarColor3f(0.75, 0.75, 0.75),
      atol=1e-6,
  )


@pytest.mark.parametrize(
    ('texture_name', 'expected_size'),
    [
        ('envmap.png', None),
        ('envmap_1x1.png', (1, 1)),
    ],
)
def test_dome_light_textured(
    texture_name: str, expected_size: tuple[int, int] | None
):
  path = os.path.abspath(
      f'hdmitsuba/test_assets/lights/textures/{texture_name}'
  )
  stage, prim = _create_stage_with_light(UsdLux.DomeLight)
  usd_light = UsdLux.DomeLight(prim)
  usd_light.GetTextureFileAttr().Set(Sdf.AssetPath(path))
  usd_light.GetIntensityAttr().Set(2.5)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'envmap'
  assert 'bitmap' in emitter_dict
  if expected_size is not None:
    bitmap = emitter_dict['bitmap']
    assert (bitmap.width(), bitmap.height()) == expected_size
  assert emitter_dict['scale'] == 2.5
  assert mi.load_dict(emitter_dict) is not None


# Area of a unit sphere scaled by (2, 0.5, 1), with hdEmbree's approximation.
_ELLIPSOID_AREA = 4.0 * np.pi * ((1.0 + 2.0**1.6 + 0.5**1.6) / 3.0) ** (1 / 1.6)


@pytest.mark.parametrize(
    'radius, scale, expected_intensity',
    [
        (0.0, 2.0, 10.0),
        (0.1, 1.0, 10.0 * np.pi * 0.1**2),
        (0.1, 2.0, 10.0 * np.pi * 0.2**2),
        (1.0, (2.0, 0.5, 1.0), 10.0 * 0.25 * _ELLIPSOID_AREA),
    ],
)
def test_sphere_light_point(radius, scale, expected_intensity):
  stage, prim = _create_stage_with_light(UsdLux.SphereLight)
  usd_light = UsdLux.SphereLight(prim)
  usd_light.AddScaleOp().Set(Gf.Vec3f(scale))
  usd_light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
  usd_light.GetIntensityAttr().Set(10.0)
  usd_light.GetRadiusAttr().Set(radius)
  usd_light.GetTreatAsPointAttr().Set(True)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'point'
  np.testing.assert_allclose(
      emitter_dict['intensity']['value'],
      mi.ScalarColor3f(expected_intensity),
      rtol=1e-6,
  )


def test_sphere_light_point_normalized():
  stage, prim = _create_stage_with_light(UsdLux.SphereLight)
  usd_light = UsdLux.SphereLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(1.0, 1.0, 1.0))
  usd_light.GetIntensityAttr().Set(10.0)
  usd_light.GetRadiusAttr().Set(0.0)
  usd_light.GetNormalizeAttr().Set(True)  # Should multiply by 0.25 for point

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'point'
  np.testing.assert_allclose(
      emitter_dict['intensity']['value'], mi.ScalarColor3f(2.5, 2.5, 2.5)
  )


def test_sphere_light_spot():
  stage, prim = _create_stage_with_light(UsdLux.SphereLight)
  usd_light = UsdLux.SphereLight(prim)
  usd_light.GetRadiusAttr().Set(0.0)
  usd_light.GetIntensityAttr().Set(5.0)
  shaping_api = UsdLux.ShapingAPI.Apply(prim)
  shaping_api.GetShapingConeAngleAttr().Set(45.0)
  shaping_api.GetShapingConeSoftnessAttr().Set(0.1)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'spot'
  np.testing.assert_allclose(
      emitter_dict['intensity']['value'], mi.ScalarColor3f(5.0, 5.0, 5.0)
  )
  assert emitter_dict['cutoff_angle'] == 45.0
  # beam_width = cone_angle * (1 - softness) = 45 * 0.9 = 40.5
  assert abs(emitter_dict['beam_width'] - 40.5) < 1e-6


def test_sphere_light_area():
  stage, prim = _create_stage_with_light(UsdLux.SphereLight)
  usd_light = UsdLux.SphereLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(1.0, 0.0, 0.0))
  usd_light.GetIntensityAttr().Set(5.0)
  usd_light.GetRadiusAttr().Set(2.0)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'sphere'
  assert emitter_dict['bsdf'] == {'type': 'null'}
  # Radius should scale the to_world transform
  scale = emitter_dict['to_world'] @ mi.ScalarVector3f(1, 0, 0)
  assert abs(dr.norm(scale) - 2.0) < 1e-6
  np.testing.assert_allclose(
      emitter_dict['emitter']['radiance']['value'],
      mi.ScalarColor3f(5.0, 0.0, 0.0),
  )

  # With normalize=True, radiance is divided by 4 * pi * radius^2.
  usd_light.GetNormalizeAttr().Set(True)
  normalized = light.convert_light(prim)
  assert normalized['type'] == 'sphere'
  np.testing.assert_allclose(
      normalized['emitter']['radiance']['value'],
      mi.ScalarColor3f(5.0 / (4 * dr.pi * 4), 0.0, 0.0),
      atol=1e-5,
  )


def test_rect_light():
  stage, prim = _create_stage_with_light(UsdLux.RectLight)
  usd_light = UsdLux.RectLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(0.0, 1.0, 0.0))
  usd_light.GetIntensityAttr().Set(3.0)
  usd_light.GetWidthAttr().Set(2.0)
  usd_light.GetHeightAttr().Set(4.0)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'rectangle'
  assert emitter_dict['bsdf'] == {'type': 'null'}
  # Width/Height should scale the to_world transform (by half width/height)
  to_world = emitter_dict['to_world']
  sx = dr.norm(to_world @ mi.ScalarVector3f(1, 0, 0))
  sy = dr.norm(to_world @ mi.ScalarVector3f(0, 1, 0))
  assert abs(sx - 1.0) < 1e-6  # 0.5 * 2.0
  assert abs(sy - 2.0) < 1e-6  # 0.5 * 4.0
  np.testing.assert_allclose(
      emitter_dict['emitter']['radiance']['value'],
      mi.ScalarColor3f(0.0, 3.0, 0.0),
  )

  # With normalize=True, radiance is divided by area (2 * 4 = 8).
  usd_light.GetNormalizeAttr().Set(True)
  normalized = light.convert_light(prim)
  assert normalized['type'] == 'rectangle'
  np.testing.assert_allclose(
      normalized['emitter']['radiance']['value'],
      mi.ScalarColor3f(0.0, 0.375, 0.0),
  )


@pytest.mark.parametrize(
    'light_type, expected_area',
    [
        (UsdLux.DiskLight, np.pi * 2.0 * 0.5),
        (UsdLux.SphereLight, _ELLIPSOID_AREA),
    ],
)
def test_light_normalized_non_uniform_scale(light_type, expected_area):
  stage, prim = _create_stage_with_light(light_type)
  usd_light = light_type(prim)
  usd_light.AddScaleOp().Set(Gf.Vec3f(2.0, 0.5, 1.0))
  usd_light.GetRadiusAttr().Set(1.0)
  usd_light.GetNormalizeAttr().Set(True)

  emitter_dict = light.convert_light(prim)

  np.testing.assert_allclose(
      emitter_dict['emitter']['radiance']['value'],
      mi.ScalarColor3f(1.0 / expected_area),
      rtol=1e-5,
  )


def test_disk_light():
  stage, prim = _create_stage_with_light(UsdLux.DiskLight)
  usd_light = UsdLux.DiskLight(prim)
  usd_light.GetColorAttr().Set(Gf.Vec3f(0.0, 0.0, 1.0))
  usd_light.GetIntensityAttr().Set(4.0)
  usd_light.GetRadiusAttr().Set(3.0)

  emitter_dict = light.convert_light(prim)

  assert emitter_dict['type'] == 'disk'
  assert emitter_dict['bsdf'] == {'type': 'null'}
  to_world = emitter_dict['to_world']
  sx = dr.norm(to_world @ mi.ScalarVector3f(1, 0, 0))
  assert abs(sx - 3.0) < 1e-6
  np.testing.assert_allclose(
      emitter_dict['emitter']['radiance']['value'],
      mi.ScalarColor3f(0.0, 0.0, 4.0),
  )

  # With normalize=True, radiance is divided by area (pi * 3^2 = 9 * pi).
  usd_light.GetNormalizeAttr().Set(True)
  normalized = light.convert_light(prim)
  assert normalized['type'] == 'disk'
  np.testing.assert_allclose(
      normalized['emitter']['radiance']['value'],
      mi.ScalarColor3f(0.0, 0.0, 4.0 / (9 * dr.pi)),
  )


def test_ies_profile_unresolved():
  _, prim = _create_stage_with_light(UsdLux.SphereLight)
  UsdLux.ShapingAPI.Apply(prim).GetShapingIesFileAttr().Set(
      Sdf.AssetPath('does_not_exist.ies')
  )

  with pytest.raises(ValueError, match='Could not resolve IES file'):
    light.convert_light(prim)


@pytest.mark.parametrize('light_type', [UsdLux.DomeLight, UsdLux.DistantLight])
def test_ies_profile_ignored_on_non_positional_lights(light_type):
  _, prim = _create_stage_with_light(light_type)
  UsdLux.ShapingAPI.Apply(prim).GetShapingIesFileAttr().Set(
      Sdf.AssetPath(_IES_PATH)
  )

  assert light.convert_light(prim)['type'] != 'ies'


@pytest.mark.parametrize(
    ('light_type', 'treat_as_point'),
    [
        (UsdLux.DiskLight, False),
        (UsdLux.RectLight, False),
        (UsdLux.SphereLight, False),
        (UsdLux.SphereLight, True),
    ],
)
def test_ies_light(light_type, treat_as_point):
  _, prim = _create_stage_with_light(light_type)
  if treat_as_point:
    UsdLux.SphereLight(prim).GetTreatAsPointAttr().Set(True)
  shaping_api = UsdLux.ShapingAPI.Apply(prim)
  shaping_api.GetShapingIesFileAttr().Set(Sdf.AssetPath(_IES_PATH))
  shaping_api.GetShapingIesAngleScaleAttr().Set(0.5)
  shaping_api.GetShapingIesNormalizeAttr().Set(True)

  emitter_dict = light.convert_light(prim)
  ies_dict = emitter_dict if treat_as_point else emitter_dict['emitter']

  assert ies_dict['type'] == 'ies'
  assert ies_dict['filename'] == _IES_PATH
  assert ies_dict['angle_scale'] == pytest.approx(0.5)
  assert ies_dict['normalize'] is True
  # The ShapingAPI cone angle (90 deg by default) still applies to point
  # lights, as in hdEmbree.
  assert ies_dict['nested_emitter']['type'] == (
      'spot' if treat_as_point else 'area'
  )
  # The `ies` emitter's +Y and +Z axes map onto USD's -Y and -Z.
  for axis, expected in (([0, 1, 0], [0, -1, 0]), ([0, 0, 1], [0, 0, -1])):
    mapped = np.array(ies_dict['to_world'] @ mi.ScalarVector3f(axis))
    np.testing.assert_allclose(mapped, expected, atol=1e-6)
  mi.load_dict(emitter_dict)


@pytest.mark.parametrize(
    'light_type, default_vis, override_vis',
    [
        (UsdLux.SphereLight, 'secondary', 'all'),
        (UsdLux.RectLight, 'secondary', 'all'),
        (UsdLux.DiskLight, 'secondary', 'all'),
        (UsdLux.DomeLight, None, 'secondary'),
    ],
)
def test_light_mitsuba_visibility(light_type, default_vis, override_vis):
  stage, prim = _create_stage_with_light(light_type)
  assert light.convert_light(prim).get('visibility') == default_vis
  prim.CreateAttribute('mitsuba:visibility', Sdf.ValueTypeNames.String).Set(
      override_vis
  )
  emitter_dict = light.convert_light(prim)
  assert emitter_dict['visibility'] == override_vis
  mi.load_dict(emitter_dict)


@pytest.mark.parametrize(
    ('shaping_mode', 'attrs', 'expected_type', 'expected_radiance'),
    [
        (
            'none',
            (
                (
                    'mitsuba:emitter:radiance:type',
                    Sdf.ValueTypeNames.String,
                    'rgb',
                ),
                (
                    'mitsuba:emitter:radiance:value',
                    Sdf.ValueTypeNames.Color3f,
                    Gf.Vec3f(12.0, 6.0, 3.0),
                ),
            ),
            'area',
            [12.0, 6.0, 3.0],
        ),
        (
            'none',
            (
                (
                    'mitsuba:emitter:type',
                    Sdf.ValueTypeNames.String,
                    'directionalarea',
                ),
            ),
            'directionalarea',
            None,
        ),
        (
            'active_ies',
            (
                ('mitsuba:emitter:type', Sdf.ValueTypeNames.String, 'ies'),
                (
                    'mitsuba:emitter:nested_emitter:type',
                    Sdf.ValueTypeNames.String,
                    'directionalarea',
                ),
            ),
            'directionalarea',
            None,
        ),
        (
            'inactive_api',
            (
                ('mitsuba:emitter:type', Sdf.ValueTypeNames.String, 'ies'),
                (
                    'mitsuba:emitter:nested_emitter:type',
                    Sdf.ValueTypeNames.String,
                    'area',
                ),
            ),
            'area',
            None,
        ),
    ],
)
def test_rect_light_emitter_overrides_skip_unused_texture(
    shaping_mode, attrs, expected_type, expected_radiance
):
  _, prim = _create_stage_with_light(UsdLux.RectLight)
  UsdLux.RectLight(prim).GetTextureFileAttr().Set(
      Sdf.AssetPath('does_not_exist.exr')
  )
  if shaping_mode == 'active_ies':
    UsdLux.ShapingAPI.Apply(prim).GetShapingIesFileAttr().Set(
        Sdf.AssetPath(_IES_PATH)
    )
  elif shaping_mode == 'inactive_api':
    UsdLux.ShapingAPI.Apply(prim).CreateShapingConeAngleAttr(180.0)
  for name, type_name, value in attrs:
    prim.CreateAttribute(name, type_name).Set(value)

  emitter_dict = light.convert_light(prim)
  assert emitter_dict['type'] == 'rectangle'
  emitter = emitter_dict['emitter']
  if shaping_mode != 'none':
    assert emitter['type'] == 'ies'
    emitter = emitter['nested_emitter']
  assert emitter['type'] == expected_type
  if expected_radiance is not None:
    np.testing.assert_allclose(emitter['radiance']['value'], expected_radiance)
  mi.load_dict(emitter_dict)


def test_rect_light_shaping_attr_without_api_loads_texture():
  texture_path = os.path.abspath(
      'hdmitsuba/test_assets/lights/textures/envmap_1x1.png'
  )
  _, prim = _create_stage_with_light(UsdLux.RectLight)
  UsdLux.RectLight(prim).GetTextureFileAttr().Set(Sdf.AssetPath(texture_path))
  # Author shaping IES attribute directly without applying `ShapingAPI`.
  prim.CreateAttribute('inputs:shaping:ies:file', Sdf.ValueTypeNames.Asset).Set(
      Sdf.AssetPath(_IES_PATH)
  )
  prim.CreateAttribute('mitsuba:emitter:type', Sdf.ValueTypeNames.String).Set(
      'ies'
  )
  prim.CreateAttribute(
      'mitsuba:emitter:angle_scale', Sdf.ValueTypeNames.Float
  ).Set(0.8)

  emitter_dict = light.convert_light(prim)
  ies_dict = emitter_dict['emitter']
  assert ies_dict['type'] == 'ies'
  assert ies_dict['nested_emitter']['radiance']['type'] == 'math'
  assert ies_dict['angle_scale'] == pytest.approx(0.8)
  mi.load_dict(emitter_dict)


@pytest.mark.parametrize(
    ('emitter_type', 'rotate_x', 'expected_dir', 'cutoff_angle'),
    [
        ('spot', 0.0, [0.0, 0.0, -1.0], 25.0),
        ('projector', 90.0, [0.0, 1.0, 0.0], None),
    ],
)
def test_point_light_type_override_preserves_transform(
    emitter_type, rotate_x, expected_dir, cutoff_angle
):
  _, prim = _create_stage_with_light(UsdLux.SphereLight)
  UsdLux.SphereLight(prim).GetTreatAsPointAttr().Set(True)
  if rotate_x:
    UsdGeom.Xformable(prim).AddRotateXOp().Set(rotate_x)
  prim.CreateAttribute('mitsuba:emitter:type', Sdf.ValueTypeNames.String).Set(
      emitter_type
  )
  if cutoff_angle is not None:
    prim.CreateAttribute(
        'mitsuba:emitter:cutoff_angle', Sdf.ValueTypeNames.Float
    ).Set(cutoff_angle)

  emitter_dict = light.convert_light(prim)
  assert emitter_dict['type'] == emitter_type
  if cutoff_angle is not None:
    assert emitter_dict['cutoff_angle'] == cutoff_angle
  np.testing.assert_allclose(
      emitter_dict['to_world'] @ mi.ScalarVector3f(0, 0, 1),
      expected_dir,
      atol=1e-6,
  )
  mi.load_dict(emitter_dict)


def test_ies_light_explicit_emitter_overrides():
  _, prim = _create_stage_with_light(UsdLux.DiskLight)
  UsdLux.ShapingAPI.Apply(prim).GetShapingIesFileAttr().Set(
      Sdf.AssetPath(_IES_PATH)
  )
  prim.CreateAttribute('mitsuba:emitter:type', Sdf.ValueTypeNames.String).Set(
      'ies'
  )
  prim.CreateAttribute(
      'mitsuba:emitter:angle_scale', Sdf.ValueTypeNames.Float
  ).Set(0.8)

  emitter_dict = light.convert_light(prim)
  ies_dict = emitter_dict['emitter']
  assert ies_dict['type'] == 'ies'
  assert ies_dict['nested_emitter']['type'] == 'area'
  assert ies_dict['angle_scale'] == pytest.approx(0.8)
  mi.load_dict(emitter_dict)


def test_dome_light_emitter_filename_without_texture_attr():
  envmap_path = os.path.abspath(
      'hdmitsuba/test_assets/lights/textures/envmap.png'
  )
  _, prim = _create_stage_with_light(UsdLux.DomeLight)
  prim.CreateAttribute(
      'mitsuba:emitter:filename', Sdf.ValueTypeNames.Asset
  ).Set(Sdf.AssetPath(envmap_path))
  emitter_dict = light.convert_light(prim)
  assert emitter_dict['type'] == 'envmap'
  assert emitter_dict['filename'] == envmap_path
  mi.load_dict(emitter_dict)


def test_emissive_material_with_mesh_light_api_and_ies_override():
  stage = Usd.Stage.CreateInMemory()
  usd_material = UsdShade.Material.Define(stage, '/Material')
  shader = UsdShade.Shader.Define(stage, '/Material/Surface')
  shader.CreateIdAttr('UsdPreviewSurface')
  shader.CreateInput('emissiveColor', Sdf.ValueTypeNames.Color3f).Set(
      Gf.Vec3f(1.0, 0.0, 0.0)
  )
  usd_material.CreateSurfaceOutput().ConnectToSource(
      shader.CreateOutput('surface', Sdf.ValueTypeNames.Token)
  )

  def _define_quad(path: str) -> Usd.Prim:
    quad = UsdGeom.Mesh.Define(stage, path)
    quad.GetPointsAttr().Set([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
    quad.GetFaceVertexCountsAttr().Set([4])
    quad.GetFaceVertexIndicesAttr().Set([0, 1, 2, 3])
    UsdShade.MaterialBindingAPI.Apply(quad.GetPrim()).Bind(usd_material)
    return quad.GetPrim()

  mesh_prim = _define_quad('/Mesh')
  UsdLux.MeshLightAPI.Apply(mesh_prim)
  UsdLux.ShapingAPI.Apply(mesh_prim).GetShapingIesFileAttr().Set(
      Sdf.AssetPath(_IES_PATH)
  )
  mesh_prim.CreateAttribute(
      'mitsuba:emitter:type', Sdf.ValueTypeNames.String
  ).Set('ies')
  mesh_prim.CreateAttribute(
      'mitsuba:emitter:angle_scale', Sdf.ValueTypeNames.Float
  ).Set(0.5)

  proto_prim = _define_quad('/Prototypes/Proto/Mesh')
  proto_prim.CreateAttribute(
      'mitsuba:emitter:type', Sdf.ValueTypeNames.String
  ).Set('ies')
  instancer = UsdGeom.PointInstancer.Define(stage, '/Instancer')
  instancer.GetPrototypesRel().SetTargets([Sdf.Path('/Prototypes/Proto')])
  instancer.GetPositionsAttr().Set([Gf.Vec3f(2.0, 0.0, 0.0)])
  instancer.GetProtoIndicesAttr().Set([0])

  scene_dict = translator.convert_to_mitsuba(stage)
  emitter = scene_dict['_Mesh'].emitter()
  assert emitter.class_name() == 'IesEmitter'
  params = mi.traverse(emitter)
  np.testing.assert_allclose(params['angle_scale'], 0.5)
  np.testing.assert_allclose(
      params['nested_emitter.radiance.value'], mi.Color3f(1.0, 1.0, 1.0)
  )
  assert not scene_dict['proto_group__Instancer_0']['shape_0'].is_emitter()
  scene = mi.load_dict(scene_dict)
  assert len(scene.emitters()) == 1


def test_ies_point_light_nested_emitter_overrides_preserve_transform():
  _, prim = _create_stage_with_light(UsdLux.SphereLight)
  UsdLux.SphereLight(prim).GetTreatAsPointAttr().Set(True)
  UsdGeom.Xformable(prim).AddTranslateOp().Set((0.0, 5.0, 0.0))
  shaping = UsdLux.ShapingAPI.Apply(prim)
  shaping.GetShapingIesFileAttr().Set(Sdf.AssetPath(_IES_PATH))
  shaping.GetShapingConeAngleAttr().Set(90.0)
  prim.CreateAttribute('mitsuba:emitter:type', Sdf.ValueTypeNames.String).Set(
      'ies'
  )
  prim.CreateAttribute(
      'mitsuba:emitter:nested_emitter:type', Sdf.ValueTypeNames.String
  ).Set('point')

  emitter_dict = light.convert_light(prim)
  assert emitter_dict['type'] == 'ies'
  nested = emitter_dict['nested_emitter']
  assert nested['type'] == 'point'
  np.testing.assert_allclose(
      nested['to_world'] @ mi.ScalarPoint3f(0, 0, 0),
      [0.0, 5.0, 0.0],
      atol=1e-6,
  )
  mi.load_dict(emitter_dict)

  prim.CreateAttribute(
      'mitsuba:emitter:nested_emitter:position', Sdf.ValueTypeNames.Point3f
  ).Set(Gf.Vec3f(1.0, 2.0, 3.0))
  positioned_dict = light.convert_light(prim)
  nested_after = positioned_dict['nested_emitter']
  assert 'position' not in nested_after
  np.testing.assert_allclose(
      nested_after['to_world'] @ mi.ScalarPoint3f(0, 0, 0),
      [0.0, 5.0, 0.0],
      atol=1e-6,
  )
  mi.load_dict(positioned_dict)


def test_emitter_transform_overrides_stripped_preserving_nested_texture():
  _, prim = _create_stage_with_light(UsdLux.RectLight)
  UsdGeom.Xformable(prim).AddTranslateOp().Set((1.0, 2.0, 3.0))
  prim.CreateAttribute(
      'mitsuba:emitter:to_world', Sdf.ValueTypeNames.Matrix4d
  ).Set(Gf.Matrix4d(1.0))
  prim.CreateAttribute(
      'mitsuba:emitter:direction', Sdf.ValueTypeNames.Vector3f
  ).Set(Gf.Vec3f(0.0, 1.0, 0.0))
  prim.CreateAttribute(
      'mitsuba:emitter:origin', Sdf.ValueTypeNames.Point3f
  ).Set(Gf.Vec3f(9.0, 9.0, 9.0))
  prim.CreateAttribute(
      'mitsuba:emitter:position', Sdf.ValueTypeNames.Point3f
  ).Set(Gf.Vec3f(4.0, 5.0, 6.0))
  prim.CreateAttribute(
      'mitsuba:emitter:radiance:type', Sdf.ValueTypeNames.String
  ).Set('checkerboard')
  prim.CreateAttribute(
      'mitsuba:emitter:radiance:to_world', Sdf.ValueTypeNames.Matrix4d
  ).Set(Gf.Matrix4d(1.0).SetScale((2.0, 2.0, 1.0)))

  emitter_dict = light.convert_light(prim)
  emitter = emitter_dict['emitter']
  for key in ('to_world', 'direction', 'origin', 'position'):
    assert key not in emitter
  assert 'to_world' in emitter['radiance']
  np.testing.assert_allclose(
      emitter_dict['to_world'] @ mi.ScalarPoint3f(0, 0, 0),
      [1.0, 2.0, 3.0],
      atol=1e-6,
  )
  # `checkerboard` uses `to_uv`; drop the dummy nested `to_world` before load.
  del emitter['radiance']['to_world']
  mi.load_dict(emitter_dict)


def test_cylinder_emitter_strips_duplicate_ids_on_caps():
  stage = Usd.Stage.CreateInMemory()
  cyl = UsdGeom.Cylinder.Define(stage, '/Cyl').GetPrim()
  cyl.CreateAttribute('mitsuba:emitter:type', Sdf.ValueTypeNames.String).Set(
      'area'
  )
  cyl.CreateAttribute('mitsuba:emitter:id', Sdf.ValueTypeNames.String).Set(
      'cyl_emitter'
  )
  scene_dict = translator.convert_to_mitsuba(stage)
  assert scene_dict['_Cyl_body']['emitter']['id'] == 'cyl_emitter'
  assert 'id' not in scene_dict['_Cyl_cap_top']['emitter']
  assert 'id' not in scene_dict['_Cyl_cap_bottom']['emitter']
  mi.load_dict(scene_dict)


def test_rect_light_shape_overrides():
  _, prim = _create_stage_with_light(UsdLux.RectLight)
  UsdLux.RectLight(prim).GetColorAttr().Set(Gf.Vec3f(1.0, 0.0, 0.0))
  prim.CreateAttribute(
      'mitsuba:shape:flip_normals', Sdf.ValueTypeNames.Bool
  ).Set(True)
  prim.CreateAttribute('mitsuba:shape:id', Sdf.ValueTypeNames.String).Set(
      'hero_rect_light'
  )
  # Unsupported `mitsuba:shape:emitter:*` is warned and ignored in favor of
  # `mitsuba:emitter:*`.
  prim.CreateAttribute(
      'mitsuba:shape:emitter:type', Sdf.ValueTypeNames.String
  ).Set('area')
  prim.CreateAttribute(
      'mitsuba:shape:emitter:twosided', Sdf.ValueTypeNames.Bool
  ).Set(True)

  emitter_dict = light.convert_light(prim)
  assert emitter_dict['type'] == 'rectangle'
  assert emitter_dict['flip_normals']
  assert emitter_dict['id'] == 'hero_rect_light'
  assert 'twosided' not in emitter_dict['emitter']
  np.testing.assert_allclose(
      emitter_dict['emitter']['radiance']['value'],
      mi.ScalarColor3f(1.0, 0.0, 0.0),
  )
  shape = mi.load_dict(emitter_dict)
  assert shape.id() == 'hero_rect_light'


@pytest.mark.parametrize(
    ('up_axis', 'pole_axis', 'expected_pole'),
    [
        (UsdGeom.Tokens.y, UsdLux.Tokens.scene, [0, 1, 0]),
        (UsdGeom.Tokens.z, UsdLux.Tokens.scene, [0, 0, 1]),
        (UsdGeom.Tokens.z, UsdLux.Tokens.Y, [0, 1, 0]),
        (UsdGeom.Tokens.y, UsdLux.Tokens.Z, [0, 0, 1]),
    ],
)
def test_dome_light_1_pole_axis(up_axis, pole_axis, expected_pole):
  path = os.path.abspath('hdmitsuba/test_assets/lights/textures/envmap.png')
  stage, prim = _create_stage_with_light(UsdLux.DomeLight_1)
  UsdGeom.SetStageUpAxis(stage, up_axis)
  dome = UsdLux.DomeLight_1(prim)
  dome.GetTextureFileAttr().Set(Sdf.AssetPath(path))
  dome.GetPoleAxisAttr().Set(pole_axis)

  emitter_dict = light.convert_light(prim)
  assert emitter_dict['type'] == 'envmap'
  mapped_pole = emitter_dict['to_world'] @ mi.ScalarVector3f(0, 1, 0)
  np.testing.assert_allclose(mapped_pole, expected_pole, atol=1e-6)


def test_dome_light_1_pole_axis_composes_before_prim_transform():
  path = os.path.abspath('hdmitsuba/test_assets/lights/textures/envmap.png')
  stage, prim = _create_stage_with_light(UsdLux.DomeLight_1)
  dome = UsdLux.DomeLight_1(prim)
  dome.GetTextureFileAttr().Set(Sdf.AssetPath(path))
  dome.GetPoleAxisAttr().Set(UsdLux.Tokens.Z)
  UsdGeom.Xformable(prim).AddRotateZOp().Set(90.0)

  to_world = light.convert_light(prim)['to_world']
  np.testing.assert_allclose(
      to_world @ mi.ScalarVector3f(0, 1, 0), [0, 0, 1], atol=1e-6
  )
  np.testing.assert_allclose(
      to_world @ mi.ScalarVector3f(1, 0, 0), [0, 1, 0], atol=1e-6
  )


def test_portal_light():
  stage, prim = _create_stage_with_light(UsdLux.PortalLight)
  portal = UsdLux.PortalLight(prim)
  portal.GetWidthAttr().Set(4.0)
  portal.GetHeightAttr().Set(2.0)
  portal.AddScaleOp().Set(Gf.Vec3f(1.5, 0.5, 1.0))

  emitter_dict = light.convert_light(prim)
  assert set(emitter_dict) == {'type', 'to_world'}
  assert emitter_dict['type'] == 'portal'
  # Half-size scaled by prim scale, with USD -Z flipped to Mitsuba +Z.
  np.testing.assert_allclose(
      emitter_dict['to_world'].matrix,
      np.diag([3.0, -0.5, -1.0, 1.0]),
      atol=1e-6,
  )
  assert mi.load_dict(emitter_dict).is_portal()
