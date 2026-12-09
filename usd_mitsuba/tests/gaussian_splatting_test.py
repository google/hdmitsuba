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

from __future__ import annotations

import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Usd
from pxr import UsdVol
from pxr import Vt
import pytest

from hdmitsuba import hdmitsuba_ext
from usd_mitsuba import gaussian_splatting
from usd_mitsuba import translator
from usd_mitsuba import util


def test_convert_gaussian_splats():
  stage = Usd.Stage.CreateInMemory()
  prim = stage.DefinePrim('/World/Splat', 'ParticleField3DGaussianSplat')
  usd_splat = UsdVol.ParticleField3DGaussianSplat(prim)

  positions = Vt.Vec3fArray([Gf.Vec3f(1.0, 2.0, 3.0), Gf.Vec3f(4.0, 5.0, 6.0)])
  scales = Vt.Vec3fArray([Gf.Vec3f(0.1, 0.2, 0.3), Gf.Vec3f(0.4, 0.5, 0.6)])
  orientations = Vt.QuatfArray(
      [Gf.Quatf(1.0, 0, 0, 0), Gf.Quatf(0.7071, 0, 0.7071, 0)]
  )
  opacities = Vt.FloatArray([0.8, 0.9])
  sh_coeffs = Vt.Vec3fArray([Gf.Vec3f(1.0, 0.5, 0.2), Gf.Vec3f(0.1, 0.2, 0.3)])

  usd_splat.GetPositionsAttr().Set(positions)
  usd_splat.GetScalesAttr().Set(scales)
  usd_splat.GetOrientationsAttr().Set(orientations)
  usd_splat.GetOpacitiesAttr().Set(opacities)
  usd_splat.GetRadianceSphericalHarmonicsDegreeAttr().Set(0)
  usd_splat.GetRadianceSphericalHarmonicsCoefficientsAttr().Set(sh_coeffs)

  splat_id = util.get_mitsuba_id(prim)
  res = gaussian_splatting.convert_gaussian_splats(prim, Usd.TimeCode.Default())
  assert splat_id in res
  splats_dict = res[splat_id]
  assert splats_dict['type'] == 'ellipsoidsmesh'
  assert splats_dict['extent_adaptive_clamping'] is True
  assert np.allclose(
      np.array(splats_dict['centers']), [[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]
  )
  assert np.allclose(
      np.array(splats_dict['scales']), [[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]
  )
  assert np.allclose(np.array(splats_dict['opacities']), [[0.8], [0.9]])
  assert splats_dict['sh_coeffs'].shape == (2, 3)

  # Test full stage conversion
  scene_dict = translator.convert_to_mitsuba(stage)
  assert splat_id in scene_dict


@pytest.mark.parametrize('degree', [-2, 10])
def test_convert_gaussian_splats_unsupported_sh_degree(degree: int):
  stage = Usd.Stage.CreateInMemory()
  prim = stage.DefinePrim('/World/Splat', 'ParticleField3DGaussianSplat')
  usd_splat = UsdVol.ParticleField3DGaussianSplat(prim)
  usd_splat.GetPositionsAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0.0)] * 2))
  usd_splat.GetScalesAttr().Set(Vt.Vec3fArray([Gf.Vec3f(0.1)] * 2))
  usd_splat.GetOrientationsAttr().Set(Vt.QuatfArray([Gf.Quatf(1.0)] * 2))
  usd_splat.GetOpacitiesAttr().Set(Vt.FloatArray([0.5] * 2))
  usd_splat.GetRadianceSphericalHarmonicsDegreeAttr().Set(degree)
  # A coefficient count that matches `(degree + 1)^2` per splat.
  usd_splat.GetRadianceSphericalHarmonicsCoefficientsAttr().Set(
      Vt.Vec3fArray([Gf.Vec3f(0.2, 0.4, 0.6)] * (2 * (degree + 1) ** 2))
  )

  res = gaussian_splatting.convert_gaussian_splats(prim, Usd.TimeCode.Default())
  np.testing.assert_array_equal(
      np.array(res[util.get_mitsuba_id(prim)]['sh_coeffs']), np.ones((2, 3))
  )


@pytest.mark.parametrize('degree', [-1, 10])
def test_rotate_sh_coefficients_unsupported_degree(degree: int):
  with pytest.raises(ValueError, match='Unsupported SH degree'):
    hdmitsuba_ext.rotate_sh_coefficients(
        Vt.Vec3fArray(), degree, Gf.Quatf(1.0), False
    )


def test_convert_gaussian_splats_adaptive_clamping_and_opacity_floor():
  stage = Usd.Stage.CreateInMemory()
  prim = stage.DefinePrim('/World/Splat', 'ParticleField3DGaussianSplat')
  usd_splat = UsdVol.ParticleField3DGaussianSplat(prim)

  positions = Vt.Vec3fArray([
      Gf.Vec3f(0.0, 0.0, 0.0),
      Gf.Vec3f(1.0, 0.0, 0.0),
      Gf.Vec3f(2.0, 0.0, 0.0),
      Gf.Vec3f(3.0, 0.0, 0.0),
  ])
  scales = Vt.Vec3fArray([Gf.Vec3f(0.1, 0.1, 0.1)] * 4)
  orientations = Vt.QuatfArray([Gf.Quatf(1.0, 0, 0, 0)] * 4)
  opacities = Vt.FloatArray([0.0, 0.005, 0.01, 0.8])

  usd_splat.GetPositionsAttr().Set(positions)
  usd_splat.GetScalesAttr().Set(scales)
  usd_splat.GetOrientationsAttr().Set(orientations)
  usd_splat.GetOpacitiesAttr().Set(opacities)

  splat_id = util.get_mitsuba_id(prim)
  res = gaussian_splatting.convert_gaussian_splats(prim, Usd.TimeCode.Default())
  splats_dict = res[splat_id]
  assert splats_dict['extent_adaptive_clamping'] is True
  assert np.allclose(
      np.array(splats_dict['opacities']),
      [[0.0101], [0.0101], [0.0101], [0.8]],
  )

  # Verify loading into Mitsuba produces no NaNs in mesh vertices
  shape = mi.load_dict(splats_dict)
  params = mi.traverse(shape)
  assert not np.any(np.isnan(np.array(params['data'])))
