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

"""Fuzz tests for cameras, pixel filters, and irradiancemeter sensors."""

from __future__ import annotations

from collections.abc import Sequence

import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux
import pytest

from hdmitsuba.tests import test_helpers
from hdmitsuba.tests.fuzzing import fuzz_helpers
from usd_mitsuba import translator as usd_mitsuba
import usd_render


def _cam_parent_translate(stage: Usd.Stage) -> None:
  UsdGeom.Xformable.Get(stage, '/root/Camera').AddTranslateOp(
      opSuffix='fuzz_camera_move'
  ).Set((0.2, 0.2, 0.2))


def _cam_focal(value: float) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    UsdGeom.Camera.Get(stage, '/root/Camera/Camera').GetFocalLengthAttr().Set(
        value
    )

  return _mutate


def _cam_clipping_slice(stage: Usd.Stage) -> None:
  UsdGeom.Camera.Get(stage, '/root/Camera/Camera').GetClippingRangeAttr().Set(
      Gf.Vec2f(7.2, 100.0)
  )


def _cam_shift_and_clipping(stage: Usd.Stage) -> None:
  UsdGeom.Xformable.Get(stage, '/root/Camera').AddTranslateOp(
      opSuffix='fuzz_move'
  ).Set((0.1, -0.1, 0.1))
  UsdGeom.Camera.Get(stage, '/root/Camera/Camera').GetClippingRangeAttr().Set(
      Gf.Vec2f(7.2, 100.0)
  )


def _cam_apertures(
    horiz: float, vert: float, shift: tuple[float, float, float] | None = None
) -> fuzz_helpers.StageCallback:
  def _mutate(stage: Usd.Stage) -> None:
    if shift is not None:
      UsdGeom.Xformable.Get(stage, '/root/Camera').AddTranslateOp(
          opSuffix='fuzz_skew'
      ).Set(shift)
    cam = UsdGeom.Camera.Get(stage, '/root/Camera/Camera')
    cam.GetHorizontalApertureAttr().Set(horiz)
    cam.GetVerticalApertureAttr().Set(vert)

  return _mutate


def _cam_aperture_offsets(stage: Usd.Stage) -> None:
  cam = UsdGeom.Camera.Get(stage, '/root/Camera/Camera')
  cam.GetHorizontalApertureOffsetAttr().Set(0.15)
  cam.GetVerticalApertureOffsetAttr().Set(0.15)


_CAMERA_CASES = [
    ('parent_translate', _cam_parent_translate),
    ('focal_wide_to_tele', [_cam_focal(0.1), _cam_focal(3.5)]),
    ('focal_telephoto', _cam_focal(5.0)),
    ('clipping_slice', _cam_clipping_slice),
    ('shift_and_clipping', _cam_shift_and_clipping),
    ('aspect_ratio', _cam_apertures(0.5, 0.25)),
    ('asymmetrical_aperture', _cam_apertures(10.0, 0.1)),
    ('shift_and_aspect_skew', _cam_apertures(2.0, 0.5, (0.2, 0.2, 0.0))),
    ('aperture_offsets', _cam_aperture_offsets),
]


@pytest.mark.parametrize(
    ('name', 'mutate'),
    _CAMERA_CASES,
    ids=[c[0] for c in _CAMERA_CASES],
)
def test_camera_mutations(
    name: str,
    mutate: fuzz_helpers.StageCallback | Sequence[fuzz_helpers.StageCallback],
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/cube.usda',
      mutate,
      output_prefix=f'fuzz_camera_{name}',
  )


def test_dual_camera_switch() -> None:
  stage = test_helpers.open_test_stage('shapes/cube.usda')
  test_helpers.create_render_settings(stage, resolution=(128, 128), spp=128)
  orig_cam = UsdGeom.Camera.Get(stage, '/root/Camera/Camera')

  cam2 = UsdGeom.Camera.Define(stage, '/root/Camera/FuzzCam2')
  cam2.AddTranslateOp().Set((-0.5, 0.5, -0.5))
  cam2.AddRotateXOp().Set(-10.0)
  cam2.AddRotateYOp().Set(15.0)
  cam2.GetHorizontalApertureAttr().Set(
      orig_cam.GetHorizontalApertureAttr().Get()
  )
  cam2.GetVerticalApertureAttr().Set(orig_cam.GetVerticalApertureAttr().Get())
  cam2.GetFocalLengthAttr().Set(orig_cam.GetFocalLengthAttr().Get())
  cam2.GetClippingRangeAttr().Set(orig_cam.GetClippingRangeAttr().Get())

  engine = usd_render.RenderEngine(stage)
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      camera_path='/root/Camera/Camera',
  )
  hd_cam1, _ = test_helpers.assert_hydra_equal_to_offline(
      stage,
      camera_path='/root/Camera/Camera',
      output_prefix='fuzz_dual_camera_cam1',
      atol=0.1,
      engine=engine,
  )

  # Reconfigure the same engine to render the second camera and compare against
  # sensor 1 of the offline scene (both cameras stay active on the stage).
  engine.configure(
      hydra_delegate_id='HdMitsubaRendererPlugin',
      camera_path='/root/Camera/FuzzCam2',
  )
  hd_cam2 = engine.render()['color']
  scene = mi.load_dict(usd_mitsuba.convert_to_mitsuba(stage))
  usd_cam2 = np.array(mi.render(scene, sensor=1, spp=128))
  test_helpers.robust_assert_close(hd_cam2[..., :3], usd_cam2, atol=0.1)
  assert not np.allclose(hd_cam2[..., :3], hd_cam1[..., :3], atol=0.05)


def test_pixel_filter_transition() -> None:
  attr_name = 'mitsuba:sensor:film:pixel_filter:type'

  def setup(stage: Usd.Stage) -> None:
    stage.GetPrimAtPath('/root/Camera/Camera').CreateAttribute(
        attr_name, Sdf.ValueTypeNames.String
    ).Set('gaussian')

  def set_filter(filter_type: str) -> fuzz_helpers.StageCallback:
    def _mutate(stage: Usd.Stage) -> None:
      stage.GetPrimAtPath('/root/Camera/Camera').GetAttribute(attr_name).Set(
          filter_type
      )

    return _mutate

  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/cube.usda',
      [set_filter('box'), set_filter('gaussian')],
      setup=setup,
      output_prefix='fuzz_pixel_filter',
  )


def _irrad_translate_target(stage: Usd.Stage) -> None:
  UsdGeom.Xformable.Get(stage, '/root/Cube').AddTranslateOp(
      opSuffix='fuzz_trans'
  ).Set((0.5, 0.5, 0.5))


def _irrad_setup_dome(stage: Usd.Stage) -> None:
  stage.GetPrimAtPath('/root/Light/Light').SetActive(False)
  dome = UsdLux.DomeLight.Define(stage, '/root/IsoDome')
  dome.CreateIntensityAttr(2.0)


def _irrad_update_dome(stage: Usd.Stage) -> None:
  UsdLux.DomeLight.Get(stage, '/root/IsoDome').GetIntensityAttr().Set(5.0)


_IRRADIANCEMETER_CASES = [
    ('translate_target_shape', None, _irrad_translate_target),
    ('dome_light_isolation', _irrad_setup_dome, _irrad_update_dome),
]


@pytest.mark.parametrize(
    ('name', 'setup', 'mutate'),
    _IRRADIANCEMETER_CASES,
    ids=[c[0] for c in _IRRADIANCEMETER_CASES],
)
def test_irradiancemeter_mutations(
    name: str,
    setup: fuzz_helpers.StageCallback | None,
    mutate: fuzz_helpers.StageCallback,
) -> None:
  fuzz_helpers.assert_mutation_matches_offline(
      'shapes/irradiancemeter.usda',
      mutate,
      setup=setup,
      output_prefix=f'fuzz_irradiancemeter_{name}',
  )
