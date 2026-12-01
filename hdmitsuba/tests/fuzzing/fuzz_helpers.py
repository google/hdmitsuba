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

"""Shared helpers for Hydra incremental-update fuzzing tests."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from pxr import Usd

from hdmitsuba.tests import test_helpers
import usd_render

StageCallback = Callable[[Usd.Stage], None]


def assert_mutation_matches_offline(
    scene: str,
    mutate: StageCallback | Sequence[StageCallback],
    *,
    setup: StageCallback | None = None,
    output_prefix: str = 'fuzz',
    resolution: tuple[int, int] = (128, 128),
    spp: int = 128,
    atol: float = 0.2,
    camera_path: str | None = None,
    refine_level: int | None = None,
    expect_change: bool | Sequence[bool] = True,
    change_atol: float = 0.02,
) -> list[tuple[np.ndarray, np.ndarray]]:
  """Renders `scene`, applies mutation(s), and checks Hydra-vs-offline parity.

  Opens `scene` (reloading its root layer on exit so edits never leak across
  tests), creates render settings, renders and checks the initial state, then
  applies each callback in `mutate` to the live stage without recreating
  `RenderEngine`, asserting Hydra-vs-offline parity after every step and
  verifying the render visibly changed where expected.

  Args:
    scene: Relative path under `test_helpers.TEST_ASSETS_PATH`.
    mutate: Mutation callback or sequence of mutation callbacks.
    setup: Optional stage setup run after creating render settings and before
      the initial render.
    output_prefix: Prefix for saved debug images.
    resolution: Render resolution `(width, height)`.
    spp: Samples per pixel for both Hydra and offline renders.
    atol: Absolute tolerance passed to `assert_hydra_equal_to_offline`.
    camera_path: Optional explicit camera prim path.
    refine_level: Optional subdivision level applied to both Hydra
      (`refine_level_fallback`) and offline (`subdivision_level`).
    expect_change: Whether each mutation step must visibly change the render
      compared to the preceding step.
    change_atol: Absolute tolerance used to verify a visible change.

  Returns:
    List of `(image_hd, image_usd)` pairs: initial render followed by each
    mutation step.
  """
  # Open the asset layer directly and reload it in `finally` rather than
  # sublayering, because OpenUSD's UsdImagingDataSourceMaterial does not
  # invalidate cached networks for sublayer `over` edits on nested shaders.
  stage = Usd.Stage.Open(f'{test_helpers.TEST_ASSETS_PATH}/{scene}')
  engine: Any = None
  try:
    test_helpers.create_render_settings(stage, resolution=resolution, spp=spp)
    if setup is not None:
      setup(stage)

    engine = usd_render.RenderEngine(stage)
    configure_args: dict[str, Any] = {
        'hydra_delegate_id': 'HdMitsubaRendererPlugin',
    }
    if camera_path is not None:
      configure_args['camera_path'] = camera_path
    if refine_level is not None:
      configure_args['refine_level_fallback'] = refine_level
    engine.configure(**configure_args)

    subdivision_level = 1 if refine_level is None else refine_level
    results = [
        test_helpers.assert_hydra_equal_to_offline(
            stage,
            camera_path=camera_path,
            output_prefix=f'{output_prefix}_initial',
            spp=spp,
            atol=atol,
            engine=engine,
            subdivision_level=subdivision_level,
            refine_level_fallback=refine_level,
        )
    ]

    mutations = [mutate] if callable(mutate) else list(mutate)
    expects = (
        [expect_change] * len(mutations)
        if isinstance(expect_change, bool)
        else list(expect_change)
    )
    assert len(expects) == len(mutations)

    for step, (mutation, should_change) in enumerate(
        zip(mutations, expects), start=1
    ):
      mutation(stage)
      suffix = 'modified' if len(mutations) == 1 else f'step{step}'
      current = test_helpers.assert_hydra_equal_to_offline(
          stage,
          camera_path=camera_path,
          output_prefix=f'{output_prefix}_{suffix}',
          spp=spp,
          atol=atol,
          engine=engine,
          subdivision_level=subdivision_level,
          refine_level_fallback=refine_level,
      )
      if should_change:
        prev_hd = results[-1][0][..., :3]
        curr_hd = current[0][..., :3]
        assert not np.allclose(curr_hd, prev_hd, atol=change_atol), (
            f'{output_prefix} step {step}: mutation did not visibly change the'
            ' rendered image (max'
            f' diff={np.max(np.abs(curr_hd - prev_hd)):.4f})'
        )
      results.append(current)

    return results
  finally:
    engine = None
    stage.GetRootLayer().Reload(force=True)
