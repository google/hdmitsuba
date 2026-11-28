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

"""Utilities for transformation motion blur."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from typing import Any

import mitsuba as mi
from pxr import Gf
from pxr import Usd
from pxr import UsdGeom

from hdmitsuba import hdmitsuba_ext
from usd_mitsuba import util


def get_shutter_interval(
    camera: UsdGeom.Camera, time: Usd.TimeCode
) -> tuple[float, float]:
  """Returns the camera shutter interval, or (0, 0) if motion blur is off."""
  open_time = camera.GetShutterOpenAttr().Get(time)
  close_time = camera.GetShutterCloseAttr().Get(time)
  return (open_time, close_time) if close_time > open_time else (0.0, 0.0)


def get_motion_interval(
    stage: Usd.Stage, time: Usd.TimeCode
) -> tuple[float, float]:
  """Returns the union of all active camera shutter intervals, or (0, 0)."""
  shutters = [
      s
      for prim in stage.Traverse(Usd.TraverseInstanceProxies())
      if prim.IsA(UsdGeom.Camera)
      and (s := get_shutter_interval(UsdGeom.Camera(prim), time)) != (0.0, 0.0)
  ]
  if not shutters:
    return (0.0, 0.0)
  opens, closes = zip(*shutters)
  return (min(opens), max(closes))


def sample_world_transform(
    prim: Usd.Prim,
    time: Usd.TimeCode,
    interval: tuple[float, float],
    transform_fn: Callable[
        [Gf.Matrix4d], mi.ScalarTransform4f
    ] = util.to_mitsuba_transform,
    uniform: bool = False,
) -> mi.ScalarTransform4f | mi.AnimatedTransform4f:
  """Samples `prim`'s world transform over `interval` as a static or animated transform.

  Args:
    prim: The USD prim whose world transform to sample.
    time: The frame time code.
    interval: Frame-relative shutter interval `(open, close)`.
    transform_fn: Function converting each sampled `Gf.Matrix4d` to Mitsuba.
    uniform: Whether to resample onto uniformly spaced keyframes.

  Returns:
    A static `mi.ScalarTransform4f` or an `mi.AnimatedTransform4f`.
  """
  return to_mitsuba_transform(
      hdmitsuba_ext.sample_world_transform(prim, time, interval, uniform),
      transform_fn,
  )


def to_mitsuba_transform(
    samples: Sequence[tuple[float, Gf.Matrix4d]],
    transform_fn: Callable[
        [Gf.Matrix4d], mi.ScalarTransform4f
    ] = util.to_mitsuba_transform,
) -> mi.ScalarTransform4f | mi.AnimatedTransform4f:
  """Converts sampled `(time, matrix)` pairs to a static or animated transform.

  Args:
    samples: Frame-relative shutter offsets and world matrices, as returned by
      `hdmitsuba_ext.sample_world_transform` or
      `hdmitsuba_ext.sample_point_instancer_transforms`.
    transform_fn: Function converting each sampled `Gf.Matrix4d` to Mitsuba.

  Returns:
    An `mi.ScalarTransform4f` if all converted samples match, else an
    `mi.AnimatedTransform4f`.
  """
  keyframes = [(t, transform_fn(m)) for t, m in samples]
  if all(m == keyframes[0][1] for _, m in keyframes[1:]):
    return keyframes[0][1]
  return mi.AnimatedTransform4f(keyframes)


def wrap_in_instance(
    prim_id: str,
    shapes: Iterable[Any],
    to_world: mi.AnimatedTransform4f | mi.ScalarTransform4f,
) -> dict[str, Any]:
  """Wraps `shapes` in a Mitsuba `shapegroup` and `instance`.

  Args:
    prim_id: The Mitsuba ID for the instance.
    shapes: The prototype shapes or dictionaries to group.
    to_world: The (possibly animated) instance-to-world transform.

  Returns:
    A dictionary containing the `shapegroup` and `instance` entries.
  """
  group_id = f'proto_group_{prim_id}'
  return {
      group_id: {
          'type': 'shapegroup',
          **{f'shape_{i}': s for i, s in enumerate(shapes)},
      },
      prim_id: {
          'type': 'instance',
          'shapegroup': {'type': 'ref', 'id': group_id},
          'to_world': to_world,
      },
  }
