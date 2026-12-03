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

"""Shared utility functions for Mitsuba rendering."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import drjit as dr
import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Tf
from pxr import Usd
from pxr import UsdGeom
from pxr import Vt


def get_mitsuba_id(prim: Usd.Prim) -> str:
  """Converts a USD prim's path to a Mitsuba scene dictionary key.

  Args:
    prim: The USD prim.

  Returns:
    A valid Mitsuba scene object ID.
  """
  return str(prim.GetPath()).replace('/', '_').replace('.', '_')


_VECTOR_ROLE_NAMES = frozenset({
    Sdf.ValueRoleNames.Point,
    Sdf.ValueRoleNames.Vector,
    Sdf.ValueRoleNames.Normal,
})


def _normalize_nested_dict(node: dict[str, Any]) -> None:
  """Normalizes nested dict entries for `mi.load_dict` compatibility."""
  for key, value in list(node.items()):
    if isinstance(value, dict):
      if value.get('type') == 'vector' and 'value' in value:
        node[key] = tuple(value['value'])
      elif value.get('type') == 'spectrum' and 'value' in value:
        spec_val = value['value']
        if isinstance(spec_val, str):
          raw = spec_val.strip()
          if ':' in raw:
            pairs = []
            for item in raw.replace(',', ' ').split():
              wavelength_str, weight_str = item.split(':', 1)
              pairs.append((float(wavelength_str), float(weight_str)))
            value['value'] = pairs
          elif raw:
            value['value'] = float(raw)
        elif isinstance(spec_val, (Vt.Vec2fArray, Vt.Vec2dArray)):
          value['value'] = [(float(p[0]), float(p[1])) for p in spec_val]
      else:
        _normalize_nested_dict(value)


def extract_nested_dict(
    prim: Usd.Prim,
    prefix: str,
    time: Usd.TimeCode = Usd.TimeCode.Default(),
) -> dict[str, Any]:
  """Parses all attributes starting with the given prefix into a dictionary.

  For example, if the prefix is 'mitsuba:integrator:', then all attributes
  starting with that prefix will be parsed into a nested dictionary with the
  structure defined by the attribute names. Concretely, the following USD
  attributes:

    mitsuba:integrator:type = "path"
    mitsuba:integrator:max_depth = 10
    mitsuba:integrator:rr_depth = 0

  result in a Python dictionary of the form:

    {
      'type': 'path',
      'max_depth': 10,
      'rr_depth': 0,
    }


  Args:
    prim: The USD prim to parse.
    prefix: The prefix to match the attribute names against.
    time: The time code to evaluate the attributes at.

  Returns:
    A dictionary of attributes matching the prefix.
  """
  result = {}
  for prop in prim.GetAuthoredPropertiesInNamespace(prefix):
    if not isinstance(prop, Usd.Attribute) or not prop.HasAuthoredValue():
      continue
    value: Any = prop.Get(time)
    if value is None or isinstance(value, Sdf.ValueBlock):
      continue
    if isinstance(value, Sdf.AssetPath):
      value = value.resolvedPath or value.path
    name = prop.GetName()
    key_parts = name[len(prefix) :].split(':')
    if any(not part for part in key_parts):
      continue
    leaf = key_parts[-1]
    if leaf in ('type', 'id'):
      if not isinstance(value, str) or not value:
        continue
    current_level = result
    for part in key_parts[:-1]:
      if not isinstance(current_level.get(part), dict):
        current_level[part] = {}
      current_level = current_level[part]
    if leaf not in ('type', 'id') and isinstance(current_level.get(leaf), dict):
      continue
    if isinstance(value, (Gf.Vec3f, Gf.Vec3d)):
      if prop.GetRoleName() in _VECTOR_ROLE_NAMES:
        value = tuple(value)
      else:
        value = mi.scalar_rgb.ScalarColor3f(*value)
    elif isinstance(value, (Gf.Vec4f, Gf.Vec4d)):
      value = mi.scalar_rgb.ScalarColor3f(*value[:3])
    elif isinstance(value, (Gf.Matrix3f, Gf.Matrix3d)):
      value = mi.scalar_rgb.ScalarAffineTransform3f(
          mi.scalar_rgb.ScalarMatrix3f(np.array(value, dtype=np.float32).T)
      )
    elif isinstance(value, (Gf.Matrix4f, Gf.Matrix4d)):
      value = mi.scalar_rgb.ScalarAffineTransform4f(
          mi.scalar_rgb.ScalarMatrix4f(np.array(value, dtype=np.float32).T)
      )
    elif isinstance(value, (Vt.FloatArray, Vt.DoubleArray)):
      if not value:
        continue
      value = ','.join(str(x) for x in value)
    current_level[leaf] = value
  _normalize_nested_dict(result)
  return result


def deep_merge_dict(base: dict[str, Any], overrides: dict[str, Any]) -> None:
  """Recursively merges `overrides` into `base` in place.

  Nested dictionaries with differing `'type'` values are replaced rather than
  merged.

  Args:
    base: Target dictionary to update in place.
    overrides: Dictionary of override entries to merge into `base`.
  """
  for key, value in overrides.items():
    base_value = base.get(key)
    if (
        isinstance(value, dict)
        and isinstance(base_value, dict)
        and (
            'type' not in value
            or 'type' not in base_value
            or value['type'] == base_value['type']
        )
    ):
      deep_merge_dict(base_value, value)
    elif isinstance(value, dict):
      base[key] = {}
      deep_merge_dict(base[key], value)
    else:
      base[key] = value


def parse_ray_visibility(value: str | None, fallback: str | None) -> str | None:
  """Validates the value of a `mitsuba:visibility` attribute or primvar.

  Mirrors `ParseMitsubaVisibility` in hdmitsuba/utils.h.

  Args:
    value: The authored value, if any.
    fallback: The value to return if `value` is not authored or invalid.

  Returns:
    The Mitsuba ray visibility ("all", "primary", "secondary" or "hidden"), or
    `fallback`.
  """
  if not value:
    return fallback
  if value not in ('all', 'primary', 'secondary', 'hidden'):
    Tf.Warn(
        f"Ignoring invalid mitsuba:visibility '{value}', expected"
        ' "all", "primary", "secondary" or "hidden".'
    )
    return fallback
  return value


def get_ray_visibility(
    prim: Usd.Prim, time: Usd.TimeCode = Usd.TimeCode.Default()
) -> str:
  """Returns the Mitsuba ray visibility of a shape.

  Args:
    prim: The USD shape prim.
    time: The time code to evaluate the primvar at.

  Returns:
    The value of the (inherited) `primvars:mitsuba:visibility` primvar ("all",
    "primary", "secondary" or "hidden"), or "all" if it is not authored or
    invalid.
  """
  primvar = UsdGeom.PrimvarsAPI(prim).FindPrimvarWithInheritance(
      'mitsuba:visibility'
  )
  return (
      parse_ray_visibility(primvar.Get(time) if primvar else None, None)
      or 'all'
  )


def get_world_transform(
    prim: Usd.Prim, time: Usd.TimeCode = Usd.TimeCode.Default()
) -> mi.ScalarTransform4f:
  """Computes the Mitsuba world transform from a USD prim.

  Args:
    prim: The USD prim to compute the world transform for.
    time: The time code to evaluate the transform at.

  Returns:
    The Mitsuba world transform as a `ScalarTransform4f`.
  """
  return to_mitsuba_transform(
      UsdGeom.Imageable(prim).ComputeLocalToWorldTransform(time)
  )


def to_mitsuba_transform(matrix: Gf.Matrix4d) -> mi.ScalarTransform4f:
  """Converts a USD (row-vector) matrix to a Mitsuba transform.

  Args:
    matrix: The USD matrix.

  Returns:
    The Mitsuba transform.
  """
  return mi.ScalarTransform4f(np.array(matrix, dtype=np.float32).T)


def remove_scale_from_transform(
    transform: mi.ScalarTransform4f,
) -> mi.ScalarTransform4f:
  """Strips scale and shear from `transform`, keeping rotation and translation.

  Args:
    transform: The Mitsuba transform.

  Returns:
    The transform with unit scale and no shear.
  """
  if not transform.has_scale():
    return transform
  _, rotation, translation = dr.transform_decompose(transform.matrix)
  return mi.ScalarTransform4f(
      dr.transform_compose(mi.ScalarMatrix3f(1.0), rotation, translation)
  )


def get_implicit_surface_parts(
    prim: Usd.Prim, time: Usd.TimeCode
) -> dict[str, dict[str, Any]]:
  """Returns the native Mitsuba shapes of an implicit surface in object space.

  Args:
    prim: The cube, plane, sphere or cylinder prim.
    time: The time code to evaluate the prim at.

  Returns:
    The shape dictionaries by ID suffix, empty if `prim` is none of the above.
  """
  if prim.IsA(UsdGeom.Cube):
    size = UsdGeom.Cube(prim).GetSizeAttr().Get(time)
    return {
        '': {
            'type': 'cube',
            'to_world': mi.ScalarTransform4f().scale(0.5 * size),
        }
    }
  if prim.IsA(UsdGeom.Plane):
    plane = UsdGeom.Plane(prim)
    width = plane.GetWidthAttr().Get(time)
    length = plane.GetLengthAttr().Get(time)
    return {
        '': {
            'type': 'rectangle',
            'to_world': (
                mi.ScalarTransform4f().scale(
                    mi.ScalarVector3f(width * 0.5, length * 0.5, 1)
                )
            ),
        }
    }
  if prim.IsA(UsdGeom.Sphere):
    radius = UsdGeom.Sphere(prim).GetRadiusAttr().Get(time)
    return {
        '': {'type': 'sphere', 'to_world': mi.ScalarTransform4f().scale(radius)}
    }
  if prim.IsA(UsdGeom.Cylinder_1):
    cylinder = UsdGeom.Cylinder_1(prim)
    radius = cylinder.GetRadiusBottomAttr().Get(time)
    if cylinder.GetRadiusTopAttr().Get(time) != radius:
      Tf.Warn(
          f'Cylinder {prim.GetPath()} has differing top and bottom radii,'
          ' which is not supported. Rendering it with its bottom radius.'
      )
  elif prim.IsA(UsdGeom.Cylinder):
    cylinder = UsdGeom.Cylinder(prim)
    radius = cylinder.GetRadiusAttr().Get(time)
  else:
    return {}
  height = cylinder.GetHeightAttr().Get(time)
  # Rotates the Z-aligned Mitsuba shapes onto the spine axis.
  axis = {
      UsdGeom.Tokens.x: mi.ScalarTransform4f(
          [[0, 0, 1, 0], [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 0, 1]]
      ),
      UsdGeom.Tokens.y: mi.ScalarTransform4f(
          [[0, 1, 0, 0], [0, 0, 1, 0], [1, 0, 0, 0], [0, 0, 0, 1]]
      ),
      UsdGeom.Tokens.z: mi.ScalarTransform4f(),
  }[cylinder.GetAxisAttr().Get(time)]
  top = axis.translate([0, 0, 0.5 * height])
  bottom = axis.translate([0, 0, -0.5 * height])
  return {
      'body': {
          'type': 'cylinder',
          'to_world': bottom.scale([radius, radius, height]),
      },
      'cap_top': {'type': 'disk', 'to_world': top.scale([radius, radius, 1])},
      'cap_bottom': {
          'type': 'disk',
          'to_world': bottom.scale([radius, radius, 1]),
          'flip_normals': True,
      },
  }


def strip_nested_ids(spec: dict[str, Any]) -> dict[str, Any]:
  """Returns a copy of `spec` with all nested `'id'` keys removed.

  Args:
    spec: Nested Mitsuba plugin dictionary.

  Returns:
    A copy of `spec` with `'id'` keys stripped recursively.
  """
  return {
      key: strip_nested_ids(child) if isinstance(child, dict) else child
      for key, child in spec.items()
      if key != 'id'
  }


_UNSUPPORTED_SHAPE_KEYS = (
    ('type', 'native UsdGeom schemas'),
    ('to_world', 'USD xformOps'),
    ('emitter', 'mitsuba:emitter:*'),
    ('sensor', 'UsdGeomCamera with mitsuba:sensor:shape'),
)
_IMPLICIT_SURFACE_GEOMETRY_KEYS = ('radius', 'center', 'p0', 'p1')


def sanitize_shape_overrides(
    overrides: Mapping[str, Any],
    prim_path: Any,
    *,
    is_prototype: bool = False,
    is_multipart: bool = False,
    is_implicit_surface: bool = False,
) -> dict[str, Any]:
  """Strips unsupported `mitsuba:shape:*` keys with warnings.

  Args:
    overrides: Parsed `mitsuba:shape:` override dictionary.
    prim_path: USD prim path used in diagnostic warnings.
    is_prototype: Whether the shape is an instancer prototype.
    is_multipart: Whether the shape expands into multiple Mitsuba shapes.
    is_implicit_surface: Whether the shape is an analytic/implicit surface.

  Returns:
    A sanitized copy of `overrides`.
  """
  sanitized = dict(overrides)
  for key, alternative in _UNSUPPORTED_SHAPE_KEYS:
    if key in sanitized:
      Tf.Warn(
          f"Ignoring unsupported mitsuba:shape:{key} on '{prim_path}';"
          f' use {alternative} instead.'
      )
      sanitized.pop(key)
  if is_implicit_surface:
    for key in _IMPLICIT_SURFACE_GEOMETRY_KEYS:
      if key in sanitized:
        Tf.Warn(
            f"Ignoring unsupported mitsuba:shape:{key} on '{prim_path}';"
            ' use native UsdGeomSphere/UsdGeomCylinder attributes instead.'
        )
        sanitized.pop(key)
  if is_prototype or is_multipart:
    sanitized.pop('id', None)
  return sanitized


def merge_shape_overrides(
    shape_dict: dict[str, Any], shape_overrides: Mapping[str, Any]
) -> None:
  """Applies `mitsuba:shape:*` overrides onto `shape_dict` in place.

  Args:
    shape_dict: Target Mitsuba shape dictionary to update in place.
    shape_overrides: Sanitized `mitsuba:shape:*` override dictionary.
  """
  for key, value in shape_overrides.items():
    if isinstance(value, dict) and not value.get('type'):
      Tf.Warn(
          f"Missing 'type' attribute for nested Mitsuba plugin '{key}';"
          ' skipping.'
      )
      continue
    shape_dict[key] = value


def preinstantiate_shared_shape_children(
    shape_overrides: dict[str, Any],
) -> None:
  """Pre-instantiates shareable `bsdf`/`interior`/`exterior` plugins in place.

  Args:
    shape_overrides: Sanitized `mitsuba:shape:*` override dictionary.
  """
  for key in ('bsdf', 'interior', 'exterior'):
    child = shape_overrides.get(key)
    if not isinstance(child, dict):
      continue
    if not child.get('type'):
      Tf.Warn(
          f"Missing 'type' attribute for nested Mitsuba plugin '{key}';"
          ' skipping.'
      )
      shape_overrides.pop(key)
      continue
    shape_overrides[key] = mi.load_dict(child)


def apply_implicit_surface_overrides(
    prim: Usd.Prim,
    parts: dict[str, dict[str, Any]],
    time: Usd.TimeCode,
    shape_overrides: Mapping[str, Any],
    bsdf: mi.BSDF | None,
    interior_medium: mi.Medium | None,
) -> None:
  """Applies `mitsuba:shape:*` overrides, visibility, and BSDF defaults.

  Args:
    prim: The USD implicit surface prim.
    parts: Implicit surface part dictionaries from `get_implicit_surface_parts`.
    time: The time code to evaluate visibility at.
    shape_overrides: Sanitized `mitsuba:shape:` overrides.
    bsdf: Converted material BSDF, if any.
    interior_medium: Converted interior medium, if any.
  """
  overrides = dict(shape_overrides)
  extra_flip_normals = bool(overrides.pop('flip_normals', False))
  if len(parts) > 1:
    preinstantiate_shared_shape_children(overrides)
  visibility = get_ray_visibility(prim, time)
  part_overrides = overrides
  for part_index, part in enumerate(parts.values()):
    if part_index == 1:
      part_overrides = strip_nested_ids(overrides)
    part['visibility'] = visibility
    if extra_flip_normals:
      part['flip_normals'] = not part.get('flip_normals', False)
    if interior_medium is not None:
      part['interior'] = interior_medium
    merge_shape_overrides(part, part_overrides)
    if 'bsdf' not in part:
      if bsdf is not None:
        part['bsdf'] = bsdf
      elif 'interior' in part or 'exterior' in part:
        part['bsdf'] = {'type': 'null'}
      elif 'emitter' in part:
        part['bsdf'] = {'type': 'diffuse', 'reflectance': 0.0}
