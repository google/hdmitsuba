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

"""Handles mesh processing and conversions for Mitsuba rendering."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

import mitsuba as mi
import numpy as np
from pxr import Gf
from pxr import Sdf
from pxr import Tf
from pxr import Usd
from pxr import UsdGeom
from pxr import UsdLux

from hdmitsuba import hdmitsuba_ext
from usd_mitsuba import camera
from usd_mitsuba import light
from usd_mitsuba import material
from usd_mitsuba import motion
from usd_mitsuba import util


def _to_mitsuba_mesh(
    sub: Any,
    properties: mi.Properties,
    mesh_attributes: Iterable[tuple[str, int]],
) -> mi.Mesh:
  """Creates a Mitsuba mesh from a sub-mesh object and properties.

  Args:
    sub: The `hdmitsuba_ext.SubMeshOutput` to convert.
    properties: The properties of the Mitsuba mesh.
    mesh_attributes: `(primvar name, channel count)` pairs of the primvars that
      are attached as vertex attributes. Primvars missing from `sub` are
      skipped.

  Returns:
    The Mitsuba mesh.
  """

  primvars = sub.primvars
  vertices = np.array(primvars['points'])
  faces = np.array(sub.triangles).reshape(-1, 3)
  has_vertex_normals = 'normals' in primvars
  # Without (authored or computed) normals the mesh is flat shaded. Requesting
  # face normals keeps Mitsuba from deriving smooth shading normals of its own.
  if 'face_normals' not in properties:
    properties['face_normals'] = not has_vertex_normals
  texture_coordinates = np.array(primvars['st']) if 'st' in primvars else None

  normals = mi.TensorXf()
  if has_vertex_normals and not properties['face_normals']:
    normals = mi.TensorXf(np.array(primvars['normals'], dtype=np.float32))
  texcoords = mi.TensorXf()
  if texture_coordinates is not None:
    texture_coordinates[:, 1] = 1 - texture_coordinates[:, 1]
    texcoords = mi.TensorXf(texture_coordinates.astype(np.float32))

  # The mesh fields are immutable after construction, so they all have to be
  # supplied up front.
  mi_mesh = mi.Mesh(properties)
  if unqueried := properties.unqueried():
    Tf.Warn(
        f"Unreferenced Mitsuba shape properties on '{properties.id()}':"
        f" {', '.join(unqueried)}"
    )
  mi_mesh.from_fields(
      faces=mi.TensorXu(faces.astype(np.uint32)),
      positions=mi.TensorXf(vertices.astype(np.float32)),
      normals=normals,
      texcoords=texcoords,
  )
  hdmitsuba_ext.add_mesh_attributes(mi_mesh, sub, mesh_attributes)
  return mi_mesh


def _set_plugin_properties(
    properties: mi.Properties, overrides: Mapping[str, Any]
) -> None:
  """Applies scalar parameters and instantiated child plugins onto `properties`."""
  for key, value in overrides.items():
    if not isinstance(value, dict):
      properties[key] = value
      continue
    loaded = mi.load_dict(value)
    if isinstance(loaded, list):
      for index, item in enumerate(loaded):
        properties[f'{key}_{index}'] = item
    else:
      properties[key] = loaded


def convert_mesh(
    prim: Usd.Prim,
    subdivision_level: int,
    time: Usd.TimeCode,
    sensor_bindings: Mapping[Sdf.Path, Usd.Prim],
    custom_transform: Gf.Matrix4d | None = None,
    motion_interval: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
  """Converts a mesh prim and returns a dictionary of Mitsuba scene shapes.

  Args:
    prim: The USD prim.
    subdivision_level: The subdivision level.
    time: The time code.
    sensor_bindings: Precomputed shape path -> sensor prim map.
    custom_transform: Optional transform to use instead of local-to-world.
    motion_interval: Frame-relative shutter interval `(open, close)`.

  Returns:
    A dictionary mapping Mitsuba scene object IDs to Mitsuba shape objects or
    dictionaries.
  """
  stage = prim.GetStage()
  path = prim.GetPath()
  level_primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar(
      'mitsuba:subdivision_level'
  )
  if level_primvar and (level := level_primvar.Get(time)) is not None:
    subdivision_level = level

  mesh_data = hdmitsuba_ext.extract_mesh_data(stage, path, time)
  # Faces not bound to a GeomSubset use the material of the mesh itself (an
  # empty material path).
  subprims = [
      prim if material_id.isEmpty else stage.GetPrimAtPath(material_id)
      for material_id in mesh_data.material_ids
  ]
  emitter_overrides = (
      {}
      if custom_transform is not None
      else util.sanitize_emitter_overrides(
          util.extract_nested_dict(prim, 'mitsuba:emitter:', time),
          prim.GetPath(),
      )
  )
  stripped_overrides = (
      util.strip_nested_ids(emitter_overrides)
      if len(subprims) > 1 and emitter_overrides
      else emitter_overrides
  )

  # GeomSubsets share the sidedness of their mesh.
  double_sided = UsdGeom.Mesh(prim).GetDoubleSidedAttr().Get(time)
  has_mesh_light = prim.HasAPI(UsdLux.MeshLightAPI)
  materials = [
      material.convert_mesh_material(
          subprim,
          double_sided,
          time,
          fallback_prim=prim,
          emitter_overrides=(
              None
              if has_mesh_light
              else (emitter_overrides if sub_index == 0 else stripped_overrides)
          ),
      )
      for sub_index, subprim in enumerate(subprims)
  ]

  # Emitters and sensors are only attached to top-level shapes: Mitsuba does
  # not support them on instances, so prototypes do without, and shapes
  # carrying them are not wrapped in an instance for motion blur below (they
  # render with their static transform at frame time, like area lights).
  sensor_prim = sensor_bindings.get(path)
  has_emitter_or_sensor = (
      prim.HasAPI(UsdLux.MeshLightAPI)
      or sensor_prim is not None
      or bool(emitter_overrides.get('type'))
      or any(mat.emitter is not None for mat in materials)
  )

  motion_transform = None
  if custom_transform is not None:
    world_transform = custom_transform
  elif has_emitter_or_sensor:
    world_transform = UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(time)
  else:
    samples = hdmitsuba_ext.sample_world_transform(
        prim, time, motion_interval, uniform=True
    )
    if len(samples) == 1:
      world_transform = samples[0][1]
    else:
      world_transform = Gf.Matrix4d(1.0)
      motion_transform = motion.to_mitsuba_transform(samples)

  displacements = [
      (
          mat.displacement,
          mat.requires_uv,
          mat.is_vector,
          mat.displacement_attributes,
      )
      for mat in materials
  ]
  requested_attrs = {
      name for mat in materials for name, _ in mat.mesh_attributes
  }
  sub_meshes = hdmitsuba_ext.process_mesh(
      mesh_data,
      subdivision_level,
      world_transform,
      displacements,
      requested_attrs,
  )

  if (
      custom_transform is None
      and sensor_prim is not None
      and len(sub_meshes) > 1
  ):
    Tf.Warn(
        f'The surface sensor of {prim.GetPath()} only measures its first'
        ' material subset.'
    )

  materials_by_id = {
      material_id: (subprim, mat)
      for material_id, subprim, mat in zip(
          mesh_data.material_ids, subprims, materials
      )
  }
  shape_overrides = util.extract_shape_overrides(
      prim,
      time,
      is_prototype=custom_transform is not None,
      is_multipart=len(sub_meshes) > 1,
  )
  custom_id = shape_overrides.pop('id', None)
  if len(sub_meshes) > 1:
    util.preinstantiate_shared_shape_children(shape_overrides)
  mesh_light_area = 0.0
  if custom_transform is None and prim.HasAPI(UsdLux.MeshLightAPI):
    for sub in sub_meshes:
      p = np.asarray(sub.primvars['points'], np.float64)[
          np.asarray(sub.triangles).reshape(-1, 3)
      ]
      mesh_light_area += (
          0.5
          * np.linalg.norm(
              np.cross(p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]), axis=-1
          ).sum()
      )

  visibility = util.get_ray_visibility(prim, time)
  converted_meshes = {}
  sub_shape_overrides = shape_overrides
  for i, sub in enumerate(sub_meshes):
    if i == 1:
      sub_shape_overrides = util.strip_nested_ids(shape_overrides)
    subprim, mat = materials_by_id[sub.material_id]
    props = mi.Properties()
    props['visibility'] = visibility
    if mat.interior_medium is not None:
      props['interior'] = mat.interior_medium

    if custom_transform is None:
      # MeshLightAPI takes precedence over material-driven emission. Each
      # sub-mesh needs its own emitter instance, and the world transform is
      # also the IES light frame of a mesh light.
      sub_emitter_overrides = (
          emitter_overrides if i == 0 else stripped_overrides
      )
      mesh_light_emitter = light.convert_mesh_light(
          prim,
          time,
          world_transform,
          surface_area=mesh_light_area,
          emitter_overrides=sub_emitter_overrides,
      )
      if mesh_light_emitter is not None:
        props['emitter'] = mesh_light_emitter
      elif mat.emitter is not None:
        props['emitter'] = mat.emitter
      elif sub_emitter_overrides.get('type'):
        props['emitter'] = mi.load_dict(sub_emitter_overrides)

      if sensor_prim is not None and i == 0:
        props['sensor'] = mi.load_dict(
            camera.usd_to_mitsuba(UsdGeom.Camera(sensor_prim), time=time)
        )

    _set_plugin_properties(props, sub_shape_overrides)
    if 'bsdf' not in props:
      if mat.bsdf is not None:
        props['bsdf'] = mat.bsdf
      elif 'interior' in props or 'exterior' in props:
        props['bsdf'] = mi.load_dict({'type': 'null'})

    mesh_id = (
        custom_id
        if motion_transform is None and custom_id
        else util.get_mitsuba_id(subprim)
    )
    props.set_id(mesh_id)
    converted_meshes[mesh_id] = _to_mitsuba_mesh(
        sub, props, mat.mesh_attributes
    )

  if motion_transform is not None and converted_meshes:
    return motion.wrap_in_instance(
        custom_id or util.get_mitsuba_id(prim),
        converted_meshes.values(),
        motion_transform,
    )
  return converted_meshes
