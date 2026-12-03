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
from pxr import Sdf
from pxr import Usd
from pxr import UsdGeom
from pxr import Vt

from usd_mitsuba import translator


def _create_quad_mesh(stage: Usd.Stage, path: str) -> UsdGeom.Mesh:
  mesh = UsdGeom.Mesh.Define(stage, Sdf.Path(path))
  mesh.GetPointsAttr().Set(
      Vt.Vec3fArray([
          Gf.Vec3f(-1, -1, 0),
          Gf.Vec3f(1, -1, 0),
          Gf.Vec3f(1, 1, 0),
          Gf.Vec3f(-1, 1, 0),
      ])
  )
  mesh.GetFaceVertexCountsAttr().Set(Vt.IntArray([4]))
  mesh.GetFaceVertexIndicesAttr().Set(Vt.IntArray([0, 1, 2, 3]))
  return mesh


def test_translate_point_instancer():
  stage = Usd.Stage.CreateInMemory()

  # Create prototype
  _create_quad_mesh(stage, "/root/Prototypes/ProtoQuad")

  # Create instancer
  instancer = UsdGeom.PointInstancer.Define(stage, "/root/Instancer")
  instancer.GetPrototypesRel().SetTargets(
      [Sdf.Path("/root/Prototypes/ProtoQuad")]
  )

  positions = Vt.Vec3fArray([Gf.Vec3f(-2.0, 0.5, 0), Gf.Vec3f(2.0, -0.5, 0)])
  proto_indices = Vt.IntArray([0, 0])
  instancer.GetPositionsAttr().Set(positions)
  instancer.GetProtoIndicesAttr().Set(proto_indices)

  # Translate
  scene_dict = translator.convert_to_mitsuba(stage)

  # Verify shapegroup exists
  group_id = "proto_group__root_Instancer_0"
  assert group_id in scene_dict
  group = scene_dict[group_id]
  assert group["type"] == "shapegroup"
  assert "shape_0" in group
  assert isinstance(group["shape_0"], mi.Mesh)

  # Verify prototype mesh is NOT at top level
  assert "_root_Prototypes_ProtoQuad" not in scene_dict

  # Verify instances exist
  inst0_id = "instance__root_Instancer_0_0"
  assert inst0_id in scene_dict
  inst0 = scene_dict[inst0_id]
  assert inst0["type"] == "instance"
  assert inst0["shapegroup"]["id"] == group_id

  # Verify transform of instance 0
  expected_trans0 = mi.ScalarTransform4f().translate([-2.0, 0.5, 0.0])
  np.testing.assert_allclose(
      inst0["to_world"].matrix, expected_trans0.matrix, atol=1e-6
  )

  inst1_id = "instance__root_Instancer_0_1"
  assert inst1_id in scene_dict
  inst1 = scene_dict[inst1_id]
  assert inst1["type"] == "instance"
  assert inst1["shapegroup"]["id"] == group_id

  # Verify transform of instance 1
  expected_trans1 = mi.ScalarTransform4f().translate([2.0, -0.5, 0.0])
  np.testing.assert_allclose(
      inst1["to_world"].matrix, expected_trans1.matrix, atol=1e-6
  )

  # Verify we can load the scene (at least the geometry part)
  # We need to add a dummy integrator to make it a valid scene if we load it.
  # But convert_to_mitsuba already adds default integrator/sensor if they are in stage.
  # Since they are not, it might have default integrator.
  # Let's try loading it.
  scene = mi.load_dict(scene_dict)
  assert scene is not None


def test_translate_native_instancing():
  stage = Usd.Stage.CreateInMemory()

  _create_quad_mesh(stage, "/Prototypes/Chair/Seat")
  seat_prim = stage.GetPrimAtPath("/Prototypes/Chair/Seat")
  seat_xform = UsdGeom.Xformable(seat_prim)
  seat_xform.AddTranslateOp().Set(Gf.Vec3f(0, 0.5, 0))

  instance1 = UsdGeom.Xform.Define(stage, "/World/ChairInstance1")
  instance1.GetPrim().SetInstanceable(True)
  instance1.GetPrim().GetReferences().AddInternalReference(
      Sdf.Path("/Prototypes/Chair")
  )
  instance1.AddTranslateOp().Set(Gf.Vec3f(0, 0, 0))

  instance2 = UsdGeom.Xform.Define(stage, "/World/ChairInstance2")
  instance2.GetPrim().SetInstanceable(True)
  instance2.GetPrim().GetReferences().AddInternalReference(
      Sdf.Path("/Prototypes/Chair")
  )
  instance2.AddTranslateOp().Set(Gf.Vec3f(2.0, 0, 0))

  # Deactivate the prototypes scope
  prototypes_prim = stage.GetPrimAtPath("/Prototypes")
  prototypes_prim.SetActive(False)

  scene_dict = translator.convert_to_mitsuba(stage)

  mesh1_id = "_World_ChairInstance1_Seat"
  mesh2_id = "_World_ChairInstance2_Seat"

  assert mesh1_id in scene_dict
  assert mesh2_id in scene_dict
  mesh1 = scene_dict[mesh1_id]
  mesh2 = scene_dict[mesh2_id]
  assert isinstance(mesh1, mi.Mesh)
  assert isinstance(mesh2, mi.Mesh)

  params1 = mi.traverse(mesh1)
  positions1 = np.array(params1["positions"]).reshape(-1, 3)
  centroid1 = np.mean(positions1, axis=0)

  params2 = mi.traverse(mesh2)
  positions2 = np.array(params2["positions"]).reshape(-1, 3)
  centroid2 = np.mean(positions2, axis=0)

  np.testing.assert_allclose(centroid1, [0.0, 0.5, 0.0], atol=1e-6)
  np.testing.assert_allclose(centroid2, [2.0, 0.5, 0.0], atol=1e-6)

  scene = mi.load_dict(scene_dict)
  assert scene is not None


def test_translate_animated_mesh_and_point_instancer():
  stage = Usd.Stage.CreateInMemory()

  camera = UsdGeom.Camera.Define(stage, "/root/Camera")
  camera.GetShutterOpenAttr().Set(-0.5)
  camera.GetShutterCloseAttr().Set(0.5)

  _create_quad_mesh(stage, "/root/StaticQuad")
  for shape in (
      _create_quad_mesh(stage, "/root/AnimatedQuad"),
      UsdGeom.Cube.Define(stage, "/root/AnimatedCube"),
  ):
    op = shape.AddTranslateOp()
    op.Set((-1.0, 0.0, 0.0), 0.0)
    op.Set((1.0, 0.0, 0.0), 1.0)

  _create_quad_mesh(stage, "/root/Prototypes/ProtoQuad")
  instancer = UsdGeom.PointInstancer.Define(stage, "/root/Instancer")
  instancer.GetPrototypesRel().SetTargets(["/root/Prototypes/ProtoQuad"])
  instancer.GetProtoIndicesAttr().Set([0, 0])
  instancer.GetPositionsAttr().Set([(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)], 0.0)
  instancer.GetPositionsAttr().Set([(-2.0, 1.0, 0.0), (2.0, -1.0, 0.0)], 1.0)

  scene_dict = translator.convert_to_mitsuba(stage, time=Usd.TimeCode(0.5))

  assert isinstance(scene_dict["_root_StaticQuad"], mi.Mesh)
  for prim_id in ("_root_AnimatedQuad", "_root_AnimatedCube"):
    assert scene_dict[f"proto_group_{prim_id}"]["type"] == "shapegroup"
    assert isinstance(scene_dict[prim_id]["to_world"], mi.AnimatedTransform4f)
  for i in (0, 1):
    assert isinstance(
        scene_dict[f"instance__root_Instancer_0_{i}"]["to_world"],
        mi.AnimatedTransform4f,
    )
  mi.load_dict(scene_dict)


def test_point_instancer_and_implicit_shape_overrides():
  stage = Usd.Stage.CreateInMemory()

  # Cylinder with shared BSDF ID, flip_normals, and rejected radius/type/to_world
  # keys.
  cyl = UsdGeom.Cylinder.Define(stage, "/root/Cylinder")
  cyl_prim = cyl.GetPrim()
  cyl_prim.CreateAttribute("mitsuba:shape:id", Sdf.ValueTypeNames.String).Set(
      "ignored_multipart_id"
  )
  cyl_prim.CreateAttribute(
      "mitsuba:shape:flip_normals", Sdf.ValueTypeNames.Bool
  ).Set(True)
  cyl_prim.CreateAttribute(
      "mitsuba:shape:bsdf:type", Sdf.ValueTypeNames.String
  ).Set("diffuse")
  cyl_prim.CreateAttribute(
      "mitsuba:shape:bsdf:id", Sdf.ValueTypeNames.String
  ).Set("shared_cyl_bsdf")
  cyl_prim.CreateAttribute(
      "mitsuba:shape:radius", Sdf.ValueTypeNames.Float
  ).Set(9.0)
  cyl_prim.CreateAttribute("mitsuba:shape:type", Sdf.ValueTypeNames.String).Set(
      "sphere"
  )
  cyl_prim.CreateAttribute(
      "mitsuba:shape:to_world", Sdf.ValueTypeNames.Matrix4d
  ).Set(Gf.Matrix4d(1.0).SetTranslate((9.0, 0.0, 0.0)))

  # Prototype sphere with interior medium (should get `null` BSDF fallback) and
  # stripped prototype ID.
  proto_sphere = UsdGeom.Sphere.Define(stage, "/root/Prototypes/ProtoSphere")
  ps_prim = proto_sphere.GetPrim()
  ps_prim.CreateAttribute("mitsuba:shape:id", Sdf.ValueTypeNames.String).Set(
      "ignored_proto_id"
  )
  ps_prim.CreateAttribute(
      "mitsuba:shape:interior:type", Sdf.ValueTypeNames.String
  ).Set("homogeneous")

  instancer = UsdGeom.PointInstancer.Define(stage, "/root/Instancer")
  instancer.GetPrototypesRel().SetTargets(["/root/Prototypes/ProtoSphere"])
  instancer.GetProtoIndicesAttr().Set([0, 0])
  instancer.GetPositionsAttr().Set([(-2.0, 0.0, 0.0), (2.0, 0.0, 0.0)])

  scene_dict = translator.convert_to_mitsuba(stage)

  # Cylinder parts share one pre-instantiated BSDF and XOR `flip_normals`.
  body = scene_dict["_root_Cylinder_body"]
  cap_top = scene_dict["_root_Cylinder_cap_top"]
  cap_bottom = scene_dict["_root_Cylinder_cap_bottom"]
  assert body["type"] == "cylinder"
  assert body["flip_normals"]
  assert cap_top["flip_normals"]
  assert not cap_bottom["flip_normals"]
  assert body["bsdf"] is cap_top["bsdf"]
  assert body["bsdf"] is cap_bottom["bsdf"]
  assert body["bsdf"].id() == "shared_cyl_bsdf"
  assert "radius" not in body
  assert "id" not in body
  assert float(body["to_world"].translation()[0]) == 0.0

  # Prototype sphere gets `null` BSDF fallback and strips `id`.
  proto_shape = scene_dict["proto_group__root_Instancer_0"]["shape_0"]
  assert proto_shape["bsdf"] == {"type": "null"}
  assert "id" not in proto_shape
  mi.load_dict(scene_dict)
