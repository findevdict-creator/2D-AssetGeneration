"""Stage 5 (bpy): ``Character3D`` -> rigged, animator-ready Blender character.

Layout (same conventions as the 2D pipeline's animator-ready export):

* One collection named after the character, marked as an asset: the mesh object(s), the
  armature ``<name>_rig`` and its hidden bone-shape widgets. Metric units, 1 unit = 1 m,
  unit scale on every object, feet at the origin.
* Deform bones ``pelvis, spine, chest, neck, head, shoulder/upper_arm/forearm/hand/thigh/
  shin/foot.L|R`` with Blender's ``.L``/``.R`` names, so X-mirror, Copy Pose Flipped and
  Symmetrize work. ``root`` at the feet moves everything and holds the IK/FK switches.
* IK on each arm and leg: targets ``hand_ik.L`` / ``foot_ik.L``, poles ``elbow_pole.L`` (behind
  the elbow) / ``knee_pole.L`` (in front of the knee). ``root["ik_leg.L"]`` etc. drive the
  constraint influence (1 = IK, 0 = FK). Legs default to IK so the feet stay planted.
* Skin weights: Blender's bone heat (automatic weights); any vertex it leaves unweighted gets
  distance weights, so nothing stays behind when the rig moves.
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import bpy
import numpy as np
from mathutils import Vector

from .doc import Character3D
from .skeleton import Bone
from .weights import distance_weights

log = logging.getLogger(__name__)

ROOT = "root"
IK_CHAINS = {
    # switch: (upper, lower, target, pole, target parent, default, pole direction (+Y = behind))
    "ik_arm.L": ("upper_arm.L", "forearm.L", "hand_ik.L", "elbow_pole.L", ROOT, 0.0, 1.0),
    "ik_arm.R": ("upper_arm.R", "forearm.R", "hand_ik.R", "elbow_pole.R", ROOT, 0.0, 1.0),
    "ik_leg.L": ("thigh.L", "shin.L", "foot_ik.L", "knee_pole.L", ROOT, 1.0, -1.0),
    "ik_leg.R": ("thigh.R", "shin.R", "foot_ik.R", "knee_pole.R", ROOT, 1.0, -1.0),
}
SIDE_COLORS = {".L": "THEME04", ".R": "THEME01", "": "THEME09"}


def _side(name: str) -> str:
    return name[-2:] if name[-2:] in (".L", ".R") else ""


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    us = scene.unit_settings
    us.system, us.scale_length, us.length_unit = "METRIC", 1.0, "METERS"
    return scene


# ----------------------------------------------------------------------------- mesh


def make_mesh(name: str, verts: np.ndarray, faces: np.ndarray, colors: np.ndarray | None) -> bpy.types.Mesh:
    me = bpy.data.meshes.new(name)
    n, m = len(verts), len(faces)
    me.vertices.add(n)
    me.vertices.foreach_set("co", verts.astype(np.float32).ravel())
    me.loops.add(3 * m)
    me.loops.foreach_set("vertex_index", faces.astype(np.int32).ravel())
    me.polygons.add(m)
    me.polygons.foreach_set("loop_start", np.arange(0, 3 * m, 3, dtype=np.int32))
    me.update(calc_edges=True)
    me.validate(clean_customdata=False)
    if colors is not None:
        attr = me.color_attributes.new("Col", "BYTE_COLOR", "POINT")
        attr.data.foreach_set("color_srgb", (colors.astype(np.float32) / 255.0).ravel())
        me.color_attributes.active_color = attr
        me.color_attributes.render_color_index = 0
    me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    return me


def material(name: str, has_colors: bool) -> bpy.types.Material:
    mat = bpy.data.materials.new(name)
    if hasattr(mat, "use_nodes") and not mat.use_nodes:
        mat.use_nodes = True
    nt = mat.node_tree
    bsdf = next(n for n in nt.nodes if n.type == "BSDF_PRINCIPLED")
    bsdf.inputs["Roughness"].default_value = 0.75
    if has_colors:
        col = nt.nodes.new("ShaderNodeVertexColor")
        col.layer_name = "Col"
        col.location = (-300, 200)
        nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    else:
        bsdf.inputs["Base Color"].default_value = (0.6, 0.6, 0.62, 1.0)
    return mat


def decimate(obj: bpy.types.Object, target_faces: int) -> None:
    n = len(obj.data.polygons)
    if target_faces <= 0 or n <= target_faces:
        return
    mod = obj.modifiers.new("Decimate", "DECIMATE")
    mod.ratio = target_faces / n
    dg = bpy.context.evaluated_depsgraph_get()
    new = bpy.data.meshes.new_from_object(obj.evaluated_get(dg))
    old = obj.data
    obj.modifiers.remove(mod)
    obj.data = new
    new.name = old.name
    bpy.data.meshes.remove(old)
    log.info("decimate %s: %d -> %d faces", obj.name, n, len(new.polygons))


def build_meshes(doc: Character3D, name: str, coll, target_faces: int) -> list[bpy.types.Object]:
    objs = []
    per_part = max(1000, target_faces // max(1, len(doc.parts))) if target_faces > 0 else 0
    for i, p in enumerate(doc.parts):
        oname = name if len(doc.parts) == 1 else f"{name}_{p.name}"
        me = make_mesh(oname, p.verts, p.faces, p.colors)
        me.materials.append(material(f"{oname}_mat", p.colors is not None))
        obj = bpy.data.objects.new(oname, me)
        coll.objects.link(obj)
        decimate(obj, per_part)
        objs.append(obj)
    return objs


# ----------------------------------------------------------------------------- armature


def _roll_vector(b: Bone) -> tuple:
    d = np.asarray(b.tail) - np.asarray(b.head)
    d = d / max(np.linalg.norm(d), 1e-9)
    if abs(d[1]) > 0.7:  # bone along Y (root, feet): Z up
        return (0, 0, 1)
    if b.name.startswith(("upper_arm", "forearm", "hand")):
        return (0, 1, 0)  # Z axis backwards: elbow bends forward around the local X axis
    return (0, -1, 0)


def _signed_angle(u: Vector, v: Vector, normal: Vector) -> float:
    a = u.angle(v) if u.length and v.length else 0.0
    return -a if u.cross(v).dot(normal) < 0 else a


def _pole_angle(base, ik, pole_loc: Vector) -> float:
    pole_normal = (ik.tail - base.head).cross(pole_loc - base.head)
    projected = pole_normal.cross(base.tail - base.head)
    return _signed_angle(base.x_axis, projected, base.tail - base.head)


def _widget(name: str, kind: str, coll) -> bpy.types.Object:
    n = 24
    if kind == "circle":
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = np.stack([np.cos(t), np.zeros(n), np.sin(t)], 1) * 0.5
    elif kind == "ring":  # flat on the floor (root)
        t = np.linspace(0, 2 * np.pi, n, endpoint=False)
        pts = np.stack([np.cos(t), np.sin(t), np.zeros(n)], 1)
    else:  # diamond for poles
        pts = np.array([[0, 0, .3], [.3, 0, 0], [0, 0, -.3], [-.3, 0, 0]], float)
    edges = [(i, (i + 1) % len(pts)) for i in range(len(pts))]
    me = bpy.data.meshes.new(f"WGT_{name}")
    me.from_pydata(pts.tolist(), edges, [])
    obj = bpy.data.objects.new(me.name, me)
    coll.objects.link(obj)
    return obj


def build_armature(doc: Character3D, name: str, coll, ik: bool = True) -> bpy.types.Object:
    arm_data = bpy.data.armatures.new(f"{name}_rig")
    arm_data.display_type = "OCTAHEDRAL"
    arm = bpy.data.objects.new(arm_data.name, arm_data)
    coll.objects.link(arm)
    arm.show_in_front = True
    h = doc.height

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones
    for b in doc.bones:
        e = eb.new(b.name)
        e.head, e.tail = b.head, b.tail
        e.align_roll(_roll_vector(b))
        e.use_deform = b.deform
        e.color.palette = SIDE_COLORS[_side(b.name)]
    for b in doc.bones:
        if b.parent:
            e = eb[b.name]
            e.parent = eb[b.parent]
            e.use_connect = b.connected and (e.parent.tail - e.head).length < 1e-5
    chains = {}
    if ik:
        for prop, (upper, lower, target, pole, tparent, default, pdir) in IK_CHAINS.items():
            if upper not in eb or lower not in eb:
                continue
            up, lo = eb[upper], eb[lower]
            t = eb.new(target)
            t.head = lo.tail
            foot = eb.get(lower.replace("shin", "foot")) if lower.startswith("shin") else None
            if foot is not None:  # same direction as the foot, so Copy Rotation is identity at rest
                t.tail = foot.tail.copy()
                t.roll = foot.roll
            else:
                t.tail = lo.tail + (lo.tail - lo.head).normalized() * 0.06 * h
            t.parent = eb[tparent]
            t.use_deform = False
            t.color.palette = SIDE_COLORS[_side(target)]
            p = eb.new(pole)
            p.head = lo.head + Vector((0, pdir * 0.35 * h, 0))
            p.tail = p.head + Vector((0, 0, 0.04 * h))
            p.parent = eb[ROOT]
            p.use_deform = False
            p.color.palette = SIDE_COLORS[_side(pole)]
            chains[prop] = (upper, lower, target, pole, default, _pole_angle(up, lo, p.head))
    bpy.ops.object.mode_set(mode="OBJECT")
    _setup_pose(arm, doc, chains, coll)
    return arm


def _drive(owner, path: str, arm, prop: str) -> None:
    fc = owner.driver_add(path)
    drv = fc.driver
    drv.type = "AVERAGE"
    var = drv.variables.new()
    var.name = "ik"
    var.type = "SINGLE_PROP"
    var.targets[0].id = arm
    var.targets[0].data_path = f'pose.bones["{ROOT}"]["{prop}"]'


def _setup_pose(arm, doc: Character3D, chains: dict, coll) -> None:
    data = arm.data
    colls = {n: data.collections.new(n) for n in ("Controls", "FK", "IK")}
    wcoll = bpy.data.collections.new(f"{arm.name}_widgets")
    coll.children.link(wcoll)
    wcoll.hide_viewport = wcoll.hide_render = True
    shapes = {k: _widget(f"{arm.name}_{k}", k, wcoll) for k in ("ring", "circle", "diamond")}

    root = arm.pose.bones[ROOT]
    root.custom_shape = shapes["ring"]
    root.custom_shape_scale_xyz = (doc.height * 0.25,) * 3
    colls["Controls"].assign(data.bones[ROOT])
    ik_names = set()
    for prop, (upper, lower, target, pole, default, angle) in chains.items():
        root[prop] = default
        ui = root.id_properties_ui(prop)
        ui.update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, description="1 = IK, 0 = FK")
        c = arm.pose.bones[lower].constraints.new("IK")
        c.target, c.subtarget = arm, target
        c.pole_target, c.pole_subtarget = arm, pole
        c.pole_angle = angle
        c.chain_count = 2
        _drive(c, "influence", arm, prop)
        if lower.startswith("shin"):  # the foot follows the IK control's rotation in IK mode
            foot = arm.pose.bones.get(lower.replace("shin", "foot"))
            if foot is not None:
                cr = foot.constraints.new("COPY_ROTATION")
                cr.target, cr.subtarget = arm, target
                _drive(cr, "influence", arm, prop)
        for n, shape in ((target, "circle"), (pole, "diamond")):
            pb = arm.pose.bones[n]
            pb.custom_shape = shapes[shape]
            colls["IK"].assign(data.bones[n])
            ik_names.add(n)
    for b in doc.bones:
        if b.name == ROOT:
            continue
        colls["FK" if _side(b.name) else "Controls"].assign(data.bones[b.name])
    for pb in arm.pose.bones:
        pb.rotation_mode = "XYZ" if pb.name not in ik_names and pb.name != ROOT else "QUATERNION"


# ----------------------------------------------------------------------------- skinning


def _vertex_weight_sums(obj) -> np.ndarray:
    deform = {g.index for g in obj.vertex_groups}
    out = np.zeros(len(obj.data.vertices))
    for v in obj.data.vertices:
        out[v.index] = sum(g.weight for g in v.groups if g.group in deform)
    return out


def _assign(obj, weights: dict[str, np.ndarray], only: np.ndarray | None = None) -> None:
    for bone, w in weights.items():
        vg = obj.vertex_groups.get(bone) or obj.vertex_groups.new(name=bone)
        idx = np.nonzero(w > 1e-4)[0]
        if only is not None:
            vg.remove(np.nonzero(only)[0].tolist())
            idx = idx[only[idx]]
        # vertex_groups.add takes one weight per call: group the vertices by weight.
        q = np.round(w[idx], 3)
        for val in np.unique(q):
            vg.add(idx[q == val].tolist(), float(val), "REPLACE")


def bind(objs, arm, doc: Character3D, skinning: str = "heat") -> dict:
    report = {}
    for obj in objs:
        verts = np.empty(len(obj.data.vertices) * 3, np.float32)
        obj.data.vertices.foreach_get("co", verts)
        verts = verts.reshape(-1, 3).astype(np.float64)
        unweighted = np.ones(len(verts), bool)
        if skinning == "heat":
            for o in bpy.context.view_layer.objects:
                o.select_set(False)
            obj.select_set(True)
            arm.select_set(True)
            bpy.context.view_layer.objects.active = arm
            try:
                with bpy.context.temp_override(active_object=arm, object=arm, selected_objects=[obj, arm],
                                               selected_editable_objects=[obj, arm]):
                    bpy.ops.object.parent_set(type="ARMATURE_AUTO")
                unweighted = _vertex_weight_sums(obj) < 1e-3
            except RuntimeError as exc:
                log.warning("bone heat failed on %s (%s); using distance weights", obj.name, exc)
        if unweighted.any():
            _assign(obj, distance_weights(verts, doc.bones), only=None if unweighted.all() else unweighted)
        if not any(m.type == "ARMATURE" for m in obj.modifiers):
            mod = obj.modifiers.new("Armature", "ARMATURE")
            mod.object = arm
        obj.parent = arm
        obj.matrix_parent_inverse.identity()
        report[obj.name] = {"heat_weighted": float(1 - unweighted.mean()) if skinning == "heat" else 0.0}
        log.info("skin %s: %s, %.1f%% of the vertices by distance", obj.name, skinning, 100 * unweighted.mean())
    return report


# ----------------------------------------------------------------------------- scene, animation


def add_demo_animation(arm, frames: int = 72, scene=None) -> None:
    """Idle + wave: the left arm lifts and waves (FK), the head turns, the chest breathes, the
    spine sways; the legs stay planted by their IK. Euler angles in each bone's local axes."""
    scene = scene or bpy.context.scene
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = 24
    # bone: (base XYZ degrees, swing XYZ degrees applied with sin(phase))
    keys = {
        "upper_arm.L": ((0, 0, -50), (0, 12, 0)),
        "forearm.L": ((-35, 0, 0), (25, 0, 0)),
        "head": ((0, 0, 0), (0, 12, 0)),
        "chest": ((0, 0, 0), (2, 0, 0)),
        "spine": ((0, 0, 0), (0, 3, 0)),
    }
    for name, (base, swing) in keys.items():
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        for i in range(9):
            ph = math.sin(2 * math.pi * i / 8)
            lift = min(1.0, i / 2)  # ease into the base pose over the first quarter
            pb.rotation_euler = [math.radians(b * lift + w * ph) for b, w in zip(base, swing)]
            pb.keyframe_insert("rotation_euler", frame=1 + i * frames // 8)


def setup_scene(doc: Character3D, resolution: int = 1024, engine: str = "eevee", transparent: bool = True,
                scene=None) -> None:
    import render

    scene = scene or bpy.context.scene
    h = doc.height
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.lens = 85
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    dist = 3.6 * h
    yaw = math.radians(25)
    target = Vector((0, 0, 0.5 * h))
    cam.location = target + Vector((math.sin(yaw) * dist, -math.cos(yaw) * dist, 0.15 * h))
    cam.rotation_euler = (target - cam.location).to_track_quat("-Z", "Y").to_euler()
    scene.camera = cam
    scene.render.resolution_x = resolution - resolution % 2
    scene.render.resolution_y = resolution - resolution % 2
    render.setup_render(engine, transparent=transparent, scene=scene)
    scene.view_settings.view_transform = "Standard"
    bg = scene.world.node_tree.nodes.get("Background") if scene.world.node_tree else None
    if bg is not None:
        bg.inputs["Color"].default_value = (0.8, 0.8, 0.82, 1.0)
        bg.inputs["Strength"].default_value = 0.6
    sun_data = bpy.data.lights.new("Key", "SUN")
    sun_data.energy = 3.0
    sun = bpy.data.objects.new("Key", sun_data)
    sun.rotation_euler = (math.radians(50), math.radians(10), math.radians(-30))
    scene.collection.objects.link(sun)


def mark_asset(coll, doc: Character3D, front_rgba: np.ndarray | None) -> None:
    coll.asset_mark()
    coll.asset_data.description = (f"{doc.meta.get('mesh_model', '')} mesh, {doc.meta.get('skeleton', '')} "
                                   f"skeleton, {doc.height:.2f} m, generated from {Path(doc.source).name}")
    if front_rgba is None:
        return
    import cv2

    size = 256
    h, w = front_rgba.shape[:2]
    s = 0.9 * size / max(h, w)
    img = cv2.resize(front_rgba, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((size, size, 4), np.float32)
    ih, iw = img.shape[:2]
    oy, ox = (size - ih) // 2, (size - iw) // 2
    out[oy:oy + ih, ox:ox + iw] = img.astype(np.float32) / 255
    prev = coll.preview_ensure()
    prev.image_size = (size, size)
    prev.image_pixels_float.foreach_set(np.ascontiguousarray(out[::-1]).ravel())


def export(path: str, fmt: str, objs, arm) -> Path:
    path = str(Path(path).resolve())
    for o in bpy.context.view_layer.objects:
        o.select_set(False)
    for o in [*objs, arm]:
        o.select_set(True)
    bpy.context.view_layer.objects.active = arm
    if fmt == "glb":
        bpy.ops.export_scene.gltf(filepath=path, export_format="GLB", use_selection=True, export_animations=True,
                                  export_skins=True, export_def_bones=True)
    elif fmt == "fbx":
        bpy.ops.export_scene.fbx(filepath=path, use_selection=True, add_leaf_bones=False, bake_anim=True,
                                 armature_nodetype="NULL", object_types={"ARMATURE", "MESH"})
    log.info("exported %s", path)
    return Path(path)


def build(doc: Character3D, name: str = "Character", skinning: str = "heat", faces: int = 60000,
          ik: bool = True, animate: bool = False, front_rgba: np.ndarray | None = None) -> dict:
    scene = reset_scene()
    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    objs = build_meshes(doc, name, coll, faces)
    arm = build_armature(doc, name, coll, ik=ik)
    rep = bind(objs, arm, doc, skinning)
    if animate:
        add_demo_animation(arm)
    mark_asset(coll, doc, front_rgba)
    return {"objects": objs, "armature": arm, "collection": coll, "skin": rep}
