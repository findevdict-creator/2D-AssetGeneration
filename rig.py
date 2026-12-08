"""Stage 6 (optional): animator-ready armature from pose keypoints, bound to the GP layers.

Deform bones are named after the parts (``torso``, ``head``, ``upper_arm.L``, ...)
with Blender's ``.L``/``.R`` suffixes, so each part's strokes go to the vertex group
of the same name, and X-mirror, Copy/Paste Pose Flipped and Symmetrize work with no
setup. Their heads sit on the detected joints, so the rest pose is the drawn pose.

On top of the deform bones the rig has what an animator expects:

* ``root`` at the feet (the object origin): parent of everything, moves the whole
  character. It carries the IK/FK switches as custom properties.
* IK for each arm and leg: target ``hand_ik.L`` / ``foot_ik.L`` at the wrist or ankle,
  pole ``elbow_pole.L`` / ``knee_pole.L`` in the picture plane. The constraint
  influence is driven by ``root["ik_arm.L"]`` etc. (1 = IK, 0 = FK). Legs default to
  IK (feet stay planted when the body moves), arms to FK.
* Custom bone shapes, bone collections (``Controls``, ``FK``, ``IK``) and colours
  (blue = left, red = right, yellow = centre).
* 2D locks: bones lie in the XZ picture plane with their local Z axis pointing at the
  camera, so a pose bone turns within the drawing around Z. Rotation around X and Y
  and movement along local Z (towards the camera) are locked; rotation mode is XYZ.

Skinning (Armature modifier + vertex groups, never bone parenting):

* ``rigid``: weight 1 to the part's own bone (classic cut-out style).
* ``smooth`` (default): points within a blend radius of a joint are shared
  between the two bones meeting there (50/50 at the joint, fading to the own
  bone at the radius), so a bend stretches the drawing instead of tearing it.
"""

from __future__ import annotations

import logging
import math

import bpy
import numpy as np
from mathutils import Vector

from gp_builder import Mapping, layer_kind, split_side
from skinning import joint_weights
from schema import CharacterDoc

log = logging.getLogger(__name__)

ROOT = "root"

# bone -> (head keypoint, tail keypoint candidates, parent, connected)
BONES = {
    "torso": ("hip_mid", ["neck"], ROOT, False),
    "head": ("neck", ["head_top"], "torso", False),
    "upper_arm.L": ("left_shoulder", ["left_elbow"], "torso", False),
    "forearm.L": ("left_elbow", ["left_index", "left_wrist"], "upper_arm.L", True),
    "upper_arm.R": ("right_shoulder", ["right_elbow"], "torso", False),
    "forearm.R": ("right_elbow", ["right_index", "right_wrist"], "upper_arm.R", True),
    "thigh.L": ("left_hip", ["left_knee"], "torso", False),
    "shin.L": ("left_knee", ["left_foot_index", "left_ankle"], "thigh.L", True),
    "thigh.R": ("right_hip", ["right_knee"], "torso", False),
    "shin.R": ("right_knee", ["right_foot_index", "right_ankle"], "thigh.R", True),
}

# IK chains: switch property -> (upper bone, lower bone, IK target, pole, target parent, default switch)
IK_CHAINS = {
    "ik_arm.L": ("upper_arm.L", "forearm.L", "hand_ik.L", "elbow_pole.L", "torso", 0.0),
    "ik_arm.R": ("upper_arm.R", "forearm.R", "hand_ik.R", "elbow_pole.R", "torso", 0.0),
    "ik_leg.L": ("thigh.L", "shin.L", "foot_ik.L", "knee_pole.L", ROOT, 1.0),
    "ik_leg.R": ("thigh.R", "shin.R", "foot_ik.R", "knee_pole.R", ROOT, 1.0),
}

SIDE_COLORS = {".L": "THEME04", ".R": "THEME01", "": "THEME09"}  # blue, red, yellow


def _kp(doc: CharacterDoc, name: str, vis: float = 0.3):
    v = doc.keypoints.get(name)
    # hip_mid is synthesised (visibility 0) for upper-body shots; still usable as the torso root.
    if v is None or (v[2] < vis and name != "hip_mid"):
        return None
    return np.array(v[:2], np.float64)


# ------------------------------------------------------------------ bone shapes

def _circle(n=24, r=1.0, cx=0.0, cy=0.0, sx=1.0):
    verts = [(cx + sx * r * math.cos(2 * math.pi * i / n), cy + r * math.sin(2 * math.pi * i / n), 0.0) for i in range(n)]
    return verts, [(i, (i + 1) % n) for i in range(n)]


def _loop(pts):
    return [(x, y, 0.0) for x, y in pts], [(i, (i + 1) % len(pts)) for i in range(len(pts))]


# Shapes are drawn in bone space: X across the bone, Y along it (0 = head, 1 = tail at
# bone size), Z towards the camera, so they lie in the picture plane.
SHAPES = {
    "limb": lambda: _loop([(0, 0), (0.13, 0.15), (0.13, 0.85), (0, 1), (-0.13, 0.85), (-0.13, 0.15)]),
    "head": lambda: _circle(r=0.55, cy=0.5),
    "square": lambda: _loop([(-0.5, -0.5), (0.5, -0.5), (0.5, 0.5), (-0.5, 0.5)]),
    "diamond": lambda: _loop([(0, -0.6), (0.6, 0), (0, 0.6), (-0.6, 0)]),
    "root": lambda: _circle(n=32, r=0.5),
}


def _widgets(name: str, collection) -> dict[str, bpy.types.Object]:
    """Hidden mesh objects used as custom bone shapes, in their own child collection."""
    wcoll = bpy.data.collections.new(f"{name}_widgets")
    collection.children.link(wcoll)
    wcoll.hide_viewport = wcoll.hide_render = wcoll.hide_select = True
    out = {}
    for key, make in SHAPES.items():
        verts, edges = make()
        me = bpy.data.meshes.new(f"WGT_{name}_{key}")
        me.from_pydata(verts, edges, [])
        obj = bpy.data.objects.new(me.name, me)
        wcoll.objects.link(obj)
        out[key] = obj
    return out


# ------------------------------------------------------------------ build

def _perp_toward(a: np.ndarray, b: np.ndarray, c: np.ndarray, away_from_x: float) -> np.ndarray:
    """Unit vector perpendicular to a->c in the picture plane (XZ), on the side of b.

    For a straight chain it points away from the body centre line (x = away_from_x)."""
    d = (c - a) / max(np.linalg.norm(c - a), 1e-9)
    n = np.array([-d[2], 0.0, d[0]])
    off = float(np.dot(b - a, n))
    if abs(off) < 1e-3 * np.linalg.norm(c - a):
        off = float(np.dot(np.array([b[0] - away_from_x, 0.0, 0.0]), n)) or 1.0
    return n if off > 0 else -n


def build_armature(doc: CharacterDoc, gp_obj: bpy.types.Object, mapping: Mapping, scene=None,
                   skinning: str = "smooth", blend: float = 0.35, collection=None,
                   controls: bool = True) -> bpy.types.Object | None:
    """Armature named ``<object>_rig``, linked to ``collection`` (default: the scene's)."""
    scene = scene or bpy.context.scene
    collection = collection or scene.collection
    parts = {p.name for p in doc.parts}
    h = mapping.height * mapping.scale  # character height in world units
    arm_data = bpy.data.armatures.new(f"{gp_obj.name}_rig")
    arm_data.display_type = "OCTAHEDRAL"
    arm = bpy.data.objects.new(arm_data.name, arm_data)
    collection.objects.link(arm)
    arm.show_in_front = True

    view_layer = bpy.context.view_layer
    prev_active = view_layer.objects.active
    view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    eb = arm_data.edit_bones

    def new_bone(name, head, tail, parent=None, deform=False):
        b = eb.new(name)
        b.head, b.tail = Vector(head), Vector(tail)
        b.align_roll((0, -1, 0))  # local Z towards the camera (-Y)
        b.use_deform = deform
        if parent is not None:
            b.parent = parent
        b.color.palette = SIDE_COLORS[split_side(name)[1]]
        return b

    root_len = 0.1 * h
    root = new_bone(ROOT, (0, 0, 0), (0, 0, root_len))
    made = []
    if parts == {"body"} or not doc.keypoints:
        # No pose: one bone up the middle so the drawing can still be moved and bent as a whole.
        new_bone("body", mapping.to_world([[doc.width / 2, doc.height]])[0],
                 mapping.to_world([[doc.width / 2, 0]])[0], root, deform=True)
        made.append("body")
    else:
        for name, (head_kp, tail_kps, parent, connected) in BONES.items():
            if name not in parts and name != "torso":
                continue
            head = _kp(doc, head_kp)
            tail = next((t for t in (_kp(doc, k) for k in tail_kps) if t is not None), None)
            if head is None or tail is None or np.linalg.norm(tail - head) < 1:
                continue
            hw, tw = mapping.to_world([head, tail])
            b = new_bone(name, hw, tw, eb.get(parent), deform=True)
            if b.parent is not None and b.parent.name != ROOT:
                b.use_connect = connected and (b.parent.tail - b.head).length < 1e-4
            made.append(name)

    chains = {}
    if controls:
        cx = 0.0
        for prop, (upper, lower, target, pole, tparent, _) in IK_CHAINS.items():
            if upper not in made or lower not in made or tparent not in eb:
                continue
            u, l = eb[upper], eb[lower]
            a, j, c = (np.array(v, np.float64) for v in (u.head, l.head, l.tail))
            if np.linalg.norm(j - np.array(u.tail)) > 1e-4:
                continue  # not a connected chain
            size = 0.06 * h
            d = (c - j) / max(np.linalg.norm(c - j), 1e-9)
            new_bone(target, c, c + d * size, eb[tparent])
            n = _perp_toward(a, j, c, cx)
            pp = j + n * max(0.5 * (u.length + l.length), 2 * size)
            new_bone(pole, pp, pp + np.array([0, 0, size * 0.6]), eb[tparent])
            chains[prop] = (upper, lower, target, pole)
    bpy.ops.object.mode_set(mode="OBJECT")
    if prev_active is not None:
        view_layer.objects.active = prev_active

    if not made:
        bpy.data.objects.remove(arm)
        log.warning("rig: no bones could be placed")
        return None

    _setup_pose(arm, made, chains, collection)
    bind(gp_obj, arm, made, skinning=skinning, blend=blend)
    log.info("rig: %d deform bones %s, IK %s, %s skinning", len(made), made, sorted(chains), skinning)
    return arm


def _setup_pose(arm: bpy.types.Object, deform: list[str], chains: dict, collection) -> None:
    data = arm.data
    colls = {n: data.collections.new(n) for n in ("Controls", "FK", "IK")}
    shapes = _widgets(arm.name, collection)
    pbs = arm.pose.bones

    def style(name, shape, coll, scale=(1.0, 1.0, 1.0)):
        pb = pbs[name]
        pb.custom_shape = shapes[shape]
        pb.custom_shape_scale_xyz = scale
        pb.use_custom_shape_bone_size = True
        colls[coll].assign(data.bones[name])
        pb.rotation_mode = "XYZ"
        pb.lock_rotation = (True, True, False)  # turn in the picture plane only
        pb.lock_location = (False, False, True)  # no movement towards the camera
        return pb

    # root: a flat ring at the feet, about as wide as the character
    width = max((abs(v) for b in data.bones for v in (b.head_local.x, b.tail_local.x)), default=0.5)
    rl = data.bones[ROOT].length
    style(ROOT, "root", "Controls", (max(2.4 * width / rl, 3.0), 1.2, 1.0))
    for name in deform:
        style(name, "head" if name in ("head", "body") else "limb", "FK")
    for prop, (upper, lower, target, pole) in chains.items():
        style(target, "square", "IK")
        style(pole, "diamond", "IK")
        for b in (upper, lower):
            pbs[b].lock_ik_x = pbs[b].lock_ik_y = True
        ik = pbs[lower].constraints.new("IK")
        ik.name = "IK"
        ik.target, ik.subtarget = arm, target
        ik.pole_target, ik.pole_subtarget = arm, pole
        ik.chain_count = 2
        ik.use_tail = True
        _fit_pole_angle(arm, lower, ik, [upper, lower])

    # IK/FK switches on the root, overridable when the character is linked into a shot
    rp = pbs[ROOT]
    for prop, (upper, lower, *_r) in chains.items():
        rp[prop] = IK_CHAINS[prop][5]
        rp.id_properties_ui(prop).update(min=0.0, max=1.0, soft_min=0.0, soft_max=1.0, default=IK_CHAINS[prop][5],
                                        description=f"IK/FK switch for {upper} + {lower}: 1 = IK, 0 = FK")
        rp.property_overridable_library_set(f'["{prop}"]', True)
        fc = pbs[lower].constraints["IK"].driver_add("influence")
        drv = fc.driver
        drv.type = "AVERAGE"  # no Python expression: works without auto-run scripts
        var = drv.variables.new()
        var.type = "SINGLE_PROP"
        var.targets[0].id_type = "OBJECT"
        var.targets[0].id = arm
        var.targets[0].data_path = f'pose.bones["{ROOT}"]["{prop}"]'
    data.collections["IK"].is_visible = bool(chains)
    bpy.context.view_layer.update()


def _fit_pole_angle(arm, lower: str, ik, chain: list[str]) -> None:
    """Pick the pole angle that leaves the chain in its rest pose (numerically, any bone roll)."""
    rest = {b: arm.data.bones[b].matrix_local.copy() for b in chain}

    def err(deg):
        ik.pole_angle = math.radians(deg)
        bpy.context.view_layer.update()
        return sum((arm.pose.bones[b].matrix.col[1].xyz - rest[b].col[1].xyz).length for b in chain)

    best = min(range(-180, 180, 15), key=err)
    best = min((best + d for d in range(-15, 16)), key=err)
    err(best)
    if err(best) > 1e-2:
        log.warning("rig: IK on %s moves the rest pose (error %.3f)", lower, err(best))


def _joints(arm: bpy.types.Object, bones: list[str]) -> list[tuple[str, str, np.ndarray, float]]:
    """(parent bone, child bone, joint position, blend radius) for every parent-child pair."""
    out = []
    for name in bones:
        b = arm.data.bones[name]
        if b.parent is None or b.parent.name not in bones:
            continue
        out.append((b.parent.name, name, np.array(b.head_local), b.length))
    return out


def bind(gp_obj: bpy.types.Object, arm: bpy.types.Object, bones: list[str], skinning: str = "smooth",
         blend: float = 0.35) -> None:
    """Bind each part's layers (layer group == part == bone name), rigid or with smooth joints."""
    if skinning not in ("rigid", "smooth"):
        raise ValueError(f"unknown skinning {skinning!r}")
    gp = gp_obj.data
    joints = _joints(arm, bones) if skinning == "smooth" else []
    for b in bones:
        if b not in gp_obj.vertex_groups:
            gp_obj.vertex_groups.new(name=b)
    for layer in gp.layers:
        if layer.parent_group:
            part = layer.parent_group.name
        else:
            base, side = split_side(layer.name)
            part = base.rsplit("_", 1)[0] + side
        bone = part if part in bones else ("torso" if "torso" in bones else bones[0])
        for frame in layer.frames:
            d = frame.drawing
            n = len(d.attributes["position"].data)
            if not n:
                continue
            if not joints or layer_kind(layer.name) == "caps":  # caps stay rigid on the part behind the joint
                d.set_vertex_weights(bone, list(range(n)), [1.0] * n)
                continue
            pos = np.empty(n * 3, np.float32)
            d.attributes["position"].data.foreach_get("vector", pos)
            # Layer/object transforms are identity at build time, so local == armature space.
            for b, w in joint_weights(pos.reshape(-1, 3), bone, joints, blend).items():
                idx = np.nonzero(w > 1e-4)[0]
                if len(idx):
                    d.set_vertex_weights(b, idx.tolist(), w[idx].tolist())
    mod = gp_obj.modifiers.new("Armature", "GREASE_PENCIL_ARMATURE")
    mod.object = arm
    gp_obj.parent = arm


def use_fk(arm: bpy.types.Object, bones) -> list[str]:
    """Switch the IK chains that contain any of ``bones`` to FK (for keyed FK animation)."""
    root = arm.pose.bones.get(ROOT)
    switched = []
    if root is None:
        return switched
    for prop, (upper, lower, *_r) in IK_CHAINS.items():
        if prop in root and (upper in bones or lower in bones):
            root[prop] = 0.0
            switched.append(prop)
    if switched:
        arm.update_tag()
    return switched


def add_demo_animation(arm: bpy.types.Object, frames: int = 48, scene=None, name: str | None = None):
    """A looping wave + head tilt so the rig can be checked in a render.

    Keyed into its own action ``<rig>_demo_wave`` (kept with a fake user), so it can be
    unassigned for an animator and picked again from the Action editor."""
    scene = scene or bpy.context.scene
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = 24
    keys = {
        "upper_arm.L": 25, "forearm.L": 35, "upper_arm.R": -25, "forearm.R": -35,
        "head": 8, "torso": 3, "body": 5,
    }
    use_fk(arm, keys)
    for bone, amp in keys.items():
        pb = arm.pose.bones.get(bone)
        if pb is None:
            continue
        pb.rotation_mode = "XYZ"
        for i, phase in enumerate((0, 1, 0, -1, 0)):
            pb.rotation_euler = (0.0, 0.0, math.radians(amp * phase))
            pb.keyframe_insert("rotation_euler", frame=1 + i * frames // 4)
    act = arm.animation_data.action if arm.animation_data else None
    if act is not None:
        act.name = name or f"{arm.name}_demo_wave"
        act.use_fake_user = True
    return act


def clear_pose(arm: bpy.types.Object) -> None:
    for pb in arm.pose.bones:
        pb.location = (0, 0, 0)
        pb.rotation_euler = (0, 0, 0)
        pb.rotation_quaternion = (1, 0, 0, 0)
        pb.scale = (1, 1, 1)
