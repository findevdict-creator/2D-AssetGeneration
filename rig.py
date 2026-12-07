"""Stage 6 (optional): armature from pose keypoints, bound to the GP layers.

Bone names equal part names (``torso``, ``head``, ``upper_arm.L``, ...), so
each part's strokes go to the vertex group of the same name. Skinning:

* ``rigid``: weight 1 to the part's own bone (classic cut-out style).
* ``smooth`` (default): points within a blend radius of a joint are shared
  between the two bones meeting there (50/50 at the joint, fading to the own
  bone at the radius), so a bend stretches the drawing instead of tearing it. Bones lie in the
XZ picture plane with their local Z axis pointing at the camera, so rotating
a pose bone around Z bends it within the drawing.
"""

from __future__ import annotations

import logging
import math

import bpy
import numpy as np

from gp_builder import Mapping
from skinning import joint_weights
from schema import CharacterDoc

log = logging.getLogger(__name__)

# bone -> (head keypoint, tail keypoint candidates, parent, connected)
BONES = {
    "torso": ("hip_mid", ["neck"], None, False),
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


def _kp(doc: CharacterDoc, name: str, vis: float = 0.3):
    v = doc.keypoints.get(name)
    # hip_mid is synthesised (visibility 0) for upper-body shots; still usable as the torso root.
    if v is None or (v[2] < vis and name != "hip_mid"):
        return None
    return np.array(v[:2], np.float64)


def build_armature(doc: CharacterDoc, gp_obj: bpy.types.Object, mapping: Mapping, scene=None,
                   skinning: str = "smooth", blend: float = 0.35) -> bpy.types.Object | None:
    scene = scene or bpy.context.scene
    parts = {p.name for p in doc.parts}
    arm_data = bpy.data.armatures.new(f"{gp_obj.name}.Rig")
    arm_data.display_type = "STICK"
    arm = bpy.data.objects.new(f"{gp_obj.name}.Rig", arm_data)
    scene.collection.objects.link(arm)
    arm.show_in_front = True

    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    made = []
    if parts == {"body"} or not doc.keypoints:
        # No pose: one bone up the middle so the drawing can still be moved as a whole.
        b = arm_data.edit_bones.new("body")
        b.head = mapping.to_world([[doc.width / 2, doc.height]])[0]
        b.tail = mapping.to_world([[doc.width / 2, 0]])[0]
        b.align_roll((0, -1, 0))
        made.append("body")
    else:
        for name, (head_kp, tail_kps, parent, connected) in BONES.items():
            if name not in parts and name != "torso":
                continue
            head = _kp(doc, head_kp)
            tail = next((t for t in (_kp(doc, k) for k in tail_kps) if t is not None), None)
            if head is None or tail is None or np.linalg.norm(tail - head) < 1:
                continue
            b = arm_data.edit_bones.new(name)
            b.head, b.tail = mapping.to_world([head, tail])
            b.align_roll((0, -1, 0))
            if parent and parent in arm_data.edit_bones:
                b.parent = arm_data.edit_bones[parent]
                b.use_connect = connected and (b.parent.tail - b.head).length < 1e-4
            made.append(name)
    bpy.ops.object.mode_set(mode="OBJECT")

    if not made:
        bpy.data.objects.remove(arm)
        log.warning("rig: no bones could be placed")
        return None

    bind(gp_obj, arm, made, skinning=skinning, blend=blend)
    log.info("rig: %d bones %s, %s skinning", len(made), made, skinning)
    return arm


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
        part = layer.parent_group.name if layer.parent_group else layer.name.split(".")[0]
        bone = part if part in bones else ("torso" if "torso" in bones else bones[0])
        for frame in layer.frames:
            d = frame.drawing
            n = len(d.attributes["position"].data)
            if not n:
                continue
            if not joints or layer.name.endswith("caps"):  # caps stay rigid on the part behind the joint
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


def add_demo_animation(arm: bpy.types.Object, frames: int = 48, scene=None) -> None:
    """A looping wave + head tilt so the rig can be checked in a render."""
    scene = scene or bpy.context.scene
    scene.frame_start, scene.frame_end = 1, frames
    scene.render.fps = 24
    keys = {
        "upper_arm.L": 25, "forearm.L": 35, "upper_arm.R": -25, "forearm.R": -35,
        "head": 8, "torso": 3, "body": 5,
    }
    for name, amp in keys.items():
        pb = arm.pose.bones.get(name)
        if pb is None:
            continue
        pb.rotation_mode = "XYZ"
        for i, phase in enumerate((0, 1, 0, -1, 0)):
            pb.rotation_euler = (0.0, 0.0, math.radians(amp * phase))
            pb.keyframe_insert("rotation_euler", frame=1 + i * frames // 4)
