"""Stage 6 (optional): armature from pose keypoints, bound to the GP layers.

Bone names equal part names (``torso``, ``head``, ``upper_arm.L``, ...), so
each part's strokes go to the vertex group of the same name with weight 1
(rigid skinning, the usual cut-out style for 2D characters). Bones lie in the
XZ picture plane with their local Z axis pointing at the camera, so rotating
a pose bone around Z bends it within the drawing.
"""

from __future__ import annotations

import logging
import math

import bpy
import numpy as np

from gp_builder import Mapping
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


def build_armature(doc: CharacterDoc, gp_obj: bpy.types.Object, mapping: Mapping, scene=None) -> bpy.types.Object | None:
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

    bind(gp_obj, arm, made)
    log.info("rig: %d bones %s", len(made), made)
    return arm


def bind(gp_obj: bpy.types.Object, arm: bpy.types.Object, bones: list[str]) -> None:
    """Rigid-bind each part's layers (layer group == part == bone name)."""
    gp = gp_obj.data
    for layer in gp.layers:
        part = layer.parent_group.name if layer.parent_group else layer.name.split(".")[0]
        bone = part if part in bones else ("torso" if "torso" in bones else bones[0])
        if bone not in gp_obj.vertex_groups:
            gp_obj.vertex_groups.new(name=bone)
        for frame in layer.frames:
            d = frame.drawing
            n = len(d.attributes["position"].data)
            if n:
                d.set_vertex_weights(bone, list(range(n)), [1.0] * n)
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
