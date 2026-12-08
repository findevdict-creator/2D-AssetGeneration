"""Character animation library for the auto rig (bpy).

Each animation is a looping cycle written as a function of the phase
``p`` in ``[0, 1)`` that returns, per bone, an in-plane rotation in degrees and
an optional ``(x, y)`` offset in bone space (``y`` runs along the bone, so for
the ``torso`` root it is "up"). Offsets are fractions of the character height.

The rig's bones lie in the picture plane with their local Z pointing at the
camera (see :mod:`rig`), so a positive rotation turns a bone counter-clockwise
on screen: ``upper_arm.L`` (on the right of the image) swings up and out with
positive angles, ``upper_arm.R`` with negative ones.

Characters without a pose have a single ``body`` bone; it gets the motion the
``torso`` would have, so bounces, sways and jumps still work on them.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Callable

if TYPE_CHECKING:  # bpy only at call time, so the list of animations is readable without Blender
    import bpy

Pose = dict[str, tuple[float, tuple[float, float]]]  # bone -> (degrees, (x, y) offset in character heights)


def _s(p: float, k: float = 1.0, ph: float = 0.0) -> float:
    return math.sin(2 * math.pi * (k * p + ph))


def idle(p: float) -> Pose:
    return {
        "torso": (1.5 * _s(p), (0.0, 0.006 * _s(p, 2))),
        "head": (3.0 * _s(p, 1, 0.2), (0, 0)),
        "upper_arm.L": (3.0 + 2.0 * _s(p, 1, 0.1), (0, 0)),
        "upper_arm.R": (-3.0 - 2.0 * _s(p, 1, 0.1), (0, 0)),
    }


def wave(p: float) -> Pose:
    return {
        "upper_arm.L": (120.0, (0, 0)),
        "forearm.L": (25.0 + 25.0 * _s(p, 2), (0, 0)),
        "head": (4.0 * _s(p), (0, 0)),
        "torso": (2.0 * _s(p), (0, 0)),
        "upper_arm.R": (-4.0, (0, 0)),
    }


def _gait(p: float, stride: float, bob: float, arm: float) -> Pose:
    s = _s(p)
    return {
        "torso": (2.5 * s, (0.0, bob * abs(_s(p, 1, 0.25)))),
        "thigh.L": (stride * s, (0, 0)),
        "thigh.R": (stride * s, (0, 0)),
        "shin.L": (-1.6 * stride * max(0.0, s), (0, 0)),
        "shin.R": (1.6 * stride * max(0.0, -s), (0, 0)),
        "upper_arm.L": (arm * -s + 4, (0, 0)),
        "upper_arm.R": (arm * -s - 4, (0, 0)),
        "forearm.L": (0.5 * arm * max(0.0, -s), (0, 0)),
        "forearm.R": (-0.5 * arm * max(0.0, s), (0, 0)),
        "head": (-1.5 * s, (0, 0)),
    }


def walk(p: float) -> Pose:
    return _gait(p, stride=10.0, bob=0.015, arm=12.0)


def run(p: float) -> Pose:
    pose = _gait(p, stride=18.0, bob=0.04, arm=30.0)
    pose["forearm.L"] = (60.0, (0, 0))
    pose["forearm.R"] = (-60.0, (0, 0))
    return pose


def jump(p: float) -> Pose:
    # 0-.25 crouch, .25-.65 airborne arc, .65-.8 landing squash, then settle.
    if p < 0.25:
        c = math.sin(math.pi * p / 0.25 * 0.5)
        y, arms, knee = -0.04 * c, -10 * c, 20 * c
    elif p < 0.65:
        t = (p - 0.25) / 0.4
        y, arms, knee = 0.25 * math.sin(math.pi * t), 120 * math.sin(math.pi * min(1.0, t * 1.5)), 0.0
    elif p < 0.8:
        c = math.sin(math.pi * (p - 0.65) / 0.15)
        y, arms, knee = -0.03 * c, 10 * c, 15 * c
    else:
        y, arms, knee = 0.0, 0.0, 0.0
    return {
        "torso": (0.0, (0.0, y)),
        "upper_arm.L": (arms, (0, 0)),
        "upper_arm.R": (-arms, (0, 0)),
        "thigh.L": (-knee * 0.5, (0, 0)),
        "thigh.R": (knee * 0.5, (0, 0)),
        "shin.L": (knee, (0, 0)),
        "shin.R": (-knee, (0, 0)),
    }


def nod(p: float) -> Pose:
    return {"head": (8.0 * _s(p, 2), (0, 0)), "torso": (1.0 * _s(p), (0, 0))}


def cheer(p: float) -> Pose:
    pump = _s(p, 2)
    return {
        "upper_arm.L": (115.0 + 10 * pump, (0, 0)),
        "upper_arm.R": (-115.0 - 10 * pump, (0, 0)),
        "forearm.L": (15 + 15 * pump, (0, 0)),
        "forearm.R": (-15 - 15 * pump, (0, 0)),
        "torso": (0.0, (0.0, 0.03 * abs(_s(p, 1)))),
        "head": (5.0 * _s(p), (0, 0)),
    }


def dance(p: float) -> Pose:
    s, s2 = _s(p), _s(p, 2)
    return {
        "torso": (8.0 * s, (0.03 * s, 0.015 * abs(s2))),
        "head": (-6.0 * s, (0, 0)),
        "upper_arm.L": (70.0 + 50.0 * s, (0, 0)),
        "upper_arm.R": (-70.0 + 50.0 * s, (0, 0)),
        "forearm.L": (40.0 * s2, (0, 0)),
        "forearm.R": (40.0 * s2, (0, 0)),
        "thigh.L": (6.0 * s, (0, 0)),
        "thigh.R": (6.0 * s, (0, 0)),
        "shin.L": (-10.0 * max(0.0, s), (0, 0)),
        "shin.R": (10.0 * max(0.0, -s), (0, 0)),
    }


def legacy_wave(p: float) -> Pose:
    """The original demo: both arms flap, head tilts (rig.add_demo_animation)."""
    s = _s(p)
    return {"upper_arm.L": (25 * s, (0, 0)), "forearm.L": (35 * s, (0, 0)), "upper_arm.R": (-25 * s, (0, 0)),
            "forearm.R": (-35 * s, (0, 0)), "head": (8 * s, (0, 0)), "torso": (3 * s, (0, 0))}


# name -> (cycle, default period in frames, description)
ANIMATIONS: dict[str, tuple[Callable[[float], Pose] | None, int, str]] = {
    "none": (None, 0, "Static pose"),
    "idle": (idle, 48, "Breathing and a gentle sway"),
    "wave": (wave, 24, "Raises one arm and waves"),
    "walk": (walk, 24, "Walk cycle (pair it with a path to move across the shot)"),
    "run": (run, 14, "Run cycle"),
    "jump": (jump, 36, "Crouch, jump and land"),
    "nod": (nod, 24, "Nods the head"),
    "cheer": (cheer, 20, "Both arms up, pumping"),
    "dance": (dance, 32, "Side-to-side dance"),
    "flap": (legacy_wave, 48, "The original demo wave"),
}


def list_animations() -> list[dict]:
    return [{"id": k, "period": v[1], "description": v[2]} for k, v in ANIMATIONS.items()]


def rig_height(arm: bpy.types.Object) -> float:
    zs = [v for b in arm.data.bones for v in (b.head_local.z, b.tail_local.z)]
    return max(max(zs) - min(min(zs), 0.0), 1e-3) if zs else 1.0


def apply(arm: bpy.types.Object, name: str, frame_start: int = 1, frame_end: int = 96,
          period: int | None = None, amplitude: float = 1.0, phase: float = 0.0, keys_per_cycle: int = 12) -> int:
    """Key the cycle over ``[frame_start, frame_end]``. Returns the number of keyed bones."""
    if name not in ANIMATIONS:
        raise ValueError(f"unknown animation {name!r}; choose from {list(ANIMATIONS)}")
    cycle, default_period, _ = ANIMATIONS[name]
    if cycle is None:
        return 0
    period = int(period or default_period)
    size = rig_height(arm)
    bones = arm.pose.bones
    keyed: set[str] = set()
    moves = {b for q in range(32) for b, (_, off) in cycle(q / 32).items() if any(off)}
    step = max(1, round(period / keys_per_cycle))
    frame = frame_start
    while True:
        p = ((frame - frame_start) / period + phase) % 1.0
        for bone, (deg, (ox, oy)) in cycle(p).items():
            pb = bones.get(bone)
            if pb is None and bone == "torso":
                pb = bones.get("body")
            if pb is None:
                continue
            pb.rotation_mode = "XYZ"
            pb.rotation_euler = (0.0, 0.0, math.radians(deg * amplitude))
            pb.keyframe_insert("rotation_euler", frame=frame)
            if bone in moves:
                pb.location = (ox * size * amplitude, oy * size * amplitude, 0.0)
                pb.keyframe_insert("location", frame=frame)
            keyed.add(pb.name)
        if frame >= frame_end:
            break
        frame = min(frame + step, frame_end)
    import rig  # bpy-only module, imported at call time

    rig.use_fk(arm, keyed)  # the cycle keys FK rotations; IK on those chains would override them
    return len(keyed)
