"""Stage 3: keypoints -> 3D joints inside the mesh -> bone list.

Keypoints come from SAM 3D Body (2D + 3D), a 2D pose model (RTMW / MediaPipe, from the 2D
pipeline's ``analyze.detect_pose``) or a template fitted to the silhouette. Names follow the
2D pipeline (``left_shoulder``... with "left" = the character's left, which is +X here).

A 2D keypoint fixes a joint's X and Z through the front ``View``; its depth (Y) is the middle
of the mesh's inside interval along that ray. When a ray crosses several intervals (a hand in
front of the belly), the one nearest the 3D hint (SAM 3D Body) or the parent joint wins.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

from . import geometry
from .geometry import View

log = logging.getLogger(__name__)

SIDES = (("left", "L"), ("right", "R"))

# SAM 3D Body (MHR70) / RTMW names -> ours
ALIASES = {
    "left_big_toe_tip": "left_foot_index", "right_big_toe_tip": "right_foot_index",
    "left_middle_tip": "left_hand_tip", "right_middle_tip": "right_hand_tip",
    "left_index": "left_hand_tip", "right_index": "right_hand_tip",
}

# Chains in placement order: (keypoint, parent keypoint whose depth breaks ties)
ORDER = [
    ("left_shoulder", None), ("right_shoulder", None), ("left_hip", None), ("right_hip", None),
    ("neck", None), ("nose", None), ("left_ear", None), ("right_ear", None),
    ("left_elbow", "left_shoulder"), ("right_elbow", "right_shoulder"),
    ("left_wrist", "left_elbow"), ("right_wrist", "right_elbow"),
    ("left_hand_tip", "left_wrist"), ("right_hand_tip", "right_wrist"),
    ("left_knee", "left_hip"), ("right_knee", "right_hip"),
    ("left_ankle", "left_knee"), ("right_ankle", "right_knee"),
]
REQUIRED = ["left_shoulder", "right_shoulder", "left_hip", "right_hip", "left_elbow", "right_elbow",
            "left_wrist", "right_wrist", "left_knee", "right_knee", "left_ankle", "right_ankle"]


@dataclass
class Bone:
    name: str
    head: list[float]
    tail: list[float]
    parent: str | None
    deform: bool = True
    connected: bool = False

    def to_dict(self) -> dict:
        return dict(self.__dict__)

    @classmethod
    def from_dict(cls, d: dict) -> "Bone":
        return cls(**d)


def canon(kp: dict) -> dict:
    out = {}
    for n, v in kp.items():
        out[ALIASES.get(n, n)] = v
    # keep the more specific name if both exist (middle finger tip over index)
    for src, dst in ALIASES.items():
        if src in kp and dst in kp and src.endswith("middle_tip"):
            out[dst] = kp[src]
    return out


def usable(kp: dict, vis: float = 0.3) -> bool:
    return all(n in kp and kp[n][2] >= vis for n in REQUIRED)


# ----------------------------------------------------------------------------- template


def template_keypoints(alpha: np.ndarray) -> dict:
    """A standing humanoid fitted to the silhouette's rows (upright A- or T-pose)."""
    m = alpha > 127
    ys, xs = np.nonzero(m)
    y0, y1 = ys.min(), ys.max()
    H = y1 - y0 + 1
    cx = float(np.median(xs))

    def row_runs(y):
        r = np.flatnonzero(m[int(np.clip(y, 0, m.shape[0] - 1))])
        if not len(r):
            return []
        cuts = np.flatnonzero(np.diff(r) > 1)
        starts = np.r_[r[0], r[cuts + 1]]
        ends = np.r_[r[cuts], r[-1]]
        return list(zip(starts, ends))

    def width(y):
        runs = row_runs(y)
        return sum(e - s + 1 for s, e in runs)

    # neck: narrowest row in the upper body
    cand = np.arange(int(y0 + 0.08 * H), int(y0 + 0.35 * H))
    neck_y = int(cand[np.argmin([width(y) for y in cand])])
    head_cy = (y0 + neck_y) / 2
    # crotch: first row (from the waist down) where the centre column is background
    crotch_y = int(y0 + 0.55 * H)
    for y in range(int(y0 + 0.4 * H), int(y0 + 0.8 * H)):
        if not m[y, int(cx)]:
            crotch_y = y
            break
    sh_y = neck_y + 0.04 * H
    torso_runs = row_runs(neck_y + 0.1 * H)
    run = min(torso_runs, key=lambda r: abs((r[0] + r[1]) / 2 - cx)) if torso_runs else (cx - 0.1 * H, cx + 0.1 * H)
    half = 0.4 * (run[1] - run[0])
    hip_y = crotch_y - 0.05 * H
    knee_y = (crotch_y + y1) / 2
    ankle_y = y1 - 0.04 * H

    def leg_x(y, side):
        runs = [r for r in row_runs(y) if ((r[0] + r[1]) / 2 - cx) * side > 0]
        if not runs:
            return cx + side * 0.06 * H
        r = min(runs, key=lambda r: abs((r[0] + r[1]) / 2 - cx))
        return (r[0] + r[1]) / 2

    kp = {"nose": [cx, head_cy, 1.0], "neck": [cx, float(neck_y), 1.0]}
    for side_name, sgn in (("left", 1), ("right", -1)):  # character's left = image right
        shx = cx + sgn * half
        band = (ys > sh_y) & (ys < crotch_y + 0.12 * H) & ((xs - cx) * sgn > 0)
        if band.any():
            score = np.abs(xs[band] - cx) + 0.35 * (ys[band] - sh_y)
            i = int(np.argmax(score))
            wx, wy = float(xs[band][i]), float(ys[band][i])
        else:
            wx, wy = shx + sgn * 0.05 * H, sh_y + 0.3 * H
        kp[f"{side_name}_shoulder"] = [shx, sh_y, 1.0]
        kp[f"{side_name}_wrist"] = [wx, wy, 1.0]
        kp[f"{side_name}_elbow"] = [(shx + wx) / 2 + sgn * 0.01 * H, (sh_y + wy) / 2, 1.0]
        kp[f"{side_name}_hip"] = [cx + sgn * 0.45 * half, hip_y, 1.0]
        kp[f"{side_name}_knee"] = [leg_x(knee_y, sgn), knee_y, 1.0]
        kp[f"{side_name}_ankle"] = [leg_x(ankle_y, sgn), ankle_y, 1.0]
    return kp


# ----------------------------------------------------------------------------- placement


def _depth_at(verts, faces, plane, view, hint, radius):
    """(plane point, depth) of the joint. A keypoint that misses the mesh (outside the
    silhouette) is pulled onto the nearest surface first."""
    iv = geometry.ray_intervals(verts, faces, plane, view)
    if not iv:
        p = geometry.project(verts, view)
        d = np.linalg.norm(p - plane, axis=1)
        k = int(d.argmin())
        near_v = np.linalg.norm(p - p[k], axis=1) < radius
        plane = p[near_v].mean(0)  # centre of the nearby limb, not its edge
        iv = geometry.ray_intervals(verts, faces, plane, view)
        if not iv:
            dz = geometry.depth(verts[near_v], view)
            return plane, 0.5 * (dz.min() + dz.max())
    if hint is None:
        near, far = max(iv, key=lambda t: t[1] - t[0])
    else:
        near, far = min(iv, key=lambda t: 0.0 if t[0] <= hint <= t[1] else min(abs(hint - t[0]), abs(hint - t[1])))
    return plane, 0.5 * (near + far)


def place_joints(kp: dict, verts: np.ndarray, faces: np.ndarray, view: View, kp3d: dict | None = None,
                 vis: float = 0.3) -> dict[str, np.ndarray]:
    """Return {name: xyz} for every usable keypoint plus derived joints (pelvis, spine...)."""
    h = float(np.ptp(verts[:, 2]))
    joints: dict[str, np.ndarray] = {}
    for name, parent in ORDER:
        v = kp.get(name)
        if v is None or v[2] < vis:
            continue
        x, z = view.to_plane(np.array(v[:2]))[0]
        if kp3d and name in kp3d:
            hint = float(kp3d[name][1])
        elif parent in joints:
            hint = float(joints[parent][1])
        else:
            hint = None
        (x, z), y = _depth_at(verts, faces, np.array([x, z]), "front", hint, 0.03 * h)
        joints[name] = np.array([x, y, z])
    return derive(joints, verts)


def from_3d(kp3d: dict, verts: np.ndarray) -> dict[str, np.ndarray]:
    """Joints straight from 3D keypoints already in our frame (SAM 3D Body mesh)."""
    joints = {n: np.asarray(kp3d[n], float) for n, _ in ORDER if n in kp3d}
    return derive(joints, verts)


def derive(j: dict[str, np.ndarray], verts: np.ndarray) -> dict[str, np.ndarray]:
    for n in REQUIRED:
        if n not in j:
            raise ValueError(f"no usable keypoint {n!r}")
    zmin, zmax = float(verts[:, 2].min()), float(verts[:, 2].max())
    h = zmax - zmin
    out = dict(j)
    sh_mid = (j["left_shoulder"] + j["right_shoulder"]) / 2
    pelvis = (j["left_hip"] + j["right_hip"]) / 2
    neck = j.get("neck", sh_mid)
    neck = np.array([neck[0], neck[1], max(neck[2], sh_mid[2])])
    # head centre: ears, else nose (pushed back into the skull), else straight up from the neck
    ears = [j[n] for n in ("left_ear", "right_ear") if n in j]
    if len(ears) == 2:
        head_c = (ears[0] + ears[1]) / 2
    elif "nose" in j:
        head_c = j["nose"].copy()
    else:
        head_c = neck + np.array([0, 0, 0.08 * h])
    # head top: highest vertex in a column around the head centre
    col = np.linalg.norm(verts[:, :2] - head_c[:2], axis=1) < 0.08 * h
    top_z = float(verts[col, 2].max()) if col.any() else zmax
    head_c = np.array([head_c[0], head_c[1], min(head_c[2], top_z - 0.02 * h)])
    head_base = neck + 0.35 * (head_c - neck)
    head_base[2] = max(head_base[2], neck[2] + 0.01 * h)
    head_top = np.array([head_base[0], head_c[1], top_z])
    out.update(
        pelvis=pelvis,
        spine=pelvis + 0.35 * (neck - pelvis),
        chest=pelvis + 0.7 * (neck - pelvis),
        neck=neck,
        head_base=head_base,
        head_top=head_top,
    )
    for side, s in SIDES:
        sh = j[f"{side}_shoulder"]
        out[f"clavicle.{s}"] = out["chest"] + 0.25 * (sh - out["chest"]) * np.array([1, 1, 0]) + \
            np.array([0, 0, 0.8 * (sh[2] - out["chest"][2])])
        wr, el = j[f"{side}_wrist"], j[f"{side}_elbow"]
        if f"{side}_hand_tip" not in j:
            out[f"{side}_hand_tip"] = wr + 0.45 * (wr - el)
        an = j[f"{side}_ankle"]
        foot = (np.abs(verts[:, 0] - an[0]) < 0.05 * h) & (verts[:, 2] < an[2] + 0.01 * h) & \
               (np.abs(verts[:, 1] - an[1]) < 0.15 * h)
        if foot.sum() >= 3:
            fv = verts[foot]
            front = fv[fv[:, 1] <= np.quantile(fv[:, 1], 0.1)]
            toe = np.array([front[:, 0].mean(), front[:, 1].mean(), zmin + 0.35 * (an[2] - zmin)])
        else:
            toe = an + np.array([0, -0.08 * h, -0.5 * (an[2] - zmin)])
        if toe[1] > an[1] - 0.02 * h:  # toes must point forward
            toe[1] = an[1] - 0.06 * h
        out[f"{side}_toe"] = toe
    return out


def bones(j: dict[str, np.ndarray], height: float) -> list[Bone]:
    def B(name, a, b, parent, deform=True, connected=False):
        ha, hb = np.asarray(a, float), np.asarray(b, float)
        if np.linalg.norm(hb - ha) < 0.01 * height:
            hb = ha + np.array([0, 0, 0.02 * height])
        return Bone(name, ha.tolist(), hb.tolist(), parent, deform, connected)

    out = [
        B("root", [0, 0, 0], [0, 0.15 * height, 0], None, deform=False),
        B("pelvis", j["pelvis"], j["spine"], "root"),
        B("spine", j["spine"], j["chest"], "pelvis", connected=True),
        B("chest", j["chest"], j["neck"], "spine", connected=True),
        B("neck", j["neck"], j["head_base"], "chest", connected=True),
        B("head", j["head_base"], j["head_top"], "neck", connected=True),
    ]
    for side, s in SIDES:
        out += [
            B(f"shoulder.{s}", j[f"clavicle.{s}"], j[f"{side}_shoulder"], "chest"),
            B(f"upper_arm.{s}", j[f"{side}_shoulder"], j[f"{side}_elbow"], f"shoulder.{s}", connected=True),
            B(f"forearm.{s}", j[f"{side}_elbow"], j[f"{side}_wrist"], f"upper_arm.{s}", connected=True),
            B(f"hand.{s}", j[f"{side}_wrist"], j[f"{side}_hand_tip"], f"forearm.{s}", connected=True),
            B(f"thigh.{s}", j[f"{side}_hip"], j[f"{side}_knee"], "pelvis"),
            B(f"shin.{s}", j[f"{side}_knee"], j[f"{side}_ankle"], f"thigh.{s}", connected=True),
            B(f"foot.{s}", j[f"{side}_ankle"], j[f"{side}_toe"], f"shin.{s}", connected=True),
        ]
    return out
