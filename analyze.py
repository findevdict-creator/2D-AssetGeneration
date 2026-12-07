"""Stage 2: find the character's pose and split the silhouette into body parts.

* Pose: MediaPipe Pose Landmarker (Tasks API, ``mediapipe>=0.10.14``; the old
  ``mp.solutions`` API is gone in current releases). The model file is
  downloaded once into ``~/.cache/gp_pipeline``.
* Parts: every foreground pixel is assigned to the nearest "bone core"
  (a polyline for limbs, a polygon for the torso, a disc for the head). This
  is crude next to a learned human-parsing model, but it needs no extra
  weights, works on drawings as well as photos, and gives exactly the parts
  that the rig in ``rig.py`` binds to.

No Blender imports here.
"""

from __future__ import annotations

import logging
import os
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_{variant}/float16/latest/pose_landmarker_{variant}.task"
)
MODEL_DIR = Path(os.environ.get("GP_PIPELINE_MODELS", Path.home() / ".cache" / "gp_pipeline"))

# MediaPipe pose landmark indices we use. "left" is the character's left.
LANDMARKS = {
    "nose": 0,
    "left_ear": 7,
    "right_ear": 8,
    "left_shoulder": 11,
    "right_shoulder": 12,
    "left_elbow": 13,
    "right_elbow": 14,
    "left_wrist": 15,
    "right_wrist": 16,
    "left_index": 19,
    "right_index": 20,
    "left_hip": 23,
    "right_hip": 24,
    "left_knee": 25,
    "right_knee": 26,
    "left_ankle": 27,
    "right_ankle": 28,
    "left_foot_index": 31,
    "right_foot_index": 32,
}

# Part name -> draw order (low = back). Names double as bone names in rig.py.
PART_Z = {
    "thigh.L": 0,
    "thigh.R": 0,
    "shin.L": 1,
    "shin.R": 1,
    "torso": 2,
    "head": 3,
    "upper_arm.L": 4,
    "upper_arm.R": 4,
    "forearm.L": 5,
    "forearm.R": 5,
    "body": 0,  # fallback when no pose is found
}


@dataclass
class Analysis:
    keypoints: dict[str, list[float]] = field(default_factory=dict)  # name -> [x, y, vis] in px
    labels: np.ndarray | None = None  # HxW int16, -1 = background, else index into part_names
    part_names: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------- pose


def _model_path(variant: str = "full") -> Path:
    path = MODEL_DIR / f"pose_landmarker_{variant}.task"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = POSE_MODEL_URL.format(variant=variant)
        log.info("downloading %s", url)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


def detect_pose(rgb: np.ndarray, alpha: np.ndarray | None = None, variant: str = "full") -> dict[str, list[float]]:
    """Return {landmark_name: [x_px, y_px, visibility]} or {} if no person found."""
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError:
        log.warning("mediapipe not installed; skipping pose detection")
        return {}

    img = rgb
    if alpha is not None:  # composite on white so the background doesn't confuse the model
        a = (alpha.astype(np.float32) / 255.0)[..., None]
        img = (rgb * a + 255 * (1 - a)).astype(np.uint8)
    h, w = img.shape[:2]

    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(_model_path(variant))),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
    if not result.pose_landmarks:
        return {}
    lms = result.pose_landmarks[0]
    out = {}
    for name, idx in LANDMARKS.items():
        lm = lms[idx]
        vis = float(lm.visibility if lm.visibility is not None else 1.0)
        out[name] = [float(lm.x * w), float(lm.y * h), vis]
    return out


# ------------------------------------------------------------------ segmentation


def _pt(kp: dict, name: str, vis: float):
    v = kp.get(name)
    if v is None or v[2] < vis:
        return None
    return np.array(v[:2], np.float64)


def derive_skeleton(kp: dict, alpha: np.ndarray, vis: float = 0.3) -> dict[str, list[np.ndarray]]:
    """Turn raw landmarks into per-part joint chains (in pixels).

    Returns {part_name: [p0, p1, ...]}; the torso entry is a 4-point polygon
    (l_shoulder, r_shoulder, r_hip, l_hip). Also adds derived keypoints
    (neck, hip_mid, head_top, head_center) into ``kp`` for the rig.
    """
    P = lambda n: _pt(kp, n, vis)  # noqa: E731
    ls, rs = P("left_shoulder"), P("right_shoulder")
    if ls is None or rs is None:
        return {}
    sw = max(np.linalg.norm(ls - rs), 1.0)  # shoulder width, our unit of scale
    lh, rh = P("left_hip"), P("right_hip")
    down = np.array([0.0, 1.6 * sw])
    if lh is None or rh is None:  # upper-body shot: fake hips at the image bottom
        lh = ls + down
        rh = rs + down
        legs = False
    else:
        legs = True
    neck = (ls + rs) / 2
    hip_mid = (lh + rh) / 2

    chains: dict[str, list[np.ndarray]] = {"torso": [ls, rs, rh, lh]}

    # Head: centre between the ears (or the nose), top = continue the spine.
    ears = [p for p in (P("left_ear"), P("right_ear")) if p is not None]
    nose = P("nose")
    if ears or nose is not None:
        center = np.mean(ears, axis=0) if len(ears) == 2 else (nose if nose is not None else ears[0])
        up = center - neck
        up = up / max(np.linalg.norm(up), 1e-6)
        radius = max(0.45 * sw, np.linalg.norm(ears[0] - ears[1]) * 0.75 if len(ears) == 2 else 0.0)
        head_top = center + up * radius
        chains["head"] = [neck + up * 0.15 * sw, center, head_top]
        kp["head_center"] = [*center.tolist(), 1.0]
        kp["head_top"] = [*head_top.tolist(), 1.0]

    for side, s in (("left", "L"), ("right", "R")):
        sh, el, wr, idx = P(f"{side}_shoulder"), P(f"{side}_elbow"), P(f"{side}_wrist"), P(f"{side}_index")
        if el is not None:
            chains[f"upper_arm.{s}"] = [sh, el]
            if wr is not None:
                hand = idx if idx is not None else wr + (wr - el) * 0.3
                chains[f"forearm.{s}"] = [el, wr, hand]
        if legs:
            hp, kn, an, ft = P(f"{side}_hip"), P(f"{side}_knee"), P(f"{side}_ankle"), P(f"{side}_foot_index")
            if kn is not None:
                chains[f"thigh.{s}"] = [hp, kn]
                if an is not None:
                    chains[f"shin.{s}"] = [kn, an] + ([ft] if ft is not None else [])

    kp["neck"] = [*neck.tolist(), 1.0]
    kp["hip_mid"] = [*hip_mid.tolist(), 1.0 if legs else 0.0]
    return chains


def segment_parts(alpha: np.ndarray, kp: dict, vis: float = 0.3) -> tuple[np.ndarray, list[str]]:
    fg = alpha > 127
    chains = derive_skeleton(kp, alpha, vis)
    if not chains:
        labels = np.where(fg, 0, -1).astype(np.int16)
        return labels, ["body"]

    h, w = alpha.shape
    ls, rs = np.array(kp["left_shoulder"][:2]), np.array(kp["right_shoulder"][:2])
    sw = max(np.linalg.norm(ls - rs), 1.0)
    names = sorted(chains, key=lambda n: (PART_Z.get(n, 0), n))
    dists = np.empty((len(names), h, w), np.float32)
    for i, name in enumerate(names):
        core = np.full((h, w), 255, np.uint8)  # 0 where the core is
        pts = np.round(np.array(chains[name])).astype(np.int32)
        bias = 0.0
        if name == "torso":
            cv2.fillPoly(core, [pts], 0)
        elif name == "head":
            cv2.circle(core, tuple(pts[1]), int(0.25 * sw), 0, -1)
            cv2.polylines(core, [pts], False, 0, 1)
        else:
            cv2.polylines(core, [pts], False, 0, 1)
            bias = 0.12 * sw  # limbs win inside this radius, even over the torso
        d = cv2.distanceTransform(core, cv2.DIST_L2, 5)
        dists[i] = d - bias
    labels = np.argmin(dists, axis=0).astype(np.uint8)
    labels = cv2.medianBlur(labels, 5).astype(np.int16)  # smooth ragged borders
    labels[~fg] = -1
    return labels, names


def analyze(rgb: np.ndarray, alpha: np.ndarray, use_pose: bool = True, vis: float = 0.3) -> Analysis:
    kp = detect_pose(rgb, alpha) if use_pose else {}
    labels, names = segment_parts(alpha, kp, vis)
    log.info("analyze: %d keypoints, parts=%s", len(kp), names)
    return Analysis(keypoints=kp, labels=labels, part_names=names)
