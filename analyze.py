"""Stage 2: find the character's pose and split the silhouette into body parts.

* Pose (``pose_model``, see ``models.py``):
  - MediaPipe Pose Landmarker (Tasks API; the old ``mp.solutions`` API is gone).
    The model file is downloaded once into ``~/.cache/gp_pipeline``.
  - RTMW / RTMPose through ``rtmlib`` (ONNX Runtime, no torch). RTMW is trained
    on Human-Art too, so it copes with cartoons. The person box comes from the
    alpha mask, so no person detector is needed (detectors miss cartoons).
* Parts (``parts_model``):
  - ``geometric``: every foreground pixel goes to the nearest "bone core"
    (a polyline for limbs, a polygon for the torso, a disc for the head).
  - ``sam``: Segment Anything prompted with each bone's keypoints (positive)
    and the other bones' keypoints (negative); pixels SAM leaves unclaimed fall
    back to the nearest bone.
  - ``cloth``: U²-Net cloth parsing; upper-garment pixels may only go to the
    torso/arms and lower-garment pixels only to the legs, then nearest bone.
  All give exactly the parts the rig in ``rig.py`` binds to.

No Blender imports here.
"""

from __future__ import annotations

import importlib.util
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

# Joints between parts: (parent part, child part, keypoint at the joint).
# Used for joint caps (vectorize) and smooth skinning (rig).
JOINTS = [
    ("torso", "head", "neck"),
    ("torso", "upper_arm.L", "left_shoulder"),
    ("torso", "upper_arm.R", "right_shoulder"),
    ("upper_arm.L", "forearm.L", "left_elbow"),
    ("upper_arm.R", "forearm.R", "right_elbow"),
    ("torso", "thigh.L", "left_hip"),
    ("torso", "thigh.R", "right_hip"),
    ("thigh.L", "shin.L", "left_knee"),
    ("thigh.R", "shin.R", "right_knee"),
]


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


def _on_white(rgb: np.ndarray, alpha: np.ndarray | None) -> np.ndarray:
    """Composite on white so the background doesn't confuse the models."""
    if alpha is None:
        return np.ascontiguousarray(rgb)
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    return np.ascontiguousarray((rgb * a + 255 * (1 - a)).astype(np.uint8))


def _pose_mediapipe(img: np.ndarray, variant: str = "full") -> dict[str, list[float]]:
    try:
        import mediapipe as mp
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision
    except ImportError:
        log.warning("mediapipe not installed; skipping pose detection")
        return {}
    h, w = img.shape[:2]
    options = vision.PoseLandmarkerOptions(
        base_options=mp_python.BaseOptions(model_asset_path=str(_model_path(variant))),
        running_mode=vision.RunningMode.IMAGE,
        num_poses=1,
        min_pose_detection_confidence=0.3,
        min_pose_presence_confidence=0.3,
    )
    with vision.PoseLandmarker.create_from_options(options) as landmarker:
        result = landmarker.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=img))
    if not result.pose_landmarks:
        return {}
    lms = result.pose_landmarks[0]
    out = {}
    for name, idx in LANDMARKS.items():
        lm = lms[idx]
        vis = float(lm.visibility if lm.visibility is not None else 1.0)
        out[name] = [float(lm.x * w), float(lm.y * h), vis]
    return out


# rtmlib ONNX checkpoints (zips; rtmlib caches them under ~/.cache/rtmlib and
# falls back to its Hugging Face mirror if download.openmmlab.com is down).
_RTM = "https://download.openmmlab.com/mmpose/v1/projects/"
RTM_MODELS = {
    "rtmw": (_RTM + "rtmw/onnx_sdk/rtmw-dw-x-l_simcc-cocktail14_270e-384x288_20231122.zip", (288, 384)),
    "rtmpose": (_RTM + "rtmposev1/onnx_sdk/rtmpose-m_simcc-body7_pt-body7_420e-256x192-e48f03d0_20230504.zip", (192, 256)),
}
# COCO(-WholeBody) keypoint indices. Wholebody adds feet (17-22) and hands
# (91-111 left, 112-132 right; +8 is the index finger tip).
COCO_LANDMARKS = {
    "nose": 0, "left_ear": 3, "right_ear": 4,
    "left_shoulder": 5, "right_shoulder": 6, "left_elbow": 7, "right_elbow": 8,
    "left_wrist": 9, "right_wrist": 10, "left_hip": 11, "right_hip": 12,
    "left_knee": 13, "right_knee": 14, "left_ankle": 15, "right_ankle": 16,
}
WHOLEBODY_EXTRA = {"left_foot_index": 17, "right_foot_index": 20, "left_index": 99, "right_index": 120}
_rtm_cache: dict = {}


def mask_bbox(alpha: np.ndarray, pad: float = 0.05) -> list[float]:
    ys, xs = np.nonzero(alpha > 127)
    if not len(xs):
        h, w = alpha.shape
        return [0.0, 0.0, float(w), float(h)]
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    p = pad * max(x1 - x0, y1 - y0)
    return [float(x0 - p), float(y0 - p), float(x1 + p), float(y1 + p)]


def _pose_rtm(img: np.ndarray, alpha: np.ndarray | None, model: str) -> dict[str, list[float]]:
    try:
        from rtmlib import RTMPose
    except ImportError as exc:
        raise ImportError(f"pose model {model!r} needs rtmlib: pip install rtmlib") from exc
    url, size = RTM_MODELS[model]
    if model not in _rtm_cache:
        _rtm_cache[model] = RTMPose(url, model_input_size=size, backend="onnxruntime", device="cpu")
    bbox = mask_bbox(alpha) if alpha is not None else [0, 0, img.shape[1], img.shape[0]]
    kpts, scores = _rtm_cache[model](img[..., ::-1].copy(), bboxes=[bbox])  # rtmlib expects BGR
    kpts, scores = np.asarray(kpts)[0], np.asarray(scores)[0]
    names = dict(COCO_LANDMARKS)
    if len(kpts) >= 133:
        names.update(WHOLEBODY_EXTRA)
    out = {n: [float(kpts[i, 0]), float(kpts[i, 1]), float(min(1.0, scores[i]))] for n, i in names.items()}
    good = sum(out[n][2] >= 0.3 for n in ("left_shoulder", "right_shoulder", "left_hip", "right_hip"))
    return out if good >= 2 else {}


def detect_pose(rgb: np.ndarray, alpha: np.ndarray | None = None, model: str = "auto") -> dict[str, list[float]]:
    """Return {landmark_name: [x_px, y_px, visibility]} or {} if no person found.

    ``model`` is a pose choice from ``models.py``: auto, mediapipe-{full,heavy,lite}, rtmw, rtmpose, none.
    """
    if model == "none":
        return {}
    img = _on_white(rgb, alpha)
    if model.startswith("mediapipe"):
        return _pose_mediapipe(img, model.split("-", 1)[1] if "-" in model else "full")
    if model in RTM_MODELS:
        return _pose_rtm(img, alpha, model)
    if model != "auto":
        raise ValueError(f"unknown pose model {model!r}")
    kp = _pose_mediapipe(img, "full")
    if not kp and importlib.util.find_spec("rtmlib") is not None:
        log.info("pose: MediaPipe found nobody, trying RTMW")
        try:
            kp = _pose_rtm(img, alpha, "rtmw")
        except Exception as exc:  # download blocked etc.
            log.warning("RTMW unavailable (%s)", exc)
    return kp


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


def _bone_distances(alpha: np.ndarray, kp: dict, chains: dict) -> tuple[list[str], np.ndarray, float]:
    """Distance of every pixel to each part's bone core: (names, KxHxW float32, shoulder width)."""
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
    return names, dists, sw


def _finish_labels(labels: np.ndarray, fg: np.ndarray) -> np.ndarray:
    labels = cv2.medianBlur(labels.astype(np.uint8), 5).astype(np.int16)  # smooth ragged borders
    labels[~fg] = -1
    return labels


def segment_parts(alpha: np.ndarray, kp: dict, vis: float = 0.3, rgb: np.ndarray | None = None,
                  model: str = "cloth") -> tuple[np.ndarray, list[str]]:
    """Label every foreground pixel with a part index. ``model``: geometric | sam | cloth."""
    fg = alpha > 127
    chains = derive_skeleton(kp, alpha, vis)
    if not chains:
        labels = np.where(fg, 0, -1).astype(np.int16)
        return labels, ["body"]
    names, dists, sw = _bone_distances(alpha, kp, chains)

    learned = {"cloth": lambda: _labels_cloth(rgb, alpha, names, dists),
               "sam": lambda: _labels_sam(rgb, alpha, names, chains, dists, sw)}
    if model not in learned and model != "geometric":
        raise ValueError(f"unknown parts model {model!r}")
    if model in learned and rgb is not None:
        try:
            return _finish_labels(learned[model](), fg), names
        except Exception as exc:  # rembg missing, download blocked, ...
            log.warning("parts model %s unavailable (%s); using nearest bone", model, exc)
    return _finish_labels(np.argmin(dists, axis=0), fg), names


# --- clothing parsing (rembg u2net_cloth_seg: 0 other, 1 upper, 2 lower, 3 full body garment)

_UPPER = ("torso", "upper_arm", "forearm")
_LOWER = ("thigh", "shin")


def cloth_classes(rgb: np.ndarray, alpha: np.ndarray | None = None) -> np.ndarray:
    from PIL import Image
    from rembg import new_session

    sess = _session("u2net_cloth_seg", new_session)
    img = Image.fromarray(_on_white(rgb, alpha))
    out = sess.inner_session.run(None, sess.normalize(img, (0.485, 0.456, 0.406), (0.229, 0.224, 0.225), (768, 768)))
    pred = np.argmax(out[0], axis=1)[0].astype(np.uint8)
    return cv2.resize(pred, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)


def _labels_cloth(rgb, alpha, names, dists) -> np.ndarray:
    cls = cloth_classes(rgb, alpha)
    big = np.float32(1e6)
    d = dists.copy()
    for i, n in enumerate(names):
        base = n.split(".")[0]
        if base == "head":  # hair and hoods are often parsed as the upper garment; let distance decide
            continue
        if base not in _UPPER:
            d[i][cls == 1] += big  # upper garment: torso / arms only
        if base not in _LOWER:
            d[i][cls == 2] += big  # lower garment: legs only
    log.info("cloth parsing: upper %.0f%%, lower %.0f%%, full %.0f%% of the image",
             *(100 * (cls == k).mean() for k in (1, 2, 3)))
    return np.argmin(d, axis=0)


# --- Segment Anything prompted with the skeleton (rembg's ONNX export of SAM ViT-B)

_sessions: dict = {}


def _session(name, factory, **kw):
    if name not in _sessions:
        _sessions[name] = factory(name, **kw)
    return _sessions[name]


class SamPredictor:
    """Run the SAM image encoder once, then the prompt decoder once per part."""

    INPUT = (684, 1024)  # (h, w) the exported encoder expects

    def __init__(self, rgb: np.ndarray, model: str = "sam_vit_b_01ec64", quant: bool = True):
        from rembg import new_session

        sess = _session("sam", new_session, sam_model=model, sam_quant=quant)
        self.decoder = sess.decoder
        h, w = rgb.shape[:2]
        self.size = (h, w)
        self.scale = min(self.INPUT[1] / w, self.INPUT[0] / h)
        m = np.float32([[self.scale, 0, 0], [0, self.scale, 0]])
        img = cv2.warpAffine(rgb, m, (self.INPUT[1], self.INPUT[0]), flags=cv2.INTER_LINEAR)
        name = sess.encoder.get_inputs()[0].name
        self.embedding = sess.encoder.run(None, {name: img.astype(np.float32)})[0]

    def logits(self, pos: np.ndarray, neg: np.ndarray | None = None) -> np.ndarray:
        """HxW mask logits for positive / negative (x, y) points in image pixels."""
        neg = np.zeros((0, 2)) if neg is None else np.asarray(neg, np.float64).reshape(-1, 2)
        pts = np.concatenate([np.asarray(pos, np.float64).reshape(-1, 2), neg, [[0.0, 0.0]]]) * self.scale
        lab = np.concatenate([np.ones(len(pos)), np.zeros(len(neg)), [-1]])
        out = self.decoder.run(None, {
            "image_embeddings": self.embedding,
            "point_coords": pts[None].astype(np.float32),
            "point_labels": lab[None].astype(np.float32),
            "mask_input": np.zeros((1, 1, 256, 256), np.float32),
            "has_mask_input": np.zeros(1, np.float32),
            "orig_im_size": np.array(self.INPUT, np.float32),
        })[0][0, 0]
        m = np.float32([[1 / self.scale, 0, 0], [0, 1 / self.scale, 0]])
        h, w = self.size
        return cv2.warpAffine(out.astype(np.float32), m, (w, h), flags=cv2.INTER_LINEAR, borderValue=-20.0)


def _prompt_points(name: str, chain: list, n: int = 3) -> np.ndarray:
    pts = np.asarray(chain, np.float64)
    if name == "torso":  # polygon: centre plus points between the centre and each corner
        c = pts.mean(0)
        return np.vstack([c, c + 0.45 * (pts - c)])
    if name == "head":
        return pts[1:2]
    out = []  # points along the bone, away from the joints (they are ambiguous)
    seg = np.linalg.norm(np.diff(pts, axis=0), axis=1)
    total = seg.sum()
    if total < 1:
        return pts[:1]
    for t in np.linspace(0.25, 0.75, n) * total:
        i = min(int(np.searchsorted(np.cumsum(seg), t)), len(seg) - 1)
        f = (t - (np.cumsum(seg)[i] - seg[i])) / max(seg[i], 1e-6)
        out.append(pts[i] + f * (pts[i + 1] - pts[i]))
    return np.array(out)


SAM_DIST_WEIGHT = 30.0  # logit units per shoulder width away from the bone


def _labels_sam(rgb, alpha, names, chains, dists, sw) -> np.ndarray:
    sam = SamPredictor(_on_white(rgb, alpha))
    fg = alpha > 127
    prompts = {n: _prompt_points(n, chains[n]) for n in names}
    scores = np.empty_like(dists)
    blur = max(1.0, 0.03 * sw)
    for i, n in enumerate(names):
        neg = np.vstack([prompts[o] for o in names if o != n])
        lg = cv2.GaussianBlur(np.clip(sam.logits(prompts[n], neg), -10, 10), (0, 0), blur)
        # SAM decides near the boundaries it sees in the drawing; the bone distance
        # breaks ties and stops a sleeve prompt from claiming the whole hoodie.
        scores[i] = lg - SAM_DIST_WEIGHT * np.maximum(dists[i], 0) / sw
        log.debug("sam %s: %.0f px", n, ((lg > 0) & fg).sum())
    labels = np.argmax(scores, axis=0)
    return _drop_islands(labels, fg, np.argmin(dists, axis=0), len(names))


def _drop_islands(labels: np.ndarray, fg: np.ndarray, fallback: np.ndarray, n: int, frac: float = 0.15) -> np.ndarray:
    """Pieces of a part that are small and detached from its main body take the fallback label."""
    labels = labels.copy()
    for i in range(n):
        m = ((labels == i) & fg).astype(np.uint8)
        k, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        if k <= 2:
            continue
        areas = stats[1:, cv2.CC_STAT_AREA]
        for j in np.nonzero(areas < frac * areas.max())[0]:
            sel = cc == j + 1
            labels[sel] = fallback[sel] if (fallback[sel] != i).any() else labels[sel]
    return labels


def analyze(rgb: np.ndarray, alpha: np.ndarray, use_pose: bool = True, vis: float = 0.3,
            pose_model: str = "auto", parts_model: str = "cloth") -> Analysis:
    kp = detect_pose(rgb, alpha, pose_model) if use_pose else {}
    labels, names = segment_parts(alpha, kp, vis, rgb=rgb, model=parts_model)
    log.info("analyze: %d keypoints (%s), parts=%s (%s)", len(kp), pose_model, names, parts_model)
    return Analysis(keypoints=kp, labels=labels, part_names=names)
