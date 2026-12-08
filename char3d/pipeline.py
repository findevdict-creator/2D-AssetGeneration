"""Image(s) -> ``Character3D`` (mesh parts + skeleton + colours). No Blender imports.

Stages, each freeing the GPU before the next:

1. cut-out of every view (reused 2D preprocess: IS-Net / BiRefNet / alpha);
2. keypoints (SAM 3D Body, RTMW, MediaPipe or a silhouette template);
3. mesh (Hunyuan3D-2mini / -2mv, PartCrafter, TripoSR, SAM 3D Body or inflation);
4. orientation check against the silhouette, scale to ``height`` metres, feet on the floor;
5. joints placed inside the mesh, bone list;
6. colours projected from the view(s).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

import analyze as analyze_mod
import models as models2d
from . import geometry, meshgen, registry, skeleton, texture
from .doc import Character3D, Part3D
from .geometry import View
from .meshgen import MeshOptions
from .views import ViewImage, load_views

log = logging.getLogger(__name__)

FLIP_FRONT_BACK = np.diag([-1.0, -1.0, 1.0])  # 180 degrees about Z


@dataclass
class Options3D:
    mesh_model: str = registry.default("mesh")
    skeleton_model: str = registry.default("skeleton")
    texture: str = registry.default("texture")
    height: float = 1.8  # metres
    bg: str = "auto"
    bg_model: str = models2d.default("background")
    side: str | None = None
    side_view: str = "left"  # which side the --side image shows: left | right
    back: str | None = None
    max_size: int = 1024
    vis: float = 0.3
    mesh: MeshOptions = field(default_factory=MeshOptions)


# ----------------------------------------------------------------------------- keypoints


def _sam_ready() -> bool:
    if not registry.available(registry.get("skeleton", "sam3d-body")):
        return False
    try:
        import torch

        return torch.cuda.is_available()
    except ImportError:
        return False


def keypoints(front: ViewImage, model: str, opt: Options3D) -> tuple[str, dict, dict | None]:
    """(source, 2D keypoints in front-view pixels, 3D keypoints in SAM's metric frame or None)."""
    tmpl = skeleton.template_keypoints(front.alpha)
    order = {"auto": (["sam3d-body"] if _sam_ready() else []) + ["rtmw", "mediapipe-full", "template"]}
    tried = []
    for m in order.get(model, [model, "template"]):
        try:
            if m == "template":
                return "template", tmpl, None
            if m == "sam3d-body":
                body = meshgen.sam3d_body(front, opt.mesh)
                kp2, kp3 = skeleton.canon(body["keypoints_2d"]), skeleton.canon(body["keypoints_3d"])
            else:
                if model == "auto" and not registry.available(registry.get("skeleton", m)):
                    continue
                kp2, kp3 = skeleton.canon(analyze_mod.detect_pose(front.rgb, front.alpha, m)), None
        except Exception as exc:
            if model != "auto":
                raise
            tried.append(f"{m}: {exc}")
            continue
        if kp2 and skeleton.usable(kp2, opt.vis):
            return m, kp2, kp3
        if kp2:
            missing = [n for n in skeleton.REQUIRED if n not in kp2 or kp2[n][2] < opt.vis]
            log.warning("pose %s: no %s; taking those from the template", m, ", ".join(missing))
            for n in missing:
                kp2[n] = tmpl[n]
            return f"{m}+template", kp2, kp3
        tried.append(f"{m}: no person found")
    log.warning("no pose model found the character (%s); using the template skeleton", "; ".join(tried))
    return "template", tmpl, None


def _suggest_parts(kp: dict, vis: float) -> int:
    """PartCrafter part count from the pose: head, torso, two arms, two legs, plus shoes when
    the feet are visible (we don't call its Gemini part-count helper)."""
    n = 6
    if all(n_ in kp and kp[n_][2] >= vis for n_ in ("left_ankle", "right_ankle")):
        n += 2
    return n


# ----------------------------------------------------------------------------- orientation


def _feet_forward(v: np.ndarray) -> float:
    """How far (in fractions of the height) the feet stick out towards -Y past the shins.
    Positive = the character faces -Y, as it should."""
    z0, h = v[:, 2].min(), np.ptp(v[:, 2])
    feet = v[v[:, 2] < z0 + 0.05 * h]
    shins = v[(v[:, 2] > z0 + 0.12 * h) & (v[:, 2] < z0 + 0.25 * h)]
    if len(feet) < 5 or len(shins) < 5:
        return 0.0
    return float((np.median(shins[:, 1]) - np.quantile(feet[:, 1], 0.05)) -
                 (np.quantile(feet[:, 1], 0.95) - np.median(shins[:, 1]))) / max(h, 1e-9)


def orient(raw: meshgen.RawMesh, views: dict[str, ViewImage]) -> tuple[np.ndarray, dict]:
    if raw.canonical:
        return np.eye(3), {"orientation": "built in our frame"}
    allv = np.concatenate([p.verts for p in raw.parts])
    allf = np.concatenate(_offset_faces(raw.parts))
    extra = {n: v.alpha for n, v in views.items() if n != "front"}
    rot, rep = geometry.auto_orient(allv, allf, views["front"].alpha, prior=raw.prior, extra=extra)
    # Front and back silhouettes mirror each other: let the feet decide when the scores tie.
    alt = FLIP_FRONT_BACK @ rot
    iou_alt = float(np.mean([geometry.silhouette_iou(allv @ alt.T, allf, v.alpha, n) for n, v in views.items()]))
    fwd, fwd_alt = _feet_forward(allv @ rot.T), _feet_forward(allv @ alt.T)
    rep.update(iou_flipped=iou_alt, feet_forward=fwd)
    if iou_alt >= rep["iou"] - 0.03 and fwd < -0.01 and fwd_alt > 0.01:
        log.info("orientation: feet point backwards, turning the mesh around")
        rot, rep["iou"], rep["turned_by_feet"] = alt, iou_alt, True
    log.info("orientation: silhouette IoU %.2f (best of 24: %.2f)", rep["iou"], rep["best_iou"])
    return rot, rep


def _offset_faces(parts) -> list[np.ndarray]:
    out, off = [], 0
    for p in parts:
        out.append(p.faces + off)
        off += len(p.verts)
    return out


# ----------------------------------------------------------------------------- SAM depth hint


def _sam_hint(kp2: dict, kp3: dict, front_fit: View, mesh_v: np.ndarray) -> dict:
    """SAM 3D Body's 3D keypoints moved into the generated mesh's space (similarity on X/Z from
    the 2D keypoints, depth centred on the mesh), used to pick the right interval along a ray."""
    names = [n for n in skeleton.REQUIRED if n in kp3 and n in kp2]
    if len(names) < 4:
        return {}
    src = np.array([[kp3[n][0], kp3[n][2]] for n in names])
    dst = front_fit.to_plane(np.array([kp2[n][:2] for n in names]))
    sc, dc = src.mean(0), dst.mean(0)
    s = np.sqrt(((dst - dc) ** 2).sum() / max(((src - sc) ** 2).sum(), 1e-12))
    ys = np.array([kp3[n][1] for n in names])
    y_off = float(np.median(mesh_v[:, 1])) - s * float(ys.mean())
    return {n: [float(dc[0] + s * (v[0] - sc[0])), float(s * v[1] + y_off), float(dc[1] + s * (v[2] - sc[1]))]
            for n, v in kp3.items()}


# ----------------------------------------------------------------------------- run


def run(front: str, opt: Options3D | None = None) -> Character3D:
    opt = opt or Options3D()
    views = load_views(front, opt.side, opt.side_view, opt.back, opt.bg, opt.bg_model, opt.max_size)

    src, kp2, kp3 = keypoints(views["front"], opt.skeleton_model, opt)
    log.info("keypoints: %s (%d points)", src, len(kp2))

    raw = meshgen.generate(opt.mesh_model, views, opt.mesh, n_parts=_suggest_parts(kp2, opt.vis))

    parts = []
    for p in raw.parts:
        v, f = geometry.largest_components(p.verts, p.faces, 0.02 if len(raw.parts) == 1 else 0.01)
        parts.append(meshgen.MeshPart(p.name, v, f))
    raw.parts = parts
    rot, orient_rep = orient(raw, views)
    verts = [p.verts @ rot.T for p in raw.parts]
    verts, scale = geometry.normalise(verts, opt.height)
    allv = np.concatenate(verts)
    faces = [geometry.orient_outward(v, p.faces) for v, p in zip(verts, raw.parts)]
    allf = np.concatenate(_offset_faces([meshgen.MeshPart("", v, f) for v, f in zip(verts, faces)]))
    fits = {n: View.fit(n, allv, img.alpha) for n, img in views.items()}

    if raw.body is not None:
        # SAM 3D Body mesh: its own joints are inside it already; same transform as the mesh.
        lo = np.concatenate([p.verts for p in raw.parts]) @ rot.T
        shift = np.array([(lo[:, 0].min() + lo[:, 0].max()) / 2, (lo[:, 1].min() + lo[:, 1].max()) / 2,
                          lo[:, 2].min()])
        k3 = {n: ((np.asarray(v) @ rot.T) - shift) * scale for n, v in skeleton.canon(raw.body["keypoints_3d"]).items()}
        joints = skeleton.from_3d(k3, allv)
    else:
        hint = _sam_hint(kp2, kp3, fits["front"], allv) if kp3 else None
        joints = skeleton.place_joints(kp2, allv, allf, fits["front"], hint, opt.vis)
    bones = skeleton.bones(joints, opt.height)

    out_parts = []
    for p, v, f in zip(raw.parts, verts, faces):
        cols = texture.vertex_colors(v, f, views, fits) if opt.texture == "project" else None
        out_parts.append(Part3D(p.name, v, f, cols))

    meta = {
        "mesh_model": opt.mesh_model, "skeleton": src, "texture": opt.texture,
        "views": {n: {"path": v.path, "bg": v.bg_method} for n, v in views.items()},
        "orientation": {k: (round(v, 3) if isinstance(v, float) else v) for k, v in orient_rep.items()},
        "keypoints_2d": {k: [round(float(c), 2) for c in v] for k, v in kp2.items()},
        **{k: v for k, v in raw.meta.items() if k != "model"},
    }
    doc = Character3D(front, opt.height, out_parts, {k: np.asarray(v).tolist() for k, v in joints.items()},
                      bones, meta, views["front"].rgba())
    log.info("character: %s", doc.stats())
    return doc
