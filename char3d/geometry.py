"""Mesh geometry helpers in numpy (no torch, no bpy).

Canonical frame used everywhere in ``char3d`` (Blender's): Z up, the character faces -Y
(towards a front camera at -Y), its left hand is at +X, feet on z = 0, metres.

* ``auto_orient`` picks which of the 24 axis-aligned rotations makes a generated mesh's
  front silhouette match the input mask. Every model has its own axis convention (and some
  are not documented), so this is measured instead of trusted.
* ``View`` maps between an orthographic view of the mesh (front, back, left, right) and the
  pixels of the matching input image, by fitting the mesh's silhouette box to the mask box.
* ``ray_intervals`` casts a ray through the mesh along a view axis and returns the
  inside intervals; the skeleton stage puts joints in the middle of the right one.
"""

from __future__ import annotations

import itertools
from dataclasses import dataclass

import cv2
import numpy as np

# ----------------------------------------------------------------------------- rotations


def _all_rotations() -> list[np.ndarray]:
    """The 24 proper rotations that map axes to axes."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            m = np.zeros((3, 3))
            for i, (p, s) in enumerate(zip(perm, signs)):
                m[i, p] = s
            if np.linalg.det(m) > 0:
                out.append(m)
    return out


ROTATIONS = _all_rotations()

# Common conventions, as rotations from the model's frame to ours.
# glTF / most 3D generators: Y up, front towards +Z.
Y_UP_FRONT_PZ = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], float)
# Z up, front towards -Y (already ours).
IDENTITY = np.eye(3)


def rotation_index(rot: np.ndarray) -> int:
    for i, r in enumerate(ROTATIONS):
        if np.allclose(r, rot):
            return i
    raise ValueError("not an axis-aligned rotation")


# ----------------------------------------------------------------------------- views

# name -> (camera right vector, viewing direction). Up is +Z for every view.
VIEWS = {
    "front": (np.array([1.0, 0, 0]), np.array([0, 1.0, 0])),  # camera at -Y looking +Y
    "back": (np.array([-1.0, 0, 0]), np.array([0, -1.0, 0])),
    "left": (np.array([0, 1.0, 0]), np.array([-1.0, 0, 0])),  # camera on the character's left (+X)
    "right": (np.array([0, -1.0, 0]), np.array([1.0, 0, 0])),
}


def project(verts: np.ndarray, view: str = "front") -> np.ndarray:
    """(N,3) -> (N,2) view-plane coordinates (right, up)."""
    r, _ = VIEWS[view]
    return np.stack([verts @ r, verts[:, 2]], axis=1)


def depth(verts: np.ndarray, view: str = "front") -> np.ndarray:
    """Distance along the viewing direction (smaller = closer to that camera)."""
    _, d = VIEWS[view]
    return verts @ d


def mask_box(mask: np.ndarray) -> tuple[float, float, float, float]:
    ys, xs = np.nonzero(mask > 127)
    if not len(xs):
        h, w = mask.shape
        return 0.0, 0.0, float(w), float(h)
    return float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)


@dataclass
class View:
    """Affine map between a view plane (right, up in metres) and image pixels (u right, v down).

    Fitted so the mesh's silhouette box lands on the image mask's box; the vertical scale
    is used for both axes (the mask's width can differ a little from the mesh's).
    """

    name: str
    scale: float  # metres per pixel
    u0: float  # pixel column of right = 0
    v0: float  # pixel row of up = 0

    @classmethod
    def fit(cls, name: str, verts: np.ndarray, mask: np.ndarray) -> "View":
        p = project(verts, name)
        x0, y0, x1, y1 = mask_box(mask)
        h_m = p[:, 1].max() - p[:, 1].min()
        s = h_m / max(y1 - y0, 1.0)
        cx_m = 0.5 * (p[:, 0].max() + p[:, 0].min())
        cx_px = 0.5 * (x0 + x1)
        # up = (v0 - v) * s  ->  v0 = bottom row + zmin / s
        return cls(name, s, cx_px - cx_m / s, y1 + p[:, 1].min() / s)

    def to_pixels(self, plane: np.ndarray) -> np.ndarray:
        return np.stack([self.u0 + plane[:, 0] / self.scale, self.v0 - plane[:, 1] / self.scale], axis=1)

    def to_plane(self, px: np.ndarray) -> np.ndarray:
        px = np.asarray(px, float).reshape(-1, 2)
        return np.stack([(px[:, 0] - self.u0) * self.scale, (self.v0 - px[:, 1]) * self.scale], axis=1)


# ----------------------------------------------------------------------------- silhouettes


def rasterize(points2d: np.ndarray, faces: np.ndarray, size: tuple[int, int], origin: np.ndarray,
              px_per_unit: float, flip_y: bool = True) -> np.ndarray:
    """Fill every triangle of a projected mesh into an HxW uint8 mask (255 inside)."""
    h, w = size
    q = (points2d - origin) * px_per_unit
    if flip_y:
        q[:, 1] = h - 1 - q[:, 1]
    tri = np.round(q[faces] * 4).astype(np.int32)  # 2 bits of sub-pixel precision
    out = np.zeros((h, w), np.uint8)
    cv2.fillPoly(out, list(tri), 255, lineType=cv2.LINE_8, shift=2)
    return out


def _normalised(mask: np.ndarray, n: int) -> np.ndarray:
    """Crop to the mask's box and fit it, keeping its aspect ratio, into an n x n canvas."""
    x0, y0, x1, y1 = (int(round(v)) for v in mask_box(mask))
    crop = mask[y0:y1, x0:x1]
    h, w = crop.shape
    s = (n - 2) / max(h, w, 1)
    crop = cv2.resize(crop, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.zeros((n, n), np.uint8)
    ch, cw = crop.shape
    oy, ox = (n - ch) // 2, (n - cw) // 2
    out[oy:oy + ch, ox:ox + cw] = crop
    return out > 127


def silhouette(verts: np.ndarray, faces: np.ndarray, view: str = "front", n: int = 160) -> np.ndarray:
    p = project(verts, view)
    lo, hi = p.min(0), p.max(0)
    ppu = (n - 4) / max(float((hi - lo).max()), 1e-9)
    return rasterize(p, faces, (n, n), lo - 2 / ppu, ppu)


def iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = np.logical_and(a, b).sum()
    union = np.logical_or(a, b).sum()
    return float(inter) / max(float(union), 1.0)


def silhouette_iou(verts: np.ndarray, faces: np.ndarray, mask: np.ndarray, view: str = "front",
                   n: int = 128) -> float:
    return iou(_normalised(silhouette(verts, faces, view, n * 2), n), _normalised(mask, n))


def auto_orient(verts: np.ndarray, faces: np.ndarray, mask: np.ndarray, prior: np.ndarray | None = None,
                margin: float = 0.03, extra: dict[str, np.ndarray] | None = None,
                max_faces: int = 60000) -> tuple[np.ndarray, dict]:
    """Return (rotation, report). Tries all 24 axis rotations and keeps the one whose front
    silhouette best matches ``mask`` (and the masks in ``extra``: {view: mask}, if given).

    Front and back silhouettes are mirror images, so a symmetric character scores the same
    both ways: ``prior`` (the model's documented convention) wins unless another rotation
    beats it by more than ``margin``.
    """
    if len(faces) > max_faces:
        faces = faces[np.random.default_rng(0).choice(len(faces), max_faces, replace=False)]
    views = {"front": mask, **(extra or {})}
    scores = []
    for rot in ROTATIONS:
        v = verts @ rot.T
        s = np.mean([silhouette_iou(v, faces, m, view) for view, m in views.items()])
        scores.append(s)
    scores = np.asarray(scores)
    best = int(scores.argmax())
    chosen = best
    if prior is not None:
        pi = rotation_index(prior)
        if scores[pi] >= scores[best] - margin:
            chosen = pi
    return ROTATIONS[chosen], {"iou": float(scores[chosen]), "best_iou": float(scores[best]),
                               "prior_used": prior is not None and chosen == rotation_index(prior)}


# ----------------------------------------------------------------------------- normalise


def normalise(parts: list[np.ndarray], height: float) -> tuple[list[np.ndarray], float]:
    """Scale to ``height`` metres tall, feet at z = 0, centred on x and y. Returns (parts, scale)."""
    allv = np.concatenate(parts)
    lo, hi = allv.min(0), allv.max(0)
    s = height / max(hi[2] - lo[2], 1e-9)
    shift = np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]])
    return [(p - shift) * s for p in parts], s


# ----------------------------------------------------------------------------- rays


def ray_intervals(verts: np.ndarray, faces: np.ndarray, plane_pt: np.ndarray, view: str = "front",
                  eps: float = 1e-7) -> list[tuple[float, float]]:
    """Inside intervals (near, far) along the view direction through view-plane point ``plane_pt``."""
    p = project(verts, view)
    d = depth(verts, view)
    tri = p[faces]
    x, y = float(plane_pt[0]), float(plane_pt[1])
    lo, hi = tri.min(1), tri.max(1)
    cand = (lo[:, 0] <= x) & (hi[:, 0] >= x) & (lo[:, 1] <= y) & (hi[:, 1] >= y)
    if not cand.any():
        return []
    t = tri[cand]
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    v0, v1 = b - a, c - a
    v2 = np.array([x, y]) - a
    den = v0[:, 0] * v1[:, 1] - v1[:, 0] * v0[:, 1]
    ok = np.abs(den) > eps
    den = np.where(ok, den, 1.0)
    l1 = (v2[:, 0] * v1[:, 1] - v1[:, 0] * v2[:, 1]) / den
    l2 = (v0[:, 0] * v2[:, 1] - v2[:, 0] * v0[:, 1]) / den
    l0 = 1 - l1 - l2
    inside = ok & (l0 >= -1e-9) & (l1 >= -1e-9) & (l2 >= -1e-9)
    if not inside.any():
        return []
    dz = d[faces[cand]][inside]
    hits = np.sort(l0[inside] * dz[:, 0] + l1[inside] * dz[:, 1] + l2[inside] * dz[:, 2])
    # A ray through a shared edge or vertex hits several triangles at the same depth.
    span = max(float(np.ptp(d)), 1e-9)
    hits = hits[np.concatenate([[True], np.diff(hits) > 1e-5 * span])]
    if len(hits) % 2:
        hits = hits[:-1]
    return [(float(hits[i]), float(hits[i + 1])) for i in range(0, len(hits), 2)]


# ----------------------------------------------------------------------------- cleanup


def largest_components(verts: np.ndarray, faces: np.ndarray, min_frac: float = 0.02
                       ) -> tuple[np.ndarray, np.ndarray]:
    """Drop floating bits: keep connected components with at least ``min_frac`` of the faces."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(faces) == 0:
        return verts, faces
    n = len(verts)
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]]])
    g = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    flab = lab[faces[:, 0]]
    counts = np.bincount(flab)
    keep_lab = np.nonzero(counts >= max(1, min_frac * len(faces)))[0]
    if not len(keep_lab):
        keep_lab = [counts.argmax()]
    keep = np.isin(flab, keep_lab)
    return compact(verts, faces[keep])


def compact(verts: np.ndarray, faces: np.ndarray, *arrays: np.ndarray):
    """Remove unused vertices (and the matching rows of any per-vertex ``arrays``)."""
    used = np.zeros(len(verts), bool)
    used[faces.ravel()] = True
    remap = np.cumsum(used) - 1
    out = (verts[used], remap[faces].astype(np.int32))
    return out + tuple(a[used] for a in arrays) if arrays else out


def vertex_normals(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    vn = np.zeros_like(verts)
    for k in range(3):
        np.add.at(vn, faces[:, k], fn)
    return vn / np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-12)


def orient_outward(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    """Flip all faces if the mesh is inside out (negative signed volume)."""
    a, b, c = verts[faces[:, 0]], verts[faces[:, 1]], verts[faces[:, 2]]
    vol = np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0
    return faces[:, ::-1].copy() if vol < 0 else faces
