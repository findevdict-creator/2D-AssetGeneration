"""Distance-based skin weights in numpy: the fallback (and ``--skinning distance``) for when
Blender's bone heat can't weight a vertex (non-manifold or disconnected bits)."""

from __future__ import annotations

import numpy as np


def segment_distance(p: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    ab = b - a
    t = np.clip(((p - a) @ ab) / max(float(ab @ ab), 1e-12), 0.0, 1.0)
    return np.linalg.norm(p - (a + t[:, None] * ab), axis=1)


def distance_weights(verts: np.ndarray, bones: list, power: float = 6.0, top: int = 3,
                     min_w: float = 0.02) -> dict[str, np.ndarray]:
    """{bone name: (N,) weights}, summing to 1 per vertex, from the deform bones' segments.

    A high power keeps each region dominated by its nearest bone and blends only near joints,
    where two bones are about equally far.
    """
    deform = [b for b in bones if b.deform]
    d = np.stack([segment_distance(verts, np.asarray(b.head), np.asarray(b.tail)) for b in deform], axis=1)
    scale = max(float(np.ptp(verts[:, 2])), 1e-9)
    w = (1.0 / (d / scale + 1e-4)) ** power
    if top < len(deform):
        cut = np.partition(w, -top, axis=1)[:, -top][:, None]
        w = np.where(w >= cut, w, 0.0)
    w /= w.sum(1, keepdims=True)
    w = np.where(w < min_w, 0.0, w)
    w /= np.maximum(w.sum(1, keepdims=True), 1e-12)
    return {b.name: w[:, i] for i, b in enumerate(deform)}
