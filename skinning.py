"""Smooth joint weights for the rig (numpy only, so it can be tested without bpy)."""

from __future__ import annotations

import numpy as np


def joint_weights(pos: np.ndarray, bone: str, joints: list, blend: float = 0.35) -> dict[str, np.ndarray]:
    """Per-bone weights (summing to 1) for points ``pos`` (Nx3) of a part bound to ``bone``."""
    other: dict[str, np.ndarray] = {}
    for parent, child, at, length in joints:
        if bone not in (parent, child):
            continue
        nb = child if bone == parent else parent
        t = np.clip(np.linalg.norm(pos - at, axis=1) / max(blend * length, 1e-6), 0.0, 1.0)
        other[nb] = other.get(nb, 0) + 0.5 * (1 - t * t * (3 - 2 * t))  # smoothstep: 0.5 at the joint, 0 at r
    if other:  # never give away more than half of a point
        total = sum(other.values())
        k = np.where(total > 0.5, 0.5 / np.maximum(total, 1e-9), 1.0)
        other = {b: w * k for b, w in other.items()}
    own = 1.0 - (sum(other.values()) if other else 0.0)
    return {bone: np.broadcast_to(own, (len(pos),)).astype(np.float64), **other}
