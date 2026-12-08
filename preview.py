"""Rasterize a CharacterDoc with OpenCV: a quick look without Blender.

Useful for tuning the vectorizer, for CI, and as a debug view of the part
segmentation (``color_by_part=True``).
"""

from __future__ import annotations

import colorsys

import cv2
import numpy as np

from schema import CharacterDoc


def part_color(i: int, n: int) -> tuple[float, float, float, float]:
    r, g, b = colorsys.hsv_to_rgb(i / max(n, 1), 0.65, 0.95)
    return (r, g, b, 1.0)


def render_preview(doc: CharacterDoc, path: str | None = None, scale: float = 1.0, color_by_part: bool = False,
                   background=(255, 255, 255)) -> np.ndarray:
    S = 4  # sub-pixel precision bits for cv2 drawing
    w, h = int(doc.width * scale), int(doc.height * scale)
    img = np.empty((h, w, 3), np.uint8)
    img[:] = background[::-1]  # BGR
    parts = doc.sorted_parts()
    for pi, part in enumerate(parts):
        for layer in part.ordered_layers():  # same order as the Blender layers
            for s in layer.strokes:
                c = part_color(pi, len(parts)) if color_by_part else s.color
                bgr = tuple(int(255 * v) for v in c[:3][::-1])
                pts = (np.array(s.points) * scale * (1 << S)).round().astype(np.int32).reshape(-1, 1, 2)
                if s.fill:
                    cv2.fillPoly(img, [pts], bgr, cv2.LINE_AA, shift=S)
                else:
                    th = max(1, int(round(s.width * scale)))
                    cv2.polylines(img, [pts], s.closed, bgr, th, cv2.LINE_AA, shift=S)
    if path:
        cv2.imwrite(str(path), img)
    return img
