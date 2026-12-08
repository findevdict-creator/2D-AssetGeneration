"""Stage 1 for 3D: cut each input view out of its background (reusing the 2D pipeline's
``preprocess``: IS-Net / BiRefNet / alpha / threshold) and format it for the 3D models."""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

from preprocess import preprocess

log = logging.getLogger(__name__)

VIEW_NAMES = ("front", "back", "left", "right")


@dataclass
class ViewImage:
    name: str  # front | back | left | right (see geometry.VIEWS)
    path: str
    rgb: np.ndarray  # HxWx3 uint8, cropped to the character with a small margin
    alpha: np.ndarray  # HxW uint8
    bg_method: str = ""

    def rgba(self) -> np.ndarray:
        return np.dstack([self.rgb, self.alpha])

    def square(self, size: int = 512, pad: float = 0.1, bg: tuple[int, int, int] | None = (255, 255, 255),
               keep_alpha: bool = False) -> np.ndarray:
        """Character centred in a square canvas with ``pad`` margin on the long side.

        ``bg`` composites over a flat colour (RGB out); ``keep_alpha`` returns RGBA instead.
        """
        ys, xs = np.nonzero(self.alpha > 127)
        x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
        rgba = self.rgba()[y0:y1, x0:x1]
        h, w = rgba.shape[:2]
        s = size * (1 - 2 * pad) / max(h, w)
        rgba = cv2.resize(rgba, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
        out = np.zeros((size, size, 4), np.uint8)
        h, w = rgba.shape[:2]
        oy, ox = (size - h) // 2, (size - w) // 2
        out[oy:oy + h, ox:ox + w] = rgba
        if keep_alpha:
            return out
        a = out[..., 3:4].astype(np.float32) / 255
        flat = np.array(bg if bg is not None else (255, 255, 255), np.float32)
        return (out[..., :3] * a + flat * (1 - a)).round().astype(np.uint8)


def load_view(name: str, path: str, bg: str = "auto", bg_model: str = "isnet-anime", max_size: int = 1024
              ) -> ViewImage:
    if name not in VIEW_NAMES:
        raise ValueError(f"view must be one of {VIEW_NAMES}")
    pre = preprocess(path, max_size=max_size, bg=bg, denoise=False, rembg_model=bg_model, defringe=True)
    return ViewImage(name, path, pre.rgb, pre.alpha, pre.bg_method)


def load_views(front: str, side: str | None = None, side_view: str = "left", back: str | None = None,
               bg: str = "auto", bg_model: str = "isnet-anime", max_size: int = 1024) -> dict[str, ViewImage]:
    views = {"front": load_view("front", front, bg, bg_model, max_size)}
    if side:
        views[side_view] = load_view(side_view, side, bg, bg_model, max_size)
    if back:
        views["back"] = load_view("back", back, bg, bg_model, max_size)
    return views
