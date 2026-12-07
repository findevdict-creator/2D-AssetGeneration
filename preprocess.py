"""Stage 1: load the image, isolate the character, resize and denoise.

No Blender imports here. Background removal tries, in order (for ``bg="auto"``):

1. the image's own alpha channel, if it has a meaningful one;
2. ``rembg`` with the chosen model (``isnet-anime`` by default; see ``models.py``), if installed;
3. a border-color threshold, which works well for flat studio/white backgrounds.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger(__name__)


@dataclass
class Preprocessed:
    rgb: np.ndarray  # HxWx3 uint8, RGB order, denoised
    alpha: np.ndarray  # HxW uint8, 0 = background, 255 = character
    scale: float  # resize factor applied to the original image
    offset: tuple[int, int]  # (x, y) crop offset in resized-image pixels
    bg_method: str  # which background method was actually used


def load_rgba(path: str) -> np.ndarray:
    """Read any image cv2 understands and return HxWx4 uint8 in RGBA order."""
    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    if img.dtype != np.uint8:  # 16-bit PNGs etc.
        img = cv2.convertScaleAbs(img, alpha=255.0 / max(1, int(img.max())))
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2RGBA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGBA)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_BGRA2RGBA)
    return img


def _has_real_alpha(rgba: np.ndarray) -> bool:
    a = rgba[..., 3]
    transparent = (a < 16).mean()
    return 0.01 < transparent < 0.99


def _alpha_rembg(rgb: np.ndarray, model: str) -> np.ndarray:
    from rembg import new_session, remove  # optional dependency

    session = new_session(model)
    mask = remove(rgb, session=session, only_mask=True, post_process_mask=True)
    return np.asarray(mask, dtype=np.uint8)


def _alpha_threshold(rgb: np.ndarray, tol: float = 28.0) -> np.ndarray:
    """Background = pixels close (in Lab) to the median border color."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    border = np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])
    bg = np.median(border, axis=0)
    dist = np.linalg.norm(lab - bg, axis=2)
    fg = (dist > tol).astype(np.uint8)
    # Background must be connected to the border: flood fill from the border
    # over non-fg pixels, everything not reached is foreground (fills holes
    # such as white eyes on a white background).
    h, w = fg.shape
    reach = np.zeros((h + 2, w + 2), np.uint8)
    bgmask = (1 - fg).astype(np.uint8)
    flood = bgmask.copy()
    for x, y in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1)]:
        if flood[y, x]:
            cv2.floodFill(flood, reach, (x, y), 2)
    fg = (flood != 2).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, k)
    return fg * 255


def _keep_main_components(alpha: np.ndarray, min_frac: float = 0.02) -> np.ndarray:
    """Drop specks: keep connected components bigger than min_frac of the largest."""
    n, lab, stats, _ = cv2.connectedComponentsWithStats((alpha > 127).astype(np.uint8), 8)
    if n <= 2:
        return alpha
    areas = stats[1:, cv2.CC_STAT_AREA]
    keep = np.zeros(n, bool)
    keep[1:] = areas >= areas.max() * min_frac
    return np.where(keep[lab], alpha, 0).astype(np.uint8)


def remove_background(rgba: np.ndarray, method: str = "auto", rembg_model: str = "isnet-anime") -> tuple[np.ndarray, str]:
    rgb = rgba[..., :3]
    if method in ("auto", "alpha") and _has_real_alpha(rgba):
        return rgba[..., 3].copy(), "alpha"
    if method == "none":
        return np.full(rgb.shape[:2], 255, np.uint8), "none"
    if method in ("auto", "rembg"):
        try:
            return _alpha_rembg(rgb, rembg_model), "rembg"
        except Exception as exc:  # ImportError, model download failure, ...
            if method == "rembg":
                raise
            log.warning("rembg unavailable (%s); falling back to threshold background removal", exc)
    return _alpha_threshold(rgb), "threshold"


def defringe_edges(rgb: np.ndarray, alpha: np.ndarray, band: int = 2) -> np.ndarray:
    """Replace the colour of the outermost ``band`` px of the character with the nearest inner colour.

    Anti-aliased edge pixels are a blend with the old background (usually white);
    left alone they become light specks and slivers in the fills.
    """
    fg = (alpha > 127).astype(np.uint8)
    inner = cv2.erode(fg, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * band + 1, 2 * band + 1)))
    edge = (fg > 0) & (inner == 0)
    if not edge.any() or not inner.any():
        return rgb
    # Label of the nearest inner pixel for every pixel.
    _, lab = cv2.distanceTransformWithLabels(1 - inner, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(inner)
    order = lab[ys, xs]  # label id of each inner pixel
    lut = np.zeros((lab.max() + 1, 3), np.uint8)
    lut[order] = rgb[ys, xs]
    out = rgb.copy()
    out[edge] = lut[lab[edge]]
    return out


def preprocess(
    path: str,
    max_size: int = 1024,
    bg: str = "auto",
    denoise: bool = True,
    crop: bool = True,
    rembg_model: str = "isnet-anime",
    defringe: bool = True,
) -> Preprocessed:
    rgba = load_rgba(path)
    h, w = rgba.shape[:2]
    scale = min(1.0, max_size / max(h, w))
    if scale < 1.0:
        rgba = cv2.resize(rgba, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)

    alpha, method = remove_background(rgba, bg, rembg_model)
    alpha = _keep_main_components(alpha)
    if not (alpha > 127).any():
        raise ValueError("Background removal left nothing; try --bg none or --bg threshold")

    rgb = np.ascontiguousarray(rgba[..., :3])
    if defringe:
        rgb = defringe_edges(rgb, alpha)
    if denoise:
        # Edge-preserving: flattens texture/JPEG noise but keeps line edges sharp.
        rgb = cv2.bilateralFilter(rgb, d=7, sigmaColor=40, sigmaSpace=7)

    offset = (0, 0)
    if crop:
        ys, xs = np.nonzero(alpha > 127)
        pad = int(0.04 * max(alpha.shape))
        x0, y0 = max(0, xs.min() - pad), max(0, ys.min() - pad)
        x1, y1 = min(alpha.shape[1], xs.max() + pad + 1), min(alpha.shape[0], ys.max() + pad + 1)
        rgb, alpha = rgb[y0:y1, x0:x1].copy(), alpha[y0:y1, x0:x1].copy()
        offset = (int(x0), int(y0))

    log.info("preprocess: %s -> %dx%d (bg=%s)", path, rgb.shape[1], rgb.shape[0], method)
    return Preprocessed(rgb=rgb, alpha=alpha, scale=scale, offset=offset, bg_method=method)
