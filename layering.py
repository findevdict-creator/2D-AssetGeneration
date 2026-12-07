"""Split a scene image into depth layers, each vectorized as its own doc. No Blender imports.

Steps
-----
1. **Depth**: a nearness map from :mod:`depth` (Depth Anything V2 by default).
2. **Regions**: the image is cut into regions that follow object edges, so a
   layer boundary never slices through a tree or a house:
   ``slic`` superpixels (scikit-image, no download), ``sam2`` masks (Segment
   Anything 2 automatic mask generation through ``transformers``), or ``none``
   (raw pixels: pure depth bands).
3. **Bands**: each region gets its median nearness; 1D k-means over those
   (weighted by area) groups them into ``n_layers`` bands, far to near.
4. **Inpaint**: the farthest layer is made full-frame by inpainting what the
   nearer layers cover, so a camera move never reveals a hole in the backdrop.
5. **Vectorize**: every layer goes through the same fill/line vectorizer as
   characters and becomes a :class:`schema.CharacterDoc` in *full-frame* pixel
   coordinates, with one part named after the layer.

The result also carries a :class:`scene_schema.SceneDoc` that places the layers
at depths for parallax (:func:`layers_to_scene`).
"""

from __future__ import annotations

import importlib.util
import logging
from dataclasses import dataclass, field

import cv2
import numpy as np

import depth as depth_mod
import vectorize
from preprocess import load_rgba
from schema import CharacterDoc, Stroke
from scene_schema import SceneDoc, SceneItem

log = logging.getLogger(__name__)

SEGMENTERS = {
    "slic": {"label": "SLIC superpixels (no model)", "backend": "skimage",
             "note": "Fast, follows colour edges. Recommended default."},
    "sam2-tiny": {"label": "Segment Anything 2.1 tiny", "backend": "transformers", "repo": "facebook/sam2.1-hiera-tiny",
                  "size_mb": 156, "note": "Object-accurate boundaries. Needs torch + transformers."},
    "sam2-small": {"label": "Segment Anything 2.1 small", "backend": "transformers",
                   "repo": "facebook/sam2.1-hiera-small", "size_mb": 184},
    "sam2-base-plus": {"label": "Segment Anything 2.1 base+", "backend": "transformers",
                       "repo": "facebook/sam2.1-hiera-base-plus", "size_mb": 323},
    "sam2-large": {"label": "Segment Anything 2.1 large", "backend": "transformers",
                   "repo": "facebook/sam2.1-hiera-large", "size_mb": 898, "note": "Best masks, slow without a GPU."},
    "none": {"label": "None (pure depth bands)", "backend": "builtin"},
}
INPAINTERS = {
    "telea": {"label": "OpenCV Telea", "note": "Fast diffusion fill. Recommended default."},
    "ns": {"label": "OpenCV Navier-Stokes", "note": "Smoother on large holes."},
    "none": {"label": "No inpainting", "note": "The backdrop keeps holes where nearer layers were."},
}
LAYER_NAMES = {2: ["background", "foreground"], 3: ["background", "midground", "foreground"]}


def _available(backend: str) -> bool:
    if backend == "transformers":
        return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
    return True


def list_models() -> dict[str, list[dict]]:
    """Every selectable model of the scene stages, for the CLI and the frontend."""
    return {
        "depth": depth_mod.list_models(),
        "segmenter": [{"id": k, **v, "available": _available(v["backend"])} for k, v in SEGMENTERS.items()],
        "inpaint": [{"id": k, **v, "available": True} for k, v in INPAINTERS.items()],
    }


@dataclass
class LayerOptions:
    n_layers: int = 3
    depth_model: str = depth_mod.DEFAULT_MODEL
    segmenter: str = "slic"
    inpaint: str = "telea"
    max_size: int = 1600
    style: str = "fill"  # fill | both | lineart
    n_colors: int = 12
    min_area: float = 40.0
    epsilon: float = 1.2
    smooth: int = 0  # Chaikin cuts the corners of big regions (frame-sized fills become octagons)
    line_method: str = "canny"
    line_width: float = 2.0
    outline: bool = False  # outline each non-backdrop layer's silhouette
    slic_segments: int = 600
    parallax: float = 1.0  # backdrop distance behind the nearest layer, as a multiple of the camera distance
    fallback: bool = True  # fall back to model-free options when a model can't load
    meta: dict = field(default_factory=dict)


@dataclass
class LayerSplit:
    rgb: np.ndarray
    nearness: np.ndarray  # HxW float32 in 0..1
    labels: np.ndarray  # HxW int: layer index, 0 = farthest
    names: list[str]
    layer_nearness: list[float]  # median nearness per layer
    docs: list[CharacterDoc]
    depth_model: str
    segmenter: str


# ------------------------------------------------------------------ regions


def slic_regions(rgb: np.ndarray, n_segments: int = 600) -> np.ndarray:
    from skimage.segmentation import slic

    return slic(rgb, n_segments=n_segments, compactness=12, start_label=0, channel_axis=-1).astype(np.int32)


_SAM: dict[str, object] = {}


def sam2_regions(rgb: np.ndarray, repo: str, points_per_batch: int = 64) -> np.ndarray:
    """Automatic SAM 2 masks painted largest-first into a region map; leftovers become their own regions."""
    from PIL import Image
    from transformers import pipeline

    if repo not in _SAM:
        import torch

        _SAM[repo] = pipeline("mask-generation", model=repo, device=0 if torch.cuda.is_available() else -1)
    out = _SAM[repo](Image.fromarray(rgb), points_per_batch=points_per_batch)
    masks = [np.asarray(m, bool) for m in out["masks"]]
    return masks_to_regions(masks, rgb.shape[:2])


def masks_to_regions(masks: list[np.ndarray], shape: tuple[int, int]) -> np.ndarray:
    regions = np.full(shape, -1, np.int32)
    for i, m in enumerate(sorted(masks, key=lambda m: -int(m.sum()))):  # small masks win
        regions[m] = i
    rest = (regions < 0).astype(np.uint8)
    if rest.any():
        n, cc = cv2.connectedComponents(rest, connectivity=8)
        regions = np.where(regions < 0, len(masks) + cc - 1, regions)
    return regions


def find_regions(rgb: np.ndarray, segmenter: str, opt: LayerOptions) -> tuple[np.ndarray, str]:
    if segmenter == "none":
        h, w = rgb.shape[:2]
        # 8x8 px cells: pure depth bands without per-pixel noise.
        yy, xx = np.mgrid[0:h, 0:w]
        return ((yy // 8) * ((w + 7) // 8) + xx // 8).astype(np.int32), "none"
    if segmenter == "slic":
        return slic_regions(rgb, opt.slic_segments), "slic"
    if segmenter in SEGMENTERS and SEGMENTERS[segmenter]["backend"] == "transformers":
        try:
            return sam2_regions(rgb, SEGMENTERS[segmenter]["repo"]), segmenter
        except Exception as exc:
            if not opt.fallback:
                raise
            log.warning("segmenter %s failed (%s); falling back to SLIC", segmenter, exc)
            return slic_regions(rgb, opt.slic_segments), "slic"
    raise ValueError(f"unknown segmenter {segmenter!r}; choose from {list(SEGMENTERS)}")


# -------------------------------------------------------------------- bands


def band_regions(regions: np.ndarray, nearness: np.ndarray, n_layers: int) -> tuple[np.ndarray, list[float]]:
    """Group regions into n depth bands. Returns (layer label map, 0 = far; median nearness per layer)."""
    ids, inv = np.unique(regions.ravel(), return_inverse=True)
    near = nearness.ravel()
    area = np.bincount(inv).astype(np.float64)
    # Median nearness per region in one pass: sort by (region, nearness), take the middle of each run.
    order = np.lexsort((near, inv))
    starts = np.concatenate([[0], np.cumsum(area)[:-1]]).astype(int)
    med = near[order[starts + (area // 2).astype(int)]]

    n_layers = max(1, min(n_layers, len(ids)))
    if n_layers == 1:
        return np.zeros(regions.shape, np.int32), [float(np.median(near))]
    # Weighted 1D k-means (Lloyd) seeded on area-weighted quantiles.
    srt = np.argsort(med)
    cum = np.cumsum(area[srt]) / area.sum()
    centers = np.array([med[srt][np.searchsorted(cum, (i + 0.5) / n_layers)] for i in range(n_layers)])
    for _ in range(50):
        assign = np.abs(med[:, None] - centers[None]).argmin(1)
        new = np.array([
            np.average(med[assign == k], weights=area[assign == k]) if (assign == k).any() else centers[k]
            for k in range(n_layers)
        ])
        if np.allclose(new, centers, atol=1e-5):
            break
        centers = new
    rank = np.argsort(np.argsort(centers))  # cluster -> layer (0 = far)
    layer_of_region = rank[assign]
    labels = layer_of_region[inv].reshape(regions.shape).astype(np.int32)
    labels = _clean_labels(labels, n_layers)
    per = [float(np.median(nearness[labels == k])) if (labels == k).any() else float(np.sort(centers)[k])
           for k in range(n_layers)]
    return labels, per


def _clean_labels(labels: np.ndarray, n: int, min_frac: float = 0.0015) -> np.ndarray:
    """Move tiny islands of a layer to the layer behind them (avoids confetti strokes)."""
    h, w = labels.shape
    min_area = max(16, int(min_frac * h * w))
    out = labels.copy()
    for k in range(n - 1, 0, -1):
        m = (out == k).astype(np.uint8)
        cnt, cc, stats, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        small = np.where(stats[:, cv2.CC_STAT_AREA] < min_area)[0]
        small = small[small > 0]
        if len(small):
            out[np.isin(cc, small)] = k - 1
    return out


# --------------------------------------------------------------- vectorize


def inpaint(rgb: np.ndarray, hole: np.ndarray, method: str = "telea") -> np.ndarray:
    if method == "none" or not hole.any():
        return rgb
    flag = {"telea": cv2.INPAINT_TELEA, "ns": cv2.INPAINT_NS}.get(method)
    if flag is None:
        raise ValueError(f"unknown inpaint method {method!r}; choose from {list(INPAINTERS)}")
    h, w = hole.shape
    # Inpaint at reduced size: big holes are slow at full res and get blurred by flat fills anyway.
    s = min(1.0, 640 / max(h, w))
    small = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    m = cv2.resize(hole.astype(np.uint8) * 255, small.shape[1::-1], interpolation=cv2.INTER_NEAREST)
    m = cv2.dilate(m, np.ones((5, 5), np.uint8))  # also replace the halo around the cut-out
    filled = cv2.inpaint(small, m, 5, flag)
    filled = cv2.resize(filled, (w, h), interpolation=cv2.INTER_CUBIC)
    grown = cv2.dilate(hole.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return np.where(grown[..., None], filled, rgb)


def layer_doc(rgb: np.ndarray, alpha: np.ndarray, name: str, opt: LayerOptions, outline: bool) -> CharacterDoc:
    h, w = alpha.shape
    doc = CharacterDoc(width=w, height=h)
    part = doc.part(name, 0)
    if not (alpha > 127).any():
        return doc
    if opt.style in ("fill", "both"):
        fills = vectorize.extract_fills(rgb, alpha, None, 1, n_colors=opt.n_colors, min_area=opt.min_area,
                                        epsilon=opt.epsilon * 1.5, smooth=opt.smooth)
        for f in sorted(fills, key=lambda f: f.order):
            part.layer("fills").strokes.append(
                Stroke(points=f.points.tolist(), color=list(f.color), width=0.0, fill=True, closed=True))
    if opt.style in ("lineart", "both"):
        lines = vectorize.extract_lines(rgb, alpha, None, method=opt.line_method, width=opt.line_width,
                                        outline=outline, epsilon=opt.epsilon, smooth=opt.smooth)
        for ln in lines:
            part.layer("lines").strokes.append(
                Stroke(points=ln.points.tolist(), color=list(ln.color), width=ln.width, fill=False, closed=ln.closed))
    return doc


def split_scene(path: str, opt: LayerOptions | None = None) -> LayerSplit:
    opt = opt or LayerOptions()
    rgba = load_rgba(path)
    h, w = rgba.shape[:2]
    s = min(1.0, opt.max_size / max(h, w))
    if s < 1.0:
        rgba = cv2.resize(rgba, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
    rgb = cv2.bilateralFilter(np.ascontiguousarray(rgba[..., :3]), d=7, sigmaColor=30, sigmaSpace=7)
    h, w = rgb.shape[:2]

    nearness, depth_used = depth_mod.estimate(rgb, opt.depth_model, fallback=opt.fallback)
    regions, seg_used = find_regions(rgb, opt.segmenter, opt)
    labels, layer_near = band_regions(regions, nearness, opt.n_layers)
    n = len(layer_near)
    names = LAYER_NAMES.get(n, [f"layer{i}" for i in range(n)])
    log.info("layering: %d layers, depth=%s, regions=%s (%d)", n, depth_used, seg_used, regions.max() + 1)

    docs = []
    for k, name in enumerate(names):
        if k == 0:
            # Backdrop: everything, with the nearer layers' pixels inpainted away.
            src = inpaint(rgb, labels > 0, opt.inpaint)
            alpha = np.full((h, w), 255, np.uint8)
        else:
            src = rgb
            mask = (labels == k).astype(np.uint8)
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            alpha = mask * 255
        doc = layer_doc(src, alpha, name, opt, outline=opt.outline and k > 0)
        if k == 0:
            # A frame-sized base fill under the backdrop, so nothing shows through gaps between its regions.
            base = (np.median(src.reshape(-1, 3), axis=0) / 255.0).tolist() + [1.0]
            rect = [[0.0, 0.0], [w, 0.0], [w, h], [0.0, h]]
            doc.parts[0].layer("fills").strokes.insert(0, Stroke(points=rect, color=base, width=0.0, fill=True, closed=True))
        doc.source = str(path)
        doc.meta = {"kind": "scene_layer", "layer": k, "nearness": round(layer_near[k], 4), "scale": s,
                    "depth_model": depth_used, "segmenter": seg_used, "style": opt.style, **opt.meta}
        docs.append(doc)
    return LayerSplit(rgb, nearness, labels, names, layer_near, docs, depth_used, seg_used)


def layer_depths(layer_near: list[float], camera_distance: float, parallax: float) -> list[float]:
    """World depth behind the reference plane per layer: nearest at 0, backdrop at parallax * distance."""
    near = np.asarray(layer_near, np.float64)
    if len(near) < 2 or parallax <= 0:
        return [0.0] * len(near)
    span = max(near.max() - near.min(), 1e-6)
    t = (near.max() - near) / span  # 0 nearest, 1 farthest
    return [round(float(v), 4) for v in t * parallax * camera_distance]


def camera_distance(scene: SceneDoc) -> float:
    """Distance from camera to the reference plane for the scene's lens (36 mm sensor, fit to width)."""
    return scene.camera.lens * scene.world_width / 36.0


def layers_to_scene(split: LayerSplit, doc_paths: list[str], opt: LayerOptions, name: str = "Scene") -> SceneDoc:
    h, w = split.labels.shape
    scene = SceneDoc(frame=[w, h], name=name)
    dist = camera_distance(scene)
    # Nearest layer sits just behind the reference plane, so characters at depth 0 stand in front of every layer.
    depths = [round(d + 0.02 * dist, 4) for d in layer_depths(split.layer_nearness, dist, opt.parallax)]
    for nm, p, d in zip(split.names, doc_paths, depths):
        scene.items.append(SceneItem(name=nm, kind="layer", doc=p, depth=d))
    scene.meta = {"source": split.docs[0].source if split.docs else "", "depth_model": split.depth_model,
                  "segmenter": split.segmenter}
    return scene


def preview_layers(split: LayerSplit) -> np.ndarray:
    """BGR debug image: input | nearness | layer bands."""
    rgb = split.rgb
    dep = cv2.applyColorMap((split.nearness * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    n = max(1, len(split.names))
    pal = np.array([[60, 60, 200], [60, 180, 60], [220, 140, 40], [40, 200, 220], [200, 60, 200]], np.uint8)
    bands = pal[split.labels % len(pal)]
    bands = cv2.addWeighted(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), 0.45, bands, 0.55, 0)
    for k in range(n):
        cv2.putText(bands, split.names[k], (10, 30 + 28 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    tuple(int(c) for c in pal[k % len(pal)]), 2, cv2.LINE_AA)
    return np.hstack([cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), dep, bands])
