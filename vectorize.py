"""Stage 3: turn pixels into vector strokes. No Blender imports here.

Lines
    ``canny``: Canny edges -> 1px dilate (merges the double edge on both sides
    of an ink line) -> skeletonize -> trace polylines. Works on anything.
    ``dark``: adaptive threshold of dark pixels -> skeletonize -> trace. Better
    for inked line art; also measures each line's real thickness.
    ``xdog``: thresholded difference of Gaussians, which responds to thin dark
    ridges (ink lines, also coloured ones) but much less to colour edges, so
    each ink line gives one centre line. Keeps line widths like ``dark``.
    ``informative``: a learned line-art model (Informative Drawings, ONNX)
    redraws the image as line art first; then as ``dark``.
    Plus an optional silhouette outline from the alpha mask.

Fills
    ``builtin``: k-means color quantization in Lab -> per color region contours,
    drawn back-to-front by area (painter's algorithm, so holes are covered by
    the smaller regions drawn on top of them).
    ``vtracer``: hand each part to vtracer (polygon mode, stacked) instead.

Underlays (``underlays``): per part, one flat polygon of the whole part in
its dominant colour, drawn under the detailed fills so gaps between fill
regions never show the background, plus "joint caps": the part behind a joint
gets an extra patch of the joint area, which shows through when the part in
front rotates away (no white tears at shoulders, hips, elbows, knees).

Every function returns plain numpy polylines in pixel coordinates (x, y);
``pipeline.py`` turns them into schema objects.
"""

from __future__ import annotations

import logging
import os
import re
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
from skimage.morphology import skeletonize

log = logging.getLogger(__name__)

DEFAULT_LINE_COLOR = (0.06, 0.05, 0.05, 1.0)


@dataclass
class VLine:
    part: int  # index into part names, -1 = unassigned
    points: np.ndarray  # Nx2 float (x, y)
    width: float  # px
    closed: bool
    color: tuple[float, float, float, float] = DEFAULT_LINE_COLOR


@dataclass
class VFill:
    part: int
    points: np.ndarray  # Nx2 float (x, y)
    color: tuple[float, float, float, float]
    order: float  # draw order within the part (lower = drawn first / behind)


# ----------------------------------------------------------------- polylines


def simplify(points: np.ndarray, epsilon: float, closed: bool = False) -> np.ndarray:
    """Douglas-Peucker via OpenCV. points: Nx2 (x, y)."""
    if epsilon <= 0 or len(points) < 3:
        return points.astype(np.float32)
    out = cv2.approxPolyDP(points.astype(np.float32).reshape(-1, 1, 2), epsilon, closed)
    return out.reshape(-1, 2)


def chaikin(points: np.ndarray, iterations: int = 1, closed: bool = False) -> np.ndarray:
    """Corner-cutting smoothing; keeps the endpoints of open curves."""
    pts = points.astype(np.float32)
    for _ in range(iterations):
        if len(pts) < 3:
            break
        nxt = np.roll(pts, -1, axis=0) if closed else pts[1:]
        cur = pts if closed else pts[:-1]
        q = 0.75 * cur + 0.25 * nxt
        r = 0.25 * cur + 0.75 * nxt
        mid = np.empty((len(q) * 2, 2), np.float32)
        mid[0::2], mid[1::2] = q, r
        pts = mid if closed else np.vstack([pts[:1], mid, pts[-1:]])
    return pts


_OFFS = [(-1, 0), (0, 1), (1, 0), (0, -1), (-1, -1), (-1, 1), (1, 1), (1, -1)]  # 4-neighbours first


def trace_skeleton(skel: np.ndarray, min_length: int = 4) -> list[np.ndarray]:
    """Trace a 1px-wide skeleton into polylines of (x, y) pixel coordinates.

    Nodes (endpoints and junctions) are found with the crossing number, which
    does not mistake 8-connected staircase pixels for junctions. Paths run
    node-to-node; leftover closed loops are traced afterwards.
    """
    sk = np.pad(skel.astype(bool), 1)
    s = sk.astype(np.uint8)
    # Neighbours in circular order P2..P9 around each pixel.
    ring = [s[:-2, 1:-1], s[:-2, 2:], s[1:-1, 2:], s[2:, 2:], s[2:, 1:-1], s[2:, :-2], s[1:-1, :-2], s[:-2, :-2]]
    cn = sum(((ring[i] == 0) & (ring[(i + 1) % 8] == 1)).astype(np.uint8) for i in range(8))
    is_node = np.zeros_like(sk)
    is_node[1:-1, 1:-1] = sk[1:-1, 1:-1] & (cn != 2)

    visited = np.zeros_like(sk)
    used_edges: set[tuple] = set()
    paths: list[list[tuple[int, int]]] = []

    def nbrs(y, x):
        return [(y + dy, x + dx) for dy, dx in _OFFS if sk[y + dy, x + dx]]

    def walk(start, first):
        path = [start, first]
        used_edges.add((start, first))
        used_edges.add((first, start))
        prev, cur = start, first
        while not is_node[cur]:
            visited[cur] = True
            nxt = None
            for n in nbrs(*cur):
                if n == prev or n == start and len(path) < 3:
                    continue
                if is_node[n] and (cur, n) not in used_edges:
                    nxt = n
                    break
                if not is_node[n] and not visited[n]:
                    nxt = n
                    break
            if nxt is None:
                if start in nbrs(*cur) and len(path) > 3:  # closed loop back to start
                    path.append(start)
                break
            used_edges.add((cur, nxt))
            used_edges.add((nxt, cur))
            path.append(nxt)
            prev, cur = cur, nxt
        return path

    for node in zip(*np.nonzero(is_node)):
        node = (int(node[0]), int(node[1]))
        for n in nbrs(*node):
            if (node, n) in used_edges or (not is_node[n] and visited[n]):
                continue
            paths.append(walk(node, n))
        if not nbrs(*node):  # isolated pixel
            visited[node] = True

    # Pure loops have no nodes at all.
    for p in zip(*np.nonzero(sk & ~visited & ~is_node)):
        p = (int(p[0]), int(p[1]))
        if visited[p]:
            continue
        ns = [n for n in nbrs(*p) if not visited[n]]
        if not ns:
            continue
        is_node[p] = True  # treat as a temporary node so the walk can return
        path = walk(p, ns[0])
        is_node[p] = False
        visited[p] = True
        paths.append(path)

    out = []
    for path in paths:
        if len(path) >= min_length:
            arr = np.array(path, np.float32)[:, ::-1] - 1.0  # (y,x) padded -> (x,y)
            out.append(arr)
    return out


def split_by_labels(points: np.ndarray, labels: np.ndarray | None, closed: bool, min_run: int = 3):
    """Split a dense pixel polyline wherever the part label changes.

    Returns [(part_index, points, closed)]. Short runs are absorbed by the
    previous run so strokes don't shatter along ragged part borders.
    """
    if labels is None:
        return [(0, points, closed)]
    h, w = labels.shape
    xi = np.clip(np.round(points[:, 0]).astype(int), 0, w - 1)
    yi = np.clip(np.round(points[:, 1]).astype(int), 0, h - 1)
    lab = labels[yi, xi].astype(int)
    # Background samples (line drawn just outside the mask) inherit a neighbour.
    if (lab >= 0).any():
        idx = np.where(lab >= 0, np.arange(len(lab)), 0)
        np.maximum.accumulate(idx, out=idx)
        lab = lab[idx]
        first = np.argmax(lab >= 0)
        lab[:first] = lab[first]
    else:
        return [(-1, points, closed)]

    runs = []  # [label, start, end)
    start = 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[start]:
            runs.append([int(lab[start]), start, i])
            start = i
    merged: list[list[int]] = []
    for r in runs:
        if merged and (r[2] - r[1] < min_run or merged[-1][0] == r[0]):
            merged[-1][2] = r[2]
        else:
            merged.append(r)
    if len(merged) > 1 and merged[0][2] - merged[0][1] < min_run:
        merged[1][1] = merged[0][1]
        merged.pop(0)
    if len(merged) == 1:
        return [(merged[0][0], points, closed)]
    pieces = []
    for lbl, a, b in merged:
        # overlap one sample with the neighbour so there is no visible gap
        pieces.append([lbl, points[max(0, a - 1) : b]])
    if closed and merged[0][0] == merged[-1][0]:  # wrap-around: join last + first
        pieces[0][1] = np.vstack([pieces[-1][1], pieces[0][1]])
        pieces.pop()
    elif closed:
        pieces[-1][1] = np.vstack([pieces[-1][1], points[:1]])
    return [(lbl, pts, False) for lbl, pts in pieces]


# --------------------------------------------------------------------- lines


def xdog_mask(gray: np.ndarray, fg: np.ndarray, sigma: float | None = None, k: float = 1.6,
              tau: float = 0.98, eps: float = -0.008) -> np.ndarray:
    """Dark-ridge mask from a difference of Gaussians (Winnemoeller et al. 2012, thresholded)."""
    g = gray.astype(np.float32) / 255.0
    if sigma is None:  # scale with the image: ~1 px at 512, ~1.6 px at 1024
        sigma = float(np.clip(max(g.shape) / 640.0, 0.8, 2.5))
    g1 = cv2.GaussianBlur(g, (0, 0), sigma)
    g2 = cv2.GaussianBlur(g, (0, 0), sigma * k)
    d = g1 - tau * g2
    m = (d < eps) & fg
    # Colour edges also give a (weaker, one-sided) response; keep only pixels
    # that are clearly darker than their wider neighbourhood.
    wide = cv2.GaussianBlur(g, (0, 0), sigma * 4)
    m &= g1 < wide - 0.025
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    return m > 0


INFORMATIVE_URL = "https://huggingface.co/rocca/informative-drawings-line-art-onnx/resolve/main/model.onnx"
MODEL_DIR = Path(os.environ.get("GP_PIPELINE_MODELS", Path.home() / ".cache" / "gp_pipeline"))
_ort_sessions: dict = {}


def _onnx_session(url: str, filename: str):
    import onnxruntime as ort

    if filename not in _ort_sessions:
        path = MODEL_DIR / filename
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            log.info("downloading %s", url)
            tmp = path.with_suffix(".part")
            urllib.request.urlretrieve(url, tmp)
            tmp.rename(path)
        _ort_sessions[filename] = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return _ort_sessions[filename]


def informative_lines(rgb: np.ndarray, alpha: np.ndarray, long_side: int = 768) -> np.ndarray:
    """Run the Informative Drawings line-art generator; returns HxW uint8 (0 = ink, 255 = paper)."""
    sess = _onnx_session(INFORMATIVE_URL, "informative_drawings_anime.onnx")
    inp = sess.get_inputs()[0]
    h, w = rgb.shape[:2]
    a = (alpha.astype(np.float32) / 255.0)[..., None]
    img = rgb.astype(np.float32) * a + 255 * (1 - a)
    fixed = [d for d in inp.shape[2:] if isinstance(d, int)]
    if len(fixed) == 2:  # exported with a fixed size
        th, tw = fixed
    else:
        s = long_side / max(h, w)
        th, tw = max(8, round(h * s / 8) * 8), max(8, round(w * s / 8) * 8)
    x = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA) / 255.0
    x = x.transpose(2, 0, 1)[None].astype(np.float32)
    y = np.asarray(sess.run(None, {inp.name: x})[0])[0]
    y = y[0] if y.ndim == 3 else y
    if y.max() > 1.5:  # some exports output 0..255
        y = y / 255.0
    y = cv2.resize(np.clip(y, 0, 1).astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)
    return (y * 255).astype(np.uint8)


def line_mask(rgb: np.ndarray, alpha: np.ndarray, method: str = "canny", low: int = 50, high: int = 150) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fg = alpha > 127
    if method == "canny":
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), low, high) > 0
        inner = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        edges &= inner  # the silhouette is handled by the outline stroke
        edges = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return edges & fg
    if method == "xdog":
        return xdog_mask(gray, fg)
    if method == "informative":
        drawn = informative_lines(rgb, alpha)
        m = (drawn < 128) & fg
        m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return m > 0
    if method == "dark":
        block = max(15, (min(gray.shape) // 40) | 1)
        th = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, block, 10) > 0
        dark = gray < np.percentile(gray[fg], 60) if fg.any() else gray < 128
        m = (th & dark & fg).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        return m > 0
    raise ValueError(f"unknown line method {method!r}")


def extract_lines(
    rgb: np.ndarray,
    alpha: np.ndarray,
    labels: np.ndarray | None = None,
    method: str = "canny",
    width: float = 2.0,
    outline: bool = True,
    outline_width: float | None = None,
    epsilon: float = 1.0,
    smooth: int = 1,
    min_length: int = 8,
    color: str | tuple = "fixed",
    canny: tuple[int, int] = (50, 150),
) -> list[VLine]:
    mask = line_mask(rgb, alpha, method, *canny)
    skel = skeletonize(mask)
    measure = method in ("dark", "xdog", "informative")
    thickness = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3) if measure else None

    dense: list[tuple[np.ndarray, bool, float]] = []
    for path in trace_skeleton(skel, min_length=min_length):
        w = width
        if thickness is not None:
            xi, yi = path[:, 0].astype(int), path[:, 1].astype(int)
            w = float(np.clip(2 * np.median(thickness[yi, xi]), 1.0, 4 * width))
        dense.append((path, False, w))

    if outline:
        contours, _ = cv2.findContours((alpha > 127).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        for c in contours:
            if len(c) >= min_length:
                dense.append((c.reshape(-1, 2).astype(np.float32), True, outline_width or width * 1.5))

    out = []
    for pts, closed, w in dense:
        for part, piece, piece_closed in split_by_labels(pts, labels, closed):
            if len(piece) < 2:
                continue
            col = DEFAULT_LINE_COLOR if color == "fixed" else color
            if color == "sample":
                xi = np.clip(piece[:, 0].astype(int), 0, rgb.shape[1] - 1)
                yi = np.clip(piece[:, 1].astype(int), 0, rgb.shape[0] - 1)
                c = np.median(rgb[yi, xi], axis=0) / 255.0 * 0.6
                col = (*c.tolist(), 1.0)
            p = simplify(piece, epsilon, piece_closed)
            p = chaikin(p, smooth, piece_closed) if smooth else p
            if len(p) >= 2:
                out.append(VLine(part=part, points=p, width=w, closed=piece_closed, color=tuple(col)))
    log.info("lines: %d strokes (%s)", len(out), method)
    return out


# --------------------------------------------------------------------- fills


def quantize(rgb: np.ndarray, fg: np.ndarray, k: int = 8, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """k-means in Lab over foreground pixels. Returns (index map with -1 bg, Kx3 RGB uint8 palette)."""
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    data = lab[fg].astype(np.float32)
    k = max(1, min(k, len(np.unique(data, axis=0))))
    rng = np.random.default_rng(seed)
    sample = data[rng.choice(len(data), min(len(data), 60000), replace=False)]
    cv2.setRNGSeed(seed)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, _, centers = cv2.kmeans(sample, k, None, criteria, 3, cv2.KMEANS_PP_CENTERS)
    idx = np.empty(len(data), np.int32)
    for i in range(0, len(data), 200000):  # chunked nearest-center
        d = ((data[i : i + 200000, None, :] - centers[None]) ** 2).sum(-1)
        idx[i : i + 200000] = d.argmin(1)
    q = np.full(fg.shape, -1, np.int32)
    q[fg] = idx
    # Despeckle: median on (index+1) as uint8, keep only inside the mask.
    sm = cv2.medianBlur((q + 1).astype(np.uint8), 5).astype(np.int32) - 1
    q = np.where(fg & (sm >= 0), sm, q)
    palette = cv2.cvtColor(np.clip(centers, 0, 255).astype(np.uint8)[None], cv2.COLOR_LAB2RGB)[0]
    return q, palette


def _region_polys(mask: np.ndarray, min_area: float, epsilon: float, smooth: int):
    m = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8))  # close hairline seams
    # RETR_CCOMP: every outer boundary is top level (parent == -1), including
    # islands sitting inside a hole of another region of the same colour
    # (eyes inside an ink outline). RETR_EXTERNAL would silently drop those.
    contours, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hier is None:
        return
    for c, hrow in zip(contours, hier[0]):
        if hrow[3] != -1:  # a hole; whatever fills it is drawn on top later
            continue
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        p = simplify(c.reshape(-1, 2).astype(np.float32), epsilon, True)
        if smooth:
            p = chaikin(p, smooth, True)
        if len(p) >= 3:
            yield area, p


def extract_fills(
    rgb: np.ndarray,
    alpha: np.ndarray,
    labels: np.ndarray | None = None,
    n_parts: int = 1,
    n_colors: int = 8,
    min_area: float = 30.0,
    epsilon: float = 1.5,
    smooth: int = 1,
) -> list[VFill]:
    fg = alpha > 127
    q, palette = quantize(rgb, fg, n_colors)
    if labels is None:
        labels = np.where(fg, 0, -1)
    out = []
    for part in range(n_parts):
        pmask = labels == part
        if not pmask.any():
            continue
        for ci, rgb_c in enumerate(palette):
            color = (*(rgb_c / 255.0).tolist(), 1.0)
            for area, poly in _region_polys(pmask & (q == ci), min_area, epsilon, smooth):
                out.append(VFill(part=part, points=poly, color=color, order=-area))
    log.info("fills: %d regions, %d colors", len(out), len(palette))
    return out


def _mode_color(rgb: np.ndarray, mask: np.ndarray, bins: int = 12) -> tuple[float, float, float, float]:
    """Most common colour under ``mask`` (coarse Lab histogram), averaged within its bin."""
    px = rgb[mask]
    if not len(px):
        return (0.5, 0.5, 0.5, 1.0)
    lab = cv2.cvtColor(px[None], cv2.COLOR_RGB2LAB)[0].astype(np.int32)
    key = (lab[:, 0] * bins // 256) * bins * bins + (lab[:, 1] * bins // 256) * bins + lab[:, 2] * bins // 256
    top = np.bincount(key).argmax()
    c = px[key == top].mean(0) / 255.0
    return (*c.tolist(), 1.0)


def _mask_polys(mask: np.ndarray, min_area: float, epsilon: float) -> list[np.ndarray]:
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out = []
    for c in contours:
        if cv2.contourArea(c) >= min_area:
            p = simplify(c.reshape(-1, 2).astype(np.float32), epsilon, True)
            if len(p) >= 3:
                out.append(p)
    return out


CAP_ORDER = -1e11  # VFill.order of joint caps (pipeline puts them on a 'caps' layer)


def underlays(
    rgb: np.ndarray,
    alpha: np.ndarray,
    labels: np.ndarray | None,
    part_names: list[str],
    keypoints: dict | None = None,
    joints: list | None = None,
    part_z: dict | None = None,
    base: bool = True,
    caps: bool = True,
    grow: int = 2,
    min_area: float = 30.0,
    epsilon: float = 1.0,
) -> list[VFill]:
    """Flat base polygon per part plus joint caps (see module docstring). Orders are below every detail fill."""
    fg = alpha > 127
    if labels is None:
        labels = np.where(fg, 0, -1)
    out: list[VFill] = []
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1)) if grow else None
    if base:
        for i in range(len(part_names)):
            pm = labels == i
            if not pm.any():
                continue
            col = _mode_color(rgb, pm)
            grown = (cv2.dilate(pm.astype(np.uint8), k) > 0) & fg if k is not None else pm
            for poly in _mask_polys(grown, min_area, epsilon):
                out.append(VFill(part=i, points=poly, color=col, order=-1e12))
    if caps and joints and keypoints:
        index = {n: i for i, n in enumerate(part_names)}
        part_z = part_z or {}
        ls, rs = keypoints.get("left_shoulder"), keypoints.get("right_shoulder")
        sw = float(np.hypot(ls[0] - rs[0], ls[1] - rs[1])) if ls and rs else max(alpha.shape) / 6
        h, w = alpha.shape
        for a, b, kpn in joints:
            if a not in index or b not in index or kpn not in keypoints:
                continue
            x, y = keypoints[kpn][:2]
            # The part drawn behind gets the cap; it shows only where the front part moves away.
            back, front = (a, b) if part_z.get(a, 0) <= part_z.get(b, 0) else (b, a)
            # Cap radius ~ the thickness of the limb at the joint.
            limb = b  # the child is the limb
            lm = (labels == index[limb]).astype(np.uint8)
            dt = cv2.distanceTransform(lm, cv2.DIST_L2, 5)
            win = int(0.6 * sw)
            x0, y0, x1, y1 = max(0, int(x) - win), max(0, int(y) - win), min(w, int(x) + win + 1), min(h, int(y) + win + 1)
            half = float(dt[y0:y1, x0:x1].max()) if x1 > x0 and y1 > y0 else 0.0
            r = int(np.clip(2.0 * half, 0.15 * sw, 0.8 * sw))
            disc = np.zeros((h, w), np.uint8)
            cv2.circle(disc, (int(round(x)), int(round(y))), r, 1, -1)
            # Only the two parts' own pixels: a cap must never paint over a third part.
            region = (disc > 0) & ((labels == index[a]) | (labels == index[b]))
            if not region.any():
                continue
            front_px = region & (labels == index[front])
            col = _mode_color(rgb, front_px if front_px.any() else region)
            region = cv2.morphologyEx(region.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8)) > 0
            for poly in _mask_polys(region, min_area, epsilon):
                out.append(VFill(part=index[back], points=poly, color=col, order=CAP_ORDER))
    log.info("underlays: %d polygons (base=%s, caps=%s)", len(out), base, caps)
    return out


_SVG_PATH = re.compile(r"<path\b[^>]*?\bd=\"([^\"]+)\"[^>]*?\bfill=\"(#[0-9A-Fa-f]{6})\"[^>]*?(?:transform=\"translate\(([-\d.]+),\s*([-\d.]+)\)\")?")
_SVG_TOK = re.compile(r"[MmLlHhVvCcQqZz]|[-+]?(?:\d*\.\d+|\d+\.?)(?:[eE][-+]?\d+)?")


def parse_svg_path(d: str, samples: int = 6) -> list[np.ndarray]:
    """Minimal SVG path parser (M L H V C Q Z, absolute + relative). Returns sub-paths."""
    toks = _SVG_TOK.findall(d)
    subpaths, cur, pos, start, cmd, i = [], [], np.zeros(2), np.zeros(2), None, 0
    t = np.linspace(0, 1, samples + 1)[1:, None]

    def num():
        nonlocal i
        i += 1
        return float(toks[i - 1])

    while i < len(toks):
        if toks[i].isalpha():
            cmd = toks[i]
            i += 1
            if cmd in "Zz":
                if cur:
                    subpaths.append(np.array(cur))
                cur, pos = [], start.copy()
                continue
        if cmd is None:
            break
        rel = cmd.islower()
        base = pos if rel else np.zeros(2)
        c = cmd.upper()
        if c == "M":
            if cur:
                subpaths.append(np.array(cur))
            pos = base + (num(), num())
            start, cur = pos.copy(), [pos.copy()]
            cmd = "l" if rel else "L"  # implicit lineto after moveto
        elif c == "L":
            pos = base + (num(), num())
            cur.append(pos.copy())
        elif c == "H":
            pos = np.array([(pos[0] if rel else 0) + num(), pos[1]])
            cur.append(pos.copy())
        elif c == "V":
            pos = np.array([pos[0], (pos[1] if rel else 0) + num()])
            cur.append(pos.copy())
        elif c == "C":
            p1, p2, p3 = base + (num(), num()), base + (num(), num()), base + (num(), num())
            b = (1 - t) ** 3 * pos + 3 * (1 - t) ** 2 * t * p1 + 3 * (1 - t) * t**2 * p2 + t**3 * p3
            cur.extend(b)
            pos = p3
        elif c == "Q":
            p1, p2 = base + (num(), num()), base + (num(), num())
            b = (1 - t) ** 2 * pos + 2 * (1 - t) * t * p1 + t**2 * p2
            cur.extend(b)
            pos = p2
        else:
            raise ValueError(f"unsupported SVG command {cmd}")
    if cur:
        subpaths.append(np.array(cur))
    return [s.astype(np.float32) for s in subpaths if len(s) >= 3]


def extract_fills_vtracer(
    rgb: np.ndarray,
    alpha: np.ndarray,
    labels: np.ndarray | None = None,
    n_parts: int = 1,
    n_colors: int = 8,
    min_area: float = 30.0,
) -> list[VFill]:
    import vtracer  # optional dependency (pinned to the 1.x API)

    if labels is None:
        labels = np.where(alpha > 127, 0, -1)
    h, w = alpha.shape
    out = []
    for part in range(n_parts):
        pmask = labels == part
        if not pmask.any():
            continue
        rgba = np.dstack([rgb, np.where(pmask, 255, 0).astype(np.uint8)])
        cfg = vtracer.Config(mode="polygon", hierarchical="stacked", filter_speckle=4, max_colors=n_colors)
        svg = cfg.convert_pixels(np.ascontiguousarray(rgba).tobytes(), w, h)
        for order, m in enumerate(_SVG_PATH.finditer(svg)):
            d, hexcol, tx, ty = m.groups()
            col = tuple(int(hexcol[j : j + 2], 16) / 255.0 for j in (1, 3, 5)) + (1.0,)
            off = np.array([float(tx or 0), float(ty or 0)], np.float32)
            for sub in parse_svg_path(d):
                if abs(cv2.contourArea(sub)) >= min_area:
                    out.append(VFill(part=part, points=sub + off, color=col, order=float(order)))
    log.info("fills (vtracer): %d regions", len(out))
    return out
