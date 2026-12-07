"""Stage 3: turn pixels into vector strokes. No Blender imports here.

Lines
    ``canny``: Canny edges -> 1px dilate (merges the double edge on both sides
    of an ink line) -> skeletonize -> trace polylines. Works on anything.
    ``dark``: adaptive threshold of dark pixels -> skeletonize -> trace. Better
    for inked line art; also measures each line's real thickness.
    Plus an optional silhouette outline from the alpha mask.

Fills
    ``builtin``: k-means color quantization in Lab -> per color region contours,
    drawn back-to-front by area (painter's algorithm, so holes are covered by
    the smaller regions drawn on top of them).
    ``vtracer``: hand each part to vtracer (polygon mode, stacked) instead.

Every function returns plain numpy polylines in pixel coordinates (x, y);
``pipeline.py`` turns them into schema objects.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass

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


def line_mask(rgb: np.ndarray, alpha: np.ndarray, method: str = "canny", low: int = 50, high: int = 150) -> np.ndarray:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    fg = alpha > 127
    if method == "canny":
        edges = cv2.Canny(cv2.GaussianBlur(gray, (3, 3), 0), low, high) > 0
        inner = cv2.erode(fg.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        edges &= inner  # the silhouette is handled by the outline stroke
        edges = cv2.dilate(edges.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        return edges & fg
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
    thickness = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, 3) if method == "dark" else None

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
