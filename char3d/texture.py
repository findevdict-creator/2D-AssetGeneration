"""Stage 4: colour the mesh by projecting the input view(s) onto it (per-vertex colours).

Each view colours the vertices it can see: the vertex faces that camera (normal test) and is
not hidden behind other surface (a depth buffer rasterised from the mesh). Where several views
see a vertex, they are blended by how squarely each one sees it. Vertices no view sees (the
back, without a back image) are filled by diffusing colours across the mesh from the nearest
coloured surface, so the back of a hoodie comes out hoodie-coloured, not grey.
"""

from __future__ import annotations

import logging

import cv2
import numpy as np

from . import geometry
from .geometry import View
from .views import ViewImage

log = logging.getLogger(__name__)


_BARY = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1 / 3, 1 / 3, 1 / 3], [2 / 3, 1 / 6, 1 / 6],
                  [1 / 6, 2 / 3, 1 / 6], [1 / 6, 1 / 6, 2 / 3], [0.5, 0.5, 0], [0, 0.5, 0.5], [0.5, 0, 0.5]])


def _zbuffer(verts, faces, view: View, shape, f: float) -> np.ndarray:
    """Nearest depth per pixel of a ``f``-scaled image, splatting 10 points per triangle
    (small triangles at this resolution, so the splats cover the surface)."""
    h, w = max(1, round(shape[0] * f)), max(1, round(shape[1] * f))
    px = view.to_pixels(geometry.project(verts, view.name)) * f
    d = geometry.depth(verts, view.name)
    zb = np.full(h * w, np.inf)
    for b in _BARY:
        p = np.einsum("k,fkd->fd", b, px[faces])
        z = d[faces] @ b
        u, v = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
        ok = (u >= 0) & (u < w) & (v >= 0) & (v < h)
        np.minimum.at(zb, v[ok] * w + u[ok], z[ok])
    zb = zb.reshape(h, w)
    finite = np.where(np.isinf(zb), 1e9, zb).astype(np.float32)
    # close pinholes between splats (keeps the nearer surface)
    return cv2.erode(finite, np.ones((3, 3), np.uint8))


def bilinear(img: np.ndarray, px: np.ndarray) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.clip(px[:, 0], 0, w - 1.001)
    y = np.clip(px[:, 1], 0, h - 1.001)
    x0, y0 = x.astype(int), y.astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    im = img.astype(np.float32)
    return (im[y0, x0] * (1 - fx) * (1 - fy) + im[y0, x0 + 1] * fx * (1 - fy) +
            im[y0 + 1, x0] * (1 - fx) * fy + im[y0 + 1, x0 + 1] * fx * fy)


def deink(rgb: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """The picture with its thin dark lines (ink outlines, folds) painted over by the colours
    around them. Used only to seed the colours of unseen surface, so the back of a drawn
    character gets its shirt colour rather than an average that includes the ink."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.int16)
    k = max(5, (min(rgb.shape[:2]) // 60) | 1)
    bg = cv2.dilate(gray.astype(np.uint8), np.ones((k, k), np.uint8)).astype(np.int16)
    ink = ((bg - gray) > 40).astype(np.uint8) * 255
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    ink[alpha <= 127] = 255  # don't pull background colour in from outside either
    out = cv2.inpaint(rgb, ink, 5, cv2.INPAINT_TELEA)
    return out


def project_view(verts, faces, normals, img: ViewImage, view: View, tol: float):
    """Colours (N,3), ink-free colours (N,3) and weights (N,) for one view."""
    h, w = img.alpha.shape
    px = view.to_pixels(geometry.project(verts, img.name))
    _, vdir = geometry.VIEWS[img.name]
    facing = np.clip(-(normals @ vdir), 0, 1)
    d = geometry.depth(verts, img.name)
    # z-buffer at about one pixel per mesh edge, so the splats cover every triangle
    edge = np.median(np.linalg.norm(verts[faces[:, 0]] - verts[faces[:, 1]], axis=1))
    f = min(1.0, 1.0 / max(edge / view.scale / 1.5, 1e-9))
    zb = _zbuffer(verts, faces, view, (h, w), f)
    ui = np.clip(np.round(px[:, 0]).astype(int), 0, w - 1)
    vi = np.clip(np.round(px[:, 1]).astype(int), 0, h - 1)
    zu = np.clip(np.round(px[:, 0] * f).astype(int), 0, zb.shape[1] - 1)
    zv = np.clip(np.round(px[:, 1] * f).astype(int), 0, zb.shape[0] - 1)
    inside = (px[:, 0] >= 0) & (px[:, 0] < w) & (px[:, 1] >= 0) & (px[:, 1] < h)
    visible = inside & (d <= zb[zv, zu] + tol) & (img.alpha[vi, ui] > 127)
    rgb = bilinear(img.rgb, px)
    clean = bilinear(deink(img.rgb, img.alpha), px)
    wgt = np.where(visible, facing ** 2 + 1e-3, 0.0)
    return rgb, clean, wgt


def fill_unseen(verts, faces, colors, known, iters: int = 300) -> np.ndarray:
    """Diffuse known colours into unknown vertices over the mesh edges, then nearest-neighbour."""
    from scipy.sparse import coo_matrix, diags

    n = len(verts)
    if known.all() or not known.any():
        return colors
    e = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    e = np.concatenate([e, e[:, ::-1]])
    A = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(n, n)).tocsr()
    A.data[:] = 1.0
    deg = np.asarray(A.sum(1)).ravel()
    P = diags(1.0 / np.maximum(deg, 1)) @ A
    c = np.where(known[:, None], colors, 0.0)
    m = known.astype(np.float64)  # confidence: 1 = known, decays with distance from known vertices
    for _ in range(iters):
        cw, m_new = P @ (c * m[:, None]), P @ m
        upd = ~known & (m_new > 1e-9)
        c[upd] = cw[upd] / m_new[upd, None]
        m = np.where(known, 1.0, np.minimum(1.0, m_new))
        if (m > 1e-9).all():
            break
    done = known | (m > 1e-9)
    if not done.all():
        from scipy.spatial import cKDTree

        _, idx = cKDTree(verts[done]).query(verts[~done])
        c[~done] = c[done][idx]
    return c


def vertex_colors(verts: np.ndarray, faces: np.ndarray, views: dict[str, ViewImage], fits: dict[str, View]
                  ) -> np.ndarray:
    """(N,4) uint8 RGBA per vertex."""
    normals = geometry.vertex_normals(verts, faces)
    tol = 0.01 * float(np.ptp(verts[:, 2]))
    acc = np.zeros((len(verts), 3))
    acc_clean = np.zeros((len(verts), 3))
    wsum = np.zeros(len(verts))
    for name, img in views.items():
        rgb, clean, w = project_view(verts, faces, normals, img, fits[name], tol)
        acc += rgb * w[:, None]
        acc_clean += clean * w[:, None]
        wsum += w
        log.info("texture: %s view colours %.0f%% of the vertices", name, 100 * (w > 0).mean())
    known = wsum > 0
    colors = np.where(known[:, None], acc / np.maximum(wsum, 1e-9)[:, None], 0.0)
    # Fill the unseen side only from surface seen squarely: grazing views sample the drawn
    # outline at the silhouette edge, which would otherwise paint the back in ink colour.
    seeds = wsum >= 0.5 ** 2
    clean = np.where(known[:, None], acc_clean / np.maximum(wsum, 1e-9)[:, None], 0.0)
    filled = fill_unseen(verts, faces, clean, seeds)
    colors = np.where((known & ~seeds & (wsum < 0.1 ** 2))[:, None] | ~known[:, None], filled, colors)
    out = np.empty((len(verts), 4), np.uint8)
    out[:, :3] = np.clip(np.round(colors), 0, 255)
    out[:, 3] = 255
    return out
