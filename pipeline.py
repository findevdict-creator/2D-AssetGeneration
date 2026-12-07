"""Stages 1-4 glued together: image file -> CharacterDoc. No Blender imports."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

import analyze as analyze_mod
import vectorize
from preprocess import preprocess
from schema import CharacterDoc, Stroke

log = logging.getLogger(__name__)

STYLES = ("lineart", "fill", "both")


@dataclass
class Options:
    style: str = "lineart"  # lineart | fill | both
    parts: bool = True  # split into body-part layers using the pose
    max_size: int = 1024
    bg: str = "auto"  # auto | alpha | rembg | threshold | none
    denoise: bool = True
    line_method: str = "canny"  # canny | dark
    line_width: float = 2.0
    line_color: str = "fixed"  # fixed | sample
    outline: bool = True
    epsilon: float = 1.0
    smooth: int = 1
    canny: tuple[int, int] = (50, 150)
    n_colors: int = 8
    min_area: float = 30.0
    vectorizer: str = "builtin"  # builtin | vtracer (fills only)
    meta: dict = field(default_factory=dict)


def image_to_doc(path: str, opt: Options | None = None) -> CharacterDoc:
    opt = opt or Options()
    if opt.style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")

    pre = preprocess(path, max_size=opt.max_size, bg=opt.bg, denoise=opt.denoise)
    h, w = pre.alpha.shape

    if opt.parts:
        ana = analyze_mod.analyze(pre.rgb, pre.alpha)
    else:
        ana = analyze_mod.Analysis(labels=np.where(pre.alpha > 127, 0, -1).astype(np.int16), part_names=["body"])
    names = ana.part_names

    doc = CharacterDoc(width=w, height=h, source=str(path), keypoints=ana.keypoints)
    doc.meta = {
        "style": opt.style,
        "bg_method": pre.bg_method,
        "scale": pre.scale,
        "crop_offset": list(pre.offset),
        **opt.meta,
    }
    parts = [doc.part(n, analyze_mod.PART_Z.get(n, 0)) for n in names]

    if opt.style in ("fill", "both"):
        if opt.vectorizer == "vtracer":
            fills = vectorize.extract_fills_vtracer(pre.rgb, pre.alpha, ana.labels, len(names), opt.n_colors, opt.min_area)
        else:
            fills = vectorize.extract_fills(
                pre.rgb, pre.alpha, ana.labels, len(names), opt.n_colors, opt.min_area, opt.epsilon * 1.5, opt.smooth
            )
        for f in sorted(fills, key=lambda f: f.order):
            parts[max(f.part, 0)].layer("fills").strokes.append(
                Stroke(points=f.points.tolist(), color=list(f.color), width=0.0, fill=True, closed=True)
            )

    if opt.style in ("lineart", "both"):
        lines = vectorize.extract_lines(
            pre.rgb,
            pre.alpha,
            ana.labels,
            method=opt.line_method,
            width=opt.line_width,
            outline=opt.outline,
            epsilon=opt.epsilon,
            smooth=opt.smooth,
            color=opt.line_color,
            canny=opt.canny,
        )
        for ln in lines:
            parts[max(ln.part, 0)].layer("lines").strokes.append(
                Stroke(points=ln.points.tolist(), color=list(ln.color), width=ln.width, fill=False, closed=ln.closed)
            )

    doc.parts = [p for p in doc.parts if any(l.strokes for l in p.layers)]
    log.info("doc: %s", doc.stats())
    return doc
