"""Stages 1-4 glued together: image file -> CharacterDoc. No Blender imports."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np

import analyze as analyze_mod
import models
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
    bg_model: str = models.default("background")  # rembg model, see models.py
    pose_model: str = models.default("pose")
    parts_model: str = models.default("parts")
    denoise: bool = True
    defringe: bool = True  # recolour anti-aliased edge pixels (no light specks)
    line_method: str = models.default("lines")  # xdog | dark | canny | informative
    line_width: float = 2.0
    line_color: str = "fixed"  # fixed | sample
    outline: bool = True
    epsilon: float = 1.0
    smooth: int = 1
    canny: tuple[int, int] = (50, 150)
    n_colors: int = 12
    min_area: float = 30.0
    vectorizer: str = "builtin"  # builtin | vtracer (fills only)
    base_fill: bool = True  # flat per-part underlay: no background showing between fill regions
    joint_caps: bool = True  # extra fill behind each joint so bends don't tear
    meta: dict = field(default_factory=dict)


def image_to_doc(path: str, opt: Options | None = None) -> CharacterDoc:
    opt = opt or Options()
    if opt.style not in STYLES:
        raise ValueError(f"style must be one of {STYLES}")

    pre = preprocess(path, max_size=opt.max_size, bg=opt.bg, denoise=opt.denoise, rembg_model=opt.bg_model,
                     defringe=opt.defringe)
    h, w = pre.alpha.shape

    if opt.parts:
        ana = analyze_mod.analyze(pre.rgb, pre.alpha, pose_model=opt.pose_model, parts_model=opt.parts_model)
    else:
        ana = analyze_mod.Analysis(labels=np.where(pre.alpha > 127, 0, -1).astype(np.int16), part_names=["body"])
    names = ana.part_names

    doc = CharacterDoc(width=w, height=h, source=str(path), keypoints=ana.keypoints)
    doc.meta = {
        "style": opt.style,
        "bg_method": pre.bg_method,
        "models": {
            "background": opt.bg_model if pre.bg_method == "rembg" else pre.bg_method,
            "pose": opt.pose_model if opt.parts else "none",
            "parts": opt.parts_model if opt.parts and len(names) > 1 else "none",
            "lines": opt.line_method,
            "fills": opt.vectorizer,
        },
        "scale": pre.scale,
        "crop_offset": list(pre.offset),
        **opt.meta,
    }
    parts = [doc.part(n, analyze_mod.PART_Z.get(n, 0)) for n in names]

    if opt.style in ("fill", "both"):
        under = vectorize.underlays(
            pre.rgb, pre.alpha, ana.labels, names, ana.keypoints, analyze_mod.JOINTS, analyze_mod.PART_Z,
            base=opt.base_fill, caps=opt.joint_caps and len(names) > 1, min_area=opt.min_area, epsilon=opt.epsilon,
        )
        for f in sorted(under, key=lambda f: f.order):
            # Base underlays go first in "fills"; joint caps get their own bottom layer so the rig
            # can keep them rigid on the part behind the joint (they must stay put to cover the gap).
            parts[max(f.part, 0)].layer("caps" if f.order == vectorize.CAP_ORDER else "fills").strokes.append(
                Stroke(points=f.points.tolist(), color=list(f.color), width=0.0, fill=True, closed=True)
            )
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
