#!/usr/bin/env python
"""Image -> Blender Grease Pencil 2D character.

Examples::

    python main.py input.png --style lineart --out char.blend
    python main.py input.png --style both --rig --png char.png --mp4 wave.mp4 --out char.blend
    python main.py input.png --json-only --json char.json --preview preview.png   # no Blender needed
    python main.py --from-json char.json --out char.blend                          # rebuild from edited JSON
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

log = logging.getLogger("gp_pipeline")


def build_parser() -> argparse.ArgumentParser:
    """The CLI definition. The web server reads it too, so every option with ``choices``
    (models, methods, engines...) shows up as a picker in the UI without extra code."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="input image (png/jpg/webp...)")
    p.add_argument("--from-json", help="skip stages 1-4 and build from an existing CharacterDoc JSON")

    g = p.add_argument_group("output")
    g.add_argument("--out", help="output .blend file")
    g.add_argument("--json", help="write the intermediate CharacterDoc JSON here")
    g.add_argument("--preview", help="OpenCV raster preview PNG of the doc (no Blender)")
    g.add_argument("--parts-preview", help="debug PNG with each body part in its own colour")
    g.add_argument("--png", help="render a still PNG with Blender")
    g.add_argument("--mp4", help="render the animation to MP4 (use with --rig for the demo wave)")
    g.add_argument("--json-only", action="store_true", help="stop after stage 4 (bpy not imported)")

    g = p.add_argument_group("analysis")
    g.add_argument("--style", choices=["lineart", "fill", "both"], default="lineart")
    g.add_argument("--no-parts", action="store_true", help="single layer, skip pose-based part split")
    g.add_argument("--bg", choices=["auto", "alpha", "rembg", "threshold", "none"], default="auto")
    g.add_argument("--max-size", type=int, default=1024, help="longest image side after resize (px)")
    g.add_argument("--no-denoise", action="store_true")

    g = p.add_argument_group("vectorize")
    g.add_argument("--line-method", choices=["canny", "dark"], default="canny",
                   help="canny: any image; dark: inked line art (keeps real line widths)")
    g.add_argument("--line-width", type=float, default=2.0, help="line width in source pixels")
    g.add_argument("--line-color", choices=["fixed", "sample"], default="fixed")
    g.add_argument("--no-outline", action="store_true", help="skip the silhouette outline stroke")
    g.add_argument("--canny", type=int, nargs=2, default=(50, 150), metavar=("LOW", "HIGH"))
    g.add_argument("--epsilon", type=float, default=1.0, help="polyline simplification tolerance (px)")
    g.add_argument("--smooth", type=int, default=1, help="Chaikin smoothing iterations")
    g.add_argument("--colors", type=int, default=8, help="fill palette size (k-means)")
    g.add_argument("--min-area", type=float, default=30.0, help="drop fill regions smaller than this (px^2)")
    g.add_argument("--vectorizer", choices=["builtin", "vtracer"], default="builtin", help="fill vectorizer")

    g = p.add_argument_group("blender")
    g.add_argument("--name", default="Character")
    g.add_argument("--height", type=float, default=2.0, help="character height in Blender units")
    g.add_argument("--rig", action="store_true", help="build an armature from the pose and bind the layers")
    g.add_argument("--animate", action="store_true", help="add a demo wave animation (implies --rig)")
    g.add_argument("--engine", choices=["eevee", "workbench", "cycles"], default="eevee")
    g.add_argument("--resolution", type=int, default=1024, help="render size of the long side (px)")
    g.add_argument("--opaque", action="store_true", help="white background instead of transparent PNG")

    p.add_argument("-v", "--verbose", action="store_true")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    p = build_parser()
    a = p.parse_args(argv)
    if not a.input and not a.from_json:
        p.error("give an input image or --from-json")
    if a.mp4:
        a.animate = True
    if a.animate:
        a.rig = True
    if not a.json_only and not (a.out or a.png or a.mp4):
        a.out = str(Path(a.input or a.from_json).with_suffix(".blend").name)
    return a


def make_doc(a):
    from schema import CharacterDoc

    if a.from_json:
        return CharacterDoc.load(a.from_json)
    from pipeline import Options, image_to_doc

    opt = Options(
        style=a.style, parts=not a.no_parts, max_size=a.max_size, bg=a.bg, denoise=not a.no_denoise,
        line_method=a.line_method, line_width=a.line_width, line_color=a.line_color, outline=not a.no_outline,
        epsilon=a.epsilon, smooth=a.smooth, canny=tuple(a.canny), n_colors=a.colors, min_area=a.min_area,
        vectorizer=a.vectorizer,
    )
    return image_to_doc(a.input, opt)


def build_blender(doc, a) -> None:
    # Imported lazily: stages 1-4 must work without bpy installed.
    import gp_builder
    import render

    gp_builder.reset_scene()
    obj, mapping = gp_builder.build_grease_pencil(doc, name=a.name, height=a.height)
    if a.rig:
        import rig

        arm = rig.build_armature(doc, obj, mapping)
        if arm is not None and a.animate:
            rig.add_demo_animation(arm)
    render.setup_camera(mapping, resolution=a.resolution)
    render.setup_render(a.engine, transparent=not a.opaque)
    if a.out:
        render.save_blend(a.out)
    if a.png:
        render.render_png(a.png)
    if a.mp4:
        render.render_mp4(a.mp4)


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    doc = make_doc(a)
    log.info("doc ready in %.1fs: %s", time.time() - t0, doc.stats())

    if a.json:
        doc.save(a.json)
        log.info("wrote %s", a.json)
    if a.preview or a.parts_preview:
        from preview import render_preview

        if a.preview:
            render_preview(doc, a.preview)
        if a.parts_preview:
            render_preview(doc, a.parts_preview, color_by_part=True)
    if a.json_only:
        return 0

    build_blender(doc, a)
    log.info("done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
