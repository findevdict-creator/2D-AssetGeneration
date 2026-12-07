#!/usr/bin/env python
"""2D scenes: split a scene image into parallax layers, add characters and props, animate the camera.

Subcommands::

    # Which models / motions / animations can be chosen (JSON, for the frontend too)
    python scene.py models

    # Scene image -> depth layers (layer JSONs + scene.json + debug preview). No Blender needed.
    python scene.py split landscape.jpg --out-dir shot1 --layers 3 --depth-model depth-anything-v2-small

    # Same, then build: add a walking character, pan the camera, render
    python scene.py split landscape.jpg --out-dir shot1 \\
        --character hero.json,x=0.2,y=0.92,h=0.35,anim=walk,to=0.7:0.92 \\
        --camera pan --direction right --amount 0.2 --build shot1/shot.blend --mp4 shot1/shot.mp4

    # Build any scene.json (hand-written or edited) into a .blend / PNG / MP4
    python scene.py build shot1/scene.json --out shot1/shot.blend --png shot1/still.png

    # Assemble assets without a backdrop image
    python scene.py assemble --character hero.json,x=0.35,anim=wave --character dog.png,kind=prop,x=0.7,h=0.2 \\
        --out duo/scene.json --build duo/duo.blend
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

log = logging.getLogger("gp_scene")


def _common_scene_args(p: argparse.ArgumentParser):
    g = p.add_argument_group("scene")
    g.add_argument("--character", action="append", default=[], metavar="SPEC",
                   help="add a character: path[,x=U,y=V,h=H,depth=D,anim=NAME,flip=1,to=U:V,name=N,kind=prop]")
    g.add_argument("--prop", action="append", default=[], metavar="SPEC", help="add a prop (same SPEC, not rigged)")
    g.add_argument("--camera", choices=["static", "pan", "dolly", "zoom", "sway"], default=None)
    g.add_argument("--direction", choices=["left", "right", "up", "down", "in", "out"], default=None)
    g.add_argument("--amount", type=float, default=None, help="camera motion size (see README)")
    g.add_argument("--lens", type=float, default=None, help="mm; longer = flatter parallax")
    g.add_argument("--frames", type=int, default=None)
    g.add_argument("--fps", type=int, default=None)
    g = p.add_argument_group("blender output")
    g.add_argument("--build", "--blend", dest="blend", help="build the scene and save this .blend")
    g.add_argument("--png", help="render the first frame to PNG")
    g.add_argument("--mp4", help="render the shot to MP4")
    g.add_argument("--engine", choices=["eevee", "workbench", "cycles"], default="eevee")
    g.add_argument("--resolution", type=int, default=1280, help="long side of the render (px)")


def parse_args(argv=None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("models", help="print selectable models, camera motions and animations as JSON")

    s = sub.add_parser("split", help="scene image -> depth layers + scene.json")
    s.add_argument("image")
    s.add_argument("--out-dir", required=True)
    s.add_argument("--layers", type=int, default=3)
    s.add_argument("--depth-model", default=None, help="see `scene.py models` (default depth-anything-v2-small)")
    s.add_argument("--segmenter", default="slic", help="slic | sam2-tiny | sam2-small | sam2-base-plus | sam2-large | none")
    s.add_argument("--inpaint", default="telea", choices=["telea", "ns", "none"])
    s.add_argument("--style", choices=["fill", "both", "lineart"], default="fill")
    s.add_argument("--colors", type=int, default=12, help="fill palette size per layer")
    s.add_argument("--min-area", type=float, default=40.0)
    s.add_argument("--epsilon", type=float, default=1.2)
    s.add_argument("--outline", action="store_true", help="ink outline around each non-backdrop layer")
    s.add_argument("--parallax", type=float, default=1.0, help="backdrop depth as a multiple of the camera distance")
    s.add_argument("--max-size", type=int, default=1600)
    s.add_argument("--strict", action="store_true", help="fail instead of falling back when a model can't load")
    _common_scene_args(s)

    b = sub.add_parser("build", help="scene.json -> .blend / PNG / MP4")
    b.add_argument("scene")
    b.add_argument("--out", help="output .blend (default: next to the scene)")
    _common_scene_args(b)

    a = sub.add_parser("assemble", help="combine characters and props into a scene.json (no backdrop image)")
    a.add_argument("--out", required=True, help="scene.json to write")
    a.add_argument("--aspect", default="16:9")
    _common_scene_args(a)

    return p.parse_args(argv)


def apply_overrides(scene, a):
    from scene_schema import parse_item_spec

    m = scene.camera.motion
    if a.camera:
        m.type = a.camera
        if a.camera in ("dolly", "zoom") and m.direction not in ("in", "out"):
            m.direction = "in"
    if a.direction:
        m.direction = a.direction
    if a.amount is not None:
        m.amount = a.amount
    m.__post_init__()
    if a.lens:
        scene.camera.lens = a.lens
    if a.frames:
        scene.frames = a.frames
    if a.fps:
        scene.fps = a.fps
    for spec in a.character:
        scene.items.append(parse_item_spec(spec, "character"))
    for spec in a.prop:
        scene.items.append(parse_item_spec(spec, "prop"))
    names = [it.name for it in scene.items]
    if len(names) != len(set(names)):
        raise SystemExit(f"item names must be unique, got {names}; add name=... to a SPEC")
    return scene


def _absolutize(scene, base: Path):
    """Command-line item paths are relative to the cwd (or absolute); the scene file stores them relative to itself."""
    import os

    for it in scene.items:
        for attr in ("doc", "image"):
            v = getattr(it, attr)
            if not v or (not Path(v).is_absolute() and (base / v).exists()):
                continue
            src = Path(v) if Path(v).is_absolute() else Path.cwd() / v
            if src.exists():
                setattr(it, attr, os.path.relpath(src.resolve(), base.resolve()))


def build(scene, base_dir: Path, a, blend_path: str | None):
    import render
    import scene_builder

    scene_builder.build_scene(scene, base_dir, engine=a.engine, resolution=a.resolution)
    if blend_path:
        render.save_blend(blend_path)
    if a.png:
        render.render_png(a.png)
    if a.mp4:
        render.render_mp4(a.mp4)


def cmd_models() -> int:
    import animations
    import layering
    from scene_schema import CAMERA_MOTIONS, ITEM_KINDS

    print(json.dumps({
        **layering.list_models(),
        "camera_motions": list(CAMERA_MOTIONS),
        "item_kinds": list(ITEM_KINDS),
        "animations": animations.list_animations(),
    }, indent=2))
    return 0


def cmd_split(a) -> int:
    import cv2

    import layering

    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    opt = layering.LayerOptions(
        n_layers=a.layers, segmenter=a.segmenter, inpaint=a.inpaint, max_size=a.max_size, style=a.style,
        n_colors=a.colors, min_area=a.min_area, epsilon=a.epsilon, outline=a.outline, parallax=a.parallax,
        fallback=not a.strict,
    )
    if a.depth_model:
        opt.depth_model = a.depth_model
    split = layering.split_scene(a.image, opt)
    paths = []
    for name, doc in zip(split.names, split.docs):
        p = out / f"{name}.json"
        doc.save(p)
        paths.append(p.name)
        log.info("layer %s: %s", name, doc.stats())
    cv2.imwrite(str(out / "layers_preview.png"), layering.preview_layers(split))
    scene = layering.layers_to_scene(split, paths, opt, name=Path(a.image).stem)
    _absolutize(apply_overrides(scene, a), out)
    scene.save(out / "scene.json")
    log.info("wrote %s (%d items)", out / "scene.json", len(scene.items))
    if a.blend or a.png or a.mp4:
        build(scene, out, a, a.blend)
    return 0


def cmd_build(a) -> int:
    from scene_schema import SceneDoc

    path = Path(a.scene)
    scene = apply_overrides(SceneDoc.load(path), a)
    _absolutize(scene, path.parent)
    blend = a.out or a.blend or (None if (a.png or a.mp4) else str(path.with_suffix(".blend")))
    build(scene, path.parent, a, blend)
    return 0


def cmd_assemble(a) -> int:
    from scene_schema import SceneDoc

    w, h = (int(v) for v in a.aspect.split(":"))
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    scene = apply_overrides(SceneDoc(frame=[1920, round(1920 * h / w)], name=out.stem), a)
    if not scene.items:
        raise SystemExit("assemble needs at least one --character or --prop")
    _absolutize(scene, out.parent)
    scene.save(out)
    log.info("wrote %s", out)
    if a.blend or a.png or a.mp4:
        build(scene, out.parent, a, a.blend)
    return 0


def main(argv=None) -> int:
    a = parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO, format="%(levelname)s %(name)s: %(message)s")
    if a.cmd == "models":
        return cmd_models()
    return {"split": cmd_split, "build": cmd_build, "assemble": cmd_assemble}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
