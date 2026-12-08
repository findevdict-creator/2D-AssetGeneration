#!/usr/bin/env python
"""Image -> rigged 3D character in Blender (mesh, skeleton, colours, animator-ready .blend).

Examples::

    python main3d.py hero.png --out hero3d.blend                         # Hunyuan3D-2mini turbo (GPU)
    python main3d.py front.png --back back.png --side side.png --mesh-model hunyuan3d-mv-turbo --out hero.blend
    python main3d.py hero.png --mesh-model partcrafter --num-parts 8 --glb hero.glb
    python main3d.py hero.png --mesh-model inflate --skeleton-model template --png hero.png   # no GPU
    python main3d.py hero.png --json-only --json hero3d.json      # model stages only (no Blender)
    python main3d.py --from-json hero3d.json --out hero.blend     # Blender stage only

GPU stages load one model at a time (fp16) and free it before the next, to fit 8 GB.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import time
from pathlib import Path

import models
from char3d import registry

log = logging.getLogger("char3d")


def _help(stage: str) -> str:
    st = registry.STAGES[stage]
    return f"{st.label} (default {st.default}). " + " ".join(f"[{c.id}] {c.description}" for c in st.choices)


def build_parser() -> argparse.ArgumentParser:
    """The CLI. The web server reads it too: options with ``choices`` become pickers."""
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("input", nargs="?", help="front view image")
    p.add_argument("--from-json", help="skip the model stages and build from a character3d JSON")

    g = p.add_argument_group("extra views (optional)")
    g.add_argument("--side", help="side view image (used by hunyuan3d-mv and for colours)")
    g.add_argument("--side-view", choices=["left", "right"], default="left",
                   help="which side the --side image shows: the character's left or right")
    g.add_argument("--back", help="back view image (used by hunyuan3d-mv and for colours)")

    g = p.add_argument_group("output")
    g.add_argument("--out", help="output .blend")
    g.add_argument("--json", help="write the intermediate character3d JSON (+ .npz meshes) here")
    g.add_argument("--glb", help="export the rigged character (and animation) as glTF binary")
    g.add_argument("--fbx", help="export the rigged character as FBX (Unity / Unreal)")
    g.add_argument("--mesh-glb", help="unrigged, vertex-coloured GLB straight from the model stages (no Blender)")
    g.add_argument("--png", help="render a still PNG")
    g.add_argument("--mp4", help="render the demo animation to MP4 (implies --animate)")
    g.add_argument("--json-only", action="store_true", help="stop before Blender (bpy not imported)")
    g.add_argument("--list-models", action="store_true", help="print the selectable 3D models as JSON and exit")

    g = p.add_argument_group("models (see --list-models)")
    for stage, dest in (("mesh", "mesh_model"), ("skeleton", "skeleton_model"), ("skinning", "skinning"),
                        ("texture", "texture")):
        g.add_argument(registry.STAGES[stage].flag, dest=dest, choices=registry.choice_ids(stage),
                       default=registry.default(stage), help=_help(stage))
    g.add_argument("--bg", choices=["auto", "alpha", "rembg", "threshold", "none"], default="auto",
                   help="background removal: the image's alpha if it has one, else --bg-model, else threshold")
    g.add_argument(models.STAGES["background"].flag, dest="bg_model", choices=models.choice_ids("background"),
                   default=models.default("background"), help="background removal model (same as the 2D pipeline)")

    g = p.add_argument_group("generation")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--steps", type=int, default=0, help="diffusion steps (0 = the model's default)")
    g.add_argument("--octree", type=int, default=256,
                   help="Hunyuan3D surface resolution: 256 fits 8 GB comfortably, 380 is finer")
    g.add_argument("--num-parts", type=int, default=0, help="PartCrafter parts, 1-16 (0 = from the pose)")
    g.add_argument("--tokens", type=int, default=0, help="PartCrafter tokens per part (0 = auto for the VRAM)")
    g.add_argument("--offload", action="store_true", help="offload idle sub-models to the CPU (less VRAM, slower)")
    g.add_argument("--hf-token", default=None, help="Hugging Face token for gated weights (default: $HF_TOKEN)")

    g = p.add_argument_group("blender")
    g.add_argument("--name", default="Character")
    g.add_argument("--height", type=float, default=1.8, help="character height in metres")
    g.add_argument("--faces", type=int, default=60000, help="decimate to about this many faces (0 = keep all)")
    g.add_argument("--no-ik", action="store_true", help="FK only: no IK targets, poles or switches")
    g.add_argument("--animate", action="store_true", help="add a demo idle + wave animation")
    g.add_argument("--engine", choices=["eevee", "workbench", "cycles"], default="eevee")
    g.add_argument("--resolution", type=int, default=1024, help="render size (px)")
    g.add_argument("--opaque", action="store_true", help="grey background instead of transparent PNG")

    p.add_argument("-v", "--verbose", action="store_true")
    return p


def parse_args(argv=None) -> argparse.Namespace:
    p = build_parser()
    a = p.parse_args(argv)
    if a.list_models:
        return a
    if not a.input and not a.from_json:
        p.error("give an input image or --from-json")
    if a.mp4:
        a.animate = True
    if not a.json_only and not (a.out or a.png or a.mp4 or a.glb or a.fbx):
        a.out = str(Path(a.input or a.from_json).with_suffix(".blend").name)
    return a


def make_doc(a):
    from char3d.doc import Character3D

    if a.from_json:
        return Character3D.load(a.from_json)
    from char3d.meshgen import MeshOptions
    from char3d.pipeline import Options3D, run

    opt = Options3D(
        mesh_model=a.mesh_model, skeleton_model=a.skeleton_model, texture=a.texture, height=a.height,
        bg=a.bg, bg_model=a.bg_model, side=a.side, side_view=a.side_view, back=a.back,
        mesh=MeshOptions(seed=a.seed, steps=a.steps, octree=a.octree, num_parts=a.num_parts, tokens=a.tokens,
                         offload=a.offload, hf_token=a.hf_token or os.environ.get("HF_TOKEN")),
    )
    return run(a.input, opt)


def build_blender(doc, a) -> None:
    from char3d import builder

    res = builder.build(doc, name=a.name, skinning=a.skinning, faces=a.faces, ik=not a.no_ik,
                        animate=a.animate, front_rgba=doc.front_rgba)
    import render

    builder.setup_scene(doc, a.resolution, a.engine, transparent=not a.opaque)
    if a.out:
        render.save_blend(a.out)
    if a.glb:
        builder.export(a.glb, "glb", res["objects"], res["armature"])
    if a.fbx:
        builder.export(a.fbx, "fbx", res["objects"], res["armature"])
    if a.png:
        render.render_png(a.png)
    if a.mp4:
        render.render_mp4(a.mp4)


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.list_models:
        print(json.dumps(registry.catalog(), indent=2))
        return 0
    logging.basicConfig(level=logging.DEBUG if a.verbose else logging.INFO,
                        format="%(levelname)s %(name)s: %(message)s")
    t0 = time.time()
    doc = make_doc(a)
    log.info("model stages done in %.1fs: %s", time.time() - t0, doc.stats())
    if a.json:
        doc.save(a.json)
        log.info("wrote %s", a.json)
    if a.mesh_glb and doc.export_glb(a.mesh_glb):
        log.info("wrote %s", a.mesh_glb)
    if a.json_only:
        return 0
    build_blender(doc, a)
    log.info("done in %.1fs", time.time() - t0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
