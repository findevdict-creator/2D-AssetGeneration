"""Stage 7: camera, PNG/MP4 rendering and .blend output (bpy).

Headless rendering needs an OpenGL context. The bpy wheel creates one through
EGL, so on a Linux box without a display install ``libegl1`` plus Mesa
(``libegl-mesa0 libgl1-mesa-dri``) and it renders on the CPU (llvmpipe).
"""

from __future__ import annotations

import logging
import math
from pathlib import Path

import bpy

from gp_builder import Mapping

log = logging.getLogger(__name__)

ENGINES = {"eevee": "BLENDER_EEVEE", "workbench": "BLENDER_WORKBENCH", "cycles": "CYCLES"}


def setup_camera(mapping: Mapping, resolution: int = 1024, margin: float = 1.08, scene=None,
                 min_aspect: float = 0.0) -> bpy.types.Object:
    """Front orthographic camera framing the whole character.

    ``min_aspect`` (width / height) widens the frame of a tall character so that
    animated limbs (arms raised sideways) stay in the picture.
    """
    scene = scene or bpy.context.scene
    world_h = mapping.height * mapping.scale
    world_w = max(mapping.width * mapping.scale, world_h * min_aspect)
    cam_data = bpy.data.cameras.new("Camera")
    cam_data.type = "ORTHO"
    cam_data.ortho_scale = max(world_w, world_h) * margin
    cam = bpy.data.objects.new("Camera", cam_data)
    scene.collection.objects.link(cam)
    cam.location = (0.0, -10.0, world_h / 2.0)
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
    scene.camera = cam

    # Match the render aspect to the image; ortho_scale applies to the long side.
    if world_w >= world_h:
        scene.render.resolution_x = resolution
        scene.render.resolution_y = max(2, round(resolution * world_h / world_w))
    else:
        scene.render.resolution_y = resolution
        scene.render.resolution_x = max(2, round(resolution * world_w / world_h))
    scene.render.resolution_x += scene.render.resolution_x % 2  # even sizes for video codecs
    scene.render.resolution_y += scene.render.resolution_y % 2
    scene.render.resolution_percentage = 100
    return cam


def setup_render(engine: str = "eevee", transparent: bool = True, scene=None):
    scene = scene or bpy.context.scene
    scene.render.engine = ENGINES.get(engine, engine)
    scene.render.film_transparent = transparent
    # Flat 2D colours: no filmic/AgX tone mapping on the material colours.
    scene.view_settings.view_transform = "Standard"
    scene.view_settings.look = "None"
    if scene.world is None:
        scene.world = bpy.data.worlds.new("World")
    world = scene.world
    world.color = (1.0, 1.0, 1.0)
    if getattr(world, "use_nodes", True) is False and hasattr(world, "use_nodes"):
        world.use_nodes = True  # attribute is deprecated (always on) in 5.x
    bg = world.node_tree.nodes.get("Background") if world.node_tree else None
    if bg is not None:
        bg.inputs["Color"].default_value = (1.0, 1.0, 1.0, 1.0)
        bg.inputs["Strength"].default_value = 1.0


def render_png(path: str | Path, scene=None) -> Path:
    scene = scene or bpy.context.scene
    path = Path(path).resolve()
    s = scene.render.image_settings
    if hasattr(s, "media_type"):  # Blender 5.0+
        s.media_type = "IMAGE"
    s.file_format = "PNG"
    s.color_mode = "RGBA" if scene.render.film_transparent else "RGB"
    scene.render.filepath = str(path)
    bpy.ops.render.render(write_still=True)
    log.info("rendered %s", path)
    return path


def render_mp4(path: str | Path, scene=None) -> Path:
    """Render the scene's frame range to an H.264 MP4 (opaque background)."""
    scene = scene or bpy.context.scene
    path = Path(path).resolve()
    transparent = scene.render.film_transparent
    scene.render.film_transparent = False  # H.264 has no alpha
    s = scene.render.image_settings
    if hasattr(s, "media_type"):  # Blender 5.0 split images and video
        s.media_type = "VIDEO"
    s.file_format = "FFMPEG"
    s.color_mode = "RGB"
    ff = scene.render.ffmpeg
    ff.format = "MPEG4"
    ff.codec = "H264"
    ff.constant_rate_factor = "HIGH"
    scene.render.filepath = str(path)
    bpy.ops.render.render(animation=True)
    scene.render.film_transparent = transparent
    log.info("rendered %s (frames %d-%d)", path, scene.frame_start, scene.frame_end)
    return path


def save_blend(path: str | Path) -> Path:
    path = Path(path).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    bpy.ops.wm.save_as_mainfile(filepath=str(path), compress=True)
    log.info("saved %s", path)
    return path
