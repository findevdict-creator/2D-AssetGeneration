"""Build a :class:`scene_schema.SceneDoc` in Blender: layers, characters, props, camera (bpy).

Depth placement (multiplane camera)
-----------------------------------
The perspective camera rests at ``(0, -D, H/2)`` looking along +Y at the
reference plane (Y=0, height ``H = world_height``), with its lens chosen so the
plane fills the frame exactly: ``D = lens * W / 36`` on a 36 mm sensor.

An object placed ``d`` units behind the plane is scaled by ``s = (D + d) / D``
about the camera, so at rest it projects to exactly where it was drawn. When
the camera trucks sideways, nearer objects slide further across the frame than
far ones: parallax, with no change to how the still frame looks.

Every item becomes its own Grease Pencil object (built by :mod:`gp_builder`);
characters can be rigged (:mod:`rig`) and animated (:mod:`animations`).
"""

from __future__ import annotations

import logging
import math
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import bpy
import numpy as np

import animations
import gp_builder
import render
from schema import CharacterDoc
from scene_schema import CameraMotion, SceneDoc, SceneItem

log = logging.getLogger(__name__)

SENSOR = 36.0


@dataclass
class Frame:
    """The reference plane and the resting camera."""

    width: float  # world units
    height: float
    distance: float  # camera to plane

    @classmethod
    def for_scene(cls, scene: SceneDoc) -> "Frame":
        w = scene.world_width
        return cls(w, scene.world_height, scene.camera.lens * w / SENSOR)

    @property
    def camera(self) -> np.ndarray:
        return np.array([0.0, -self.distance, self.height / 2.0])

    def depth_scale(self, depth: float) -> float:
        s = (self.distance + depth) / self.distance
        if s <= 0.05:
            raise ValueError(f"depth {depth} puts the item behind the camera (distance {self.distance:.2f})")
        return s

    def place(self, u: float, v: float, depth: float) -> tuple[np.ndarray, float]:
        """World location of frame point (u, v) pushed to ``depth``, and the scale that keeps its screen size."""
        s = self.depth_scale(depth)
        p0 = np.array([(u - 0.5) * self.width, 0.0, (1.0 - v) * self.height])
        cam = self.camera
        return cam + s * (p0 - cam), s


def _resolve(path: str, base_dir: Path) -> Path:
    p = Path(path)
    return p if p.is_absolute() else (base_dir / p)


def load_item_doc(item: SceneItem, base_dir: Path) -> CharacterDoc:
    if item.doc:
        return CharacterDoc.load(_resolve(item.doc, base_dir))
    from pipeline import Options, image_to_doc  # stages 1-4, only when an item is an image

    opts = {"style": "both", **item.pipeline}
    if item.kind == "prop":
        opts.setdefault("parts", False)
    return image_to_doc(str(_resolve(item.image, base_dir)), Options(**opts))


@contextmanager
def _linear_keys():
    prefs = bpy.context.preferences.edit
    old = prefs.keyframe_new_interpolation_type
    prefs.keyframe_new_interpolation_type = "LINEAR"
    try:
        yield
    finally:
        prefs.keyframe_new_interpolation_type = old


def _set_transform(obj: bpy.types.Object, loc, s: float, flip: bool):
    obj.location = tuple(float(v) for v in loc)
    obj.scale = (-s if flip else s, s, s)


def build_item(item: SceneItem, doc: CharacterDoc, frame: Frame, scene: SceneDoc, bscene) -> dict:
    out: dict = {"item": item.name}
    if item.kind == "layer":
        obj, _ = gp_builder.build_grease_pencil(doc, name=item.name, height=frame.height, scene=bscene)
        if abs(doc.width / doc.height - scene.aspect) > 0.01:
            log.warning("layer %s aspect %.3f differs from the frame %.3f", item.name, doc.width / doc.height, scene.aspect)
        loc, s = frame.place(0.5, 1.0, item.depth)  # the doc's bottom-centre is the frame's
        _set_transform(obj, loc, s, item.flip)
        out.update(object=obj, root=obj, scale=s)
        return out

    obj, mapping = gp_builder.build_grease_pencil(doc, name=item.name, height=item.height * frame.height, scene=bscene)
    root, arm = obj, None
    if item.wants_rig:
        import rig

        arm = rig.build_armature(doc, obj, mapping, scene=bscene)
        if arm is not None:
            root = arm
    if item.animation not in ("", "none"):
        if arm is None:
            log.warning("item %s: animation %r needs a rig; skipped", item.name, item.animation)
        else:
            animations.apply(arm, item.animation, 1, scene.frames, **item.animation_params)

    loc, s = frame.place(*item.anchor, item.depth)
    _set_transform(root, loc, s, item.flip)
    if item.path:
        with _linear_keys():
            for k in sorted(item.path, key=lambda k: k.frame if k.frame >= 0 else scene.frames):
                f = scene.frames if k.frame < 0 else k.frame
                root.location = tuple(frame.place(*k.anchor, item.depth)[0])
                root.keyframe_insert("location", frame=f)
    out.update(object=obj, armature=arm, root=root, scale=s)
    return out


# ------------------------------------------------------------------ camera


def motion_keys(m: CameraMotion, frame: Frame, n_frames: int) -> list[tuple[int, float, float, float, float]]:
    """Camera keys as (frame, dx, dz, forward, zoom) relative to the resting camera."""
    last = max(2, n_frames)
    if m.type == "static":
        return [(1, 0.0, 0.0, 0.0, 1.0)]
    if m.type == "pan":
        sign = -1.0 if m.direction in ("left", "down") else 1.0
        if m.direction in ("up", "down"):
            a = sign * m.amount * frame.height / 2
            return [(1, 0.0, -a, 0.0, 1.0), (last, 0.0, a, 0.0, 1.0)]
        a = sign * m.amount * frame.width / 2
        return [(1, -a, 0.0, 0.0, 1.0), (last, a, 0.0, 0.0, 1.0)]
    if m.type == "dolly":
        f = m.amount * frame.distance
        ks = [(1, 0.0, 0.0, 0.0, 1.0), (last, 0.0, 0.0, f, 1.0)]
        return ks if m.direction != "out" else [(1, 0.0, 0.0, f, 1.0), (last, 0.0, 0.0, 0.0, 1.0)]
    if m.type == "zoom":
        z = 1.0 + m.amount
        ks = [(1, 0.0, 0.0, 0.0, 1.0), (last, 0.0, 0.0, 0.0, z)]
        return ks if m.direction != "out" else [(1, 0.0, 0.0, 0.0, z), (last, 0.0, 0.0, 0.0, 1.0)]
    if m.type == "sway":
        n = max(4, int(8 * m.cycles))
        a = m.amount * frame.width / 2
        return [(1 + round(i * (last - 1) / n), a * math.sin(2 * math.pi * m.cycles * i / n), 0.0, 0.0, 1.0)
                for i in range(n + 1)]
    raise ValueError(m.type)


def crop_for_motion(keys, frame: Frame) -> float:
    """Lens factor >= 1 so that no key shows past the edge of the reference plane."""
    c = 1.0
    for _, dx, dz, fwd, zoom in keys:
        reach = (frame.distance - fwd) / frame.distance / zoom  # visible size / frame size, before cropping
        for off, size in ((dx, frame.width), (dz, frame.height)):
            room = 1.0 - 2.0 * abs(off) / size
            if room <= 0.05:
                raise ValueError("camera motion is too large for the backdrop; lower its amount")
            c = max(c, reach / room)
    return c


def setup_scene_camera(scene: SceneDoc, frame: Frame, has_backdrop: bool, resolution: int = 1280, bscene=None):
    bscene = bscene or bpy.context.scene
    data = bpy.data.cameras.new("Camera")
    data.type = "PERSP"
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = SENSOR
    data.clip_start = 0.01 * frame.distance
    data.clip_end = 50.0 * frame.distance
    cam = bpy.data.objects.new("Camera", data)
    bscene.collection.objects.link(cam)
    cam.rotation_euler = (math.pi / 2, 0.0, 0.0)
    bscene.camera = cam

    keys = motion_keys(scene.camera.motion, frame, scene.frames)
    crop = crop_for_motion(keys, frame) if (has_backdrop and scene.camera.fit_motion) else 1.0
    rest = frame.camera
    for f, dx, dz, fwd, zoom in keys:
        cam.location = (rest[0] + dx, rest[1] + fwd, rest[2] + dz)
        data.lens = scene.camera.lens * crop * zoom
        if len(keys) > 1:
            cam.keyframe_insert("location", frame=f)
            data.keyframe_insert("lens", frame=f)

    r = bscene.render
    if scene.aspect >= 1:
        r.resolution_x, r.resolution_y = resolution, max(2, round(resolution / scene.aspect))
    else:
        r.resolution_x, r.resolution_y = max(2, round(resolution * scene.aspect)), resolution
    r.resolution_x += r.resolution_x % 2
    r.resolution_y += r.resolution_y % 2
    r.resolution_percentage = 100
    return cam, crop


def build_scene(scene: SceneDoc, base_dir: str | Path = ".", engine: str = "eevee", resolution: int = 1280,
                reset: bool = True) -> dict:
    """Build everything into the current Blender scene. Returns ``{"items": {name: info}, "camera": obj}``."""
    base_dir = Path(base_dir)
    bscene = gp_builder.reset_scene() if reset else bpy.context.scene
    bscene.render.fps = scene.fps
    bscene.frame_start, bscene.frame_end = 1, max(1, scene.frames)
    frame = Frame.for_scene(scene)

    built = {}
    # Far to near, so objects at equal depth keep the listed order.
    for item in sorted(scene.items, key=lambda it: -it.depth):
        doc = load_item_doc(item, base_dir)
        built[item.name] = build_item(item, doc, frame, scene, bscene)
        log.info("scene: %s (%s) depth=%.2f", item.name, item.kind, item.depth)

    has_backdrop = any(it.kind == "layer" for it in scene.items)
    cam, crop = setup_scene_camera(scene, frame, has_backdrop, resolution, bscene)
    render.setup_render(engine, transparent=not has_backdrop, scene=bscene)
    log.info("scene: %d items, camera %s (crop %.3f), %d frames", len(built), scene.camera.motion.type, crop, scene.frames)
    return {"items": built, "camera": cam, "crop": crop, "frame": frame}
