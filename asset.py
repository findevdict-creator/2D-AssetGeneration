"""Package the built character as one self-contained, animator-ready asset (bpy).

* One collection named after the character holds the GP object, the rig, its hidden
  bone-shape widgets and an optional hidden reference image, so the character can be
  linked or appended into a shot as a unit.
* The collection is marked as an Asset Library asset, with a thumbnail rasterised from
  the CharacterDoc (no GPU needed) and a description, so it can be dragged in from the
  Asset Browser. Its instance offset is the feet (world origin).
* Metric units with 1 unit = 1 m, unit object scale everywhere, all external data packed.
"""

from __future__ import annotations

import logging
import tempfile
from contextlib import contextmanager
from pathlib import Path

import bpy
import cv2
import numpy as np

from gp_builder import Mapping
from schema import CharacterDoc

log = logging.getLogger(__name__)

THUMB = 256


def new_collection(name: str, scene=None) -> bpy.types.Collection:
    scene = scene or bpy.context.scene
    coll = bpy.data.collections.new(name)
    scene.collection.children.link(coll)
    return coll


def setup_units(scene=None) -> None:
    us = (scene or bpy.context.scene).unit_settings
    us.system = "METRIC"
    us.scale_length = 1.0
    us.length_unit = "METERS"


def thumbnail(doc: CharacterDoc, size: int = THUMB) -> np.ndarray:
    """size x size RGBA float image (rows top to bottom) of the doc on a transparent background."""
    from preview import render_preview

    scale = 0.9 * size / max(doc.width, doc.height)
    white = render_preview(doc, scale=scale, background=(255, 255, 255)).astype(np.float32) / 255
    black = render_preview(doc, scale=scale, background=(0, 0, 0)).astype(np.float32) / 255
    alpha = np.clip(1.0 - (white - black).mean(axis=2), 0.0, 1.0)
    rgb = np.where(alpha[..., None] > 1e-3, black / np.maximum(alpha[..., None], 1e-3), 0.0)[..., ::-1]
    out = np.zeros((size, size, 4), np.float32)
    h, w = alpha.shape
    y0, x0 = size - h - (size - h) // 2, (size - w) // 2
    out[y0:y0 + h, x0:x0 + w, :3] = np.clip(rgb, 0, 1)
    out[y0:y0 + h, x0:x0 + w, 3] = alpha
    return out


def set_preview(id_block, rgba: np.ndarray) -> None:
    prev = id_block.preview_ensure()
    h, w = rgba.shape[:2]
    prev.image_size = (w, h)
    prev.image_pixels_float.foreach_set(np.ascontiguousarray(rgba[::-1]).ravel())  # Blender rows go bottom-up


def source_image(doc: CharacterDoc) -> np.ndarray | None:
    """The source image in the doc's pixel space (resized and cropped as stage 1 did), BGRA."""
    src = Path(doc.source) if doc.source else None
    if src is None or not src.is_file():
        return None
    img = cv2.imread(str(src), cv2.IMREAD_UNCHANGED)
    if img is None:
        return None
    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGRA)
    elif img.shape[2] == 3:
        img = cv2.cvtColor(img, cv2.COLOR_BGR2BGRA)
    scale = float(doc.meta.get("scale", 1.0))
    if scale < 1.0:
        h, w = img.shape[:2]
        img = cv2.resize(img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA)
    x0, y0 = (int(v) for v in doc.meta.get("crop_offset", (0, 0)))
    img = img[y0:y0 + doc.height, x0:x0 + doc.width]
    if img.shape[:2] != (doc.height, doc.width):
        log.warning("reference: source image does not match the doc (%s vs %dx%d); skipped",
                    img.shape[:2], doc.width, doc.height)
        return None
    return img


def add_reference(doc: CharacterDoc, mapping: Mapping, name: str, collection, parent=None):
    """Hidden, unselectable image empty with the (packed) source image behind the character."""
    img = source_image(doc)
    if img is None:
        log.info("reference: no source image found; skipped")
        return None
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"{name}_reference.png"
        cv2.imwrite(str(path), img)
        image = bpy.data.images.load(str(path))
        image.pack()
    image.name = f"{name}_reference"
    image.filepath_raw = f"//{name}_reference.png"  # where "Unpack" puts it
    ref = bpy.data.objects.new(f"{name}_reference", None)
    ref.empty_display_type = "IMAGE"
    ref.data = image
    ref.empty_display_size = max(doc.width, doc.height) * mapping.scale
    ref.empty_image_offset = (-0.5, 0.0)  # bottom centre on the origin, like the drawing
    ref.empty_image_depth = "BACK"
    ref.color[3] = 0.5
    ref.use_empty_image_alpha = True
    ref.rotation_euler = (np.pi / 2, 0.0, 0.0)  # stand in the XZ picture plane, facing -Y
    ref.location = (0.0, 0.01, 0.0)
    collection.objects.link(ref)
    if parent is not None:
        ref.parent = parent
    ref.hide_viewport = ref.hide_render = ref.hide_select = True
    return ref


def finalize(coll: bpy.types.Collection, doc: CharacterDoc, mapping: Mapping, gp_obj, arm=None,
             reference: bool = True, mark_asset: bool = True) -> None:
    """Reference image, asset metadata + thumbnail, units, packing. Call once everything is built."""
    setup_units()
    if reference:
        add_reference(doc, mapping, coll.name, coll, parent=arm or gp_obj)
    coll.instance_offset = (0.0, 0.0, 0.0)  # the feet
    for obj in coll.all_objects:
        if tuple(obj.scale) != (1.0, 1.0, 1.0):
            log.warning("asset: %s has scale %s", obj.name, tuple(obj.scale))
    if mark_asset:
        coll.asset_mark()
        ad = coll.asset_data
        ad.description = (f"2D Grease Pencil character{' with IK/FK rig' if arm else ''}, "
                          f"{mapping.height * mapping.scale:.2f} m tall, origin at the feet")
        for tag in ("character", "grease pencil", "2D") + (("rigged",) if arm else ()):
            ad.tags.new(tag, skip_if_exists=True)
        set_preview(coll, thumbnail(doc))
    pack_external()


def pack_external() -> int:
    """Pack every external file (images, fonts, sounds) into the .blend."""
    n = 0
    for coll in (bpy.data.images, bpy.data.fonts, bpy.data.sounds):
        for block in coll:
            if block.packed_file is None and block.filepath and not block.library \
                    and getattr(block, "source", "FILE") == "FILE":
                block.pack()
                n += 1
    return n


@contextmanager
def rest_pose(arm):
    """Save the rig unanimated in its rest pose; the demo action stays in the file (fake user)."""
    ad = arm.animation_data if arm is not None else None
    if ad is None or ad.action is None:
        yield
        return
    import rig

    action, slot = ad.action, getattr(ad, "action_slot", None)
    pose = {pb.name: (pb.location.copy(), pb.rotation_euler.copy(), pb.rotation_quaternion.copy(), pb.scale.copy())
            for pb in arm.pose.bones}
    ad.action = None
    rig.clear_pose(arm)
    try:
        yield
    finally:
        ad.action = action
        if slot is not None and getattr(ad, "action_slot", None) is None:
            ad.action_slot = slot
        for name, (loc, rot, quat, scale) in pose.items():
            pb = arm.pose.bones[name]
            pb.location, pb.rotation_euler, pb.rotation_quaternion, pb.scale = loc, rot, quat, scale
