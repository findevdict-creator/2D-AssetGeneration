"""Stage 5: build a Grease Pencil object from a CharacterDoc with ``bpy``.

Targets the Grease Pencil v3 data model (Blender 4.3+; pinned: bpy 5.3):

* data block: ``bpy.data.grease_pencils`` in 5.x (it was
  ``bpy.data.grease_pencils_v3`` in 4.3-4.5, while ``grease_pencils`` there
  still held legacy v2 data). ``_gp_datablocks()`` handles both. The v2
  layer/frame/stroke API (``frame.strokes.new()``, ``stroke.points.add()``)
  no longer exists.
* ``layer.frames.new(n).drawing`` holds strokes as curve attributes
  (``position``, ``radius``, ``opacity``, ``material_index``, ``cyclic``), which
  we write in bulk with ``foreach_set`` instead of point-by-point
* layers have ``use_lights=True`` by default, which renders black in a scene
  without lights; we switch it off for flat 2D shading
* fills: since Blender 5.1 a stroke is filled when its ``fill_id`` curve
  attribute is non-zero (strokes sharing an id are triangulated together)
  and its outline is hidden with ``hide_stroke``; the material's
  ``show_fill``/``show_stroke`` flags are ignored (deprecated). On 4.3-5.0
  the material flags are what counts, so we set both.

Pixel space (x right, y down) maps to Blender's XZ plane: the character
stands on Z=0, centred on X=0, facing -Y (the front orthographic view).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

import bpy
import numpy as np

from schema import LAYER_ORDER, CharacterDoc  # noqa: F401 (LAYER_ORDER re-exported)

log = logging.getLogger(__name__)



SIDES = (".L", ".R")
# Draw order offset for the far side's limbs (--far-side): puts them behind the torso.
FAR_SIDE_Z = -4


def split_side(name: str) -> tuple[str, str]:
    """``"upper_arm.L"`` -> ``("upper_arm", ".L")``; ``"torso"`` -> ``("torso", "")``."""
    for s in SIDES:
        if name.endswith(s):
            return name[: -len(s)], s
    return name, ""


def layer_name(part: str, kind: str) -> str:
    """``upper_arm.L`` + ``lines`` -> ``upper_arm_lines.L``: the side suffix stays last, as
    Blender's name flipping expects."""
    base, side = split_side(part)
    return f"{base}_{kind}{side}"


def layer_kind(name: str) -> str:
    """Inverse of :func:`layer_name` for the kind: ``upper_arm_caps.L`` -> ``caps``."""
    return split_side(name)[0].rsplit("_", 1)[-1].rsplit(".", 1)[-1]


def far_side_suffix(far_side: str | None) -> str:
    """CLI value (``left``/``right``, the character's own sides) -> bone suffix."""
    return {"left": ".L", "right": ".R"}.get(far_side or "none", "")


@dataclass
class Mapping:
    """Pixel -> world transform for one doc."""

    width: int
    height: int
    scale: float  # world units per pixel

    @classmethod
    def for_doc(cls, doc: CharacterDoc, height: float = 2.0) -> "Mapping":
        return cls(doc.width, doc.height, height / doc.height)

    def to_world(self, pts) -> np.ndarray:
        p = np.asarray(pts, np.float64).reshape(-1, 2)
        out = np.zeros((len(p), 3))
        out[:, 0] = (p[:, 0] - self.width / 2.0) * self.scale
        out[:, 2] = (self.height - p[:, 1]) * self.scale
        return out


def srgb_to_linear(c):
    c = np.asarray(c, np.float64)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _gp_datablocks():
    if hasattr(bpy.data, "grease_pencils_v3"):  # Blender 4.3 - 4.5
        return bpy.data.grease_pencils_v3
    return bpy.data.grease_pencils


def reset_scene() -> bpy.types.Scene:
    bpy.ops.wm.read_factory_settings(use_empty=True)
    return bpy.context.scene


class MaterialCache:
    def __init__(self, gp: bpy.types.GreasePencil, prefix: str):
        self.gp, self.prefix, self.index = gp, prefix, {}

    def get(self, rgba, fill: bool) -> int:
        key = (fill, *(round(float(v), 3) for v in rgba))
        if key in self.index:
            return self.index[key]
        kind = "fill" if fill else "line"
        n = sum(1 for k in self.index if k[0] == fill)
        mat = bpy.data.materials.new(f"{self.prefix}_{kind}_{n:03d}")
        bpy.data.materials.create_gpencil_data(mat)
        style = mat.grease_pencil
        lin = (*srgb_to_linear(rgba[:3]).tolist(), float(rgba[3]) if len(rgba) > 3 else 1.0)
        if bpy.app.version < (5, 1, 0):  # material flags only matter before 5.1
            style.show_stroke = not fill
            style.show_fill = fill
        style.fill_color = lin
        style.color = lin
        self.gp.materials.append(mat)
        self.index[key] = len(self.gp.materials) - 1
        return self.index[key]


def _ensure_attr(drawing, name: str, kind: str, domain: str):
    attr = drawing.attributes.get(name)
    if attr is None:
        attr = drawing.attributes.new(name, kind, domain)
    return attr


def write_strokes(drawing, strokes, mapping: Mapping, mats: MaterialCache, width_scale: float = 1.0):
    """Append all strokes to an empty drawing using bulk attribute writes."""
    strokes = [s for s in strokes if len(s.points) >= (3 if s.fill else 2)]
    if not strokes:
        return 0
    sizes = [len(s.points) for s in strokes]
    drawing.add_strokes(sizes)

    pos = mapping.to_world(np.concatenate([np.asarray(s.points, np.float64) for s in strokes]))
    radius = np.concatenate(
        [np.full(len(s.points), max(s.width, 0.5) * 0.5 * mapping.scale * width_scale) for s in strokes]
    )
    _ensure_attr(drawing, "position", "FLOAT_VECTOR", "POINT").data.foreach_set("vector", pos.ravel().astype(np.float32))
    _ensure_attr(drawing, "radius", "FLOAT", "POINT").data.foreach_set("value", radius.astype(np.float32))
    _ensure_attr(drawing, "opacity", "FLOAT", "POINT").data.foreach_set("value", np.ones(len(pos), np.float32))

    mat_idx = np.array([mats.get(s.color, s.fill) for s in strokes], np.int32)
    cyclic = np.array([s.closed or s.fill for s in strokes], bool)
    _ensure_attr(drawing, "material_index", "INT", "CURVE").data.foreach_set("value", mat_idx)
    _ensure_attr(drawing, "cyclic", "BOOLEAN", "CURVE").data.foreach_set("value", cyclic)
    is_fill = np.array([s.fill for s in strokes], bool)
    if is_fill.any():
        # Blender 5.1+: unique non-zero fill_id per fill stroke; hide its outline.
        fill_id = np.where(is_fill, np.arange(1, len(strokes) + 1), 0).astype(np.int32)
        _ensure_attr(drawing, "fill_id", "INT", "CURVE").data.foreach_set("value", fill_id)
        _ensure_attr(drawing, "hide_stroke", "BOOLEAN", "CURVE").data.foreach_set("value", is_fill)
    drawing.tag_positions_changed()
    return len(strokes)


def build_grease_pencil(
    doc: CharacterDoc,
    name: str = "Character",
    height: float = 2.0,
    frame: int = 1,
    width_scale: float = 1.0,
    scene: bpy.types.Scene | None = None,
    collection: bpy.types.Collection | None = None,
    far_side: str | None = None,
) -> tuple[bpy.types.Object, Mapping]:
    """Create the GP object: one layer group per part (named like its bone), layers
    ``<part>_caps``, ``<part>_fills`` then ``<part>_lines`` (lines above fills).

    ``far_side`` (``left``/``right``): that side's arm and leg are drawn behind the
    torso and the near limbs, for side and three-quarter views."""
    scene = scene or bpy.context.scene
    mapping = Mapping.for_doc(doc, height)
    gp = _gp_datablocks().new(name)
    obj = bpy.data.objects.new(name, gp)
    (collection or scene.collection).objects.link(obj)
    mats = MaterialCache(gp, name)

    far = far_side_suffix(far_side)

    def z(part):
        return part.z + (FAR_SIDE_Z if far and split_side(part.name)[1] == far else 0)

    total = 0
    # gp.layers is ordered bottom -> top, so create back-to-front.
    for part in sorted(doc.parts, key=z):
        group = gp.layer_groups.new(part.name)
        for layer_doc in part.ordered_layers():
            layer = gp.layers.new(layer_name(part.name, layer_doc.name), layer_group=group)
            layer.use_lights = False
            drawing = layer.frames.new(frame).drawing
            total += write_strokes(drawing, layer_doc.strokes, mapping, mats, width_scale)
    log.info("gp_builder: %d strokes, %d layers, %d materials", total, len(gp.layers), len(gp.materials))
    return obj, mapping
