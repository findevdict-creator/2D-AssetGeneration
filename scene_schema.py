"""Scene description: several assets placed in one 2D shot. No Blender imports.

A :class:`SceneDoc` is plain JSON, like :class:`schema.CharacterDoc`, and it
only *references* assets. Each item points at a CharacterDoc JSON (``doc``) or
at an image that the character pipeline turns into one (``image``).

Coordinates
-----------
The shot is described by a reference *frame* (``frame: [width, height]`` in
pixels, which only sets the aspect ratio) that maps onto a vertical plane in
Blender of height ``world_height`` units, sitting on Z=0 and centred on X=0.
The camera looks at that plane from the front (-Y), so with the camera at rest
the frame is exactly what the render shows.

Items are placed in frame coordinates:

* ``anchor``: ``[u, v]`` in 0..1 of the frame (``u`` to the right, ``v`` down)
  where the bottom-centre of the asset goes (a character's feet);
* ``height``: the asset's height as a fraction of the frame height, measured
  as it appears on screen, so moving an item deeper does not shrink it;
* ``depth``: distance behind the reference plane in world units (negative is
  in front). Deeper items are scaled up so they still project to the same size
  and place; when the camera moves, they shift less, which is the parallax.

``kind: "layer"`` items are full-frame backdrops from :mod:`layering`; their doc
already uses frame pixel coordinates, so only ``depth`` applies to them.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCENE_VERSION = 1

ITEM_KINDS = ("layer", "character", "prop")
CAMERA_MOTIONS = ("static", "pan", "dolly", "zoom", "sway")
DIRECTIONS = ("left", "right", "up", "down", "in", "out")


@dataclass
class Keyframe:
    """A point on an item's path: at ``frame`` its anchor is ``anchor``."""

    frame: int
    anchor: list[float]

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Keyframe":
        return cls(frame=int(d["frame"]), anchor=[float(v) for v in d["anchor"]])


@dataclass
class SceneItem:
    name: str
    kind: str = "character"  # layer | character | prop
    doc: str | None = None  # CharacterDoc JSON, relative to the scene file
    image: str | None = None  # or an image run through the character pipeline
    pipeline: dict[str, Any] = field(default_factory=dict)  # pipeline.Options overrides for ``image``
    anchor: list[float] = field(default_factory=lambda: [0.5, 1.0])
    height: float = 0.5  # fraction of the frame height (on screen)
    depth: float = 0.0  # world units behind the reference plane
    flip: bool = False  # mirror horizontally (face the other way)
    rig: bool | None = None  # None: rig characters that have an animation
    animation: str = "none"  # see animations.ANIMATIONS
    animation_params: dict[str, Any] = field(default_factory=dict)
    path: list[Keyframe] = field(default_factory=list)  # optional movement across the frame

    def __post_init__(self):
        if self.kind not in ITEM_KINDS:
            raise ValueError(f"item {self.name!r}: kind must be one of {ITEM_KINDS}")
        if self.doc is None and self.image is None:
            raise ValueError(f"item {self.name!r}: give 'doc' or 'image'")

    @property
    def wants_rig(self) -> bool:
        if self.rig is not None:
            return self.rig
        return self.kind == "character" and self.animation not in ("", "none")

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["path"] = [asdict(k) for k in self.path]
        return {k: v for k, v in d.items() if v not in (None, {}, [])}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneItem":
        known = {f for f in cls.__dataclass_fields__}
        unknown = set(d) - known
        if unknown:
            raise ValueError(f"item {d.get('name')!r}: unknown keys {sorted(unknown)}")
        d = dict(d)
        d["path"] = [Keyframe.from_dict(k) for k in d.get("path", [])]
        return cls(**d)


@dataclass
class CameraMotion:
    type: str = "static"  # static | pan | dolly | zoom | sway
    direction: str = "right"  # pan: left/right/up/down; dolly, zoom: in/out
    amount: float = 0.15  # pan/sway: fraction of the frame; dolly: fraction of the camera distance; zoom: lens factor - 1
    cycles: float = 1.0  # sway only

    def __post_init__(self):
        if self.type not in CAMERA_MOTIONS:
            raise ValueError(f"camera motion must be one of {CAMERA_MOTIONS}")
        if self.direction not in DIRECTIONS:
            raise ValueError(f"camera direction must be one of {DIRECTIONS}")


@dataclass
class Camera:
    lens: float = 50.0  # mm on a 36 mm sensor; sets the camera distance (and so the parallax strength)
    motion: CameraMotion = field(default_factory=CameraMotion)
    fit_motion: bool = True  # crop in so the motion never shows past the edge of a full-frame backdrop

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Camera":
        d = dict(d)
        d["motion"] = CameraMotion(**d.get("motion", {}))
        return cls(**d)


@dataclass
class SceneDoc:
    frame: list[int] = field(default_factory=lambda: [1920, 1080])
    items: list[SceneItem] = field(default_factory=list)
    world_height: float = 10.0
    camera: Camera = field(default_factory=Camera)
    fps: int = 24
    frames: int = 96
    name: str = "Scene"
    meta: dict[str, Any] = field(default_factory=dict)
    version: int = SCENE_VERSION

    @property
    def aspect(self) -> float:
        return self.frame[0] / self.frame[1]

    @property
    def world_width(self) -> float:
        return self.world_height * self.aspect

    def item(self, name: str) -> SceneItem:
        for it in self.items:
            if it.name == name:
                return it
        raise KeyError(name)

    def to_dict(self) -> dict[str, Any]:
        cam = asdict(self.camera)
        return {
            "version": self.version,
            "name": self.name,
            "frame": list(self.frame),
            "world_height": self.world_height,
            "fps": self.fps,
            "frames": self.frames,
            "camera": cam,
            "meta": self.meta,
            "items": [it.to_dict() for it in self.items],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "SceneDoc":
        version = int(d.get("version", SCENE_VERSION))
        if version > SCENE_VERSION:
            raise ValueError(f"Scene schema v{version} is newer than supported v{SCENE_VERSION}")
        names = [it["name"] for it in d.get("items", [])]
        if len(names) != len(set(names)):
            raise ValueError("item names must be unique")
        return cls(
            frame=[int(v) for v in d.get("frame", [1920, 1080])],
            items=[SceneItem.from_dict(it) for it in d.get("items", [])],
            world_height=float(d.get("world_height", 10.0)),
            camera=Camera.from_dict(d.get("camera", {})),
            fps=int(d.get("fps", 24)),
            frames=int(d.get("frames", 96)),
            name=d.get("name", "Scene"),
            meta=d.get("meta", {}),
            version=version,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "SceneDoc":
        return cls.from_dict(json.loads(Path(path).read_text()))


def parse_item_spec(spec: str, kind: str = "character") -> SceneItem:
    """CLI shorthand: ``path[,key=value,...]``, e.g. ``hero.json,x=0.3,y=0.95,h=0.4,depth=2,anim=walk``.

    ``path`` ending in ``.json`` is a CharacterDoc, anything else an image.
    Keys: ``name x y h depth flip anim rig kind`` and ``to=U:V`` (walk to that anchor over the shot).
    """
    head, *pairs = spec.split(",")
    kv = dict(p.split("=", 1) for p in pairs if p)
    src = {"doc": head} if head.lower().endswith(".json") else {"image": head}
    item = SceneItem(
        name=kv.get("name", Path(head).stem),
        kind=kv.get("kind", kind),
        anchor=[float(kv.get("x", 0.5)), float(kv.get("y", 0.95))],
        height=float(kv.get("h", 0.45)),
        depth=float(kv.get("depth", 0.0)),
        flip=kv.get("flip", "0").lower() in ("1", "true", "yes"),
        animation=kv.get("anim", "none"),
        rig={"1": True, "true": True, "0": False, "false": False}.get(kv.get("rig", "").lower()),
        **src,
    )
    if "to" in kv:
        u, v = (float(t) for t in kv["to"].split(":"))
        item.path = [Keyframe(1, list(item.anchor)), Keyframe(-1, [u, v])]  # -1: last frame of the shot
    return item
