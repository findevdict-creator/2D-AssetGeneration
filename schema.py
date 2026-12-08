"""Intermediate representation between the image analysis stages and Blender.

Everything before ``gp_builder`` produces a :class:`CharacterDoc`; everything
after consumes it. The doc is plain JSON so it can be inspected, edited by
hand, cached, or produced by a different front end entirely.

Coordinates are in *pixel space* of the preprocessed image: ``x`` grows to the
right, ``y`` grows downwards, origin at the top-left corner. Colors are sRGB
floats in ``[0, 1]`` (RGBA). Widths are in pixels.

Structure::

    CharacterDoc
      parts[]            one per body part ("head", "torso", "upper_arm.L", ...)
        layers[]         "fills" and/or "lines"
          strokes[]      polyline + color + width + fill flag
      keypoints{}        optional pose keypoints, name -> [x, y, visibility]
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1

# Layer order inside a part (bottom to top): joint caps, fills, then lines on top.
# Unknown layer names go with the lines.
LAYER_ORDER = {"caps": -1, "fills": 0, "lines": 1}

Point = list[float]  # [x, y]
Color = list[float]  # [r, g, b, a], sRGB 0..1


@dataclass
class Stroke:
    points: list[Point]
    color: Color = field(default_factory=lambda: [0.0, 0.0, 0.0, 1.0])
    width: float = 2.0  # pixels; ignored for pure fills
    fill: bool = False  # True: closed filled shape, False: line
    closed: bool = False  # cyclic polyline (always True for fills)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["points"] = [[round(float(x), 2), round(float(y), 2)] for x, y in self.points]
        d["color"] = [round(float(c), 4) for c in self.color]
        d["width"] = round(float(self.width), 3)
        return d

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Stroke":
        return cls(
            points=[[float(x), float(y)] for x, y in d["points"]],
            color=[float(c) for c in d.get("color", [0, 0, 0, 1])],
            width=float(d.get("width", 2.0)),
            fill=bool(d.get("fill", False)),
            closed=bool(d.get("closed", d.get("fill", False))),
        )


@dataclass
class Layer:
    name: str  # "fills" | "lines" (free-form; the builder keeps the order)
    strokes: list[Stroke] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "strokes": [s.to_dict() for s in self.strokes]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Layer":
        return cls(name=d["name"], strokes=[Stroke.from_dict(s) for s in d.get("strokes", [])])


@dataclass
class Part:
    name: str
    z: int = 0  # draw order, lower = further back
    layers: list[Layer] = field(default_factory=list)

    def layer(self, name: str) -> Layer:
        for layer in self.layers:
            if layer.name == name:
                return layer
        layer = Layer(name)
        self.layers.append(layer)
        return layer

    def ordered_layers(self) -> list["Layer"]:
        """Layers bottom to top (see ``LAYER_ORDER``)."""
        return sorted(self.layers, key=lambda l: LAYER_ORDER.get(l.name, 1))

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "z": self.z, "layers": [l.to_dict() for l in self.layers]}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "Part":
        return cls(
            name=d["name"],
            z=int(d.get("z", 0)),
            layers=[Layer.from_dict(l) for l in d.get("layers", [])],
        )


@dataclass
class CharacterDoc:
    width: int
    height: int
    parts: list[Part] = field(default_factory=list)
    keypoints: dict[str, list[float]] = field(default_factory=dict)
    source: str = ""
    meta: dict[str, Any] = field(default_factory=dict)
    version: int = SCHEMA_VERSION

    def part(self, name: str, z: int = 0) -> Part:
        for p in self.parts:
            if p.name == name:
                return p
        p = Part(name=name, z=z)
        self.parts.append(p)
        return p

    def sorted_parts(self) -> list[Part]:
        return sorted(self.parts, key=lambda p: p.z)

    def stats(self) -> dict[str, int]:
        strokes = [s for p in self.parts for l in p.layers for s in l.strokes]
        return {
            "parts": len(self.parts),
            "strokes": len(strokes),
            "fills": sum(1 for s in strokes if s.fill),
            "lines": sum(1 for s in strokes if not s.fill),
            "points": sum(len(s.points) for s in strokes),
        }

    def to_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "source": self.source,
            "width": self.width,
            "height": self.height,
            "keypoints": {k: [round(float(v), 3) for v in vals] for k, vals in self.keypoints.items()},
            "meta": self.meta,
            "parts": [p.to_dict() for p in self.parts],
        }

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "CharacterDoc":
        version = int(d.get("version", SCHEMA_VERSION))
        if version > SCHEMA_VERSION:
            raise ValueError(f"Doc schema v{version} is newer than supported v{SCHEMA_VERSION}")
        return cls(
            width=int(d["width"]),
            height=int(d["height"]),
            parts=[Part.from_dict(p) for p in d.get("parts", [])],
            keypoints={k: [float(x) for x in v] for k, v in d.get("keypoints", {}).items()},
            source=d.get("source", ""),
            meta=d.get("meta", {}),
            version=version,
        )

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), separators=(",", ":")))

    @classmethod
    def load(cls, path: str | Path) -> "CharacterDoc":
        return cls.from_dict(json.loads(Path(path).read_text()))
