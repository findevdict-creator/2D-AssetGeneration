"""Intermediate format between the model stages (no bpy) and the Blender build.

``character3d.json`` holds the skeleton, the bone list and metadata; each mesh part is an
``.npz`` next to it (vertices in metres in our frame, faces, RGBA vertex colours). Like the 2D
pipeline's JSON, it can be edited (move a joint, rename a part) and rebuilt with
``main3d.py --from-json``, and the model stages can run on another machine than Blender.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .skeleton import Bone

VERSION = 1


@dataclass
class Part3D:
    name: str
    verts: np.ndarray
    faces: np.ndarray
    colors: np.ndarray | None = None  # (N,4) uint8


@dataclass
class Character3D:
    source: str
    height: float
    parts: list[Part3D]
    joints: dict[str, list[float]]
    bones: list[Bone]
    meta: dict = field(default_factory=dict)
    front_rgba: np.ndarray | None = None  # the cut-out front picture (asset thumbnail), RGBA

    def stats(self) -> dict:
        return {"parts": len(self.parts), "vertices": int(sum(len(p.verts) for p in self.parts)),
                "faces": int(sum(len(p.faces) for p in self.parts)), "bones": len(self.bones)}

    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        stem = path.with_suffix("")
        files = []
        for i, p in enumerate(self.parts):
            f = Path(f"{stem.name}_{i:02d}_{p.name}.npz")
            arrays = {"verts": p.verts.astype(np.float32), "faces": p.faces.astype(np.int32)}
            if p.colors is not None:
                arrays["colors"] = p.colors.astype(np.uint8)
            np.savez_compressed(path.parent / f, **arrays)
            files.append({"name": p.name, "file": str(f)})
        front = None
        if self.front_rgba is not None:
            import cv2

            front = f"{stem.name}_front.png"
            cv2.imwrite(str(path.parent / front), cv2.cvtColor(self.front_rgba, cv2.COLOR_RGBA2BGRA))
        data = {
            "version": VERSION,
            "front": front,
            "source": self.source,
            "height": self.height,
            "parts": files,
            "joints": {k: [round(float(c), 5) for c in v] for k, v in self.joints.items()},
            "bones": [b.to_dict() for b in self.bones],
            "meta": self.meta,
        }
        path.write_text(json.dumps(data, indent=1))
        return path

    @classmethod
    def load(cls, path: str | Path) -> "Character3D":
        path = Path(path)
        d = json.loads(path.read_text())
        parts = []
        for p in d["parts"]:
            z = np.load(path.parent / p["file"])
            parts.append(Part3D(p["name"], z["verts"].astype(np.float64), z["faces"].astype(np.int64),
                                z["colors"] if "colors" in z.files else None))
        front = None
        if d.get("front") and (path.parent / d["front"]).is_file():
            import cv2

            front = cv2.cvtColor(cv2.imread(str(path.parent / d["front"]), cv2.IMREAD_UNCHANGED), cv2.COLOR_BGRA2RGBA)
        return cls(d.get("source", ""), float(d["height"]), parts, d["joints"],
                   [Bone.from_dict(b) for b in d["bones"]], d.get("meta", {}), front)

    def export_glb(self, path: str | Path) -> Path | None:
        """Unrigged, vertex-coloured GLB of the parts (trimesh), for a quick look in any viewer."""
        try:
            import trimesh
        except ImportError:
            return None
        scene = trimesh.Scene()
        to_gltf = np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]], float)  # Z up -> Y up, facing +Z
        for p in self.parts:
            m = trimesh.Trimesh(p.verts @ to_gltf.T, p.faces, vertex_colors=p.colors, process=False)
            scene.add_geometry(m, node_name=p.name)
        scene.export(str(path))
        return Path(path)
