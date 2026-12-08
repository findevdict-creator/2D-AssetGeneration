"""Selectable models for the image -> 3D character pipeline, per stage.

Same shape as the 2D registry (``models.py``): ``main3d.py`` builds its choices from it and
the web UI reads ``catalog()`` for labels, descriptions, VRAM, licence and availability.

VRAM figures are approximate peaks for one model at a time with the defaults below, from
each project's README (and our own budget: fp16 weights, one model loaded at a time). They
are what decides whether a model is offered for an 8 GB card at all; SAM 3D Objects (32 GB),
TRELLIS / TRELLIS.2 (16-24 GB) and Hunyuan3D-Paint (16 GB with the shape model) are left out.

Availability is a cheap check (``importlib.util.find_spec`` / an environment variable that
points at a cloned repo), so listing the models never imports torch.
"""

from __future__ import annotations

import importlib.util
import os
from dataclasses import asdict
from pathlib import Path

from models import Choice, Stage

_HY = "huggingface.co/tencent/Hunyuan3D-2mini (+ VAE from tencent/Hunyuan3D-2)"
_HY_LIC = "Tencent Hunyuan 3D 2.0 Community (excludes EU, UK, South Korea)"
_SAM_LIC = "SAM License (commercial use allowed; gated download)"

STAGES: dict[str, Stage] = {
    s.id: s
    for s in [
        Stage(
            "mesh",
            "--mesh-model",
            "3D mesh model",
            "hunyuan3d-mini-turbo",
            (
                Choice("hunyuan3d-mini-turbo", "Hunyuan3D-2mini turbo",
                       "0.6B shape model, step-distilled (5 steps) with FlashVDM decoding. Best quality per GB "
                       "and the fastest: about 10-20 s on an RTX 3060 Ti.",
                       ("torch", "hy3dgen"), 4400, _HY, vram_gb=6.0, license=_HY_LIC),
                Choice("hunyuan3d-mini", "Hunyuan3D-2mini",
                       "Same 0.6B model, full 30 steps: a little more detail, about 3x slower.",
                       ("torch", "hy3dgen"), 4400, _HY, vram_gb=6.0, license=_HY_LIC),
                Choice("hunyuan3d-mv-turbo", "Hunyuan3D-2mv turbo (front + side/back)",
                       "1.1B multi-view shape model: uses the --side / --back images as well as the front "
                       "(turnaround sheets). Needs at least one extra view.",
                       ("torch", "hy3dgen"), 5000, "huggingface.co/tencent/Hunyuan3D-2mv", vram_gb=7.5,
                       license=_HY_LIC),
                Choice("partcrafter", "PartCrafter (separate parts)",
                       "Generates the character as separate part meshes (hair, head, clothes, shoes...) in one "
                       "pass. Geometry only (we project the colours). Trained on 3D renders: clean, toy-like "
                       "drawings work best. Needs PARTCRAFTER_ROOT pointing at a clone of wgsxm/PartCrafter.",
                       ("torch", "env:PARTCRAFTER_ROOT"), 4000, "huggingface.co/wgsxm/PartCrafter", vram_gb=8.0,
                       license="MIT"),
                Choice("triposr", "TripoSR",
                       "Fast feed-forward reconstruction (under 1 s on GPU). Rougher, smoother shapes. "
                       "Needs TRIPOSR_ROOT pointing at a clone of VAST-AI-Research/TripoSR.",
                       ("torch", "env:TRIPOSR_ROOT"), 1700, "huggingface.co/stabilityai/TripoSR", vram_gb=6.0,
                       license="MIT"),
                Choice("sam3d-body", "SAM 3D Body (human body mesh)",
                       "Meta's fitted human body (MHR) in the pose of the picture: correct anatomy and joints "
                       "for realistic people, but no clothes or hair volume. Needs SAM3D_BODY_ROOT and access "
                       "to the gated weights (HF_TOKEN).",
                       ("torch", "env:SAM3D_BODY_ROOT"), 3500, "huggingface.co/facebook/sam-3d-body-dinov3",
                       vram_gb=5.0, license=_SAM_LIC),
                Choice("inflate", "Silhouette inflation (no GPU)",
                       "No model: inflates the cut-out silhouette into a rounded relief, like a balloon. Runs "
                       "anywhere in a second; good for testing the rig and export, or for flat stylised props.",
                       (), 0, "", False),
            ),
        ),
        Stage(
            "skeleton",
            "--skeleton-model",
            "Skeleton (joints)",
            "auto",
            (
                Choice("auto", "Auto",
                       "SAM 3D Body if it is installed and a GPU is present, else RTMW, else MediaPipe, else "
                       "a template fitted to the silhouette.", (), 0, "", False),
                Choice("sam3d-body", "SAM 3D Body",
                       "3D joints (70 keypoints incl. hands and feet) from Meta's SAM 3D Body, prompted with our "
                       "own mask and box so its photo-trained person detector is not needed.",
                       ("torch", "env:SAM3D_BODY_ROOT"), 3500, "huggingface.co/facebook/sam-3d-body-dinov3",
                       vram_gb=5.0, license=_SAM_LIC),
                Choice("rtmw", "RTMW whole body (2D)",
                       "2D keypoints trained on art (Human-Art); depth comes from the mesh. CPU.",
                       ("rtmlib", "onnxruntime"), 220, "download.openmmlab.com"),
                Choice("mediapipe-full", "MediaPipe (2D)", "Photo-trained 2D keypoints; depth from the mesh. CPU.",
                       ("mediapipe",), 9, "storage.googleapis.com (MediaPipe)"),
                Choice("template", "Template", "No model: a standard humanoid skeleton fitted to the silhouette "
                       "(assumes an upright A- or T-pose).", (), 0, "", False),
            ),
        ),
        Stage(
            "skinning",
            "--skinning",
            "Skin weights",
            "heat",
            (
                Choice("heat", "Bone heat (Blender automatic weights)",
                       "Blender's 'With Automatic Weights'. Smooth, follows the surface; any vertex it can't "
                       "reach gets distance weights.", (), 0, "", False),
                Choice("distance", "Distance to bones",
                       "Inverse-distance blend of the nearest bones. Instant and never fails, a bit blobbier at "
                       "the armpits and crotch.", (), 0, "", False),
            ),
        ),
        Stage(
            "texture",
            "--texture",
            "Colours",
            "project",
            (
                Choice("project", "Project the picture(s)",
                       "Front image projected onto the surface it can see (plus side/back images when given); "
                       "hidden areas are filled from the nearest coloured surface.", (), 0, "", False),
                Choice("none", "None (grey clay)", "No colours, for sculpting or retopology.", (), 0, "", False),
            ),
        ),
    ]
}


def choice_ids(stage: str) -> list[str]:
    return [c.id for c in STAGES[stage].choices]


def default(stage: str) -> str:
    return STAGES[stage].default


def get(stage: str, choice: str) -> Choice:
    for c in STAGES[stage].choices:
        if c.id == choice:
            return c
    raise ValueError(f"unknown {stage} model {choice!r}; choose from {choice_ids(stage)}")


def _have(req: str) -> bool:
    if req.startswith("env:"):
        root = os.environ.get(req[4:], "")
        return bool(root) and Path(root).is_dir()
    return importlib.util.find_spec(req) is not None


def available(c: Choice) -> bool:
    return all(_have(r) for r in c.requires)


def missing(c: Choice) -> list[str]:
    return [r for r in c.requires if not _have(r)]


def catalog() -> dict:
    out = {}
    for s in STAGES.values():
        out[s.id] = {
            "flag": s.flag,
            "label": s.label,
            "default": s.default,
            "choices": [{**asdict(c), "requires": list(c.requires), "available": available(c)} for c in s.choices],
        }
    return out
