"""Registry of the selectable models for each pipeline stage.

This is the single source of truth for model choices: ``main.py`` builds its
``--bg-model`` / ``--pose-model`` / ``--parts-model`` / ``--line-method``
choices from it, and a web backend can read the same list (with labels,
descriptions and whether each one can run in this install) without hardcoding
names::

    python main.py --list-models            # JSON on stdout
    python -c "import models, json; print(json.dumps(models.catalog()))"

No heavy imports here: availability is checked with ``importlib.util.find_spec``.
"""

from __future__ import annotations

import importlib.util
from dataclasses import asdict, dataclass, field


@dataclass(frozen=True)
class Choice:
    id: str
    label: str
    description: str
    requires: tuple[str, ...] = ()  # python modules that must be importable
    download_mb: int = 0  # weights fetched on first use (approximate)
    source: str = ""  # where the weights come from
    learned: bool = True  # False for purely classical methods
    vram_gb: float = 0.0  # approximate peak GPU memory; 0 = runs on the CPU
    license: str = ""  # licence of the weights, when it matters for commercial use


@dataclass(frozen=True)
class Stage:
    id: str
    flag: str  # CLI option that selects it
    label: str
    default: str
    choices: tuple[Choice, ...] = field(default_factory=tuple)


_REMBG = "GitHub releases of danielgatis/rembg"

STAGES: dict[str, Stage] = {
    s.id: s
    for s in [
        Stage(
            "background",
            "--bg-model",
            "Background removal model",
            "isnet-anime",
            (
                Choice("isnet-anime", "IS-Net anime", "Trained on anime/cartoon art. Clean edges, fast. Best for drawn characters.",
                       ("rembg", "onnxruntime"), 176, _REMBG),
                Choice("birefnet-general", "BiRefNet general", "Sharpest edges and fine hair, any image type. Slow on CPU (~25 s).",
                       ("rembg", "onnxruntime"), 973, _REMBG),
                Choice("birefnet-general-lite", "BiRefNet general lite", "Smaller BiRefNet; still slow on CPU (~15 s).",
                       ("rembg", "onnxruntime"), 224, _REMBG),
                Choice("birefnet-portrait", "BiRefNet portrait", "BiRefNet tuned for photos of people.",
                       ("rembg", "onnxruntime"), 973, _REMBG),
                Choice("isnet-general-use", "IS-Net general", "General purpose IS-Net, fast.",
                       ("rembg", "onnxruntime"), 179, _REMBG),
                Choice("u2net", "U²-Net", "The original default. Often leaves a light halo on drawings.",
                       ("rembg", "onnxruntime"), 176, _REMBG),
                Choice("u2net_human_seg", "U²-Net human", "U²-Net trained on people in photos.",
                       ("rembg", "onnxruntime"), 176, _REMBG),
            ),
        ),
        Stage(
            "pose",
            "--pose-model",
            "Pose model",
            "auto",
            (
                Choice("auto", "Auto", "MediaPipe full; if it finds no pose, RTMW (if installed).",
                       ("mediapipe",), 9, "MediaPipe, then OpenMMLab"),
                Choice("mediapipe-full", "MediaPipe full", "Photo-trained, 33 keypoints. Works on many clean cartoons.",
                       ("mediapipe",), 9, "storage.googleapis.com (MediaPipe)"),
                Choice("mediapipe-heavy", "MediaPipe heavy", "Larger MediaPipe model, a bit more robust.",
                       ("mediapipe",), 30, "storage.googleapis.com (MediaPipe)"),
                Choice("mediapipe-lite", "MediaPipe lite", "Smallest MediaPipe model.",
                       ("mediapipe",), 6, "storage.googleapis.com (MediaPipe)"),
                Choice("rtmw", "RTMW whole body", "RTMW-x (DWPose successor), trained on 14 datasets including "
                       "Human-Art (cartoons, paintings). 133 keypoints incl. hands and feet. Best for stylised art.",
                       ("rtmlib", "onnxruntime"), 220, "download.openmmlab.com (mirror: huggingface.co/Tau-J/RTMPose)"),
                Choice("rtmpose", "RTMPose body", "RTMPose-m, 17 body keypoints, fast.",
                       ("rtmlib", "onnxruntime"), 50, "download.openmmlab.com (mirror: huggingface.co/Tau-J/RTMPose)"),
                Choice("none", "None", "No pose: one 'body' part and a one-bone rig.", (), 0, "", False),
            ),
        ),
        Stage(
            "parts",
            "--parts-model",
            "Body part segmentation",
            "cloth",
            (
                Choice("geometric", "Nearest bone", "Each pixel goes to the nearest bone. No model, always works.",
                       (), 0, "", False),
                Choice("cloth", "Clothing parsing", "U²-Net cloth segmentation (upper / lower garment) keeps the "
                       "top-to-trousers boundary on the real hem, then nearest bone within each garment. Falls back "
                       "to nearest bone if the model can't load.", ("rembg", "onnxruntime"), 176, _REMBG),
                Choice("sam", "SAM (experimental)", "Segment Anything (ViT-B, quantised) prompted with each bone's "
                       "keypoints, blended with the bone distance. Snaps borders to drawn edges, but on one-piece "
                       "outfits the borders can wander. ~10 s on CPU.", ("rembg", "onnxruntime"), 118, _REMBG),
            ),
        ),
        Stage(
            "lines",
            "--line-method",
            "Line extraction",
            "xdog",
            (
                Choice("xdog", "XDoG ink", "Extended difference of Gaussians: one clean centre line per ink stroke, "
                       "keeps line widths. Best default for cartoons.", (), 0, "", False),
                Choice("dark", "Dark ink threshold", "Adaptive threshold of dark pixels, for black-ink line art.",
                       (), 0, "", False),
                Choice("canny", "Canny edges", "Edges of every colour change; works on photos.", (), 0, "", False),
                Choice("informative", "Informative Drawings", "Learned line-art model (Chan et al. 2022, 'anime style'). "
                       "Redraws the image as clean line art before tracing.", ("onnxruntime",), 17,
                       "huggingface.co/rocca/informative-drawings-line-art-onnx"),
            ),
        ),
        Stage(
            "fills",
            "--vectorizer",
            "Fill vectorizer",
            "builtin",
            (
                Choice("builtin", "k-means regions", "Colour quantisation in Lab, one polygon per region.", (), 0, "", False),
                Choice("vtracer", "vtracer", "vtracer stacked polygons; more colours and smoother gradients.",
                       ("vtracer",), 0, "", False),
            ),
        ),
        Stage(
            "skinning",
            "--skinning",
            "Rig skinning",
            "smooth",
            (
                Choice("smooth", "Smooth joints", "Points near a joint are blended between the two bones, so bends "
                       "stretch instead of tearing.", (), 0, "", False),
                Choice("rigid", "Rigid cut-out", "Every part follows exactly one bone (classic cut-out look).", (), 0, "", False),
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


def available(c: Choice) -> bool:
    return all(importlib.util.find_spec(m) is not None for m in c.requires)


def catalog() -> dict:
    """JSON-friendly description of every stage and its choices."""
    out = {}
    for s in STAGES.values():
        out[s.id] = {
            "flag": s.flag,
            "label": s.label,
            "default": s.default,
            "choices": [{**asdict(c), "requires": list(c.requires), "available": available(c)} for c in s.choices],
        }
    return out
