"""Monocular depth for scene layering. No Blender imports.

Every estimator returns *nearness* in ``[0, 1]`` (1 = closest to the camera),
an HxW float32 map the same size as the input. Models are chosen by id, so the
CLI and the web frontend can offer the same list (:func:`list_models`).

Backends
--------
* ``gradient``: no model. A ground-plane prior (the bottom of a picture is
  usually nearer than the top), good enough for simple landscapes and for tests.
* ``depth-anything-v2-*``: Depth Anything V2 exported to ONNX by
  ``onnx-community`` on Hugging Face, run with ``onnxruntime`` (already a
  dependency through rembg), so no PyTorch is needed. Weights download once into
  ``$GP_PIPELINE_MODELS`` (default ``~/.cache/gp_pipeline``).
* ``hf:<model id>``: any Hugging Face ``depth-estimation`` model through the
  ``transformers`` pipeline (needs ``torch`` + ``transformers``), e.g.
  ``hf:depth-anything/Depth-Anything-V2-Large-hf`` or ``hf:apple/DepthPro-hf``.
"""

from __future__ import annotations

import importlib.util
import logging
import os
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

MODEL_DIR = Path(os.environ.get("GP_PIPELINE_MODELS", Path.home() / ".cache" / "gp_pipeline"))
HF_URL = "https://huggingface.co/{repo}/resolve/main/{file}"
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


@dataclass(frozen=True)
class DepthModel:
    id: str
    label: str
    backend: str  # heuristic | onnx | transformers
    repo: str = ""
    file: str = ""
    size_mb: int = 0
    license: str = ""
    note: str = ""

    def available(self) -> bool:
        if self.backend == "onnx":
            return importlib.util.find_spec("onnxruntime") is not None
        if self.backend == "transformers":
            return all(importlib.util.find_spec(m) is not None for m in ("torch", "transformers"))
        return True


MODELS: dict[str, DepthModel] = {
    m.id: m
    for m in [
        DepthModel("gradient", "Ground-plane prior (no model)", "heuristic",
                   note="Bottom of the picture is near, top is far. Instant, no download."),
        DepthModel("depth-anything-v2-small", "Depth Anything V2 Small", "onnx",
                   "onnx-community/depth-anything-v2-small", "onnx/model.onnx", 99, "Apache-2.0",
                   "Fast on CPU. Recommended default."),
        DepthModel("depth-anything-v2-base", "Depth Anything V2 Base", "onnx",
                   "onnx-community/depth-anything-v2-base", "onnx/model.onnx", 390, "CC-BY-NC-4.0",
                   "Sharper edges; non-commercial licence."),
        DepthModel("depth-anything-v2-large", "Depth Anything V2 Large", "onnx",
                   "onnx-community/depth-anything-v2-large", "onnx/model.onnx", 1340, "CC-BY-NC-4.0",
                   "Best quality, slow on CPU; non-commercial licence."),
        DepthModel("hf:depth-anything/Depth-Anything-V2-Large-hf", "Depth Anything V2 Large (PyTorch)",
                   "transformers", "depth-anything/Depth-Anything-V2-Large-hf", size_mb=1340,
                   license="CC-BY-NC-4.0", note="Needs torch + transformers; uses a GPU when present."),
    ]
}
DEFAULT_MODEL = "depth-anything-v2-small"


def list_models() -> list[dict]:
    return [{**asdict(m), "available": m.available()} for m in MODELS.values()]


def _normalize(d: np.ndarray) -> np.ndarray:
    d = d.astype(np.float32)
    lo, hi = np.percentile(d, 1), np.percentile(d, 99)
    return np.clip((d - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def gradient_depth(rgb: np.ndarray) -> np.ndarray:
    """Nearness from vertical position, nudged by local contrast (detailed = nearer)."""
    h, w = rgb.shape[:2]
    ramp = np.repeat(np.linspace(0, 1, h, dtype=np.float32)[:, None], w, 1)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    detail = cv2.GaussianBlur(np.abs(cv2.Laplacian(gray, cv2.CV_32F)), (0, 0), max(h, w) / 40)
    detail = _normalize(detail)
    return _normalize(0.85 * ramp + 0.15 * detail)


def _download(model: DepthModel) -> Path:
    path = MODEL_DIR / model.repo.replace("/", "__") / Path(model.file).name
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = HF_URL.format(repo=model.repo, file=model.file)
        log.info("downloading %s (~%d MB) -> %s", url, model.size_mb, path)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(url, tmp)
        tmp.rename(path)
    return path


_SESSIONS: dict[str, object] = {}


def onnx_depth(rgb: np.ndarray, model: DepthModel, input_size: int = 518) -> np.ndarray:
    """Depth Anything V2 (relative inverse depth, larger = nearer) via onnxruntime."""
    import onnxruntime as ort

    if model.id not in _SESSIONS:
        _SESSIONS[model.id] = ort.InferenceSession(str(_download(model)), providers=ort.get_available_providers())
    sess = _SESSIONS[model.id]
    h, w = rgb.shape[:2]
    # Keep the aspect ratio, short side = input_size, both sides multiples of 14 (the ViT patch size).
    s = input_size / min(h, w)
    th, tw = (max(14, int(round(v * s / 14)) * 14) for v in (h, w))
    x = cv2.resize(rgb, (tw, th), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255.0
    x = ((x - IMAGENET_MEAN) / IMAGENET_STD).transpose(2, 0, 1)[None]
    inp = sess.get_inputs()[0].name
    out = np.asarray(sess.run(None, {inp: x})[0]).squeeze()
    return _normalize(cv2.resize(out.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC))


def transformers_depth(rgb: np.ndarray, repo: str) -> np.ndarray:
    from PIL import Image
    from transformers import pipeline

    key = "hf:" + repo
    if key not in _SESSIONS:
        import torch

        _SESSIONS[key] = pipeline("depth-estimation", model=repo, device=0 if torch.cuda.is_available() else -1)
    out = _SESSIONS[key](Image.fromarray(rgb))
    d = np.asarray(out["predicted_depth"].squeeze().cpu().numpy(), np.float32)
    h, w = rgb.shape[:2]
    d = cv2.resize(d, (w, h), interpolation=cv2.INTER_CUBIC)
    if "depthpro" in repo.lower() or "zoedepth" in repo.lower():
        d = 1.0 / np.maximum(d, 1e-3)  # metric depth -> nearness
    return _normalize(d)


def estimate(rgb: np.ndarray, model_id: str = DEFAULT_MODEL, fallback: bool = True) -> tuple[np.ndarray, str]:
    """Return (nearness map, id of the model actually used)."""
    try:
        if model_id == "gradient":
            return gradient_depth(rgb), "gradient"
        if model_id.startswith("hf:"):
            return transformers_depth(rgb, model_id[3:]), model_id
        if model_id not in MODELS:
            raise ValueError(f"unknown depth model {model_id!r}; choose from {list(MODELS)} or hf:<repo>")
        return onnx_depth(rgb, MODELS[model_id]), model_id
    except Exception as exc:
        if not fallback or model_id == "gradient":
            raise
        log.warning("depth model %s failed (%s); falling back to the ground-plane prior", model_id, exc)
        return gradient_depth(rgb), "gradient"
