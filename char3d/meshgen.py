"""Stage 2: image(s) -> raw mesh parts, one backend per model in ``registry.STAGES['mesh']``.

Each backend returns a ``RawMesh``: a list of parts (vertices, faces, optional colours) in the
model's own frame, plus the rotation that its documentation says maps that frame to ours
(``prior``) or ``canonical=True`` when the backend already builds in our frame. The pipeline
then checks the orientation against the input silhouette (``geometry.auto_orient``).

The model backends import torch and the model code lazily and free the GPU when they return,
so the next stage (skeleton, or another model) gets the whole card.
"""

from __future__ import annotations

import logging
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from . import geometry, gpu
from .views import ViewImage

log = logging.getLogger(__name__)

SHIMS = Path(__file__).resolve().parent / "shims"
MODEL_DIR = Path(os.environ.get("CHAR3D_MODELS", Path.home() / ".cache" / "char3d"))


@dataclass
class MeshPart:
    name: str
    verts: np.ndarray  # (N,3) float
    faces: np.ndarray  # (M,3) int
    colors: np.ndarray | None = None  # (N,3) uint8, if the model made any


@dataclass
class RawMesh:
    parts: list[MeshPart]
    prior: np.ndarray | None = None  # rotation model frame -> ours, if documented
    canonical: bool = False  # already in our frame (Z up, facing -Y); skip auto-orient
    meta: dict = field(default_factory=dict)
    body: dict | None = None  # SAM 3D Body output, when the mesh came from it


@dataclass
class MeshOptions:
    seed: int = 0
    steps: int = 0  # 0 = the model's default
    octree: int = 256  # Hunyuan3D marching-cubes resolution (380 = finer, more VRAM and faces)
    num_parts: int = 0  # PartCrafter; 0 = from the pose
    tokens: int = 0  # PartCrafter tokens per part; 0 = 1024, or 512 above 8 parts on <= 8 GB
    offload: bool = False  # CPU offload of idle sub-models (slower, less VRAM)
    hf_token: str | None = None


def _use_shims(*modules: str) -> None:
    import importlib.util

    if any(importlib.util.find_spec(m) is None for m in modules) and str(SHIMS) not in sys.path:
        sys.path.append(str(SHIMS))  # appended: a real install earlier on the path still wins


def _repo(env: str, what: str) -> Path:
    root = os.environ.get(env, "")
    if not root or not Path(root).is_dir():
        raise RuntimeError(f"{what} needs {env} set to a clone of its repository (see README: 3D pipeline)")
    if root not in sys.path:
        sys.path.insert(0, root)
    return Path(root)


def _pil(arr: np.ndarray):
    from PIL import Image

    return Image.fromarray(arr)


def _trimesh_parts(meshes, prefix: str = "part") -> list[MeshPart]:
    parts = []
    for i, m in enumerate(meshes):
        if m is None:
            continue
        if hasattr(m, "geometry"):  # a trimesh.Scene
            m = m.dump(concatenate=True)
        v, f = np.asarray(m.vertices, np.float64), np.asarray(m.faces, np.int64)
        if len(f) == 0:
            continue
        cols = None
        vc = getattr(getattr(m, "visual", None), "vertex_colors", None)
        if vc is not None and len(vc) == len(v):
            cols = np.asarray(vc)[:, :3].astype(np.uint8)
        parts.append(MeshPart(f"{prefix}_{i:02d}" if len(meshes) > 1 else "body", v, f, cols))
    if not parts:
        raise RuntimeError("the model produced an empty mesh")
    return parts


# ----------------------------------------------------------------------------- inflate (CPU)


def inflate(views: dict[str, ViewImage], long_side: int = 192, **_) -> RawMesh:
    """Round the silhouette into a closed relief: each pixel gets the half-thickness of the
    largest disk inside the silhouette that covers it (circular cross-sections for limbs)."""
    from skimage import measure

    front = views["front"]
    a = front.alpha
    s = long_side / max(a.shape)
    m = cv2.resize(a, (max(4, round(a.shape[1] * s)), max(4, round(a.shape[0] * s))), interpolation=cv2.INTER_AREA)
    m = (m > 127).astype(np.uint8)
    m = np.pad(m, 2)
    dt = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    rmax = float(dt.max())
    radius = np.zeros_like(dt)
    for r in np.linspace(1.0, rmax, 24):
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1, 2 * int(r) + 1))
        opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
        radius = np.where(opened > 0, np.maximum(radius, r), radius)
    radius = np.maximum(radius, dt)
    half = np.sqrt(np.clip(2 * radius * dt - dt * dt, 0, None))
    half = cv2.GaussianBlur(half, (0, 0), 1.0) * (m > 0)
    depth = int(np.ceil(half.max())) + 2
    ys = np.arange(-depth, depth + 1, dtype=np.float32)
    field_ = half[..., None] - np.abs(ys)[None, None, :]
    verts, faces, _, _ = measure.marching_cubes(field_, level=0.5)
    # (row, col, depth) -> ours: X = col, Y = depth (toward the back), Z = -row
    v = np.stack([verts[:, 1], verts[:, 2] - depth, -verts[:, 0]], axis=1)
    return RawMesh([MeshPart("body", v, faces.astype(np.int64))], canonical=True, meta={"model": "inflate"})


# ----------------------------------------------------------------------------- Hunyuan3D-2


_HY = {
    "hunyuan3d-mini-turbo": ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini-turbo", 5, True),
    "hunyuan3d-mini": ("tencent/Hunyuan3D-2mini", "hunyuan3d-dit-v2-mini", 30, False),
    "hunyuan3d-mv-turbo": ("tencent/Hunyuan3D-2mv", "hunyuan3d-dit-v2-mv-turbo", 5, True),
}


def hunyuan3d(views: dict[str, ViewImage], model: str, opt: MeshOptions) -> RawMesh:
    torch = gpu.torch_mod()
    device = gpu.require_cuda("Hunyuan3D")
    _use_shims("pymeshlab")
    try:
        from hy3dgen.shapegen import Hunyuan3DDiTFlowMatchingPipeline
    except ImportError as exc:
        raise RuntimeError("Hunyuan3D needs: pip install git+https://github.com/Tencent/Hunyuan3D-2") from exc
    repo, sub, steps, turbo = _HY[model]
    multiview = model.startswith("hunyuan3d-mv")
    if multiview:
        image = {name: _pil(v.square(512, keep_alpha=True)) for name, v in views.items()}
        if len(image) < 2:
            raise RuntimeError("the multi-view model needs --side and/or --back images as well as the front")
    else:
        image = _pil(views["front"].square(512, keep_alpha=True))
    with gpu.stage(f"mesh {model}"):
        pipe = Hunyuan3DDiTFlowMatchingPipeline.from_pretrained(
            repo, subfolder=sub, use_safetensors=True, variant="fp16", device=device, dtype=torch.float16)
        if turbo:
            pipe.enable_flashvdm(topk_mode="merge")
        if opt.offload:
            pipe.enable_model_cpu_offload()
        out = pipe(image=image, num_inference_steps=opt.steps or steps, octree_resolution=opt.octree,
                   num_chunks=8000 if gpu.total_vram_gb() <= 8.5 else 20000,
                   generator=torch.manual_seed(opt.seed), output_type="trimesh")[0]
        parts = _trimesh_parts([out])
        del pipe, out
    return RawMesh(parts, prior=geometry.Y_UP_FRONT_PZ, meta={"model": model, "steps": opt.steps or steps,
                                                              "octree": opt.octree})


# ----------------------------------------------------------------------------- PartCrafter


def partcrafter(views: dict[str, ViewImage], opt: MeshOptions, n_parts: int) -> RawMesh:
    torch = gpu.torch_mod()
    device = gpu.require_cuda("PartCrafter")
    _use_shims("torch_cluster")
    root = _repo("PARTCRAFTER_ROOT", "PartCrafter")
    from huggingface_hub import snapshot_download
    from src.pipelines.pipeline_partcrafter import PartCrafterPipeline  # type: ignore

    n = int(np.clip(n_parts, 1, 16))
    tokens = opt.tokens or (512 if n > 8 and gpu.total_vram_gb() <= 10 else 1024)
    weights = Path(os.environ.get("PARTCRAFTER_WEIGHTS", MODEL_DIR / "PartCrafter"))
    snapshot_download("wgsxm/PartCrafter", local_dir=str(weights), token=opt.hf_token)
    # Our own cut-out on white, 10% margin, as PartCrafter's prepare_image does with RMBG-1.4
    # (which we skip: its weights are non-commercial).
    img = _pil(views["front"].square(512, pad=0.1, bg=(255, 255, 255)))
    with gpu.stage(f"mesh partcrafter ({n} parts, {tokens} tokens)"):
        pipe = PartCrafterPipeline.from_pretrained(str(weights)).to(device, torch.float16)
        if opt.offload:
            pipe.enable_model_cpu_offload()
        with torch.no_grad():
            meshes = pipe(image=[img] * n, attention_kwargs={"num_parts": n}, num_tokens=tokens,
                          generator=torch.Generator(device=pipe.device).manual_seed(opt.seed),
                          num_inference_steps=opt.steps or 50, guidance_scale=7.0,
                          max_num_expanded_coords=int(1e9), use_flash_decoder=False).meshes
        parts = _trimesh_parts(meshes)
        del pipe, meshes
    log.info("partcrafter: %d of %d parts decoded (repo %s)", len(parts), n, root)
    return RawMesh(parts, prior=geometry.Y_UP_FRONT_PZ, meta={"model": "partcrafter", "num_parts": n,
                                                              "tokens": tokens})


# ----------------------------------------------------------------------------- TripoSR


def triposr(views: dict[str, ViewImage], opt: MeshOptions) -> RawMesh:
    torch = gpu.torch_mod()
    device = gpu.require_cuda("TripoSR")
    _use_shims("torchmcubes")
    _repo("TRIPOSR_ROOT", "TripoSR")
    from tsr.system import TSR  # type: ignore

    # TripoSR wants the object on 50% grey filling 85% of the frame.
    img = _pil(views["front"].square(512, pad=0.075, bg=(127, 127, 127)))
    with gpu.stage("mesh triposr"):
        model = TSR.from_pretrained("stabilityai/TripoSR", config_name="config.yaml", weight_name="model.ckpt")
        model.renderer.set_chunk_size(8192)
        model.to(device)
        with torch.no_grad():
            codes = model([img], device=device)
            meshes = model.extract_mesh(codes, has_vertex_color=True, resolution=256)
        parts = _trimesh_parts(meshes)
        del model, codes, meshes
    return RawMesh(parts, prior=None, meta={"model": "triposr"})


# ----------------------------------------------------------------------------- SAM 3D Body

_sam_cache: dict = {}


def sam3d_body(front: ViewImage, opt: MeshOptions) -> dict:
    """Run SAM 3D Body on the front view, prompted with our mask and its box.

    Returns {keypoints_2d: {name: [u, v, 1]} in front-view pixels, keypoints_3d: {name: xyz in
    our frame}, verts, faces (our frame, metres)}. Cached per process: the skeleton and mesh
    stages can share one run.
    """
    key = (front.path, front.rgb.shape)
    if key in _sam_cache:
        return _sam_cache[key]
    torch = gpu.torch_mod()
    gpu.require_cuda("SAM 3D Body")
    _repo("SAM3D_BODY_ROOT", "SAM 3D Body")
    from huggingface_hub import snapshot_download
    from sam_3d_body import SAM3DBodyEstimator, load_sam_3d_body  # type: ignore
    from sam_3d_body.metadata.mhr70 import mhr_names  # type: ignore

    repo = os.environ.get("SAM3D_BODY_REPO", "facebook/sam-3d-body-dinov3")
    try:
        local = snapshot_download(repo, token=opt.hf_token or os.environ.get("HF_TOKEN"))
    except Exception as exc:
        raise RuntimeError(f"could not download {repo}: request access on its Hugging Face page, then set "
                           f"HF_TOKEN ({exc})") from exc
    img = np.ascontiguousarray(front.rgb)  # RGB
    ys, xs = np.nonzero(front.alpha > 127)
    box = np.array([[xs.min(), ys.min(), xs.max() + 1, ys.max() + 1]], np.float32)
    mask = (front.alpha > 127).astype(np.uint8)[None]
    with gpu.stage("sam3d-body"):
        model, cfg = load_sam_3d_body(os.path.join(local, "model.ckpt"), device="cuda",
                                      mhr_path=os.path.join(local, "assets", "mhr_model.pt"))
        est = SAM3DBodyEstimator(sam_3d_body_model=model, model_cfg=cfg)
        with torch.no_grad():
            outs = est.process_one_image(img, bboxes=box, masks=mask)
        if not outs:
            raise RuntimeError("SAM 3D Body found no person in the picture")
        o = outs[0]
        faces = np.asarray(est.faces, np.int64)
        del est, model
    # Camera frame (x right, y down, z away from the camera) -> ours (X right, Y away, Z up).
    def cam_to_ours(p):
        p = np.asarray(p, np.float64) + np.asarray(o["pred_cam_t"], np.float64)
        return np.stack([p[..., 0], p[..., 2], -p[..., 1]], axis=-1)

    k2 = np.asarray(o["pred_keypoints_2d"], np.float64)
    k3 = cam_to_ours(o["pred_keypoints_3d"])
    names = [n.replace("-", "_") for n in mhr_names]
    res = {
        "keypoints_2d": {n: [float(k2[i, 0]), float(k2[i, 1]), 1.0] for i, n in enumerate(names) if i < len(k2)},
        "keypoints_3d": {n: k3[i].tolist() for i, n in enumerate(names) if i < len(k3)},
        "verts": cam_to_ours(o["pred_vertices"]),
        "faces": faces,
    }
    _sam_cache[key] = res
    return res


def sam3d_body_mesh(views: dict[str, ViewImage], opt: MeshOptions) -> RawMesh:
    body = sam3d_body(views["front"], opt)
    # Already converted to our frame; still checked against the silhouette (prior = identity)
    # in case the camera convention differs, and the same rotation is applied to its joints.
    return RawMesh([MeshPart("body", body["verts"], body["faces"])], prior=geometry.IDENTITY,
                   meta={"model": "sam3d-body"}, body=body)


def generate(model: str, views: dict[str, ViewImage], opt: MeshOptions, n_parts: int = 6) -> RawMesh:
    if model == "inflate":
        return inflate(views)
    if model in _HY:
        return hunyuan3d(views, model, opt)
    if model == "partcrafter":
        return partcrafter(views, opt, opt.num_parts or n_parts)
    if model == "triposr":
        return triposr(views, opt)
    if model == "sam3d-body":
        return sam3d_body_mesh(views, opt)
    raise ValueError(f"unknown mesh model {model!r}")
