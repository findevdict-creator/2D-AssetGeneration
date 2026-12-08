"""Small HTTP backend + web UI around the image -> Grease Pencil pipeline.

Run it locally with::

    pip install -r requirements.txt -r requirements-server.txt
    uvicorn server.app:app --host 0.0.0.0 --port 8000

Each job runs ``main.py`` in its own subprocess: ``bpy`` is a process-wide
singleton (one scene, not thread safe), so a fresh interpreter per job keeps
jobs isolated and a crash in Blender can't take the server down. Jobs run one
at a time by default (``GP_MAX_JOBS``) because a render already uses every CPU core.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from starlette.datastructures import UploadFile as StarletteUpload

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
STATIC = Path(__file__).resolve().parent / "static"
DATA_DIR = Path(os.environ.get("GP_DATA_DIR", ROOT / "out" / "server"))
MAX_JOBS = int(os.environ.get("GP_MAX_JOBS", "1"))
KEEP_JOBS = int(os.environ.get("GP_KEEP_JOBS", "50"))
JOB_TIMEOUT = int(os.environ.get("GP_JOB_TIMEOUT", "1800"))
MAX_UPLOAD = int(os.environ.get("GP_MAX_UPLOAD_MB", "25")) * 1024 * 1024
ALLOWED_EXT = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}

# Output file name -> what it is. The UI shows whichever exist when a job ends.
OUTPUTS = {
    "render.png": "Blender render",
    "animation.mp4": "Demo animation",
    "preview.png": "Vector preview",
    "parts.png": "Body parts",
    "character.blend": "Blender file",
    "character.json": "Intermediate JSON",
}
OUTPUTS_3D = {
    "render.png": "Blender render",
    "animation.mp4": "Demo animation",
    "character.blend": "Blender file (rigged, animator-ready)",
    "character.glb": "Rigged glTF (GLB)",
    "character.fbx": "Rigged FBX",
    "model.glb": "Raw mesh (GLB, unrigged)",
    "character.json": "Skeleton + meshes (JSON)",
}
# Pipelines the server can run: the CLI module whose parser defines the options, and its outputs.
PIPELINES = {"2d": ("main", OUTPUTS), "3d": ("main3d", OUTPUTS_3D)}
EXTRA_VIEWS = ("side", "back")  # optional extra pictures for the 3D pipeline


@dataclass
class Job:
    id: str
    dir: Path
    options: dict
    pipeline: str = "2d"
    status: Literal["queued", "running", "done", "failed"] = "queued"
    created: float = field(default_factory=time.time)
    started: float | None = None
    finished: float | None = None
    error: str | None = None
    log: list[str] = field(default_factory=list)

    def outputs(self) -> list[dict]:
        return [
            {"name": n, "label": label, "url": f"/api/jobs/{self.id}/files/{n}", "size": (self.dir / n).stat().st_size}
            for n, label in PIPELINES[self.pipeline][1].items()
            if (self.dir / n).is_file()
        ]

    def as_dict(self) -> dict:
        end = self.finished or time.time()
        return {
            "id": self.id,
            "status": self.status,
            "pipeline": self.pipeline,
            "options": self.options,
            "created": self.created,
            "elapsed": round(end - self.started, 1) if self.started else 0,
            "error": self.error,
            "log": self.log[-200:],
            "outputs": self.outputs() if self.status in ("done", "failed") else [],
        }


app = FastAPI(title="Image to Grease Pencil")
_jobs: dict[str, Job] = {}
_lock = threading.Lock()
_pool = ThreadPoolExecutor(max_workers=MAX_JOBS)


def build_command(job: Job, image: Path) -> list[str]:
    o = job.options
    d = job.dir
    cmd = [
        sys.executable, str(ROOT / "main.py"), str(image),
        "--colors", str(o["colors"]), "--line-width", str(o["line_width"]),
        "--max-size", str(o["max_size"]), "--epsilon", str(o["epsilon"]),
        "--smooth", str(o["smooth"]), "--min-area", str(o["min_area"]),
        "--json", str(d / "character.json"), "--preview", str(d / "preview.png"),
    ]
    for name, val in o["choices"].items():
        cmd += [_CHOICES[name]["flag"], val]
    cmd += [_FLAGS[name]["flag"] for name in o.get("flags", [])]
    if o["parts"]:
        cmd += ["--parts-preview", str(d / "parts.png")]
    else:
        cmd.append("--no-parts")
    if o["json_only"]:
        cmd.append("--json-only")
        return cmd
    cmd += ["--out", str(d / "character.blend"), "--resolution", str(o["resolution"])]
    if o["render"]:
        cmd += ["--png", str(d / "render.png")]
    if o["animate"]:
        cmd += ["--mp4", str(d / "animation.mp4")]  # implies --rig --animate
    elif o["rig"]:
        cmd.append("--rig")
    if o["opaque"]:
        cmd.append("--opaque")
    return cmd


def build_command_3d(job: Job, image: Path) -> list[str]:
    o = job.options
    d = job.dir
    cmd = [sys.executable, str(ROOT / "main3d.py"), str(image),
           "--json", str(d / "character.json"), "--mesh-glb", str(d / "model.glb")]
    for name, val in o["choices"].items():
        cmd += [_CHOICES3[name]["flag"], val]
    cmd += [_FLAGS3[name]["flag"] for name in o.get("flags", [])]
    for view in EXTRA_VIEWS:
        f = next(d.glob(f"{view}.*"), None)
        if f is not None:
            cmd += [f"--{view}", str(f)]
    for key in ("height", "faces", "seed", "steps", "octree", "num_parts"):
        cmd += [f"--{key.replace('_', '-')}", str(o[key])]
    if o["json_only"]:
        cmd.append("--json-only")
        return cmd
    cmd += ["--out", str(d / "character.blend"), "--resolution", str(o["resolution"])]
    if o["glb"]:
        cmd += ["--glb", str(d / "character.glb")]
    if o["fbx"]:
        cmd += ["--fbx", str(d / "character.fbx")]
    if o["render"]:
        cmd += ["--png", str(d / "render.png")]
    if o["animate"]:
        cmd += ["--mp4", str(d / "animation.mp4")]
    if o["opaque"]:
        cmd.append("--opaque")
    return cmd


def run_job(job: Job, image: Path) -> None:
    job.status, job.started = "running", time.time()
    cmd = build_command_3d(job, image) if job.pipeline == "3d" else build_command(job, image)
    job.log.append("$ " + " ".join(Path(c).name if c.startswith(str(job.dir)) else c for c in cmd[1:]))
    try:
        proc = subprocess.Popen(
            cmd, cwd=job.dir, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
            env={**os.environ, "PYTHONUNBUFFERED": "1"},
        )
        timer = threading.Timer(JOB_TIMEOUT, proc.kill)
        timer.start()
        try:
            for line in proc.stdout:  # type: ignore[union-attr]
                job.log.append(line.rstrip())
                if len(job.log) > 2000:
                    del job.log[:1000]
            rc = proc.wait()
        finally:
            timer.cancel()
        if rc == 0:
            job.status = "done"
        else:
            job.status = "failed"
            job.error = f"pipeline exited with code {rc}" + (" (timed out)" if rc < 0 else "")
    except Exception as exc:  # pragma: no cover - spawn failures
        job.status, job.error = "failed", str(exc)
    finally:
        job.finished = time.time()


def _prune() -> None:
    with _lock:
        finished = sorted((j for j in _jobs.values() if j.status in ("done", "failed")), key=lambda j: j.created)
        for job in finished[: max(0, len(finished) - KEEP_JOBS)]:
            shutil.rmtree(job.dir, ignore_errors=True)
            del _jobs[job.id]


@app.get("/api/health")
def health() -> dict:
    return {"ok": True, "queued": sum(j.status == "queued" for j in _jobs.values())}


# Boolean CLI flags the page places itself (or that make no sense in the UI). Every other
# store_true flag in main.py shows up as a checkbox under "Fine tuning".
OWN_FLAGS = {"json_only", "no_parts", "rig", "animate", "opaque", "verbose", "list_models", "help"}


# 3D-only switches the page places itself
OWN_FLAGS_3D = OWN_FLAGS | {"animate", "opaque", "json_only"}


def _catalog(registry: str = "models") -> dict:
    """The model registry's catalog() keyed by CLI flag, when the pipeline has one (labels,
    descriptions, download size, VRAM, licence, whether each model can run in this install)."""
    import importlib

    try:
        mod = importlib.import_module(registry)
    except ImportError:
        return {}
    try:
        cat = {stage["flag"]: {**stage, "id": sid} for sid, stage in mod.catalog().items()}
    except Exception:  # a broken registry must not take the UI down
        return {}
    if registry != "models":  # the 3D CLI reuses the 2D background models
        cat = {**{k: v for k, v in _catalog("models").items() if k not in cat}, **cat}
    return cat


LABELS = {"bg": "Background removal method", "ik": "IK controls (arms and legs)",
          "offload": "CPU offload", "side_view": "Side view shows"}


def _humanize(name: str) -> str:
    return LABELS.get(name) or name.replace("_", " ").capitalize()


def discover_options(module: str = "main", registry: str = "models", own: set | None = None
                     ) -> tuple[list[dict], list[dict]]:
    """Read a CLI's parser: every option with ``choices`` becomes a picker and every extra
    on/off flag a checkbox, so new models and switches appear in the UI with no frontend change."""
    import importlib

    main = importlib.import_module(module)  # stdlib-only at import time
    own = OWN_FLAGS if own is None else own
    catalog = _catalog(registry)
    choices, flags = [], []
    for group in main.build_parser()._action_groups:
        for act in group._group_actions:
            if not act.option_strings:
                continue
            flag = act.option_strings[-1]
            if act.choices:
                stage = catalog.get(flag, {})
                info = {c["id"]: c for c in stage.get("choices", [])}
                choices.append({
                    "name": act.dest,
                    "flag": flag,
                    "label": stage.get("label") or _humanize(act.dest),
                    "help": act.help or "",
                    "group": "models" if stage else group.title,
                    "default": None if act.default is None else str(act.default),
                    "choices": [
                        {
                            "id": str(c),
                            "label": info.get(str(c), {}).get("label", str(c)),
                            "description": info.get(str(c), {}).get("description", ""),
                            "download_mb": info.get(str(c), {}).get("download_mb", 0),
                            "available": info.get(str(c), {}).get("available", True),
                            "vram_gb": info.get(str(c), {}).get("vram_gb", 0),
                            "license": info.get(str(c), {}).get("license", ""),
                        }
                        for c in act.choices
                    ],
                })
            elif act.nargs == 0 and act.const is True and act.dest not in own:
                negated = act.dest.startswith("no_")
                flags.append({
                    "name": act.dest,
                    "flag": flag,
                    # "--no-defringe" is shown as a "Defringe" box that is ticked by default.
                    "label": _humanize(act.dest[3:] if negated else act.dest),
                    "help": act.help or "",
                    "inverted": negated,
                })
    return choices, flags


_CHOICES, _FLAGS = ({c["name"]: c for c in lst} for lst in discover_options())
_CHOICES3, _FLAGS3 = ({c["name"]: c for c in lst}
                      for lst in discover_options("main3d", "char3d.registry", OWN_FLAGS_3D))
# The UI defaults to fills + lines rather than the CLI's line-art default.
UI_DEFAULTS = {"style": "both"}


def _first_available(c: dict) -> str | None:
    """The CLI default, or the first installed choice when the default can't run here (a 3D
    model whose package or GPU stack isn't installed), so the page never preselects a dead option."""
    ids = {o["id"]: o for o in c["choices"]}
    d = c["default"]
    if d in ids and not ids[d]["available"]:
        return next((o["id"] for o in c["choices"] if o["available"]), d)
    return d


@app.get("/api/options")
def options(pipeline: str = "2d") -> dict:
    if pipeline == "3d":
        return {"choices": [{**c, "default": _first_available(c)} for c in _CHOICES3.values()],
                "flags": list(_FLAGS3.values())}
    return {
        "choices": [{**c, "default": UI_DEFAULTS.get(c["name"], c["default"])} for c in _CHOICES.values()],
        "flags": list(_FLAGS.values()),
    }


def _bool(v: str | None, default: bool) -> bool:
    return default if v is None else str(v).lower() in ("1", "true", "on", "yes")


def _num(form, name: str, cast, default, lo, hi):
    raw = form.get(name)
    try:
        val = default if raw in (None, "") else cast(raw)
    except ValueError:
        raise HTTPException(422, f"{name} must be a number")
    if not lo <= val <= hi:
        raise HTTPException(422, f"{name} must be between {lo} and {hi}")
    return val


async def _read_image(upload) -> tuple[str, bytes]:
    ext = Path(upload.filename or "").suffix.lower()
    if ext not in ALLOWED_EXT:
        raise HTTPException(400, f"unsupported image type {ext or '(none)'}; use one of {sorted(ALLOWED_EXT)}")
    data = await upload.read(MAX_UPLOAD + 1)
    if len(data) > MAX_UPLOAD:
        raise HTTPException(413, f"image larger than {MAX_UPLOAD // (1024 * 1024)} MB")
    return ext, data


def _choices(form, table: dict, defaults: dict) -> dict:
    choices = {}
    for name, c in table.items():
        val = form.get(name) or defaults.get(name) or c["default"]
        if val is None:
            continue
        ids = [o["id"] for o in c["choices"]]
        if val not in ids:
            raise HTTPException(422, f"{name} must be one of {ids}")
        choices[name] = val
    return choices


def _flags(form, table: dict) -> list[str]:
    # Checkbox value is the flag's meaning in the UI: for an inverted "--no-x" flag, unticked = pass it.
    out = []
    for name, fl in table.items():
        ticked = _bool(form.get(name), fl["inverted"])
        if ticked != fl["inverted"]:
            out.append(name)
    return out


def _options_3d(form) -> dict:
    return dict(
        choices=_choices(form, _CHOICES3, {n: _first_available(c) for n, c in _CHOICES3.items()}),
        flags=_flags(form, _FLAGS3),
        height=_num(form, "height", float, 1.8, 0.1, 50),
        faces=_num(form, "faces", int, 60000, 0, 2_000_000),
        seed=_num(form, "seed", int, 0, 0, 2**31 - 1),
        steps=_num(form, "steps", int, 0, 0, 200),
        octree=_num(form, "octree", int, 256, 64, 512),
        num_parts=_num(form, "num_parts", int, 0, 0, 16),
        resolution=_num(form, "resolution", int, 1024, 128, 4096),
        animate=_bool(form.get("animate3d") or form.get("animate"), False),
        render=_bool(form.get("render"), True),
        glb=_bool(form.get("glb"), True),
        fbx=_bool(form.get("fbx"), False),
        opaque=_bool(form.get("opaque"), False),
        json_only=_bool(form.get("json_only"), False),
    )


@app.post("/api/jobs")
async def create_job(request: Request) -> dict:
    form = await request.form()
    pipeline = form.get("pipeline") or "2d"
    if pipeline not in PIPELINES:
        raise HTTPException(422, f"pipeline must be one of {sorted(PIPELINES)}")
    image = form.get("image")
    if not isinstance(image, StarletteUpload):
        raise HTTPException(422, "send the picture as the 'image' file field")
    ext, data = await _read_image(image)
    extra = {}
    if pipeline == "3d":
        for view in EXTRA_VIEWS:
            up = form.get(view)
            if isinstance(up, StarletteUpload) and up.filename:
                extra[view] = await _read_image(up)
        options = _options_3d(form)
        return _submit(pipeline, options, ext, data, extra)

    choices = _choices(form, _CHOICES, UI_DEFAULTS)
    flags = _flags(form, _FLAGS)
    animate = _bool(form.get("animate"), False)
    options = dict(
        choices=choices,
        flags=flags,
        colors=_num(form, "colors", int, 8, 2, 32),
        line_width=_num(form, "line_width", float, 2.0, 0.1, 20),
        # Detail: working image size and stroke simplification (see docs/MANUAL.md, section 9).
        max_size=_num(form, "max_size", int, 1024, 256, 4096),
        epsilon=_num(form, "epsilon", float, 1.0, 0.0, 5.0),
        smooth=_num(form, "smooth", int, 1, 0, 4),
        min_area=_num(form, "min_area", float, 30.0, 0.0, 5000.0),
        resolution=_num(form, "resolution", int, 1024, 128, 4096),
        parts=_bool(form.get("parts"), True),
        rig=_bool(form.get("rig"), False) or animate,
        animate=animate,
        render=_bool(form.get("render"), True),
        opaque=_bool(form.get("opaque"), False),
        json_only=_bool(form.get("json_only"), False),
    )

    return _submit("2d", options, ext, data, {})


def _submit(pipeline: str, options: dict, ext: str, data: bytes, extra: dict) -> dict:
    _prune()
    job_id = uuid.uuid4().hex[:12]
    job_dir = DATA_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)
    src = job_dir / f"input{ext}"
    src.write_bytes(data)
    for view, (vext, vdata) in extra.items():
        (job_dir / f"{view}{vext}").write_bytes(vdata)
    job = Job(id=job_id, dir=job_dir, options=options, pipeline=pipeline)
    with _lock:
        _jobs[job_id] = job
    _pool.submit(run_job, job, src)
    return job.as_dict()


@app.get("/api/jobs")
def list_jobs() -> list[dict]:
    jobs = sorted(_jobs.values(), key=lambda j: j.created, reverse=True)
    return [{k: v for k, v in j.as_dict().items() if k != "log"} for j in jobs]


def _get(job_id: str) -> Job:
    job = _jobs.get(job_id)
    if job is None:
        raise HTTPException(404, "no such job")
    return job


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str) -> dict:
    return _get(job_id).as_dict()


@app.get("/api/jobs/{job_id}/input")
def get_input(job_id: str) -> FileResponse:
    job = _get(job_id)
    for f in job.dir.glob("input.*"):
        return FileResponse(f)
    raise HTTPException(404, "no input")


@app.get("/api/jobs/{job_id}/files/{name}")
def get_file(job_id: str, name: str, download: bool = False) -> FileResponse:
    job = _get(job_id)
    if name not in PIPELINES[job.pipeline][1] or not re.fullmatch(r"[a-z]+\.[a-z0-9]+", name):
        raise HTTPException(404, "unknown output")
    path = job.dir / name
    if not path.is_file():
        raise HTTPException(404, "not produced by this job")
    filename = f"{job_id}_{name}" if download else None
    return FileResponse(path, filename=filename)


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")
