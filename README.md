# 2D Asset Generation: image to Blender Grease Pencil character

Turn a character image into a layered, optionally rigged **Grease Pencil v3**
object, fully headless, with Blender's `bpy` pip module (no Blender UI, no addon).

```bash
python main.py input.png --style lineart --out char.blend
```

![input, body-part segmentation, Blender render](docs/astronaut_pipeline.jpg)

*Input (NASA public-domain photo from `skimage.data`), automatic body-part split,
and the EEVEE render of the generated Grease Pencil object (`--style both`).*

![demo wave animation on the auto rig](docs/astronaut_rig_frames.jpg)

*Frames from `--mp4`: the armature built from the pose keypoints driving the part layers.*

## Pipeline

| # | Stage | Module | Needs bpy |
|---|-------|--------|-----------|
| 1 | Preprocess: background removal (alpha / rembg / threshold), resize, bilateral denoise, crop | `preprocess.py` | no |
| 2 | Analyze: MediaPipe pose keypoints, keypoint-driven body-part segmentation | `analyze.py` | no |
| 3 | Vectorize: lines (Canny or dark-ink, skeletonize, trace, simplify) and fills (k-means in Lab, contours; or vtracer) | `vectorize.py` | no |
| 4 | Intermediate JSON: parts, layers, strokes `{points, color, width, fill}` | `schema.py`, glued by `pipeline.py` | no |
| 5 | Builder: GP object, a layer group per part with `fills` and `lines` layers, materials, pixel to XZ mapping | `gp_builder.py` | yes |
| 6 | Rig (optional): armature from keypoints, rigid per-part vertex groups, GP armature modifier, demo animation | `rig.py` | yes |
| 7 | Output: orthographic front camera, PNG / MP4 render, `.blend` | `render.py` | yes |

`main.py` is the CLI. `preview.py` draws a doc with OpenCV so you can tune stages 1 to 4 without Blender.

Stages 1 to 4 never import `bpy`, so they can run in another environment, and the JSON can be edited by hand and rebuilt with `--from-json`.

## Install

**Pinned: `bpy==5.3.0`, which requires CPython 3.13** (the bpy wheel is built for exactly
the Python version that Blender bundles; it will not install on 3.12 or 3.14).

```bash
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # requirements-dev.txt adds pytest
```

Headless Linux (servers, CI, containers): rendering needs EGL. Install Mesa and it renders on the CPU:

```bash
sudo apt-get install libegl1 libegl-mesa0 libgl1-mesa-dri libgles2   # libgles2: MediaPipe
```

Building the `.blend` works without them; only `--png` / `--mp4` need a GPU context.

Model files download on first use: MediaPipe's `pose_landmarker_full.task` into
`~/.cache/gp_pipeline` (override with `GP_PIPELINE_MODELS`) and rembg's U²-Net into `~/.u2net`.

## Usage

```bash
# Line art only (milestone 1)
python main.py hero.png --style lineart --out hero.blend

# Inked drawings: trace the ink centre lines and keep their real thickness
python main.py hero.png --style lineart --line-method dark --out hero.blend

# Flat-colour fills + lines, render a PNG
python main.py hero.png --style both --colors 10 --png hero.png --out hero.blend

# Rig it and render the demo wave to MP4 (--mp4 implies --rig --animate)
python main.py hero.png --style both --mp4 hero.mp4 --out hero.blend

# Stages 1-4 only: JSON + raster previews, no Blender
python main.py hero.png --style both --json-only --json hero.json --preview prev.png --parts-preview parts.png

# Rebuild from (possibly hand-edited) JSON
python main.py --from-json hero.json --rig --out hero.blend
```

Useful knobs: `--bg {auto,alpha,rembg,threshold,none}`, `--no-parts`, `--canny LOW HIGH`,
`--epsilon` (simplification, px), `--smooth` (Chaikin iterations), `--line-width`,
`--min-area`, `--vectorizer vtracer`, `--height` (Blender units), `--engine {eevee,workbench,cycles}`,
`--resolution`, `--opaque`. Run `python main.py -h` for the full list.

## Web UI and Docker

A small web app (`server/`: FastAPI backend + plain HTML/JS, no build step) wraps the CLI:
upload an image, pick the style, colours, models, rig/animation and render options, then preview
and download the render PNG, MP4, `.blend`, JSON and debug previews.

```bash
docker build -t gp-pipeline .
docker run --rm -p 8000:8000 -v gp-data:/data gp-pipeline     # open http://localhost:8000
```

The image is `python:3.13-slim-bookworm` + Mesa (EEVEE/Workbench render on the CPU, no GPU needed).
At build time `docker/warmup.py` runs stages 1-4 once with the default options, so whatever models
the defaults use are baked in and the container works offline; other models download on first use
(mount a volume on `/models` to keep them). Build args: `PRELOAD_MODELS=0` skips the warm-up,
`POSE_EXTRAS=0` skips the optional pose models in `requirements-pose.txt` when that file exists.
The CLI works in the same image:

```bash
docker run --rm -v "$PWD:/work" -w /work gp-pipeline python /app/main.py hero.png --style both --png hero_render.png
```

Without Docker: `pip install -r requirements.txt -r requirements-server.txt`, then
`uvicorn server.app:app --port 8000`.

How it works:

- **Model and method pickers come from the CLI.** `GET /api/options` reads `main.build_parser()`;
  every option declared with `choices=[...]` becomes a dropdown, and options the page doesn't already
  place (for example `--pose-model`) are added under **Models** automatically. When a `models.py`
  registry exists, its `catalog()` supplies the labels, descriptions, download sizes and whether each
  model is installed (missing ones are shown greyed out). Every other on/off flag (`store_true`)
  becomes a checkbox under **Fine tuning**; a `--no-x` flag shows as an "X" box ticked by default.
  Adding a model or switch to the pipeline needs no frontend change.
- Each job runs `main.py` in its own subprocess (bpy is one global scene per process), one job at a time.
- API: `POST /api/jobs` (multipart: `image` + option fields), `GET /api/jobs/{id}` (status, log, outputs),
  `GET /api/jobs/{id}/files/{name}`, `GET /api/jobs`, `GET /api/options`, `GET /api/health`.
- Jobs are kept in memory; their files live in `/data/jobs`. Settings (env vars): `GP_MAX_JOBS` (1),
  `GP_KEEP_JOBS` (50 newest kept), `GP_JOB_TIMEOUT` (1800 s), `GP_MAX_UPLOAD_MB` (25), `GP_DATA_DIR`.
- There is no authentication: run it on your machine or behind your own auth/proxy.

## Intermediate JSON

```json
{
  "version": 1, "source": "hero.png", "width": 512, "height": 768,
  "keypoints": {"left_shoulder": [210.4, 180.2, 0.98], "neck": [...], "hip_mid": [...]},
  "meta": {"style": "both", "bg_method": "rembg", ...},
  "parts": [
    {"name": "torso", "z": 2, "layers": [
      {"name": "fills", "strokes": [{"points": [[x, y], ...], "color": [r, g, b, a], "width": 0, "fill": true, "closed": true}]},
      {"name": "lines", "strokes": [{"points": [...], "color": [0.06, 0.05, 0.05, 1], "width": 2.0, "fill": false, "closed": false}]}
    ]}
  ]
}
```

Pixel coordinates (y down), sRGB colours in 0..1, widths in pixels. Parts are drawn by ascending `z`
(legs, torso, head, arms); within a layer, later strokes are on top. Part names are also bone names:
`head, torso, upper_arm.L/R, forearm.L/R, thigh.L/R, shin.L/R` (`body` when no pose is found).

## Grease Pencil v3 notes (Blender 4.3+)

The GP data model was rewritten in Blender 4.3 and changed again in 5.x. Things this code relies on:

- Data block: `bpy.data.grease_pencils` in 5.x; it was `bpy.data.grease_pencils_v3` in 4.3 to 4.5.
  The v2 API (`frame.strokes.new()`, `stroke.points.add()`) is gone.
- `layer.frames.new(n).drawing` stores strokes as curve attributes. We call `drawing.add_strokes(sizes)`
  and bulk-write `position`, `radius`, `opacity`, `material_index`, `cyclic` with `foreach_set`.
- **Fills (5.1+)**: a stroke is filled when its `fill_id` curve attribute is non-zero; `hide_stroke`
  hides its outline. Material `show_fill` / `show_stroke` are deprecated and ignored (we still set them on older versions).
- Layers default to `use_lights=True`, which renders black in a scene without lights; we turn it off.
- Point `opacity` must be written explicitly or new points render nearly transparent.
- Layer groups (`gp.layer_groups.new`) hold each part; `gp.layers` is ordered bottom to top.
- Skinning: `obj.vertex_groups.new()` + `drawing.set_vertex_weights()` + a `GREASE_PENCIL_ARMATURE` modifier.

To target **Blender 4.5 LTS** instead (Python 3.11, `pip install bpy==4.5.*`), the builder already
picks `grease_pencils_v3`; fills there use the material `show_fill` flag. That path is not tested in CI yet.

## Tests

```bash
pip install -r requirements-dev.txt
pytest -q
```

The tests draw a synthetic cartoon, so they need no downloads when run with `--bg threshold`-style options;
the Blender test is skipped if `bpy` isn't installed. They build and save a `.blend` but do not render.

## Limitations and next steps

- Part segmentation is geometric (nearest bone core), not learned: arms crossing the torso, loose
  clothing and props (the astronaut's helmet) can land in the wrong part. A human-parsing model
  (e.g. SCHP / MediaPipe multiclass selfie segmenter) would slot into `analyze.segment_parts`.
- MediaPipe is trained on photos; on stylised cartoons it often finds no pose, and the pipeline then
  falls back to a single `body` layer with a one-bone rig.
- Rigid per-part skinning tears at the joints when bones bend a lot (classic cut-out look). Overlapping
  joint caps or smooth weights near joints would hide this.
- Fills are flat k-means colours; gradients posterise. Raise `--colors` or use `--vectorizer vtracer`.
- Background-coloured specks at the silhouette edge can become small white fills.
